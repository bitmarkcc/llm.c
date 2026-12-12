#!/usr/bin/env python3
"""Measure the gate's noise floor well enough to pick t, k and the forfeit deposit.

WHY THIS EXISTS. Every number in the grinding analysis past about 2.5 sigma is a Gaussian
extrapolation, and the one tail point anyone has measured came in 1.6x FATTER than
Gaussian (btmmoe.h: forged records pass 0.40% of windows where the normal model says
0.25%). The design choices waiting on that tail are not small:

  * t, the retarget target (BTM_GATE_TARGET_NUM/DEN). At t=3/4 a zero-work record is
    ~8 tries from acceptance; at t=1/2 it is ~261. Both figures are extrapolations.
  * k, the number of scoring windows. k=1 fits the gas budget, k=2 is ~4% over it, k=4 is
    2.1x over. Whether k=1 suffices depends entirely on the tail.
  * the forfeit-on-failure deposit, which must be sized so a forger's forfeited attempts
    cost more than alpha*r while an honest miner's single failed attempt per record stays
    cheap. That ratio IS the tail.

So this measures the distribution instead of assuming it, and reports the decision table
directly: for every (population, t, k) it gives the equilibrium bar, the forger's pass
rate at that bar, draws per forgery, and the implied deposit and honest cost.

WHAT THE EXISTING INSTRUMENT CANNOT ANSWER. btm_train_torch.py --gate-stats scores ONE
record on 256 reserved windows. Three gaps:

  1. ONE record. The t decision needs the joint distribution over (record, window): a
     miner's attempt varies in both. The superseded figures in btmmoe.h had 4..5 records
     at one window apiece; --gate-stats has one record at 256 windows. Neither has the
     joint, and the two variances are not interchangeable.
  2. The forged tail is resolved to 1/256. "0.4%" is literally one window out of 256, so a
     Poisson interval on it spans 0.01%..1.4% -- two orders of magnitude, which is the
     whole decision.
  3. Nothing tests whether a FIXED forged delta on a FIXED window re-rolls when the base
     state advances. If it does, a committed variant is a lottery ticket re-entered in
     every drawing and no per-draw price works at all; this is the assumption behind the
     commitment-expiry rule, and it has never been checked.

TWO PHASES, because the GPU rig and the analysis box are not the same machine.

    # on the rig (needs torch + the corpus + the state)
    dev/btm_gate_measure.py score --outdir gate-measure

    # anywhere (pure numpy, reads only the .npy files the score phase wrote)
    dev/btm_gate_measure.py analyse --outdir gate-measure

The score phase is resumable: a record whose factor file already exists is not retrained,
and each scored array is written as it is produced. Kill it and re-run it.

COST. Training dominates and scoring is nearly free:

    5 full-effort records   5 x 2000 steps    ~9m07s each    ~46 min
    5 shortcut records      5 x  480 steps    ~2m11s each    ~11 min
    1000 forged variants    no training       ~1 s each      ~17 min
    magnitude sweep, state series                            ~5 min
                                                             --------
                                                             ~80 min

Forged variants are the cheap part BECAUSE they need no training -- that is what makes
256,000 tail draws affordable, against the 256 that exist today.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINER = os.path.join(HERE, "btm_train_torch.py")


# =================================================================================
# analysis -- pure numpy, no torch, so it runs on the box that does not have the GPU
# =================================================================================

def _poisson_cdf(k, lam):
    """P(X <= k) for X ~ Poisson(lam), summed in log space so it is stable at the large
    lam the upper bound search reaches."""
    from math import exp, lgamma, log
    if lam <= 0.0:
        return 1.0
    return sum(exp(-lam + i * log(lam) - lgamma(i + 1)) for i in range(k + 1))


def poisson_ci(k, n, conf=0.95):
    """Exact two-sided interval for a rate from k events in n trials.

    Needed because the interesting counts are 0, 1 and 2: a point estimate of "0.4%" from
    a single event is not a measurement, and reporting it as one is how the superseded
    figures in btmmoe.h survived eleven days. Dependency-free on purpose -- the analysis
    phase has to run on a box with no scipy and no torch.
    """
    a = (1.0 - conf) / 2.0

    def bisect(f, lo, hi):
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if f(mid) > 0.0:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    hi_lam = float(k) + 20.0 * (k + 1) ** 0.5 + 20.0
    # upper: P(X <= k | lam) = a, decreasing in lam
    upper = bisect(lambda L: a - _poisson_cdf(k, L), 0.0, hi_lam)
    # lower: P(X >= k | lam) = a  <=>  P(X <= k-1 | lam) = 1 - a, decreasing in lam
    lower = 0.0 if k == 0 else bisect(lambda L: (1.0 - a) - _poisson_cdf(k - 1, L),
                                      0.0, hi_lam)
    return lower / n, upper / n


def attempts(imp, base, k, n_draw, rng):
    """Simulate n_draw gate attempts at k windows each, returning imp/base per attempt.

    One attempt is ONE record scored on k windows, so the k windows come from the same
    row -- which is what the gate does. Rows are sampled WITH replacement (an attempt is
    a fresh record from the population), columns WITHOUT (a record is not scored on the
    same window twice).

    The pass condition is mean(imp) >= g * mean(base), so the whole attempt reduces to the
    single number imp/base and `g` never has to be solved for: it is a quantile of this
    distribution. That is the trick that makes every figure below empirical rather than a
    normal-tail extrapolation.
    """
    n_rec, n_win = imp.shape
    out = np.empty(n_draw)
    # Chunked: the without-replacement column sample is an argsort of uniforms, which at
    # 200k draws x 256 windows would be a 400 MB temporary for no reason.
    step = 20000
    for s in range(0, n_draw, step):
        n = min(step, n_draw - s)
        rows = rng.integers(0, n_rec, size=n)
        if k == 1:
            cols = rng.integers(0, n_win, size=(n, 1))
        else:
            cols = np.argsort(rng.random((n, n_win)), axis=1)[:, :k]
        i = imp[rows[:, None], cols].mean(axis=1)
        b = base[rows[:, None], cols].mean(axis=1)
        out[s:s + n] = i / b
    return out


def read_gate_constants(path):
    """W, K and the in-code t, read from btmmoe.h rather than hardcoded.

    Hardcoding them is exactly how this analysis goes stale: the geometry has moved twice
    under figures that went on being quoted, and K itself went 64 -> 32 in 2026-12. If the
    header cannot be read the caller must pass them, because a basin margin computed
    against the wrong K is worse than no margin at all.
    """
    import re
    try:
        with open(path) as f:
            txt = f.read()
    except OSError:
        return None          # the caller reports SKIPPED; it must not guess W or K

    def define(name):
        m = re.search(r"^#define\s+" + name + r"\s+(\d+)", txt, re.M)
        return int(m.group(1)) if m else None

    W = define("BTM_GATE_WINDOW")
    bits = define("BTM_GATE_DAMP_BITS")
    num, den = define("BTM_GATE_TARGET_NUM"), define("BTM_GATE_TARGET_DEN")
    if W is None or bits is None:
        return None
    return dict(W=W, K=1 << bits, t_in_code=(num / den) if num and den else None)


def crossover_bar(rates_by_name, mins, a, b, lo, hi):
    """The bar at which the winner flips between strategies `a` and `b`.

    Deterministic given the bootstrap sample -- the attempt ratios are drawn once and the
    bar is swept over them -- so this is a plain bisection on a step function rather than
    a search over a noisy one.

    This is the number the basin width is measured against, and nothing else in the report
    produces it: the decision table's bars are quantiles of a population, while this is a
    property of the COMPETITION between two populations and exists independently of t.
    """
    def f(g):
        ra = float((rates_by_name[a] >= g).mean()) / mins[a]
        rb = float((rates_by_name[b] >= g).mean()) / mins[b]
        return ra - rb
    flo, fhi = f(lo), f(hi)
    if (flo > 0) == (fhi > 0):
        return None                      # one strategy wins across the whole range
    for _ in range(80):
        mid = (lo * hi) ** 0.5           # geometric, the bar spans decades
        if (f(mid) > 0) == (flo > 0):
            lo = mid
        else:
            hi = mid
    return (lo * hi) ** 0.5


def decision_table(pops, forged_imp, forged_base, ts, ks, n_draw, seed, alpha_r=1.0):
    """For each (population, t, k): the equilibrium bar, the forger's rate at it, and what
    that implies for the deposit.

    The bar is NOT 1/128. 1/128 is g_0, a starting point; the controller drives g until the
    POPULATION passes at rate t, so the operative bar is the (1-t) quantile of whatever
    miners actually do. Which population that is depends on which strategy wins per unit of
    compute -- hence one block of rows per candidate population rather than one answer.
    """
    rng = np.random.default_rng(seed)
    out = []
    f_cache = {}
    for pop_name, (imp, base) in pops.items():
        for k in ks:
            r_pop = attempts(imp, base, k, n_draw, rng)
            if k not in f_cache:
                f_cache[k] = attempts(forged_imp, forged_base, k, n_draw, rng)
            r_frg = f_cache[k]
            for t in ts:
                g = float(np.quantile(r_pop, 1.0 - t))   # bar: population passes at t
                n_pass = int((r_frg >= g).sum())
                p_f = n_pass / len(r_frg)
                # Resolution floor: the bootstrap can quote any probability, but it is
                # resampling a FINITE set of measured windows. Beyond ~1/(variants*windows)
                # it is reporting combinatorics of the same few extreme draws, not data.
                n_indep = forged_imp.size if k == 1 else forged_imp.shape[0]
                lo, hi = poisson_ci(n_pass, len(r_frg))
                m_f = (1.0 / p_f) if p_f > 0 else float("inf")
                # forfeit-on-failure: only FAILED attempts forfeit, so an accepted record
                # costs nothing. Honest forfeits 1/t - 1 per accepted record.
                hon_forfeit = 1.0 / t - 1.0
                frg_forfeit = (m_f - 1.0) if np.isfinite(m_f) else float("inf")
                dep = alpha_r / frg_forfeit if np.isfinite(frg_forfeit) and frg_forfeit > 0 else 0.0
                out.append(dict(
                    population=pop_name, t=t, k=k, bar_g=g, bar_as_one_over=1.0 / g,
                    forged_pass=p_f, forged_pass_lo=lo, forged_pass_hi=hi,
                    forged_passes=n_pass, draws_per_forgery=m_f,
                    ratio_plain=(m_f * t) if np.isfinite(m_f) else float("inf"),
                    ratio_forfeit=(frg_forfeit / hon_forfeit) if hon_forfeit > 0 and np.isfinite(frg_forfeit) else float("inf"),
                    deposit_over_alpha_r=dep,
                    honest_cost_frac=hon_forfeit * dep / alpha_r if alpha_r else 0.0,
                    resolution_floor=1.0 / n_indep,
                ))
    return out


def analyse(outdir, ts, ks, n_draw, seed, args):
    man_path = os.path.join(outdir, "manifest.json")
    if not os.path.exists(man_path):
        sys.exit(f"{man_path} not found -- run the score phase first")
    man = json.load(open(man_path))

    def load(name):
        p = os.path.join(outdir, name)
        return np.load(p) if os.path.exists(p) else None

    base = load("base.npy")                     # (n_windows,) zero-delta per-window loss
    if base is None:
        sys.exit("base.npy missing -- the score phase did not finish its first stage")

    groups = {}
    for tag in ("honest", "shortcut"):
        a = load(f"imp_{tag}.npy")
        if a is not None and a.size:
            groups[tag] = (a, np.broadcast_to(base, a.shape))
    f_imp = load("imp_forged.npy")
    if f_imp is None or not f_imp.size:
        sys.exit("imp_forged.npy missing or empty")
    f_base = np.broadcast_to(base, f_imp.shape)

    print(f"corpus windows: {len(base)}   base loss mean {base.mean():.4f} "
          f"sd {base.std():.4f}  range {base.min():.3f}..{base.max():.3f}")
    print(f"state: {man.get('state')}  geometry {man.get('geometry','?')}\n")

    print("=== per-record distributions (the joint over (record, window)) ===")
    print(f"{'group':>9} {'recs':>5} {'win':>5} {'mean':>9} {'within-sd':>10} "
          f"{'between-sd':>11} {'sd/mean':>8} {'pass@1/128':>11}")
    for tag, (imp, bse) in groups.items():
        within = imp.std(axis=1).mean()
        between = imp.mean(axis=1).std(ddof=1) if imp.shape[0] > 1 else float("nan")
        p128 = (imp >= bse / 128.0).mean()
        print(f"{tag:>9} {imp.shape[0]:5d} {imp.shape[1]:5d} {imp.mean():+9.4f} "
              f"{within:10.4f} {between:11.4f} {imp.std()/abs(imp.mean()):8.2f} {p128:10.1%}")
    fw = f_imp.std(axis=1).mean()
    fb = f_imp.mean(axis=1).std(ddof=1) if f_imp.shape[0] > 1 else float("nan")
    print(f"{'forged':>9} {f_imp.shape[0]:5d} {f_imp.shape[1]:5d} {f_imp.mean():+9.4f} "
          f"{fw:10.4f} {fb:11.4f} {f_imp.std()/abs(f_imp.mean()):8.2f} "
          f"{(f_imp >= f_base/128.0).mean():10.3%}")
    print("  within-sd is the window noise the gate sees; between-sd is how much records")
    print("  of the same effort differ. The old figures had only the second, --gate-stats")
    print("  only the first, and t depends on both.")

    print("\n=== is the forged tail Gaussian? (the question the whole design rests on) ===")
    z = (f_imp - f_imp.mean()) / f_imp.std()
    print(f"{'z':>6} {'empirical P(Z>z)':>18} {'gaussian':>12} {'ratio':>8} {'count':>8}")
    for zz in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        emp = float((z > zz).mean())
        from math import erfc, sqrt
        gau = 0.5 * erfc(zz / sqrt(2))
        n = int((z > zz).sum())
        print(f"{zz:6.1f} {emp:18.3e} {gau:12.3e} "
              f"{(emp/gau if gau > 0 else float('nan')):8.2f} {n:8d}")
    print("  ratio > 1 means fatter than Gaussian. btmmoe.h's single measured point was")
    print("  1.6x at the 1/128 bar; anything much above that invalidates k=1.")

    print("\n=== DECISION TABLE ===")
    rows = decision_table(groups, f_imp, f_base, ts, ks, n_draw, seed)
    print(f"{'pop':>9} {'t':>5} {'k':>2} {'bar 1/x':>9} {'p_forged':>10} "
          f"{'95% CI':>21} {'draws':>11} {'forfeit ratio':>14} "
          f"{'deposit':>12} {'honest':>8}")
    for r in rows:
        ci = f"{r['forged_pass_lo']:.1e}..{r['forged_pass_hi']:.1e}"
        dep = ("a*r/%.0f" % (1 / r['deposit_over_alpha_r'])
               if r['deposit_over_alpha_r'] > 0 else "-")
        flag = " *" if r['forged_pass'] > 0 and r['forged_pass'] < r['resolution_floor'] else ""
        print(f"{r['population']:>9} {r['t']:5.2f} {r['k']:2d} {r['bar_as_one_over']:9.1f} "
              f"{r['forged_pass']:10.2e} {ci:>21} {r['draws_per_forgery']:11,.0f} "
              f"{r['ratio_forfeit']:13,.0f}:1 {dep:>12} {r['honest_cost_frac']:7.2%}{flag}")
    print("  deposit = sized so a forger's forfeited attempts cost one alpha*r;")
    print("  honest = what an honest miner forfeits per ACCEPTED record at that deposit.")
    print("  * = below the resolution floor: bootstrap combinatorics, not data. Treat as")
    print("      'no passes observed' and read the CI upper bound instead.")

    print("\n=== WHICH POPULATION IS THE EQUILIBRIUM? ===")
    print("  The bar settles at the t-th percentile of whatever miners actually do, so the")
    print("  decision table above has one block per CANDIDATE population and only one of")
    print("  them is real. A population is an equilibrium only if, at its own bar, it is")
    print("  the strategy with the most accepted records per minute. Records-per-minute")
    print("  assumes blocks are UNCONTESTED -- only one record lands per slot block, and")
    print("  with rival miners the game is best-attempt-wins, which favours full effort.")
    mins = man.get("minutes") or {}
    if args.minutes:
        mins.update({kv.split("=")[0]: float(kv.split("=")[1])
                     for kv in args.minutes.split(",") if kv})
    if not mins:
        print("  SKIPPED: no per-strategy wall clock. Pass --minutes "
              "honest=9.72,shortcut=2.59 (or re-run the score phase, which now records "
              "it in the manifest).")
    else:
        rng2 = np.random.default_rng(seed + 1)
        all_pops = dict(groups)
        all_pops["forged"] = (f_imp, f_base)
        r_cache = {k: {n: attempts(i, b, k, n_draw, rng2)
                       for n, (i, b) in all_pops.items()} for k in ks}
        for k in ks:
            for pop in groups:
                for t in ts:
                    g = float(np.quantile(r_cache[k][pop], 1.0 - t))
                    rates = {}
                    for n in groups:
                        if n not in mins:
                            continue
                        rates[n] = float((r_cache[k][n] >= g).mean()) / mins[n]
                    if not rates:
                        continue
                    win = max(rates, key=rates.get)
                    second = sorted(rates.values(), reverse=True)
                    margin = second[0] / second[1] if len(second) > 1 and second[1] > 0 \
                        else float("inf")
                    mark = "SELF-SUSTAINING" if win == pop else f"-> migrates to {win}"
                    print(f"  k={k} bar from {pop:>8} at t={t:4.2f} (1/{1/g:7.1f}):  "
                          + "  ".join(f"{n} {v:.4f}/min" for n, v in rates.items())
                          + f"   {win} wins {margin:4.2f}x   {mark}")

    print("\n=== BASIN WIDTH vs THE CONTROLLER'S OWN JITTER ===")
    print("  A basin is only a design target if the gate can STAY in it. The crossover bar")
    print("  is where the winner flips, so the distance from a basin's equilibrium bar to")
    print("  the crossover is the excursion needed to leave it -- and the retarget's own")
    print("  binomial noise in V supplies excursions for free, in both directions.")
    gate = read_gate_constants(args.gate_header) if args.gate_header else None
    if args.window:
        gate = dict(gate or {}, W=args.window)
    if args.damp_bits:
        gate = dict(gate or {}, K=1 << args.damp_bits)
    if not gate or not mins:
        print(f"  SKIPPED: need the gate constants (--gate-header {args.gate_header!r} "
              "unreadable? pass --window/--damp-bits) and the per-strategy wall clock.")
    else:
        W, K = gate["W"], gate["K"]
        tc = gate.get("t_in_code")
        print(f"  W={W}  K={K}" + (f"  t in code = {tc:.2f}" if tc else ""))
        names = [n for n in groups if n in mins]
        for k in ks:
            r = r_cache[k]
            pooled = np.concatenate([r[n] for n in names])
            lo, hi = float(np.quantile(pooled, 0.001)), float(np.quantile(pooled, 0.999))
            if lo <= 0:
                lo = max(1e-6, hi * 1e-4)   # the bar is a FRACTION of base loss, so > 0
            gstar = (crossover_bar(r, mins, names[0], names[1], lo, hi)
                     if len(names) >= 2 else None)
            if gstar is None:
                print(f"  k={k}: no crossover in [1/{1/hi:.0f}, 1/{1/lo:.0f}] -- one "
                      "strategy wins at every bar, so there is only one basin")
                continue
            print(f"  k={k}: crossover at g = 1/{1/gstar:.1f}  "
                  f"({gstar*base.mean():.4f} nats at this base loss)")
            for pop in names:
                for t in ts:
                    geq = float(np.quantile(r[pop], 1.0 - t))
                    # Only this population's OWN basin, and only where it actually holds.
                    rates = {n: float((r[n] >= geq).mean()) / mins[n] for n in names}
                    if max(rates, key=rates.get) != pop:
                        continue
                    sigma_V = (W * t * (1.0 - t)) ** 0.5
                    # g(V) = g_0 * 2^(2(V - tW)/K), so the excursion that walks g from
                    # this basin's bar to the crossover is dV = (K/2)*log2(gstar/geq).
                    # Sign says which way: a basin ABOVE the crossover is left by
                    # LOOSENING, one below it by TIGHTENING. Both happen -- V is binomial
                    # about tW -- so a basin is only absorbing relative to the other one,
                    # and the barriers are what decide where the gate actually lives.
                    dV = (K / 2.0) * np.log2(gstar / geq)
                    way = "loosen" if dV < 0 else "tighten"
                    margin = abs(1.0 - gstar / geq)
                    one_sigma = 1.0 - 2.0 ** (-2.0 * sigma_V / K)
                    print(f"    {pop:>8} t={t:4.2f}: bar 1/{1/geq:7.1f}  {way:>7} "
                          f"{margin:5.1%} to escape  = {abs(dV)/sigma_V:4.2f} sigma  "
                          f"(1 sigma moves g by {one_sigma:4.1%})")
        print("  COMPARE THE TWO BARRIERS at the same t and k, not either alone. The gate")
        print("  spends its time in the basin that is harder to leave, and an escape at")
        print("  ~1 sigma or less is not a basin at all -- that excursion is routine. A")
        print("  basin needing 2+ sigma to leave while the other needs well under 1 is")
        print("  where the chain will sit whatever g_0 it started from.")
        print("  Raising W does NOT buy quiet: sigma_V grows as sqrt(W) while (V - tW)")
        print("  enters the exponent at fixed K, so the jitter gets WORSE; and K=64 was")
        print("  rejected above for losing tightening range.")

    seq = load("state_series.npy")
    if seq is not None and seq.size:
        print("\n=== does a fixed (delta, window) re-roll when the base advances? ===")
        print("  This is the assumption behind commitment EXPIRY. If improvements are")
        print("  strongly correlated across states, a committed variant is one ticket;")
        print("  if independent, it is a ticket re-entered in every drawing and no")
        print("  per-draw price works without expiry.")
        for i, row in enumerate(seq):
            print(f"    state {i}: improvement " + "  ".join(f"{v:+.4f}" for v in row[:8])
                  + ("  ..." if len(row) > 8 else ""))
        if seq.shape[0] > 2:
            d = seq - seq.mean(axis=0, keepdims=True)
            num = (d[:-1] * d[1:]).sum()
            den = (d ** 2).sum()
            print(f"  lag-1 autocorrelation across states: {num/den:+.3f}  "
                  f"(0 = independent draws, 1 = same answer every time)")

    sweep = load("magnitude_sweep.npy")
    if sweep is not None and sweep.size:
        print("\n=== forged magnitude sweep: is 1.0x really the forger's best scale? ===")
        scales = man.get("scales", [])
        print(f"{'scale':>8} {'mean':>10} {'sd':>9} {'pass@1/128':>11}")
        for s, row in zip(scales, sweep):
            b = np.broadcast_to(base, row.shape)
            print(f"{s:8.2f} {row.mean():+10.4f} {row.std():9.4f} "
                  f"{(row >= b/128.0).mean():10.3%}")

    json.dump(rows, open(os.path.join(outdir, "decision.json"), "w"), indent=1)
    print(f"\nwrote {os.path.join(outdir, 'decision.json')}")


# =================================================================================
# scoring -- needs torch, the corpus and the state. Runs on the rig.
# =================================================================================

def score(args):
    sys.path.insert(0, HERE)
    try:
        import torch
    except ImportError as e:
        # On the musl rig libamdhip64 cannot be loaded by a plain interpreter: dlopen
        # searches the MAIN PROGRAM's RUNPATH under musl (the calling object's under
        # glibc), and the library carries an initial-exec TLS reference that is
        # unsatisfiable once it is pulled in as a dependency. The wrapper preloads it and
        # puts torch's own lib dir on the search path, which is the whole fix.
        sys.exit(f"cannot import torch: {e}\n\n"
                 "On a musl box with ROCm this is expected -- run it through the wrapper:\n"
                 "    hip-python " + " ".join(sys.argv) + "\n"
                 "which sets LD_PRELOAD=/usr/lib/libamdhip64.so.6 and\n"
                 "LD_LIBRARY_PATH=<site-packages>/torch/lib. Both are inherited by the\n"
                 "trainer subprocesses, so one wrapper at the top is enough; set\n"
                 "BTM_PYTHON if they need to be launched some other way.")
    import btm_train_torch as T

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {dev}"
          + (f" ({torch.cuda.get_device_name(0)})" if dev.startswith("cuda") else ""))
    os.makedirs(args.outdir, exist_ok=True)

    g = T.read_geometry(args.params)
    params, tip = T.load_state(args.state, g, dev)
    print("geometry: " + "  ".join(f"{k}={v}" for k, v in g.items()))
    print(f"state: {args.state}, tip {tip[:8].hex()}...")

    data = T.Shards(args.corpus, dev)
    windows = data.holdout(args.windows, args.seqlen, args.holdout_seed)
    print(f"held-out: {len(windows)} reserved windows, seed {args.holdout_seed}")

    # ---- train the record population ------------------------------------------------
    # Each record gets its own --seed, which drives BOTH the LoRA init and the expert
    # selection, so these are independent attempts rather than one attempt re-rolled. The
    # data seed moves with it too: a miner training a second record would not replay the
    # same corpus walk, and holding it fixed would understate between-record variance --
    # the quantity this whole phase exists to measure.
    jobs = ([("honest", s, args.steps) for s in range(1, args.records + 1)]
            + [("shortcut", s, args.short_steps)
               for s in range(101, 101 + args.short_records)])
    made = {}
    timings = {}
    for tag, seed, steps in jobs:
        out = os.path.join(args.outdir, f"rec-{tag}-s{seed}-{steps}.bin")
        made.setdefault(tag, []).append(out)
        if os.path.exists(out):
            print(f"[skip] {out} exists")
            continue
        # BTM_PYTHON exists for the musl/ROCm case: the wrapper's LD_PRELOAD is
        # inherited, so sys.executable normally works, but if a rig ever needs the
        # trainer launched differently this is the one place to say so.
        cmd = [os.environ.get("BTM_PYTHON", sys.executable), TRAINER, "--params", args.params, "--state", args.state,
               "--corpus", args.corpus, "--out", out, "--steps", str(steps),
               "--batch", str(args.batch), "--seqlen", str(args.seqlen),
               "--seed", str(seed), "--data-seed", str(20260718 + seed),
               "--device", dev, "--holdout", "0"]
        print(f"[train] {tag} seed {seed} steps {steps} -> {out}", flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True)
        el = time.time() - t0
        timings.setdefault(tag, []).append(el)
        print(f"[train] {el:.1f}s", flush=True)

    # ---- one model, scored many times -----------------------------------------------
    # The entry list and expert selection come from the FIRST honest record and are reused
    # for the forged variants: a forger picks experts freely, the choice travels in the
    # factor file rather than being recomputed, and a random delta has no reason to prefer
    # one set over another. Reusing them keeps every variant shape-compatible with one
    # model instance, which is what makes 1000 variants cheap.
    if not made.get("honest"):
        sys.exit("need at least one full-effort record (--records >= 1): its entry list "
                 "and expert selection define the shapes every forged variant reuses")
    ref = made["honest"][0]
    fL, fr, entries, A0, B0 = T.read_factors(ref)
    sub = T.sub_from_entries(entries, fL)
    gen = torch.Generator(device=dev).manual_seed(1)
    model = T.Trunk(g, params, None, sub, gen).to(dev)
    model.eval()
    loras = [m for m in model.modules() if isinstance(m, T.LoRA)]

    @torch.no_grad()
    def run_windows(m=None):
        m = m if m is not None else model
        out = []
        for i in range(0, len(windows), args.chunk):
            w = windows[i:i + args.chunk].to(dev)
            out.append(m.per_window_loss(w[:, :-1], w[:, 1:]).cpu())
        return torch.cat(out).double().numpy()

    @torch.no_grad()
    def set_delta(A, B, m=None, ents=None, r=None):
        m = m if m is not None else model
        ents = ents if ents is not None else entries
        r = r if r is not None else fr
        ia = ib = 0
        for (_, _, _, od, idim), mod in T.lora_modules(m, ents, r):
            na, nb = od * r, r * idim
            mod.A.copy_(torch.from_numpy(A[ia:ia + na].reshape(od, r)).to(dev))
            mod.B.copy_(torch.from_numpy(B[ib:ib + nb].reshape(r, idim)).to(dev))
            ia += na
            ib += nb

    @torch.no_grad()
    def zero_delta(m=None):
        for x in (m if m is not None else model).modules():
            if isinstance(x, T.LoRA):
                x.A.zero_()
                x.B.zero_()

    zero_delta()
    base = run_windows()
    np.save(os.path.join(args.outdir, "base.npy"), base)
    print(f"base loss: mean {base.mean():.6f} sd {base.std():.6f}", flush=True)

    def score_factor_files(paths):
        """One model PER RECORD, because --seed drives the expert selection as well as the
        LoRA init: two independently trained records have different type-10/12 entries and
        therefore different LoRA shapes. Sharing one instance would only work for records
        that picked the same experts, which is exactly what independent attempts do not do.

        Rebuilding is cheap (Trunk holds views of `params`, it does not copy the state),
        and the zero-delta control below is free: with every LoRA zeroed the model IS the
        base whatever experts were selected, so `b` must equal the shared base exactly.
        If it does not, the construction is wrong and no improvement figure means anything.
        """
        rows = []
        for p in paths:
            L2, r2, e2, A, B = T.read_factors(p)
            sub2 = T.sub_from_entries(e2, L2)
            m = T.Trunk(g, params, None, sub2,
                        torch.Generator(device=dev).manual_seed(1)).to(dev)
            m.eval()
            zero_delta(m)
            b = run_windows(m)
            gap = float(np.abs(b - base).max())
            # fp32 epsilon is 1.2e-7 and these losses are ~6, so ~1e-6 of disagreement is
            # the floor: LoRA returns `w0 + A@B` as a fresh tensor where Frozen returns w0
            # itself, and the two dispatch different kernels with different accumulation
            # orders. A REAL failure -- expert selection actually changing the base -- is
            # order 0.1..1 nats, four decades above this, so the tolerance is diagnostic
            # at 1e-4 and nothing is lost by not demanding bit-equality.
            #
            # The improvement itself is immune either way: it is `b - delta` against THIS
            # model's own zero-delta loss, never against the shared base.
            if gap > 1e-4:
                sys.exit(f"{p}: zero-delta loss differs from the shared base by {gap:.2e} "
                         "-- expert selection must not change the base model")
            set_delta(A, B, m, e2, r2)
            rows.append(b - run_windows(m))
            del m
        return np.array(rows) if rows else np.zeros((0, len(base)))

    for tag, paths in made.items():
        arr = score_factor_files(paths)
        np.save(os.path.join(args.outdir, f"imp_{tag}.npy"), arr)
        print(f"[score] {tag}: {arr.shape[0]} records, mean improvement "
              f"{arr.mean():+.6f}, per-window sd {arr.std():.6f}, "
              f"between-record sd "
              f"{arr.mean(axis=1).std(ddof=1) if arr.shape[0] > 1 else float('nan'):.6f}",
              flush=True)

    # ---- the forged population ------------------------------------------------------
    # "Random factors at the same magnitude, NO training" (btmmoe.h). Magnitude is matched
    # PER ENTRY against the reference record, because a trained record's A and B have very
    # different scales (A starts at N(0,0.02), B starts at exactly zero and grows), and a
    # single global scale would not reproduce either.
    rng = np.random.default_rng(args.forge_seed)
    spans = []
    ia = ib = 0
    for (_, _, _, od, idim) in entries:
        na, nb = od * fr, fr * idim
        spans.append((ia, na, ib, nb,
                      float(np.sqrt((A0[ia:ia+na] ** 2).mean())),
                      float(np.sqrt((B0[ib:ib+nb] ** 2).mean()))))
        ia += na
        ib += nb

    def forge(scale=1.0):
        A = np.empty_like(A0)
        B = np.empty_like(B0)
        for (ia_, na, ib_, nb, ra, rb) in spans:
            A[ia_:ia_+na] = rng.normal(0.0, ra or 1e-8, na)
            # scale on B only, so the product A@B -- the actual weight change -- scales
            # linearly in `scale` and the sweep below reads as a delta-magnitude sweep.
            B[ib_:ib_+nb] = rng.normal(0.0, (rb or 1e-8) * scale, nb)
        return A, B

    t0 = time.time()
    rows = np.empty((args.forge, len(base)))
    for i in range(args.forge):
        A, B = forge(1.0)
        set_delta(A, B)
        rows[i] = base - run_windows()
        if (i + 1) % max(1, args.forge // 20) == 0:
            el = time.time() - t0
            print(f"[forge] {i+1}/{args.forge}  {el:.0f}s  "
                  f"eta {el/(i+1)*(args.forge-i-1):.0f}s  "
                  f"passes@1/128 so far {(rows[:i+1] >= base/128.0).mean():.4%}",
                  flush=True)
            np.save(os.path.join(args.outdir, "imp_forged.npy"), rows[:i + 1])
    np.save(os.path.join(args.outdir, "imp_forged.npy"), rows)
    print(f"[forge] {args.forge} variants x {len(base)} windows = "
          f"{args.forge*len(base):,} draws in {time.time()-t0:.0f}s", flush=True)

    # ---- magnitude sweep: does the forger have a better scale than 1.0? --------------
    scales = [float(s) for s in args.scales.split(",")] if args.scales else []
    if scales:
        sw = np.empty((len(scales), args.sweep, len(base)))
        for j, s in enumerate(scales):
            for v in range(args.sweep):
                A, B = forge(s)
                set_delta(A, B)
                sw[j, v] = base - run_windows()
        zero_delta()
        np.save(os.path.join(args.outdir, "magnitude_sweep.npy"), sw)
        print(f"[sweep] {len(scales)} scales x {args.sweep} variants", flush=True)

    # ---- does a fixed (delta, window) re-roll as the base advances? -------------------
    # Fold the honest records into the base one at a time and re-score the SAME forged
    # variants on the SAME windows. LoRA keeps its frozen weight in `w0`, so folding is
    # w0 += A@B with no knowledge of the parameter layout -- and the control below proves
    # the fold actually wrote through to the shared parameter storage rather than into a
    # copy made by a reshape.
    if args.states and made.get("honest"):
        fixed = [forge(1.0) for _ in range(args.state_variants)]
        series = []
        state_base = base
        for si, p in enumerate([None] + made["honest"][:args.states]):
            if p is not None:
                # Its OWN experts, same reason score_factor_files rebuilds: the record
                # being folded selected its own, and folding through the wrong slots would
                # add the delta to matrices it was never trained on.
                L2, r2, e2, A, B = T.read_factors(p)
                fm = T.Trunk(g, params, None, T.sub_from_entries(e2, L2),
                             torch.Generator(device=dev).manual_seed(1)).to(dev)
                fm.eval()
                zero_delta(fm)
                set_delta(A, B, fm, e2, r2)
                with torch.no_grad():
                    for x in fm.modules():
                        if isinstance(x, T.LoRA):
                            x.w0.add_(x.A @ x.B)
                zero_delta(fm)
                folded = run_windows(fm)
                del fm
                # CONTROL, and it is not optional. LoRA holds its frozen weight as
                # `w0`, which is a VIEW of the shared parameter storage -- unless some
                # reshape along the way quietly copied, in which case the fold lands in
                # the copy, every later state is secretly the unfolded one, and the
                # autocorrelation comes out spuriously high. A model built fresh over the
                # same storage must agree at zero delta.
                chk = T.Trunk(g, params, None, sub,
                              torch.Generator(device=dev).manual_seed(1)).to(dev)
                chk.eval()
                zero_delta(chk)
                ctrl = run_windows(chk)
                del chk
                gap = float(np.abs(ctrl - folded).max())
                print(f"[states] folded record {si}: base loss "
                      f"{state_base.mean():.6f} -> {folded.mean():.6f}   "
                      f"fold-through control max |diff| {gap:.2e}", flush=True)
                # Same fp32 floor as the zero-delta control above; a fold that landed
                # in a copy leaves the base unchanged, which is a whole record's
                # improvement away (~0.1..1 nats), not 1e-6.
                if gap > 1e-4:
                    sys.exit("[states] FOLD DID NOT WRITE THROUGH to the shared parameter "
                             "storage -- the state series would be meaningless. Fold into "
                             "the `params` tensors explicitly instead.")
                state_base = folded
            # Improvement must be measured against THIS state's base, not the original:
            # that is the whole question -- whether a fixed (delta, window) pair gets a
            # fresh answer when the base moves.
            row = []
            for (A, B) in fixed:
                set_delta(A, B)
                row.append(float((state_base - run_windows())[args.state_window]))
            zero_delta()
            series.append(row)
        np.save(os.path.join(args.outdir, "state_series.npy"), np.array(series))
        print(f"[states] {len(series)} states x {len(fixed)} fixed variants", flush=True)

    # Wall clock per strategy, because the t decision is a per-MINUTE comparison and
    # pro-rata scaling gets it wrong: 480 steps measured 155 s against 2000 steps at
    # 583 s, a ratio of 3.76x where scaling by steps predicts 4.17x. Fixed startup costs
    # are a real part of a cheap record's bill.
    json.dump(dict(state=args.state, tip=tip[:8].hex(), geometry=g,
                   minutes={k: sum(v) / len(v) / 60.0 for k, v in timings.items()},
                   windows=int(args.windows), holdout_seed=args.holdout_seed,
                   records=args.records, short_records=args.short_records,
                   steps=args.steps, short_steps=args.short_steps,
                   forge=args.forge, scales=scales, entries=len(entries), rank=fr),
              open(os.path.join(args.outdir, "manifest.json"), "w"), indent=1)
    print(f"\nwrote {args.outdir}/  -- now run: {sys.argv[0]} analyse --outdir {args.outdir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["score", "analyse"])
    ap.add_argument("--outdir", default="gate-measure")
    # score phase
    ap.add_argument("--params", default="llmc/btmtrunk_params.h")
    ap.add_argument("--state", default="btm-trunk-state.bin")
    ap.add_argument("--corpus", default=os.environ.get(
        "BTM_CORPUS", "dev/data/edu_fineweb10B_16k/edu_fineweb16k_*.bin"))
    ap.add_argument("--records", type=int, default=5, help="full-effort records to train")
    ap.add_argument("--short-records", type=int, default=5)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--short-steps", type=int, default=480)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seqlen", type=int, default=64)
    ap.add_argument("--windows", type=int, default=256,
                    help="reserved held-out windows; the tail resolution is "
                         "1/(windows*forge)")
    ap.add_argument("--holdout-seed", type=int, default=7)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--forge", type=int, default=1000,
                    help="forged variants; each contributes `windows` tail draws")
    ap.add_argument("--forge-seed", type=int, default=99)
    ap.add_argument("--scales", default="0.1,0.3,1,3,10",
                    help="delta-magnitude sweep, empty to skip")
    ap.add_argument("--sweep", type=int, default=20,
                    help="variants per scale in the magnitude sweep")
    ap.add_argument("--states", type=int, default=4,
                    help="honest records to fold one at a time, 0 to skip")
    ap.add_argument("--state-variants", type=int, default=16)
    ap.add_argument("--state-window", type=int, default=0)
    ap.add_argument("--device", default=None)
    # analyse phase
    ap.add_argument("--t", default="0.75,0.60,0.50,0.40,0.25")
    ap.add_argument("--k", default="1,2,4")
    ap.add_argument("--draws", type=int, default=200000,
                    help="bootstrap attempts per (population, k)")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--gate-header", default="llmc/btmmoe.h",
                    help="read W, K and the in-code t from here; empty to skip")
    ap.add_argument("--window", type=int, default=0, help="override W")
    ap.add_argument("--damp-bits", type=int, default=0, help="override K as a bit count")
    ap.add_argument("--minutes", default="",
                    help="per-strategy wall clock, e.g. honest=9.72,shortcut=2.59; "
                         "overrides the manifest")
    args = ap.parse_args()

    if args.phase == "score":
        score(args)
    else:
        analyse(args.outdir,
                [float(x) for x in args.t.split(",")],
                [int(x) for x in args.k.split(",")],
                args.draws, args.seed, args)


if __name__ == "__main__":
    main()
