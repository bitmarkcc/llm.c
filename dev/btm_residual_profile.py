#!/usr/bin/env python3
"""Measure the residual stream's magnitude per block, for one or more chain states.

    hip-python dev/btm_residual_profile.py btm-trunk-state.bin
    hip-python dev/btm_residual_profile.py state-early.bin btm-trunk-state.bin

WHY. Achievable improvement per record was measured decaying exponentially -- at a fixed
32.8M-token budget, +0.1276 at held-out base 8.118, +0.0555 at 7.920, +0.0321 at 7.785,
a clean e^(-4.13 dL). That is not the model running out of things to learn: held-out 7.79
is only 1.9 nats better than uniform on a 16k vocab.

The suspected mechanism is RESIDUAL INFLATION. A block reads the residual only through
F.layer_norm(x, ...), which divides out its scale, but writes to it by plain addition --
`x = x + attproj(...)` and `return x + out`. Records only ever ADD: nothing decays the
state and nothing renormalises it between records. So if ||x|| grows, each block's
contribution, and any new record's delta, is diluted relative to what is already there,
and the loss gets progressively harder to move while nothing looks broken.

The weight evidence that prompted this: across the same tips, the two matrices that WRITE
the residual grew far faster than the three that only READ it --

    attprojw  0.0054 -> 0.0130  (2.4x)   writes
    fcprojw   0.0056 -> 0.0205  (3.7x)   writes
    qkvw      0.0203 -> 0.0286  (1.4x)   reads
    fcw       0.0202 -> 0.0278  (1.4x)   reads
    routerw   0.0207 -> 0.0345  (1.7x)   reads

WHAT THIS MEASURES, and the control that makes it conclusive. Per block: the rms of x
going in, the rms of what the block adds, and their ratio. Records modify only types
4/6/10/12/16 -- wte, wpe and every LayerNorm are untouched -- so **the rms entering block
0 is identical in every state by construction**. If that column matches across states
while the later ones diverge, the growth is entirely the blocks' accumulated writes and
nothing else. If block 0's input differs, something is wrong with this script or with the
states, and the rest of the numbers mean nothing.

LoRA factors are zeroed, so this profiles the STATE, not any candidate record.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import btm_train_torch as M                                   # noqa: E402


def profile_state(path, g, args, windows, dev):
    """-> (per-block stats, embedding rms). Hooks each MoEBlock and accumulates sums of
    squares over all windows, so the rms is over every token of every window."""
    params, tip = M.load_state(path, g, dev)
    rng = np.random.default_rng(1)
    sub = [sorted(rng.choice(g["MOE_E"], M.EXPERTS_PER_BLOCK, replace=False).tolist())
           for _ in range(g["TRUNK_LAYERS"])]
    gen = torch.Generator(device=dev).manual_seed(1)
    model = M.Trunk(g, params, None, sub, gen).to(dev)
    model.eval()
    with torch.no_grad():                   # profile the STATE, not a candidate record
        for m in model.modules():
            if isinstance(m, M.LoRA):
                m.A.zero_()
                m.B.zero_()

    L = g["TRUNK_LAYERS"]
    acc = [{"in": 0.0, "add": 0.0, "n": 0} for _ in range(L)]

    def mk_hook(i):
        def hook(_mod, inputs, output):
            x_in = inputs[0].detach().double()
            x_out = output.detach().double()
            acc[i]["in"] += float(x_in.pow(2).sum())
            acc[i]["add"] += float((x_out - x_in).pow(2).sum())
            acc[i]["n"] += x_in.numel()
        return hook

    handles = [blk.register_forward_hook(mk_hook(i))
               for i, blk in enumerate(model.blocks)]
    try:
        with torch.no_grad():
            for i in range(0, len(windows), args.chunk):
                w = windows[i:i + args.chunk].to(dev)
                model.hidden(w[:, :-1])          # forward only; the loss is irrelevant
    finally:
        for h in handles:
            h.remove()

    rows = []
    for i, a in enumerate(acc):
        if a["n"] == 0:
            sys.exit("no tokens profiled -- empty holdout set?")
        r_in = (a["in"] / a["n"]) ** 0.5
        r_add = (a["add"] / a["n"]) ** 0.5
        rows.append((i, r_in, r_add, r_add / r_in if r_in else float("nan")))
    del model, params
    if dev != "cpu":
        torch.cuda.empty_cache()
    return rows, tip


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("states", nargs="+", help="one or more btm-trunk-state.bin files")
    ap.add_argument("--params", default="llmc/btmtrunk_params.h")
    ap.add_argument("--corpus", default=os.environ.get(
        "BTM_CORPUS", "dev/data/edu_fineweb10B_16k/edu_fineweb16k_*.bin"))
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--seqlen", type=int, default=64)
    ap.add_argument("--holdout-seed", type=int, default=7,
                    help="fixed, so every state is profiled on identical tokens")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    g = M.read_geometry(args.params)
    print(f"device: {dev}")
    print("geometry: " + "  ".join(f"{k}={v}" for k, v in g.items()))

    data = M.Shards(args.corpus, dev)
    windows = data.holdout(args.windows, args.seqlen, args.holdout_seed)
    print(f"profiling on {len(windows)} windows x {args.seqlen} tokens "
          f"(holdout seed {args.holdout_seed}) -- identical tokens for every state\n")

    results = []
    for path in args.states:
        rows, tip = profile_state(path, g, args, windows, dev)
        results.append((path, tip, rows))
        print(f"=== {path}   tip {tip[:8].hex()}...")
        print("  block   rms(x in)   rms(added)   added/x")
        for (i, r_in, r_add, ratio) in rows:
            print(f"  {i:<5d}  {r_in:10.4f}   {r_add:10.4f}   {ratio:8.3f}")
        print(f"  residual rms entering block 0: {rows[0][1]:.4f}"
              f"    leaving the last block: "
              f"{(rows[-1][1] ** 2 + rows[-1][2] ** 2) ** 0.5:.4f} (approx)\n")

    if len(results) < 2:
        print("Pass two states (early and current) to test the inflation hypothesis.")
        return 0

    # --- comparison -------------------------------------------------------------------
    (p0, t0, r0), (p1, t1, r1) = results[0], results[-1]
    print("=" * 70)
    print(f"COMPARISON   early {os.path.basename(p0)} ({t0[:4].hex()})"
          f"  ->  late {os.path.basename(p1)} ({t1[:4].hex()})")
    print("  block   rms(x) early    late   growth     added/x early    late   change")
    for (i, a_in, a_add, a_r), (_, b_in, b_add, b_r) in zip(r0, r1):
        print(f"  {i:<5d}  {a_in:11.4f} {b_in:7.4f} {b_in / a_in:7.2f}x"
              f"   {a_r:14.3f} {b_r:7.3f} {b_r / a_r:7.2f}x")

    ctrl = r1[0][1] / r0[0][1]
    print(f"\nCONTROL -- rms entering block 0 should be IDENTICAL (records never touch "
          f"wte/wpe):\n  early {r0[0][1]:.6f}   late {r1[0][1]:.6f}   ratio {ctrl:.6f}")
    if abs(ctrl - 1.0) > 1e-3:
        print("  *** THESE SHOULD MATCH. Something is wrong -- do not trust the rest.")
        return 1
    print("  matches, so any divergence below is the blocks' accumulated writes alone.")

    grow = (r1[-1][1] ** 2 + r1[-1][2] ** 2) ** 0.5 / (r0[-1][1] ** 2 + r0[-1][2] ** 2) ** 0.5
    dil = sum(b / a for (_, _, _, a), (_, _, _, b) in zip(r0, r1)) / len(r0)
    print(f"\nresidual at the top of the stack grew {grow:.2f}x")
    print(f"mean per-block added/x changed by     {dil:.2f}x")
    if grow > 1.3 and dil < 0.85:
        print("\nINFLATION CONFIRMED: the residual grew and every block's relative")
        print("contribution shrank in step. A record's delta is being diluted by the")
        print("magnitude already accumulated, which is a correctable drift rather than")
        print("the model saturating.")
    elif grow < 1.15:
        print("\nNOT INFLATION: the residual barely moved, so the decay in achievable")
        print("improvement has some other cause and this hypothesis is dead.")
    else:
        print("\nINCONCLUSIVE at this magnitude -- report the table.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
