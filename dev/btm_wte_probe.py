#!/usr/bin/env python3
"""Ask how much of the chain's held-out gain is wte growth rather than computation.

    hip-python dev/btm_wte_probe.py btm-trunk-state.bin
    hip-python dev/btm_wte_probe.py state-early.bin btm-trunk-state.bin

WHY. Achievable improvement per record decays to a floor, and the first explanation --
RESIDUAL INFLATION, that records only add to the stream so each new delta is diluted --
is dead. dev/btm_residual_profile.py measured the opposite: from state-early to record 17
the residual at the top of the stack SHRANK to 0.78x and the mean per-block added/x ROSE
to 1.36x. Blocks 2-7 write added/x of 0.46-0.71, so each one still moves about half the
magnitude of what is already there. Nothing is being drowned out.

What that measurement did show is a REBALANCE TOWARD THE EMBEDDING: wte grew 1.63x while
block 0's write halved (0.6378 -> 0.3201), lifting the embedding's share of the
post-block-0 stream from 4.4% to 14.3%, and the per-block writes became much more uniform
(spread 2.7x -> 1.4x). The chain moved work out of the stack and into wte.

That is worth suspecting, because wte is WEIGHT-TIED:

    logits = F.linear(self.hidden(idx, wte), wte)        # btm_train_torch.py:248

hidden is layer-normed, so its scale is pinned near 1 whatever the residual does, and
scaling wte by alpha scales the logits by about alpha. wte is therefore a softmax
TEMPERATURE as well as an embedding. A chain that grows it is partly just sharpening its
predictions -- which helps, then stops helping, then hurts. Decay to a floor is exactly
that curve, and it is indistinguishable from "the model ran out of things to learn"
unless you measure it.

TEST 1, the temperature sweep (needs one state). Rescale wte by alpha and re-measure the
held-out loss. A minimum at alpha = 1 means the temperature is already tuned and the
gains are real. A minimum at alpha > 1 means the chain is still walking up a temperature
gradient and some of its "learning" is that walk.

TEST 2, the gain decomposition (needs two states). Take the late state with ONLY wte
swapped back to the early one, and the early state with ONLY wte swapped forward. That
splits the total improvement into what the blocks learned and what wte's growth bought.

TEST 2 HAS A HARD PRECONDITION, and the first run of this script violated it: the two
states must share a genesis AND a record format. wte is the lm_head, so the final hidden
representation lives in whatever basis the blocks settled on; two trajectories pick
different bases, and swapping wte across them hands the model a readout it cannot use.
Run against state-early.bin -- the pre-wte stalled chain, whose wte is GENESIS wte and so
a random readout -- both cross-combinations scored 9.09 and 9.18 nats against ln(16384) =
9.70 for uniform, i.e. chance, and the shares came out negative. The script now refuses
to rule in that case instead of reporting a percentage of nonsense.

The marginal question -- how much is wte contributing NOW, at the tip, where the decay is
-- is better asked by training one record with the wte LoRA frozen at zero and comparing
its held-out gain against an unfrozen record on the same tip. That stays on one
trajectory and needs no basis swap.

No training, no gradients: this is forward passes over the fixed holdout set. LoRA factors
are zeroed, so it profiles the STATE. Note that every expert runs in every forward pass --
the committed subset only decides which ones get a LoRA wrapper (btm_train_torch.py:174)
-- so with the factors zeroed the result does not depend on the attempt seed.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import btm_train_torch as M                                   # noqa: E402


def build(params, g, dev):
    """A Trunk on these parameters with every LoRA delta zeroed."""
    rng = np.random.default_rng(1)
    sub = [sorted(rng.choice(g["MOE_E"], M.EXPERTS_PER_BLOCK, replace=False).tolist())
           for _ in range(g["TRUNK_LAYERS"])]
    gen = torch.Generator(device=dev).manual_seed(1)
    model = M.Trunk(g, params, None, sub, gen).to(dev)
    model.eval()
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, M.LoRA):
                m.A.zero_()
                m.B.zero_()
    return model


def wte_of(params, g):
    """The (V, C) view the Trunk wraps, so a swap covers the embedding and the lm_head."""
    return params[0].view(g["TRUNK_VOCAB"], g["TRUNK_CHANNELS"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("states", nargs="+", help="one state, or early and late")
    ap.add_argument("--params", default="llmc/btmtrunk_params.h")
    ap.add_argument("--corpus", default=os.environ.get(
        "BTM_CORPUS", "dev/data/edu_fineweb10B_16k/edu_fineweb16k_*.bin"))
    ap.add_argument("--alphas", default="0.7,0.8,0.9,1.0,1.1,1.25,1.5,2.0",
                    help="wte scale factors for the temperature sweep")
    ap.add_argument("--holdout", type=int, default=256,
                    help="windows; 256 matches the trainer's held-out estimate")
    ap.add_argument("--holdout-seed", type=int, default=7,
                    help="fixed, so every variant is scored on identical tokens")
    ap.add_argument("--seqlen", type=int, default=64, help="BTMC_LEAF_TOKENS")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    g = M.read_geometry(args.params)
    alphas = [float(a) for a in args.alphas.split(",")]
    print(f"device: {dev}")
    print("geometry: " + "  ".join(f"{k}={v}" for k, v in g.items()))

    data = M.Shards(args.corpus, dev)
    windows = data.holdout(args.holdout, args.seqlen, args.holdout_seed)
    print(f"scoring on {len(windows)} windows x {args.seqlen} tokens "
          f"(holdout seed {args.holdout_seed}) -- identical tokens for every variant\n")

    late_path = args.states[-1]
    p_late, t_late = M.load_state(late_path, g, dev)
    model = build(p_late, g, dev)
    w_late = wte_of(p_late, g)
    orig = w_late.clone()

    def loss_with(w):
        with torch.no_grad():
            model.wte.w0.copy_(w)
        return M.holdout_loss(model, windows, dev, args.chunk)

    # --- TEST 1: temperature sweep ----------------------------------------------------
    base = loss_with(orig)
    print(f"=== TEST 1  temperature sweep on {late_path}  (tip {t_late[:8].hex()}...)")
    print(f"  wte rms {float(orig.pow(2).mean()) ** 0.5:.6f}, "
          f"held-out at alpha=1: {base:.6f} nats\n")
    print("  alpha    held-out      vs alpha=1")
    rows = []
    for a in alphas:
        L = loss_with(orig * a)
        rows.append((a, L))
        print(f"  {a:5.2f}  {L:11.6f}  {base - L:+14.6f}")
    loss_with(orig)                                   # restore before test 2

    best_a, best_L = min(rows, key=lambda r: r[1])
    print(f"\n  best alpha {best_a:.2f} at {best_L:.6f} nats "
          f"({base - best_L:+.6f} vs alpha=1)")
    if abs(best_a - 1.0) < 1e-9:
        print("  TEMPERATURE IS TUNED: alpha=1 is the minimum, so wte's magnitude is")
        print("  already where it wants to be and the gains are not a temperature walk.")
    elif best_a > 1.0:
        print("  STILL CLIMBING: a plain rescale of wte beats the trained state. Part of")
        print("  what each record 'learns' is this gradient, which has a hard asymptote --")
        print("  compare the headroom above against a record's ~0.04 nat gate bar.")
    else:
        print("  OVERSHOT: wte is larger than the optimal temperature, so recent records")
        print("  have been paying to sharpen past the minimum.")

    if len(args.states) < 2:
        print("\nPass an early state too for TEST 2, the gain decomposition.")
        return 0

    # --- TEST 2: gain decomposition ---------------------------------------------------
    early_path = args.states[0]
    p_early, t_early = M.load_state(early_path, g, dev)
    w_early = wte_of(p_early, g).clone()

    late_blocks_early_wte = loss_with(w_early)
    loss_with(orig)
    del model, p_late
    if dev != "cpu":
        torch.cuda.empty_cache()

    model = build(p_early, g, dev)
    early_base = M.holdout_loss(model, windows, dev, args.chunk)
    early_blocks_late_wte = loss_with(orig)

    total = early_base - base
    from_wte = early_base - early_blocks_late_wte
    from_blocks = early_base - late_blocks_early_wte

    print(f"\n=== TEST 2  gain decomposition   "
          f"{os.path.basename(early_path)} ({t_early[:4].hex()}) -> "
          f"{os.path.basename(late_path)} ({t_late[:4].hex()})")
    print(f"  early state, early wte (baseline)       {early_base:11.6f} nats")
    print(f"  late  state, late  wte (current)        {base:11.6f} nats   "
          f"{total:+.6f} total")
    print(f"  late  state, EARLY wte                  {late_blocks_early_wte:11.6f} nats   "
          f"{from_blocks:+.6f} from the blocks")
    print(f"  early state, LATE  wte                  {early_blocks_late_wte:11.6f} nats   "
          f"{from_wte:+.6f} from wte alone")

    if total <= 0:
        print("\n  The late state is not better on this holdout -- the states are not a "
              "clean\n  early/late pair of one chain. Check they come from the same "
              "generation.")
        return 1

    # Refuse to rule on an incoherent split. A share can only be negative if swapping wte
    # made the model WORSE than the baseline it came from, which means the two states are
    # not on one trajectory -- and then neither share means anything. The first run of
    # this script hit exactly that and still printed a verdict, because the "blocks did
    # the work" branch tested from_wte < 0.25 * total, which a negative from_wte passes.
    if from_wte < 0 or from_blocks < 0:
        print(f"\n  INCOHERENT: a share came out negative ({from_wte:+.6f} from wte, "
              f"{from_blocks:+.6f}\n  from the blocks), so both cross-combinations are "
              f"worse than the baseline\n  they were built from. No verdict.")
        print("\n  The cause is almost always a mismatched readout basis. wte IS the "
              "lm_head,\n  so the final hidden representation has to live in the basis "
              "the blocks settled\n  on; two trajectories pick different bases, and "
              "swapping wte between them hands\n  the model a readout it cannot use. "
              f"Uniform on this vocab is "
              f"{float(np.log(g['TRUNK_VOCAB'])):.2f} nats --\n  compare the numbers "
              "above and see how close to chance they landed.")
        print("\n  For this test the two states must share a genesis AND a record format. "
              "An\n  early state from before type 0 existed has GENESIS wte by "
              "construction, which\n  is a random readout, and that is not a valid "
              "comparator for a chain that\n  trains wte. Regenerate the current chain's "
              "own genesis instead.")
        return 1

    print(f"\n  wte alone accounts for {100 * from_wte / total:.1f}% of the improvement, "
          f"the blocks for {100 * from_blocks / total:.1f}%")
    print("  (these need not sum to 100%: the two interact, and the residual is the "
          "interaction.)")
    if from_wte > 0.6 * total:
        print("\n  WTE DOMINATES. Most of what the chain bought is in one weight-tied")
        print("  matrix that doubles as a temperature. That is a finite resource, and it")
        print("  explains a decay to a floor without any capacity limit being reached.")
    elif from_wte < 0.25 * total:
        print("\n  THE BLOCKS DID THE WORK. wte growth is a side effect, not the source of")
        print("  the gains, and this hypothesis is dead too -- look at the recipe knobs")
        print("  (no lr schedule, rank 4, the frozen expert subset) instead.")
    else:
        print("\n  SPLIT. Both contribute materially; neither is the whole story.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
