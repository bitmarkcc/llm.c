"""GPU trainer for one trunk mining attempt: PyTorch trains, the C miner assembles.

WHY THIS EXISTS. train_gpt2_btm_trunk.c is plain C with OpenMP and has no GPU path --
neither does llm.c's CUDA, which implements the DENSE model and has no MoE router, experts
or LoRA. Measured on a 2013 Xeon, a record needs ~4M tokens to clear the gate reliably,
which is ~14 hours there and 1..7 minutes at 10 TFLOP/s. The design works on a GPU and
cannot work on a CPU, so the trainer has to move and the kernels are not worth porting.

WHAT MAKES THIS SAFE, and it is the whole reason a Python trainer is admissible at all: a
record carries int8 LoRA FACTORS, not a computation trace. Training determinism is
irrelevant -- quantization washes it out, and the verifier applies fixed integers in f32 on
CPU. So this may use any framework, any precision, any hardware, and need not agree with
the C code bit for bit. It only has to find factors that IMPROVE the loss the verifier
measures, which means the model it trains must be the same model STRUCTURALLY.

WHAT THIS DELIBERATELY DOES NOT DO. It does not quantize, assemble a record, compute a
corpus proof or chain a head. Every one of those is consensus format, lives in C, and has
exactly one implementation; a second copy here is the drift hazard llmc/btmtrunk_params.h
was created to remove. This writes raw f32 factors and stops.

    ./train_gpt2_btm_trunk "" 1                 # once, to produce btm-trunk-state.bin
    python dev/btm_train_torch.py --steps 2000 --batch 256
    BTM_FACTORS=btm-factors.bin ./train_gpt2_btm_trunk "" 1

ROCm NOTE (MI50 / gfx906): Vega 20 went to maintenance in ROCm 5.x and was dropped in
6.0, so stock wheels may not target it. Check `torch.cuda.is_available()` and
`torch.cuda.get_device_name(0)` before assuming; a gfx906 build may need
PYTORCH_ROCM_ARCH=gfx906 from source. --device cpu works for correctness testing.
"""
import argparse
import glob
import math
import os
import struct
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------------
# Geometry. MUST match llmc/btmtrunk_params.h -- parsed from it rather than restated,
# because two copies of the geometry is precisely the bug that header exists to prevent.

def read_geometry(path):
    want = {"MOE_E": None, "MOE_K": None, "MOE_H": None,
            "TRUNK_LAYERS": None, "TRUNK_CHANNELS": None,
            "TRUNK_HEADS": None, "TRUNK_VOCAB": None}
    for line in open(path):
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "#define" and parts[1] in want:
            if want[parts[1]] is None:          # first definition wins, as cpp does
                want[parts[1]] = int(parts[2])
    missing = [k for k, v in want.items() if v is None]
    if missing:
        sys.exit(f"{path}: could not find {missing}")
    return want

RANK = 4            # BTM2_RANK
MAX_SEQ_LEN = 1024  # the trunk's max_seq_len; wpe is sized for it
BASE_SEED = 20260718  # BTM2_BASE_SEED
EXPERTS_PER_BLOCK = 3  # TRUNK_EXPERTS_PER_BLOCK

# Tensor order of btmmoe_fill_param_sizes_h. The state blob is these 18 tensors
# concatenated in this order, which is what btmmoe_tensor_offsets computes as a prefix sum.
def param_sizes(g):
    L, C, E, H, V = (g["TRUNK_LAYERS"], g["TRUNK_CHANNELS"], g["MOE_E"],
                     g["MOE_H"], g["TRUNK_VOCAB"])
    return [
        V * C,            # 0  wte          (also the lm_head: weight-tied, no bias)
        MAX_SEQ_LEN * C,  # 1  wpe
        L * C,            # 2  ln1w
        L * C,            # 3  ln1b
        L * 3 * C * C,    # 4  qkvw
        L * 3 * C,        # 5  qkvb
        L * C * C,        # 6  attprojw
        L * C,            # 7  attprojb
        L * C,            # 8  ln2w
        L * C,            # 9  ln2b
        L * E * H * C,    # 10 fcw      [L][E][H][C]
        L * E * H,        # 11 fcb
        L * E * C * H,    # 12 fcprojw  [L][E][C][H]
        L * E * C,        # 13 fcprojb
        C,                # 14 lnfw
        C,                # 15 lnfb
        L * E * C,        # 16 routerw  [L][E][C]
        L * E,            # 17 routerb
    ]


def load_state(path, g, device):
    """btm-trunk-state.bin is a 32-byte tip hash followed by the raw f32 parameters."""
    sizes = param_sizes(g)
    total = sum(sizes)
    want = 32 + total * 4
    have = os.path.getsize(path)
    if have != want:
        sys.exit(f"{path}: {have} bytes, expected {want} for this geometry "
                 f"({total:,} params). Wrong geometry, or a stale cache from another one "
                 f"-- delete it and re-run the C miner once.")
    with open(path, "rb") as f:
        tip = f.read(32)
        flat = np.frombuffer(f.read(), dtype=np.float32)
    out, off = [], 0
    for n in sizes:
        out.append(torch.from_numpy(flat[off:off + n].copy()).to(device))
        off += n
    return out, tip


# ---------------------------------------------------------------------------------
# The model. Structurally identical to gpt2_forward in eval_gpt2_btm_trunk_f32.c:
# pre-LN blocks, causal attention, the FFN replaced by a top-k MoE, final LN, and an
# lm_head weight-tied to wte with no bias.

class LoRA(nn.Module):
    """W_eff = W_frozen + A @ B, with A (out, r) and B (r, in).

    That orientation is not a choice: btm2_apply_lora_int8 computes
    W[oc][ic] += sum_j A[oc*r + j] * B[j*in + ic], so A is row-major (out, r) and B is
    row-major (r, in). The C miner inits A ~ N(0, 0.02) and B to ZERO, which is what makes
    the delta start at exactly zero -- the first step cannot perturb the base model.
    """

    def __init__(self, w_frozen, r, gen):
        super().__init__()
        out_dim, in_dim = w_frozen.shape
        self.register_buffer("w0", w_frozen, persistent=False)
        self.A = nn.Parameter(torch.empty(out_dim, r, device=w_frozen.device)
                              .normal_(0.0, 0.02, generator=gen))
        self.B = nn.Parameter(torch.zeros(r, in_dim, device=w_frozen.device))

    def weight(self):
        return self.w0 + self.A @ self.B


class Frozen(nn.Module):
    """A weight with no delta. Held as a buffer so it never reaches the optimizer."""

    def __init__(self, w):
        super().__init__()
        self.register_buffer("w0", w, persistent=False)

    def weight(self):
        return self.w0


class MoEBlock(nn.Module):
    def __init__(self, g, layer, params, offs, experts, gen):
        super().__init__()
        L, C, E, H = g["TRUNK_LAYERS"], g["TRUNK_CHANNELS"], g["MOE_E"], g["MOE_H"]
        self.C, self.E, self.H, self.K = C, E, H, g["MOE_K"]
        self.NH = g["TRUNK_HEADS"]

        def slice_of(idx, shape):
            per = params[idx].numel() // L
            return params[idx][layer * per:(layer + 1) * per].view(*shape)

        self.ln1w, self.ln1b = slice_of(2, (C,)), slice_of(3, (C,))
        self.ln2w, self.ln2b = slice_of(8, (C,)), slice_of(9, (C,))
        self.qkvb, self.attprojb = slice_of(5, (3 * C,)), slice_of(7, (C,))
        self.fcb = slice_of(11, (E, H))
        self.fcprojb = slice_of(13, (E, C))
        self.routerb = slice_of(17, (E,))

        # The three dense matrices always carry a delta (types 4, 6, 16).
        self.qkvw = LoRA(slice_of(4, (3 * C, C)), RANK, gen)
        self.attprojw = LoRA(slice_of(6, (C, C)), RANK, gen)
        self.routerw = LoRA(slice_of(16, (E, C)), RANK, gen)

        # Experts: only the committed subset carries a delta (types 10, 12).
        fcw = slice_of(10, (E, H, C))
        fcprojw = slice_of(12, (E, C, H))
        self.fcw = nn.ModuleList(
            [LoRA(fcw[e], RANK, gen) if e in experts else Frozen(fcw[e]) for e in range(E)])
        self.fcprojw = nn.ModuleList(
            [LoRA(fcprojw[e], RANK, gen) if e in experts else Frozen(fcprojw[e])
             for e in range(E)])

    def forward(self, x):
        B, T, C = x.shape
        h = F.layer_norm(x, (C,), self.ln1w, self.ln1b)
        qkv = F.linear(h, self.qkvw.weight(), self.qkvb)
        q, k, v = qkv.split(C, dim=2)
        hd = C // self.NH
        q, k, v = (t.view(B, T, self.NH, hd).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, C)
        x = x + F.linear(a, self.attprojw.weight(), self.attprojb)

        h = F.layer_norm(x, (C,), self.ln2w, self.ln2b)
        logits = F.linear(h, self.routerw.weight(), self.routerb)
        # btmmoe_topk_gates: take the top K, then softmax over ONLY those. The C code
        # sorts the selected ascending before the softmax; softmax is permutation
        # invariant over the gate-expert pairing, so the set is all that matters.
        gv, gi = torch.topk(logits, self.K, dim=-1)
        gates = torch.softmax(gv, dim=-1)

        out = torch.zeros_like(h)
        # Dense-per-expert dispatch: every expert processes every token and the gate is
        # zero where it was not selected. Wasteful at E=16 but it keeps the whole batch in
        # one matmul per expert, which is what a GPU wants; a gather/scatter dispatch is
        # the optimisation if E grows.
        #
        # The skip below is CPU-ONLY ON PURPOSE. bool() on a device tensor forces a
        # device-to-host sync, and this loop would do E of them per block -- 128 per
        # forward pass at L=8, E=16 -- which serialises the whole pipeline. It also earns
        # nothing at GPU batch sizes: across B*T tokens each picking K of E experts, every
        # expert is selected by somebody long before B*T reaches the thousands, so the
        # branch never fires while still paying for every sync. On CPU with B=4 it does
        # fire, and there a sync is free.
        cheap_skip = h.device.type == "cpu"
        for e in range(self.E):
            w = (gates * (gi == e)).sum(-1, keepdim=True)
            if cheap_skip and not bool((w > 0).any()):
                continue
            fh = F.gelu(F.linear(h, self.fcw[e].weight(), self.fcb[e]), approximate="tanh")
            out = out + w * F.linear(fh, self.fcprojw[e].weight(), self.fcprojb[e])
        return x + out


class Trunk(nn.Module):
    def __init__(self, g, params, offs, sub, gen, wte_rank=None):
        super().__init__()
        self.g = g
        C, V = g["TRUNK_CHANNELS"], g["TRUNK_VOCAB"]
        # wte carries a delta now (record type 0). It is weight-tied, so one delta
        # moves both the input embedding and the lm_head -- which is the point: it is the
        # only parameter that can say what a token looks like at the OUTPUT.
        #
        # wte_rank lets that one entry carry a rank of its own (see --wte-rank). The
        # verifier always permitted it -- all four apply sites read `int r = e[3]` per
        # entry and enforce no uniform rank -- and factor file v2 plus the miner now carry
        # it too, so such a record mines normally. Default None keeps the uniform
        # behaviour, so existing callers (btm_residual_profile.py, btm_wte_probe.py) are
        # unaffected.
        self.wte_rank = RANK if wte_rank is None else wte_rank
        self.wte = LoRA(params[0].view(V, C), self.wte_rank, gen)
        self.register_buffer("wpe", params[1].view(MAX_SEQ_LEN, C), persistent=False)
        self.register_buffer("lnfw", params[14].view(C), persistent=False)
        self.register_buffer("lnfb", params[15].view(C), persistent=False)
        self.blocks = nn.ModuleList(
            [MoEBlock(g, l, params, offs, sub[l], gen) for l in range(g["TRUNK_LAYERS"])])

    def hidden(self, idx, wte=None):
        if wte is None:
            wte = self.wte.weight()
        B, T = idx.shape
        x = wte[idx] + self.wpe[:T]
        for blk in self.blocks:
            x = blk(x)
        return F.layer_norm(x, (x.shape[-1],), self.lnfw, self.lnfb)

    def forward(self, idx, targets):
        wte = self.wte.weight()         # materialise once: used at BOTH ends (tied)
        logits = F.linear(self.hidden(idx, wte), wte)
        return mean_cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))

    def per_window_loss(self, idx, targets):
        """Mean loss for EACH sequence separately, shape (B,).

        The gate is scored on a single 64-token window, so what decides pass or fail is
        not the mean improvement but the spread across windows. Nothing else here can
        measure that."""
        wte = self.wte.weight()
        logits = F.linear(self.hidden(idx, wte), wte)
        logp = F.log_softmax(logits, dim=-1)
        nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return nll.mean(dim=1)


def mean_cross_entropy(logits, targets):
    """Mean cross-entropy, spelled WITHOUT F.cross_entropy.

    F.cross_entropy is log_softmax followed by nll_loss, and nll_loss's HIP kernel dies
    with hipErrorIllegalState on the ROCm 6.3.3 / torch 2.14 / gfx906 build this was
    brought up on. Not a size effect and nothing to do with this model: 128 rows of
    random logits with no model attached is enough to kill it, and the serialized-kernel
    traceback lands in at::_ops::nll_loss_forward.

    log_softmax then gather is the same arithmetic -- identical to cross_entropy for
    reduction='mean' with no class weights, no ignore_index and no label smoothing --
    and uses only kernels that work. It also runs on CPU, so there is one code path.

    Costs one extra (rows, V) tensor for the log-probabilities, which at B=256, T=64,
    V=16384 is 1 GiB and is the thing to watch when raising --batch.
    """
    logp = F.log_softmax(logits, dim=-1)
    return -logp.gather(1, targets.unsqueeze(1)).squeeze(1).mean()


# ---------------------------------------------------------------------------------
# Data. The shards are llm.c .bin: 256 int32 header (magic 20240520, version 1, ntok)
# then uint16 tokens.

# The tail of every shard is reserved for held-out evaluation and batches() never walks
# into it. Without this the held-out windows overlap the training walk and the generalisation
# estimate is optimistic for the one reason that matters here -- it would hide exactly the
# over-training we are trying to detect.
HOLDOUT_FRAC = 0.2


class Shards:
    def __init__(self, pattern, device):
        self.files = sorted(glob.glob(pattern))
        if not self.files:
            sys.exit(f"no corpus shards match {pattern!r}")
        self.device = device

    def _load(self, path):
        header = np.fromfile(path, dtype=np.int32, count=256)
        if header[0] != 20240520 or header[1] != 1:
            sys.exit(f"{path}: not an llm.c .bin shard")
        return np.fromfile(path, dtype=np.uint16, offset=1024)

    def batches(self, B, T, steps, seed):
        """NOTE the walk is SEQUENTIAL from a random start -- pos advances by B*T and only
        re-randomises when the training region runs out. That is normal for LM training,
        but it means the per-step loss printed during a run tracks document difficulty as
        much as the model, so it must NOT be read as a learning curve. Use the held-out
        numbers for that."""
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(self.files))
        fi = 0
        toks, pos, limit = None, 0, 0
        for _ in range(steps):
            need = B * T + 1
            while toks is None or pos + need > limit:
                toks = self._load(self.files[order[fi % len(order)]])
                fi += 1
                limit = int(len(toks) * (1.0 - HOLDOUT_FRAC))
                pos = int(rng.integers(0, max(1, limit - need)))
            buf = torch.from_numpy(toks[pos:pos + need].astype(np.int64))
            pos += B * T
            x = buf[:-1].view(B, T).to(self.device, non_blocking=True)
            y = buf[1:].view(B, T).to(self.device, non_blocking=True)
            yield x, y

    def holdout(self, n, T, seed):
        """n windows of T+1 tokens from the RESERVED tail. Fixed seed, so every run in a
        sweep is scored on exactly the same tokens and the comparison is apples to apples.

        n*T predictions instead of the verifier's 63: at n=256, T=64 that is 16,128, which
        cuts the standard error by ~16x. The verifier's own window is one 63-token sample
        and is far too noisy to tune a trainer against."""
        rng = np.random.default_rng(seed)
        out = []
        per = max(1, (n + len(self.files) - 1) // len(self.files))
        for path in self.files:
            toks = self._load(path)
            lo = int(len(toks) * (1.0 - HOLDOUT_FRAC))
            hi = len(toks) - (T + 1)
            for _ in range(per):
                if hi <= lo or len(out) >= n:
                    break
                p = int(rng.integers(lo, hi))
                out.append(toks[p:p + T + 1].astype(np.int64))
            if len(out) >= n:
                break
        if not out:
            sys.exit("no held-out windows available -- shards too short?")
        return torch.from_numpy(np.stack(out))


@torch.no_grad()
def holdout_loss(model, windows, dev, chunk=64):
    """Mean loss over the held-out windows. Every window has the same prediction count,
    so a plain mean over equal-size chunks is the right weighting."""
    was_training = model.training
    model.eval()
    total, seen = 0.0, 0
    for i in range(0, len(windows), chunk):
        w = windows[i:i + chunk].to(dev)
        total += model(w[:, :-1], w[:, 1:]).item() * w.shape[0]
        seen += w.shape[0]
    if was_training:
        model.train()
    return total / seen


def lr_at(step, steps, peak, sched, warmup_frac, final_frac):
    """The learning rate for `step`: linear warmup to `peak`, then decay towards
    `final_frac * peak` over the remaining steps.

    WHY THIS EXISTS. Until 2026-12-18 this trainer ran a constant lr and the delta it
    wrote was the parameter state at whatever step the budget ran out on. That endpoint is
    a random draw, not a converged point, and the log of records 17-21 is the measurement:

      * within a run, the sampled training loss has sd 0.226 nats -- 5.7x the gate's
        ~0.040 bar. One step's position in that spread dominates the record's quality.
      * the five 8000-step attempts at seed 1 produced held-out gains of +0.0370, +0.0441,
        -0.1545, -0.0017, +0.0117. TWO OF FIVE WERE NEGATIVE: the delta made the model
        worse, after 36 minutes of GPU.
      * record 19 attempt 1 had the LOWEST final training loss in the whole run (4.7351,
        0.33 below its own run mean) and the WORST held-out delta (-0.154). Lowest
        training loss, worst record. That is stopping on a lucky minibatch and nothing
        else, and no amount of rank or step budget fixes it.

    Decaying to zero makes the endpoint the centre of the basin rather than a point in it.
    That matters here more than in ordinary training because the gate is an unbiased but
    NOISY estimator of a delta's worth -- sd 0.0273 nats against a bar near 0.0396, so a
    +0.040 delta is a coin flip and a +0.060 delta passes 77% of the time. Narrowing the
    held-out distribution converts directly into pass rate, and killing the negative draws
    recovers the ~40% of 8000-step attempts that were being thrown away.

    Warmup is short (2% by default) and is there for the LoRA B factors, which start at
    zero: the first steps carry no signal through them and a full-rate Adam step on a zero
    product is pure noise injection into A.

    NOT A CONSENSUS CHANGE. The trainer is off-consensus by construction -- a record
    carries int8 factors, not a trace of how they were found (see the note above
    btm_factors_open in train_gpt2_btm_trunk.c). Records 0-20 stay valid; they were simply
    mined with `--lr-schedule constant`, which is still available to reproduce them."""
    w = max(1, int(round(warmup_frac * steps))) if warmup_frac > 0 else 0
    if step < w:
        return peak * (step + 1) / w
    if sched == "constant":
        return peak
    t = (step - w) / max(1, steps - w)            # 0 at the end of warmup, ->1 at the last
    f = 1.0 - t if sched == "linear" else 0.5 * (1.0 + math.cos(math.pi * t))
    return peak * (final_frac + (1.0 - final_frac) * f)


def delta_report(model, g, sub, wte_rank=None):
    """Delta magnitude against the weights it perturbs, per matrix type.

    Adam moves each parameter by about `lr` per step almost independently of gradient
    scale, so the INTEGRAL of the lr over the run -- not the token count -- bounds this
    ratio, and batch raises the token count without raising it. Under the default cosine
    schedule that integral is about steps*lr/2, so the same `--steps` and `--lr` now
    produce roughly half the ratio a constant-lr run did; compare these rows only within
    one schedule.

    DO NOT read a large ratio as over-training. Measured on the reserved held-out set,
    improvement rises monotonically through 208% (60 steps -0.004, 480 +0.063, 960 +0.163,
    2000 +0.226), so a rank-4 delta exceeding the weights it perturbs still generalises --
    it only occupies a 4-dimensional subspace, which is why it can be large in norm
    without replacing the model. This report is here to characterise a run, not to
    condemn one.

    DO NOT compare the fcw/fcprojw base rms across runs with different seeds. entry_list
    carries only the COMMITTED experts, so those two rows average over whichever 3-of-16
    the seed picked, and a different subset is a different number. The dense rows (wte,
    qkvw, attprojw, routerw) are seed-independent and do compare. A growth figure of
    "fcprojw 0.005001 -> 0.028944, 5.79x" was once quoted from two runs with unequal
    subsets and was not a measurement of anything."""
    names = {0: "wte", 4: "qkvw", 6: "attprojw", 10: "fcw", 12: "fcprojw",
             16: "routerw"}
    agg = {}
    with torch.no_grad():
        for (t, _, _, _, _), mod in lora_modules(model, entry_list(g, sub), RANK,
                                                 wte_rank):
            b = float(mod.w0.double().pow(2).mean().sqrt())
            d = float((mod.A @ mod.B).double().pow(2).mean().sqrt())
            agg.setdefault(t, []).append((b, d))
    print("\ndelta vs base weights (a ratio near 100% means over-trained):")
    worst = 0.0
    for t in sorted(agg):
        mb = sum(b for b, _ in agg[t]) / len(agg[t])
        md = sum(d for _, d in agg[t]) / len(agg[t])
        worst = max(worst, md / mb)
        print(f"  {names[t]:<10} base rms {mb:.6f}  delta rms {md:.6f}  ratio {md / mb:7.1%}")
    return worst


# ---------------------------------------------------------------------------------
# Factor file. Carries the expert SELECTION as well as the factors, because which experts
# a record commits is the miner's free choice (the record commits values, not the
# selection procedure) -- so the choice has to travel from whoever made it to whoever
# writes the entries. The C side validates every dimension against its own geometry
# before trusting a byte of this.
#
#   magic "BTMF" | version u32 | L u32 | n_mat u32 | r u32
#   n_mat x { type u8, layer u8, expert i16, out u32, in u32, rank u32 }
#   f32 A concatenated in entry order
#   f32 B concatenated in entry order
#
# VERSION 2 ADDED THE PER-ENTRY RANK. Version 1 carried one rank for the whole file and
# the C miner required it to equal BTM2_RANK, which made a mixed-rank record impossible
# to assemble even though the verifier has always permitted one -- every apply site reads
# `int r = e[3]` from the entry itself. The header's r is now only the file's
# representative rank, kept for the miner's printout; the per-entry rank is authoritative
# and the miner adopts it, so the rank allocation is the trainer's to decide.

FACTOR_MAGIC = b"BTMF"
FACTOR_VERSION = 2


def read_factors(path):
    """Inverse of write_factors. Only needed for --eval-window: the normal flow never
    reads a factor file back, the C miner does."""
    with open(path, "rb") as f:
        if f.read(4) != FACTOR_MAGIC:
            sys.exit(f"{path}: not a factor file")
        ver, L, n_mat, r = struct.unpack("<IIII", f.read(16))
        if ver != FACTOR_VERSION:
            sys.exit(f"{path}: version {ver}, expected {FACTOR_VERSION}")
        entries, ranks = [], []
        for _ in range(n_mat):
            t, l, e, o, i, er = struct.unpack("<BBhIII", f.read(16))
            entries.append((t, l, e, o, i))      # 5-tuple: sub_from_entries unpacks this
            ranks.append(er)
        # The per-entry rank is authoritative; the header's is representative only. This
        # reader and its consumers (--eval-window, --gate-stats) slice A and B with ONE
        # stride, so refuse a mixed-rank file rather than mis-slice it. Mining does not
        # come through here -- the C miner reads the file itself -- so a mixed-rank
        # record can still be built and scored; only these diagnostics are limited.
        if len(set(ranks)) != 1:
            sys.exit(f"{path}: mixed ranks {sorted(set(ranks))}. read_factors slices A "
                     f"and B with a single stride; teach it a per-entry stride before "
                     f"evaluating a mixed-rank file this way.")
        r = ranks[0]
        nA = sum(o * r for (_, _, _, o, _) in entries)
        nB = sum(r * i for (_, _, _, _, i) in entries)
        A = np.fromfile(f, dtype=np.float32, count=nA)
        B = np.fromfile(f, dtype=np.float32, count=nB)
    if A.size != nA or B.size != nB:
        sys.exit(f"{path}: short read ({A.size}/{nA} A, {B.size}/{nB} B)")
    return L, r, entries, A, B


def sub_from_entries(entries, L):
    """Recover the expert selection from the type-10 entries, the way the C side does."""
    sub = [[] for _ in range(L)]
    for (t, l, e, _, _) in entries:
        if t == 10:
            sub[l].append(e)
    return [sorted(s) for s in sub]


def lora_modules(model, entries, r, wte_rank=None):
    """Walk the entry list and yield (entry, module) pairs, asserting shapes agree.

    wte_rank overrides the expected rank for type 0 only, so a --wte-rank probe can still
    be walked for reporting. Leave it None and every entry is checked against r.
    """
    for (t, l, e, out_dim, in_dim) in entries:
        if t == 0:
            mod = model.wte                  # no layer; see entry_list
            want = r if wte_rank is None else wte_rank
        else:
            blk = model.blocks[l]
            mod = (blk.fcw[e] if t == 10 else blk.fcprojw[e] if t == 12
                   else {4: blk.qkvw, 6: blk.attprojw, 16: blk.routerw}[t])
            want = r
        if tuple(mod.A.shape) != (out_dim, want) or tuple(mod.B.shape) != (want, in_dim):
            sys.exit(f"entry (t={t} l={l} e={e}) is {out_dim}x{in_dim} at rank {want} in "
                     f"the file but A{tuple(mod.A.shape)} B{tuple(mod.B.shape)} here")
        yield (t, l, e, out_dim, in_dim), mod


@torch.no_grad()
def gate_stats(model, windows, dev, entries, A, Bf, r, shift, chunk=64):
    """Per-window improvement distribution, and the fraction of windows this record would
    PASS the gate on.

    The gate is `improvement >= base_loss * 2^-shift` evaluated on ONE 64-token window
    whose index derives from the record's delta bytes -- so from the miner's side the
    window is a fair coin drawn after the deltas are fixed. The pass fraction here IS the
    probability that an honest record of this quality is accepted. A mean improvement far
    above the threshold means nothing if the per-window spread is comparable.
    """
    loras = [m for m in model.modules() if isinstance(m, LoRA)]
    saved = [(m.A.clone(), m.B.clone()) for m in loras]

    def run():
        out = []
        for i in range(0, len(windows), chunk):
            w = windows[i:i + chunk].to(dev)
            out.append(model.per_window_loss(w[:, :-1], w[:, 1:]).cpu())
        return torch.cat(out)

    for m in loras:
        m.A.zero_()
        m.B.zero_()
    base = run()

    ia = ib = 0
    for (_, _, _, out_dim, in_dim), mod in lora_modules(model, entries, r):
        na, nb = out_dim * r, r * in_dim
        mod.A.copy_(torch.from_numpy(A[ia:ia + na].reshape(out_dim, r)).to(dev))
        mod.B.copy_(torch.from_numpy(Bf[ib:ib + nb].reshape(r, in_dim)).to(dev))
        ia += na
        ib += nb
    delta = run()

    for m, (a, b) in zip(loras, saved):
        m.A.copy_(a)
        m.B.copy_(b)

    imp = (base - delta).double()
    need = base.double() / (2.0 ** shift)
    passes = (imp >= need)
    q = torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], dtype=torch.float64)

    print(f"\nper-window gate statistics over {len(windows)} windows "
          f"(gate shift {shift}, threshold = base / {2 ** shift})")
    print(f"  base loss        mean {base.mean():.6f}  sd {base.std():.6f}")
    print(f"  improvement      mean {imp.mean():+.6f}  sd {imp.std():.6f}")
    print(f"  threshold        mean {need.mean():+.6f}")
    print("  improvement quantiles  "
          + "  ".join(f"p{int(p * 100)} {v:+.4f}"
                      for p, v in zip(q.tolist(), torch.quantile(imp, q).tolist())))
    frac = passes.double().mean().item()
    print(f"  PASS FRACTION    {frac:.1%}  ({int(passes.sum())}/{len(windows)} windows)")
    se = imp.std().item() / len(windows) ** 0.5
    print(f"  mean improvement standard error over this many windows: {se:.6f}")
    print(f"\n  A single-window gate accepts this record {frac:.0%} of the time. The mean"
          f"\n  improvement is {imp.mean():+.4f} against a threshold of {need.mean():+.4f};"
          f" the per-window sd"
          f"\n  is {imp.std():.4f}, so the spread{'  DOMINATES' if imp.std() > abs(imp.mean() - need.mean()) else ' is smaller than'}"
          f" the margin.")
    return frac


def eval_window(g, params, path, factors_path, dev, seed):
    """Evaluate ONE 64-token window at zero delta and, optionally, with factors loaded.

    This exists to answer a question nothing else can: does this model compute the same
    thing the C verifier does? Run the same tokens through both and compare, and a
    disagreement localises to either the BASE FORWARD or how the delta is APPLIED. A
    trainer whose loss falls while the verifier's rises is exactly the case it separates.

    TAKE THE TOKENS FROM THE VERIFIER'S OWN OUTPUT, not from a window index. The verifier
    now scores BTM_GATE_K windows and prints each one's token ids as `window N inputs:`
    along with a per-window `base loss window N` and `val loss window N`, then the mean of
    each. Paste one window's ids into a file and compare against that window's pair of
    figures, not against the mean -- and not against `DIAG base`/`float-delta`, which the
    MINER prints over all k windows averaged.

    An index would not help even if this took one: the window is no longer a function of
    the record's delta bytes but of the beacon, the hash of the block that confirmed the
    record's commitment (llmc/btmcorpus.h), so it cannot be derived from the record alone.
    """
    toks = [int(t) for t in open(path).read().split()]
    if len(toks) < 2:
        sys.exit(f"{path}: need at least 2 token ids, got {len(toks)}")
    print(f"window: {path}, {len(toks)} tokens -> {len(toks) - 1} predictions")

    if factors_path:
        fL, fr, entries, A, B = read_factors(factors_path)
        if fL != g["TRUNK_LAYERS"] or fr != RANK:
            sys.exit(f"{factors_path}: L={fL} r={fr}, this build is "
                     f"L={g['TRUNK_LAYERS']} r={RANK}")
        sub = sub_from_entries(entries, fL)
        print(f"factors: {factors_path}, {len(entries)} entries, experts {sub}")
    else:
        entries = None
        rng = np.random.default_rng(seed)
        sub = [sorted(rng.choice(g["MOE_E"], EXPERTS_PER_BLOCK, replace=False).tolist())
               for _ in range(g["TRUNK_LAYERS"])]

    gen = torch.Generator(device=dev).manual_seed(seed)
    model = Trunk(g, params, None, sub, gen).to(dev)
    model.eval()
    x = torch.tensor(toks[:-1], dtype=torch.long, device=dev).unsqueeze(0)
    y = torch.tensor(toks[1:], dtype=torch.long, device=dev).unsqueeze(0)

    # A is random at init but B is zero, so the delta is EXACTLY zero -- zeroing both
    # anyway so the claim does not depend on that.
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoRA):
                m.A.zero_()
                m.B.zero_()
        base = model(x, y).item()
    print(f"\n  zero-delta loss  {base:.6f}    <-- compare with the verifier's DIAG base")

    if entries is not None:
        ia = ib = 0
        with torch.no_grad():
            for (_, _, _, out_dim, in_dim), mod in lora_modules(model, entries, fr):
                na, nb = out_dim * fr, fr * in_dim
                mod.A.copy_(torch.from_numpy(A[ia:ia + na].reshape(out_dim, fr)).to(dev))
                mod.B.copy_(torch.from_numpy(B[ib:ib + nb].reshape(fr, in_dim)).to(dev))
                ia += na
                ib += nb
            delta = model(x, y).item()
        print(f"  with-factors     {delta:.6f}    <-- compare with the verifier's "
              f"DIAG float-delta")
        print(f"  improvement      {base - delta:+.8f}  (positive = better)")

    print("\nReading the comparison:")
    print("  both match the verifier  -> forward AND apply agree; look elsewhere")
    print("  base matches, delta not  -> the delta is applied differently here")
    print("  base does not match      -> the base forward differs; bisect the blocks")


def entry_list(g, sub):
    """Canonical entry order, matching gpt2_train_trunk: wte(0) ONCE, then per layer
    qkvw(4), attprojw(6), routerw(16), then each committed expert in ascending slot order
    as (fcw 10, fcprojw 12).

    wte is first and has no layer -- its entry carries layer 0 by convention, which the C
    side enforces (btmmoe_lora_base rejects a nonzero layer on type 0).
    """
    L, C, E, H = g["TRUNK_LAYERS"], g["TRUNK_CHANNELS"], g["MOE_E"], g["MOE_H"]
    out = [(0, 0, -1, g["TRUNK_VOCAB"], C)]
    for l in range(L):
        out.append((4, l, -1, 3 * C, C))
        out.append((6, l, -1, C, C))
        out.append((16, l, -1, E, C))
        for e in sub[l]:
            out.append((10, l, e, H, C))
            out.append((12, l, e, C, H))
    return out


def write_factors(path, g, sub, model, wte_rank=None):
    entries = entry_list(g, sub)
    A_parts, B_parts, ranks = [], [], []
    # lora_modules is the single entry -> module mapping and asserts the shapes, so the
    # writer and the readers cannot drift apart. The rank comes from the module itself
    # rather than from RANK, so whatever the model was actually built with is what gets
    # written -- a --wte-rank run cannot silently emit a file claiming rank 4.
    for (t, l, e, out_dim, in_dim), mod in lora_modules(model, entries, RANK, wte_rank):
        r = mod.A.shape[1]
        if not 1 <= r <= 255:
            sys.exit(f"entry (t={t} l={l} e={e}) has rank {r}; the record carries a rank "
                     f"in one byte, so it must be 1..255")
        ranks.append(r)
        A_parts.append(mod.A.detach().float().cpu().numpy().ravel())
        B_parts.append(mod.B.detach().float().cpu().numpy().ravel())
    with open(path, "wb") as f:
        f.write(FACTOR_MAGIC)
        # The header rank is representative only (the miner prints it); per entry below
        # is authoritative. RANK is the right representative because it is what every
        # entry but a deliberately widened one carries.
        f.write(struct.pack("<IIII", FACTOR_VERSION, g["TRUNK_LAYERS"], len(entries), RANK))
        for (t, l, e, out_dim, in_dim), r in zip(entries, ranks):
            f.write(struct.pack("<BBhIII", t, l, e, out_dim, in_dim, r))
        np.concatenate(A_parts).astype(np.float32).tofile(f)
        np.concatenate(B_parts).astype(np.float32).tofile(f)
    return len(entries), sum(a.size for a in A_parts), sum(b.size for b in B_parts)


# ---------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="llmc/btmtrunk_params.h")
    ap.add_argument("--state", default="btm-trunk-state.bin")
    ap.add_argument("--corpus", default=os.environ.get(
        "BTM_CORPUS", "dev/data/edu_fineweb10B_16k/edu_fineweb16k_*.bin"))
    ap.add_argument("--out", default="btm-factors.bin")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64, help="B; the GPU lever, see --help")
    ap.add_argument("--seqlen", type=int, default=64, help="T")
    ap.add_argument("--lr", type=float, default=1e-3, help="PEAK lr; see --lr-schedule")
    ap.add_argument("--lr-schedule", choices=("cosine", "linear", "constant"),
                    default="cosine",
                    help="cosine (default) and linear decay from --lr towards "
                         "--lr-final-frac; constant reproduces the pre-2026-12-18 recipe "
                         "that mined records 0-20. A constant lr makes the written delta "
                         "the parameter state at a random step: two of five 8000-step "
                         "attempts on records 17-21 came out NEGATIVE, and the attempt "
                         "with the lowest final training loss produced the worst record. "
                         "See lr_at()")
    ap.add_argument("--lr-final-frac", type=float, default=0.0,
                    help="decay target as a fraction of --lr (default 0.0, i.e. to zero)")
    ap.add_argument("--warmup", type=float, default=0.02,
                    help="fraction of --steps spent warming up linearly to --lr. The LoRA "
                         "B factors start at zero, so the first steps push no signal "
                         "through them and a full-rate Adam step only injects noise into A")
    ap.add_argument("--freeze-wte", action="store_true",
                    help="ablation: pin wte's delta at zero, to measure how much of a "
                         "record's gain is the embedding/lm_head rather than the blocks. "
                         "The record still carries a zeroed type 0 entry, so its size, "
                         "gas and proof count are unchanged -- compare against an "
                         "unfrozen run on the same tip and step budget")
    ap.add_argument("--wte-rank", type=int, default=None,
                    help=f"probe: give wte's entry a rank of its own instead of "
                         f"BTM2_RANK={RANK}. wte gets the LEAST relative freedom of any "
                         f"matrix in the record (0.545%% of its 12.58M weights at rank 4) "
                         f"and supplies about two thirds of a record's gain, so it may be "
                         f"rank-starved: measured +0.037762 held-out at wte rank 16 "
                         f"against +0.015655 at the uniform rank 4, same tip and budget. "
                         f"Carried per entry by the factor file (v2) and the record, so "
                         f"such a record mines normally")
    ap.add_argument("--seed", type=int, default=1, help="attempt seed: LoRA A init + experts")
    ap.add_argument("--data-seed", type=int, default=None,
                    help="defaults to the chain tip's first 4 bytes (BTM2_BASE_SEED at "
                         "genesis), matching the C miner, so every miner at a height "
                         "trains on the same tokens and each record gets a fresh slice")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--holdout", type=int, default=256,
                    help="held-out windows, from each shard's reserved tail, scored "
                         "before and after training; 0 disables")
    ap.add_argument("--holdout-seed", type=int, default=7,
                    help="fixed so every run in a sweep is scored on the same tokens")
    ap.add_argument("--gate-stats", action="store_true",
                    help="with --eval-factors: report the per-window improvement "
                         "distribution and the fraction of windows this record would "
                         "pass the gate on, then exit")
    ap.add_argument("--gate-shift", type=int, default=7,
                    help="BTM_GATE_SHIFT; the gate needs improvement >= base * 2^-shift")
    ap.add_argument("--eval-window", default=None,
                    help="file of whitespace-separated token ids: evaluate this ONE "
                         "window and exit, instead of training. Compare against the C "
                         "verifier's DIAG base / float-delta for the same window")
    ap.add_argument("--eval-factors", default=None,
                    help="with --eval-window, also load these factors and report the "
                         "delta loss and the implied improvement")
    args = ap.parse_args()

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {dev}"
          + (f" ({torch.cuda.get_device_name(0)})" if dev.startswith("cuda") else ""))

    g = read_geometry(args.params)
    print("geometry: " + "  ".join(f"{k}={v}" for k, v in g.items()))

    params, tip = load_state(args.state, g, dev)
    n = sum(p.numel() for p in params)
    print(f"state: {args.state}, {n:,} params, tip {tip[:8].hex()}...")

    if args.eval_window:
        eval_window(g, params, args.eval_window, args.eval_factors, dev, args.seed)
        return

    if args.gate_stats:
        if not args.eval_factors:
            sys.exit("--gate-stats needs --eval-factors")
        fL, fr, entries, A, Bf = read_factors(args.eval_factors)
        if fL != g["TRUNK_LAYERS"] or fr != RANK:
            sys.exit(f"{args.eval_factors}: L={fL} r={fr}, this build is "
                     f"L={g['TRUNK_LAYERS']} r={RANK}")
        sub = sub_from_entries(entries, fL)
        print(f"factors: {args.eval_factors}, {len(entries)} entries, experts {sub}")
        gen = torch.Generator(device=dev).manual_seed(args.seed)
        model = Trunk(g, params, None, sub, gen).to(dev)
        model.eval()
        data = Shards(args.corpus, dev)
        hw = data.holdout(args.holdout, args.seqlen, args.holdout_seed)
        gate_stats(model, hw, dev, entries, A, Bf, fr, args.gate_shift)
        return

    # Expert selection. Free choice, so this just needs to be reproducible and spread --
    # it does NOT have to match the C miner's mt19937 walk, because the selection travels
    # in the factor file rather than being recomputed on the other side.
    rng = np.random.default_rng(args.seed)
    sub = [sorted(rng.choice(g["MOE_E"], EXPERTS_PER_BLOCK, replace=False).tolist())
           for _ in range(g["TRUNK_LAYERS"])]
    print(f"experts per layer ({EXPERTS_PER_BLOCK} of {g['MOE_E']}): {sub}")

    if args.wte_rank is not None:
        if args.wte_rank < 1:
            sys.exit(f"--wte-rank {args.wte_rank}: rank must be at least 1")
        if args.freeze_wte:
            sys.exit("--wte-rank and --freeze-wte contradict: one widens wte's delta, "
                     "the other pins it at zero")

    if not 0.0 <= args.warmup < 1.0:
        sys.exit(f"--warmup {args.warmup}: a FRACTION of --steps, in [0, 1)")
    if not 0.0 <= args.lr_final_frac <= 1.0:
        sys.exit(f"--lr-final-frac {args.lr_final_frac}: a fraction of --lr, in [0, 1]")

    gen = torch.Generator(device=dev).manual_seed(args.seed)
    model = Trunk(g, params, None, sub, gen, wte_rank=args.wte_rank).to(dev)

    # --freeze-wte asks the MARGINAL question that the state-swap decomposition in
    # dev/btm_wte_probe.py cannot: how much of a record's gain is the embedding/lm_head
    # rather than the blocks, here, at this tip, where the decay actually is.
    #
    # The swap test is invalid across trajectories because wte IS the lm_head. The final
    # hidden representation lives in whatever basis the blocks settled on, so handing a
    # state someone else's wte gives it a readout it cannot use: measured 9.087669 and
    # 9.184417 nats against ln(16384) = 9.70 for uniform, i.e. chance, from states that
    # scored 8.421708 and 5.197209 on their own wte. Freezing stays on ONE trajectory,
    # so the comparison is a frozen record against an unfrozen one at the same tip, seed
    # and step budget.
    #
    # B starts at zero, so zeroing A too and dropping both from the optimizer pins
    # W_eff = w0 exactly for the whole run. write_factors still emits the type 0 entry,
    # because lora_modules walks entry_list rather than the optimizer, and that is
    # deliberate: the record keeps an identical size, entry count, proof count and gas
    # cost, so the only thing this changes is the degree of freedom.
    if args.freeze_wte:
        with torch.no_grad():
            model.wte.A.zero_()
            model.wte.B.zero_()
        model.wte.A.requires_grad_(False)
        model.wte.B.requires_grad_(False)
        print("--freeze-wte: wte's delta pinned at zero. The record still carries a type "
              "0 entry of zeros, so its size, gas and proof count are unchanged.")

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable LoRA parameters: {sum(p.numel() for p in trainable):,} "
          f"of {n:,} ({100 * sum(p.numel() for p in trainable) / n:.3f}%)")

    if args.wte_rank is not None:
        # What such a record WOULD cost, once btm-factors.bin and the miner carry a
        # per-entry rank. wte's entry is V + C = 17,152 bytes per unit of rank; every
        # other entry together is 89,216. Fixed overhead is 2,884 bytes: a 34-byte head,
        # 776 of entry headers (25 LoRA entries at 8 plus 48 expert entries at 12), and
        # two 1,037-byte corpus proofs. The ceiling is MAX_SOLUTION_TX_WEIGHT{3900000}/4
        # from bitmark's src/policy/policy.h.
        rec = 17152 * args.wte_rank + 89216 * RANK + 2884
        if rec > 975000:
            sys.exit(f"--wte-rank {args.wte_rank}: such a record is {rec:,} bytes, over "
                     f"the 975,000-byte ceiling\n(MAX_SOLUTION_TX_WEIGHT{{3900000}}/4). "
                     f"It would train for the full step budget and then be\nunminable, "
                     f"so it is refused here. The ceiling allows wte rank 1..35 with "
                     f"every\nother entry at {RANK}.")
        print(f"--wte-rank {args.wte_rank}: wte at rank {args.wte_rank}, every other "
              f"entry at {RANK}. Such a record is {rec:,} bytes, within the "
              f"975,000-byte ceiling.")

    opt = torch.optim.Adam(trainable, lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    amp = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]

    # Check the output path is writable BEFORE training, not after. A missing parent
    # directory surfaced as a FileNotFoundError in write_factors at the end of an
    # 8000-step run, discarding 36 minutes of GPU for a mkdir.
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    if not os.access(out_dir, os.W_OK):
        sys.exit(f"--out {args.out}: {out_dir} is not writable")

    data = Shards(args.corpus, dev)
    # Seed the training walk from the CHAIN TIP, exactly as the C miner does
    # (train_gpt2_btm_trunk.c: `memcpy(&data_seed, block_hash, 4)`, little-endian, and
    # BTM2_BASE_SEED at genesis where there is no predecessor to key on).
    #
    # A fixed default here is not a harmless difference of opinion with the C miner: the
    # walk is sequential from a seeded start, so one seed means one 8.19M-token slice, and
    # the chain then re-fits that same slice once per record. The held-out loss decays
    # geometrically -- measured +3.22, +0.25, +0.17, +0.11, +0.086, +0.059 over six
    # records, a ratio near 0.70 -- until it falls under the gate's flat 1/128-of-base
    # bar and mining stops. That reads exactly like the geometry running out of capacity,
    # which it is not: the corpus is 108 shards and the chain was walking one slice of it.
    if args.data_seed is not None:
        data_seed = args.data_seed
    elif tip == b"\xee" * 32:              # btmcache_genesis_tip: the bare init
        data_seed = BASE_SEED
    else:
        data_seed = int.from_bytes(tip[:4], "little")
    tok = args.steps * args.batch * args.seqlen
    n_warm = max(1, int(round(args.warmup * args.steps))) if args.warmup > 0 else 0
    if args.lr_schedule == "constant":
        sched_s = f"lr={args.lr} constant"
    else:
        sched_s = (f"lr={args.lr} {args.lr_schedule} to "
                   f"{args.lr * args.lr_final_frac:g} over {args.steps - n_warm} steps"
                   f"{f', warmup {n_warm}' if n_warm else ''}")
    print(f"train: B={args.batch} T={args.seqlen} steps={args.steps} -> {tok:,} tokens"
          f"   {sched_s}  dtype={args.dtype}  data seed {data_seed}"
          f" ({'given' if args.data_seed is not None else 'from the chain tip'})")

    hw = data.holdout(args.holdout, args.seqlen, args.holdout_seed) if args.holdout else None
    if hw is not None:
        before = holdout_loss(model, hw, dev)
        print(f"held-out: {len(hw)} windows x {args.seqlen} tokens from the reserved "
              f"tail (seed {args.holdout_seed}), loss before {before:.6f}", flush=True)

    model.train()
    for step, (x, y) in enumerate(
            data.batches(args.batch, args.seqlen, args.steps, data_seed)):
        lr = lr_at(step, args.steps, args.lr, args.lr_schedule,
                   args.warmup, args.lr_final_frac)
        for grp in opt.param_groups:
            grp["lr"] = lr
        opt.zero_grad(set_to_none=True)
        if amp is not None:
            with torch.autocast(device_type=dev.split(":")[0], dtype=amp):
                loss = model(x, y)
        else:
            loss = model(x, y)
        loss.backward()
        opt.step()
        # The lr is logged beside the loss because a per-step loss alone cannot tell a
        # converging run from a run bouncing around a basin at full rate -- which is the
        # distinction that cost records 19 and 20 their first attempt.
        if step % max(1, args.steps // 20) == 0 or step == args.steps - 1:
            print(f"step {step:6d}/{args.steps}  loss {loss.item():.6f}  lr {lr:.3e}",
                  flush=True)

    if hw is not None:
        after = holdout_loss(model, hw, dev)
        print(f"\nheld-out loss {before:.6f} -> {after:.6f}   "
              f"improvement {before - after:+.6f}  (positive = better)")
        print("  this is the number that predicts the gate, NOT the per-step losses above")
    delta_report(model, g, sub, args.wte_rank)

    n_ent, nA, nB = write_factors(args.out, g, sub, model, args.wte_rank)
    print(f"\nwrote {args.out}: {n_ent} entries, {nA:,} A floats + {nB:,} B floats "
          f"({os.path.getsize(args.out):,} bytes)")
    print(f"next: BTM_FACTORS={args.out} ./train_gpt2_btm_trunk \"\" 1")
    print("  (the C miner quantizes these, assembles the record, attaches the corpus "
          "proof, and scores it with the real verifier -- this script's loss above is "
          "NOT the gate's number)")


if __name__ == "__main__":
    main()
