#!/usr/bin/env python3
"""Print how many records a chain file holds, one integer on stdout.

Records are VARIABLE length, so dividing the file size by any constant is wrong. The
variable part is the corpus proof: the merkle tree over 167,205,693 leaves is unbalanced,
so a leaf sits at depth 26, 27 or 28 and its proof entry is 973, 1005 or 1037 bytes
(BTM2_PROOF_FIXED_BYTES + depth*32). With k=2 proofs the current geometry writes records
of 428,228 / 428,292 / 428,356 bytes, all equally valid.

A size-based count silently under-reports as soon as one short record lands, which is how
train-trunk-gpu.sh came to mine "record 7" twice.

This walks the entry list exactly as btmmoe_entry_size_h does, rather than reusing
dev/btm_compact.py's walk(): that one handles only the two LoRA delta types and returns
None on a BTM2_DELTA_CORPUS_PROOF entry, so it cannot parse any record a miner has
actually produced since the proof became mandatory.

    python3 dev/btm_chain_records.py [chain.bin] [-v]
"""
import argparse
import os
import sys

HEADER_BYTES = 34                       # 32-byte head + u16 entry count
PROOF_FIXED_BYTES = 4 + 8 + 128 + 1     # BTM2_PROOF_FIXED_BYTES, depth in the last byte
MAX_DEPTH = 64                          # BTMC_MAX_DEPTH
MAX_ENTRIES = 8192

SPARSE, LORA_INT8, LORA_EXPERT, DENSE, CORPUS_PROOF = 0, 1, 2, 3, 4


def entry_size(buf, off, C, H, E):
    """Byte length of the entry at `off`, or None if it does not parse."""
    if off + 4 > len(buf):
        return None
    t, _layer, dtype, r = buf[off], buf[off + 1], buf[off + 2], buf[off + 3]
    if dtype == LORA_INT8:
        dims = {4: (3 * C, C), 6: (C, C), 16: (E, C)}.get(t)
        if dims is None or r <= 0:
            return None
        return 4 + 4 + dims[0] * r + r * dims[1]
    if dtype == LORA_EXPERT:
        if t not in (10, 12) or r <= 0:
            return None
        out, in_ = (H, C) if t == 10 else (C, H)
        return 4 + 8 + out * r + r * in_
    if dtype == CORPUS_PROOF:
        if off + PROOF_FIXED_BYTES > len(buf):
            return None
        depth = buf[off + PROOF_FIXED_BYTES - 1]
        if depth > MAX_DEPTH:
            return None
        return PROOF_FIXED_BYTES + depth * 32
    if dtype in (DENSE, SPARSE):
        if off + 8 > len(buf):
            return None
        n = int.from_bytes(buf[off + 4:off + 8], "little")
        return 8 + n * (4 if dtype == DENSE else 8)
    return None


def walk(buf, C, H, E):
    """-> list of (offset, size, n_entries), or None if the file does not parse."""
    recs, off = [], 0
    while off < len(buf):
        if off + HEADER_BYTES > len(buf):
            return None
        n = int.from_bytes(buf[off + 32:off + 34], "little")
        if n == 0 or n > MAX_ENTRIES:
            return None
        o = off + HEADER_BYTES
        for _ in range(n):
            size = entry_size(buf, o, C, H, E)
            if size is None or o + size > len(buf):
                return None
            o += size
        recs.append((off, o - off, n))
        off = o
    return recs or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chain", nargs="?", default="btm-cp-trunk.bin")
    ap.add_argument("--channels", type=int, default=768, help="TRUNK_CHANNELS")
    ap.add_argument("--expert-hidden", type=int, default=192, help="MOE_H")
    ap.add_argument("--experts", type=int, default=16, help="MOE_E")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="print each record's offset and size on stderr")
    args = ap.parse_args()

    if not os.path.exists(args.chain):
        print(0)                        # an absent chain is an empty one
        return

    buf = open(args.chain, "rb").read()
    recs = walk(buf, args.channels, args.expert_hidden, args.experts)
    if recs is None:
        sys.exit(f"{args.chain}: does not parse with C={args.channels} "
                 f"H={args.expert_hidden} E={args.experts} -- wrong geometry?")
    if args.verbose:
        for i, (off, size, n) in enumerate(recs):
            print(f"  record {i}: offset {off}, {size} bytes, {n} entries",
                  file=sys.stderr)
        print(f"  {len(buf)} bytes total", file=sys.stderr)
    print(len(recs))


if __name__ == "__main__":
    main()
