/*
Corpus commitment for the Bitmark trunk chain. CONSENSUS-CRITICAL: the miner and the
verifier must agree bit-for-bit on everything here.

WHY THIS EXISTS. The verifier scores a record by its loss on a 64-token window of the
training corpus, and a wasm verifier has no filesystem. A 10B-token corpus is 20 GB, so
it cannot live in the module. Instead the module commits to the corpus by a single
32-byte Merkle root, and each record CARRIES the window it was scored on plus a proof
that the window really came from the committed corpus. Verification then needs no data
availability at all -- everything it checks arrives in the record. Only MINING needs the
corpus, which is the right place for that burden.

LEAVES. The corpus is the uint16 little-endian token stream exactly as the tokenisers in
dev/data write it, with the 1024-byte header skipped. Leaf i is tokens [64i, 64i+64):

    n_leaves = n_tokens / 64          (integer division; trailing tokens are DROPPED --
                                       the count is a consensus constant and must not
                                       depend on a remainder)
    leaf_i   = 128 bytes, uint16 LE

HASHING.

    H_leaf(i)    = SHA256(0x00 || leaf_i)
    H_node(l, r) = SHA256(0x01 || l || r)

Three details, each a place where independent implementations silently diverge:

  * DOMAIN SEPARATION (the 0x00/0x01 prefixes). Without it a leaf can be reinterpreted
    as an internal node -- the second-preimage weakness in Bitcoin's merkle tree.
  * AN ODD LEVEL PROMOTES ITS LAST NODE UNCHANGED, it does not duplicate it. Duplicating
    (Bitcoin's CVE-2012-2459) lets two distinct trees share a root.
  * NO PADDING LEAVES. A zero-filled leaf is a valid token sequence, so padding the leaf
    count to a power of two would make tokens provable that are not in the corpus.

WHICH WINDOW SCORES A RECORD. The index is derived from the record's DELTA entries only:

    commit = SHA256(SHA256(prev_head || delta_entry_bytes))
    index  = commit mod n_leaves

Deriving it from the deltas rather than from the whole record is what breaks the
circularity -- the proof entry is part of the record, so an index derived from the record
would depend on the proof that depends on the index. Deriving it from the deltas also
preserves commit-then-evaluate exactly as the old in-corpus val batch did: a miner must
fix its deltas before it can learn which tokens will score them, so it cannot train on
the window it will be judged on. The record's chained head is unchanged and still covers
everything, proof included.

The window is drawn from the whole corpus, training slice included, and that is correct:
the trunk's objective is to compress THIS corpus into weights, so held-in loss is the
thing being bought. It does leave the index grindable in principle -- the training slice
is fixed by the block hash before mining starts, while the index is a function of the
deltas, so a miner could retrain attempts until the window landed inside its own slice
and collect an improvement that is really memorisation of 7,680 tokens. What makes that
worthless is arithmetic, not a mechanism:

    ASSUMPTION, and the only thing holding the attack off:
        n_steps * B * T  <<  BTMC_LEAF_TOKENS * n_leaves
    i.e. the training slice must stay negligible against the corpus.

A record trains on n_steps*B*T = 30*4*64 = 7,680 tokens (120 leaves). Against 10B tokens
(156.25M leaves) the window lands in the slice with probability 7.7e-7, so forcing it
takes ~1.3M attempts of a full train plus a verifier call -- months per record. Against
the 273,884-token tinyshakespeare corpus used for testing the same figure is 2.8% and ~36
attempts, which is trivial; measurements on a corpus that small carry the caveat that
roughly one record in 36 is scored on tokens it trained on and reads high.

So this is a property of the HYPERPARAMETERS, not of the format. If n_steps or the batch
ever grows until a record trains on a noticeable fraction of the corpus, overlap becomes
common, the window stops being an unbiased estimate of corpus-wide improvement, and the
grinding attack comes back. Re-check the margin above whenever those change.
*/
#ifndef BTMCORPUS_H
#define BTMCORPUS_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "sha256.h"

//! The proof entry's delta_type and fixed-size prefix. These live here rather than with
//! the other delta types because they ARE part of the corpus commitment's wire format:
//! llmc/btmmoe.h includes this header to size the entry, and the miner's build half
//! includes it to write one.
//!   <u8 type=0><u8 layer=0><u8 dtype=4><u8 rank=0>
//!   <u64 leaf_index><64 x u16 tokens><u8 depth><depth x 32B siblings>
#define BTM2_DELTA_CORPUS_PROOF 4
#define BTM2_PROOF_FIXED_BYTES (4 + 8 + 128 + 1)

#define BTMC_LEAF_TOKENS 64
#define BTMC_LEAF_BYTES (BTMC_LEAF_TOKENS * 2)
#define BTMC_MAX_DEPTH 64   /* 2^64 leaves; bounds a hostile proof's declared length */

//! Leaf hash: SHA256(0x00 || 128 bytes of uint16 LE tokens).
static inline void btmc_hash_leaf(const unsigned char* leaf_bytes, unsigned char out[32]) {
    unsigned char buf[1 + BTMC_LEAF_BYTES];
    buf[0] = 0x00;
    memcpy(buf + 1, leaf_bytes, BTMC_LEAF_BYTES);
    sha256_hash(buf, sizeof(buf), out);
}

//! Internal node: SHA256(0x01 || left || right).
static inline void btmc_hash_node(const unsigned char l[32], const unsigned char r[32],
                                  unsigned char out[32]) {
    unsigned char buf[1 + 64];
    buf[0] = 0x01;
    memcpy(buf + 1, l, 32);
    memcpy(buf + 33, r, 32);
    sha256_hash(buf, sizeof(buf), out);
}

//! The depth of the tree over `n_leaves`, i.e. how many sibling hashes a proof carries.
//! 0 for a single leaf (the leaf IS the root). Promotion of odd levels means the depth
//! is exactly ceil(log2(n_leaves)).
static inline int btmc_depth(uint64_t n_leaves) {
    int d = 0;
    uint64_t n = n_leaves;
    while (n > 1) { n = (n + 1) / 2; d++; }
    return d;
}

//! Fold a proof: hash the leaf, then combine with each sibling, choosing the side from
//! the index's bit at that level. Returns 0 and writes `root_out` on success, non-zero if
//! the shape is impossible (depth disagrees with n_leaves, or the index is out of range).
//!
//! The level width is tracked so that promotion is reproduced faithfully: at a level with
//! an odd count, the final node has NO sibling and is carried up untouched. A proof for
//! such a position must not supply a sibling for that level, and `siblings` is indexed
//! only for the levels that actually pair.
static inline int btmc_fold(uint64_t index, uint64_t n_leaves,
                            const unsigned char* leaf_bytes,
                            const unsigned char* siblings, int n_siblings,
                            unsigned char root_out[32]) {
    if (n_leaves == 0 || index >= n_leaves) return -1;
    if (n_siblings < 0 || n_siblings > BTMC_MAX_DEPTH) return -2;

    unsigned char cur[32];
    btmc_hash_leaf(leaf_bytes, cur);

    uint64_t width = n_leaves;
    uint64_t pos = index;
    int used = 0;
    while (width > 1) {
        if (pos + 1 == width && (width & 1u)) {
            // Last node of an odd level: promoted unchanged, consumes no sibling.
            pos /= 2;
            width = (width + 1) / 2;
            continue;
        }
        if (used >= n_siblings) return -3; // proof too short for this position
        const unsigned char* sib = siblings + (size_t)used * 32;
        unsigned char next[32];
        if (pos & 1u) btmc_hash_node(sib, cur, next);
        else          btmc_hash_node(cur, sib, next);
        memcpy(cur, next, 32);
        used++;
        pos /= 2;
        width = (width + 1) / 2;
    }
    if (used != n_siblings) return -4; // proof longer than this position needs
    memcpy(root_out, cur, 32);
    return 0;
}

//! The value a record COMMITS to: SHA256d over its delta entries and nothing else.
//!
//! This is the lookup key for chain.commitment (llmc/btmchain.h) and the first half of
//! every window's preimage below. `deltas` points at the first delta entry and `len` is
//! their total size -- the contiguous range before the proof entries, which is why the
//! proofs must still come LAST even though the window no longer depends on them.
//!
//! IT MUST NOT INCLUDE prev_head, and the superseded version's preimage did. The whole
//! point of a commitment is that it is published BEFORE the record is revealed, and
//! prev_head moves in between: a reveal in the next slot block chains over the head of
//! whatever record that slot block accepted, which is not the head the committer saw. A
//! key containing prev_head would therefore fail to match at reveal time in exactly the
//! normal case. The record's own head still chains over prev_head; that is a separate
//! value and unaffected.
static inline void btmc_delta_hash(const unsigned char* deltas, size_t len,
                                   unsigned char out[32]) {
    unsigned char h1[32];
    sha256_hash(deltas, len, h1);
    sha256_hash(h1, 32, out);
}

//! Which leaf scores a record, for window `ordinal` of BTM_GATE_WINDOWS:
//!
//!     SHA256d(delta_hash || beacon || ordinal) mod n_leaves
//!
//! THE BEACON IS WHAT MAKES THIS UNGRINDABLE, and it is the whole reason this function
//! changed. The superseded version hashed the record's own delta bytes, which the miner
//! controls: perturb a low-order factor bit, recompute the index, re-score. Testing a
//! candidate costs an apply plus two 64-token forwards -- milliseconds -- so a forged
//! record re-rolled its window ~250 times in seconds of GPU time against hours for an
//! honest record. Committing the deltas first stopped a miner TARGETING a window it
//! already knew; it did nothing about grinding for a lucky one.
//!
//! The beacon is the hash of the block that confirmed the commitment (chain.commitment).
//! It cannot be known when the deltas are chosen, because it covers the commitment
//! itself; which commitment counts is pinned by earliest-wins, so republishing the same
//! hash under a nicer block buys nothing; and the only party who can redraw it is that
//! block's miner, by discarding a block they already found. What remains is priced rather
//! than free: a forger must publish a separate committed variant per draw, and each
//! carries BTM_COMMIT_MIN_FEE.
//!
//! WHY delta_hash IS IN THE PREIMAGE AT ALL, since the commitment lookup already binds the
//! deltas: so that two records committed in the SAME block get different windows. Sharing
//! them would couple every such record to one draw -- an anomalous window would reject a
//! whole block's honest records together, and a lucky one would admit a whole block's
//! forgeries together. Per-record windows decorrelate that.
//!
//! `ordinal` is domain separation, so window 0 and window 1 differ and k can grow without
//! reusing an earlier k's indices. The two leaves are NOT required to be distinct: a
//! collision has probability ~6e-9 at this corpus size, and if it happens the record
//! carries the same proof twice and the average is that one window's improvement, which is
//! deterministic on every node and so needs no rule.
static inline uint64_t btmc_leaf_index(const unsigned char delta_hash[32],
                                       const unsigned char beacon[32],
                                       uint32_t ordinal, uint64_t n_leaves) {
    unsigned char buf[68], h1[32], h2[32];
    memcpy(buf, delta_hash, 32);
    memcpy(buf + 32, beacon, 32);
    for (int i = 0; i < 4; i++) buf[64 + i] = (unsigned char)(ordinal >> (8 * i));
    sha256_hash(buf, sizeof buf, h1);
    sha256_hash(h1, 32, h2);
    // Little-endian u64 from the first 8 bytes, matching how the rest of this format
    // reads integers out of hashes.
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--) v = (v << 8) | h2[i];
    return n_leaves ? (v % n_leaves) : 0;
}

#ifndef BTM_ONCHAIN
#include <stdlib.h>
//! DEV ONLY: the beacon the native miner and the native harness agree on.
//!
//! ON CHAIN NOBODY CHOOSES THE BEACON -- it is the hash of the block that confirmed the
//! record's commitment, returned by chain.commitment, and that is the entire reason the
//! scoring window cannot be ground. The native tools have no commitment store, so they
//! need some agreed 32 bytes to stand in; BTM_BEACON (64 hex digits) sets it and the
//! sentinel below is the default. Both sides read THIS function, so they cannot disagree
//! about it -- a mismatch would show up as a record the harness rejects for naming the
//! wrong leaf, which is a confusing way to learn about a typo in an env var.
static inline void btmc_dev_beacon(unsigned char out[32]) {
    const char* hx = getenv("BTM_BEACON");
    if (hx) {
        size_t n = 0;
        while (n < 64 && hx[n]) n++;
        if (n == 64) {
            for (int i = 0; i < 32; i++) {
                unsigned v = 0;
                for (int j = 0; j < 2; j++) {
                    char c = hx[2 * i + j];
                    unsigned d = (c >= '0' && c <= '9') ? (unsigned)(c - '0')
                               : (c >= 'a' && c <= 'f') ? (unsigned)(c - 'a' + 10)
                               : (c >= 'A' && c <= 'F') ? (unsigned)(c - 'A' + 10) : 16u;
                    if (d > 15) { n = 0; break; }
                    v = (v << 4) | d;
                }
                if (n == 0) break;
                out[i] = (unsigned char)v;
            }
            if (n == 64) return;
        }
    }
    /* "dev beacon", padded -- recognisable in a hex dump as not a real block hash. */
    static const unsigned char sentinel[32] = {
        0xde, 0x76, 0xbe, 0xac, 0x01, 0x00, 0x00, 0x00, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    memcpy(out, sentinel, 32);
}
#endif /* !BTM_ONCHAIN */

#endif // BTMCORPUS_H
