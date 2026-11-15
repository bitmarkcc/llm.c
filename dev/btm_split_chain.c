/*
Split a trunk chain file into one file per record, for OFFLINE GAS MEASUREMENT.

    make btm_split_chain
    ./btm_split_chain btm-cp-trunk.bin /tmp/slot

Writes /tmp/slot/rec-00000.bin ... (00000 is the OLDEST record) and prints each one's
offset and size. Also writes state.bin from btm-trunk-state.bin when given as $3: that
file is a 32-byte tip followed by the raw f32 parameters, and the slot's STATE is the
parameters alone, so the tip is stripped.

WHY A TOOL RATHER THAN head/tail. Records are variable length -- the corpus proof's depth
varies with the leaf index, so sizes differ by tens of bytes between records -- and the
only correct way to find a boundary is btmmoe_record_size_h, which is the consensus
framing function. Guessing offsets from a previously printed size is how you measure the
wrong bytes and not find out.

WHAT THE MEASUREMENT NEEDS. The on-chain module reads its slot's state through
chain.state_read and derives prev_head from the newest solution-bearing slot block, so a
gas run needs: the state at tip N-1, record N-1 as that block's solution, and record N as
the candidate. Those are the last two files this writes plus state.bin.
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "llmc/btmtrunk_params.h"
#include "llmc/btmmoe.h"

static unsigned char* slurp(const char* path, size_t* n) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    if (fseek(f, 0, SEEK_END) != 0) { fprintf(stderr, "seek failed\n"); exit(1); }
    long sz = ftell(f);
    if (sz < 0) { fprintf(stderr, "tell failed\n"); exit(1); }
    rewind(f);
    unsigned char* buf = (unsigned char*)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "short read of %s\n", path); exit(1);
    }
    fclose(f);
    *n = (size_t)sz;
    return buf;
}

static void dump(const char* dir, const char* name, const unsigned char* p, size_t n) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    if (fwrite(p, 1, n, f) != n) { fprintf(stderr, "short write to %s\n", path); exit(1); }
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        fprintf(stderr, "usage: %s <chain.bin> <outdir> [state.bin]\n", argv[0]);
        return 1;
    }
    const char* chain_path = argv[1];
    const char* outdir = argv[2];
    mkdir(outdir, 0755);               /* ignore EEXIST */

    size_t n = 0;
    unsigned char* cp = slurp(chain_path, &n);
    printf("%s: %zu bytes\n", chain_path, n);

    size_t off = 0;
    int i = 0;
    while (off < n) {
        size_t rsz = btmmoe_record_size_h(cp + off, n - off, TRUNK_CHANNELS, MOE_H,
                                          MOE_E, TRUNK_VOCAB);
        if (rsz == 0) {
            printf("  record %d at offset %zu: MALFORMED (or trailing bytes: %zu left)\n",
                   i, off, n - off);
            return 1;
        }
        char name[64];
        snprintf(name, sizeof name, "rec-%05d.bin", i);
        dump(outdir, name, cp + off, rsz);
        uint16_t n_ent;
        memcpy(&n_ent, cp + off + 32, 2);
        printf("  %s  offset %9zu  size %7zu  entries %u\n", name, off, rsz, n_ent);
        off += rsz;
        i++;
    }
    printf("%d record(s), %zu bytes accounted for\n", i, off);

    if (argc == 4) {
        size_t sn = 0;
        unsigned char* st = slurp(argv[3], &sn);
        if (sn < 32) { fprintf(stderr, "%s is too short to hold a tip\n", argv[3]); return 1; }
        /* The slot's state is the PARAMETERS only; the 32-byte tip is the node-side
         * cache's bookkeeping and is not part of what the module reads. */
        dump(outdir, "state.bin", st + 32, sn - 32);
        printf("state.bin: %zu bytes (%s minus its 32-byte tip)\n", sn - 32, argv[3]);
        printf("tip was: ");
        for (int k = 0; k < 8; k++) printf("%02x", st[k]);
        printf("...\n");
        free(st);
    }
    free(cp);
    return 0;
}
