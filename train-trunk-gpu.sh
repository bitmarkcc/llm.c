#!/bin/bash
# Mine N records into btm-cp-trunk.bin: GPU-train a delta, then let the C miner quantize
# it, attach the corpus proofs and score it with the real verifier.
#
# The trainer takes its data slice from the chain tip, so each record walks a different
# part of the corpus. Do not pass --data-seed here: a fixed seed makes every record re-fit
# one 8.19M-token slice and the held-out gain decays geometrically into the gate.
set -u

TARGET=${TARGET:-20}            # records wanted in the chain
STEPS=${STEPS:-2000}
RETRIES=${RETRIES:-3}           # attempts per record before giving up
REC_BYTES=428356

records() { [ -f btm-cp-trunk.bin ] && echo $(( $(stat -c%s btm-cp-trunk.bin) / REC_BYTES )) || echo 0; }

while [ "$(records)" -lt "$TARGET" ]; do
    have=$(records)
    ok=0
    for try in $(seq 1 "$RETRIES"); do
        # A retry must change the ATTEMPT seed. The slice is a function of the chain, so
        # re-running unchanged reproduces the same delta, the same delta hash and
        # therefore the same two scoring windows -- the same verdict, deterministically.
        # Varying it redraws the windows, which is grinding: free here, priced on chain by
        # the commitment deposit.
        echo "=== record $have, attempt $try/$RETRIES (steps=$STEPS) ==="
        hip-python dev/btm_train_torch.py --steps "$STEPS" --seed "$((try))" \
            --out btm-factors.bin || exit 1
        if BTM_FACTORS=btm-factors.bin BTM_EVAL=./eval_gpt2_btm_trunk_f32 \
               ./train_gpt2_btm_trunk "" 1; then
            ok=1; break
        fi
        echo "=== gate rejected it; retrying with a different attempt seed ==="
    done
    if [ "$ok" -eq 0 ]; then
        echo "=== record $have: $RETRIES attempts all failed the gate."
        echo "=== The chain has stopped paying at steps=$STEPS. Raise STEPS and resume;"
        echo "=== the $have records already written stay valid."
        exit 1
    fi
done
echo "=== chain complete: $(records) records, $(stat -c%s btm-cp-trunk.bin) bytes ==="
