#!/bin/bash
# Mine records into btm-cp-trunk.bin: GPU-train a delta, then let the C miner quantize it,
# attach the corpus proofs and score it with the real verifier.
#
# The trainer takes its data slice from the chain tip, so each record walks a different
# part of the corpus. Do not pass --data-seed: a fixed seed makes every record re-fit one
# 8.19M-token slice. (Measured: that costs about 5% of the per-record gain, not the
# geometric decay it was blamed for -- see doc/btm-proof-of-useful-work.md.)
set -u

TARGET=${TARGET:-20}            # records wanted in the chain
STEPS=${STEPS:-2000}
RETRIES=${RETRIES:-3}           # attempts per record before giving up
SEED=${SEED:-1}                 # attempt seed: LoRA A init AND the expert subset
CHAIN=${CHAIN:-btm-cp-trunk.bin}

# Records are VARIABLE length -- a proof's depth depends on where its leaf sits in an
# unbalanced tree, so a record is 428,228 / 428,292 / 428,356 bytes. Counting by file size
# under-reports the moment a short one lands, and the loop then re-mines a record number it
# has already written.
#
# HAVE is set rather than echoed because `exit 1` inside $(...) only kills the subshell:
# the first version failed the count, substituted an empty string, and the loop condition
# reported `[: : integer expected` instead of the parse error it had just printed.
count_records() {
    HAVE=$(python3 dev/btm_chain_records.py "$CHAIN")
    case $HAVE in
        ''|*[!0-9]*) echo "FATAL: cannot count records in $CHAIN" >&2; exit 1 ;;
    esac
}

while :; do
    count_records
    have=$HAVE
    [ "$have" -ge "$TARGET" ] && break
    steps=$STEPS
    ok=0
    for try in $(seq 1 "$RETRIES"); do
        # A retry must change the ATTEMPT seed: the slice is a function of the chain and
        # the scoring windows of the delta hash, so re-running unchanged reproduces the
        # same delta and the same verdict, deterministically.
        #
        # It also DOUBLES the steps. A retry at equal effort is a pure noise draw -- the
        # gate's estimate of a delta carries sigma ~= 0.09 nats at k=2 against a bar near
        # 0.045, so a worthless delta passes roughly a third of the time and three tries
        # find a pass about two thirds of the time. Record 5 of the 2026-12-14 run is the
        # measurement: two attempts of identical held-out quality (+0.063226, +0.063421)
        # scored -0.020 and +0.320. Escalating the steps makes a retry buy more work
        # instead of another ticket.
        # Attempt 1 keeps a STABLE seed, which is how records 0-7 were mined. The seed
        # picks the 3-of-16 experts per layer as well as the LoRA A init, so holding it
        # fixed means every record compounds on the same experts and the router keeps
        # specializing towards them. Record 8's retries are the reason not to vary it
        # casually: attempts 2 and 3 drew fresh expert sets, reported delta/base ratios up
        # at 63% and 82% (near-untrained experts), and still moved the held-out loss by
        # +0.001 and -0.002. A fresh expert gets little routing traffic once the router has
        # committed, so training it buys nothing.
        seed=$SEED
        [ "$try" -gt 1 ] && seed=$(( have * 100 + try ))
        echo "=== record $have, attempt $try/$RETRIES (steps=$steps, seed=$seed) ==="
        hip-python dev/btm_train_torch.py --steps "$steps" --seed "$seed" \
            --out btm-factors.bin || exit 1
        if BTM_FACTORS=btm-factors.bin BTM_EVAL=./eval_gpt2_btm_trunk_f32 \
               ./train_gpt2_btm_trunk "" 1; then
            ok=1; break
        fi
        steps=$(( steps * 2 ))
        [ "$try" -lt "$RETRIES" ] &&
            echo "=== gate rejected it; retrying with a new seed at $steps steps ==="
    done
    if [ "$ok" -eq 0 ]; then
        echo "=== record $have: $RETRIES attempts failed, up to $((steps / 2)) steps."
        echo "=== The chain has stopped paying at this effort. The $have records already"
        echo "=== written stay valid. Raise STEPS and resume: at record 8, 2000 steps"
        echo "=== moved the held-out loss by +0.001 and 8000 steps by +0.091 on the same"
        echo "=== base, so a stall is far more likely to be the step budget than the"
        echo "=== geometry running out."
        exit 1
    fi
done
count_records
echo "=== chain complete: $HAVE records, $(stat -c%s "$CHAIN") bytes ==="
