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
WTE_RANK=${WTE_RANK:-}          # empty = uniform BTM2_RANK; 16 measured 2.41x the gain
LR_SCHEDULE=${LR_SCHEDULE:-}    # empty = the trainer's default (cosine); `constant` to ablate

# wte gets the LEAST relative freedom of any matrix in a record -- 68,608 LoRA parameters
# against 12.58M weights, 0.545%, versus 1.042% for attprojw and 2.60% per committed
# expert -- while supplying about two thirds of the gain. Measured on tip d789550e at 8000
# steps, seed 1: +0.005162 with wte frozen, +0.015655 at the uniform rank 4, +0.037762
# with wte alone at rank 16. That is 2.41x the gain for 1.48x the bytes.
#
# The record carries a rank per entry (the verifier always read it from e[3]; the factor
# file and the miner learned to in v2), so this needs no consensus change. The ceiling is
# wte rank 35 with everything else at 4, from MAX_SOLUTION_TX_WEIGHT/4 = 975,000 bytes.

# The trainer decays the lr to zero over the run (cosine, 2% warmup). It used to hold the
# lr constant, which made the written delta the parameter state at whatever step the budget
# ran out on -- a random point in a basin whose sampled training loss has sd 0.226 nats,
# 5.7x the gate's ~0.040 bar. Records 17-21 are the measurement: of the five 8000-step
# attempts at seed 1, held-out gains were +0.0370, +0.0441, -0.1545, -0.0017, +0.0117, so
# two in five wrote a delta that made the model WORSE after 36 minutes of GPU; and the
# attempt with the lowest final training loss in the whole run produced the worst record of
# all. Set LR_SCHEDULE=constant to reproduce how records 0-20 were mined.
#
# Expect the delta/base ratios in the trainer's report to roughly HALVE at the same --steps
# and --lr: Adam's displacement goes as the lr integral, and cosine's is steps*lr/2. That is
# not a weaker record, it is the same budget spent converging instead of bouncing. Raise
# STEPS, not --lr, if the gains come out short.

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
            ${WTE_RANK:+--wte-rank "$WTE_RANK"} \
            ${LR_SCHEDULE:+--lr-schedule "$LR_SCHEDULE"} \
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
