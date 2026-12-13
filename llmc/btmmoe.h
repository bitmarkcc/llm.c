/*
MoE extension of the Bitmark v2 chain-record format (llmc/btmrecord.h).
Shared by train_gpt2_btm_moe.c and eval_gpt2_btm_moe_f32.c.
CONSENSUS-CRITICAL: both sides must agree bit-for-bit on everything here.

Model: GPT-2 skeleton with the FFN replaced by E expert FFNs + a router per
layer. Per token: router logits over E experts; select top-k by logit with the
tie-break "strictly greater wins, ascending index scan" (equal logits keep the
LOWER expert index); softmax over the k SELECTED logits (renormalized,
Mixtral-style); output = sum of gate_s * expert_s(x).

Parameter layout: 18 tensors. 0..15 as in llm.c, except the FFN tensors gain an
expert dimension (layer-major, then expert):
  10 fcw     [L][E][4C][C]      11 fcb     [L][E][4C]
  12 fcprojw [L][E][C][4C]      13 fcprojb [L][E][C]
appended:
  16 routerw [L][E][C]          17 routerb [L][E]

Upcycling (dense -> MoE, deterministic, exactly function-preserving at k>=2):
every expert of layer l is a verbatim copy of the dense layer-l FFN; router
weights and biases are all zero. With all logits equal, the tie-break selects
experts 0..k-1 and the renormalized gates are 1/k each; identical experts then
sum to exactly the dense FFN output.

Record entry types added to btmrecord.h's 0 (sparse overwrite) and 1 (LoRA):
  delta_type 2: LoRA int8 on ONE EXPERT's matrix.
      tensor_id = (layer<<8)|type, type in {10 (expert fcw), 12 (expert fcprojw)}
      payload: <u16 expert_id><u16 reserved=0><u16 scaleA fp16><u16 scaleB fp16>
               <int8 A[out*r]><int8 B[r*in]>
      (expert_id as u16 scales to the trunk's hundreds of experts per layer)
  delta_type 3: dense f32 slice OVERWRITE (used for router slices; rank=0).
      tensor_id types 16 (routerw layer slice, numel=E*C) / 17 (routerb, numel=E)
      payload: <u32 numel><f32 values[numel]>
*/
#ifndef BTMMOE_H
#define BTMMOE_H

#include "btmrecord.h"
#include "btmhost.h"   /* btm_alloc: malloc natively, memory.grow on wasm */
#include "btmcorpus.h"

#define BTM2_DELTA_LORA_EXPERT 2
#define BTM2_DELTA_DENSE 3
//! Corpus-commitment proof: the 64-token window this record was scored on, plus a Merkle
//! path to the corpus root in the verifier module. Carries NO weight delta -- it is how a
//! verifier with no filesystem obtains the tokens to score. MUST be the record's LAST
//! entry: the window index is derived from a prefix of the chaining preimage that ends
//! where this entry begins, which is what stops the index depending on itself. See
//! llmc/btmcorpus.h.
//!   <u64 leaf_index><64 x u16 tokens><u8 depth><depth x 32B siblings>
// (both constants are defined in btmcorpus.h, with the wire format.)
#define BTMMOE_NUM_TENSORS 18

/*
THE VALIDITY GATE. CONSENSUS-CRITICAL: this is what makes a record a solution.

A record is valid when the loss it removes is at least a 1/64 fraction of the loss it
started from, both measured on the record's own scoring window:

    base_loss - val_loss  >=  base_loss * 2^-BTM_GATE_SHIFT

RELATIVE, NOT ABSOLUTE, because the achievable improvement shrinks as the trunk learns:
+1.50 for this base's first record, and on the superseded base +1.26 at depth 1 falling
to +0.153 by depth 11. Any fixed threshold is eventually
above what an honest record can achieve, and the chain then stalls permanently. A
fraction of the loss rescales itself with the model. It also matches how the quantity
behaves -- base loss and improvement correlate across windows (r ~ 0.75 over four
samples), since a harder window leaves more room to improve.

A POWER OF TWO, because it makes the comparison exact. base_loss * 2^-6 is an exponent
decrement with no rounding, and near the threshold base_loss and val_loss are within a
factor of two, so by Sterbenz their difference is exact too. Every verifier therefore
agrees bit-for-bit with no tolerance to argue about. (Far from the threshold the
subtraction may round, but only where the outcome is not in doubt.)

CALIBRATION, measured on THIS base model. 1/128, and 1/64 was tried and stalls.

Depth 1 is a random model and behaves nothing like the rest of the chain -- it is reported
separately because reading it as representative is what made 1/64 look safe:

    depth 1   base 9.89    4 steps -> +0.38873     480 steps -> +1.50247, +1.33062
              120x the compute buys 3.9x the improvement; both clear any sane bar

DEPTH 2 ONWARD is the regime that matters. One full-effort record collapses the available
improvement by ~15x, and from there:

    steps  n      mean       sd   pass@1/64  pass@1/128
      1    1   0.00561       --     0/1        0/1        (12x short of 1/128)
    120    4   0.02974  0.02910     0/4        1/4
    480    5   0.10260  0.04172     1/5        4/5

WHY NOT 1/64: it stalls. 1 of 5 full-effort attempts passed, i.e. ~4.5 attempts per
record at ~63 min each -- 4.7 hours of work for a 16-minute slot. The chain cannot keep
up with itself. That is not difficulty, it is a bar above what the work can reach.

WHY 1/128 HOLDS UP. 4 of 5 pass (80%, predicted 80.1%), which also lands on the
retargeting's own 3/4 target, so the gate starts near equilibrium instead of fighting the
controller. And the shortcut does not profit: improvement is 86% of LINEAR in steps over
the 120..480 range (3.45x the improvement for 4x the compute), so cheap records buy
proportionally less. Per unit of compute, with the shortcut breaking even at a 20% pass
rate, a 120-step miner passes a predicted 7.6% -- honest work ahead by ~2.6x.

HONEST LIMITS OF THE ABOVE, because the exponent rests on it:

  * n is 4..5 everywhere. The 120-step samples are 0.0149, 0.0145, 0.0734, 0.0162 -- three
    tight plus one lucky window, so they are not Gaussian and sd 0.0291 is inflated by
    the outlier. Observed 1/4 (25%) and predicted 7.6% bracket the real shortcut rate,
    and 25% would make the shortcut marginally PROFITABLE (1.25x). Worth more samples
    before this is load-bearing.
  * THE NOISE FLOOR IS THE REAL CONSTRAINT, not the exponent. At 480 steps sd/mean = 0.41:
    the window-to-window noise is 41% of the signal. No threshold can cleanly separate
    work levels through that -- whatever passes honest records at 80% admits a cheaper
    record at some real rate. The fix is multi-window scoring: k windows cuts sd by
    sqrt(k), and at k=16 sd -> 0.010, where a bar just under the honest mean would exclude
    a quarter-effort record almost entirely.

    AND SHRINKING THE MODEL DOES NOT BUY IT. This comment used to end "it is
    GAS-INFEASIBLE here: GC_SIMD is already 94.3% of its cap with one [window]. It needs
    the smaller geometry (L=8, E=16, H=192, ~70M params) to buy the headroom." The shrink
    landed (2026-11-04) and gas was re-measured on it (2026-11-15, via the now-committed
    src/test/dynamicalgo_gas_tests.cpp in the bitmark repo):

        SIMD      96%  -> 52.30%      IO_BYTES  50.1% -> 17.96%
        SIMD_MEM  89%  -> 49.96%      IO_CALLS   3.1% ->  2.10%

    A factor of 1.84, so ONE AND NINE TENTHS windows fit -- not sixteen. k=16 is 8.4x over
    the SIMD cap. And scored tokens cost proportionally however they are bought: a 4x
    longer window is the price of 4 windows, so the most sd reduction available inside the
    current caps is sqrt(1.9) = 1.38x against the 4x k=16 was for. Multi-window scoring is
    therefore NOT reachable by shrinking. It needs a higher GC_SIMD cap -- that limit is
    derived from a 0.5 s time slice, so there may be honest room -- or a far smaller model.

    A forward-MAC count predicted 52.3% to within 1.3% (70.68M -> 39.42M MACs/token,
    ratio 0.558), so the next geometry change can be costed without a full run. Re-measure
    anyway: the 94.3% above went on being quoted as a live constraint for eleven days
    after the geometry it described had been replaced.
  * SO THE EXPONENT SETS THE PASS RATE, NOT THE EFFORT LEVEL. The effort level is set by
    the retargeting equilibrium -- where ~1/4 of attempts fail at whatever strategy miners
    actually use. Pinning it is a model-size decision, not a constant.
  * Base loss swings 8.06..9.84 across windows at an IDENTICAL chain state, so the bar
    moves +-8% for reasons unrelated to the record. corr(base, improvement) measured
    +0.19 here, against the "~0.75 over four samples" an earlier version of this comment
    claimed -- so scaling the bar by base loss is not tracking a real correlation, and
    that justification for a RELATIVE gate does not survive. The other one does, and it
    is the one that matters: achievable improvement falls with depth (+1.50 at depth 1,
    +0.103 at depth 2), so any ABSOLUTE bar is eventually unreachable.

HISTORICAL, where 1/64 came from, retained so the reversal is traceable and NOT as current
fact: on the SUPERSEDED mt19937 + Box-Muller base at depth ~11, 480 steps gave mean 0.153 /
sd 0.067 and a 120-step shortcut mean 0.0217 / sd 0.040, from which 1/64 passed honest
miners 60% and the shortcut 0.23% -- a ~65x advantage against 1.75x at 1/128. Those were
n=4 each and the 0.23% was a Gaussian-tail extrapolation from four points. On this base the
same exponent passes honest miners 20%, so the conclusion inverted.

RE-MEASURED ON THE CURRENT GEOMETRY (2026-11-15), with a GPU trainer and an instrument the
earlier numbers did not have: dev/btm_train_torch.py --gate-stats scores a candidate on 256
RESERVED held-out windows, i.e. 16,128 predictions against the gate's own 63, so the
per-window DISTRIBUTION is visible rather than one sample of it.

    record                      mean improvement   per-window sd   pass rate at 1/128
    2000 steps, B=64                   +0.226          0.155             85.9%
     480 steps, B=64                   +0.063          0.068             45.7%
    forged: random factors at the
    same magnitude, NO training        -0.017          0.030              0.4%

1/128 survives this. A full-effort record is accepted ~86% of the time, a record sitting
exactly on the threshold is the coin flip it ought to be, and a record carrying no work at
all passes 0.4% of windows. A forger gets no sweet spot by scaling: mean damage grows
about quadratically in delta magnitude while the spread grows only linearly, so both a
0.3x and a 3x random delta pass 0/256.

BUT 0.4% IS NOT ZERO, AND THE WINDOW IS GRINDABLE. Its index is a deterministic function
of delta bytes the MINER controls, and testing a candidate costs an apply plus two
64-token forwards -- milliseconds. So a forger re-rolls the window without retraining:
~250 attempts, seconds of GPU time, against hours for an honest record. Commit-then-
evaluate stops a miner TARGETING a window it already knows; it does not stop grinding for
a lucky one. Deriving the index from the block hash INCLUDING THE NONCE would price each
re-roll at a proof-of-work attempt, at the cost that a miner could no longer check its own
record before committing work to it. UNRESOLVED -- and worth resolving before an
activation height freezes the rule.
*/
#define BTM_GATE_SHIFT 7
#define BTM_GATE_FRACTION (1.0f / (float)(1u << BTM_GATE_SHIFT))

/*
AND IT RETARGETS, because a fixed fraction eventually cannot be met.

"Reduce the loss by 1/64" demands exponential improvement forever: after N records the
loss must be <= base * (63/64)^N, which over 272 records is 8.6 -> 0.12 nats. Web text
has an irreducible entropy floor far above that, and total loss is that floor plus a
reducible part, so a fixed fraction of the TOTAL becomes an ever-larger fraction of what
is actually reducible. Depending on where the floor sits (2..4 nats) the 1/64 gate stops
being satisfiable by anyone after roughly 50..90 records, and the chain would stall
permanently -- the same failure as an absolute threshold, one step further out.

So the requirement is scaled by the slot's DIFFICULTY, reusing the node's existing
per-slot retargeting rather than inventing a second control loop:

    required = base_loss * 2^-BTM_GATE_SHIFT * (D / D_0),    D proportional to 1/target

It self-corrects in the right direction with nobody tuning it. As the model improves the
achievable improvement falls, records become scarce, the slot's blocks slow down,
difficulty retargets DOWN, and the bar follows. If someone finds better training, records
arrive fast, difficulty rises, and the bar rises with it.

Two feedback paths are coupled here -- falling loss lowers the bar, which speeds blocks,
which raises difficulty, which raises the bar. Difficulty retargeting is the fast explicit
loop and loss drifts slowly, so this should be stable, but it is worth simulating before
it is relied on.
*/

//! THE DIFFICULTY SCALING IS GONE (2026-12-13), and with it the D_0 constant that was
//! still a placeholder. The requirement was base_loss * g * (D/D_0); it is now base_loss
//! * g.
//!
//! THE CONTROLLER CANCELS A SCALE FACTOR. Its setpoint fixes the acceptance rate, which
//! fixes the requirement relative to the population's improvement distribution, so the
//! PRODUCT g * (D/D_0) is the controlled quantity and g simply moves to offset whatever
//! the scale does. In steady state the scale changed nothing about the bar.
//!
//! What it did change was everything around it. A difficulty swing had to be absorbed by
//! g, out of the 2,435x each way that W=720/K=64 provides -- and a large enough swing
//! saturates the loop, which is the failure that forced K from 64 to 32 once already. It
//! also assumed PoW hashrate tracks available ML compute, where the verdict loop measures
//! the thing itself. And D_0 had to be pinned in a module that is immutable once voted
//! in, the same aging problem the commitment deposit had before a median replaced it.
//!
//! The nBits term was never a feedback loop anyway -- the note above says so:
//! fall-through means a slot's block rate, and hence its nBits, is independent of whether
//! anyone can meet the gate, which is exactly why the verdict loop was added. It survived
//! only as a scale factor, and a scale factor the controller cancels is not worth a
//! consensus constant.
//!
//! TO REVIVE IT, if hashrate should one day raise the bar independently of observed
//! acceptance: btmmoe_difficulty_scale below is retained and unused. D_0 does NOT have to
//! become a constant again -- the genesis block already knows it. verify() is handed
//! nbits, the genesis path is where the state is created, and 4 bytes of state would
//! carry D_0 for the slot's life (the declared size check becomes nb + 4). Bound the
//! result, or a wide swing will saturate the controller as described.

/*
SOLUTION-RATE RETARGETING.

The nBits scaling below is INERT as a feedback loop and survives only as a scale factor.
Fall-through means a slot block with no valid solution is still a VALID block -- it merely
goes unpaid -- so the slot's block rate, and hence its nBits, is independent of whether
anyone can meet the gate. Records becoming unachievable does not slow blocks, so nBits
never falls and the bar never follows. Observed: a 3-record E=32 chain stalled with 6 of 8
attempts failing, and nothing in the native difficulty would ever have noticed.

What tracks solution scarcity is the verdict history, exposed per slot block as
chain.slot_block_solution_valid(i). COUNTING beats timing here, twice over: the native
retargeting already pins the slot interval to ~16 min (NUM_ALGOS=8 x nPowTargetSpacing=2
min) so a count per W blocks IS a rate, and a verdict probe costs one I/O call and ZERO
bytes where reading a timestamp means fetching a ~593 KB block for 4 bytes of header.

With V valid solutions among the last W slot blocks and a target fraction t:

    g = g_0 * 2^(2(V - tW)/K)            required = base_loss * g

WHY THIS IS STATELESS, which is the whole point. The obvious design stores the difficulty
in each record and validates the transition, as Bitcoin stores nBits in a header. That
cannot work here: records exist only when solutions are VALID, so a stalled chain has no
record to carry the difficulty forward and the gate could never loosen itself out of the
stall. Every slot block carries a verdict whether or not it carries a solution, so
deriving g from verdicts is what makes recovery possible at all. The price of
statelessness is that range, responsiveness and noise are all tied to W and K -- there is
no cumulative term to decouple them.

WHY t IS NOT 1. A target of "every block solved" is a boundary, so the loop loses its
error signal: V < W says loosen and V = W says nothing, because V cannot exceed W. g would
ratchet down until everything passes and stay there however easy it became. V = W is
unreachable regardless -- an honest full-effort record fails ~40% of the time at g_0 on
the scoring-window draw alone (sigma 0.067 against mean 0.153, measured), and sequential
records with a 16-min interval leave some blocks with no finished attempt. Driving the bar
below the honest distribution also destroys what the gate is for: at g -> 0 an 11-minute
120-step record is worth the same as a 45-minute 480-step one, so miners rationally race
to the floor, and the only thing left is `improvement > 0`, which we measured records
passing at +0.0096.

WHY t = 1/2 AND k = 2, TOGETHER. Neither is worth having alone: k=2 without a lower t
leaves the bar barely filtering, and t=1/2 without k=2 leaves a forged record 25 tries
from acceptance. Together they are the cheapest point that is safe in BOTH equilibria
below. k=2 costs 103.6% of the current GC_SIMD, so the gas table is raised uniformly by
1.25x -- read as the per-block time slice going 0.5 s -> 0.625 s, which keeps every class
derived from one number and leaves ~20% headroom. Re-derived 2026-12-10 by
dev/btm_gate_measure.py against state tip bf528dd8 (base loss 6.0898), from 5
INDEPENDENTLY TRAINED records per strategy x 256 reserved windows, plus 1000 forged
variants = 256,000 tail draws:

                   mean    within-sd  between-sd  pass@1/128   wall clock
    honest  (2000) +0.0979   0.0861     0.0143      72.3%       9.72 min
    shortcut (480) +0.0313   0.0554     0.0042      35.0%       2.59 min
    forged          -0.0742  0.0652     0.0183       1.658%     -

THE OLD ARGUMENT INVERTED. It said a failed record is not like a failed hash -- it throws
away real training, so wasted attempts have a cost hash PoW does not pay -- and traded
that against discrimination, measured as accepted records per MINUTE: 12x for honest work
at t=3/4, 245x at t=1/2, so 3/4 was ample. On the current numbers the shortcut yields
0.1353 records/min against full effort's 0.0744: it WINS by 1.82x. Two causes, same
direction. Improvement went superlinear -> sublinear in steps (3.13x the improvement for
3.76x the compute, 83% of linear; the 4.17x from scaling by steps was wrong, a cheap
record's fixed startup cost is real). And the honest record's within-window sd/mean rose
0.69 -> 0.89, which drops the t-percentile bar further below its mean and hands that gap
to cheaper work. The old figures came from a base loss of 8.6 and a record worth +0.226.

BETWEEN-RECORD sd IS 6x SMALLER THAN WITHIN-WINDOW sd (0.0143 vs 0.0861). The gate is
overwhelmingly measuring WHICH WINDOW IT DREW, not which record it was handed. That is the
noise floor stated properly for the first time: the superseded figures had only the
between-record term (4..5 records, one window each) and --gate-stats only the
within-window one (one record, 256 windows). Neither had the joint, and t depends on both.

AT k = 1, t = 3/4 IS NOT MERELY LOOSE BUT DEGENERATE. Holding a shortcut population at 75%
acceptance requires the 25th percentile of its improvement, which at k=1 is NEGATIVE: the
gate would have to accept records that make the model WORSE. The target can never exceed
the fraction of attempts that help at all.

k = 2 REPAIRS THAT, AND t = 3/4 IS STILL REJECTED. Averaging two windows shrinks the
shortcut's spread by sqrt(2), which pulls its 25th percentile positive: the bar comes out
at 1/914 of base loss, +0.0067 nats. Not degenerate, but barely filtering -- it accepts
records whose measured improvement is near zero -- and the deposit it implies costs an
honest miner 3.92% of alpha*r per accepted record against 1.27% at t=1/2. Note the usual
argument for the looser target does NOT apply in reverse: a tighter bar does not buy
better records here, because with within-window sd 6x the between-record sd it selects on
the WINDOW DRAW far more than on record quality. t=3/4's only real advantage is 13.0 GPU
minutes per accepted record against 19.4, and that buys nothing for the chain.

AND THE SYSTEM IS BISTABLE, WITH ONE ABSORBING BASIN. The bar settles at the t-percentile
of whatever the population does, so each strategy can sustain its own basin. Measured: the
honest basin exists only for t <= 1/2 (at t=0.6 the shortcut wins 1.15x at the honest
bar); the SHORTCUT basin is self-sustaining at every t and every k tried, down to 1.07x at
k=4, t=1/4. So there is no path back -- once the population goes cheap the bar follows it
and the incentive to return never appears.

Which kills the obvious idea of choosing the basin with g_0. The crossover bar at k=1 is
about 1/74, and the honest equilibrium at t=1/2 is 1/64.3: a 13% margin in g. Against it,
this controller's OWN binomial jitter at t=1/2 is sigma_V = sqrt(W/4) = 11.3, and d(log2
g) = (2/K)*sigma_V = 0.71, i.e. a 1 sigma LOOSENING of 39%.

    k        honest-basin margin in g    escapes at
    1                 13%                   0.3 sigma
    2                 28%                   0.8 sigma
    4                >=52%                  1.8 sigma

Every setting escapes on an ordinary excursion, and the migration is one-way. Starting in
the honest basin only delays it, so the design has to be safe in the SHORTCUT basin. Nor
is the jitter cheaply reduced: raising W grows the absolute deviation in (V - tW) while K
is fixed, making it worse, and K=64 was already rejected above for losing tightening
range.

WHAT A FORGER COSTS IN THAT BASIN -- random factors at honest magnitude, no training, with
each attempt requiring its own committed deposit:

    k=1    best 41:1 at t=1/4      deposit a*r/122      honest pays 2.46% per record
    k=2         157:1 at t=1/2     deposit a*r/157      honest pays 0.64%
    k=4       3,845:1 at t=1/2     deposit a*r/3845     honest pays 0.03%

k=1 cannot be rescued by t: its whole range is 22:1 to 41:1. The reason is an inversion in
the sds -- the forged sd (0.0652) now EXCEEDS the shortcut's (0.0554), where on the old
figures it was half of it. Raising the bar therefore pushes the forger into his tail no
faster than it pushes the marginal miner into hers, so t buys a factor of 2 across its
entire range while k buys 6..25x per doubling: k shrinks both sds by sqrt(k) while the
mean gap (-0.0742 against +0.0313) stays put.

THE PRICE OF t = 1/2: 19.4 GPU minutes per accepted record against 13.4 at 3/4, i.e. 45%
more training discarded. Do NOT also claim better records from the higher bar -- with
within-window sd 6x the between-record sd, raising the bar selects on the WINDOW DRAW far
more than on model quality, which is the grinding problem wearing a different hat.

THE TAIL IS THINNER THAN GAUSSIAN, 0.82x at z=1 falling to 0.25x at z=3..4, so normal-tail
extrapolation here is CONSERVATIVE. The "1.6x fatter than Gaussian" this file used to
report was one window out of 256, which is what a Poisson interval on a single event looks
like. The forged pass rate still quadrupled, 0.40% -> 1.658%, and not from tail shape: the
forged distribution is 2.2x WIDER than it was (sd 0.030 -> 0.0652). No argument about
tails would have caught that.

HONEST LIMITS. 5 records per strategy, so between-record sd has 4 degrees of freedom.
Records-per-minute assumes blocks are UNCONTESTED; only one record lands per slot block,
and with rival miners the game is best-attempt-wins, which favours full effort -- the
bistability verdict rests on that assumption. The magnitude sweep confirms 1.0x is a sharp
optimum for a forger (0.391% at 0.3x, 1.738% at 1.0x, 0% at 3x and 10x), so variance
cannot be bought by scaling. Table rows below the 1/256,000 resolution floor are bootstrap
combinatorics, not data.

WHAT W=720, K=64, t=1/2 ACTUALLY GIVE:

    window                        720 slot blocks = 8.0 days at 16 min
    loosening range (V -> 0)      2^-11.25 = 1/2,435
    tightening range (V -> W)     2^11.25  = 2,435x
    step per block                2^(2/64) = +2.2%
    binomial jitter               sigma_V = sqrt(W*t*(1-t)) = 13.4 -> +34% / -25% in g
    recovery, 10x too loose       64*log2(10)  = 213 blocks ~ 2.4 days
    recovery, 100x too loose      64*log2(100) = 425 blocks ~ 4.7 days

Recovery derived rather than inherited: tightening by X needs (V - tW) to rise by
(K/2)*log2(X), and V is a WINDOWED count, so with every slot block carrying a valid
solution it rises by (1 - t) = 0.5 per block -- hence K*log2(X) blocks, independent of W.
The t=3/4 figures these replace (71 and 142 blocks) were "the K=64 ones halved, not
re-derived independently", and they satisfy that relation at no t.

WHY W AND K MOVED TOGETHER (2026-12-12), from W=512, K=32. At t=1/2 the structure is

    jitter ~ sqrt(W) / K          range exponent = W / K

so at a FIXED range the jitter falls as 1/sqrt(W): W=180/K=16, W=360/K=32, W=720/K=64 and
W=1440/K=128 all give 2,435x of travel, at +79%, +51%, +34% and +23% per sigma
respectively. A bigger window with K scaled to match is strictly quieter for the same
reach, and the noise is what every basin margin in the t paragraph above is measured
against. This is that trade taken one step: half the jitter of W=720/K=32, and 150x more
tightening range than the W=512/K=64 setup that FAILED and forced K down to 32.

A SMALLER WINDOW IS WORSE ON BOTH AXES, which is not obvious. W=90 at K=32 caps travel at
7x each way -- below the 16x that already failed -- and buying the range back at W=90
needs K=8, which is +127% per sigma. Nor does a short window make the loop faster: the
step is 2^(2/K) and recovery is K*log2(X) blocks, both independent of W. W caps total
travel and sets the sampling noise; K sets the speed. What a short window genuinely does
is turn over sooner, so the loop NOTICES a regime change earlier while still moving at the
same rate once it has.

THE COST OF K=64 IS SPEED: 213 blocks to walk back 10x rather than 106. Acceptable because
loosening stays generously ranged at 2,435x, and a gate that is too easy still produces
some useful work where a stalled one produces none.

W ALSO SETS THE DEPOSIT MEDIAN'S SAMPLE COUNT (BTM_COMMIT_FEE_DIVISOR below). Only slot
blocks carrying a valid solution contribute, so at t=1/2 roughly half the window: ~360
samples at W=720, hence ~181 blocks of this slot needed to move the median. At W=90 it
would be ~23, which gives back most of what choosing the median over the mean was for.

AND W=720/K=64 IS THE QUIETEST CONFIGURATION REACHABLE, not merely a step along a line.
The 1/sqrt(W) improvement needs K to scale with W, and K is capped at 64 by btmmoe_root2_
(the #error below): W=1440 would want K=128, which does not exist without extending that
table, and W=1440 at K=64 would halve the range to 49x while making the jitter worse. So
anyone reading "a bigger window is strictly quieter" should read the cap with it.

HISTORICAL, WHY K WENT 64 -> 32 IN 2026-12 AND BACK TO 64 A WEEK LATER. Retained because
the first move was right on its own terms and the reversal is not a retraction: K=64
failed on RANGE at W=512, and W=720 fixed the range. At K=64 this had only 16x of
TIGHTENING, and the comment
here flagged that as "the first constant to revisit if saturation is ever observed",
noting that the measurements behind g_0 came from one CPU thread at ~45 tokens/s "where a
GPU would be ~1000x faster". That stopped being hypothetical: the GPU trainer now sustains
~15,000 tokens/s (~330x that thread), and giving records a delta on wte -- the output
embedding, previously frozen at its random init and unreachable by any record -- produced
a SINGLE record worth +1.42 nats where the prior regime yielded +0.1. Achievable
improvement has already moved far more than 16x relative to whatever g_0 was calibrated
against, so at K=64 V would pin at W immediately and the loop would lose its error signal
in the tightening direction -- the degenerate state targeting t=1 was rejected for.

THE COST IS REAL: jitter doubles to +/-53%. The gate's threshold now wobbles by half its
value from binomial noise in V alone, on top of per-window scoring noise already measured
at sd/mean ~= 1.0. Two independent sources of that size mean a record near the bar passes
or fails substantially on luck. That is survivable because the gate is a long-run economic
filter rather than a per-record verdict, but it is the argument for multi-window scoring
getting the gas headroom it needs, not against it.

Loosening stays generously ranged, which is the right asymmetry: a stalled chain produces
NO useful work, while a too-easy gate still produces some.

EXPECT A SLOW START. A fresh chain's achievable improvement collapses far faster than this
rule averages: the measured E=32 chain fell ~100x between genesis and depth 3 (0.148 ->
0.0015 as a fraction of loss) while the window spans 512 blocks. So a new chain stalls for
roughly its first 3 days while the gate catches up. That is a slow controller meeting a
fast transient, not a defect.

WIRED. verify() counts the window through btmchain_count_valid (llmc/btmchain.h), which
probes chain.slot_block_solution_valid per slot block, and feeds V and W to
btmmoe_gate_fraction above. W=512 probes cost 512 I/O calls and ZERO bytes, against a
budget of 4096 that the rest of a record's verification uses 86 of. An earlier version of
this note said the path was missing; it was not, and the note outlived the gap.
*/
#define BTM_GATE_WINDOW 720        //!< W: slot blocks counted (~8.0 days at 16 min)
//! K, as a BIT COUNT because the exact-power loop in btmmoe_gate_fraction indexes
//! btmmoe_root2_ by it: bit b of the fractional part contributes 2^(2^b / K), which is
//! root2_[BITS-1-b]. Writing K as a literal and leaving that indexing hardcoded is how
//! you get a gate that computes a different power than it documents -- it would compile,
//! run, and silently retarget to the wrong bar.
#define BTM_GATE_DAMP_BITS 6
#define BTM_GATE_DAMP (1 << BTM_GATE_DAMP_BITS)  //!< K: one extra valid solution moves g by 2^(2/K)
#if BTM_GATE_DAMP_BITS > 6
#error "btmmoe_root2_ only holds 2^(1/2^(n+1)) for n = 0..5, so K cannot exceed 64"
#endif
#define BTM_GATE_TARGET_NUM 1      //!< t = NUM/DEN of the window expected to be valid
#define BTM_GATE_TARGET_DEN 2

//! k: corpus windows the gate scores and averages. See the t paragraph above for why it
//! is 2 and not 1 -- at k=1 a zero-work record is ~25 tries from acceptance and no value
//! of t fixes it, because the forged spread exceeds the marginal miner's. Measured at 2:
//! 82.59% of GC_SIMD after that table was raised 1.25x, and k=3 would not fit.
//!
//! NOT "BTM_GATE_WINDOWS". That name differed from BTM_GATE_WINDOW -- W, the 720 SLOT
//! BLOCKS the retarget counts verdicts over -- by one letter, for two values with nothing
//! in common. In a header whose history is largely figures being misread, that is a trap
//! rather than a terseness.
#define BTM_GATE_K 2

//! N: how many slot blocks a commitment stays usable for, counted as
//! chain.commitment's slot_depth (1 = none intervened). THE DEPOSIT IS WORTHLESS WITHOUT
//! THIS. A forged delta does not depend on the base state, so a committed variant is
//! re-scored against a new base every time a record lands; an inventory bought once would
//! then yield fresh draws forever and the steady-state cost per forgery would fall to ONE
//! commitment, less than an honest miner pays per accepted record. 1 rather than 2 because
//! the ratio halves with every extra block of life, and a reveal that misses its window
//! loses only the deposit -- while a miner who censors one to collect it gives up ~78x
//! more in the inclusion incentive (doc sec 4.2).
#define BTM_COMMIT_EXPIRY_BLOCKS 1

//! The deposit, as a DIVISOR of the slot's recent dynamic payments rather than an amount.
//!
//! The required fee is `median(alpha*r over the last W slot blocks that carried a valid
//! solution) / BTM_COMMIT_FEE_DIVISOR`, read through chain.reward_median. 158 is the
//! measured number of attempts a forged record needs per acceptance at k=2, t=1/2
//! (p_forged = 6.33e-3), so a forger's forfeited attempts cost about one dynamic share
//! and an honest miner pays it on each of the 1/t = 2 attempts an accepted record takes
//! -- 1.27% of what they are competing for.
//!
//! A FRACTION, NOT A CONSTANT, and that is the whole point. A satoshi amount would have to
//! be sized against a prize that moves: Bitmark's subsidy is scaled per algo by hashrate
//! (2.51..3.79 BTM across slots at height 2,512,141) and steps down an emission ladder
//! every ~394,000 blocks, and in the long run the reward is dominated by FEES, which are
//! volatile per block and eventually all there is. A fixed deposit fails in both
//! directions there: below the prize in a rich block, so forging pays; above it in a poor
//! one, so an honest miner pays more than the record is worth and the slot stalls. A
//! fraction of a measured prize tracks every regime with nothing to re-pin, which matters
//! for a module that is immutable once voted in.
//!
//! WHY THE MEDIAN AND NOT THE MEAN. alpha*r is partly attacker-controlled: a slot's own
//! miner can inflate r on their own block by paying themselves a large fee, which costs
//! them nothing because they collect it. The mean is linear in every sample, so ONE such
//! block moves it by alpha*F/W -- a 1000 BTM self-paid fee raises a 1.9 BTM mean by 37%
//! from a single block. That is a griefing vector: it raises everyone's deposit and
//! prices honest miners out. Moving the median needs more than half the window's accepted
//! records, ~181 blocks of this slot, which is days of majority slot hashrate. The median
//! is also steadier when a slot has only a handful of accepted records in the window.
//!
//! EVEN COUNTS TAKE THE UPPER of the two middle values. Not their mean: that reintroduces
//! a division and a rounding rule to get wrong. Upper rather than lower on the same
//! asymmetry as everything else here -- under-pricing lets a forgery through, which folds
//! a harmful delta into the state permanently, where over-pricing costs honest miners a
//! fraction of a percent.
//!
//! ZERO IS A VALID ANSWER and must stay one. A slot with no accepted record in the whole
//! window has no median, so the requirement is zero and attempts are free. That is
//! deliberate: a stalled slot is the one failure this whole control loop exists to
//! prevent, and a deposit that kept rising as the slot died would price the gate out of
//! its own recovery.
#define BTM_COMMIT_FEE_DIVISOR 158

//! 2^(1/2^(n+1)) for n = 0..5, enough to build any 2^(f/64) for integer f.
static const double btmmoe_root2_[6] = {
    1.4142135623730951, 1.1892071150027210, 1.0905077326652577,
    1.0442737824274138, 1.0218971486541166, 1.0108892860517005
};

//! The gate fraction g for a window of `window` slot blocks holding `valid` valid
//! solutions. Returns exactly BTM_GATE_FRACTION when the window is on target.
//!
//! A `window` of 0 -- a chain younger than the averaging period, where no rate exists
//! yet -- yields the base fraction, which is the right default rather than an extreme.
static inline float btmmoe_gate_fraction(uint32_t valid, uint32_t window) {
    if (window == 0u) return BTM_GATE_FRACTION;
    if (valid > window) valid = window;           /* nonsense input: clamp, never UB */
    long target = ((long)window * BTM_GATE_TARGET_NUM) / BTM_GATE_TARGET_DEN;
    long num = 2 * ((long)valid - target);        /* g = g_0 * 2^(num/K) */

    long whole = num / BTM_GATE_DAMP;
    long frac  = num % BTM_GATE_DAMP;             /* C99: sign follows num */
    double g = (double)BTM_GATE_FRACTION;
    for (long i = 0; i < whole; i++) g *= 2.0;    /* exact */
    for (long i = 0; i > whole; i--) g *= 0.5;    /* exact */
    if (frac) {
        int neg = frac < 0;
        long f = neg ? -frac : frac;              /* 0 < f < K = 2^BTM_GATE_DAMP_BITS */
        for (int b = 0; b < BTM_GATE_DAMP_BITS; b++) {
            if (f & (1L << b)) {                  /* bit b contributes 2^(2^b / K) */
                double r = btmmoe_root2_[BTM_GATE_DAMP_BITS - 1 - b];
                g = neg ? g / r : g * r;
            }
        }
    }
    return (float)g;
}

//! RETAINED BUT UNUSED. The gate no longer scales by difficulty -- see the note above
//! BTM_GATE_FRACTION's neighbourhood for why -- and this is kept only so reviving the idea
//! does not mean re-deriving the exact arithmetic below.
//!
//! D/D_0 = target_0/target, from two compact nBits values.
//!
//! Computed from the compact FIELDS rather than by materialising two 256-bit targets and
//! dividing: target = mantissa * 2^(8*(exponent-3)), so
//!
//!     target_0/target = (m0/m) * 2^(8*(e0-e))
//!
//! Both mantissas are 23-bit, hence exact in f64, and the power of two is applied by
//! exact doubling. That removes the only real hazard in this idea -- a 256-bit-to-float
//! conversion whose rounding would have to be specified and matched by every verifier.
static inline float btmmoe_difficulty_scale(uint32_t nbits0, uint32_t nbits) {
    uint32_t m0 = nbits0 & 0x007fffffu;
    uint32_t m  = nbits  & 0x007fffffu;
    int e0 = (int)(nbits0 >> 24);
    int e  = (int)(nbits  >> 24);
    if (m0 == 0u || m == 0u) {
        // A zero mantissa is not a legal target. Return a scale that makes the
        // requirement unmeetable rather than trivially met.
        float huge = 1.0f;
        for (int i = 0; i < 40; i++) huge *= 1e3f;   // -> +inf
        return huge;
    }
    double q = (double)m0 / (double)m;
    int k = 8 * (e0 - e);
    if (k > 512) k = 512;            // clamp: a hostile nBits must not overflow the loop
    if (k < -512) k = -512;
    while (k > 0) { q *= 2.0; k--; }
    while (k < 0) { q *= 0.5; k++; }
    return (float)q;
}

//! Does this record clear the gate? `base_loss` is the loss of the chain WITHOUT the
//! record, `val_loss` with it, both on the record's own window.
//!
//! The test is phrased as `improvement >= required` rather than as a rejection
//! `improvement < required`, so that a NaN loss -- from a delta that poisons the forward
//! pass -- is REJECTED. Every comparison against NaN is false, which makes the positive
//! form fail closed and the negated form fail OPEN. The difference is a record that
//! should score as having no valid solution being accepted instead.
//!
//! `improvement > 0` is required independently of the scaled threshold. Difficulty can
//! retarget down to the slot's pow limit, which drives `required` toward zero, and a
//! zero requirement would admit a record that changes nothing -- or, with the >= test,
//! one that makes the model worse by nothing at all. A record must improve the model to
//! be a solution, at any gate fraction; that is the floor retargeting may not erode.
//! The requirement, given a gate fraction `g`. `g` is BTM_GATE_FRACTION when no verdict
//! history is available and btmmoe_gate_fraction(V, W) when it is.
//!
//! TAKES NO nbits. It used to, for a D/D_0 factor the controller cancelled; a parameter
//! that cannot change the answer is worse than no parameter, because the next reader
//! assumes the gate tracks difficulty.
static inline float btmmoe_gate_required_g(float base_loss, float g) {
    return base_loss * g;
}

static inline int btmmoe_gate_passes_g(float base_loss, float val_loss, float g) {
    float improvement = base_loss - val_loss;
    float required = btmmoe_gate_required_g(base_loss, g);
    return improvement > 0.0f && improvement >= required;
}

//! The unretargeted forms, at the base fraction. Used where no verdict history exists.
static inline int btmmoe_gate_passes(float base_loss, float val_loss) {
    return btmmoe_gate_passes_g(base_loss, val_loss, BTM_GATE_FRACTION);
}
static inline float btmmoe_gate_required(float base_loss) {
    return btmmoe_gate_required_g(base_loss, BTM_GATE_FRACTION);
}

// fill the 18 MoE parameter tensor sizes (Vp = padded vocab)
static inline void btmmoe_fill_param_sizes(size_t* param_sizes, int Vp, int maxT, int L, int C, int E) {
    param_sizes[0]  = (size_t)Vp * C;              // wte
    param_sizes[1]  = (size_t)maxT * C;            // wpe
    param_sizes[2]  = (size_t)L * C;               // ln1w
    param_sizes[3]  = (size_t)L * C;               // ln1b
    param_sizes[4]  = (size_t)L * 3*C * C;         // qkvw
    param_sizes[5]  = (size_t)L * 3*C;             // qkvb
    param_sizes[6]  = (size_t)L * C * C;           // attprojw
    param_sizes[7]  = (size_t)L * C;               // attprojb
    param_sizes[8]  = (size_t)L * C;               // ln2w
    param_sizes[9]  = (size_t)L * C;               // ln2b
    param_sizes[10] = (size_t)L * E * 4*C * C;     // expert fcw
    param_sizes[11] = (size_t)L * E * 4*C;         // expert fcb
    param_sizes[12] = (size_t)L * E * C * 4*C;     // expert fcprojw
    param_sizes[13] = (size_t)L * E * C;           // expert fcprojb
    param_sizes[14] = (size_t)C;                   // lnfw
    param_sizes[15] = (size_t)C;                   // lnfb
    param_sizes[16] = (size_t)L * E * C;           // routerw
    param_sizes[17] = (size_t)L * E;               // routerb
}

static inline void btmmoe_tensor_offsets(const size_t* param_sizes, size_t out_offsets[BTMMOE_NUM_TENSORS]) {
    size_t off = 0;
    for (int i = 0; i < BTMMOE_NUM_TENSORS; i++) { out_offsets[i] = off; off += param_sizes[i]; }
}

// start of expert e's matrix (type 10 or 12) of layer l
static inline size_t btmmoe_expert_matrix_offset(int type, int layer, int expert, int C, int E,
                                                 const size_t* tensor_offsets) {
    size_t mat = (size_t)4*C * C; // both expert matrix kinds have 4C*C elements
    return tensor_offsets[type] + ((size_t)layer * E + expert) * mat;
}

// (out, in) dims of an expert matrix kind
static inline void btmmoe_expert_dims(int type, int C, int* out, int* in) {
    if (type == 10) { *out = 4*C; *in = C;   } // expert fcw
    else            { *out = C;   *in = 4*C; } // expert fcprojw (type 12)
}

// ----------------------------------------------------------------------------
// deterministic upcycle: dense 16-tensor params -> MoE 18-tensor params.
// dense_sizes/dense_offsets describe the depth-matched DENSE model.
// Exactly function-preserving under k>=2 renormalized top-k gating (see banner).
static inline void btmmoe_upcycle(float* moe_params, const size_t* moe_sizes, const size_t* moe_offsets,
                                  const float* dense_params, const size_t* dense_sizes, const size_t* dense_offsets,
                                  int L, int C, int E) {
    // tensors 0..9, 14, 15: verbatim copies
    for (int t = 0; t < 16; t++) {
        if (t >= 10 && t <= 13) continue;
        memcpy(moe_params + moe_offsets[t], dense_params + dense_offsets[t],
               dense_sizes[t] * sizeof(float));
    }
    // FFN tensors 10..13: every expert = copy of the dense layer FFN
    for (int t = 10; t <= 13; t++) {
        size_t slice = dense_sizes[t] / (size_t)L; // dense per-layer slice
        for (int l = 0; l < L; l++) {
            const float* src = dense_params + dense_offsets[t] + (size_t)l * slice;
            for (int e = 0; e < E; e++) {
                memcpy(moe_params + moe_offsets[t] + ((size_t)l * E + e) * slice,
                       src, slice * sizeof(float));
            }
        }
    }
    // router: zeros (moe_params assumed zero-initialized by the caller)
    (void)moe_sizes; (void)C;
}

// ----------------------------------------------------------------------------
// consensus top-k selection: scan experts in ascending index order, strictly
// greater logit wins => equal logits keep the lower index. Returns indices in
// ASCENDING expert order in sel[], gates renormalized by softmax over selected.
static inline void btmmoe_topk_gates(const float* logits, int E, int k, int* sel, float* gates) {
    // selection: repeatedly take the max not yet selected (stable by index)
    for (int s = 0; s < k; s++) {
        int best = -1;
        float bestv = 0.0f;
        for (int e = 0; e < E; e++) {
            int taken = 0;
            for (int t = 0; t < s; t++) if (sel[t] == e) { taken = 1; break; }
            if (taken) continue;
            if (best == -1 || logits[e] > bestv) { best = e; bestv = logits[e]; }
        }
        sel[s] = best;
    }
    // sort selected ascending (deterministic canonical order; k is tiny)
    for (int a = 0; a < k; a++) {
        for (int b = a + 1; b < k; b++) {
            if (sel[b] < sel[a]) { int tmp = sel[a]; sel[a] = sel[b]; sel[b] = tmp; }
        }
    }
    // softmax over the selected logits (max-subtracted, in ascending sel order)
    float maxl = logits[sel[0]];
    for (int s = 1; s < k; s++) if (logits[sel[s]] > maxl) maxl = logits[sel[s]];
    float sum = 0.0f;
    for (int s = 0; s < k; s++) {
        gates[s] = expf(logits[sel[s]] - maxl);
        sum += gates[s];
    }
    for (int s = 0; s < k; s++) gates[s] /= sum;
}

// ----------------------------------------------------------------------------
// MoE-aware record walking/application (handles delta types 0..3)

static inline size_t btmmoe_entry_size(const unsigned char* e, size_t max_bytes, int C) {
    if (max_bytes < 4) return 0;
    int type = e[0];
    int dtype = e[2];
    int r = e[3];
    if (dtype == BTM2_DELTA_LORA_INT8) {
        int out, in;
        if (!(type == 4 || type == 6)) return 0; // dense LoRA: attention matrices only in MoE models
        btm2_lora_dims(type, C, &out, &in);
        return 4 + 4 + (size_t)out * r + (size_t)r * in;
    }
    if (dtype == BTM2_DELTA_LORA_EXPERT) {
        int out, in;
        if (!(type == 10 || type == 12)) return 0;
        if (r <= 0) return 0;
        btmmoe_expert_dims(type, C, &out, &in);
        return 4 + 8 + (size_t)out * r + (size_t)r * in; // + expert_id/reserved/scales
    }
    if (dtype == BTM2_DELTA_DENSE) {
        if (max_bytes < 8) return 0;
        uint32_t numel;
        memcpy(&numel, e + 4, 4);
        return 8 + (size_t)numel * 4;
    }
    if (dtype == BTM2_DELTA_SPARSE) {
        if (max_bytes < 8) return 0;
        uint32_t count;
        memcpy(&count, e + 4, 4);
        return 8 + (size_t)count * 8;
    }
    return 0;
}

static inline size_t btmmoe_record_size(const unsigned char* rec, size_t max_bytes, int C) {
    if (max_bytes < BTM2_HEADER_BYTES) return 0;
    uint16_t n_entries;
    memcpy(&n_entries, rec + 32, 2);
    size_t off = BTM2_HEADER_BYTES;
    for (uint16_t i = 0; i < n_entries; i++) {
        size_t esz = btmmoe_entry_size(rec + off, max_bytes - off, C);
        if (esz == 0 || off + esz > max_bytes) return 0;
        off += esz;
    }
    return off;
}

static inline int btmmoe_apply_record(float* params, const unsigned char* rec, size_t rec_bytes,
                                      int L, int C, int E,
                                      const size_t* param_sizes, const size_t* tensor_offsets) {
    uint16_t n_entries;
    memcpy(&n_entries, rec + 32, 2);
    const unsigned char* e = rec + BTM2_HEADER_BYTES;
    size_t left = rec_bytes - BTM2_HEADER_BYTES;
    for (uint16_t i = 0; i < n_entries; i++) {
        size_t esz = btmmoe_entry_size(e, left, C);
        if (esz == 0 || esz > left) return -1;
        int type = e[0];
        int layer = e[1];
        int dtype = e[2];
        int r = e[3];
        if (dtype == BTM2_DELTA_LORA_INT8) { // dense attention matrices
            int out, in;
            btm2_lora_dims(type, C, &out, &in);
            uint16_t sA, sB;
            memcpy(&sA, e + 4, 2);
            memcpy(&sB, e + 6, 2);
            const int8_t* A = (const int8_t*)(e + 8);
            const int8_t* B = A + (size_t)out * r;
            btm2_apply_lora_int8(params + btm2_matrix_offset(type, layer, C, tensor_offsets),
                                 out, in, r, A, B, sA, sB);
        } else if (dtype == BTM2_DELTA_LORA_EXPERT) {
            int out, in;
            btmmoe_expert_dims(type, C, &out, &in);
            uint16_t expert_id, sA, sB;
            memcpy(&expert_id, e + 4, 2);
            memcpy(&sA, e + 8, 2);
            memcpy(&sB, e + 10, 2);
            if ((int)expert_id >= E) return -1;
            const int8_t* A = (const int8_t*)(e + 12);
            const int8_t* B = A + (size_t)out * r;
            btm2_apply_lora_int8(params + btmmoe_expert_matrix_offset(type, layer, expert_id, C, E, tensor_offsets),
                                 out, in, r, A, B, sA, sB);
        } else if (dtype == BTM2_DELTA_DENSE) {
            uint32_t numel;
            memcpy(&numel, e + 4, 4);
            size_t slice = param_sizes[type] / (size_t)L; // types 16/17 are layered
            if (type < 2 || type == 14 || type == 15) slice = param_sizes[type];
            if ((size_t)numel != slice) return -1;
            memcpy(params + tensor_offsets[type] + (size_t)layer * slice, e + 8, (size_t)numel * 4);
        } else { // sparse overwrite
            uint32_t count;
            memcpy(&count, e + 4, 4);
            size_t slice = param_sizes[type] / (size_t)L;
            if (type < 2 || type == 14 || type == 15) slice = param_sizes[type];
            size_t base = tensor_offsets[type] + (size_t)layer * slice;
            for (uint32_t j = 0; j < count; j++) {
                uint32_t idx; float val;
                memcpy(&idx, e + 8 + (size_t)j * 8, 4);
                memcpy(&val, e + 8 + (size_t)j * 8 + 4, 4);
                if (idx < slice) params[base + idx] = val;
            }
        }
        e += esz;
        left -= esz;
    }
    return 0;
}

#endif // BTMMOE_H

// ============================================================================
// Trunk extensions: expert hidden width H as a parameter, router LoRA, and a
// direct fixed-seed MoE base init (no dense pre-phase / upcycle at genesis).
// Additive API -- the toy (H = 4C) continues to use the functions above.

// 18 tensor sizes with explicit expert hidden width H
static inline void btmmoe_fill_param_sizes_h(size_t* param_sizes, int Vp, int maxT,
                                             int L, int C, int E, int H) {
    param_sizes[0]  = (size_t)Vp * C;
    param_sizes[1]  = (size_t)maxT * C;
    param_sizes[2]  = (size_t)L * C;
    param_sizes[3]  = (size_t)L * C;
    param_sizes[4]  = (size_t)L * 3*C * C;
    param_sizes[5]  = (size_t)L * 3*C;
    param_sizes[6]  = (size_t)L * C * C;
    param_sizes[7]  = (size_t)L * C;
    param_sizes[8]  = (size_t)L * C;
    param_sizes[9]  = (size_t)L * C;
    param_sizes[10] = (size_t)L * E * H * C;   // expert fcw (H, C) each
    param_sizes[11] = (size_t)L * E * H;
    param_sizes[12] = (size_t)L * E * C * H;   // expert fcprojw (C, H) each
    param_sizes[13] = (size_t)L * E * C;
    param_sizes[14] = (size_t)C;
    param_sizes[15] = (size_t)C;
    param_sizes[16] = (size_t)L * E * C;       // routerw (E, C) per layer
    param_sizes[17] = (size_t)L * E;           // routerb
}

static inline void btmmoe_expert_dims_h(int type, int C, int H, int* out, int* in) {
    if (type == 10) { *out = H; *in = C; }
    else            { *out = C; *in = H; } // type 12
}

static inline size_t btmmoe_expert_matrix_offset_h(int type, int layer, int expert,
                                                   int C, int H, int E, const size_t* tensor_offsets) {
    size_t mat = (size_t)H * C;
    return tensor_offsets[type] + ((size_t)layer * E + expert) * mat;
}

// LoRA dims for dense-LoRA (delta_type 1) tensors in trunk models: attention
// matrices plus the router matrix (type 16, (E, C) per layer slice)
//! Dimensions of a dense LoRA'd matrix, DERIVED from the type -- never read out of the
//! record, so a hostile entry cannot declare its own shape.
//!
//! TYPE 0 IS wte, and it is the odd one out in two ways. It has no layer dimension, so
//! its slice is the whole tensor and `layer` must be 0 (callers below enforce that). And
//! it needs V, which is why every function in this family carries V: param_sizes[0] is
//! Vp*C with Vp the PADDED vocab, so V cannot be recovered from it.
//!
//! WHY wte IS IN THE RECORD AT ALL. It was not, until measurement showed why it had to
//! be. wte is weight-tied as the lm_head, genesis fills it at random, and with no entry
//! covering it the output projection was a fixed random 768->V map for the life of the
//! chain: the model could learn how to compute, but had no parameter anywhere that says
//! what a given token looks like at the output. Measured consequence -- the state
//! asymptoted just above the corpus's UNIGRAM entropy (7.50 nats; the state reached 7.79
//! and improvement per record decayed as e^(-4.13 dL) toward that floor). A rank-r entry
//! here gives A shape (V, r): r learnable features with a free coefficient per token,
//! which is exactly the shape unigram structure needs and the chain previously had none
//! of. One column of A can simply be log p.
//!
//! Adding this type is backward compatible: the verifier applies whatever entries a
//! record carries and enforces no canonical list, so records written before it (which
//! have no type-0 entry) still parse, apply and score unchanged.
static inline int btmmoe_lora_dims_r(int type, int C, int E, int V, int* out, int* in) {
    if      (type == 0)  { *out = V;   *in = C; }  // wte / lm_head: no layer dimension
    else if (type == 4)  { *out = 3*C; *in = C; }
    else if (type == 6)  { *out = C;   *in = C; }
    else if (type == 16) { *out = E;   *in = C; }
    else return -1;
    return 0;
}

//! Base offset of a dense LoRA'd matrix, and the guard that keeps type 0 honest. Shared
//! by the apply and the range walk so the two cannot drift: a range the walk misses is a
//! weight the node never persists.
static inline int btmmoe_lora_base(int type, int layer, int L, const size_t* param_sizes,
                                   const size_t* tensor_offsets, size_t* base) {
    if (type == 0) {
        if (layer != 0) return -1;      // wte is not per-layer; a nonzero layer is malformed
        *base = tensor_offsets[0];
        return 0;
    }
    *base = tensor_offsets[type] + (size_t)layer * (param_sizes[type] / (size_t)L);
    return 0;
}

static inline size_t btmmoe_entry_size_h(const unsigned char* e, size_t max_bytes,
                                         int C, int H, int E, int V) {
    if (max_bytes < 4) return 0;
    int type = e[0];
    int dtype = e[2];
    int r = e[3];
    if (dtype == BTM2_DELTA_LORA_INT8) {
        int out, in;
        if (btmmoe_lora_dims_r(type, C, E, V, &out, &in) != 0) return 0;
        if (r <= 0) return 0;
        return 4 + 4 + (size_t)out * r + (size_t)r * in;
    }
    if (dtype == BTM2_DELTA_LORA_EXPERT) {
        int out, in;
        if (!(type == 10 || type == 12)) return 0;
        if (r <= 0) return 0;
        btmmoe_expert_dims_h(type, C, H, &out, &in);
        return 4 + 8 + (size_t)out * r + (size_t)r * in;
    }
    if (dtype == BTM2_DELTA_CORPUS_PROOF) {
        if (max_bytes < BTM2_PROOF_FIXED_BYTES) return 0;
        int depth = e[BTM2_PROOF_FIXED_BYTES - 1];
        // A hostile depth must not produce an absurd size; 64 bounds any tree a u64 index
        // can address (BTMC_MAX_DEPTH). A wrong-but-plausible depth simply folds to the
        // wrong root and the record scores as having no valid solution.
        if (depth > 64) return 0;
        return (size_t)BTM2_PROOF_FIXED_BYTES + (size_t)depth * 32;
    }
    if (dtype == BTM2_DELTA_DENSE || dtype == BTM2_DELTA_SPARSE) {
        if (max_bytes < 8) return 0;
        uint32_t n;
        memcpy(&n, e + 4, 4);
        return 8 + (size_t)n * (dtype == BTM2_DELTA_DENSE ? 4 : 8);
    }
    return 0;
}

static inline size_t btmmoe_record_size_h(const unsigned char* rec, size_t max_bytes,
                                          int C, int H, int E, int V) {
    if (max_bytes < BTM2_HEADER_BYTES) return 0;
    uint16_t n_entries;
    memcpy(&n_entries, rec + 32, 2);
    size_t off = BTM2_HEADER_BYTES;
    for (uint16_t i = 0; i < n_entries; i++) {
        size_t esz = btmmoe_entry_size_h(rec + off, max_bytes - off, C, H, E, V);
        if (esz == 0 || off + esz > max_bytes) return 0;
        off += esz;
    }
    return off;
}

static inline int btmmoe_apply_record_h(float* params, const unsigned char* rec, size_t rec_bytes,
                                        int L, int C, int E, int H, int V,
                                        const size_t* param_sizes, const size_t* tensor_offsets) {
    uint16_t n_entries;
    memcpy(&n_entries, rec + 32, 2);
    const unsigned char* e = rec + BTM2_HEADER_BYTES;
    size_t left = rec_bytes - BTM2_HEADER_BYTES;
    for (uint16_t i = 0; i < n_entries; i++) {
        size_t esz = btmmoe_entry_size_h(e, left, C, H, E, V);
        if (esz == 0 || esz > left) return -1;
        int type = e[0];
        int layer = e[1];
        int dtype = e[2];
        int r = e[3];
        if (dtype == BTM2_DELTA_CORPUS_PROOF) {
            // Carries the scored window, not a weight delta: nothing to apply. Its
            // contents are checked by the verifier's scoring path, not here.
        } else if (dtype == BTM2_DELTA_LORA_INT8) {
            int out, in;
            if (btmmoe_lora_dims_r(type, C, E, V, &out, &in) != 0) return -1;
            uint16_t sA, sB;
            memcpy(&sA, e + 4, 2);
            memcpy(&sB, e + 6, 2);
            const int8_t* A = (const int8_t*)(e + 8);
            const int8_t* B = A + (size_t)out * r;
            size_t base;
            if (btmmoe_lora_base(type, layer, L, param_sizes, tensor_offsets, &base) != 0)
                return -1;
            btm2_apply_lora_int8(params + base, out, in, r, A, B, sA, sB);
        } else if (dtype == BTM2_DELTA_LORA_EXPERT) {
            int out, in;
            btmmoe_expert_dims_h(type, C, H, &out, &in);
            uint16_t expert_id, sA, sB;
            memcpy(&expert_id, e + 4, 2);
            memcpy(&sA, e + 8, 2);
            memcpy(&sB, e + 10, 2);
            if ((int)expert_id >= E) return -1;
            const int8_t* A = (const int8_t*)(e + 12);
            const int8_t* B = A + (size_t)out * r;
            btm2_apply_lora_int8(params + btmmoe_expert_matrix_offset_h(type, layer, expert_id, C, H, E, tensor_offsets),
                                 out, in, r, A, B, sA, sB);
        } else if (dtype == BTM2_DELTA_DENSE) {
            uint32_t numel;
            memcpy(&numel, e + 4, 4);
            size_t slice = param_sizes[type] / (size_t)L;
            if (type < 2 || type == 14 || type == 15) slice = param_sizes[type];
            if ((size_t)numel != slice) return -1;
            memcpy(params + tensor_offsets[type] + (size_t)layer * slice, e + 8, (size_t)numel * 4);
        } else {
            uint32_t count;
            memcpy(&count, e + 4, 4);
            size_t slice = param_sizes[type] / (size_t)L;
            if (type < 2 || type == 14 || type == 15) slice = param_sizes[type];
            size_t base = tensor_offsets[type] + (size_t)layer * slice;
            for (uint32_t j = 0; j < count; j++) {
                uint32_t idx; float val;
                memcpy(&idx, e + 8 + (size_t)j * 8, 4);
                memcpy(&val, e + 8 + (size_t)j * 8 + 4, 4);
                if (idx < slice) params[base + idx] = val;
            }
        }
        e += esz;
        left -= esz;
    }
    return 0;
}

//! Walk `rec` and report the parameter range each entry TOUCHES, without applying
//! anything. `cb(ctx, offset_floats, numel)` is called once per weight-bearing entry, in
//! record order. Returns 0, or -1 on the same malformations btmmoe_apply_record_h rejects.
//!
//! WHY: after applying a record the verifier has to tell the node WHICH bytes of its
//! state changed, and writing the whole state back is not an option -- reads and writes
//! share one I/O byte budget (sec 8.7), so a full rewrite of a 1.076 GB state would be
//! 2.15 GB against a 2 GiB cap. A record touches 108 matrices and ~200 MB, which fits
//! with room to spare. This walk is what makes the write sparse.
//!
//! It MIRRORS the apply above entry for entry, and that correspondence is load-bearing: a
//! range this misses is a weight the node never persists, so the next block would read a
//! state that disagrees with the one this block scored. Any change to the apply's offset
//! arithmetic has to change here too.
static inline int btmmoe_record_ranges_h(const unsigned char* rec, size_t rec_bytes,
                                         int L, int C, int E, int H, int V,
                                         const size_t* param_sizes,
                                         const size_t* tensor_offsets,
                                         void (*cb)(void*, size_t, size_t), void* ctx) {
    uint16_t n_entries;
    memcpy(&n_entries, rec + 32, 2);
    const unsigned char* e = rec + BTM2_HEADER_BYTES;
    size_t left = rec_bytes - BTM2_HEADER_BYTES;
    for (uint16_t i = 0; i < n_entries; i++) {
        size_t esz = btmmoe_entry_size_h(e, left, C, H, E, V);
        if (esz == 0 || esz > left) return -1;
        int type = e[0];
        int layer = e[1];
        int dtype = e[2];
        if (dtype == BTM2_DELTA_CORPUS_PROOF) {
            /* carries the scored window, not a delta: touches no weight */
        } else if (dtype == BTM2_DELTA_LORA_INT8) {
            /* out*in, not the slice: identical for types 4/6/16, and for type 0 it is
             * V*C where the slice would be the PADDED Vp*C. Reporting the pad would make
             * the node persist rows the apply never writes. */
            int out, in;
            if (btmmoe_lora_dims_r(type, C, E, V, &out, &in) != 0) return -1;
            size_t base;
            if (btmmoe_lora_base(type, layer, L, param_sizes, tensor_offsets, &base) != 0)
                return -1;
            cb(ctx, base, (size_t)out * (size_t)in);
        } else if (dtype == BTM2_DELTA_LORA_EXPERT) {
            int out, in;
            btmmoe_expert_dims_h(type, C, H, &out, &in);
            uint16_t expert_id;
            memcpy(&expert_id, e + 4, 2);
            if ((int)expert_id >= E) return -1;
            cb(ctx, btmmoe_expert_matrix_offset_h(type, layer, expert_id, C, H, E, tensor_offsets),
               (size_t)out * (size_t)in);
        } else {
            /* DENSE and SPARSE. SPARSE scatters individual indices, so the touched set is
             * not one range -- the whole slice is reported instead. Over-wide but never
             * wrong, and the miner emits neither dtype (every live record is int8 LoRA),
             * so this costs nothing in practice. */
            size_t slice = param_sizes[type] / (size_t)L;
            if (type < 2 || type == 14 || type == 15) slice = param_sizes[type];
            cb(ctx, tensor_offsets[type] + (size_t)layer * slice, slice);
        }
        e += esz;
        left -= esz;
    }
    return 0;
}

// Fixed-seed random MoE base init (CONSENSUS for trunk chains; genesis needs no
// function preservation). Distinct random init per expert; SMALL RANDOM router
// (a zero router would tie all logits and permanently strand experts k..E-1).
// Draw order: single rng; whole tensors in index order 0,1,4,6,10,12,16;
// residual-scaled (1/sqrt(2L)) for attproj and expert fcproj; biases zero;
// layernorm scales one. params must be zeroed by the caller.
// ----------------------------------------------------------------------------
// COUNTER-BASED BASE INIT
//
// Replaces the mt19937 + Box-Muller init below (kept, superseded, for reference). Same
// job -- a fixed-seed base model every node agrees on bit for bit -- at a fraction of the
// gas, because the old one could not run on chain at all.
//
// WHAT WAS WRONG WITH THE OLD ONE, measured under the node's own instrumentation:
//
//   MEM   5.914e9   18.4x the 320M cap   mt19937's 624-word state, touched per draw
//   CALL  2.18e9    681% of the cap      Box-Muller's sqrtf/logf/cosf/sinf
//
// Neither is fixable by tuning. The state array is what mt19937 IS, and Box-Muller needs
// transcendentals whatever feeds it. Both go away by construction here:
//
//   NO STATE. weight[i] is a pure function of i. Nothing is carried between draws, so
//   there is no array to touch -- and as a side effect the init becomes order-independent
//   and trivially parallel, which a stateful generator can never be.
//
//   NO TRANSCENDENTALS. Uniform instead of Gaussian. U(-a, a) with a = scale*sqrt(3) has
//   variance scale^2, identical to N(0, scale), so the weight SCALE every tensor was
//   tuned for is preserved exactly; only the shape of the tail changes. This is also what
//   PyTorch's nn.Linear does by default (kaiming uniform), so it is the ordinary choice
//   rather than a concession.
//
// THIS CHANGES THE BASE WEIGHTS, so it is a different model and a different chain. There
// is no migration and none is possible: the base state is what every record's delta is
// relative to.
//
// The mixer is lowbias32 (two multiply-xorshift rounds), applied to the index offset by
// the seed. It is a bijection, so distinct indices give distinct outputs. Quality
// requirements here are modest -- these are starting weights, not keys -- but a cheap
// mixer with visible structure would correlate weights across a row, so it is worth the
// two multiplies.
static inline uint32_t btmmoe_mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

//! Fill `n` floats at `dst` with U(-a, a), where weight j takes index `base + j`.
//!
//! Bit-identical between the scalar and SIMD paths by construction, on the same argument
//! as btmk_dot and the LoRA apply: the integer mixing is exact (uint32 wraps identically
//! everywhere), and the float tail is one convert, one multiply and one subtract PER
//! LANE -- no reduction, so no order to get wrong. 24 bits of mantissa are used, which is
//! all an f32 can hold, via `h >> 8` landing in [0, 2^24) where a signed convert is exact.
static inline void btmmoe_uniform_fill(float* dst, size_t n, size_t base,
                                       uint32_t seed_off, float a) {
    const float span = 2.0f * a;
    const float inv = 1.0f / 16777216.0f; /* 2^-24, exact */
    size_t j = 0;
#ifdef __wasm_simd128__
    const v128_t vspan = wasm_f32x4_splat(span);
    const v128_t vinv = wasm_f32x4_splat(inv);
    const v128_t va = wasm_f32x4_splat(a);
    const v128_t m1 = wasm_u32x4_splat(0x7feb352du);
    const v128_t m2 = wasm_u32x4_splat(0x846ca68bu);
    for (; j + 4 <= n; j += 4) {
        const uint32_t i0 = (uint32_t)(base + j) + seed_off;
        v128_t x = wasm_u32x4_make(i0, i0 + 1u, i0 + 2u, i0 + 3u);
        x = wasm_v128_xor(x, wasm_u32x4_shr(x, 16)); x = wasm_i32x4_mul(x, m1);
        x = wasm_v128_xor(x, wasm_u32x4_shr(x, 15)); x = wasm_i32x4_mul(x, m2);
        x = wasm_v128_xor(x, wasm_u32x4_shr(x, 16));
        /* h >> 8 is in [0, 2^24): a SIGNED convert is exact for it. */
        v128_t u = wasm_f32x4_convert_i32x4(wasm_u32x4_shr(x, 8));
        v128_t f = wasm_f32x4_sub(wasm_f32x4_mul(wasm_f32x4_mul(u, vinv), vspan), va);
        wasm_v128_store(dst + j, f);
    }
#endif
    for (; j < n; j++) {
        uint32_t h = btmmoe_mix32((uint32_t)(base + j) + seed_off);
        dst[j] = (float)(int32_t)(h >> 8) * inv * span - a;
    }
}

//! A bit-sensitive digest of a state buffer: a vectorised checksum over the bulk, then
//! sha256d over its 16-byte result so the published id is 32 bytes like every other
//! commitment in this format.
//!
//! NOT CRYPTOGRAPHIC OVER THE BULK, and that is a measured decision rather than a
//! shortcut. sha256d over the 1.076 GB state was measured at MEM 1702%, INT 587%,
//! VAR 387%, ICONST 254% and BRANCH 127% of their caps -- 2795 integer ops per 64-byte
//! block, 16.8M blocks. It cannot run on chain.
//!
//! WHY A CHECKSUM IS ENOUGH HERE. The state is a deterministic function of published
//! code, and the miner supplies nothing that feeds it, so there is no adversarial input
//! and nothing to find a second preimage for. The property actually needed is "any
//! accidental bit difference changes the digest", which a multiply-xor chain gives with
//! overwhelming probability. If a later use of this ever digests state a miner CAN
//! influence, this function is the wrong tool and the cost of the right one has to be
//! paid elsewhere -- which is why it is named for what it is.
//!
//! Lane-parallel by construction: four independent accumulators, each covering every
//! fourth 32-bit word. The scalar and SIMD paths therefore produce identical results for
//! the same reason the LoRA apply does -- the arithmetic is uint32 and exact, so lane
//! order cannot matter.
//!
//! LITTLE-ENDIAN BY DEFINITION. Both paths read the state as 32-bit words, so the digest
//! depends on byte order within a word. That is not a consensus hazard, because the
//! authority is the MODULE and wasm's memory model is little-endian by specification --
//! every node computes the module's answer whatever its own CPU is. It does mean this
//! function and the native generator that pins BTM_GENESIS_STATE_ID would disagree with
//! the module if run on a big-endian host, so the pinned constant must be generated on a
//! little-endian one. The check would catch the mistake rather than hide it, but it is
//! cheaper to know than to debug.
static inline void btmmoe_state_digest(const void* data, size_t nbytes, unsigned char out[32]) {
    const unsigned char* p = (const unsigned char*)data;
    const uint32_t K = 0x9E3779B9u;
    uint32_t h[4] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au};
    size_t i = 0;
#ifdef __wasm_simd128__
    v128_t vh = wasm_v128_load(h);
    const v128_t vk = wasm_u32x4_splat(K);
    for (; i + 16 <= nbytes; i += 16) {
        vh = wasm_i32x4_mul(wasm_v128_xor(vh, wasm_v128_load(p + i)), vk);
    }
    wasm_v128_store(h, vh);
#else
    for (; i + 16 <= nbytes; i += 16) {
        uint32_t w[4];
        memcpy(w, p + i, 16);
        for (int l = 0; l < 4; l++) h[l] = (h[l] ^ w[l]) * K;
    }
#endif
    /* tail: a state is a whole number of floats, so this is unreachable at the trunk's
     * geometry, but a digest that silently ignored trailing bytes would be a trap. */
    for (; i < nbytes; i++) h[i & 3] = (h[i & 3] ^ (uint32_t)p[i]) * K;

    unsigned char digest[16];
    for (int l = 0; l < 4; l++) {
        uint32_t v = btmmoe_mix32(h[l]);     /* avalanche each lane before publishing */
        digest[l * 4 + 0] = (unsigned char)v;
        digest[l * 4 + 1] = (unsigned char)(v >> 8);
        digest[l * 4 + 2] = (unsigned char)(v >> 16);
        digest[l * 4 + 3] = (unsigned char)(v >> 24);
    }
    unsigned char first[32];
    sha256_hash(digest, sizeof(digest), first);
    sha256_hash(first, 32, out);
}

//! The digest of the base state this init produces, at the trunk's geometry
//! (L=8, C=768, V=16384, E=16, H=192, K=3, seed BTM2_BASE_SEED).
//!
//! CONSENSUS. The verifier recomputes the init and refuses to commit a genesis state that
//! does not hash to this. That check is not about trusting a miner -- the state is a pure
//! function of this code, so there is nothing to forge -- it is about catching a BUILD
//! that computes something else. Without it, a node whose compiler reordered a float
//! operation would fold every record into its own private model and agree with itself
//! forever, which is the one failure mode that produces no error anywhere.
//!
//! Regenerate it whenever anything upstream of the weights changes -- the mixer, the
//! distribution, the scales, the fill order's index basis, the geometry, the seed -- OR
//! when btmmoe_state_digest itself changes. It is a fingerprint of all of them at once.
static const unsigned char BTM_GENESIS_STATE_ID[32] = {
    0x0e, 0x33, 0x5b, 0x3a, 0x91, 0x0b, 0xd3, 0x04,
    0x7b, 0xa3, 0xd9, 0x18, 0x83, 0xf8, 0x95, 0x2a,
    0x8d, 0xe4, 0x77, 0x00, 0x49, 0x6d, 0xd2, 0xcc,
    0x13, 0xc3, 0x36, 0xc0, 0x86, 0x2c, 0x38, 0xe3,
};

//! The base model. `params` must be zeroed by the caller: every bias stays zero, and only
//! the tensors named here are written.
//!
//! Draw indices are GLOBAL parameter offsets, so a weight's value depends on where it
//! lives in the array and nothing else -- not on which tensor is filled first, not on how
//! many were filled before it. That is what makes the fill order irrelevant and the
//! result reproducible from any starting point.
static inline void btmmoe_init_base_params_cb(float* params, const size_t* param_sizes,
                                              const size_t* tensor_offsets,
                                              int L, int C, int V, int E, int H,
                                              unsigned int seed) {
    (void)E; (void)H; (void)C;
    const float rs = 1.0f / sqrtf(2.0f * (float)L);
    /* sqrt(3), so U(-a,a) has the variance N(0,scale) had. */
    const float root3 = sqrtf(3.0f);
    /* The seed enters as an additive offset to the index: one multiply, once, rather than
     * per weight, and it still decorrelates two chains that differ only by seed. */
    const uint32_t seed_off = (uint32_t)seed * 0x9E3779B9u;

    for (size_t j = 0; j < param_sizes[2]; j++)  params[tensor_offsets[2] + j] = 1.0f;  // ln1w
    for (size_t j = 0; j < param_sizes[8]; j++)  params[tensor_offsets[8] + j] = 1.0f;  // ln2w
    for (size_t j = 0; j < param_sizes[14]; j++) params[tensor_offsets[14] + j] = 1.0f; // lnfw

    const int order[7] = {0, 1, 4, 6, 10, 12, 16};
    for (int oi = 0; oi < 7; oi++) {
        int t = order[oi];
        size_t n = param_sizes[t];
        if (t == 0) n = (size_t)V * C;  // V rows of wte, not Vp: the pad stays zero
        float scale = (t == 6 || t == 12) ? 0.02f * rs : 0.02f;
        btmmoe_uniform_fill(params + tensor_offsets[t], n, tensor_offsets[t],
                            seed_off, scale * root3);
    }
}

// SUPERSEDED by btmmoe_init_base_params_cb above: kept because the miner's older chains
// were built with it and because the gas comparison in that comment is only meaningful
// next to the code it describes. Not reachable from the on-chain verifier.
static inline void btmmoe_init_base_params(float* params, const size_t* param_sizes,
                                           const size_t* tensor_offsets,
                                           int L, int C, int V, int E, int H, unsigned int seed) {
    (void)E; (void)H;
    float rs = 1.0f / sqrtf(2.0f * (float)L);
    mt19937_state rng;
    manual_seed(&rng, seed);
    for (size_t j = 0; j < param_sizes[2]; j++)  params[tensor_offsets[2] + j] = 1.0f;  // ln1w
    for (size_t j = 0; j < param_sizes[8]; j++)  params[tensor_offsets[8] + j] = 1.0f;  // ln2w
    for (size_t j = 0; j < param_sizes[14]; j++) params[tensor_offsets[14] + j] = 1.0f; // lnfw
    const int order[7] = {0, 1, 4, 6, 10, 12, 16};
    for (int oi = 0; oi < 7; oi++) {
        int t = order[oi];
        size_t n = param_sizes[t];
        if (t == 0) n = (size_t)V * C; // init V rows of wte, not Vp
        float scale = (t == 6 || t == 12) ? 0.02f * rs : 0.02f;
        // Written STRAIGHT into params: normal_fill works in place, so the result is
        // bit-identical to filling a temp and copying. The temp was not free either --
        // fcw and fcprojw are 113M floats each, so at E=32 the staging buffers came to
        // ~1.05 GiB on top of the 1.0 GiB of params, which overran the verifier's
        // 1.984 GiB memory cap outright.
        normal_(params + tensor_offsets[t], (unsigned int)n, 0.0f, scale, &rng);
    }
}
