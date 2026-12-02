# AFD per-layer profiling: what each grey cell costs

This answers the midpoint-poster next step ("profile one layer of AFD and of
colocated serving to measure what each grey cell costs, and fix the biggest
bottleneck first"). It uses the profile traces already in the bucket; no new
TPU run.

## Data and method

- Traces (PyTorch/Kineto, `*.pt.trace.json.gz`), c=16, 1024/256 workload:
  - AFD `afd_dp2`, run `20261106-170404`: rank 0 (an attention chip),
    rank 4 (an expert chip).
  - Colocated `dp2_tp4_ep`, run `20261105-150348`: rank 0.
- Tooling (in `afd/`):
  - `profile_layer.py` streams one 4 GB-decompressed trace and sums every
    device `ph:"X"` op by (process, thread, category, op name).
  - `profile_compare.py` buckets the TPU-device "XLA Ops" into AFD categories
    and normalises **per decode step** (so traces of different length compare).
- The whole 48-layer forward is one compiled HLO module, so layers can't be
  split at the module level; we bucket the individual device ops instead. On
  TPU the collectives are synchronous, so a chip that finishes its role early
  **blocks inside the exchange collective** — that wait is how the "grey cell"
  idle time shows up, not as a gap.

**Validation.** Per-step device-op time matches the independently measured
TPOT at c=16: colocated 9.0 ms/step vs 7.9 ms TPOT; AFD 11.5–11.7 ms/step vs
10.8 ms TPOT. The small excess is profiler overhead. This confirms the
per-step numbers below are real.

## Per-decode-step device time (µs, summed over all 48 layers)

| category | AFD attn chip | AFD expert chip | colocated chip |
|---|---:|---:|---:|
| attention (RPA) | 1294 | 1064 *(wasted: padding)* | 998 |
| expert gmm | 180 *(≈0, empty range)* | 4150 | 2759 |
| router topk | 134 | 133 | 129 |
| dispatch all-gather | 620 | 1163 | 624 |
| combine reduce-scatter | **4369** | 194 | 640 |
| TP all-reduce | 1810 | 1760 | 1368 |
| expert-weight async copy | 140 | 1574 | 999 |
| fusion (norms/proj/head) | 2473 | 1187 | 1043 |
| sort / misc | ~480 | ~470 | ~460 |
| **sum of ops / step** | **11478** | **11694** | **8992** |
| device-busy ms per module launch | 2.41 | 4.52 | 1.85 |

Both AFD roles run the *same* compiled program in lockstep; they differ only
in runtime data (attention chip's expert range is empty, so its gmm ≈ 0; the
expert chip runs attention on padding). A decode step's wall time is set by
the slower role, ≈ 11.7 ms, vs 9.0 ms colocated.

## What each grey cell costs

1. **Attention chips idle while experts run ≈ 3.7 ms/step** (≈ 32% of the
   attention chip's step). It appears as inflated combine reduce-scatter:
   4369 µs on the AFD attention chip vs 640 µs colocated for the *same* data
   volume. The attention chip finishes attention in ~1.3 ms, then blocks in
   the combine collective until the expert chip finishes its 4.15 ms of gmm.

2. **Expert chips run attention on padding ≈ 1.06 ms/step** (≈ 9% of the
   expert chip's step) — pure waste, since no real request lives there.

3. **Expert compute concentrated on 4 chips ≈ +1.4 ms/step.** Each expert chip
   holds 32 experts (vs 16 colocated), so gmm is 4150 µs vs 2759 µs, and only
   4 chips do it instead of 8. The related expert-weight streaming
   (async copy) is +0.6 ms. These are what make the expert chip the long pole.

## Headline finding (revises the poster's guess)

The poster guessed "attention is the bottleneck, since AFD runs all of it on
4 chips." **The profile says the opposite: AFD v1 is expert-bound.** Attention
compute is cheap (~1.3 ms/step, barely above colocated's ~1.0 ms). The long
pole is the 4 expert chips (experts take ~1.5× longer on half the chips), and
the 4 attention chips idle ~3.7 ms/step waiting for them in the combine
collective. The AFD−colocated gap on the critical (expert) path breaks down
as: expert gmm +1.4 ms, expert-weight copy +0.6 ms, dispatch wait +0.5 ms,
TP all-reduce +0.4 ms — total ≈ +2.5 ms, matching the measured +2.9 ms TPOT.

## Fix the biggest bottleneck first

1. **Micro-batch overlap (biggest win).** The 3.7 ms/step attention-chip idle
   is the single largest grey cell. Splitting the batch and pipelining
   micro-batches between the two chip groups lets the attention chips do the
   next micro-batch's attention while the expert chips run experts, filling
   the bubble. This is AFD.md "Next" item 2 (MegaScale-Infer style).
2. **Mask the expert replica's padding attention** (AFD.md "Next" item 1):
   removes ~1.06 ms/step from the long pole directly, cheap plugin change.
3. **Rebalance the split.** Because the system is expert-bound at c=16, a 4:4
   split over-provisions attention and under-provisions experts. A 2:6
   (attention:expert) split would shorten the long pole — but needs a
   different attention layout (AFD.md "Next" item 3).

## Update: c=128 (where the gap is worst, −44%)

Profiled run `20261202-134519` at c=128 (same workload). Because the c=128
expert-chip trace lacks a clean once-per-step marker, we compare the **time
composition** of each role (% of that rank's device-op time), which is
normalisation-free.

| category (% of rank) | c128 attn | c128 expert | c16 attn | c16 expert | c16 coloc |
|---|---:|---:|---:|---:|---:|
| attention | 9.9 | 2.1 | 11.3 | 9.1 | 11.1 |
| expert gmm (incl. ragged gather-reduce) | 2.5 | 42.5 | 3.0 | 49.2 | 42.1 |
| dispatch all-gather | 8.8 | 17.2 | 5.4 | 9.9 | 6.9 |
| combine reduce-scatter | 14.1 | 0.1 | 38.1 | 1.7 | 7.1 |
| TP all-reduce | 23.1 | 23.4 | 15.8 | 15.1 | 15.2 |
| dense fusion (proj/MLP/head) | 36.8 | 9.8 | 21.2 | 9.8 | 11.2 |
| **exchange (AG+RS+AR)** | **46.0** | **40.7** | **59.2** | **26.7** | **29.3** |

Device-busy intensity: attn 9.4 ms/launch, expert **55.7 ms/launch** (expert
still the long pole).

**The bottleneck moves with concurrency:**

1. **The c=16 idle bubble largely closes at c=128.** The attention chip's
   combine reduce-scatter wait falls from 38% to 14%; its dense-projection
   compute rises from 21% to 37%. At high load the attention chips have real
   batch-scaled work, so they idle much less. **Micro-batch overlap therefore
   helps most at low concurrency, not at the c=128 point where the gap is
   worst.**
2. **Collective traffic grows into the dominant tax at c=128.** TP all-reduce
   holds ~23% on *both* chip groups (up from 15%), dispatch all-gather grows,
   and the expert chip now spends 41% of its time in collectives (up from
   27%). AFD's cross-group exchange and the all-reduce over only 4 attention
   chips scale with token volume and dominate at scale.
3. **Expert chip stays the long pole**, now split ~42% expert matmul /
   ~41% collectives.

So the −44% at c=128 is **exchange/collective-bound**, not an idle bubble.
Levers that matter here: cut AFD's extra exchange volume (remove wasted
padding work, overlap dispatch/combine with compute), rebalance the split, or
reduce the TP all-reduce cost — micro-batching alone buys little at c=128.

## Resolved: AFD vs colocated, both at c=128

Profiled colocated `dp2_tp4_ep` at c=128 (run `20261202-141514`, 5831 tok/s,
matching the measured ~5425) to isolate AFD-specific cost from inherent
c=128 cost.

| category (% of rank) | AFD attn | AFD expert | **coloc c128** | coloc c16 |
|---|---:|---:|---:|---:|
| TP all-reduce | 23.1 | 23.4 | **15.4** | 15.2 |
| dispatch all-gather | 8.8 | 17.2 | **11.3** | 6.9 |
| combine reduce-scatter | 14.1 | 0.1 | **3.1** | 7.1 |
| **exchange (AG+RS+AR)** | **46.0** | **40.7** | **29.8** | 29.3 |
| compute (attn+gmm+fusion) | 49 | 54 | 64 | 64 |

**The exchange overhead is a genuine AFD penalty, and it widens with load.**
Colocated's exchange fraction is essentially flat across concurrency
(29.3% at c=16, 29.8% at c=128) — all 8 chips stay busy and balanced. AFD's
rises to 40–46% at c=128, i.e. **~11–16 points more of every chip's time is
spent in collectives than colocated at the same batch.** The excess is:
- **TP all-reduce 23% vs 15%** — AFD reduces over only 4 attention chips and
  adds the cross-group combine, so the all-reduce is heavier.
- **cross-group dispatch/combine** — all-gather 17% (expert) vs 11%, and the
  attention chip's residual combine wait (14% vs 3%).

This explains why the throughput gap worsens with concurrency (−28% at c=16
→ −44% at c=128): colocated holds ~30% exchange while AFD's exchange grows.
The fix that matters at scale is **cutting AFD's exchange volume / overlapping
it with compute**, not micro-batching (which only fills the low-concurrency
idle bubble). Colocated at c=128 is the target: 64% compute, 30% exchange,
all 8 chips balanced (3.96 ms/launch vs AFD's 9.4 attn / 55.7 expert).

## Caveats

- One rank per role per layout; ranks within a role are symmetric by design.
- The c=128 expert-chip trace is small (37 MB, 79 module launches captured);
  composition fractions are robust but absolute per-step timing is not, so we
  report composition, not per-step µs, at c=128.
- The c=128 expert-chip trace is small (37 MB, 79 module launches captured);
  composition fractions are robust but absolute per-step timing is not, so we
  report composition, not per-step µs, at c=128.
- One rank per role analysed; ranks within a role are symmetric by design.
- Op sums exclude time not attributed to named device ops; categories are
  compared like-for-like across traces, so the comparison holds.
```
reproduce:
  python3 afd/profile_layer.py   profile/<layout>/rankN.json.gz --dump <agg>.json
  python3 afd/profile_compare.py attn=... expert=... colocated=...
```
