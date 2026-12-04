# AFD profiling report: per-layer bottlenecks of attention-FFN disaggregation

> Profiles AFD v1 on vLLM, which the sglang-jax version in [AFD.md](AFD.md) replaced. Its numbers describe v1, and its fix order is historical.

**Qwen3-30B-A3B, 8×TPU v6e, vLLM + vllm-torchtpu. CS 5470 Team 27.**

This report profiles one MoE layer of attention-FFN disaggregation (AFD) and
of the colocated baseline to find *why* AFD v1 is slower, measure the cost of
each piece of a layer, and rank the bottlenecks. It answers the midpoint
poster's next step ("profile one layer of AFD and of colocated serving to
measure what each grey cell costs, and fix the biggest bottleneck first").
Design and first results: [AFD.md](AFD.md); baseline: [BASELINE.md](BASELINE.md).

---

## 1. Executive summary

- **AFD v1 is 19–44% slower than colocated, and the gap widens with load**
  (−19% at 1 request, −28% at 16, −44% at 128).
- **The bottleneck changes with concurrency:**
  - **Low load (c≤16): idle bubbles.** The 4 attention chips finish attention
    in ~1.3 ms then **sit idle ~3.7 ms per step** blocked in the combine
    collective while the 4 expert chips grind through the experts. AFD v1 is
    **expert-latency-bound, not attention-bound** — correcting the poster's
    guess.
  - **High load (c=128, worst gap): exchange.** The idle bubble closes (the
    attention chips get real batch-scaled work), and **collective traffic
    dominates** — 40–46% of every AFD chip's time vs a steady ~30% for
    colocated. This cross-chip token tax is intrinsic to disaggregation.
- **The expert chip is the long pole throughout** (55.7 ms/launch at c=128 vs
  the attention chip's 9.4 ms): 4 chips hold all 128 experts, so each does 2×
  the expert work of a colocated chip, plus the collectives around it.
- **Fix order the profile implies:** (1) remove wasted work on both roles,
  (2) rebalance the attention:expert split toward experts, (3) cut/overlap the
  exchange. Micro-batch overlap, previously the headline fix, only helps at low
  concurrency and will **not** fix the −44% at c=128.

---

## 2. Setup and method

- **Traces:** PyTorch/Kineto Chrome traces (`*.pt.trace.json.gz`), one per
  chip, from `--profile` benchmark runs, 1024-in/256-out, at c=16/32/64/128.
  - AFD `afd_dp2`: c=16 `20261106-170404`, c=32/64 `20261202-154542`,
    c=128 `20261202-134519`.
  - Colocated `dp2_tp4_ep`: c=16 `20261105-150348`, c=32/64 `20261202-161815`,
    c=128 `20261202-141514`.
- **Tooling** (`afd/`, committed):
  - `profile_layer.py` streams one trace (≈4 GB decompressed) and sums every
    TPU-device op by (process, thread, category, op name) without loading it
    all into memory.
  - `profile_compare.py` buckets the device "XLA Ops" into AFD-relevant
    categories (attention, expert matmul, dispatch all-gather, combine
    reduce-scatter, TP all-reduce, dense fusion, …).
- **Why ops, not layers:** the whole 48-layer forward compiles to one HLO
  module, so layers can't be split at the module level; we bucket the
  individual device ops instead, summed over all 48 layers of a step.
- **How idle shows up:** TPU collectives are synchronous, so a chip that
  finishes its role early **blocks inside the exchange collective**. The
  "grey-cell" idle time therefore appears as *inflated collective duration*,
  not as timeline gaps — which is exactly how we price it.
- **Ranks analysed:** attention chip = rank 0, expert chip = rank 4 (AFD),
  one chip for colocated. Ranks within a role are symmetric by design.

**Validation.** Per-step device-op time matches independently-measured TPOT at
c=16: colocated 9.0 ms/step vs 7.9 ms TPOT; AFD 11.5–11.7 ms/step vs 10.8 ms
TPOT. Profiled throughput also matches the measured sweep (AFD c=128 3060 vs
3016 tok/s; colocated c=128 5831 vs 5425). The small excess is profiler
overhead. These confirm the breakdown is real.

---

## 3. Measured serving results (the "what")

| | AFD out tok/s | AFD per-user | AFD TPOT | AFD TTFT | Coloc out tok/s | Coloc per-user | Coloc TPOT | Coloc TTFT | AFD vs coloc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c=1 | 116 | 118 | 8.4 ms | 60 ms | 142 | 146 | 6.9 ms | 52 ms | −19% |
| c=16 | 1,254 | 92 | 10.8 ms | 406 ms | 1,729 | 127 | 7.9 ms | 276 ms | −28% |
| c=32 | 1,802 | 68 | 14.6 ms | 525 ms | 2,832 | 112 | 9.0 ms | 373 ms | −36% |
| c=64 | 2,429 | 48 | 20.7 ms | 809 ms | 3,650 | 72 | 13.9 ms | 533 ms | −33% |
| c=128 | 3,016 | 34 | 29.8 ms | 1,969 ms | 5,425 | 61 | 16.3 ms | 1,021 ms | −44% |

Colocated here is `dp2_tp4_ep` (2 replicas of TP=4); full sweep in
`results/summary.csv`. The gap widens with concurrency (profiled at all of
c=16/32/64/128).

---

## 4. Per-layer device breakdown at c=16 (the "why" at low load)

Per decode step, summed over all 48 layers (µs). Normaliser validated in §2.

| category | AFD attn chip | AFD expert chip | colocated chip |
|---|---:|---:|---:|
| attention (RPA) | 1,294 | 1,064 *(wasted: padding)* | 998 |
| expert matmul (gmm + ragged gather-reduce) | 346 *(≈0, empty range)* | 5,754 | 3,782 |
| router top-k | 134 | 133 | 129 |
| dispatch all-gather | 620 | 1,163 | 624 |
| **combine reduce-scatter** | **4,369** | 194 | 640 |
| TP all-reduce | 1,810 | 1,760 | 1,368 |
| dense fusion (proj/MLP/head) | 2,433 | 1,148 | 1,008 |
| **sum of ops / step** | **~11,500** | **~11,700** | **~9,000** |
| device-busy ms/launch | 2.41 | 4.52 | 1.85 |

Both AFD roles run the *same* compiled program in lockstep and differ only in
runtime data: the attention chip's expert range is empty (gmm ≈ 0), and the
expert chip runs attention on padding. The step wall time is set by the slower
role, ≈ 11.7 ms, vs 9.0 ms colocated.

**What each grey cell costs at c=16:**
1. **Attention chips idle ≈ 3.7 ms/step (~32%)** — the combine reduce-scatter
   is 4,369 µs on the AFD attention chip vs 640 µs colocated for the *same*
   data: the chip blocks waiting for the expert chip's 5.75 ms of matmul.
2. **Expert chips waste ≈ 1.06 ms/step** running attention on padding.
3. **Experts on 4 chips, not 8:** expert matmul is 5,754 µs vs 3,782 µs
   colocated, on half the chips — making the expert chip the long pole.

**Finding (corrects the poster):** attention compute is cheap (~1.3 ms);
AFD v1 is **expert-bound**. The attention chips idle waiting for the experts.

---

## 5. How the bottleneck shifts with load (c=16 → 32 → 64 → 128)

Composition = % of each chip's device-op time (normalisation-free, so valid at
every concurrency).

Each figure is the % of that chip's device-op time, across the full
concurrency sweep (profiled runs at c=16, 32, 64, 128).

| metric (% of chip time) | role | c16 | c32 | c64 | c128 |
|---|---|---:|---:|---:|---:|
| **combine reduce-scatter** (attention-chip idle wait) | AFD attn | **38.1** | **28.9** | **22.2** | **14.1** |
| dense fusion (proj/MLP/head, real compute) | AFD attn | 21.2 | 23.6 | 30.0 | 36.8 |
| TP all-reduce | AFD attn | 15.8 | 21.6 | 21.9 | 23.1 |
| TP all-reduce | AFD exp | 15.1 | 19.9 | 20.3 | 23.4 |
| expert matmul | AFD exp | 49.2 | 47.1 | 45.5 | 42.5 |
| **exchange total** (AG+RS+AR) | AFD attn | 59.2 | 58.7 | 52.5 | 46.0 |
| **exchange total** (AG+RS+AR) | AFD exp | 26.7 | 32.9 | 34.6 | 40.7 |
| device-busy ms/launch | AFD exp | 4.52 | 6.56 | 11.30 | 55.71 |

- **The idle bubble shrinks monotonically with load.** The attention chip's
  combine wait falls 38% → 29% → 22% → 14% as concurrency rises, while its
  real dense-projection compute rises 21% → 37%. At high load the attention
  chips have batch-scaled work and idle far less — so the low-load bottleneck
  (idle) and the high-load bottleneck (exchange) are different problems.
- **Collectives grow into the dominant cost.** TP all-reduce rises 15% → 23%
  on *both* chip groups, and the expert chip's exchange share rises 27% → 41%.
- **Expert chip is the long pole throughout**, and its load explodes with
  concurrency (4.5 → 55.7 ms/launch).

---

## 6. AFD vs colocated across the sweep (isolating the AFD penalty)

Exchange as a % of each chip's device time, AFD vs the colocated baseline at
the same concurrency:

| exchange (AG+RS+AR), % | c16 | c32 | c64 | c128 |
|---|---:|---:|---:|---:|
| **colocated** | 29.3 | 29.0 | 29.3 | 29.8 |
| AFD attention chip | 59.2 | 58.7 | 52.5 | 46.0 |
| AFD expert chip | 26.7 | 32.9 | 34.6 | 40.7 |
| TP all-reduce, colocated | 15.2 | 14.7 | 15.8 | 15.4 |
| TP all-reduce, AFD (both roles) | ~15 | ~21 | ~21 | ~23 |

**The exchange overhead is a genuine AFD penalty that widens with load.**
Colocated's exchange fraction is **dead flat** across the sweep (29.0–29.8%)
— all 8 chips stay busy and balanced at every batch size. AFD's climbs: the
expert chip goes 27% → 41%, and AFD's TP all-reduce rises from ~15% (= colocated)
to ~23% while colocated's stays at 15%. The excess is:
- **TP all-reduce 23% vs 15%** — AFD reduces over only 4 attention chips and
  adds the cross-group combine, so the all-reduce is heavier.
- **cross-group dispatch/combine** — all-gather and the attention chip's
  residual combine wait.

This is why the measured gap worsens with concurrency (−28% at c=16, −36% at
c=32, −33% at c=64, −44% at c=128): colocated holds ~30% exchange at every
batch while AFD's exchange grows with token volume.

---

## 7. Bottleneck analysis (consolidated)

1. **Cross-chip exchange (dominant at high load).** Disaggregation forces every
   MoE layer to ship all tokens to the expert chips and back; colocated never
   pays this because its experts share the attention chips. Hidden by the idle
   bubble at c=16, it dominates at c=128 (40–46% of each chip).
2. **Overloaded expert chips (the long pole everywhere).** 4 chips hold all 128
   experts → each does 2× the expert matmul of a colocated chip (5.75 vs
   3.78 ms/step at c=16) and carries the dispatch/all-reduce around it. The
   step is gated by this chip (55.7 ms/launch at c=128).
3. **Idle attention chips (dominant at low load).** With only ~1.3 ms of
   attention work, the attention chips stall ~3.7 ms/step in the combine
   collective waiting for the experts — 32% of their step at c=16, fading to
   14% at c=128.
4. **Wasted work (constant tax).** The expert chips run attention on padding
   (~1.06 ms/step), and the attention chips load 32 experts they never use
   (memory).

---

## 8. Recommendations (fix order)

1. **Remove wasted work first — cheap, high-information.** Mask the expert
   replica's padding attention and skip loading experts on the attention
   chips (AFD.md "Next" item 1). Directly shortens the expert long pole that
   gates every step; small `afd/plugin` change. Re-profile to confirm.
2. **Rebalance the attention:expert split.** 4:4 over-provisions attention
   (idle/slack) and starves experts (the long pole, 6× more loaded). Try 3:5
   or 2:6 to shorten the expert chip; needs a different attention layout
   (AFD.md "Next" item 3).
3. **Cut or hide the exchange (the high-load fix).** Overlap dispatch/combine
   with the expert matmul within a layer, and investigate why AFD's all-reduce
   is 23% vs colocated's 15% — possibly restructure the combine so summing all
   128 experts avoids a full 4-chip all-reduce on top of the reduce-scatter.
4. **Micro-batch overlap — demoted.** It fills the low-concurrency idle bubble
   (helps c≤16 latency) but there is little idle to fill at c=128, so it will
   not close the −44% gap. Do it for latency, not for the headline number.
5. **Re-profile after each change** with `profile_layer.py` + `profile_compare.py`
   and `PROFILE_CONCURRENCY=128` runs, to confirm the bottleneck moved.

---

## 9. Caveats

- One rank per role per layout; ranks within a role are symmetric by design.
- The c=128 expert-chip trace is small (37 MB, 79 module launches captured);
  composition fractions are robust, but absolute per-step µs are not, so c=128
  results are reported as composition (%), not per-step µs.
- Op sums exclude time not attributed to named device ops; all comparisons are
  like-for-like across traces, so the comparison holds.

---

## 10. Reproduce

```bash
# pull one rank's trace (gcloud storage check_hashes=never on this install)
gcloud storage cp <run>/profile/<layout>/rank_N/*.pt.trace.json.gz rankN.json.gz
python3 afd/profile_layer.py   rankN.json.gz --dump rankN_agg.json
python3 afd/profile_compare.py attn=... expert=... colocated=...

# a profile-only run at one or several concurrencies (traces split per c into
# profile/$MODE/c$c/); PROFILE_CONCURRENCY accepts a space-separated list
PROFILE_CONCURRENCY="32 64" REPEATS=0 GSM8K=0 scripts/launch_spot.sh 8 3 afd_dp2
```

Runs profiled: AFD `20261106-170404` (c16), `20261202-154542` (c32/64),
`20261202-134519` (c128); colocated `20261105-150348` (c16),
`20261202-161815` (c32/64), `20261202-141514` (c128). Traces live in
`gs://cs5470-fa26-team27-data/colocated/runs/<run>/profile/`.
