# AFD profiling report: per-layer bottlenecks of attention-FFN disaggregation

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
  chip, from `--profile` benchmark runs, 1024-in/256-out, c=16 and c=128.
  - AFD `afd_dp2`: c=16 run `20261106-170404`, c=128 run `20261202-134519`.
  - Colocated `dp2_tp4_ep`: c=16 run `20261105-150348`, c=128 run `20261202-141514`.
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
| c=128 | 3,016 | 34 | 29.8 ms | 1,969 ms | 5,425 | 61 | 16.3 ms | 1,021 ms | −44% |

Colocated here is `dp2_tp4_ep` (2 replicas of TP=4); full sweep in
`results/summary.csv`. The gap grows monotonically with concurrency.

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

## 5. How the bottleneck shifts with load (c=16 → c=128)

Composition = % of each chip's device-op time (normalisation-free, so valid at
both concurrencies).

| category (% of chip) | AFD attn c16 | AFD attn c128 | AFD exp c16 | AFD exp c128 |
|---|---:|---:|---:|---:|
| attention | 11.3 | 9.9 | 9.1 | 2.1 |
| expert matmul | 3.0 | 2.5 | 49.2 | 42.5 |
| dispatch all-gather | 5.4 | 8.8 | 9.9 | 17.2 |
| **combine reduce-scatter** | **38.1** | **14.1** | 1.7 | 0.1 |
| TP all-reduce | 15.8 | 23.1 | 15.1 | 23.4 |
| dense fusion | 21.2 | 36.8 | 9.8 | 9.8 |
| **exchange (AG+RS+AR)** | **59.2** | **46.0** | 26.7 | 40.7 |

- **The idle bubble closes at c=128:** the attention chip's combine wait falls
  38% → 14%, and its dense-projection compute rises 21% → 37%. At high load the
  attention chips have real batch-scaled work, so they idle far less.
- **Collectives grow into the dominant cost:** TP all-reduce rises 15% → 23%
  on *both* chip groups; the expert chip's exchange share rises 27% → 41%.
- **Expert chip stays the long pole** — device-busy jumps to 55.7 ms/launch
  (vs 9.4 ms attention), split ~42% expert matmul / ~41% collectives.

---

## 6. AFD vs colocated at c=128 (isolating the AFD penalty)

| category (% of chip) | AFD attn | AFD expert | **colocated c128** | colocated c16 |
|---|---:|---:|---:|---:|
| TP all-reduce | 23.1 | 23.4 | **15.4** | 15.2 |
| dispatch all-gather | 8.8 | 17.2 | **11.3** | 6.9 |
| combine reduce-scatter | 14.1 | 0.1 | **3.1** | 7.1 |
| **exchange total** | **46.0** | **40.7** | **29.8** | 29.3 |
| compute total (attn+gmm+fusion) | 49 | 54 | **64** | 64 |
| device-busy ms/launch | 9.40 | 55.71 | **3.96** | 1.85 |

**The exchange overhead is a genuine AFD penalty that widens with load.**
Colocated's exchange fraction is flat across concurrency (29.3% at c=16,
29.8% at c=128) — all 8 chips stay busy and balanced. AFD's rises to 40–46% at
c=128, i.e. **11–16 points more of every chip's time spent in collectives**
than colocated at the same batch. The excess is:
- **TP all-reduce 23% vs 15%** — AFD reduces over only 4 attention chips and
  adds the cross-group combine, so the all-reduce is heavier.
- **cross-group dispatch/combine** — all-gather 17% vs 11% (expert), plus the
  attention chip's residual combine wait (14% vs 3%).

This is why the gap worsens from −28% (c=16) to −44% (c=128): colocated holds
~30% exchange while AFD's exchange grows with token volume.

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

# a fresh profiled run at a chosen concurrency (profile-only, minimal TPU time)
PROFILE_CONCURRENCY=128 REPEATS=0 GSM8K=0 scripts/launch_spot.sh 8 3 afd_dp2
```

Runs profiled: AFD `20261106-170404` (c16), `20261202-134519` (c128);
colocated `20261105-150348` (c16), `20261202-141514` (c128). Traces live in
`gs://cs5470-fa26-team27-data/colocated/runs/<run>/profile/`.
