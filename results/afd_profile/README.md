# AFD profiling data

Underlying numbers for the profiling report ([../../AFD_PROFILE.md](../../AFD_PROFILE.md)).

- **`breakdown.csv`** — per (layout, role, concurrency, category): total device
  time (µs), % of that chip's device-op time, and the chip's device-busy
  ms/launch. This is the data behind every table in the report; regenerate the
  report's figures from it without touching the raw traces.

## Source traces (in GCS, not git — raw traces are ~130 MB/rank)

Analysed one attention rank (rank 0) and one expert rank (rank 4) for AFD, and
one chip for colocated. Profiled at c=16/32/64/128, 1024-in/256-out.

| layout | c16 run | c32/64 run | c128 run |
|---|---|---|---|
| `afd_dp2` | 20261106-170404 | 20261202-154542 | 20261202-134519 |
| `dp2_tp4_ep` | 20261105-150348 | 20261202-161815 | 20261202-141514 |

Traces: `gs://cs5470-fa26-team27-data/colocated/runs/<run>/profile/<layout>/`
(c32/64 runs use per-concurrency subdirs `.../<layout>/c<N>/rank_<r>/`).

## Reproduce

```bash
gcloud storage cp <trace>.pt.trace.json.gz rankN.json.gz   # check_hashes=never on some installs
python3 afd/profile_layer.py   rankN.json.gz --dump rankN_agg.json
python3 afd/profile_compare.py attn=... expert=... colocated=...
```
