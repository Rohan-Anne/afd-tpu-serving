#!/usr/bin/env python3
"""Compare device-op time by AFD-relevant category across profiled ranks.

Reads the --dump JSON files written by profile_layer.py and buckets the
TPU-device XLA Ops into categories, normalised per decode step so traces of
different length are comparable.

  python3 afd/profile_compare.py \
      attn=profile/afd_dp2/rank0_agg.json \
      expert=profile/afd_dp2/rank4_agg.json \
      colocated=profile/dp2_tp4_ep/rank0_agg.json
"""
import json
import re
import sys
import collections


def categorize(name):
    n = name.lstrip("%")
    low = n.lower()
    # op kind = token right after '= dtype[...] '
    m = re.search(r"=\s*\S+\s+([a-zA-Z0-9_\-]+)", n)
    kind = m.group(1) if m else ""
    # attention: ragged paged attention kernels + their metadata
    if low.startswith("rpa") or "rpa_metadata" in low or low.startswith(("rpad", "rpam")):
        return "attention"
    # expert grouped matmul: gmm_v2 kernel, or the ragged gather-reduce that
    # implements the fused expert GEMM (shows up as an async-done op).
    if low.startswith("gmm") or "gmm_v2" in low or "ragged_gather" in low:
        return "expert_gmm"
    # expert-weight streaming to/from HBM (distinct from the matmul above)
    if "gather_offload" in low:
        return "weight_copy"
    # router
    if "router_topk" in low:
        return "router"
    # collectives
    if kind == "all-gather":
        return "dispatch_allgather"
    if kind == "reduce-scatter":
        return "combine_reducescatter"
    if kind == "all-reduce":
        return "allreduce_tp"
    if kind in ("collective-permute", "collective-permute-done"):
        return "collective_permute"
    if kind in ("async-done", "copy-done"):
        return "async_copy"
    if kind in ("sort",):
        return "sort"
    if kind in ("fusion",):
        return "fusion_compute"
    return "other:" + (kind or "?")


def load(path):
    d = json.load(open(path))
    dev = [r for r in d["rows"] if r["proc"] == "/device:TPU:0" and r["thread"] == "XLA Ops"]
    mods = [r for r in d["rows"] if r["proc"] == "/device:TPU:0" and r["thread"] == "XLA Modules"]
    span = d.get("span", {})
    return dev, mods, span


def n_steps(dev):
    # A once-per-forward-step op: the vocab projection all-gather to [*,37984].
    # Fall back to the max op count (per-step ops repeat once per step).
    cand = [r["count"] for r in dev if "37984" in r["name"] and r["count"] > 5]
    if cand:
        return max(cand)
    return max((r["count"] for r in dev), default=1)


def main():
    cols = {}
    for arg in sys.argv[1:]:
        label, path = arg.split("=", 1)
        cols[label] = load(path)

    labels = list(cols)
    # per-step category time (us) for each column
    percat = {}
    steps = {}
    busy = {}
    for lab in labels:
        dev, mods, span = cols[lab]
        N = n_steps(dev)
        steps[lab] = N
        cat = collections.defaultdict(float)
        for r in dev:
            cat[categorize(r["name"])] += r["dur_us"]
        percat[lab] = {k: v / N for k, v in cat.items()}
        # device-busy per step from module spans / module launches
        mod_total = sum(m["dur_us"] for m in mods)
        mod_calls = sum(m["count"] for m in mods)
        busy[lab] = (mod_total, mod_calls)

    print("decode steps counted (per-step normaliser):")
    for lab in labels:
        print(f"  {lab:12s} N={steps[lab]}   XLA-Modules total={busy[lab][0]/1000:.0f} ms "
              f"over {busy[lab][1]} launches = {busy[lab][0]/max(busy[lab][1],1)/1000:.2f} ms/launch")

    order = ["attention", "expert_gmm", "router",
             "dispatch_allgather", "combine_reducescatter", "allreduce_tp",
             "collective_permute", "async_copy", "sort", "fusion_compute"]
    extra = sorted({k for lab in labels for k in percat[lab]} - set(order))
    order = order + extra

    w = 14
    print("\nper-decode-step device XLA-Ops time (us):")
    print(f"{'category':26s}" + "".join(f"{l:>{w}s}" for l in labels))
    sums = {l: 0.0 for l in labels}
    for cat in order:
        row = f"{cat:26s}"
        for lab in labels:
            v = percat[lab].get(cat, 0.0)
            sums[lab] += v
            row += f"{v:>{w}.1f}"
        print(row)
    print(f"{'TOTAL (sum of ops)':26s}" + "".join(f"{sums[l]:>{w}.1f}" for l in labels))

    # exchange-vs-colocated headline
    print("\nexchange (dispatch+combine+allreduce) per step (us):")
    for lab in labels:
        ex = (percat[lab].get("dispatch_allgather", 0)
              + percat[lab].get("combine_reducescatter", 0)
              + percat[lab].get("allreduce_tp", 0))
        print(f"  {lab:12s} {ex:8.1f}")


if __name__ == "__main__":
    main()
