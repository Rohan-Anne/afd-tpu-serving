#!/usr/bin/env python3
"""Stream-parse a PyTorch/Kineto Chrome trace (*.pt.trace.json.gz) from a
vllm-torchtpu run and aggregate device/host time, without loading the whole
(multi-GB) JSON into memory.

The traces are pretty-printed one field per line:
    {                     <- 2-space indent: event start
      "ph": "X",          <- 4-space indent: event field
      "cat": "cpu_op",
      "name": "...",
      "pid": 2,
      "tid": 3,
      "ts": 123.0,
      "dur": 4.5
      ,
      "args": { ... }     <- 6-space indent inside: ignored except M-event name
    },                    <- 2-space indent: event end

We sum `dur` of every complete "X" event, grouped by
(process name, thread name, category, op name), resolving pid/tid to the
human names declared by the "M" (metadata) events.

usage:
  python3 afd/profile_layer.py TRACE.json.gz            # summary tables
  python3 afd/profile_layer.py TRACE.json.gz --dump raw.json
"""
import argparse
import collections
import gzip
import json
import sys


def parse(path):
    # pid -> process name; (pid,tid) -> thread name
    proc_name = {}
    thread_name = {}
    # (pid, tid, cat, name) -> [count, total_dur_us]
    agg = collections.defaultdict(lambda: [0, 0.0])
    # device span window: min ts, max ts+dur per pid (to estimate wall + idle)
    span = {}  # pid -> [min_ts, max_end]

    cur = None          # current event fields we care about
    in_args = False
    n_events = 0

    with gzip.open(path, "rt") as f:
        for line in f:
            n = len(line) - len(line.lstrip(" "))
            s = line.strip()
            if n == 2 and s.startswith("{"):
                cur = {}
                in_args = False
                continue
            if n == 2 and s and s[0] == "}":
                # event end: flush
                if cur is not None:
                    _flush(cur, proc_name, thread_name, agg, span)
                    n_events += 1
                cur = None
                in_args = False
                continue
            if cur is None:
                continue
            if n == 4:
                if s.startswith('"args"'):
                    in_args = True
                    continue
                in_args = False
                _field(cur, s)
            elif n == 6 and in_args:
                # only need args.name / args.labels for metadata events
                if s.startswith('"name"') or s.startswith('"labels"'):
                    cur["_argname"] = _val(s)
    return proc_name, thread_name, agg, span, n_events


def _field(cur, s):
    # s like: "ph": "X",   or   "dur": 4.5   or   "pid": 2,
    key, _, rest = s.partition(":")
    key = key.strip().strip('"')
    if key in ("ph", "cat", "name"):
        cur[key] = rest.strip().strip(",").strip().strip('"')
    elif key in ("pid", "tid"):
        try:
            cur[key] = int(rest.strip().strip(",").strip())
        except ValueError:
            pass
    elif key in ("ts", "dur"):
        try:
            cur[key] = float(rest.strip().strip(",").strip())
        except ValueError:
            pass


def _val(s):
    _, _, rest = s.partition(":")
    return rest.strip().strip(",").strip().strip('"')


def _flush(cur, proc_name, thread_name, agg, span):
    ph = cur.get("ph")
    if ph == "M":
        nm = cur.get("name")
        pid = cur.get("pid")
        tid = cur.get("tid")
        if nm == "process_name" and pid is not None:
            proc_name[pid] = cur.get("_argname", proc_name.get(pid, str(pid)))
        elif nm == "thread_name" and pid is not None and tid is not None:
            thread_name[(pid, tid)] = cur.get("_argname", "")
        return
    if ph != "X":
        return
    dur = cur.get("dur")
    if dur is None:
        return
    pid = cur.get("pid")
    tid = cur.get("tid")
    cat = cur.get("cat", "")
    name = cur.get("name", "")
    agg[(pid, tid, cat, name)][0] += 1
    agg[(pid, tid, cat, name)][1] += dur
    ts = cur.get("ts")
    if ts is not None and pid is not None:
        sp = span.get(pid)
        end = ts + dur
        if sp is None:
            span[pid] = [ts, end]
        else:
            if ts < sp[0]:
                sp[0] = ts
            if end > sp[1]:
                sp[1] = end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--dump", help="write full aggregation to this JSON")
    ap.add_argument("--top", type=int, default=40)
    args = ap.parse_args()

    proc_name, thread_name, agg, span, n_events = parse(args.trace)
    print(f"# {args.trace}", file=sys.stderr)
    print(f"# parsed {n_events:,} X events", file=sys.stderr)

    # Resolve names and roll up.
    rows = []
    for (pid, tid, cat, name), (count, dur) in agg.items():
        rows.append({
            "proc": proc_name.get(pid, str(pid)),
            "thread": thread_name.get((pid, tid), str(tid)),
            "pid": pid, "tid": tid, "cat": cat, "name": name,
            "count": count, "dur_us": dur,
        })

    # Processes overview.
    by_proc = collections.defaultdict(float)
    for r in rows:
        by_proc[r["proc"]] += r["dur_us"]
    print("\n=== total X-event dur by process (us) ===")
    for proc, dur in sorted(by_proc.items(), key=lambda x: -x[1]):
        print(f"{dur/1000:12.1f} ms  {proc}")

    # Processes wall span (first ts to last end).
    print("\n=== process wall span (us) ===")
    for pid, (a, b) in sorted(span.items(), key=lambda x: -(x[1][1] - x[1][0])):
        print(f"{(b-a)/1000:12.1f} ms  pid {pid}  {proc_name.get(pid, str(pid))}")

    # Top ops by total dur.
    print(f"\n=== top {args.top} (proc/thread/cat/name) by total dur ===")
    for r in sorted(rows, key=lambda r: -r["dur_us"])[:args.top]:
        print(f"{r['dur_us']/1000:11.1f} ms  x{r['count']:<8d} "
              f"{r['proc'][:22]:22s} | {r['thread'][:18]:18s} | "
              f"{r['cat'][:12]:12s} | {r['name'][:60]}")

    if args.dump:
        with open(args.dump, "w") as f:
            json.dump({"proc_name": {str(k): v for k, v in proc_name.items()},
                       "thread_name": {f"{k[0]}:{k[1]}": v for k, v in thread_name.items()},
                       "rows": rows,
                       "span": {str(k): v for k, v in span.items()}}, f)
        print(f"\nwrote {args.dump}", file=sys.stderr)


if __name__ == "__main__":
    main()
