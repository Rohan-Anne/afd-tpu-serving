#!/usr/bin/env python3
"""AFD request-to-rank assignment, run through sglang-jax's real scheduler code.

Reproduces run 20261204-104902 at c=128: attention ranks hold 32/32/32/31
requests, part of them still in the in-flight prefill batch (last_batch, not
yet merged into running_batch). The next request must go to rank 3, and one
more must wait in pending_dp_reqs instead of landing on a full rank. Expert
ranks (4-7) must never be chosen, even when idle or explicitly requested.

  uv run --with sglang-jax==0.1.0rc0 python tests/test_afd_dp_assignment.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "afd"))

import sgl_jax.srt.managers.scheduler as sched_mod
from sgl_jax.srt.managers.io_struct import TokenizedGenerateReqInput

from launch_sglang_afd import install_afd_patches

install_afd_patches(n_attn=4, skip_exp_attn=True, layout="row_snake", rs_combine=True)

DP, CAP = 8, 32


def reqs(prefix, n):
    return [SimpleNamespace(rid=f"{prefix}{i}") for i in range(n)]


def infos(counts, prefix):
    return [SimpleNamespace(reqs=reqs(f"{prefix}{r}-", n), batch_is_full=False, chunked_req=None) for r, n in enumerate(counts)]


def scheduler(running, in_flight):
    s = object.__new__(sched_mod.Scheduler)
    s.dp_size = DP
    s.dp_schedule_policy = "min_running_queue"
    s.per_dp_max_running_requests = CAP
    s.pending_dp_reqs = []
    s.waiting_queue = []
    s.running_batch = SimpleNamespace(reqs_info=infos(running, "run"))
    s.last_batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True), reqs_info=infos(in_flight, "pre"))
    s._estimate_req_input_output_tokens = lambda req: (1024, 256)
    return s


def new(rid, dp_rank=None):
    return TokenizedGenerateReqInput(rid=rid, input_ids=[1] * 1024, dp_rank=dp_rank)


failures = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


s = scheduler(running=[16, 16, 16, 16, 0, 0, 0, 0], in_flight=[16, 16, 16, 15, 0, 0, 0, 0])
ready = s.select_dp_for_request([new("a"), new("b")])
check("request goes to the one attention rank with room", [r.dp_rank for r in ready] == [3])
check("overflow request waits instead of joining a full rank", [r.rid for r in s.pending_dp_reqs] == ["b"])

s = scheduler(running=[16, 16, 16, 16, 0, 0, 0, 0], in_flight=[16, 16, 16, 16, 0, 0, 0, 0])
ready = s.select_dp_for_request([])
check("deferred work is retried each tick without error", ready == [])

s = scheduler(running=[3, 2, 2, 2, 0, 0, 0, 0], in_flight=[0] * DP)
ready = s.select_dp_for_request([new(f"r{i}") for i in range(6)] + [new("pinned", dp_rank=6)])
ranks = [r.dp_rank for r in ready]
check("expert ranks are never chosen", all(r < 4 for r in ranks))
check("load is balanced across attention ranks", sorted(ranks) == [0, 1, 1, 2, 2, 3, 3])

sys.exit(1 if failures else 0)
