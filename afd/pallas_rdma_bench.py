#!/usr/bin/env python3
"""Pallas ICI RDMA vs XLA collectives for one AFD ping-pong decode exchange.

Times the exact exchange that afd/sglang_pingpong.py runs 96 times per decode
step on 8x TPU v6e (4 attention chips, 4 expert chips, row_snake layout):

  dispatch  every attention chip's packed tokens [half, d + 2k] reach every
            expert chip                      (today: 8-chip all_gather)
  combine   every expert chip's partial result for attention chip a is summed
            on chip a                        (today: 8-chip psum_scatter)

Designs (dispatch / combine):
  xla             all_gather        / psum_scatter        (what serving runs)
  pallas          RDMA push         / RDMA push + local sum
  pallas_dispatch RDMA push         / psum_scatter
  pallas_combine  all_gather        / RDMA push + local sum
  barrier_only    the peer barrier alone, twice per iteration (kernel floor)

Each iteration is dispatch -> stand-in expert step -> combine, chained by data
dependencies like a real layer. Per-exchange cost is the slope between a
short and a long loop, which cancels launch overhead. Each design runs in its
own process with a timeout, so a hung DMA shows up as TIMEOUT.

  python3 afd/pallas_rdma_bench.py --out /out             # 8 TPU chips
  python3 afd/pallas_rdma_bench.py --interpret --halves 2   # CPU check
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

DESIGNS = ("xla", "pallas", "pallas_dispatch", "pallas_combine", "barrier_only")
N_ATTN = 4
N_DEV = 8


def build(design, half, d, k, interpret):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sglang_afd_layer import order_devices_2x4_for_afd

    devices = order_devices_2x4_for_afd(jax.devices(), N_ATTN, layout="row_snake")
    mesh = Mesh(np.array(devices), ("x",))
    attn = list(range(N_ATTN))
    experts = list(range(N_ATTN, N_DEV))
    width = d + 2 * k
    dtype = jnp.bfloat16
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    hbm = pl.BlockSpec(memory_space=pl.ANY)

    def peer_barrier(is_attn):
        sem = pltpu.get_barrier_semaphore()

        @pl.when(is_attn)
        def _():
            for e in experts:
                pl.semaphore_signal(sem, 1, device_id={"x": e})

        @pl.when(jnp.logical_not(is_attn))
        def _():
            for a in attn:
                pl.semaphore_signal(sem, 1, device_id={"x": a})

        pl.semaphore_wait(sem, len(experts))

    def dispatch_kernel(x_ref, o_ref, send_sems, recv_sems):
        me = lax.axis_index("x")
        is_attn = me < N_ATTN
        peer_barrier(is_attn)

        @pl.when(is_attn)
        def _():
            copies = [
                pltpu.make_async_remote_copy(
                    x_ref, o_ref.at[me], send_sems.at[j], recv_sems.at[me], device_id={"x": e}
                )
                for j, e in enumerate(experts)
            ]
            for c in copies:
                c.start()
            for c in copies:
                c.wait_send()

        @pl.when(jnp.logical_not(is_attn))
        def _():
            for a in attn:
                pltpu.make_async_remote_copy(
                    x_ref, o_ref.at[a], send_sems.at[0], recv_sems.at[a], device_id={"x": a}
                ).wait_recv()

    def combine_kernel(p_ref, o_ref, send_sems, recv_sems):
        me = lax.axis_index("x")
        is_attn = me < N_ATTN
        peer_barrier(is_attn)
        j = me - N_ATTN

        @pl.when(jnp.logical_not(is_attn))
        def _():
            copies = [
                pltpu.make_async_remote_copy(
                    p_ref.at[a], o_ref.at[j], send_sems.at[a], recv_sems.at[j], device_id={"x": a}
                )
                for a in attn
            ]
            for c in copies:
                c.start()
            for c in copies:
                c.wait_send()

        @pl.when(is_attn)
        def _():
            for jj in range(len(experts)):
                pltpu.make_async_remote_copy(
                    p_ref.at[0], o_ref.at[jj], send_sems.at[0], recv_sems.at[jj], device_id={"x": experts[jj]}
                ).wait_recv()

    def barrier_kernel(x_ref, o_ref):
        peer_barrier(lax.axis_index("x") < N_ATTN)

    sems = [pltpu.SemaphoreType.DMA((N_ATTN,)), pltpu.SemaphoreType.DMA((N_ATTN,))]

    pallas_dispatch = pl.pallas_call(
        dispatch_kernel,
        out_shape=jax.ShapeDtypeStruct((N_ATTN, half, width), dtype),
        in_specs=[hbm],
        out_specs=hbm,
        scratch_shapes=sems,
        compiler_params=pltpu.CompilerParams(collective_id=0),
        **extra,
    )
    pallas_combine_raw = pl.pallas_call(
        combine_kernel,
        out_shape=jax.ShapeDtypeStruct((len(experts), half, d), dtype),
        in_specs=[hbm],
        out_specs=hbm,
        scratch_shapes=sems,
        compiler_params=pltpu.CompilerParams(collective_id=1),
        **extra,
    )
    barrier_calls = [
        pl.pallas_call(
            barrier_kernel,
            out_shape=jax.ShapeDtypeStruct((half, width), dtype),
            in_specs=[hbm],
            out_specs=hbm,
            input_output_aliases={0: 0},
            compiler_params=pltpu.CompilerParams(collective_id=cid),
            **extra,
        )
        for cid in (0, 1)
    ]

    def xla_dispatch(h):
        return lax.all_gather(h, "x", tiled=False)[:N_ATTN]

    def xla_combine(partial):
        full = jnp.concatenate([partial.reshape(N_ATTN * half, d), jnp.zeros((N_ATTN * half, d), dtype)], axis=0)
        return lax.psum_scatter(full, "x", scatter_dimension=0, tiled=True)

    def pallas_combine(partial):
        return pallas_combine_raw(partial).astype(jnp.float32).sum(axis=0).astype(dtype)

    dispatch, combine = {
        "xla": (xla_dispatch, xla_combine),
        "pallas": (pallas_dispatch, pallas_combine),
        "pallas_dispatch": (pallas_dispatch, xla_combine),
        "pallas_combine": (xla_dispatch, pallas_combine),
        "barrier_only": (None, None),
    }[design]

    def layer(h):
        me = lax.axis_index("x")
        is_attn = me < N_ATTN
        if design == "barrier_only":
            return barrier_calls[1](barrier_calls[0](h))
        recv = dispatch(h)
        scale = (me - N_ATTN + 1).astype(dtype) * jnp.asarray(0.125, dtype)
        partial = jnp.where(is_attn, jnp.zeros((N_ATTN, half, d), dtype), recv[:, :, :d] * scale)
        out = combine(partial)
        return jnp.where(is_attn, jnp.concatenate([out, h[:, d:]], axis=1), h)

    def make_loop(n):
        def body(h):
            h = h[0]
            h = lax.fori_loop(0, n, lambda _, x: layer(x), h)
            return h[None]

        return jax.jit(jax.shard_map(body, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False))

    def probe(h):
        me = lax.axis_index("x")
        is_attn = me < N_ATTN
        h = h[0]
        recv = dispatch(h)
        scale = (me - N_ATTN + 1).astype(dtype) * jnp.asarray(0.125, dtype)
        partial = jnp.where(is_attn, jnp.zeros((N_ATTN, half, d), dtype), recv[:, :, :d] * scale)
        return recv[None], combine(partial)[None]

    probe_fn = jax.jit(
        jax.shard_map(probe, mesh=mesh, in_specs=P("x"), out_specs=(P("x"), P("x")), check_vma=False)
    )
    sharding = NamedSharding(mesh, P("x"))
    coords = [getattr(dv, "coords", None) for dv in devices]
    return make_loop, probe_fn, sharding, coords


def reference(h_np, d):
    import numpy as np

    real = h_np[:N_ATTN].astype(np.float32)
    combined = np.zeros((N_ATTN,) + real.shape[1:-1] + (d,), np.float32)
    for e in range(N_ATTN, N_DEV):
        combined += real[:, :, :d] * ((e - N_ATTN + 1) * 0.125)
    return real, combined


def run_child(args):
    import jax
    import jax.numpy as jnp
    import numpy as np

    rows = []
    rng = np.random.default_rng(0)
    for half in args.halves:
        row = {"design": args.design, "half": half, "d": args.hidden, "k": args.topk}
        try:
            make_loop, probe_fn, sharding, coords = build(args.design, half, args.hidden, args.topk, args.interpret)
            row["coords"] = coords
            width = args.hidden + 2 * args.topk
            h_np = rng.standard_normal((N_DEV, half, width), dtype=np.float32)
            h = jax.device_put(jnp.asarray(h_np, jnp.bfloat16), sharding)

            if args.design != "barrier_only":
                recv, comb = probe_fn(h)
                recv = np.asarray(recv, np.float32)
                comb = np.asarray(comb, np.float32)
                ref_recv, ref_comb = reference(np.asarray(jnp.asarray(h_np, jnp.bfloat16), np.float32), args.hidden)
                bf = np.asarray(jnp.asarray(ref_recv, jnp.bfloat16), np.float32)
                row["dispatch_exact"] = bool(all(np.array_equal(recv[e], bf) for e in range(N_ATTN, N_DEV)))
                err = np.abs(comb[:N_ATTN] - ref_comb).max() / max(np.abs(ref_comb).max(), 1e-9)
                row["combine_rel_err"] = float(err)

            short, long_ = make_loop(args.short), make_loop(args.long)
            for fn in (short, long_):
                for _ in range(3):
                    jax.block_until_ready(fn(h))

            def timed(fn):
                t0 = time.perf_counter()
                jax.block_until_ready(fn(h))
                return time.perf_counter() - t0

            ts, tl = [], []
            for _ in range(args.reps):
                ts.append(timed(short))
                tl.append(timed(long_))
            slope = (statistics.median(tl) - statistics.median(ts)) / (args.long - args.short)
            row["us_per_exchange"] = round(slope * 1e6, 2)
            row["ms_long_loop"] = round(statistics.median(tl) * 1e3, 3)
            row["ms_short_loop"] = round(statistics.median(ts) * 1e3, 3)
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        print("RESULT " + json.dumps(row), flush=True)
        rows.append(row)
    return rows


def run_parent(args):
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for design in args.designs:
        cmd = [sys.executable, __file__, "--child", "--design", design,
               "--halves", ",".join(map(str, args.halves)), "--hidden", str(args.hidden),
               "--topk", str(args.topk), "--short", str(args.short), "--long", str(args.long),
               "--reps", str(args.reps)] + (["--interpret"] if args.interpret else [])
        print(f"=== {design}", flush=True)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
            lines = [json.loads(l[7:]) for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
            if proc.returncode != 0 and not lines:
                lines = [{"design": design, "error": f"exit {proc.returncode}: {proc.stderr[-1500:]}"}]
        except subprocess.TimeoutExpired:
            lines = [{"design": design, "error": f"TIMEOUT after {args.timeout}s (likely DMA hang)"}]
        for row in lines:
            print(json.dumps(row), flush=True)
        results.extend(lines)
        if out_dir:
            (out_dir / "rdma_bench.json").write_text(json.dumps(results, indent=2))

    print("\nus per dispatch+combine (slope), by tokens per attention chip per micro-batch")
    halves = args.halves
    print(f"{'design':16s}" + "".join(f"{h:>10d}" for h in halves))
    for design in args.designs:
        cells = []
        for hv in halves:
            r = next((r for r in results if r.get("design") == design and r.get("half") == hv), None)
            cells.append(f"{r['us_per_exchange']:10.1f}" if r and "us_per_exchange" in r else f"{'ERR':>10s}")
        print(f"{design:16s}" + "".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", default=",".join(DESIGNS))
    ap.add_argument("--design")
    ap.add_argument("--halves", default="2,8,16,32,64", help="tokens per attention chip per micro-batch")
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--short", type=int, default=16)
    ap.add_argument("--long", type=int, default=112)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--interpret", action="store_true")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    args.halves = [int(x) for x in args.halves.split(",")]
    args.designs = args.designs.split(",")
    if args.interpret:
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + f" --xla_force_host_platform_device_count={N_DEV}"
    if args.child:
        run_child(args)
    else:
        run_parent(args)


if __name__ == "__main__":
    main()
