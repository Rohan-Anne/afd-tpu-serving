#!/usr/bin/env python3
"""Pallas ICI RDMA micro-benchmark for AFD on 8x TPU v6e.

First step toward a custom exchange kernel. It measures, on the real ICI:
  1. the cost of a one-sided Pallas RDMA transfer between the attention group
     and the expert group, vs XLA's collective (ppermute);
  2. the "overlap budget": how a full serial AFD layer (transfer + expert
     matmul + transfer) compares to max(transfer-only, compute-only). If
     serial >> max, a pipelined kernel that overlaps transfer with compute can
     reclaim ~min(transfer, compute) per layer -- the exchange cost the
     profiling (AFD_PROFILE.md) found dominates at high concurrency.

Topology: 8 chips ordered attention [0..3] then expert [4..7] (row layout), so
chip a pairs with chip a+4 across the short mesh axis (1 ICI hop). One AFD
"layer" on that primitive link:
    dispatch:  attention chip a  --RDMA-->  expert chip a   (send tokens)
    expert:    y = h @ W                                    (expert matmul)
    combine:   expert chip a    --RDMA-->  attention chip a (send results)
Reference per attention chip a: y_a = h_a @ W_{a+4} (float32, rel err < 2%).
This is the pairwise primitive; the full AFD all-to-all (each attention chip
to all 4 expert chips) is the same remote-copy fanned out, the next step once
the primitive and its overlap headroom are validated here.

Designs (each guarded; a hang/failure is reported, not fatal):
  collective     full layer, dispatch+combine via lax.ppermute (XLA picks it).
  rdma           full layer, dispatch+combine via Pallas remote DMA (no overlap).
  transfer_only  dispatch+combine RDMA, no matmul (pure exchange cost).
  compute_only   expert matmul, no transfer (pure compute cost).

  python3 afd/pallas_rdma_bench.py                      # on a TPU VM (8 chips)
  python3 afd/pallas_rdma_bench.py --tokens 8,32,128,512 --hidden 2048
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # friend's modules
try:
    from sglang_afd_layer import order_devices_2x4_for_afd
except Exception:
    def order_devices_2x4_for_afd(devices, n_attn, layout="row"):
        return list(devices)

SEED = 1234


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="8,32,128,512", help="tokens per attention chip")
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--layout", default="row", choices=["row", "row_snake", "naive"])
    ap.add_argument("--designs", default="collective,rdma,transfer_only,compute_only")
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()

    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    try:
        from jax import shard_map
    except ImportError:
        from jax.experimental.shard_map import shard_map
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    H = args.hidden
    devs = jax.devices()
    n = len(devs)
    half = n // 2
    if n != 8:
        print(f"WARNING: expected 8 chips, found {n}; pairing is (i, i+{half})")
    ordered = order_devices_2x4_for_afd(devs, half, layout=args.layout)
    mesh = Mesh(np.array(ordered), ("x",))
    dtype = jnp.bfloat16
    print(f"{n} chips, layout={args.layout}, hidden={H}, layers={args.layers}")
    print(f"devices: {[(d.id, getattr(d, 'coords', None)) for d in ordered]}")

    rng = np.random.default_rng(SEED)
    W = (rng.standard_normal((n, H, H), dtype=np.float32) / H**0.5).astype(np.float32)
    W[:half] = 0.0  # attention chips hold no experts

    def partner(i):
        return lax.rem(i + half, n)

    def bench(fn, a, iters):
        for _ in range(5):
            jax.block_until_ready(fn(*a))
        t0 = time.perf_counter()
        for _ in range(iters):
            jax.block_until_ready(fn(*a))
        return (time.perf_counter() - t0) * 1000.0 / iters

    def jit_step(step):
        return jax.jit(shard_map(step, mesh=mesh,
                                 in_specs=(P("x", None), P("x", None), P()),
                                 out_specs=P("x", None), check_vma=False))

    # ---- Pallas one-sided RDMA transfer (push my tile into partner's out) ---
    def remote_copy_kernel(x_ref, o_ref, send_sem, recv_sem):
        i = lax.axis_index("x")
        cp = pltpu.make_async_remote_copy(
            src_ref=x_ref, dst_ref=o_ref, send_sem=send_sem, recv_sem=recv_sem,
            device_id=partner(i), device_id_type=pltpu.DeviceIdType.LOGICAL)
        cp.start()
        cp.wait()

    def rdma(x, b):
        return pl.pallas_call(
            remote_copy_kernel,
            out_shape=jax.ShapeDtypeStruct((b, H), dtype),
            scratch_shapes=[pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA])(x)

    # ---- layer variants ----------------------------------------------------
    def collective_layer(h, w, b):
        down = [(a, a + half) for a in range(half)] + [(a + half, a) for a in range(half)]
        up = [(a + half, a) for a in range(half)] + [(a, a + half) for a in range(half)]
        i = lax.axis_index("x")
        h_e = lax.ppermute(h, "x", down)
        y_e = h_e @ w
        y_a = lax.ppermute(y_e, "x", up)
        return jnp.where(i < half, y_a, jnp.zeros_like(y_a))

    def rdma_layer(h, w, b):
        i = lax.axis_index("x")
        h_e = rdma(h, b)
        y_e = h_e @ w
        y_a = rdma(y_e, b)
        return jnp.where(i < half, y_a, jnp.zeros_like(y_a))

    def transfer_only_layer(h, w, b):
        return rdma(rdma(h, b), b)                     # dispatch + combine, no matmul

    def compute_only_layer(h, w, b):
        return h @ w                                   # expert matmul, no transfer

    layer_fns = {"collective": collective_layer, "rdma": rdma_layer,
                 "transfer_only": transfer_only_layer, "compute_only": compute_only_layer}
    checks = {"collective": True, "rdma": True, "transfer_only": False, "compute_only": False}

    def build(name, b):
        lf = layer_fns[name]
        def step(h, w, nl):
            return lax.fori_loop(0, nl, lambda _, acc: lf(acc, w, b), h)
        return jit_step(step)

    for b in [int(t) for t in args.tokens.split(",")]:
        print(f"\n=== tokens/attention-chip = {b} (total attn tokens {half*b}) ===")
        h_np = rng.standard_normal((n, b, H), dtype=np.float32)
        h_np[half:] = 0.0
        ref = np.stack([h_np[a].astype(np.float32) @ W[a + half] for a in range(half)])
        rel_ref = float(np.abs(ref).mean()) + 1e-9
        w = jax.device_put(jnp.asarray(W, dtype), NamedSharding(mesh, P("x", None, None)))
        h = jax.device_put(jnp.asarray(h_np, dtype), NamedSharding(mesh, P("x", None)))
        nl1, nlL = jnp.int32(1), jnp.int32(args.layers)

        us = {}
        for name in args.designs.split(","):
            try:
                fn = build(name, b)
                tag = ""
                if checks[name]:
                    got = np.asarray(jax.block_until_ready(fn(h, w, nl1)))[:half].astype(np.float32)
                    rel = float(np.abs(got - ref).mean()) / rel_ref
                    tag = "ok" if rel < 0.02 else f"BAD rel={rel:.3f}"
                ms = bench(fn, (h, w, nlL), args.iters)
                us[name] = ms / args.layers * 1000.0
                print(f"  {name:13s} {ms:8.3f} ms / {args.layers} layers = {us[name]:7.1f} us/layer  {tag}")
            except Exception as e:
                print(f"  {name:13s} FAILED: {type(e).__name__}: {str(e)[:120]}")
                traceback.print_exc(limit=1)

        if {"rdma", "transfer_only", "compute_only"} <= us.keys():
            serial = us["rdma"]
            floor = max(us["transfer_only"], us["compute_only"])
            headroom = serial - floor
            print(f"  -> overlap budget: serial {serial:.1f} vs max(xfer,compute) {floor:.1f} "
                  f"=> up to {headroom:.1f} us/layer ({100*headroom/serial:.0f}%) reclaimable by pipelining")
        if {"collective", "rdma"} <= us.keys():
            print(f"  -> rdma vs collective transfer path: {us['rdma']:.1f} vs {us['collective']:.1f} us/layer")


if __name__ == "__main__":
    main()
