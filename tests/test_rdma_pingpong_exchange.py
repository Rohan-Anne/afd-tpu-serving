#!/usr/bin/env python3
"""Check afd/rdma_exchange.py against XLA collectives in the ping-pong call order.

Runs on CPU with Pallas interpret mode and 8 fake devices, on the same
("data", "tensor") = (8, 1) mesh and the same sequence of separate shard_maps
as afd/sglang_pingpong.py: prologue dispatch (barrier 2), per half-step
dispatch (0) and combine (1), epilogue combine (3). Exits non-zero on mismatch.

  uv run --with jax==0.10.2 python tests/test_rdma_pingpong_exchange.py
"""
import os
import sys
from pathlib import Path

os.environ["AFD_RDMA_INTERPRET"] = "1"
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=8"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "afd"))

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import rdma_exchange

N_ATTN, N_TOTAL, HALF, D, K, LAYERS = 4, 8, 8, 256, 8, 3
mesh = Mesh(np.array(jax.devices()).reshape(N_TOTAL, 1), ("data", "tensor"))
topo = dict(axis="data", n_attn=N_ATTN, n_total=N_TOTAL)
p2 = P("data", None)
dtype = jnp.bfloat16


def run(rdma):
    p_ag = p2 if rdma else P()

    def gather(h, cid):
        packed = jnp.concatenate([h, h[:, : 2 * K]], axis=-1)
        if rdma:
            g = rdma_exchange.dispatch(packed, collective_id=cid, **topo)
        else:
            g = lax.all_gather(packed, "data", tiled=False)[:N_ATTN]
        return g.reshape(N_ATTN * HALF, D + 2 * K)

    def combine(m_full, cid):
        if rdma:
            return rdma_exchange.combine(m_full[: N_ATTN * HALF].reshape(N_ATTN, HALF, D), collective_id=cid, **topo)
        return lax.psum_scatter(m_full, "data", scatter_dimension=0, tiled=True)

    def experts(ag):
        rank = lax.axis_index("data")
        scale = (rank - N_ATTN + 1).astype(dtype) * jnp.asarray(0.125, dtype)
        real = ag[:, :D] * scale + ag[:, D : D + 1]
        m = jnp.concatenate([real, jnp.zeros((N_ATTN * HALF, D), dtype)], axis=0)
        return jnp.where(rank < N_ATTN, jnp.zeros_like(m), m)

    def smap(fn, n_in, out):
        return jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=n_in, out_specs=out, check_vma=False))

    prologue = smap(lambda h: gather(h, 2), (p2,), p_ag)

    def half_step(h_attn, h_res, ag):
        ag_next = gather(h_attn * jnp.asarray(0.5, dtype), 0)
        out = combine(experts(ag), 1)
        return ag_next, h_res + out

    step = smap(half_step, (p2, p2, p_ag), (p_ag, p2))
    epilogue = smap(lambda h_res, ag: h_res + combine(experts(ag), 3), (p2, p_ag), p2)

    rng = np.random.default_rng(0)
    h0 = jax.device_put(jnp.asarray(rng.standard_normal((N_TOTAL * HALF, D)), dtype), NamedSharding(mesh, p2))
    h1 = jax.device_put(jnp.asarray(rng.standard_normal((N_TOTAL * HALF, D)), dtype), NamedSharding(mesh, p2))
    ag = prologue(h0)
    trace = []
    for layer in range(LAYERS):
        ag, h0 = step(h1, h0, ag)
        trace.append(np.asarray(h0, np.float32)[: N_ATTN * HALF])
        if layer < LAYERS - 1:
            ag, h1 = step(h0, h1, ag)
            trace.append(np.asarray(h1, np.float32)[: N_ATTN * HALF])
        else:
            h1 = epilogue(h1, ag)
            trace.append(np.asarray(h1, np.float32)[: N_ATTN * HALF])
    return trace


xla, pallas = run(False), run(True)
worst = max(float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-9)) for a, b in zip(xla, pallas))
print(f"{len(xla)} exchanges compared, worst relative difference {worst:.4f}")
sys.exit(0 if worst < 0.02 else 1)
