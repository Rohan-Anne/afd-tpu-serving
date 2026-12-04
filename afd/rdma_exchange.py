"""Pallas ICI RDMA dispatch and combine for AFD on TPU.

Call inside shard_map over a mesh whose `axis` orders attention ranks
[0, n_attn) before expert ranks [n_attn, n_total).

  dispatch(x)        x: [half, w] on every rank. Returns [n_attn, half, w];
                     on expert ranks row a is attention rank a's x. Each
                     attention rank pushes x straight to every expert rank.
  combine(partial)   partial: [n_attn, half, d]; on expert ranks row a is that
                     expert's contribution for attention rank a. Returns
                     [half, d]; on attention ranks it is the sum over experts.

Outputs on the other role's ranks are unspecified. Each call site needs its
own collective_id whenever two calls with the same id could run back to back.
"""
import os

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_INTERPRET = os.environ.get("AFD_RDMA_INTERPRET", "0") == "1"


def _extra():
    return {"interpret": pltpu.InterpretParams()} if _INTERPRET else {}


def _peer_barrier(axis, is_attn, attn, experts):
    sem = pltpu.get_barrier_semaphore()

    @pl.when(is_attn)
    def _():
        for e in experts:
            pl.semaphore_signal(sem, 1, device_id={axis: e})

    @pl.when(jnp.logical_not(is_attn))
    def _():
        for a in attn:
            pl.semaphore_signal(sem, 1, device_id={axis: a})

    pl.semaphore_wait(sem, len(experts))


def barrier(x, *, axis, n_attn, n_total, collective_id):
    attn, experts = list(range(n_attn)), list(range(n_attn, n_total))
    assert len(attn) == len(experts), "the peer barrier assumes an n:n split"

    def kernel(x_ref, o_ref):
        _peer_barrier(axis, lax.axis_index(axis) < n_attn, attn, experts)

    hbm = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        in_specs=[hbm],
        out_specs=hbm,
        input_output_aliases={0: 0},
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        **_extra(),
    )(x)


def dispatch(x, *, axis, n_attn, n_total, collective_id):
    attn, experts = list(range(n_attn)), list(range(n_attn, n_total))
    assert len(attn) == len(experts), "the peer barrier assumes an n:n split"

    def kernel(x_ref, o_ref, send_sems, recv_sems):
        me = lax.axis_index(axis)
        is_attn = me < n_attn
        _peer_barrier(axis, is_attn, attn, experts)

        @pl.when(is_attn)
        def _():
            copies = [
                pltpu.make_async_remote_copy(
                    x_ref, o_ref.at[me], send_sems.at[j], recv_sems.at[me], device_id={axis: e}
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
                    x_ref, o_ref.at[a], send_sems.at[0], recv_sems.at[a], device_id={axis: a}
                ).wait_recv()

    hbm = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_attn,) + x.shape, x.dtype),
        in_specs=[hbm],
        out_specs=hbm,
        scratch_shapes=[pltpu.SemaphoreType.DMA((len(experts),)), pltpu.SemaphoreType.DMA((n_attn,))],
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        **_extra(),
    )(x)


def combine(partial, *, axis, n_attn, n_total, collective_id):
    attn, experts = list(range(n_attn)), list(range(n_attn, n_total))
    assert len(attn) == len(experts), "the peer barrier assumes an n:n split"
    n_ffn = len(experts)

    def kernel(p_ref, o_ref, send_sems, recv_sems):
        me = lax.axis_index(axis)
        is_attn = me < n_attn
        _peer_barrier(axis, is_attn, attn, experts)
        j = me - n_attn

        @pl.when(jnp.logical_not(is_attn))
        def _():
            copies = [
                pltpu.make_async_remote_copy(
                    p_ref.at[a], o_ref.at[j], send_sems.at[a], recv_sems.at[j], device_id={axis: a}
                )
                for a in attn
            ]
            for c in copies:
                c.start()
            for c in copies:
                c.wait_send()

        @pl.when(is_attn)
        def _():
            for jj, e in enumerate(experts):
                pltpu.make_async_remote_copy(
                    p_ref.at[0], o_ref.at[jj], send_sems.at[0], recv_sems.at[jj], device_id={axis: e}
                ).wait_recv()

    hbm = pl.BlockSpec(memory_space=pl.ANY)
    parts = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_ffn,) + partial.shape[1:], partial.dtype),
        in_specs=[hbm],
        out_specs=hbm,
        scratch_shapes=[pltpu.SemaphoreType.DMA((n_attn,)), pltpu.SemaphoreType.DMA((n_ffn,))],
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        **_extra(),
    )(partial)
    return parts.astype(jnp.float32).sum(axis=0).astype(partial.dtype)
