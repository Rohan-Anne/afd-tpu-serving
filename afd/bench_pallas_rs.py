import time
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from afd.sglang_afd_layer import order_devices_2x4_for_afd


def make_row_snake_mesh():
    devs = order_devices_2x4_for_afd(jax.devices(), n_attn=4, layout="row_snake")
    return Mesh(np.array(devs, dtype=object), ("dp",))


def pallas_bidir_ring_rs_matmul(x_8chunk, comp_mb0, w, collective_id=12):
    # 4-step Bidirectional (2-way) 8-chip Ring Reduce-Scatter overlapped with 4 matmul tiles.
    # x_8chunk: (8, T_local, H) bf16 in HBM
    # Returns:
    #   rs_out: (T_local, H) bf16 = sum_{k=0..7} x_8chunk_on_chip_k[rank]
    #   mm_out: (T_local, N) bf16 = comp_mb0 @ w
    n_dev, t_local, hidden = x_8chunk.shape
    assert n_dev == 8
    n_steps = 4
    n_out = w.shape[1]
    bn = n_out // n_steps

    def _kernel(
        x_ref, comp_ref, w_ref,
        rs_out_ref, mm_out_ref,
        cw_buf, ccw_buf, cw_send_tmp, ccw_send_tmp,
        cw_send_sem, cw_recv_sem, ccw_send_sem, ccw_recv_sem,
    ):
        step = pl.program_id(0)
        rank = lax.axis_index("dp")
        right = (rank + 1) % n_dev
        left = (rank - 1) % n_dev

        @pl.when(step == 0)
        def _init_barrier():
            barrier_sem = pltpu.get_barrier_semaphore()
            pl.semaphore_signal(barrier_sem, inc=1, device_id=right)
            pl.semaphore_signal(barrier_sem, inc=1, device_id=left)
            pl.semaphore_wait(barrier_sem, 2)

        # Double-buffer slots: write remote incoming into recv_slot = step % 2,
        # read previous step's incoming from prev_slot = (step - 1) % 2.
        recv_slot = step % 2
        prev_slot = 1 - recv_slot

        # Target chunk indices for CW (4 hops: r+4 -> r+3 -> r+2 -> r+1) and CCW (3 hops: r-3 -> r-2 -> r-1)
        cw_idx = (rank + 4 - step) % n_dev
        ccw_idx = (rank - 3 + step) % n_dev

        # Prepare CW outgoing buffer in VMEM -> write to HBM send_tmp
        @pl.when(step == 0)
        def _prep_cw0():
            cw_send_tmp[...] = x_ref[cw_idx]

        @pl.when(step > 0)
        def _prep_cwn():
            cw_send_tmp[...] = (
                x_ref[cw_idx].astype(jnp.float32) + cw_buf[prev_slot].astype(jnp.float32)
            ).astype(x_8chunk.dtype)

        # Prepare CCW outgoing buffer for steps 0..2
        @pl.when(step == 0)
        def _prep_ccw0():
            ccw_send_tmp[...] = x_ref[ccw_idx]

        @pl.when((step > 0) & (step < n_steps - 1))
        def _prep_ccwn():
            ccw_send_tmp[...] = (
                x_ref[ccw_idx].astype(jnp.float32) + ccw_buf[prev_slot].astype(jnp.float32)
            ).astype(x_8chunk.dtype)

        cw_copy = pltpu.make_async_remote_copy(
            src_ref=cw_send_tmp,
            dst_ref=cw_buf.at[recv_slot],
            send_sem=cw_send_sem,
            recv_sem=cw_recv_sem,
            device_id=right,
        )
        ccw_copy = pltpu.make_async_remote_copy(
            src_ref=ccw_send_tmp,
            dst_ref=ccw_buf.at[recv_slot],
            send_sem=ccw_send_sem,
            recv_sem=ccw_recv_sem,
            device_id=left,
        )

        # Fire async ICI DMAs before matmul tile!
        cw_copy.start()

        @pl.when(step < n_steps - 1)
        def _start_ccw():
            ccw_copy.start()

        # Overlap MXU matmul tile while both CW and CCW DMAs fly!
        mm_out_ref[...] = jnp.dot(
            comp_ref[...], w_ref[...], preferred_element_type=jnp.float32
        ).astype(comp_mb0.dtype)

        cw_copy.wait()

        @pl.when(step < n_steps - 1)
        def _wait_ccw():
            ccw_copy.wait()

        # On final step (step == 3):
        #   cw_buf[recv_slot] holds sum of {rank-4, rank-3, rank-2, rank-1}
        #   ccw_buf[prev_slot] holds sum of {rank+3, rank+2, rank+1} (arrived at step 2)
        #   x_ref[rank] holds own contribution
        @pl.when(step == n_steps - 1)
        def _finalize():
            rs_out_ref[...] = (
                x_ref[rank].astype(jnp.float32)
                + cw_buf[recv_slot].astype(jnp.float32)
                + ccw_buf[prev_slot].astype(jnp.float32)
            ).astype(x_8chunk.dtype)

            def _exit_barrier(second_sem):
                pl.semaphore_signal(second_sem, inc=1, device_id=right)
                pl.semaphore_signal(second_sem, inc=1, device_id=left)
                pl.semaphore_wait(second_sem, 2)

            pl.run_scoped(_exit_barrier, pltpu.SemaphoreType.REGULAR)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        grid=(n_steps,),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM),
            pl.BlockSpec((t_local, hidden), lambda s: (0, 0)),
            pl.BlockSpec((hidden, bn), lambda s: (0, s)),
        ],
        out_specs=[
            pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM),
            pl.BlockSpec((t_local, bn), lambda s: (0, s)),
        ],
        scratch_shapes=[
            pltpu.VMEM((2, t_local, hidden), x_8chunk.dtype),
            pltpu.VMEM((2, t_local, hidden), x_8chunk.dtype),
            pltpu.VMEM((t_local, hidden), x_8chunk.dtype),
            pltpu.VMEM((t_local, hidden), x_8chunk.dtype),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ],
    )
    return pl.pallas_call(
        _kernel,
        out_shape=[
            jax.ShapeDtypeStruct((t_local, hidden), x_8chunk.dtype),
            jax.ShapeDtypeStruct((t_local, n_out), comp_mb0.dtype),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            has_side_effects=True,
        ),
    )(x_8chunk, comp_mb0, w)


def bench(name, fn, args, warmup=5, iters=30):
    out = fn(*args)
    jax.block_until_ready(out)
    for _ in range(warmup):
        out = fn(*args)
    jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
    jax.block_until_ready(out)
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"{name:46s}: {ms:7.3f} ms / 48L  ({ms / 48.0 * 1000.0:6.1f} us/layer)")
    return ms, out


def main():
    print(f"JAX {jax.__version__} | devices={len(jax.devices())} | kind={jax.devices()[0].device_kind}")
    mesh = make_row_snake_mesh()
    t_local, hidden = 64, 2048
    rng = np.random.default_rng(7)

    # Shape (8_dev, 8_chunks, t_local, hidden) sharded along axis 0 ("dp")
    x_np = rng.standard_normal((8, 8, t_local, hidden)).astype(np.float32) * 0.1
    x = jax.device_put(jnp.asarray(x_np, dtype=jnp.bfloat16), NamedSharding(mesh, P("dp", None, None, None)))
    c = jax.device_put(
        jnp.asarray(rng.standard_normal((8 * t_local, hidden)).astype(np.float32) * 0.1, dtype=jnp.bfloat16),
        NamedSharding(mesh, P("dp", None)),
    )
    w = jax.device_put(
        jnp.asarray(rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.02, dtype=jnp.bfloat16),
        NamedSharding(mesh, P(None, None)),
    )

    @jax.jit
    def check_pallas(a, comp, wt):
        return jax.shard_map(
            lambda z, cp, w0: pallas_bidir_ring_rs_matmul(z[0], cp, w0, collective_id=12),
            mesh=mesh,
            in_specs=(P("dp", None, None, None), P("dp", None), P(None, None)),
            out_specs=(P("dp", None), P("dp", None)),
            check_vma=False,
        )(a, comp, wt)

    @jax.jit
    def check_ref(a, comp, wt):
        def _ref(z, cp, w0):
            rs = lax.psum_scatter(z[0].reshape(8 * t_local, hidden), "dp", scatter_dimension=0, tiled=True)
            mm = jnp.dot(cp, w0, preferred_element_type=jnp.float32).astype(cp.dtype)
            return rs, mm
        return jax.shard_map(
            _ref,
            mesh=mesh,
            in_specs=(P("dp", None, None, None), P("dp", None), P(None, None)),
            out_specs=(P("dp", None), P("dp", None)),
            check_vma=False,
        )(a, comp, wt)

    rs_got, mm_got = check_pallas(x, c, w)
    rs_ref, mm_ref = check_ref(x, c, w)
    rs_diff = float(jnp.max(jnp.abs(rs_got.astype(jnp.float32) - rs_ref.astype(jnp.float32))))
    mm_diff = float(jnp.max(jnp.abs(mm_got.astype(jnp.float32) - mm_ref.astype(jnp.float32))))
    print(f"VERIFY pallas_bidir_ring_rs_matmul: rs_diff={rs_diff:.6f}, mm_diff={mm_diff:.6f}")
    assert rs_diff < 0.05, f"RS mismatch: {rs_diff}"

    @jax.jit
    def xla_rs_only_48l(a):
        def _body(z):
            x0 = z[0]
            def _step(i, acc):
                inp = x0.at[0].add(acc)
                return lax.psum_scatter(inp.reshape(8 * t_local, hidden), "dp", scatter_dimension=0, tiled=True)
            return lax.fori_loop(0, 48, _step, jnp.zeros((t_local, hidden), jnp.bfloat16))
        return jax.shard_map(_body, mesh=mesh, in_specs=P("dp", None, None, None), out_specs=P("dp", None), check_vma=False)(a)

    @jax.jit
    def xla_rs_matmul_48l(a, comp, wt):
        def _body(z, cp, w0):
            x0 = z[0]
            def _step(i, carry):
                r_acc, m_acc = carry
                inp = x0.at[0].add(r_acc)
                rs = lax.psum_scatter(inp.reshape(8 * t_local, hidden), "dp", scatter_dimension=0, tiled=True)
                mm = jnp.dot(m_acc, w0, preferred_element_type=jnp.float32).astype(cp.dtype)
                return rs, mm
            r_out, m_out = lax.fori_loop(0, 48, _step, (jnp.zeros((t_local, hidden), jnp.bfloat16), cp))
            return r_out + m_out
        return jax.shard_map(
            _body, mesh=mesh, in_specs=(P("dp", None, None, None), P("dp", None), P(None, None)), out_specs=P("dp", None), check_vma=False
        )(a, comp, wt)

    @jax.jit
    def pallas_rs_matmul_48l(a, comp, wt):
        def _body(z, cp, w0):
            x0 = z[0]
            def _step(i, carry):
                r_acc, m_acc = carry
                inp = x0.at[0].add(r_acc)
                rs, mm = pallas_bidir_ring_rs_matmul(inp, m_acc, w0, collective_id=13)
                return rs, mm
            r_out, m_out = lax.fori_loop(0, 48, _step, (jnp.zeros((t_local, hidden), jnp.bfloat16), cp))
            return r_out + m_out
        return jax.shard_map(
            _body, mesh=mesh, in_specs=(P("dp", None, None, None), P("dp", None), P(None, None)), out_specs=P("dp", None), check_vma=False
        )(a, comp, wt)

    t_rs, _ = bench("XLA 8-chip row_snake RS only (48L)", xla_rs_only_48l, (x,))
    t_xm, _ = bench("XLA row_snake RS + matmul (48L)", xla_rs_matmul_48l, (x, c, w))
    t_pf, _ = bench("Pallas FUSED 2-way Ring RS + matmul (48L)", pallas_rs_matmul_48l, (x, c, w))
    print(f"  -> Pallas Fused 2-way RS+MM vs XLA RS+MM: {(t_xm - t_pf) / t_xm * 100.0:+.1f}%! (XLA RS alone={t_rs:.3f} ms)")


if __name__ == "__main__":
    main()
