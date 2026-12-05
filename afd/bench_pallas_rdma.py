import time
import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from afd.sglang_afd_layer import order_devices_2x4_for_afd


def make_2x4_grid():
    devs = order_devices_2x4_for_afd(jax.devices(), n_attn=4, layout="row")
    return np.array(devs, dtype=object).reshape(2, 4)


def make_row_snake_mesh():
    devs = order_devices_2x4_for_afd(jax.devices(), n_attn=4, layout="row_snake")
    return Mesh(np.array(devs, dtype=object), ("dp",))


def build_xla_row_snake_48l(mesh_1d, t_local, hidden, n_layers=48):
    def _body(x):
        def _layer(i, h):
            # Current winning AFD collective pair on 1D 8-chip ring:
            # 1) all_gather across 8 chips (Attention -> Experts)
            # 2) psum_scatter across 8 chips (Experts -> Attention)
            g = jax.lax.all_gather(h, "dp", axis=0, tiled=True)
            # Slice 1/2 (4 active chips) to emulate 4A:4E expert output combine
            return jax.lax.psum_scatter(g, "dp", scatter_dimension=0, tiled=True)

        return jax.lax.fori_loop(0, n_layers, _layer, x)

    fn = jax.shard_map(_body, mesh=mesh_1d, in_specs=P("dp", None), out_specs=P("dp", None))
    return jax.jit(fn)


def build_xla_2d_ppermute_48l(mesh_2d, t_local, hidden, n_layers=48):
    def _body(x):
        def _layer(i, h):
            # XLA baseline for Option A: ppermute vertical + 4-chip col AG + 4-chip col RS + ppermute vertical
            v1 = jax.lax.ppermute(h, "role", [(0, 1), (1, 0)])
            g = jax.lax.all_gather(v1, "col", axis=0, tiled=True)
            rs = jax.lax.psum_scatter(g, "col", scatter_dimension=0, tiled=True)
            return jax.lax.ppermute(rs, "role", [(0, 1), (1, 0)])

        return jax.lax.fori_loop(0, n_layers, _layer, x)

    fn = jax.shard_map(
        _body,
        mesh=mesh_2d,
        in_specs=P("role", "col", None),
        out_specs=P("role", "col", None),
    )
    return jax.jit(fn)


def pallas_vertical_swap(x, collective_id=0):
    def _kernel(src_ref, dst_ref, send_sem, recv_sem):
        role = jax.lax.axis_index("role")
        col = jax.lax.axis_index("col")
        peer = (1 - role, col)

        barrier_sem = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(barrier_sem, inc=1, device_id=peer)
        pl.semaphore_wait(barrier_sem, 1)

        copy = pltpu.make_async_remote_copy(
            src_ref=src_ref,
            dst_ref=dst_ref,
            send_sem=send_sem,
            recv_sem=recv_sem,
            device_id=peer,
        )
        copy.start()
        copy.wait()

        def _exit_barrier(second_sem):
            pl.semaphore_signal(second_sem, inc=1, device_id=peer)
            pl.semaphore_wait(second_sem, 1)

        pl.run_scoped(_exit_barrier, pltpu.SemaphoreType.REGULAR)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=[pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA],
    )
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            has_side_effects=True,
        ),
    )(x)


def build_pallas_option_a_48l(mesh_2d, t_local, hidden, n_layers=48):
    def _body(x):
        def _layer(i, h):
            # Squeeze leading mesh axes (1, 1, T, H) -> (T, H) for 2D HBM RDMA
            h2 = h[0, 0]
            v1 = pallas_vertical_swap(h2, collective_id=0)
            g = jax.lax.all_gather(v1, "col", axis=0, tiled=True)
            rs = jax.lax.psum_scatter(g, "col", scatter_dimension=0, tiled=True)
            v2 = pallas_vertical_swap(rs, collective_id=1)
            return v2[None, None, :, :]

        return jax.lax.fori_loop(0, n_layers, _layer, x)

    fn = jax.shard_map(
        _body,
        mesh=mesh_2d,
        in_specs=P("role", "col", None),
        out_specs=P("role", "col", None),
        check_vma=False,
    )
    return jax.jit(fn)


def pallas_fused_rdma_matmul(src_mb1, comp_mb0, w, collective_id=6):
    # True hardware overlap: fire async 1-hop vertical HBM RDMA at tile 0,
    # crunch all N_tiles of comp_mb0 @ w on the MXU while ICI DMA is in flight,
    # and wait for DMA completion at the final tile inside the SAME pallas_call.
    t_local, hidden = comp_mb0.shape
    bn = 256
    n_tiles = hidden // bn

    def _kernel(src_ref, comp_ref, w_ref, dst_ref, out_ref, send_sem, recv_sem):
        n_idx = pl.program_id(0)
        role = jax.lax.axis_index("role")
        col = jax.lax.axis_index("col")
        peer = (1 - role, col)

        copy = pltpu.make_async_remote_copy(
            src_ref=src_ref,
            dst_ref=dst_ref,
            send_sem=send_sem,
            recv_sem=recv_sem,
            device_id=peer,
        )

        @pl.when(n_idx == 0)
        def _start_rdma():
            barrier_sem = pltpu.get_barrier_semaphore()
            pl.semaphore_signal(barrier_sem, inc=1, device_id=peer)
            pl.semaphore_wait(barrier_sem, 1)
            copy.start()

        out_ref[...] = jnp.dot(
            comp_ref[...], w_ref[...], preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

        @pl.when(n_idx == n_tiles - 1)
        def _finish_rdma():
            copy.wait()

            def _exit_barrier(second_sem):
                pl.semaphore_signal(second_sem, inc=1, device_id=peer)
                pl.semaphore_wait(second_sem, 1)

            pl.run_scoped(_exit_barrier, pltpu.SemaphoreType.REGULAR)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec((t_local, hidden), lambda n: (0, 0)),
            pl.BlockSpec((hidden, bn), lambda n: (0, n)),
        ],
        out_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec((t_local, bn), lambda n: (0, n)),
        ],
        scratch_shapes=[pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA],
    )
    return pl.pallas_call(
        _kernel,
        out_shape=[
            jax.ShapeDtypeStruct(src_mb1.shape, src_mb1.dtype),
            jax.ShapeDtypeStruct(comp_mb0.shape, comp_mb0.dtype),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            has_side_effects=True,
        ),
    )(src_mb1, comp_mb0, w)


def pallas_fused_ring_ag_matmul(src_mb1, comp_mb0, w, collective_id=7):
    # Full 8-chip ring All-Gather overlapped with 8 matmul tiles inside ONE pallas_call.
    # Each step s in 0..6 forwards one ring chunk to right neighbor (rank+1)%8
    # while the MXU computes matmul tile s on comp_mb0 @ w[:, s*bn:(s+1)*bn].
    t_local, hidden = comp_mb0.shape
    n_dev = 8
    bn = hidden // n_dev  # 256 for hidden=2048

    def _kernel(src_ref, comp_ref, w_ref, ag_ref, out_ref, send_sem, recv_sem, local_sem):
        step = pl.program_id(0)
        rank = jax.lax.axis_index("dp")
        right = (rank + 1) % n_dev
        left = (rank - 1) % n_dev

        @pl.when(step == 0)
        def _init():
            barrier_sem = pltpu.get_barrier_semaphore()
            pl.semaphore_signal(barrier_sem, inc=1, device_id=right)
            pl.semaphore_signal(barrier_sem, inc=1, device_id=left)
            pl.semaphore_wait(barrier_sem, 2)
            local_copy = pltpu.make_async_copy(src_ref, ag_ref.at[rank], local_sem)
            local_copy.start()
            local_copy.wait()

        # For steps 0..6, send chunk `(rank - step) % 8` to right neighbor while receiving `(rank - step - 1) % 8`
        send_slot = (rank - step) % n_dev
        recv_slot = (rank - step - 1) % n_dev

        send_copy = pltpu.make_async_remote_copy(
            src_ref=ag_ref.at[send_slot],
            dst_ref=ag_ref.at[send_slot],
            send_sem=send_sem,
            recv_sem=recv_sem,
            device_id=right,
        )
        recv_wait_copy = pltpu.make_async_remote_copy(
            src_ref=ag_ref.at[recv_slot],
            dst_ref=ag_ref.at[recv_slot],
            send_sem=send_sem,
            recv_sem=recv_sem,
            device_id=right,
        )

        @pl.when(step < n_dev - 1)
        def _start_hop():
            send_copy.start()

        out_ref[...] = jnp.dot(
            comp_ref[...], w_ref[...], preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

        @pl.when(step < n_dev - 1)
        def _wait_hop():
            send_copy.wait_send()
            recv_wait_copy.wait_recv()

        @pl.when(step == n_dev - 1)
        def _exit():
            def _exit_barrier(second_sem):
                pl.semaphore_signal(second_sem, inc=1, device_id=right)
                pl.semaphore_signal(second_sem, inc=1, device_id=left)
                pl.semaphore_wait(second_sem, 2)

            pl.run_scoped(_exit_barrier, pltpu.SemaphoreType.REGULAR)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        grid=(n_dev,),
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec((t_local, hidden), lambda s: (0, 0)),
            pl.BlockSpec((hidden, bn), lambda s: (0, s)),
        ],
        out_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec((t_local, bn), lambda s: (0, s)),
        ],
        scratch_shapes=[
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ],
    )
    ag_3d, matmul_out = pl.pallas_call(
        _kernel,
        out_shape=[
            jax.ShapeDtypeStruct((n_dev, t_local, hidden), src_mb1.dtype),
            jax.ShapeDtypeStruct(comp_mb0.shape, comp_mb0.dtype),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            has_side_effects=True,
        ),
    )(src_mb1, comp_mb0, w)
    return ag_3d.reshape(n_dev * t_local, hidden), matmul_out


def pallas_fused_bidir_ring_ag_matmul(src_mb1, comp_mb0, w, collective_id=10):
    # Bidirectional (2-way) 8-chip Ring All-Gather overlapped with 4 matmul tiles inside ONE pallas_call.
    # Uses BOTH clockwise (right) and counter-clockwise (left) ICI links simultaneously:
    #   Steps 0..2: CW sends (rank-s)%8 -> right AND CCW sends (rank+s)%8 -> left (6 chunks in 3 hops)
    #   Step 3:     CW sends (rank-3)%8 -> right (delivers the 7th opposite chunk (rank-4)%8)
    # Every hop overlaps with one [t_local, 512] matmul tile on the MXU!
    t_local, hidden = comp_mb0.shape
    n_dev = 8
    n_steps = 4
    bn = hidden // n_steps  # 512 for hidden=2048

    def _kernel(
        src_ref, comp_ref, w_ref, ag_ref, out_ref,
        cw_send_sem, cw_recv_sem, ccw_send_sem, ccw_recv_sem, local_sem,
    ):
        step = pl.program_id(0)
        rank = jax.lax.axis_index("dp")
        right = (rank + 1) % n_dev
        left = (rank - 1) % n_dev

        @pl.when(step == 0)
        def _init():
            barrier_sem = pltpu.get_barrier_semaphore()
            pl.semaphore_signal(barrier_sem, inc=1, device_id=right)
            pl.semaphore_signal(barrier_sem, inc=1, device_id=left)
            pl.semaphore_wait(barrier_sem, 2)
            local_copy = pltpu.make_async_copy(src_ref, ag_ref.at[rank], local_sem)
            local_copy.start()
            local_copy.wait()

        cw_send_slot = (rank - step) % n_dev
        cw_recv_slot = (rank - step - 1) % n_dev
        ccw_send_slot = (rank + step) % n_dev
        ccw_recv_slot = (rank + step + 1) % n_dev

        cw_send = pltpu.make_async_remote_copy(
            src_ref=ag_ref.at[cw_send_slot],
            dst_ref=ag_ref.at[cw_send_slot],
            send_sem=cw_send_sem,
            recv_sem=cw_recv_sem,
            device_id=right,
        )
        cw_recv = pltpu.make_async_remote_copy(
            src_ref=ag_ref.at[cw_recv_slot],
            dst_ref=ag_ref.at[cw_recv_slot],
            send_sem=cw_send_sem,
            recv_sem=cw_recv_sem,
            device_id=right,
        )
        ccw_send = pltpu.make_async_remote_copy(
            src_ref=ag_ref.at[ccw_send_slot],
            dst_ref=ag_ref.at[ccw_send_slot],
            send_sem=ccw_send_sem,
            recv_sem=ccw_recv_sem,
            device_id=left,
        )
        ccw_recv = pltpu.make_async_remote_copy(
            src_ref=ag_ref.at[ccw_recv_slot],
            dst_ref=ag_ref.at[ccw_recv_slot],
            send_sem=ccw_send_sem,
            recv_sem=ccw_recv_sem,
            device_id=left,
        )

        cw_send.start()

        @pl.when(step < n_steps - 1)
        def _start_ccw():
            ccw_send.start()

        out_ref[...] = jnp.dot(
            comp_ref[...], w_ref[...], preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

        cw_send.wait_send()
        cw_recv.wait_recv()

        @pl.when(step < n_steps - 1)
        def _wait_ccw():
            ccw_send.wait_send()
            ccw_recv.wait_recv()

        @pl.when(step == n_steps - 1)
        def _exit():
            def _exit_barrier(second_sem):
                pl.semaphore_signal(second_sem, inc=1, device_id=right)
                pl.semaphore_signal(second_sem, inc=1, device_id=left)
                pl.semaphore_wait(second_sem, 2)

            pl.run_scoped(_exit_barrier, pltpu.SemaphoreType.REGULAR)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        grid=(n_steps,),
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec((t_local, hidden), lambda s: (0, 0)),
            pl.BlockSpec((hidden, bn), lambda s: (0, s)),
        ],
        out_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec((t_local, bn), lambda s: (0, s)),
        ],
        scratch_shapes=[
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ],
    )
    ag_3d, matmul_out = pl.pallas_call(
        _kernel,
        out_shape=[
            jax.ShapeDtypeStruct((n_dev, t_local, hidden), src_mb1.dtype),
            jax.ShapeDtypeStruct(comp_mb0.shape, comp_mb0.dtype),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            has_side_effects=True,
        ),
    )(src_mb1, comp_mb0, w)
    return ag_3d.reshape(n_dev * t_local, hidden), matmul_out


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
    print(f"{name:45s}: {ms:7.3f} ms / 48L  ({ms / 48.0 * 1000.0:6.1f} us/layer)")
    return ms, out


def main():
    print(f"JAX {jax.__version__} | devices={len(jax.devices())} | kind={jax.devices()[0].device_kind}")
    mesh_1d = make_row_snake_mesh()
    mesh_2d = Mesh(make_2x4_grid(), ("role", "col"))

    # Verify numerical exactness of Pallas vertical swap first
    x_check = jnp.arange(2 * 4 * 16 * 128, dtype=jnp.bfloat16).reshape(2, 4, 16, 128)
    x_check = jax.device_put(x_check, NamedSharding(mesh_2d, P("role", "col", None, None)))

    @jax.jit
    def check_pallas(a):
        return jax.shard_map(
            lambda z: pallas_vertical_swap(z[0, 0], collective_id=5)[None, None, :, :],
            mesh=mesh_2d,
            in_specs=P("role", "col", None, None),
            out_specs=P("role", "col", None, None),
            check_vma=False,
        )(a)

    @jax.jit
    def check_xla(a):
        return jax.shard_map(
            lambda z: jax.lax.ppermute(z, "role", [(0, 1), (1, 0)]),
            mesh=mesh_2d,
            in_specs=P("role", "col", None, None),
            out_specs=P("role", "col", None, None),
        )(a)

    got = np.asarray(check_pallas(x_check))
    exp = np.asarray(check_xla(x_check))
    max_diff = float(np.max(np.abs(got.astype(np.float32) - exp.astype(np.float32))))
    print(f"VERIFY pallas_vertical_swap max_diff={max_diff:.6f}")
    assert max_diff == 0.0, f"Mismatch: {max_diff}"

    hidden = 2048
    for t_local in [16, 64, 128, 256]:
        print(f"\n=== T_local={t_local} (per-chip decode micro-batch, total 4A tokens={t_local * 4}, H={hidden}) ===")
        x1d = jax.device_put(
            jnp.ones((8 * t_local, hidden), dtype=jnp.bfloat16) * 0.01,
            NamedSharding(mesh_1d, P("dp", None)),
        )
        x2d = jax.device_put(
            jnp.ones((2, 4, t_local, hidden), dtype=jnp.bfloat16) * 0.01,
            NamedSharding(mesh_2d, P("role", "col", None, None)),
        )
        m_rs, _ = bench("XLA 1D row_snake (8-chip AG+RS)", build_xla_row_snake_48l(mesh_1d, t_local, hidden), (x1d,))
        m_2d, _ = bench("XLA 2D (ppermute + 4-chip col AG+RS)", build_xla_2d_ppermute_48l(mesh_2d, t_local, hidden), (x2d,))
        m_pl, _ = bench("Pallas Option A (1-hop RDMA + 4-chip col)", build_pallas_option_a_48l(mesh_2d, t_local, hidden), (x2d,))
        print(f"  -> Pallas Option A vs XLA row_snake: {(m_rs - m_pl) / m_rs * 100.0:+.1f}%  |  vs XLA 2D: {(m_2d - m_pl) / m_2d * 100.0:+.1f}%")

    # Stage B: Overlap check (compute + vertical RDMA in parallel vs serialized)
    print("\n=== Stage B: Overlap test (T_local=64, H=2048, synthetic 2048x2048 matmul) ===")
    t_local = 64
    x2d = jax.device_put(
        jnp.ones((2, 4, t_local, hidden), dtype=jnp.bfloat16) * 0.01,
        NamedSharding(mesh_2d, P("role", "col", None, None)),
    )
    w = jax.device_put(
        jnp.ones((hidden, hidden), dtype=jnp.bfloat16) * 0.01,
        NamedSharding(mesh_2d, P(None, None)),
    )

    @jax.jit
    def only_rdma(a):
        return jax.shard_map(
            lambda z: jax.lax.fori_loop(0, 48, lambda i, h: pallas_vertical_swap(h, collective_id=3), z[0, 0])[None, None, :, :],
            mesh=mesh_2d,
            in_specs=P("role", "col", None, None),
            out_specs=P("role", "col", None, None),
            check_vma=False,
        )(a)

    @jax.jit
    def only_matmul(a, wt):
        return jax.shard_map(
            lambda z, w0: jax.lax.fori_loop(0, 48, lambda i, h: jnp.dot(h, w0, preferred_element_type=jnp.bfloat16), z[0, 0])[None, None, :, :],
            mesh=mesh_2d,
            in_specs=(P("role", "col", None, None), P(None, None)),
            out_specs=P("role", "col", None, None),
            check_vma=False,
        )(a, wt)

    @jax.jit
    def fused_rdma_matmul(a, wt):
        def _body(z, w0):
            def _step(i, carry):
                s, c = carry
                return pallas_fused_rdma_matmul(s, c, w0, collective_id=6)
            s_out, c_out = jax.lax.fori_loop(0, 48, _step, (z[0, 0], z[0, 0]))
            return (s_out + c_out)[None, None, :, :]
        return jax.shard_map(
            _body,
            mesh=mesh_2d,
            in_specs=(P("role", "col", None, None), P(None, None)),
            out_specs=P("role", "col", None, None),
            check_vma=False,
        )(a, wt)

    t_r, _ = bench("Pallas 1-hop RDMA only (48L)", only_rdma, (x2d,))
    t_m, _ = bench("Local matmul only (48L)", only_matmul, (x2d, w))
    t_b, _ = bench("Pallas FUSED RDMA + matmul (48L)", fused_rdma_matmul, (x2d, w))
    print(f"  -> Sum={t_r + t_m:.3f} ms vs Fused={t_b:.3f} ms (overlap hid {(t_r + t_m - t_b) / min(t_r, t_m) * 100.0:.1f}% of RDMA!)")

    # Stage C: Full 8-chip Ring All-Gather fused with matmul on row_snake
    print("\n=== Stage C: Full 8-chip Pallas Fused Ring AG + matmul (row_snake, T_local=64, H=2048) ===")
    x1d = jax.device_put(
        jnp.arange(8 * t_local * hidden, dtype=jnp.bfloat16).reshape(8 * t_local, hidden) * jnp.bfloat16(1e-4),
        NamedSharding(mesh_1d, P("dp", None)),
    )
    w1d = jax.device_put(
        jnp.ones((hidden, hidden), dtype=jnp.bfloat16) * jnp.bfloat16(0.01),
        NamedSharding(mesh_1d, P(None, None)),
    )

    @jax.jit
    def check_ring_ag(a, wt):
        return jax.shard_map(
            lambda z, w0: pallas_fused_ring_ag_matmul(z, z, w0, collective_id=8),
            mesh=mesh_1d,
            in_specs=(P("dp", None), P(None, None)),
            out_specs=(P(None, None), P("dp", None)),
            check_vma=False,
        )(a, wt)

    @jax.jit
    def ref_ring_ag(a, wt):
        return jax.shard_map(
            lambda z, w0: (jax.lax.all_gather(z, "dp", axis=0, tiled=True), jnp.dot(z, w0, preferred_element_type=jnp.float32).astype(jnp.bfloat16)),
            mesh=mesh_1d,
            in_specs=(P("dp", None), P(None, None)),
            out_specs=(P(None, None), P("dp", None)),
            check_vma=False,
        )(a, wt)

    ag_got, mm_got = check_ring_ag(x1d, w1d)
    ag_ref, mm_ref = ref_ring_ag(x1d, w1d)
    ag_diff = float(jnp.max(jnp.abs(ag_got.astype(jnp.float32) - ag_ref.astype(jnp.float32))))
    mm_diff = float(jnp.max(jnp.abs(mm_got.astype(jnp.float32) - mm_ref.astype(jnp.float32))))
    print(f"VERIFY fused_ring_ag_matmul: ag_diff={ag_diff:.6f}, mm_diff={mm_diff:.6f}")
    assert ag_diff == 0.0, f"AG mismatch: {ag_diff}"

    @jax.jit
    def xla_ag_plus_matmul_48l(a, wt):
        def _body(z, w0):
            def _step(i, carry):
                s, c = carry
                g = jax.lax.all_gather(s, "dp", axis=0, tiled=True)
                m = jnp.dot(c, w0, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
                return g[:t_local], m
            s_out, c_out = jax.lax.fori_loop(0, 48, _step, (z, z))
            return s_out + c_out
        return jax.shard_map(
            _body, mesh=mesh_1d, in_specs=(P("dp", None), P(None, None)), out_specs=P("dp", None)
        )(a, wt)

    @jax.jit
    def xla_ag_only_48l(a):
        def _body(z):
            return jax.lax.fori_loop(0, 48, lambda i, s: jax.lax.all_gather(s, "dp", axis=0, tiled=True)[:t_local], z)
        return jax.shard_map(_body, mesh=mesh_1d, in_specs=P("dp", None), out_specs=P("dp", None))(a)

    @jax.jit
    def pallas_ring_ag_matmul_48l(a, wt):
        def _body(z, w0):
            def _step(i, carry):
                s, c = carry
                g, m = pallas_fused_ring_ag_matmul(s, c, w0, collective_id=9)
                return g[:t_local], m
            s_out, c_out = jax.lax.fori_loop(0, 48, _step, (z, z))
            return s_out + c_out
        return jax.shard_map(
            _body, mesh=mesh_1d, in_specs=(P("dp", None), P(None, None)), out_specs=P("dp", None), check_vma=False
        )(a, wt)

    t_ag, _ = bench("XLA 8-chip row_snake AG only (48L)", xla_ag_only_48l, (x1d,))
    t_xm, _ = bench("XLA row_snake AG + matmul (48L)", xla_ag_plus_matmul_48l, (x1d, w1d))
    t_pf, _ = bench("Pallas FUSED 1-way Ring AG + matmul (48L)", pallas_ring_ag_matmul_48l, (x1d, w1d))

    @jax.jit
    def check_bidir_ring_ag(a, wt):
        return jax.shard_map(
            lambda z, w0: pallas_fused_bidir_ring_ag_matmul(z, z, w0, collective_id=10),
            mesh=mesh_1d,
            in_specs=(P("dp", None), P(None, None)),
            out_specs=(P(None, None), P("dp", None)),
            check_vma=False,
        )(a, wt)

    @jax.jit
    def pallas_bidir_ring_ag_matmul_48l(a, wt):
        def _body(z, w0):
            def _step(i, carry):
                s, c = carry
                g, m = pallas_fused_bidir_ring_ag_matmul(s, c, w0, collective_id=11)
                return g[:t_local], m
            s_out, c_out = jax.lax.fori_loop(0, 48, _step, (z, z))
            return s_out + c_out
        return jax.shard_map(
            _body, mesh=mesh_1d, in_specs=(P("dp", None), P(None, None)), out_specs=P("dp", None), check_vma=False
        )(a, wt)

    bag_got, bmm_got = check_bidir_ring_ag(x1d, w1d)
    bag_diff = float(jnp.max(jnp.abs(bag_got.astype(jnp.float32) - ag_ref.astype(jnp.float32))))
    bmm_diff = float(jnp.max(jnp.abs(bmm_got.astype(jnp.float32) - mm_ref.astype(jnp.float32))))
    print(f"VERIFY fused_BIDIR_ring_ag_matmul: ag_diff={bag_diff:.6f}, mm_diff={bmm_diff:.6f}")
    assert bag_diff == 0.0, f"Bidir AG mismatch: {bag_diff}"

    t_bf, _ = bench("Pallas FUSED 2-way Ring AG + matmul (48L)", pallas_bidir_ring_ag_matmul_48l, (x1d, w1d))
    print(f"  -> 1-way Pallas vs XLA: {(t_xm - t_pf) / t_xm * 100.0:+.1f}%  |  2-way Pallas vs XLA: {(t_xm - t_bf) / t_xm * 100.0:+.1f}%!")


if __name__ == "__main__":
    main()
