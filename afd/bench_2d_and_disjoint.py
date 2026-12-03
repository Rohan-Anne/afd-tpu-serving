import time
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from sglang_afd_layer import order_devices_2x4_for_afd


def bench_fn(fn, args, warmup=5, iters=30):
    for _ in range(warmup):
        out = fn(*args)
        jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
        jax.block_until_ready(out)
    return (time.perf_counter() - t0) * 1000.0 / iters


def run_collective_bench(devs, t_local: int, d: int = 2048, n_layers: int = 48):
    print(f"\n=== Collective bench: t_local={t_local} (total_attn_tok={4*t_local}), d={d}, layers={n_layers} ===")

    for layout in ("row", "row_snake"):
        ordered = order_devices_2x4_for_afd(devs, 4, layout=layout)
        mesh = Mesh(np.array(ordered), ("expert",))

        def step_1d(h_loc):
            def body(i, h):
                rank = lax.axis_index("expert")
                is_attn = rank < 4
                all_h = lax.all_gather(h, "expert", tiled=False)
                h_real = all_h[:4].reshape(4 * t_local, d)
                pad = jnp.zeros((4 * t_local, d), dtype=h.dtype)
                partial = lax.cond(
                    is_attn,
                    lambda _: jnp.zeros((8 * t_local, d), dtype=h.dtype),
                    lambda _: jnp.concatenate([h_real * jnp.bfloat16(0.25), pad], axis=0),
                    operand=None,
                )
                return lax.psum_scatter(partial, "expert", scatter_dimension=0, tiled=True)

            return lax.fori_loop(0, n_layers, body, h_loc)

        fn = jax.jit(shard_map(step_1d, mesh=mesh, in_specs=P("expert", None), out_specs=P("expert", None), check_vma=False))
        x = jax.device_put(jnp.ones((8 * t_local, d), dtype=jnp.bfloat16), NamedSharding(mesh, P("expert", None)))
        ms = bench_fn(fn, (x,))
        print(f"  1D 8-chip AG+RS ({layout:9s}): {ms:7.3f} ms / {n_layers} layers ({ms/n_layers*1000:6.1f} us/layer)")

    ordered_row = order_devices_2x4_for_afd(devs, 4, layout="row")
    mesh_2d = Mesh(np.array(ordered_row).reshape(2, 4), ("role", "col"))

    def step_2d(h_loc):
        def body(i, h):
            role = lax.axis_index("role")
            # Vertical 1-hop shift: role 0 (Attn) -> role 1 (Exp)
            h_down = lax.ppermute(h, "role", [(0, 1), (1, 0)])
            # 4-chip horizontal All-Gather on col axis (zero padding eliminated!)
            h_4 = lax.all_gather(h_down, "col", tiled=True)
            # 4-chip horizontal Reduce-Scatter on col axis (zero padding eliminated!)
            partial_4 = lax.cond(
                role == 1,
                lambda _: h_4 * jnp.bfloat16(0.25),
                lambda _: jnp.zeros_like(h_4),
                operand=None,
            )
            h_rs = lax.psum_scatter(partial_4, "col", scatter_dimension=0, tiled=True)
            # Vertical 1-hop shift back: role 1 (Exp) -> role 0 (Attn)
            return lax.ppermute(h_rs, "role", [(1, 0), (0, 1)])

        return lax.fori_loop(0, n_layers, body, h_loc)

    fn_2d = jax.jit(
        shard_map(
            step_2d,
            mesh=mesh_2d,
            in_specs=P(("role", "col"), None),
            out_specs=P(("role", "col"), None),
            check_vma=False,
        )
    )
    x_2d = jax.device_put(
        jnp.ones((8 * t_local, d), dtype=jnp.bfloat16),
        NamedSharding(mesh_2d, P(("role", "col"), None)),
    )
    ms_2d = bench_fn(fn_2d, (x_2d,))
    print(f"  2D (role=2,col=4) pperm+4AG+4RS: {ms_2d:7.3f} ms / {n_layers} layers ({ms_2d/n_layers*1000:6.1f} us/layer)")


def run_disjoint_mesh_bench(devs, t_local: int, d: int = 2048, n_layers: int = 48):
    print(f"\n=== Disjoint 4-chip mesh device_put bench: t_local={t_local}, d={d}, layers={n_layers} ===")
    ordered = order_devices_2x4_for_afd(devs, 4, layout="row")
    attn_mesh = Mesh(np.array(ordered[:4]), ("a",))
    exp_mesh = Mesh(np.array(ordered[4:]), ("e",))
    sh_a = NamedSharding(attn_mesh, P("a", None))
    sh_e = NamedSharding(exp_mesh, P("e", None))

    @jax.jit
    def attn_noop(x):
        return x + jnp.bfloat16(0.001)

    @jax.jit
    def exp_noop(x):
        return x * jnp.bfloat16(0.999)

    x_a = jax.device_put(jnp.ones((4 * t_local, d), dtype=jnp.bfloat16), sh_a)

    def run_step(x):
        for _ in range(n_layers):
            x = attn_noop(x)
            x_e = jax.device_put(x, sh_e)
            x_e = exp_noop(x_e)
            x = jax.device_put(x_e, sh_a)
        return x

    ms = bench_fn(run_step, (x_a,), warmup=3, iters=10)
    print(f"  Disjoint 4A<->4E device_put x {2*n_layers}: {ms:7.3f} ms / {n_layers} layers ({ms/(2*n_layers)*1000:6.1f} us/transfer)")


if __name__ == "__main__":
    devs = jax.devices()
    print(f"Devices ({len(devs)}): {[(d.id, getattr(d, 'coords', None)) for d in devs]}")
    for t_loc in (8, 32, 128, 1024):
        run_collective_bench(devs, t_loc)
    for t_loc in (32, 1024):
        run_disjoint_mesh_bench(devs, t_loc)
