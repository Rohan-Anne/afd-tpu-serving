import argparse
import json
import statistics
import time

import numpy as np


def order_devices_2x4_for_afd(devices, n_attn: int, layout: str = "row"):
    if layout == "naive":
        return list(devices)
    coords = [getattr(d, "coords", None) for d in devices]
    if len(devices) not in (8, 16) or any(c is None or len(c) < 2 for c in coords):
        return list(devices)

    xs = sorted({c[0] for c in coords})
    ys = sorted({c[1] for c in coords})
    if len(devices) == 16 and len(xs) == 4 and len(ys) == 4:
        def key16(d):
            return (xs.index(d.coords[0]), ys.index(d.coords[1]))

        rows = []
        for r in range(4):
            row_devs = sorted([d for d in devices if key16(d)[0] == r], key=lambda d: key16(d)[1])
            if layout == "row_snake" and r % 2 == 1:
                row_devs = list(reversed(row_devs))
            rows.extend(row_devs)
        return rows
    if len(devices) != 8 or not ((len(xs) == 2 and len(ys) == 4) or (len(xs) == 4 and len(ys) == 2)):
        return list(devices)

    short_axis = 0 if len(xs) == 2 else 1
    long_axis = 1 - short_axis
    short_vals = xs if short_axis == 0 else ys
    long_vals = ys if short_axis == 0 else xs

    def key(d):
        c = d.coords
        return (short_vals.index(c[short_axis]), long_vals.index(c[long_axis]))

    ordered = sorted(devices, key=key)
    if n_attn == 4 and layout == "checkerboard":
        attn = [d for d in ordered if (key(d)[0] + key(d)[1]) % 2 == 0]
        exp = [d for d in ordered if (key(d)[0] + key(d)[1]) % 2 == 1]
        return attn + exp
    if n_attn == 4 and layout == "row_snake":
        attn = [d for d in ordered if key(d)[0] == 0]
        exp = list(reversed([d for d in ordered if key(d)[0] == 1]))
        return attn + exp
    if n_attn == 4:
        attn = [d for d in ordered if key(d)[0] == 0]
        exp = [d for d in ordered if key(d)[0] == 1]
        return attn + exp
    if n_attn == 2 and layout == "diag2":
        diag = {(0, 1), (1, 2)}
        attn = [d for d in ordered if key(d) in diag]
        exp = [d for d in ordered if key(d) not in diag]
        return attn + exp
    if n_attn == 2:
        center_col = 1
        attn = [d for d in ordered if key(d)[1] == center_col]
        exp = sorted([d for d in ordered if key(d)[1] != center_col], key=lambda d: (key(d)[1], key(d)[0]))
        return attn + exp
    if n_attn == 6 and layout == "col":
        exp_pos = {(0, 1), (1, 1)}
        attn = sorted([d for d in ordered if key(d) not in exp_pos], key=lambda d: (key(d)[1], key(d)[0]))
        exp = [d for d in ordered if key(d) in exp_pos]
        return attn + exp
    if n_attn == 6:
        exp_pos = {(0, 1), (1, 2)}
        attn = [d for d in ordered if key(d) not in exp_pos]
        exp = [d for d in ordered if key(d) in exp_pos]
        return attn + exp
    return ordered


def make_afd_step(mesh, n_attn: int, n_ffn: int, dispatch_fp8: bool = False):
    import jax
    import jax.numpy as jnp
    from jax import lax, shard_map
    from jax.sharding import PartitionSpec as P

    n_total = n_attn + n_ffn

    def vary(x):
        return lax.pcast(x, ("x",), to="varying")

    def per_chip(h, w_gate_up, w_down):
        h = h[0]
        w_gate_up = w_gate_up[0]
        w_down = w_down[0]
        b, d = h.shape
        rank = lax.axis_index("x")
        is_attn = rank < n_attn
        dst_ffn = (jnp.arange(n_total) >= n_attn).astype(h.dtype)

        def build_dispatch(x):
            packed = (x[None, :, :] * dst_ffn[:, None, None]).reshape(n_total * b, d)
            if dispatch_fp8:
                scale = jnp.maximum(jnp.max(jnp.abs(packed)) / 240.0, jnp.array(1e-6, dtype=jnp.float32))
                q = (packed.astype(jnp.float32) / scale).astype(jnp.float8_e4m3fn)
                return q, scale
            return packed, vary(jnp.array(1.0, dtype=jnp.float32))

        def build_empty(_):
            if dispatch_fp8:
                return vary(jnp.zeros((n_total * b, d), dtype=jnp.float8_e4m3fn)), vary(jnp.array(1.0, dtype=jnp.float32))
            return vary(jnp.zeros((n_total * b, d), dtype=h.dtype)), vary(jnp.array(1.0, dtype=jnp.float32))

        send, send_scale = lax.cond(is_attn, build_dispatch, build_empty, h)
        recv = lax.all_to_all(send, "x", 0, 0, tiled=True)
        recv_scales = lax.all_gather(send_scale, "x", tiled=False)

        def run_experts(args):
            r, scales = args
            r_3d = r.reshape(n_total, b, d)
            real_tokens = r_3d[:n_attn]
            if dispatch_fp8:
                real_scales = scales[:n_attn, None, None].astype(h.dtype)
                real_tokens = real_tokens.astype(h.dtype) * real_scales
            flat = real_tokens.reshape(n_attn * b, d)
            mid = jax.nn.silu(flat @ w_gate_up)
            out_real = (mid @ w_down).reshape(n_attn, b, d)
            pad = jnp.zeros((n_ffn, b, d), dtype=h.dtype)
            return jnp.concatenate([out_real, pad], axis=0).reshape(n_total * b, d)

        def skip_experts(args):
            return vary(jnp.zeros((n_total * b, d), dtype=h.dtype))

        y = lax.cond(is_attn, skip_experts, run_experts, (recv, recv_scales))
        back = lax.all_to_all(y, "x", 0, 0, tiled=True)

        def combine_attn(args):
            bk, hh = args
            return (bk.reshape(n_total, b, d) * dst_ffn[:, None, None]).sum(axis=0)

        def keep_expert(args):
            _, hh = args
            return hh

        out = lax.cond(is_attn, combine_attn, keep_expert, (back, h))
        return out[None, :, :]

    return jax.jit(
        shard_map(
            per_chip,
            mesh=mesh,
            in_specs=(P("x"), P("x"), P("x")),
            out_specs=P("x"),
        )
    )


def make_pingpong_step(mesh, n_attn: int, n_ffn: int, n_layers: int = 8):
    import jax
    import jax.numpy as jnp
    from jax import lax, shard_map
    from jax.sharding import PartitionSpec as P

    n_total = n_attn + n_ffn

    def vary(x):
        return lax.pcast(x, ("x",), to="varying")

    def attn_op(x, w_attn):
        return x + (x @ w_attn) * 0.05

    def moe_op(x, w1, w2):
        return jax.nn.silu(x @ w1) @ w2

    def exchange_send_attn_recv_exp(h_attn, y_exp, is_attn, b, d):
        dst_ffn = (jnp.arange(n_total) >= n_attn).astype(h_attn.dtype)
        def pack_a(_):
            return (h_attn[None, :, :] * dst_ffn[:, None, None]).reshape(n_total * b, d)
        def pack_e(_):
            return y_exp
        send = lax.cond(is_attn, pack_a, pack_e, operand=None)
        recv = lax.all_to_all(send, "x", 0, 0, tiled=True)
        out_a = lax.cond(
            is_attn,
            lambda r: (r.reshape(n_total, b, d) * dst_ffn[:, None, None]).sum(axis=0),
            lambda r: vary(jnp.zeros((b, d), dtype=h_attn.dtype)),
            recv,
        )
        out_e = lax.cond(
            is_attn,
            lambda r: vary(jnp.zeros((n_attn, b, d), dtype=h_attn.dtype)),
            lambda r: r.reshape(n_total, b, d)[:n_attn],
            recv,
        )
        return out_a, out_e

    def per_chip_seq(h0, h1, w_attn, w1, w2):
        h0, h1, w_attn, w1, w2 = h0[0], h1[0], w_attn[0], w1[0], w2[0]
        b, d = h0.shape
        rank = lax.axis_index("x")
        is_attn = rank < n_attn
        zero_exp = vary(jnp.zeros((n_total * b, d), dtype=h0.dtype))
        zero_attn = vary(jnp.zeros((b, d), dtype=h0.dtype))
        for _ in range(n_layers):
            a0 = lax.cond(is_attn, lambda x: attn_op(x, w_attn), lambda x: x, h0)
            a1 = lax.cond(is_attn, lambda x: attn_op(x, w_attn), lambda x: x, h1)
            _, e0 = exchange_send_attn_recv_exp(a0, zero_exp, is_attn, b, d)
            _, e1 = exchange_send_attn_recv_exp(a1, zero_exp, is_attn, b, d)
            m0 = lax.cond(
                is_attn,
                lambda _: zero_exp,
                lambda e: jnp.concatenate([moe_op(e.reshape(n_attn * b, d), w1, w2).reshape(n_attn, b, d), jnp.zeros((n_ffn, b, d), dtype=h0.dtype)], axis=0).reshape(n_total * b, d),
                e0,
            )
            m1 = lax.cond(
                is_attn,
                lambda _: zero_exp,
                lambda e: jnp.concatenate([moe_op(e.reshape(n_attn * b, d), w1, w2).reshape(n_attn, b, d), jnp.zeros((n_ffn, b, d), dtype=h0.dtype)], axis=0).reshape(n_total * b, d),
                e1,
            )
            r0, _ = exchange_send_attn_recv_exp(zero_attn, m0, is_attn, b, d)
            r1, _ = exchange_send_attn_recv_exp(zero_attn, m1, is_attn, b, d)
            h0 = lax.cond(is_attn, lambda p: p[0] + p[1], lambda p: p[0], (a0, r0))
            h1 = lax.cond(is_attn, lambda p: p[0] + p[1], lambda p: p[0], (a1, r1))
        return h0[None], h1[None]

    def per_chip_pp(h0, h1, w_attn, w1, w2):
        h0, h1, w_attn, w1, w2 = h0[0], h1[0], w_attn[0], w1[0], w2[0]
        b, d = h0.shape
        rank = lax.axis_index("x")
        is_attn = rank < n_attn
        zero_exp = vary(jnp.zeros((n_total * b, d), dtype=h0.dtype))
        zero_attn = vary(jnp.zeros((b, d), dtype=h0.dtype))

        a0 = lax.cond(is_attn, lambda x: attn_op(x, w_attn), lambda x: x, h0)
        _, e_in = exchange_send_attn_recv_exp(a0, zero_exp, is_attn, b, d)
        cur_a0 = a0
        cur_h1 = h1

        for l in range(n_layers):
            def branch_a1(args):
                x_attn, _ = args
                return attn_op(x_attn, w_attn), zero_exp

            def branch_m0(args):
                _, e_tok = args
                out = moe_op(e_tok.reshape(n_attn * b, d), w1, w2).reshape(n_attn, b, d)
                pad = jnp.zeros((n_ffn, b, d), dtype=h0.dtype)
                return zero_attn, jnp.concatenate([out, pad], axis=0).reshape(n_total * b, d)

            a1, m0 = lax.cond(is_attn, branch_a1, branch_m0, (cur_h1, e_in))
            r0, e_in = exchange_send_attn_recv_exp(a1, m0, is_attn, b, d)
            h0_next = lax.cond(is_attn, lambda p: p[0] + p[1], lambda p: p[0], (cur_a0, r0))

            if l < n_layers - 1:
                def branch_a0_next(args):
                    x_attn, _ = args
                    return attn_op(x_attn, w_attn), zero_exp

                def branch_m1(args):
                    _, e_tok = args
                    out = moe_op(e_tok.reshape(n_attn * b, d), w1, w2).reshape(n_attn, b, d)
                    pad = jnp.zeros((n_ffn, b, d), dtype=h0.dtype)
                    return zero_attn, jnp.concatenate([out, pad], axis=0).reshape(n_total * b, d)

                cur_a0, m1 = lax.cond(is_attn, branch_a0_next, branch_m1, (h0_next, e_in))
                r1, e_in = exchange_send_attn_recv_exp(cur_a0, m1, is_attn, b, d)
                cur_h1 = lax.cond(is_attn, lambda p: p[0] + p[1], lambda p: p[0], (a1, r1))
            else:
                m1 = lax.cond(
                    is_attn,
                    lambda _: zero_exp,
                    lambda e: jnp.concatenate([moe_op(e.reshape(n_attn * b, d), w1, w2).reshape(n_attn, b, d), jnp.zeros((n_ffn, b, d), dtype=h0.dtype)], axis=0).reshape(n_total * b, d),
                    e_in,
                )
                r1, _ = exchange_send_attn_recv_exp(zero_attn, m1, is_attn, b, d)
                cur_h1 = lax.cond(is_attn, lambda p: p[0] + p[1], lambda p: p[0], (a1, r1))
                cur_a0 = h0_next

        return cur_a0[None], cur_h1[None]

    specs = (P("x"), P("x"), P("x"), P("x"), P("x"))
    fn_seq = jax.jit(shard_map(per_chip_seq, mesh=mesh, in_specs=specs, out_specs=(P("x"), P("x"))))
    fn_pp = jax.jit(shard_map(per_chip_pp, mesh=mesh, in_specs=specs, out_specs=(P("x"), P("x"))))
    return fn_seq, fn_pp


def run_self_test():
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="4,2")
    ap.add_argument("--tokens", default="16,128")
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--inter", type=int, default=768)
    ap.add_argument("--fp8-dispatch", action="store_true")
    ap.add_argument("--pingpong", action="store_true")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    raw_devices = jax.devices()
    n = len(raw_devices)
    dtype = jnp.bfloat16 if raw_devices[0].platform == "tpu" else jnp.float32
    rng = np.random.default_rng(42)

    if args.pingpong:
        for n_attn in [int(s) for s in args.splits.split(",")]:
            n_ffn = n - n_attn
            ordered = order_devices_2x4_for_afd(raw_devices, n_attn)
            mesh = Mesh(np.array(ordered), ("x",))
            sh = NamedSharding(mesh, P("x"))
            fn_seq, fn_pp = make_pingpong_step(mesh, n_attn, n_ffn, n_layers=args.layers)
            wa_np = rng.standard_normal((n, args.hidden, args.hidden), dtype=np.float32) / np.sqrt(args.hidden)
            w1_np = rng.standard_normal((n, args.hidden, args.inter), dtype=np.float32) / np.sqrt(args.hidden)
            w2_np = rng.standard_normal((n, args.inter, args.hidden), dtype=np.float32) / np.sqrt(args.inter)
            wa = jax.device_put(jnp.asarray(wa_np, dtype), sh)
            w1 = jax.device_put(jnp.asarray(w1_np, dtype), sh)
            w2 = jax.device_put(jnp.asarray(w2_np, dtype), sh)
            for b in [int(t) for t in args.tokens.split(",")]:
                h0 = jax.device_put(jnp.asarray(rng.standard_normal((n, b, args.hidden)), dtype), sh)
                h1 = jax.device_put(jnp.asarray(rng.standard_normal((n, b, args.hidden)), dtype), sh)
                s0, s1 = fn_seq(h0, h1, wa, w1, w2)
                p0, p1 = fn_pp(h0, h1, wa, w1, w2)
                err0 = float(np.abs(np.asarray(s0[:n_attn], np.float32) - np.asarray(p0[:n_attn], np.float32)).max())
                err1 = float(np.abs(np.asarray(s1[:n_attn], np.float32) - np.asarray(p1[:n_attn], np.float32)).max())
                for _ in range(3):
                    fn_seq(h0, h1, wa, w1, w2)[0].block_until_ready()
                    fn_pp(h0, h1, wa, w1, w2)[0].block_until_ready()
                t_seq, t_pp = [], []
                for _ in range(15):
                    t0 = time.perf_counter()
                    fn_seq(h0, h1, wa, w1, w2)[0].block_until_ready()
                    t_seq.append((time.perf_counter() - t0) * 1e6 / args.layers)
                    t0 = time.perf_counter()
                    fn_pp(h0, h1, wa, w1, w2)[0].block_until_ready()
                    t_pp.append((time.perf_counter() - t0) * 1e6 / args.layers)
                row = {
                    "split": f"{n_attn}:{n_ffn}",
                    "tokens_per_microbatch": b,
                    "layers": args.layers,
                    "max_abs_diff": max(err0, err1),
                    "seq_us_per_layer": statistics.median(t_seq),
                    "pp_us_per_layer": statistics.median(t_pp),
                    "speedup": statistics.median(t_seq) / statistics.median(t_pp),
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
        return

    rows = []
    for n_attn in [int(s) for s in args.splits.split(",")]:
        n_ffn = n - n_attn
        ordered = order_devices_2x4_for_afd(raw_devices, n_attn)
        mesh = Mesh(np.array(ordered), ("x",))
        sh = NamedSharding(mesh, P("x"))
        step_fn = make_afd_step(mesh, n_attn, n_ffn, dispatch_fp8=args.fp8_dispatch)

        w1_np = rng.standard_normal((n, args.hidden, args.inter), dtype=np.float32) / np.sqrt(args.hidden)
        w2_np = rng.standard_normal((n, args.inter, args.hidden), dtype=np.float32) / np.sqrt(args.inter)
        w1_np[:n_attn] = 0
        w2_np[:n_attn] = 0
        w1 = jax.device_put(jnp.asarray(w1_np, dtype), sh)
        w2 = jax.device_put(jnp.asarray(w2_np, dtype), sh)

        for b in [int(t) for t in args.tokens.split(",")]:
            h_np = rng.standard_normal((n, b, args.hidden), dtype=np.float32)
            h_np[n_attn:] = 0
            h = jax.device_put(jnp.asarray(h_np, dtype), sh)

            ref = []
            for a in range(n_attn):
                acc = np.zeros((b, args.hidden), dtype=np.float32)
                for e in range(n_attn, n):
                    x = h_np[a] @ w1_np[e]
                    acc += (x / (1.0 + np.exp(-x))) @ w2_np[e]
                ref.append(acc)
            ref = np.stack(ref)

            out = np.asarray(step_fn(h, w1, w2), dtype=np.float32)[:n_attn]
            rel_err = float(np.abs(out - ref).max() / max(np.abs(ref).max(), 1e-9))

            for _ in range(3):
                step_fn(h, w1, w2).block_until_ready()
            samples = []
            for _ in range(15):
                t0 = time.perf_counter()
                step_fn(h, w1, w2).block_until_ready()
                samples.append((time.perf_counter() - t0) * 1e6)

            row = {
                "split": f"{n_attn}:{n_ffn}",
                "tokens_per_attn": b,
                "fp8_dispatch": args.fp8_dispatch,
                "rel_err": rel_err,
                "median_us": statistics.median(samples),
                "coords_order": [getattr(d, "coords", None) for d in ordered],
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    run_self_test()
