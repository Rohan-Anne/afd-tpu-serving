import time
import numpy as np
import jax
import jax.numpy as jnp


def permute_v010(topk_ids, num_experts):
    flat = topk_ids.reshape(-1)
    sorted_idx = jnp.argsort(flat, stable=True)
    group_sizes = jnp.bincount(flat, length=num_experts)
    return sorted_idx, group_sizes


def unpermute_v010(intermediate, sorted_idx, topk_weights):
    t, top_k = topk_weights.shape
    inv = jnp.empty_like(sorted_idx).at[sorted_idx].set(jnp.arange(sorted_idx.size, dtype=sorted_idx.dtype))
    gathered = jnp.take(intermediate, inv, axis=0).reshape(t, top_k, -1).astype(jnp.float32)
    return jnp.einsum("tkh,tk->th", gathered, topk_weights.astype(jnp.float32)).astype(intermediate.dtype)


def unpermute_unrolled(intermediate, sorted_idx, topk_weights):
    t, top_k = topk_weights.shape
    inv = jnp.empty_like(sorted_idx).at[sorted_idx].set(jnp.arange(sorted_idx.size, dtype=sorted_idx.dtype))
    inv_2d = inv.reshape(t, top_k)
    acc = jnp.zeros((t, intermediate.shape[-1]), dtype=jnp.float32)
    for k in range(top_k):
        acc = acc + jnp.take(intermediate, inv_2d[:, k], axis=0).astype(jnp.float32) * topk_weights[:, k:k + 1].astype(jnp.float32)
    return acc.astype(intermediate.dtype)


def unpermute_local_compact_gather(inputs, topk_ids, topk_weights, expert_offset, n_local_experts, cap):
    # Simulates full local-only permute + dummy local expert scale + compact unpermute
    t, top_k = topk_ids.shape
    h = inputs.shape[-1]
    flat_ids = topk_ids.reshape(-1)
    local_mask = (flat_ids >= expert_offset) & (flat_ids < expert_offset + n_local_experts)
    sort_key = jnp.where(local_mask, flat_ids - expert_offset, n_local_experts)
    order = jnp.argsort(sort_key, stable=True)

    compact_idx = order[:cap]
    compact_tok = compact_idx // top_k
    compact_in = inputs[compact_tok]
    # Simulate local expert compute output (elementwise scale so exact match is verifiable)
    compact_out = compact_in * jnp.bfloat16(1.5)

    # Zero pad sentinel row at index cap so remote entries read zero cleanly
    padded_out = jnp.concatenate([compact_out, jnp.zeros((1, h), dtype=compact_out.dtype)], axis=0)
    inv_full = jnp.full((t * top_k,), cap, dtype=jnp.int32)
    valid_slots = jnp.arange(cap, dtype=jnp.int32) < jnp.sum(local_mask)
    slot_vals = jnp.where(valid_slots, jnp.arange(cap, dtype=jnp.int32), cap)
    inv_full = inv_full.at[compact_idx].set(slot_vals)
    inv_2d = inv_full.reshape(t, top_k)

    acc = jnp.zeros((t, h), dtype=jnp.float32)
    for k in range(top_k):
        acc = acc + jnp.take(padded_out, inv_2d[:, k], axis=0).astype(jnp.float32) * topk_weights[:, k:k + 1].astype(jnp.float32)
    return acc.astype(inputs.dtype)


def unpermute_local_compact_scatter(inputs, topk_ids, topk_weights, expert_offset, n_local_experts, cap):
    t, top_k = topk_ids.shape
    h = inputs.shape[-1]
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1).astype(jnp.float32)
    local_mask = (flat_ids >= expert_offset) & (flat_ids < expert_offset + n_local_experts)
    sort_key = jnp.where(local_mask, flat_ids - expert_offset, n_local_experts)
    order = jnp.argsort(sort_key, stable=True)

    compact_idx = order[:cap]
    compact_tok = compact_idx // top_k
    compact_in = inputs[compact_tok]
    compact_out = compact_in * jnp.bfloat16(1.5)

    valid = (jnp.arange(cap, dtype=jnp.int32) < jnp.sum(local_mask)).astype(jnp.float32)
    weighted = compact_out.astype(jnp.float32) * (flat_w[compact_idx] * valid)[:, None]
    acc = jnp.zeros((t, h), dtype=jnp.float32).at[compact_tok].add(weighted)
    return acc.astype(inputs.dtype)


def baseline_full_e2e(inputs, topk_ids, topk_weights, expert_offset, n_local_experts, num_experts, use_unrolled=False):
    flat_ids = topk_ids.reshape(-1)
    sorted_idx, _ = permute_v010(topk_ids, num_experts)
    tok_idx = sorted_idx // topk_ids.shape[1]
    permuted = inputs[tok_idx]
    sorted_eids = flat_ids[sorted_idx]
    local_mask = (sorted_eids >= expert_offset) & (sorted_eids < expert_offset + n_local_experts)
    intermediate = jnp.where(local_mask[:, None], permuted * jnp.bfloat16(1.5), jnp.bfloat16(0.0))
    if use_unrolled:
        return unpermute_unrolled(intermediate, sorted_idx, topk_weights)
    return unpermute_v010(intermediate, sorted_idx, topk_weights)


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
    print(f"{name:46s}: {ms:7.3f} ms/layer  ({ms * 48.0:7.1f} ms / 48L)")
    return ms, out


def main():
    print(f"JAX {jax.__version__} | device={jax.devices()[0].device_kind}")
    rng = np.random.default_rng(42)
    num_experts = 128
    n_local = 32
    expert_offset = 0
    top_k = 8
    hidden = 2048

    for t in [4096, 16384]:
        print(f"\n=== Prefill T={t}, H={hidden}, top_k={top_k}, local={n_local}/{num_experts} ===")
        inputs = jnp.asarray(rng.standard_normal((t, hidden)).astype(np.float32), dtype=jnp.bfloat16)
        topk_ids = jnp.asarray(rng.integers(0, num_experts, size=(t, top_k), dtype=np.int32))
        w = rng.random((t, top_k), dtype=np.float32)
        topk_weights = jnp.asarray(w / w.sum(axis=-1, keepdims=True), dtype=jnp.bfloat16)
        cap = int(t * top_k / (num_experts // n_local) * 1.25)

        f_base = jax.jit(lambda x, i, w: baseline_full_e2e(x, i, w, expert_offset, n_local, num_experts, False))
        f_unr = jax.jit(lambda x, i, w: baseline_full_e2e(x, i, w, expert_offset, n_local, num_experts, True))
        f_cg = jax.jit(lambda x, i, w: unpermute_local_compact_gather(x, i, w, expert_offset, n_local, cap))
        f_cs = jax.jit(lambda x, i, w: unpermute_local_compact_scatter(x, i, w, expert_offset, n_local, cap))

        m0, o0 = bench("1. v0.1.0rc0 baseline (full T*8 + einsum)", f_base, (inputs, topk_ids, topk_weights))
        m1, o1 = bench("2. Unrolled top_k (upstream 978807b8)", f_unr, (inputs, topk_ids, topk_weights))
        m2, o2 = bench(f"3. Local compact gather (C={cap})", f_cg, (inputs, topk_ids, topk_weights))
        m3, o3 = bench(f"4. Local compact scatter (C={cap})", f_cs, (inputs, topk_ids, topk_weights))

        for label, o in [("unrolled", o1), ("compact_gather", o2), ("compact_scatter", o3)]:
            diff = float(jnp.max(jnp.abs(o.astype(jnp.float32) - o0.astype(jnp.float32))))
            print(f"  VERIFY {label:16s} max_diff={diff:.6f}")

        print(f"  -> Unrolled vs rc0:        {(m0 - m1) / m0 * 100.0:+.1f}% ({m0 / m1:.2f}x)")
        print(f"  -> Compact gather vs rc0:  {(m0 - m2) / m0 * 100.0:+.1f}% ({m0 / m2:.2f}x)")
        print(f"  -> Compact scatter vs rc0: {(m0 - m3) / m0 * 100.0:+.1f}% ({m0 / m3:.2f}x)")


if __name__ == "__main__":
    main()
