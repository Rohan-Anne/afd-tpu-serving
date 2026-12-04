import os

import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from launch_sglang_afd import run_local_expert


def install_pingpong_patch(qwen3_mod, fa_mod, n_attn: int, rdma: bool = False):
    if rdma:
        import rdma_exchange
    orig_model_call = qwen3_mod.QWen3MoeModel.__call__

    def _rms_norm(x, scale, eps):
        x_f32 = x.astype(jnp.float32)
        rms = lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
        return (x_f32 * rms).astype(x.dtype) * scale

    def _run_attn_micro(
        h_in,
        pos_in,
        kv_in,
        seq_in,
        pages_in,
        cu_q_in,
        cu_kv_in,
        dist_in,
        layer,
        w_in_norm,
        w_q,
        w_k,
        w_v,
        w_qn,
        w_kn,
        w_c,
        w_post_norm,
        w_gate,
    ):
        attn = layer.self_attn
        h_norm = _rms_norm(h_in, w_in_norm, layer.input_layernorm.epsilon)
        q = (h_norm @ w_q).reshape(-1, attn.q_head_num, attn.head_dim)
        k = (h_norm @ w_k).reshape(-1, attn.kv_head_num, attn.head_dim)
        v = (h_norm @ w_v).reshape(-1, attn.kv_head_num, attn.head_dim)
        q = _rms_norm(q, w_qn, attn.q_norm.epsilon)
        k = _rms_norm(k, w_kn, attn.k_norm.epsilon)
        q, k = attn.rotary_emb(pos_in, q, k)

        rpa_out, kv_out = fa_mod.ragged_paged_attention_v3(
            q,
            k,
            v,
            kv_in,
            seq_in,
            pages_in,
            cu_q_in,
            cu_kv_in,
            dist_in,
            None,
            None,
            causal=1,
            sm_scale=attn.scaling,
            sliding_window=attn.attn.sliding_window_size,
            soft_cap=attn.attn.logit_cap,
            xai_temperature_len=(
                attn.attn.xai_temperature_len if attn.attn.xai_temperature_len > 0 else None
            ),
            softmax_dtype=attn.attn.softmax_dtype,
            mask_aligned_to_cu_kv=False,
            m_block_sizes=None,
        )
        attn_proj = rpa_out.reshape(h_in.shape[0], -1) @ w_c
        res_post = h_in + attn_proj
        h_post = _rms_norm(res_post, w_post_norm, layer.post_attention_layernorm.epsilon)
        logits = h_post @ w_gate
        k_top = layer.topk.topk
        top_vals, top_ids = lax.top_k(logits.astype(jnp.float32), k_top)
        top_w = jax.nn.softmax(top_vals, axis=-1).astype(h_in.dtype)
        return res_post, h_post, top_w, top_ids.astype(jnp.int32), kv_out

    def afd_pingpong_model_call(self, forward_batch, token_to_kv_pool):
        if not forward_batch.forward_mode.is_decode():
            return orig_model_call(self, forward_batch, token_to_kv_pool)

        mesh = self.layers[0].mesh
        n_total = mesh.shape["data"]
        if n_total not in (8, 16) or mesh.shape["tensor"] != 1 or n_attn >= n_total:
            return orig_model_call(self, forward_batch, token_to_kv_pool)

        if any(not layer.is_moe_layer or layer.use_fused for layer in self.layers):
            return orig_model_call(self, forward_batch, token_to_kv_pool)

        fa_backend = forward_batch.attn_backend
        meta = fa_backend.forward_metadata
        if meta.custom_mask is not None:
            return orig_model_call(self, forward_batch, token_to_kv_pool)

        hidden_states = self.embed_tokens(forward_batch.input_ids)
        b_total = hidden_states.shape[0]
        b_dp = b_total // n_total
        min_b_dp = int(os.environ.get("AFD_PINGPONG_MIN_BDP", "4"))
        if b_dp < max(2, min_b_dp) or b_dp % 2 != 0:
            return orig_model_call(self, forward_batch, token_to_kv_pool)

        half = b_dp // 2
        n_ffn = n_total - n_attn
        n_layers = len(self.layers)
        k_top = self.layers[0].topk.topk
        d = hidden_states.shape[-1]
        dtype = hidden_states.dtype

        p_data = P("data")
        p_data_2d = P("data", None)
        p_kv = P("data", None, "tensor", None, None)
        p_none = P()
        p_qkv = P(None, "tensor")
        p_c = P("tensor", None)
        p_w0 = P("data", None, "tensor")
        p_wo = P("data", "tensor", None)

        def vary(x):
            return lax.pcast(x, ("data",), to="varying")

        # RDMA call sites: prologue dispatch 2, dispatch 0, combine 1, epilogue
        # combine 3, so no two consecutive calls share a barrier semaphore.
        topo = dict(axis="data", n_attn=n_attn, n_total=n_total)

        def pack_and_gather(hp, tw, ti, cid=0):
            packed = jnp.concatenate([hp, tw, ti.astype(dtype)], axis=-1)
            if rdma:
                gathered = rdma_exchange.dispatch(packed, collective_id=cid, **topo)
            else:
                gathered = lax.all_gather(packed, "data", tiled=False)[:n_attn]
            return gathered.reshape(n_attn * half, d + 2 * k_top)

        def combine_to_attn(m_full, cid=1):
            if rdma:
                partial = m_full[: n_attn * half].reshape(n_attn, half, d)
                return rdma_exchange.combine(partial, collective_id=cid, **topo)
            return lax.psum_scatter(m_full, "data", scatter_dimension=0, tiled=True)

        def unpack_gathered(ag):
            h_r = ag[:, :d]
            w_r = ag[:, d : d + k_top]
            ids_r = ag[:, d + k_top :].astype(jnp.int32)
            return h_r, w_r, ids_r

        p_ag = p_data_2d if rdma else p_none

        def split_meta(h_loc, pos_loc, seq_loc, pages_loc, cu_q_loc, cu_kv_loc, dist_loc):
            h0, h1 = h_loc[:half], h_loc[half:]
            pos0, pos1 = pos_loc[:half], pos_loc[half:]
            seq0, seq1 = seq_loc[:half], seq_loc[half:]
            cu_q0 = cu_q_loc[: half + 1]
            cu_q1 = cu_q_loc[half:] - cu_q_loc[half]
            cu_kv0 = cu_kv_loc[: half + 1]
            kv_off = cu_kv_loc[half]
            cu_kv1 = cu_kv_loc[half:] - kv_off
            pages0 = pages_loc
            pages1 = jnp.roll(pages_loc, -kv_off, axis=0)
            dist0 = jnp.minimum(dist_loc, half)
            dist1 = jnp.maximum(dist_loc - half, 0)
            return h0, h1, pos0, pos1, seq0, seq1, pages0, pages1, cu_q0, cu_q1, cu_kv0, cu_kv1, dist0, dist1

        h0, h1, pos0, pos1, seq0, seq1, pages0, pages1, cu_q0, cu_q1, cu_kv0, cu_kv1, dist0, dist1 = shard_map(
            split_meta,
            mesh=mesh,
            in_specs=(p_data_2d, p_data, p_data, p_data, p_data, p_data, p_data),
            out_specs=(
                p_data_2d, p_data_2d,
                p_data, p_data,
                p_data, p_data,
                p_data, p_data,
                p_data, p_data,
                p_data, p_data,
                p_data, p_data,
            ),
            check_vma=False,
        )(
            jax.sharding.reshard(hidden_states, NamedSharding(mesh, p_data_2d)),
            jax.sharding.reshard(forward_batch.positions, NamedSharding(mesh, p_data)),
            meta.seq_lens,
            meta.page_indices,
            meta.cu_q_lens,
            meta.cu_kv_lens,
            meta.distribution,
        )

        def layer_attn_weights(layer):
            return (
                layer.input_layernorm.scale.value,
                layer.self_attn.q_proj.weight.value,
                layer.self_attn.k_proj.weight.value,
                layer.self_attn.v_proj.weight.value,
                layer.self_attn.q_norm.scale.value,
                layer.self_attn.k_norm.scale.value,
                layer.self_attn.c_proj.weight.value,
                layer.post_attention_layernorm.scale.value,
                layer.moe_gate.kernel.value,
            )

        def layer_moe_weights(layer):
            mlp = layer.mlp
            w0 = jax.sharding.reshard(mlp.wi_0.value, NamedSharding(mesh, p_w0))
            w1 = jax.sharding.reshard(mlp.wi_1.value, NamedSharding(mesh, p_w0))
            wo = jax.sharding.reshard(mlp.wo.value, NamedSharding(mesh, p_wo))
            with jax.sharding.use_abstract_mesh(mlp.updated_mesh):
                s0 = mlp._normalize_scale_for_gmm(
                    mlp.wi_0_scale.value if mlp.wi_0_scale is not None else None, mlp.wi_0.value, scale_name="wi_0_scale"
                )
                s1 = mlp._normalize_scale_for_gmm(
                    mlp.wi_1_scale.value if mlp.wi_1_scale is not None else None, mlp.wi_1.value, scale_name="wi_1_scale"
                )
                so = mlp._normalize_scale_for_gmm(
                    mlp.wo_scale.value if mlp.wo_scale is not None else None, mlp.wo.value, scale_name="wo_scale"
                )
            s0 = jax.sharding.reshard(s0, NamedSharding(mesh, P("data", None, None, "tensor"))) if s0 is not None else None
            s1 = jax.sharding.reshard(s1, NamedSharding(mesh, P("data", None, None, "tensor"))) if s1 is not None else None
            so = jax.sharding.reshard(so, NamedSharding(mesh, P("data", None, None, None))) if so is not None else None
            return w0, w1, wo, s0, s1, so

        attn_w_specs = (p_none, p_qkv, p_qkv, p_qkv, p_none, p_none, p_c, p_none, p_none)

        def moe_w_specs(s0, s1, so):
            return (
                p_w0,
                p_w0,
                p_wo,
                P("data", None, None, "tensor") if s0 is not None else p_none,
                P("data", None, None, "tensor") if s1 is not None else p_none,
                P("data", None, None, None) if so is not None else p_none,
            )

        # Prologue: Attention M0 on layer 0 (per-layer shard_map preserves KV buffer donation)
        layer0 = self.layers[0]
        kv0 = token_to_kv_pool.get_fused_kv_buffer(0)

        def prologue_fn(h_in, pos_in, kv_in, seq_in, pg_in, cq_in, ckv_in, ds_in, *aw):
            rank = lax.axis_index("data")
            zero_h = vary(jnp.zeros((half, d), dtype=dtype))
            zero_w = vary(jnp.zeros((half, k_top), dtype=dtype))
            zero_ids = vary(jnp.zeros((half, k_top), dtype=jnp.int32))
            res, hp, tw, ti, kv_mid = lax.cond(
                rank < n_attn,
                lambda kv: _run_attn_micro(h_in, pos_in, kv, seq_in, pg_in, cq_in, ckv_in, ds_in, layer0, *aw),
                lambda kv: (zero_h, zero_h, zero_w, zero_ids, kv),
                operand=kv_in,
            )
            return res, pack_and_gather(hp, tw, ti, cid=2), kv_mid

        cur_res0, cur_ag, cur_kv_mid = shard_map(
            prologue_fn,
            mesh=mesh,
            in_specs=(p_data_2d, p_data, p_kv, p_data, p_data, p_data, p_data, p_data, *attn_w_specs),
            out_specs=(p_data_2d, p_ag, p_kv),
            check_vma=False,
        )(h0, pos0, kv0, seq0, pages0, cu_q0, cu_kv0, dist0, *layer_attn_weights(layer0))

        cur_h1 = h1
        layers_kv_fused = []

        for li in range(n_layers):
            layer = self.layers[li]
            aw = layer_attn_weights(layer)
            w0, w1, wo, s0, s1, so = layer_moe_weights(layer)
            mw_specs = moe_w_specs(s0, s1, so)

            # Half-step A: Attn(li, M1) || MoE(li, M0) -> finishes kv_buf[li] in-place
            def half_a_fn(h1_in, res0_in, ag_in, pos_in, kv_in, seq_in, pg_in, cq_in, ckv_in, ds_in, *weights):
                aw_loc = weights[:9]
                mw_loc = weights[9:]
                rank = lax.axis_index("data")
                is_attn = rank < n_attn
                zero_h = vary(jnp.zeros((half, d), dtype=dtype))
                zero_w = vary(jnp.zeros((half, k_top), dtype=dtype))
                zero_ids = vary(jnp.zeros((half, k_top), dtype=jnp.int32))
                zero_full = vary(jnp.zeros((n_total * half, d), dtype=dtype))

                def branch_a1(kv):
                    r1, hp1, w1_t, id1_t, kv_done = _run_attn_micro(
                        h1_in, pos_in, kv, seq_in, pg_in, cq_in, ckv_in, ds_in, layer, *aw_loc
                    )
                    return r1, hp1, w1_t, id1_t, kv_done, zero_full

                def branch_m0(kv):
                    h_r, w_r, ids_r = unpack_gathered(ag_in)
                    m0 = run_local_expert(layer.mlp, h_r, w_r, ids_r, rank, *mw_loc)
                    pad = jnp.zeros((n_ffn * half, d), dtype=dtype)
                    return zero_h, zero_h, zero_w, zero_ids, kv, jnp.concatenate([m0, pad], axis=0)

                res1, hp1, tw1, ti1, kv_done, m0_full = lax.cond(
                    is_attn, branch_a1, branch_m0, operand=kv_in
                )
                ag_next = pack_and_gather(hp1, tw1, ti1)
                m0_out = combine_to_attn(m0_full)
                h0_next = lax.cond(is_attn, lambda p: p[0] + p[1], lambda p: p[0], (res0_in, m0_out))
                return res1, h0_next, ag_next, kv_done

            res1, h0_next, cur_ag, kv_done = shard_map(
                half_a_fn,
                mesh=mesh,
                in_specs=(
                    p_data_2d, p_data_2d, p_ag, p_data, p_kv, p_data, p_data, p_data, p_data, p_data,
                    *attn_w_specs, *mw_specs,
                ),
                out_specs=(p_data_2d, p_data_2d, p_ag, p_kv),
                check_vma=False,
            )(cur_h1, cur_res0, cur_ag, pos1, cur_kv_mid, seq1, pages1, cu_q1, cu_kv1, dist1, *aw, w0, w1, wo, s0, s1, so)
            layers_kv_fused.append(kv_done)

            if li < n_layers - 1:
                next_layer = self.layers[li + 1]
                next_aw = layer_attn_weights(next_layer)
                next_kv = token_to_kv_pool.get_fused_kv_buffer(li + 1)

                # Half-step B: Attn(li+1, M0) || MoE(li, M1)
                def half_b_fn(h0_in, res1_in, ag_in, pos_in, kv_in, seq_in, pg_in, cq_in, ckv_in, ds_in, *weights):
                    aw_loc = weights[:9]
                    mw_loc = weights[9:]
                    rank = lax.axis_index("data")
                    is_attn = rank < n_attn
                    zero_h = vary(jnp.zeros((half, d), dtype=dtype))
                    zero_w = vary(jnp.zeros((half, k_top), dtype=dtype))
                    zero_ids = vary(jnp.zeros((half, k_top), dtype=jnp.int32))
                    zero_full = vary(jnp.zeros((n_total * half, d), dtype=dtype))

                    def branch_a0(kv):
                        r0, hp0_n, w0_t, id0_t, kv_m = _run_attn_micro(
                            h0_in, pos_in, kv, seq_in, pg_in, cq_in, ckv_in, ds_in, next_layer, *aw_loc
                        )
                        return r0, hp0_n, w0_t, id0_t, kv_m, zero_full

                    def branch_m1(kv):
                        h_r, w_r, ids_r = unpack_gathered(ag_in)
                        m1 = run_local_expert(layer.mlp, h_r, w_r, ids_r, rank, *mw_loc)
                        pad = jnp.zeros((n_ffn * half, d), dtype=dtype)
                        return zero_h, zero_h, zero_w, zero_ids, kv, jnp.concatenate([m1, pad], axis=0)

                    res0_n, hp0_n, tw0_n, ti0_n, kv_m, m1_full = lax.cond(
                        is_attn, branch_a0, branch_m1, operand=kv_in
                    )
                    ag_next = pack_and_gather(hp0_n, tw0_n, ti0_n)
                    m1_out = combine_to_attn(m1_full)
                    h1_next = lax.cond(is_attn, lambda p: p[0] + p[1], lambda p: p[0], (res1_in, m1_out))
                    return res0_n, h1_next, ag_next, kv_m

                cur_res0, cur_h1, cur_ag, cur_kv_mid = shard_map(
                    half_b_fn,
                    mesh=mesh,
                    in_specs=(
                        p_data_2d, p_data_2d, p_ag, p_data, p_kv, p_data, p_data, p_data, p_data, p_data,
                        *attn_w_specs, *mw_specs,
                    ),
                    out_specs=(p_data_2d, p_data_2d, p_ag, p_kv),
                    check_vma=False,
                )(h0_next, res1, cur_ag, pos0, next_kv, seq0, pages0, cu_q0, cu_kv0, dist0, *next_aw, w0, w1, wo, s0, s1, so)
            else:
                # Epilogue: MoE(last, M1)
                def epilogue_fn(h0_in, res1_in, ag_in, *mw_loc):
                    rank = lax.axis_index("data")
                    is_attn = rank < n_attn
                    zero_full = vary(jnp.zeros((n_total * half, d), dtype=dtype))

                    def branch_m1(_):
                        h_r, w_r, ids_r = unpack_gathered(ag_in)
                        m1 = run_local_expert(layer.mlp, h_r, w_r, ids_r, rank, *mw_loc)
                        pad = jnp.zeros((n_ffn * half, d), dtype=dtype)
                        return jnp.concatenate([m1, pad], axis=0)

                    m1_full = lax.cond(is_attn, lambda _: zero_full, branch_m1, operand=None)
                    m1_out = combine_to_attn(m1_full, cid=3)
                    h1_done = lax.cond(is_attn, lambda p: p[0] + p[1], lambda p: p[0], (res1_in, m1_out))
                    return jnp.concatenate([h0_in, h1_done], axis=0)

                out_h = shard_map(
                    epilogue_fn,
                    mesh=mesh,
                    in_specs=(p_data_2d, p_data_2d, p_ag, *mw_specs),
                    out_specs=p_data_2d,
                    check_vma=False,
                )(h0_next, res1, cur_ag, w0, w1, wo, s0, s1, so)

        out_h = self.norm(out_h)
        return out_h, layers_kv_fused, [None] * n_layers

    qwen3_mod.QWen3MoeModel.__call__ = afd_pingpong_model_call
