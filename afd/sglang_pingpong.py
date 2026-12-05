import os

import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import NamedSharding, PartitionSpec as P

from launch_sglang_afd import run_local_expert


def _pallas_bidir_ring_ag_qproj(src_packed, h_norm, w_q, collective_id=0):
    t_local, d_in = h_norm.shape
    n_out = w_q.shape[1]
    n_dev = 8
    n_steps = 4
    bn = n_out // n_steps

    def _kernel(
        src_ref, comp_ref, w_ref, ag_ref, out_ref,
        cw_send_sem, cw_recv_sem, ccw_send_sem, ccw_recv_sem, local_sem,
    ):
        step = pl.program_id(0)
        rank = lax.axis_index("data")
        right = ((rank + 1) % n_dev, 0)
        left = ((rank - 1) % n_dev, 0)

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
        ).astype(h_norm.dtype)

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
            pl.BlockSpec((t_local, d_in), lambda s: (0, 0)),
            pl.BlockSpec((d_in, bn), lambda s: (0, s)),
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
    return pl.pallas_call(
        _kernel,
        out_shape=[
            jax.ShapeDtypeStruct((n_dev, t_local, src_packed.shape[-1]), src_packed.dtype),
            jax.ShapeDtypeStruct((t_local, n_out), h_norm.dtype),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            has_side_effects=True,
        ),
    )(src_packed, h_norm, w_q)


def install_pingpong_patch(qwen3_mod, fa_mod, n_attn: int, rdma: bool = False):
    if rdma and os.environ.get("AFD_PALLAS_RING_AG", "0") == "1":
        raise RuntimeError("AFD_RDMA and AFD_PALLAS_RING_AG both replace the decode dispatch; set one")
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
        q_pre=None,
        h_norm_pre=None,
    ):
        attn = layer.self_attn
        h_norm = h_norm_pre if h_norm_pre is not None else _rms_norm(h_in, w_in_norm, layer.input_layernorm.epsilon)
        q_mat = q_pre if q_pre is not None else (h_norm @ w_q)
        q = q_mat.reshape(-1, attn.q_head_num, attn.head_dim)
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
        is_decode = forward_batch.forward_mode.is_decode()
        is_extend = (
            forward_batch.forward_mode.is_extend()
            and os.environ.get("AFD_PREFILL_PINGPONG", "0") == "1"
        )
        if not (is_decode or is_extend):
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
        if is_decode:
            min_b_dp = int(os.environ.get("AFD_PINGPONG_MIN_BDP", "4"))
            if b_dp < max(2, min_b_dp) or b_dp % 2 != 0:
                return orig_model_call(self, forward_batch, token_to_kv_pool)
        else:
            min_ext_tdp = int(os.environ.get("AFD_PREFILL_PP_MIN_TDP", "512"))
            if b_dp < max(2, min_ext_tdp) or b_dp % 2 != 0:
                return orig_model_call(self, forward_batch, token_to_kv_pool)

        half = b_dp // 2
        n_ffn = n_total - n_attn
        n_layers = len(self.layers)
        k_top = self.layers[0].topk.topk
        d = hidden_states.shape[-1]
        dtype = hidden_states.dtype
        page_size = fa_backend.page_size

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

        use_pallas_ag = (
            is_decode
            and os.environ.get("AFD_PALLAS_RING_AG", "0") == "1"
            and n_total == 8
            and half >= 8
            and half % 8 == 0
        )
        d_pack = d + 2 * k_top
        d_pad = ((d_pack + 127) // 128) * 128

        def pack_only(hp, tw, ti):
            packed = jnp.concatenate([hp, tw, ti.astype(dtype)], axis=-1)
            if d_pad > d_pack:
                packed = jnp.pad(packed, ((0, 0), (0, d_pad - d_pack)))
            return packed

        use_rdma = rdma and is_decode

        # RDMA call sites: prologue dispatch 2, dispatch 0, combine 1, epilogue
        # combine 3, so no two consecutive calls share a barrier semaphore.
        topo = dict(axis="data", n_attn=n_attn, n_total=n_total)

        def pack_and_gather(hp, tw, ti, cid=0):
            packed = jnp.concatenate([hp, tw, ti.astype(dtype)], axis=-1)
            if use_rdma:
                gathered = rdma_exchange.dispatch(packed, collective_id=cid, **topo)
            else:
                gathered = lax.all_gather(packed, "data", tiled=False)[:n_attn]
            return gathered.reshape(n_attn * half, d + 2 * k_top)

        def combine_to_attn(m_full, cid=1):
            if use_rdma:
                partial = m_full[: n_attn * half].reshape(n_attn, half, d)
                return rdma_exchange.combine(partial, collective_id=cid, **topo)
            return lax.psum_scatter(m_full, "data", scatter_dimension=0, tiled=True)

        def unpack_gathered(ag):
            h_r = ag[:, :d]
            w_r = ag[:, d : d + k_top]
            ids_r = ag[:, d + k_top :].astype(jnp.int32)
            return h_r, w_r, ids_r

        p_ag = p_data_2d if (use_rdma or use_pallas_ag) else p_none

        def split_meta(h_loc, pos_loc, seq_loc, pages_loc, cu_q_loc, cu_kv_loc, dist_loc):
            h0, h1 = h_loc[:half], h_loc[half:]
            pos0, pos1 = pos_loc[:half], pos_loc[half:]
            if is_decode:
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

            # EXTEND (prefill): split global token range [0, 2*half) into M0=[0, half) and M1=[half, 2*half)
            # Preserves exact causal KV order because M0 finishes writing kv_mid before M1 reads kv_mid.
            bs_dp = seq_loc.shape[0]
            q_start = cu_q_loc[:-1]
            q_end = cu_q_loc[1:]
            q_len = q_end - q_start
            prefix_len = jnp.maximum(seq_loc - q_len, 0)

            q0_len = jnp.clip(jnp.minimum(q_end, half) - q_start, 0, half)
            active0 = q0_len > 0
            n0 = jnp.sum(active0, dtype=jnp.int32)
            seq0 = jnp.where(active0, prefix_len + q0_len, 0)
            cu_q0 = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(q0_len, dtype=jnp.int32)])
            cu_kv0 = cu_kv_loc
            pages0 = pages_loc
            dist0 = jnp.array([0, n0, n0], dtype=jnp.int32)

            q1_len = jnp.clip(q_end - jnp.maximum(q_start, half), 0, half)
            active1 = q1_len > 0
            n1 = jnp.sum(active1, dtype=jnp.int32)
            s_first = jnp.argmax(active1)
            idx_bs = jnp.arange(bs_dp, dtype=jnp.int32)
            q1_rolled = jnp.where(idx_bs < n1, jnp.roll(q1_len, -s_first), 0)
            seq1_raw = jnp.where(active1, prefix_len + q0_len + q1_len, 0)
            seq1 = jnp.where(idx_bs < n1, jnp.roll(seq1_raw, -s_first), 0)
            cu_q1 = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(q1_rolled, dtype=jnp.int32)])
            kv_off = cu_kv_loc[s_first]
            cu_kv1_raw = jnp.roll(cu_kv_loc[:-1], -s_first) - kv_off
            cu_kv1_body = jnp.where(idx_bs < n1, jnp.maximum(cu_kv1_raw, 0), 0)
            cu_kv1 = jnp.concatenate([cu_kv1_body, jnp.array([jnp.maximum(cu_kv_loc[-1] - kv_off, 0)], dtype=jnp.int32)])
            pages1 = jnp.roll(pages_loc, -(kv_off // page_size), axis=0)
            dist1 = jnp.array([0, n1, n1], dtype=jnp.int32)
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
            ag_out = pack_only(hp, tw, ti) if use_pallas_ag else pack_and_gather(hp, tw, ti, cid=2)
            return res, ag_out, kv_mid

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

                if use_pallas_ag:
                    h1_norm_pre = _rms_norm(h1_in, aw_loc[0], layer.input_layernorm.epsilon)
                    ag_3d, q1_pre = _pallas_bidir_ring_ag_qproj(ag_in, h1_norm_pre, aw_loc[1], collective_id=0)
                    ag_eff = ag_3d[:n_attn, :, :d_pack].reshape(n_attn * half, d_pack)
                else:
                    h1_norm_pre, q1_pre, ag_eff = None, None, ag_in

                def branch_a1(kv):
                    r1, hp1, w1_t, id1_t, kv_done = _run_attn_micro(
                        h1_in, pos_in, kv, seq_in, pg_in, cq_in, ckv_in, ds_in, layer, *aw_loc,
                        q_pre=q1_pre, h_norm_pre=h1_norm_pre,
                    )
                    return r1, hp1, w1_t, id1_t, kv_done, zero_full

                def branch_m0(kv):
                    h_r, w_r, ids_r = unpack_gathered(ag_eff)
                    m0 = run_local_expert(layer.mlp, h_r, w_r, ids_r, rank, *mw_loc)
                    pad = jnp.zeros((n_ffn * half, d), dtype=dtype)
                    return zero_h, zero_h, zero_w, zero_ids, kv, jnp.concatenate([m0, pad], axis=0)

                res1, hp1, tw1, ti1, kv_done, m0_full = lax.cond(
                    is_attn, branch_a1, branch_m0, operand=kv_in
                )
                ag_next = pack_only(hp1, tw1, ti1) if use_pallas_ag else pack_and_gather(hp1, tw1, ti1)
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

                    if use_pallas_ag:
                        h0_norm_pre = _rms_norm(h0_in, aw_loc[0], next_layer.input_layernorm.epsilon)
                        ag_3d, q0_pre = _pallas_bidir_ring_ag_qproj(ag_in, h0_norm_pre, aw_loc[1], collective_id=1)
                        ag_eff = ag_3d[:n_attn, :, :d_pack].reshape(n_attn * half, d_pack)
                    else:
                        h0_norm_pre, q0_pre, ag_eff = None, None, ag_in

                    def branch_a0(kv):
                        r0, hp0_n, w0_t, id0_t, kv_m = _run_attn_micro(
                            h0_in, pos_in, kv, seq_in, pg_in, cq_in, ckv_in, ds_in, next_layer, *aw_loc,
                            q_pre=q0_pre, h_norm_pre=h0_norm_pre,
                        )
                        return r0, hp0_n, w0_t, id0_t, kv_m, zero_full

                    def branch_m1(kv):
                        h_r, w_r, ids_r = unpack_gathered(ag_eff)
                        m1 = run_local_expert(layer.mlp, h_r, w_r, ids_r, rank, *mw_loc)
                        pad = jnp.zeros((n_ffn * half, d), dtype=dtype)
                        return zero_h, zero_h, zero_w, zero_ids, kv, jnp.concatenate([m1, pad], axis=0)

                    res0_n, hp0_n, tw0_n, ti0_n, kv_m, m1_full = lax.cond(
                        is_attn, branch_a0, branch_m1, operand=kv_in
                    )
                    ag_next = pack_only(hp0_n, tw0_n, ti0_n) if use_pallas_ag else pack_and_gather(hp0_n, tw0_n, ti0_n)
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
                    ag_eff = (
                        lax.all_gather(ag_in[:, :d_pack], "data", tiled=False)[:n_attn].reshape(
                            n_attn * half, d_pack
                        )
                        if use_pallas_ag
                        else ag_in
                    )

                    def branch_m1(_):
                        h_r, w_r, ids_r = unpack_gathered(ag_eff)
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
