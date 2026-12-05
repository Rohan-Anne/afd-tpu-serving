import math
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

from sglang_afd_layer import order_devices_2x4_for_afd


_INSTALLED = False


def run_local_expert(
    mlp,
    h_real,
    w_real,
    ids_real,
    rank,
    w0,
    w1,
    wo,
    w0_s=None,
    w1_s=None,
    wo_s=None,
    w0_b=None,
    w1_b=None,
    wo_b=None,
):
    n_tok = h_real.shape[0]
    ids_shifted = ids_real + mlp._afd_expert_offset

    def _full_path():
        inputs_2d, token_indices, sorted_experts, weights, group_sizes = mlp._permute(
            h_real, ids_shifted, w_real
        )
        group_sizes = group_sizes.astype(jnp.int32)
        group_offset = mlp._dispatch(group_sizes, rank)
        inter = mlp._gmm_compute(
            inputs_2d,
            token_indices,
            group_sizes,
            w0,
            w1,
            wo,
            group_offset,
            w0_s,
            w1_s,
            wo_s,
            w0_b,
            w1_b,
            wo_b,
        )
        out_real = mlp._unpermute(inter, sorted_experts, weights, 1, n_tok)
        return out_real.reshape(n_tok, -1)

    if os.environ.get("AFD_COMPACT_PREFILL", "0") == "1" and n_tok >= 1024:
        top_k = ids_real.shape[1]
        n_local = w0.shape[0]
        n_real_experts = mlp.num_experts - mlp._afd_expert_offset
        n_exp_chips = max(1, n_real_experts // n_local)
        cap = int(n_tok * top_k // n_exp_chips * 1.5)
        if cap < n_tok * top_k:
            flat_ids = ids_shifted.reshape(-1)
            local_start = rank * n_local
            local_mask = (flat_ids >= local_start) & (flat_ids < local_start + n_local)
            n_local_hits = jnp.sum(local_mask, dtype=jnp.int32)
            sort_key = jnp.where(local_mask, flat_ids - local_start, n_local)
            order = jnp.argsort(sort_key, stable=True)
            compact_idx = order[:cap]
            compact_tok = compact_idx // top_k
            local_eids = jnp.where(local_mask, flat_ids - local_start, n_local)
            group_sizes = jnp.bincount(local_eids[compact_idx], length=n_local + 1).astype(jnp.int32)
            group_offset = jnp.zeros_like(mlp._dispatch(group_sizes, rank))
            inter = mlp._gmm_compute(
                h_real,
                compact_tok,
                group_sizes,
                w0,
                w1,
                wo,
                group_offset,
                w0_s,
                w1_s,
                wo_s,
                w0_b,
                w1_b,
                wo_b,
            )
            flat_w = w_real.reshape(-1).astype(jnp.float32)
            valid = (jnp.arange(cap, dtype=jnp.int32) < n_local_hits).astype(jnp.float32)
            weighted = inter.astype(jnp.float32) * (flat_w[compact_idx] * valid)[:, None]
            weighted, compact_tok_b = jax.lax.optimization_barrier((weighted, compact_tok))
            return jnp.zeros((n_tok, h_real.shape[-1]), dtype=jnp.float32).at[compact_tok_b].add(weighted).astype(h_real.dtype)

    return _full_path()


def install_int8_experts_patch(qwen3_mod, chunked: bool = False) -> None:
    orig_load_weights = qwen3_mod.Qwen3MoeForCausalLM.load_weights

    def afd_load_weights(self, model_config):
        if chunked:
            from sgl_jax.srt.utils.weight_utils import WeightLoader

            loader = WeightLoader(
                model=self,
                model_config=model_config,
                mesh=self.mesh,
                dtype=self.dtype,
            )
            all_mappings = self._create_qwen3_moe_weight_mappings()
            n_layers = len(self.model.layers)
            chunk_size = 16
            assigned = set()
            for start in range(0, n_layers, chunk_size):
                end = min(start + chunk_size, n_layers)
                tags = tuple(f"layers.{i}." for i in range(start, end))
                chunk_map = {k: v for k, v in all_mappings.items() if any(t in k for t in tags)}
                assigned.update(chunk_map.keys())
                if chunk_map:
                    loader.load_weights_from_safetensors(chunk_map)
                for i in range(start, end):
                    layer = self.model.layers[i]
                    if (
                        getattr(layer, "is_moe_layer", False)
                        and hasattr(layer.mlp, "quantize_weights")
                        and isinstance(layer.mlp.wi_0.value, jax.Array)
                    ):
                        layer.mlp.quantized_dtype = jnp.int8
                        layer.mlp.quantize_weights(is_static=False)
            rest_map = {k: v for k, v in all_mappings.items() if k not in assigned}
            if rest_map:
                loader.load_weights_from_safetensors(rest_map)
            for layer in self.model.layers:
                if (
                    getattr(layer, "is_moe_layer", False)
                    and hasattr(layer.mlp, "quantize_weights")
                    and isinstance(layer.mlp.wi_0.value, jax.Array)
                    and layer.mlp.wi_0.value.dtype != jnp.int8
                ):
                    layer.mlp.quantized_dtype = jnp.int8
                    layer.mlp.quantize_weights(is_static=False)
            return
        orig_load_weights(self, model_config)
        for layer in self.model.layers:
            if getattr(layer, "is_moe_layer", False) and hasattr(layer.mlp, "quantize_weights"):
                layer.mlp.quantized_dtype = jnp.int8
                layer.mlp.quantize_weights(is_static=False)

    qwen3_mod.Qwen3MoeForCausalLM.load_weights = afd_load_weights


def install_afd_patches(
    n_attn: int,
    attn_tp: int = 1,
    skip_exp_attn: bool = False,
    layout: str = "row",
    rs_combine: bool = False,
    int8_experts: bool = False,
    pingpong: bool = False,
    skip_exp_lmhead: bool = False,
    rpa_bkv: int = 0,
    rdma: bool = False,
) -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    import sgl_jax.srt.models.qwen3_moe as qwen3_mod

    if n_attn <= 0:
        if int8_experts:
            print(f"COLOC_INT8_PATCH_ACTIVE pid={os.getpid()}", flush=True)
            install_int8_experts_patch(qwen3_mod, chunked=False)
        return

    import sgl_jax.srt.layers.attention.flashattention_backend as fa_mod
    import sgl_jax.srt.layers.moe as moe_mod
    import sgl_jax.srt.managers.scheduler as sched_mod
    import sgl_jax.srt.utils.mesh_utils as mu_mod

    n_attn_dp = max(1, n_attn // attn_tp)
    print(
        f"AFD_PATCH_ACTIVE pid={os.getpid()} n_attn={n_attn} attn_tp={attn_tp} "
        f"n_attn_dp={n_attn_dp} layout={layout} skip_exp_attn={skip_exp_attn} "
        f"rs_combine={rs_combine} int8_experts={int8_experts} pingpong={pingpong} "
        f"skip_exp_lmhead={skip_exp_lmhead} rpa_bkv={rpa_bkv} rdma={rdma}",
        flush=True,
    )

    orig_create_device_mesh = mu_mod.create_device_mesh

    def afd_create_device_mesh(
        ici_parallelism,
        dcn_parallelism,
        devices=None,
        device_indexes=None,
        num_slices=1,
        allow_split_physical_axes=True,
        use_explicit_sharding=True,
        mesh_axes=mu_mod.default_mesh_axes,
    ):
        devs = jax.devices() if devices is None else list(devices)
        if num_slices == 1 and len(devs) in (8, 16) and device_indexes is None:
            ordered = order_devices_2x4_for_afd(devs, n_attn, layout=layout)
            ici = mu_mod.fill_unspecified_parallelism(ici_parallelism, len(ordered))
            devices_array = np.array(ordered).reshape(ici)
            if use_explicit_sharding:
                axis_types = (jax.sharding.AxisType.Explicit,) * len(mesh_axes)
                return jax.sharding.Mesh(devices_array, mesh_axes, axis_types=axis_types)
            return jax.sharding.Mesh(devices_array, mesh_axes)
        return orig_create_device_mesh(
            ici_parallelism,
            dcn_parallelism,
            devices=devices,
            device_indexes=device_indexes,
            num_slices=num_slices,
            allow_split_physical_axes=allow_split_physical_axes,
            use_explicit_sharding=use_explicit_sharding,
            mesh_axes=mesh_axes,
        )

    mu_mod.create_device_mesh = afd_create_device_mesh
    sched_mod.create_device_mesh = afd_create_device_mesh

    # Keep sglang-jax's own assignment (in-flight prefill counted, per-rank cap,
    # deferral when every rank is full) and only restrict it to attention ranks.
    orig_select_dp = sched_mod.Scheduler.select_dp_for_request
    orig_dp_eligible = sched_mod.Scheduler._dp_load_and_eligible

    def afd_select_dp_for_request(self, recv_reqs):
        if self.dp_schedule_policy == "round_robin":
            raise RuntimeError("AFD needs a load-based dp_schedule_policy; round_robin would route to expert ranks")
        for req in recv_reqs or []:
            if getattr(req, "dp_rank", None) is not None and req.dp_rank >= n_attn_dp:
                req.dp_rank = None
        return orig_select_dp(self, recv_reqs)

    def afd_dp_load_and_eligible(self, extra_counts, extra_token_counts):
        eligible, counts, token_counts = orig_dp_eligible(self, extra_counts, extra_token_counts)
        return [r for r in eligible if r < n_attn_dp], counts, token_counts

    sched_mod.Scheduler.select_dp_for_request = afd_select_dp_for_request
    sched_mod.Scheduler._dp_load_and_eligible = afd_dp_load_and_eligible

    if skip_exp_attn:
        orig_rpa = fa_mod.ragged_paged_attention_v3

        def afd_rpa(queries, keys, values, kv_cache_fused, *args, **kwargs):
            data_rank = jax.lax.axis_index("data")
            return jax.lax.cond(
                data_rank < n_attn_dp,
                lambda _: orig_rpa(queries, keys, values, kv_cache_fused, *args, **kwargs),
                lambda _: (jnp.zeros_like(queries), kv_cache_fused),
                operand=None,
            )

        fa_mod.ragged_paged_attention_v3 = afd_rpa

    orig_ep_init = moe_mod.EPMoE.__init__

    def afd_ep_init(self, *args, **kwargs):
        num_logical = kwargs.get("num_experts", args[1] if len(args) > 1 else 128)
        ep_size = kwargs.get("ep_size", args[3] if len(args) > 3 else 8)
        n_ffn = ep_size - n_attn
        experts_per_ffn = math.ceil(num_logical / n_ffn)
        num_physical = ep_size * experts_per_ffn
        if "num_experts" in kwargs:
            kwargs["num_experts"] = num_physical
        else:
            args = list(args)
            args[1] = num_physical
            args = tuple(args)
        orig_ep_init(self, *args, **kwargs)
        self._afd_n_attn = n_attn
        self._afd_num_logical = num_logical
        self._afd_expert_offset = n_attn * experts_per_ffn
        self._afd_rs_combine = rs_combine and self.tp_size == 1

    moe_mod.EPMoE.__init__ = afd_ep_init

    orig_create_mapping = qwen3_mod.create_moe_weights_mapping

    def afd_create_moe_weights_mapping(*args, **kwargs):
        num_logical = kwargs.get("num_experts", 128)
        ep_size = len(jax.devices())
        n_ffn = ep_size - n_attn
        experts_per_ffn = math.ceil(num_logical / n_ffn)
        num_physical = ep_size * experts_per_ffn
        offset = n_attn * experts_per_ffn
        phy_to_log = np.zeros(num_physical, dtype=np.int32)
        phy_to_log[offset : offset + num_logical] = np.arange(num_logical, dtype=np.int32)
        kwargs["physical_to_logical_map"] = phy_to_log
        return orig_create_mapping(*args, **kwargs)

    qwen3_mod.create_moe_weights_mapping = afd_create_moe_weights_mapping

    def afd_ep_forward(
        self,
        hidden_states,
        topk_weights,
        topk_ids,
        w0_weights,
        w1_weights,
        wo_weights,
        w0_kernel_scale=None,
        w1_kernel_scale=None,
        wo_kernel_scale=None,
        w0_kernel_bias=None,
        w1_kernel_bias=None,
        wo_kernel_bias=None,
        *,
        scatter_on_tensor: bool = False,
    ):
        expert_shard_id = jax.lax.axis_index("expert")
        is_attn = expert_shard_id < self._afd_n_attn
        total_tokens = hidden_states.shape[0] if hidden_states.ndim == 2 else hidden_states.shape[0] * hidden_states.shape[1]
        real_tokens = (total_tokens * self._afd_n_attn) // self.ep_size

        def run_expert(_):
            h_real = hidden_states[:real_tokens] if hidden_states.ndim == 2 else hidden_states.reshape(total_tokens, -1)[:real_tokens]
            ids_real = topk_ids[:real_tokens] if topk_ids.ndim == 2 else topk_ids.reshape(total_tokens, -1)[:real_tokens]
            w_real = topk_weights[:real_tokens] if topk_weights.ndim == 2 else topk_weights.reshape(total_tokens, -1)[:real_tokens]
            out_real = run_local_expert(
                self,
                h_real,
                w_real,
                ids_real,
                expert_shard_id,
                w0_weights,
                w1_weights,
                wo_weights,
                w0_kernel_scale,
                w1_kernel_scale,
                wo_kernel_scale,
                w0_kernel_bias,
                w1_kernel_bias,
                wo_kernel_bias,
            )
            pad = jnp.zeros((total_tokens - real_tokens, out_real.shape[-1]), dtype=out_real.dtype)
            out_full = jnp.concatenate([out_real, pad], axis=0)
            return out_full.reshape(hidden_states.shape)

        def skip_attn(_):
            return jnp.zeros_like(hidden_states)

        output = jax.lax.cond(is_attn, skip_attn, run_expert, operand=None)

        if self.tp_size > 1:
            if scatter_on_tensor:
                output = jax.lax.psum_scatter(output, "tensor", scatter_dimension=0, tiled=True)
            else:
                output = jax.lax.psum(output, "tensor")
        if self.ep_size > 1:
            output = self._combine(output)
        return output

    orig_ep_call = moe_mod.EPMoE.__call__

    def afd_ep_call(self, hidden_states, topk_weights, topk_ids, *, out_sharding=None):
        if not (self._afd_rs_combine and hidden_states.ndim == 2):
            return orig_ep_call(self, hidden_states, topk_weights, topk_ids, out_sharding=out_sharding)

        from jax import shard_map
        from jax.sharding import PartitionSpec as P

        if out_sharding is None:
            out_sharding = jax.sharding.NamedSharding(self.mesh, P("data", None))

        n_a = self._afd_n_attn
        n_total = self.ep_size
        n_f = n_total - n_a

        def vary(x):
            return jax.lax.pcast(x, ("expert",), to="varying")

        def rs_forward(h_local, w_local, ids_local, w0, w1, wo, w0_s, w1_s, wo_s):
            rank = jax.lax.axis_index("expert")
            is_attn = rank < n_a
            t_local, d = h_local.shape
            k = ids_local.shape[-1]

            # Pack h+w+ids on decode (t_local<=128, -61% AG); on prefill keep h 128-aligned (2048) and pack w+ids
            if t_local <= 128:
                packed = jnp.concatenate(
                    [h_local, w_local.astype(h_local.dtype), ids_local.astype(h_local.dtype)], axis=-1
                )
                all_packed = jax.lax.all_gather(packed, "expert", tiled=False)

                def run_expert(_):
                    real_packed = all_packed[:n_a].reshape(n_a * t_local, d + 2 * k)
                    h_real = real_packed[:, :d]
                    w_real = real_packed[:, d : d + k]
                    ids_real = real_packed[:, d + k :].astype(jnp.int32)
                    out_real = run_local_expert(
                        self, h_real, w_real, ids_real, rank, w0, w1, wo, w0_s, w1_s, wo_s
                    )
                    pad = jnp.zeros((n_f * t_local, d), dtype=h_local.dtype)
                    return jnp.concatenate([out_real, pad], axis=0)
            else:
                all_h = jax.lax.all_gather(h_local, "expert", tiled=False)
                meta_packed = jnp.concatenate(
                    [w_local.astype(h_local.dtype), ids_local.astype(h_local.dtype)], axis=-1
                )
                all_meta = jax.lax.all_gather(meta_packed, "expert", tiled=False)

                def run_expert(_):
                    h_real = all_h[:n_a].reshape(n_a * t_local, d)
                    meta_real = all_meta[:n_a].reshape(n_a * t_local, 2 * k)
                    w_real = meta_real[:, :k]
                    ids_real = meta_real[:, k:].astype(jnp.int32)
                    out_real = run_local_expert(
                        self, h_real, w_real, ids_real, rank, w0, w1, wo, w0_s, w1_s, wo_s
                    )
                    pad = jnp.zeros((n_f * t_local, d), dtype=h_local.dtype)
                    return jnp.concatenate([out_real, pad], axis=0)

            def skip_expert(_):
                return vary(jnp.zeros((n_total * t_local, d), dtype=h_local.dtype))

            partial_out = jax.lax.cond(is_attn, skip_expert, run_expert, operand=None)
            return jax.lax.psum_scatter(partial_out, "expert", scatter_dimension=0, tiled=True)

        with jax.sharding.use_abstract_mesh(self.updated_mesh):
            h_sh = jax.sharding.reshard(hidden_states, P("expert", None))
            w_sh = jax.sharding.reshard(topk_weights, P("expert", None))
            ids_sh = jax.sharding.reshard(topk_ids, P("expert", None))
            w0_s = self._normalize_scale_for_gmm(
                self.wi_0_scale.value if self.wi_0_scale is not None else None,
                self.wi_0.value,
                scale_name="wi_0_scale",
            )
            w1_s = self._normalize_scale_for_gmm(
                self.wi_1_scale.value if self.wi_1_scale is not None else None,
                self.wi_1.value,
                scale_name="wi_1_scale",
            )
            wo_s = self._normalize_scale_for_gmm(
                self.wo_scale.value if self.wo_scale is not None else None,
                self.wo.value,
                scale_name="wo_scale",
            )
            result = shard_map(
                rs_forward,
                mesh=self.moe_mesh,
                in_specs=(
                    P("expert", None),
                    P("expert", None),
                    P("expert", None),
                    P("expert", None, "tensor"),
                    P("expert", None, "tensor"),
                    P("expert", "tensor", None),
                    P("expert", None, None, "tensor"),
                    P("expert", None, None, "tensor"),
                    P("expert", None, None, None),
                ),
                out_specs=P("expert", None),
                check_vma=False,
            )(
                h_sh,
                w_sh,
                ids_sh,
                self.wi_0.value,
                self.wi_1.value,
                self.wo.value,
                w0_s,
                w1_s,
                wo_s,
            )

        return jax.sharding.reshard(result, out_sharding)

    moe_mod.EPMoE.__call__ = afd_ep_call
    moe_mod.EPMoE._forward = afd_ep_forward

    if int8_experts:
        install_int8_experts_patch(qwen3_mod, chunked=(n_attn >= 6))

    if rpa_bkv > 0:
        from sgl_jax.srt.kernels.ragged_paged_attention import tuned_block_sizes_v3 as tb3

        v6e_tbl = tb3.TUNED_BLOCK_SIZES_V3.setdefault("TPU v6e", {})
        for q_len in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
            v6e_tbl[("d", None, "bfloat16", "bfloat16", 32, 4, 128, 128, q_len)] = (
                1,
                rpa_bkv,
                1,
                rpa_bkv,
            )

    if skip_exp_lmhead:
        from jax import shard_map
        from jax.sharding import NamedSharding, PartitionSpec as P
        import sgl_jax.srt.layers.logits_processor as lp_mod

        def afd_get_logits(self, hidden_states, lm_head):
            hidden_states, embedding = lm_head.promote_dtype(
                (hidden_states, lm_head.embedding.value),
                dtype=lm_head.dtype,
            )
            h_sh = jax.sharding.reshard(hidden_states, NamedSharding(self.mesh, P("data", None)))
            emb_sh = jax.sharding.reshard(embedding, NamedSharding(self.mesh, P("tensor", None)))

            def lm_fn(h_loc, emb_loc):
                rank = jax.lax.axis_index("data")
                return jax.lax.cond(
                    rank < n_attn_dp,
                    lambda _: jnp.dot(h_loc, emb_loc.T),
                    lambda _: jnp.zeros((h_loc.shape[0], emb_loc.shape[0]), dtype=h_loc.dtype),
                    operand=None,
                )

            logits = shard_map(
                lm_fn,
                mesh=self.mesh,
                in_specs=(P("data", None), P("tensor", None)),
                out_specs=P("data", "tensor"),
                check_vma=False,
            )(h_sh, emb_sh)
            logits = logits[:, : self.vocab_size] if logits.ndim > 1 else logits[: self.vocab_size]
            if self.soft_cap:
                logits = self.soft_cap * jnp.tanh(logits / self.soft_cap)
            return logits

        lp_mod.LogitsProcessor._get_logits = afd_get_logits

    if pingpong and attn_tp == 1:
        from sglang_pingpong import install_pingpong_patch

        install_pingpong_patch(qwen3_mod, fa_mod, n_attn, rdma=rdma)


def install_from_env(default_n_attn: int = 0) -> None:
    n_attn = int(os.environ.get("AFD_N_ATTN", str(default_n_attn)))
    int8_experts = os.environ.get("AFD_INT8_EXPERTS", "0") == "1"
    if n_attn <= 0 and not int8_experts:
        return
    install_afd_patches(
        n_attn,
        attn_tp=int(os.environ.get("AFD_ATTN_TP", "1")),
        skip_exp_attn=os.environ.get("AFD_SKIP_EXP_ATTN", "0") == "1",
        layout=os.environ.get("AFD_LAYOUT", "row"),
        rs_combine=os.environ.get("AFD_RS_COMBINE", "0") == "1",
        int8_experts=int8_experts,
        pingpong=os.environ.get("AFD_PINGPONG", "0") == "1",
        skip_exp_lmhead=os.environ.get("AFD_SKIP_EXP_LMHEAD", "0") == "1",
        rpa_bkv=int(os.environ.get("AFD_RPA_BKV", "0")),
        rdma=os.environ.get("AFD_RDMA", "0") == "1",
    )


if __name__ == "__main__":
    install_from_env(default_n_attn=4)
    from sgl_jax.launch_server import main

    sys.exit(main())
