# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import torch

from chitu.kv_cache import (
    DeepSeekV4DenseKVCache,
    DeepSeekV4PagedKVCache,
    DeepSeekV4SlidingWindowPagedKVCache,
    DeepSeekV4CompressedKVCacheManager,
    DeepSeekV4SlidingKVCacheManager,
    GlobalLocalMap,
    KVCacheBase,
    KVCacheManagerBase,
)
from chitu.kv_cache.deepseek_v41_prefix import (
    DeepSeekV41PrefixCache,
    DeepSeekV41PrefixManager,
)
from chitu.kv_cache.builders import (
    CacheBuildBundle,
    _dcp_size,
    _device_from_args,
    _resolve_default_num_blocks,
    register_cache_manager_builder,
)
from chitu.kv_cache.manager_names import MAIN_CACHE_NAME
from chitu.kv_cache.registry import KVCacheSpec, register_kv_cache_spec
from chitu.kv_cache.registry import (
    apply_kv_cache_quantization_rules,
    default_paged_block_size_policy,
    get_kv_cache_spec,
)
from chitu.kv_cache.utils import build_layer_id_map
from chitu.models.registry import ModelType
from chitu.utils import ceil_div, max_alloc_seq_len

_DEEPSEEK_V4_FLASHMLA_TOKEN_BYTES = 584
_V4_MODELS = [ModelType.DEEPSEEK_V4, ModelType.DEEPSEEK_V41]


def _is_deepseek_v4_flash_mla_backend(attn_backend_type) -> bool:
    return getattr(attn_backend_type, "__name__", "") == "FlashMLABackend"


def _uses_deepseek_v4_flashmla_packed_cache(args, attn_backend_type) -> bool:
    return (
        _is_deepseek_v4_flash_mla_backend(attn_backend_type)
        and args.infer.cache_type == "paged"
    )


@register_kv_cache_spec(model_types=_V4_MODELS, priority=2)
def deepseek_v4_pre_compress_cache_spec(args, attn_backend_type) -> KVCacheSpec:
    if _uses_deepseek_v4_flashmla_packed_cache(args, attn_backend_type):
        return KVCacheSpec(
            kvargs={
                "shape_per_token_dict": {
                    "sliding_window": (_DEEPSEEK_V4_FLASHMLA_TOKEN_BYTES,),
                },
                "dtype_dict": {
                    "sliding_window": torch.uint8,
                },
            },
            kv_keys=["sliding_window"],
        )
    return KVCacheSpec(
        kvargs={
            "shape_per_token_dict": {
                "sliding_window": (int(args.models.head_dim),),
            },
            "dtype_dict": {
                "sliding_window": torch.bfloat16,
            },
        },
        kv_keys=["sliding_window"],
    )


@register_kv_cache_spec(model_types=_V4_MODELS, priority=2, cache_name="compressed")
def deepseek_v4_compressed_cache_spec(args, attn_backend_type) -> KVCacheSpec:
    use_flashmla_packed = _uses_deepseek_v4_flashmla_packed_cache(
        args, attn_backend_type
    )
    shape_per_token_dict = {
        "compressed": (
            (
                _DEEPSEEK_V4_FLASHMLA_TOKEN_BYTES
                if use_flashmla_packed
                else int(args.models.head_dim)
            ),
        ),
    }
    dtype_dict = {
        "compressed": torch.uint8 if use_flashmla_packed else torch.bfloat16,
    }
    kv_keys = ["compressed"]
    index_head_dim = getattr(args.models, "index_head_dim", None)
    compress_ratios = [int(ratio) for ratio in args.models.compress_ratios if ratio]
    if index_head_dim is not None and (
        4 in compress_ratios or hasattr(args.models, "index_source_layers")
    ):
        shape_per_token_dict["indexer_compressed"] = (int(index_head_dim),)
        dtype_dict["indexer_compressed"] = torch.bfloat16
        kv_keys.append("indexer_compressed")
    return KVCacheSpec(
        kvargs={
            "shape_per_token_dict": shape_per_token_dict,
            "dtype_dict": dtype_dict,
        },
        kv_keys=kv_keys,
    )


@register_kv_cache_spec(model_types=_V4_MODELS, priority=2, cache_name="mtp")
def deepseek_v4_mtp_cache_spec(args, attn_backend_type) -> KVCacheSpec:
    return KVCacheSpec(
        kvargs={
            "shape_per_token_dict": {
                "hidden_states": (
                    int(args.models.hc_mult),
                    int(args.models.dim),
                ),
            },
            "dtype_dict": {
                "hidden_states": torch.bfloat16,
            },
        }
    )


def _layer_filter_for_compress_ratio(args, compress_ratio: int):
    compress_ratios = _deepseek_v4_compress_ratios(args)

    # DSpark owns separate draft windows, so only target layers need KV pages.
    num_layers = (
        args.models.n_layers
        if args.models.type == ModelType.DEEPSEEK_V41
        else len(compress_ratios)
    )

    def layer_filter(layers):
        return [
            layer_id
            for layer_id in layers
            if layer_id < num_layers and compress_ratios[layer_id] == compress_ratio
        ]

    return layer_filter


def _pending_state_kwargs(args, ratio: int) -> dict:
    """Only incomplete groups carry KV and gating scores across steps."""
    if ratio == 1:
        return {}
    # V4 CSA uses overlapping groups for both the attention and the indexer.
    overlap = 2 if ratio == 4 else 1
    rows = overlap * ratio + max(int(args.infer.mtp_size) - 1, 0)
    dims = {"": int(args.models.head_dim)}
    if ratio == 4 and getattr(args.models, "index_head_dim", None) is not None:
        dims["indexer_"] = int(args.models.index_head_dim)
    shapes = {
        f"{prefix}pending_{key}_state": (rows, overlap * dim)
        for prefix, dim in dims.items()
        for key in ("kv", "score")
    }
    return {
        "request_shape_dict": shapes,
        "request_dtype_dict": dict.fromkeys(shapes, torch.float32),
    }


def _compressed_kvargs_for_ratio(kvargs: dict, ratio: int) -> dict:
    if ratio in (1, 2, 4):
        return kvargs
    ratio_kvargs = dict(kvargs)
    for key in ("shape_per_token_dict", "dtype_dict"):
        if key in ratio_kvargs:
            value = dict(ratio_kvargs[key])
            value.pop("indexer_compressed", None)
            ratio_kvargs[key] = value
    return ratio_kvargs


def _deepseek_v4_compressed_cache_name(ratio: int) -> str:
    if ratio == 4:
        return "compressed_csa"
    if ratio == 128:
        return "compressed_hca"
    return f"compressed_{ratio}"


def _deepseek_v4_main_cache_name_for_ratio(ratio: int) -> str:
    if ratio == 4:
        return "main_csa"
    if ratio == 128:
        return "main_hca"
    return f"main_compressed_{ratio}"


def _deepseek_v4_blocks_cap(num_hot_req: int, blocks_per_req: int) -> int:
    return max(1, int(num_hot_req) * max(1, int(blocks_per_req)))


def _deepseek_v4_compressed_storage_len(max_seq_len: int, ratio: int) -> int:
    # 压缩流按 position // ratio 寻址：最大索引 = (可寻址上界 - 1) // ratio，
    # 故槽位数取 ceil_div(可寻址上界, ratio)（chitu/utils.max_alloc_seq_len）
    return max(0, ceil_div(max_alloc_seq_len(int(max_seq_len)), int(ratio)))


def _deepseek_v4_initial_num_blocks(args, block_size: int, cap: int) -> int:
    return min(_resolve_default_num_blocks(args, block_size, None), int(cap))


def _deepseek_v4_compress_ratios(args) -> list[int]:
    compress_ratios = [int(ratio) for ratio in args.models.compress_ratios]
    mtp_size = int(args.infer.mtp_size)
    if mtp_size > 1:
        n_layers = int(args.models.n_layers)
        if len(compress_ratios) <= n_layers:
            raise ValueError(
                "DeepSeek-V4 MTP requires compress_ratios to include the MTP layer"
            )
        mtp_compress_ratio = compress_ratios[n_layers]
        if mtp_compress_ratio != 0:
            raise NotImplementedError(
                "DeepSeek-V4 MTP currently supports only compress_ratio=0 "
                f"for the MTP layer, got {mtp_compress_ratio}"
            )
    return compress_ratios


@register_cache_manager_builder(model_types=_V4_MODELS, priority=4)
def build_deepseek_v4_cache_managers(args, attn_backend_type) -> CacheBuildBundle:
    if _dcp_size(args) > 1:
        raise ValueError("Decode CP does not support CSA/HCA caches")

    if _is_deepseek_v4_flash_mla_backend(attn_backend_type) and (
        args.infer.cache_type != "paged"
    ):
        raise NotImplementedError(
            "DeepSeek-V4 FlashMLA backend requires paged KV cache"
        )

    use_flashmla_packed = _uses_deepseek_v4_flashmla_packed_cache(
        args, attn_backend_type
    )
    if args.models.type == ModelType.DEEPSEEK_V41:
        if not use_flashmla_packed:
            raise NotImplementedError("DeepSeek-V4.1 requires paged FlashMLA")
        infer = args.infer
        if args.multi_inst.role in ("prefill", "decode"):
            from chitu.global_vars import (
                get_multi_inst_config,
                get_multi_inst_ids_by_role,
            )

            # The ring offsets and history columns depend on the verify width.
            peer = "decode" if args.multi_inst.role == "prefill" else "prefill"
            for inst in get_multi_inst_ids_by_role(peer):
                remote = get_multi_inst_config(inst).infer
                if remote.mtp_size != infer.mtp_size:
                    raise ValueError("DeepSeek-V4.1 PD requires matching mtp_size")
                # Prefix pages change the transfer granularity of both streams.
                if remote.enable_prefix_caching != infer.enable_prefix_caching:
                    raise ValueError(
                        "DeepSeek-V4.1 PD requires matching enable_prefix_caching"
                    )
        if infer.mtp_size > 1 + args.models.dspark_block_size:
            raise ValueError(
                "DeepSeek-V4.1 mtp_size exceeds the DSpark block size plus the anchor"
            )
        if infer.pcp_size != 1:
            raise NotImplementedError("DeepSeek-V4.1 does not support Prefill CP")
        if infer.dp_size != infer.ep_size or (
            infer.dp_size > 1 and (infer.tp_size != 1 or infer.pp_size != 1)
        ):
            raise NotImplementedError(
                "DeepSeek-V4.1 supports TP/PP or DP = EP with TP = PP = 1"
            )
        # DSpark uses a different expert set from the main model.
        if infer.dp_size > 1 and infer.mtp_size > 1:
            raise NotImplementedError("DeepSeek-V4.1 DP + EP does not support DSpark")
    full_layer_id_map = build_layer_id_map(
        args,
        layer_filter_fn=_layer_filter_for_compress_ratio(args, 0),
    )
    device = _device_from_args(args)
    spec = get_kv_cache_spec(args, attn_backend_type, cache_name="main")
    if use_flashmla_packed:
        kvargs = spec.kvargs
    else:
        kvargs = apply_kv_cache_quantization_rules(
            spec.kvargs,
            kv_keys=spec.kv_keys,
            kv_quant=getattr(args.models, "kv_quant", None),
        )
    num_hot_req = ceil_div(args.infer.max_batch_size, args.infer.dp_size)

    if args.infer.cache_type == "skew":
        compress_ratios = [
            ratio for ratio in _deepseek_v4_compress_ratios(args) if ratio
        ]
        unique_compress_ratios = sorted(set(compress_ratios))
        compressed_spec = get_kv_cache_spec(
            args, attn_backend_type, cache_name="compressed"
        )
        if use_flashmla_packed:
            compressed_kvargs = compressed_spec.kvargs
        else:
            compressed_kvargs = apply_kv_cache_quantization_rules(
                compressed_spec.kvargs,
                kv_keys=compressed_spec.kv_keys,
                kv_quant=getattr(args.models, "kv_quant", None),
            )
        window_size = int(args.models.window_size)
        cache_dict: dict[str, KVCacheBase] = {}
        if full_layer_id_map.size() > 0:
            cache_dict[MAIN_CACHE_NAME] = DeepSeekV4DenseKVCache(
                full_layer_id_map,
                max_seq_len=args.infer.max_seq_len,
                storage_max_seq_len=window_size,
                num_hot_req=num_hot_req,
                device=device,
                **kvargs,
            )
        for ratio in unique_compress_ratios:
            compress_layer_id_map = build_layer_id_map(
                args,
                layer_filter_fn=_layer_filter_for_compress_ratio(args, ratio),
            )
            sliding_cache = DeepSeekV4DenseKVCache(
                compress_layer_id_map,
                max_seq_len=args.infer.max_seq_len,
                storage_max_seq_len=window_size,
                num_hot_req=num_hot_req,
                device=device,
                **_pending_state_kwargs(args, ratio),
                **kvargs,
            )
            compressed_cache = DeepSeekV4DenseKVCache(
                compress_layer_id_map,
                max_seq_len=args.infer.max_seq_len,
                storage_max_seq_len=max(
                    1,
                    _deepseek_v4_compressed_storage_len(args.infer.max_seq_len, ratio),
                ),
                num_hot_req=num_hot_req,
                device=device,
                **_compressed_kvargs_for_ratio(compressed_kvargs, ratio),
            )
            if MAIN_CACHE_NAME in cache_dict:
                cache_dict[_deepseek_v4_main_cache_name_for_ratio(ratio)] = (
                    sliding_cache
                )
                cache_dict[_deepseek_v4_compressed_cache_name(ratio)] = compressed_cache
            else:
                cache_dict[MAIN_CACHE_NAME] = sliding_cache
                cache_dict["compressed"] = compressed_cache
        return CacheBuildBundle(
            cache_type=args.infer.cache_type,
            cache_dict=cache_dict,
            cache_managers=None,
        )

    if args.infer.cache_type == "paged":
        prefix = args.infer.enable_prefix_caching
        if prefix and args.models.type != ModelType.DEEPSEEK_V41:
            raise NotImplementedError(
                "DeepSeek-V4 paged KV cache does not support prefix caching yet."
            )

        compress_ratios = [
            ratio for ratio in _deepseek_v4_compress_ratios(args) if ratio
        ]
        unique_compress_ratios = sorted(set(compress_ratios))
        compressed_spec = get_kv_cache_spec(
            args, attn_backend_type, cache_name="compressed"
        )
        compressed_block_size = (
            int(compressed_spec.block_size)
            if compressed_spec.block_size is not None
            else default_paged_block_size_policy(args)
        )
        if use_flashmla_packed:
            compressed_kvargs = compressed_spec.kvargs
        else:
            compressed_kvargs = apply_kv_cache_quantization_rules(
                compressed_spec.kvargs,
                kv_keys=compressed_spec.kv_keys,
                kv_quant=getattr(args.models, "kv_quant", None),
            )
        window_size = int(args.models.window_size)
        sliding_block_size = (
            int(spec.block_size)
            if spec.block_size is not None
            else default_paged_block_size_policy(args)
        )
        # The sliding-window ring must hold the model's logical window plus
        # the MTP margin.
        if int(args.infer.mtp_size) > 1:
            min_sliding_block_size = window_size + int(args.infer.mtp_size)
            if min_sliding_block_size > sliding_block_size:
                raise ValueError(
                    "DeepSeek-V4 MTP sliding-window cache block size is too small: "
                    f"window_size({window_size}) + mtp_size({args.infer.mtp_size}) "
                    f"> block_size({sliding_block_size})"
                )
        # Sliding-window KV is a fixed one-page-per-request ring buffer. The
        # model's logical sliding window is args.models.window_size; the physical
        # page/block size follows Chitu's paged cache policy.
        ring_name = "sliding_window" if prefix else MAIN_CACHE_NAME
        save_windows = prefix and args.multi_inst.role != "decode"
        # Keep one 128-token window per 2048 input tokens. Both compressed
        # streams cover the same prefix with the same immutable page IDs.
        prefix_span = 2048
        compressed_num_blocks_by_ratio = {}
        cache_dict = {}
        if full_layer_id_map.size() > 0:
            cache_dict[MAIN_CACHE_NAME] = DeepSeekV4SlidingWindowPagedKVCache(
                full_layer_id_map,
                compress_ratio=0,
                max_seq_len=args.infer.max_seq_len,
                window_size=sliding_block_size,
                num_hot_req=num_hot_req,
                num_blocks=num_hot_req,
                block_size=sliding_block_size,
                device=device,
                manager_name=ring_name,
                **kvargs,
            )
        for ratio in unique_compress_ratios:
            sliding_layer_id_map = build_layer_id_map(
                args,
                layer_filter_fn=_layer_filter_for_compress_ratio(args, ratio),
            )

            # Only source layers publish KV and carry incomplete compression
            # groups across steps. Every layer still owns its sliding window.
            source_layers = getattr(args.models, "kv_source_layers", None)
            compress_layer_id_map = sliding_layer_id_map
            if source_layers is not None:
                compress_layer_id_map = GlobalLocalMap.from_list(
                    layer for layer in source_layers if layer in sliding_layer_id_map
                )

            sliding_cache = DeepSeekV4SlidingWindowPagedKVCache(
                sliding_layer_id_map,
                compress_ratio=ratio,
                request_layer_id_map=compress_layer_id_map,
                max_seq_len=args.infer.max_seq_len,
                window_size=sliding_block_size,
                num_hot_req=num_hot_req,
                num_blocks=num_hot_req,
                block_size=sliding_block_size,
                device=device,
                manager_name=ring_name,
                **_pending_state_kwargs(args, ratio),
                **kvargs,
            )

            name = _deepseek_v4_compressed_cache_name(ratio)
            page_size = prefix_span // ratio if prefix else compressed_block_size
            storage_len = _deepseek_v4_compressed_storage_len(
                args.infer.max_seq_len, ratio
            )
            per_req = max(1, ceil_div(storage_len, page_size))
            cap = _deepseek_v4_blocks_cap(num_hot_req, per_req)
            compressed_num_blocks_by_ratio[ratio] = _deepseek_v4_initial_num_blocks(
                args, prefix_span if prefix else page_size, cap
            )
            cache_cls = (
                DeepSeekV41PrefixCache
                if save_windows and ratio == 1
                else DeepSeekV4PagedKVCache
            )
            compressed_cache = cache_cls(
                compress_layer_id_map,
                compress_ratio=ratio,
                max_seq_len=args.infer.max_seq_len,
                max_blocks_per_req=per_req,
                num_hot_req=num_hot_req,
                num_blocks=compressed_num_blocks_by_ratio[ratio],
                block_size=page_size,
                device=device,
                manager_name=MAIN_CACHE_NAME if prefix else name,
                **_compressed_kvargs_for_ratio(compressed_kvargs, ratio),
            )
            compressed_cache.allocatable_max_num_blocks = cap
            if MAIN_CACHE_NAME in cache_dict:
                ring_key = _deepseek_v4_main_cache_name_for_ratio(ratio)
            else:
                # A PP stage with only compressed layers uses its first live
                # ring as main. Keep the prefix stream name stable across stages.
                ring_key = MAIN_CACHE_NAME
                if not prefix:
                    name = "compressed"
            cache_dict[ring_key] = sliding_cache
            cache_dict[name] = compressed_cache

        prefix_cache = cache_dict.get("compressed_1")
        if isinstance(prefix_cache, DeepSeekV41PrefixCache):
            prefix_cache.init_windows(cache_dict, args.models)

        cache_managers = None
        if torch.distributed.get_rank() == 0:
            cache_managers = []
            for i in range(args.infer.dp_size):
                common = dict(
                    num_hot_req=num_hot_req,
                    max_seq_len=args.infer.max_seq_len,
                    dp_rank=i,
                    mtp_size=args.infer.mtp_size,
                )
                managers: dict[str, KVCacheManagerBase] = {
                    ring_name: DeepSeekV4SlidingKVCacheManager(
                        num_hot_req,
                        **common,
                        block_size=sliding_block_size,
                        manager_name=ring_name,
                        window_size=sliding_block_size,
                    ),
                }
                if prefix:
                    managers[MAIN_CACHE_NAME] = DeepSeekV41PrefixManager(
                        compressed_num_blocks_by_ratio[1],
                        **common,
                        enable_prefix_caching=True,
                        block_size=prefix_span,
                        min_prefill_tokens=int(save_windows),
                    )
                else:
                    for ratio, count in compressed_num_blocks_by_ratio.items():
                        name = _deepseek_v4_compressed_cache_name(ratio)
                        managers[name] = DeepSeekV4CompressedKVCacheManager(
                            count,
                            **common,
                            block_size=compressed_block_size,
                            manager_name=name,
                            compress_ratio=ratio,
                        )
                cache_managers.append(managers)

        return CacheBuildBundle(
            cache_type=args.infer.cache_type,
            cache_dict=cache_dict,
            cache_managers=cache_managers,
        )

    raise ValueError(f"Unknown cache type {args.infer.cache_type}")
