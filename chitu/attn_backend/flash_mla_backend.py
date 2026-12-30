# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import Optional
from typing_extensions import override
from logging import getLogger

import torch
import torch.distributed as dist

from chitu.attn_backend.triton_attn_backend import TritonAttnBackend
from chitu.batched_seq_len import BatchedSeqLenDelta, BatchedSeqLenDeltaView
from chitu.kv_cache import KVCacheAccessor, PagedKVCacheAccessor
from chitu.ops import (
    append_to_paged_kv_cache,
    convert_req_index_to_global_ragged_index,
    dsa_fp8_paged_kvcache_read_dequant,
    read_from_paged_kv_cache,
)
from chitu.utils import ceil_div
from chitu.distributed.parallel_state import get_dp_size
from chitu.device_type import has_accelerator, is_hygon, is_muxi
from chitu.static_tensor import StaticTensor

from chitu.optdep import flash_mla

if flash_mla and has_accelerator():
    try:
        from flash_mla.flash_mla_interface import FlashMLASchedMeta

        has_flash_mla_sched_meta = True
    except ImportError:
        FlashMLASchedMeta = None
        has_flash_mla_sched_meta = False
    from chitu.ops.triton_ops import (
        build_dsv4_mtp_sliding_window_global_indices_triton,
        convert_req_index_to_global_paged_index_triton,
        fused_append_and_convert_paged_kv_cache,
        quant_pertoken_kvcache_dsa,
    )

    has_flash_mla_e5m2 = has_flash_mla_sched_meta and hasattr(
        flash_mla, "flash_mla_with_kvcache_fp8_e5m2_dense"
    )
else:
    has_flash_mla_sched_meta = False
    has_flash_mla_e5m2 = False


logger = getLogger(__name__)

_DEEPSEEK_V4_FLASHMLA_TOKEN_BYTES = 584
_FP8_DTYPE = getattr(torch, "float8_e4m3fn", None)


def _is_deepseek_v4_flashmla_packed_cache(kv_cache: torch.Tensor) -> bool:
    return (
        kv_cache.dtype == torch.uint8
        and kv_cache.ndim >= 3
        and kv_cache.shape[-1] == _DEEPSEEK_V4_FLASHMLA_TOKEN_BYTES
    )


def _append_deepseek_v4_flashmla_paged_cache(
    kv_cache: torch.Tensor,
    block_table: Optional[torch.Tensor],
    values: torch.Tensor,
    positions: torch.Tensor,
    seq_ids: torch.Tensor,
    *,
    window_size: Optional[int] = None,
    valid_mask: Optional[torch.Tensor] = None,
) -> bool:
    if not _is_deepseek_v4_flashmla_packed_cache(kv_cache):
        return False
    if block_table is None:
        raise RuntimeError("DeepSeek-V4 FlashMLA packed cache requires paged KV cache")

    from chitu.ops.triton_ops import append_to_paged_kv_cache_flashmla_dsv4

    append_to_paged_kv_cache_flashmla_dsv4(
        kv_cache,
        block_table,
        values,
        positions,
        seq_ids,
        window_size=window_size,
        valid_mask=valid_mask,
    )
    return True


def _read_deepseek_v4_flashmla_paged_cache(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_ids: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    if _FP8_DTYPE is None:
        raise RuntimeError("DeepSeek-V4 FlashMLA packed cache requires FP8 support")
    if kv_cache.dim() == 4:
        assert kv_cache.shape[-2] == 1
        kv_cache = kv_cache.squeeze(-2)

    positions = positions.to(device=kv_cache.device, dtype=torch.long)
    seq_ids = seq_ids.to(device=kv_cache.device, dtype=torch.long)
    if positions.ndim == 1:
        positions = positions.unsqueeze(0).expand(seq_ids.numel(), -1)
    if seq_ids.ndim == 1:
        seq_ids = seq_ids.unsqueeze(1).expand_as(positions)

    out_shape = positions.shape
    positions_flat = positions.reshape(-1)
    seq_ids_flat = seq_ids.reshape(-1)
    if positions_flat.numel() == 0:
        return torch.empty(
            *out_shape,
            512,
            dtype=torch.bfloat16,
            device=kv_cache.device,
        )

    page_size = kv_cache.shape[1]
    block_ids = block_table[seq_ids_flat, positions_flat // page_size].to(torch.long)
    pos_in_block = positions_flat % page_size
    flat = kv_cache.reshape(-1)
    block_base = block_ids * kv_cache.stride(0)
    token_base = block_base + pos_in_block * 576
    scale_base = block_base + page_size * 576 + pos_in_block * 8

    nope_offsets = token_base.unsqueeze(1) + torch.arange(
        448, device=kv_cache.device, dtype=torch.long
    )
    nope = flat[nope_offsets].contiguous().view(_FP8_DTYPE).to(torch.float32)

    scale_offsets = scale_base.unsqueeze(1) + torch.arange(
        7, device=kv_cache.device, dtype=torch.long
    )
    exponents = flat[scale_offsets].to(torch.float32) - 127.0
    scales = torch.exp2(exponents).unsqueeze(-1)
    nope = (nope.view(-1, 7, 64) * scales).reshape(-1, 448).to(torch.bfloat16)

    rope_offsets = (
        token_base.unsqueeze(1)
        + 448
        + torch.arange(128, device=kv_cache.device, dtype=torch.long)
    )
    rope = flat[rope_offsets].contiguous().view(torch.bfloat16).reshape(-1, 64)
    return torch.cat([nope, rope], dim=-1).reshape(*out_shape, 512)


def merged_q_nope_pe_view(
    q_nope: torch.Tensor, q_pe: torch.Tensor
) -> Optional[torch.Tensor]:
    """返回 `q_nope`/`q_pe` 的合并且无需拷贝的视图；不满足条件时返回 None。

    FlashMLA 需要 `[rows, h, d_nope + d_pe]` 的连续 query。如果调用方
    已经把两者写进同一个预分配 buffer，这里直接给出视图，省掉每层 `torch.cat`。
    """
    if q_nope.dtype != q_pe.dtype:
        return None
    if q_nope.dim() != 3 or q_pe.dim() != 3:
        return None
    if q_nope.shape[:2] != q_pe.shape[:2]:
        return None
    if q_nope.stride() != q_pe.stride() or q_nope.stride(-1) != 1:
        return None
    if q_nope.untyped_storage().data_ptr() != q_pe.untyped_storage().data_ptr():
        return None

    d_nope = q_nope.shape[-1]
    total = d_nope + q_pe.shape[-1]
    # 两个视图必须相邻，且每个 head 的跨度正好等于合并后的宽度。
    if q_pe.storage_offset() != q_nope.storage_offset() + d_nope:
        return None
    if q_nope.stride(1) != total:
        return None

    merged = q_nope.as_strided(
        (q_nope.shape[0], q_nope.shape[1], total),
        (q_nope.stride(0), q_nope.stride(1), 1),
    )
    return merged if merged.is_contiguous() else None


def _merge_q_nope_pe(q_nope: torch.Tensor, q_pe: torch.Tensor) -> torch.Tensor:
    merged = merged_q_nope_pe_view(q_nope, q_pe)
    return merged if merged is not None else torch.cat((q_nope, q_pe), dim=-1)


class FlashMLABackend(TritonAttnBackend):
    def __init__(
        self,
        *,
        qk_nope_head_dim: Optional[int] = None,
        index_topk: Optional[int] = None,
        use_fp8: Optional[bool] = False,
    ):
        super().__init__(qk_nope_head_dim=qk_nope_head_dim)

        self.mtp_size = self.args.infer.mtp_size
        self.kv_heads = 1
        self.supports_dsv4_mtp_slidingwindow_index_fusion = True
        self._padded_attn_sink_cache: dict[
            tuple[int, torch.device, torch.dtype, int], torch.Tensor
        ] = {}
        assert has_accelerator(), "FlashMLA backend only supports cuda"

        if hasattr(flash_mla, "flash_mla_sparse_fwd"):
            self.sparse_attn_supported = True
            arch_major, arch_minor = torch.cuda.get_device_capability()
            if is_hygon():
                self.sparse_attn_unsupported_h_q_set = set(range(17, 64)).union(
                    range(65, 128)
                )
            elif is_muxi():
                # MetaX's MACA port of flash_mla behaves like Hopper: the sparse
                # kernel only supports h_q in {64, 128} (verified on C500; 16/32
                # fail with cudaGetLastError). MetaX reports compute capability
                # (8, 0), so it must be detected by platform instead of arch.
                # Other head counts are padded up by pad_h_q().
                self.sparse_attn_unsupported_h_q_set = set(range(1, 64)).union(
                    range(65, 128)
                )
            else:
                if arch_major in (9, 10):
                    # Hopper and Blackwell sparse kernels support 64/128 heads.
                    self.sparse_attn_unsupported_h_q_set = set(range(1, 64)).union(
                        range(65, 128)
                    )
                else:
                    raise NotImplementedError(
                        "FlashMLA backend only supports Hopper (sm9x) and Blackwell (sm10x)"
                    )
        else:
            self.sparse_attn_supported = False

        self.local_n_heads = self.args.models.n_heads // self.args.infer.tp_size

        # flash_mla metadata
        self.metadata_prefill = None
        self.metadata_decode = None
        self._compact_metadata: dict = {}
        self.num_splits = None
        # 海光使用旧版 FlashMLA：prefill 与 decode 的 num_splits 需分别保存；decode 侧走 CUDA graph 静态缓冲
        self.num_splits_prefill = None
        # 新版 FlashMLA 使用 FlashMLASchedMeta，旧版使用 StaticTensor
        if has_flash_mla_sched_meta:
            self.hygon_metadata_decode: Optional[FlashMLASchedMeta] = None
        else:
            self.hygon_metadata_decode: Optional[StaticTensor] = None
        self.hygon_num_splits_decode: Optional[StaticTensor] = None  # 旧版需要

        self.softmax_scale = None

        # DSA
        self.index_topk = (
            getattr(self.args.models, "index_topk", None)
            if index_topk is None
            else index_topk
        )
        self.sparse_split_q_supported = (
            hasattr(flash_mla, "flash_mla_sparse_fwd_split_q")
            and self.local_n_heads == 64
            and self.args.models.kv_lora_rank == 512
            and self.args.models.qk_rope_head_dim == 64
            and self.index_topk == 2048
        )

        # get quant config
        # Import lazily to avoid an import cycle during module initialization:
        # attn_backend -> flash_mla_backend -> kv_cache.registry -> chitu.models
        # -> model_deepseek_v3 -> model -> attn_backend.
        from chitu.kv_cache.registry import kv_cache_quant_type_for_key

        kv_quant = getattr(self.args.models, "kv_quant", None)
        kv_lora_quant_type = kv_cache_quant_type_for_key(kv_quant, "kv_lora")
        self.use_fp8_cache = (
            kv_lora_quant_type == "fp8_pertoken_dsa"
            if kv_lora_quant_type is not None
            else use_fp8
        )
        self.use_e5m2_cache = kv_lora_quant_type == "fp8_e5m2"

        if self.use_e5m2_cache:
            if not is_hygon():
                raise NotImplementedError("fp8_e5m2 FlashMLA is Hygon-only")
            if not has_flash_mla_e5m2:
                raise RuntimeError(
                    "fp8_e5m2 KV cache requires "
                    "flash_mla_with_kvcache_fp8_e5m2_dense"
                )
            if self.args.infer.cache_type != "paged":
                raise NotImplementedError("fp8_e5m2 KV cache requires paged cache")
            if self.index_topk is not None:
                raise NotImplementedError("fp8_e5m2 only supports dense MLA")
            if self.mtp_size != 1:
                raise NotImplementedError("fp8_e5m2 only supports classic decode")
            if not (
                self.local_n_heads == 8
                and self.args.models.kv_lora_rank == 512
                and self.args.models.qk_rope_head_dim == 64
            ):
                raise NotImplementedError(
                    "fp8_e5m2 FlashMLA requires h_q=8 and a 512+64 latent KV"
                )

        if self.use_fp8_cache and is_muxi():
            raise NotImplementedError(
                "The version of flashmla on this platform does not support FP8"
            )
        self.sparse_fp8_split_q_supported = (
            self.use_fp8_cache
            and is_hygon()
            and has_flash_mla_sched_meta
            and hasattr(flash_mla, "flash_mla_with_kvcache_fp8_split_q")
            and self.local_n_heads == 64
            and self.args.models.kv_lora_rank == 512
            and self.args.models.qk_rope_head_dim == 64
            and self.index_topk == 2048
        )
        # 非 split-q 的 decode 入口会把 q_nope/q_pe 合成一个连续 tensor，
        # 模型可以复用一块预分配 buffer，省掉每层 torch.cat。
        self.prefers_merged_q_nope_pe = not self.use_e5m2_cache and (
            not self.sparse_fp8_split_q_supported
            if self.use_fp8_cache
            else not self.sparse_split_q_supported
        )

        logger.info(
            f"FlashMLA backend initialized with topk={self.index_topk}, "
            f"use_fp8_cache={self.use_fp8_cache}, "
            f"use_e5m2_cache={self.use_e5m2_cache}, "
            f"sparse_split_q={self.sparse_split_q_supported}"
        )

    # TODO: padding indices could be done in triton kernel
    def pad_indices(self, topk_indices: torch.Tensor):
        # FlashMLA sparse kernels require the topk width to be aligned to 128,
        # and the metadata is built with topk=index_topk, so the width must also
        # be at least index_topk. This method is a no-op when neither is needed,
        # callers should always call it instead of duplicating the condition.
        topk_alignment = 128
        current_width = topk_indices.size(-1)
        target_width = max(current_width, self.index_topk or 0)
        padded_width = ceil_div(target_width, topk_alignment) * topk_alignment
        if current_width == padded_width:
            return topk_indices.contiguous()
        indices_padded = torch.full(
            (*topk_indices.shape[:-1], padded_width),
            -1,
            device=topk_indices.device,
            dtype=topk_indices.dtype,
        )
        indices_padded[..., : topk_indices.size(-1)].copy_(
            topk_indices, non_blocking=True
        )
        return indices_padded

    @override
    def decode_op_supports_mtp(self) -> bool:
        # The E5M2 dense kernel only supports classic single-token decode.
        return not self.use_e5m2_cache

    @override
    def decode_supports_prepare_in_graph(self) -> bool:
        # `prepare_metadata_for_decode` is capture-safe exactly when the plan it
        # hands the kernel is not a plan *of that phase's lengths*: the kernel
        # has to (re)build it from the device-side lengths on every replay. That
        # is what the `FlashMLASchedMeta` interface does -- `get_mla_metadata()`
        # takes no arguments and returns an empty plan object that the first
        # `flash_mla_with_kvcache` fills in from the device `cache_seqlens`.
        # Nvidia has always shipped it, and so does Hygon's FlashMLA. The older
        # host-planning interface that Hygon and Muxi may still get instead is a
        # plan *of those seqlens*, rebuilt per phase, which a capture would
        # bake. Muxi is left out because its package has not been checked.
        if self.use_e5m2_cache:
            return False
        if is_hygon():
            return has_flash_mla_sched_meta
        return not is_muxi()

    def convert_indices_ragged_torch(
        self,
        topk_indices,
        seq_len_delta,
        causal=True,
        format="ragged",
    ):
        if format == "paged":
            raise NotImplementedError()
        topk_indices = topk_indices.to(torch.int32)
        for i in range(1, seq_len_delta.delta_prefix_lens_tensor_device.shape[0]):
            this_seq_indices = topk_indices[
                seq_len_delta.delta_prefix_lens_tensor_device[
                    i - 1
                ] : seq_len_delta.delta_prefix_lens_tensor_device[i]
            ]

            if not causal:
                # mask the topk_indices that larger than the current KV length
                this_seq_indices_mask = (this_seq_indices < 0) | (
                    this_seq_indices >= seq_len_delta.new.lens_tensor_device[i - 1]
                )
            else:
                # causal: for each query, cannot access the KVs of their subsequent tokens
                # mask the topk_indices that larger than q's indices
                this_q_indices = (
                    torch.arange(
                        seq_len_delta.old.lens_tensor_device[i - 1],
                        seq_len_delta.new.lens_tensor_device[i - 1],
                        dtype=torch.int32,
                        device=topk_indices.device,
                    )
                    .unsqueeze(1)
                    .expand(this_seq_indices.shape)
                )

                this_seq_indices_mask = this_seq_indices > this_q_indices

            this_seq_indices.add_(
                seq_len_delta.new.prefix_lens_tensor_device[i - 1]
            ).masked_fill_(this_seq_indices_mask, -1)

        # pad indices to index_topk / 128-alignment when not enough indices
        topk_indices = self.pad_indices(topk_indices)

        return topk_indices

    # TODO: construct a metadata class?
    # NOTE: shape after converting: [s_q_total, 1, topk]
    def convert_indices_paged_triton(
        self,
        topk_indices,
        seq_len_delta: BatchedSeqLenDelta | BatchedSeqLenDeltaView,
        block_table=None,
        block_size=64,
        causal=False,
        format="paged",
    ):
        if format == "paged":
            assert (
                block_table is not None
            ), "Converting indices with triton in paged format requires block_table"
            if (
                not causal
            ):  # not causal, the upper bound of indices for each query is the s_kv of the req
                req_id = seq_len_delta.delta_seq_ids_tensor_device
                upper_idx_bound_per_token = seq_len_delta.new.lens_tensor_device[
                    seq_len_delta.delta_seq_ids_tensor_device
                ]
            else:  # causal, the upper bound of indices is the correpsonding position_idx
                req_id = seq_len_delta.delta_seq_ids_tensor_device
                upper_idx_bound_per_token = (
                    seq_len_delta.delta_position_ids_tensor_device + 1
                )
            # pad indices to index_topk / 128-alignment when not enough indices
            topk_indices = self.pad_indices(topk_indices)

            topk_indices = convert_req_index_to_global_paged_index_triton(
                req_id,
                block_table,
                topk_indices,
                upper_idx_bound_per_token,
                BLOCK_SIZE=block_size,
                NUM_TOPK_TOKENS=topk_indices.size(-1),
            )
            return topk_indices
        else:
            raise NotImplementedError(
                "Converting indices with triton in ragged format is not supported yet"
            )

    def convert_indices_ragged(
        self,
        topk_indices,
        seq_len_delta: BatchedSeqLenDelta | BatchedSeqLenDeltaView,
        causal=True,
        format="ragged",
    ):
        if format == "paged":
            raise NotImplementedError()
        topk_indices = self.pad_indices(topk_indices)

        req_id = seq_len_delta.delta_seq_ids_tensor_device
        position_id = seq_len_delta.delta_position_ids_tensor_device

        return convert_req_index_to_global_ragged_index(
            req_id,
            position_id,
            seq_len_delta.new.prefix_lens_tensor_device,
            seq_len_delta.new.lens_tensor_device,
            topk_indices.to(torch.int32),
            causal=causal,
            num_topk_tokens=topk_indices.size(-1),
        )

    def pad_h_q(
        self,
        q: torch.Tensor,
        num_tokens,
        local_h_q,
    ):
        if not self.sparse_attn_supported:
            raise NotImplementedError(
                "The installed version of flash_mla dose not support sparse attention"
            )
        if local_h_q in self.sparse_attn_unsupported_h_q_set:
            assert len(q.shape) == 3
            padded_h_q = local_h_q + 1
            while padded_h_q in self.sparse_attn_unsupported_h_q_set:
                padded_h_q += 1
            q_padded = q.new_empty((num_tokens, padded_h_q, q.shape[2]))
            q_padded[:, :local_h_q, :] = q
            q = q_padded
        return q

    def pad_attn_sink(
        self,
        attn_sink: torch.Tensor,
        padded_h_q: int,
        local_h_q: int,
    ) -> torch.Tensor:
        if attn_sink.numel() == padded_h_q:
            return attn_sink
        key = (attn_sink.data_ptr(), attn_sink.device, attn_sink.dtype, int(padded_h_q))
        cached = self._padded_attn_sink_cache.get(key)
        if cached is None or cached.shape[0] != padded_h_q:
            cached = attn_sink.new_full((padded_h_q,), float("-inf"))
            cached[:local_h_q] = attn_sink
            self._padded_attn_sink_cache[key] = cached
        return cached

    def flashmla_dense_fwd_bf16(
        self,
        q,
        kv_lora_k_pe,
        block_table,
        seq_len_delta: BatchedSeqLenDelta | BatchedSeqLenDeltaView,
        softmax_scale,
    ):
        bsz = seq_len_delta.batch_size
        s_q = 1 if seq_len_delta.is_classic_decoding else self.mtp_size
        q = q.view(bsz, s_q, q.shape[-2], q.shape[-1])
        if bsz == 0:
            return torch.empty(0, q.shape[-2], 512, dtype=q.dtype, device=q.device)
        if is_hygon() or is_muxi():
            if has_flash_mla_sched_meta:
                # 新版 FlashMLA 接口：直接使用 FlashMLASchedMeta
                assert self.hygon_metadata_decode is not None, (
                    "Hygon FlashMLA requires prepare_metadata_for_decode() before dense decode; "
                    "lazy get_mla_metadata() is not supported."
                )
                output, _ = flash_mla.flash_mla_with_kvcache(
                    q=q,
                    k_cache=kv_lora_k_pe.unsqueeze(2),
                    block_table=block_table,
                    head_dim_v=512,
                    cache_seqlens=seq_len_delta.new.lens_tensor_device,
                    tile_scheduler_metadata=self.hygon_metadata_decode,
                    num_splits=None,  # 新版接口使用 None
                    causal=(False if s_q == 1 else True),
                    softmax_scale=softmax_scale,
                )
            else:
                # 旧版 FlashMLA 接口：使用 StaticTensor
                assert (
                    self.hygon_metadata_decode is not None
                    and self.hygon_num_splits_decode is not None
                ), (
                    "Hygon FlashMLA requires prepare_metadata_for_decode() before dense decode; "
                    "lazy get_mla_metadata() is not supported."
                )
                output, _ = flash_mla.flash_mla_with_kvcache(
                    q,
                    kv_lora_k_pe.unsqueeze(2),
                    block_table,
                    seq_len_delta.new.lens_tensor_device,
                    512,
                    self.hygon_metadata_decode.get(),
                    self.hygon_num_splits_decode.get(),
                    causal=s_q > 1,
                    softmax_scale=softmax_scale,
                )
        else:
            # 确保 decode 元数据已初始化（开启prefix caching后warmup可能尚未调用 prepare_metadata_for_decode）
            if self.metadata_decode is None:
                self.metadata_decode, self.num_splits = flash_mla.get_mla_metadata()
            # 使用关键字参数调用以兼容新版 FlashMLA 接口，并显式传入 tile_scheduler_metadata
            # Don't pass `indices` here because it requires some new versions of FlashMLA
            output, _ = flash_mla.flash_mla_with_kvcache(
                q=q,
                k_cache=kv_lora_k_pe.unsqueeze(2),
                block_table=block_table,
                head_dim_v=512,
                cache_seqlens=seq_len_delta.new.lens_tensor_device,
                tile_scheduler_metadata=self.metadata_decode,
                num_splits=self.num_splits,
                causal=(False if s_q == 1 else True),
                softmax_scale=softmax_scale,
            )
        return output.view(bsz * s_q, output.shape[-2], output.shape[-1])

    def flashmla_dense_fwd_e5m2(
        self,
        q_nope,
        q_pe,
        kv_lora_k_pe,
        block_table,
        seq_len_delta,
        softmax_scale,
    ):
        if not seq_len_delta.is_classic_decoding:
            raise NotImplementedError(
                "fp8_e5m2 FlashMLA only supports classic s_q=1 decode"
            )
        if self.hygon_metadata_decode is None:
            raise RuntimeError(
                "prepare_metadata_for_decode() must run before fp8_e5m2 decode"
            )

        bsz = seq_len_delta.batch_size
        q = torch.cat([q_nope, q_pe], dim=-1).view(
            bsz, 1, q_nope.shape[-2], q_nope.shape[-1] + q_pe.shape[-1]
        )
        output, _ = flash_mla.flash_mla_with_kvcache_fp8_e5m2_dense(
            q=q,
            k_cache=kv_lora_k_pe.unsqueeze(2),
            block_table=block_table,
            cache_seqlens=seq_len_delta.new.lens_tensor_device,
            head_dim_v=512,
            tile_scheduler_metadata=self.hygon_metadata_decode,
            num_splits=None,
            softmax_scale=softmax_scale,
            causal=False,
        )
        return output.view(bsz, output.shape[-2], output.shape[-1])

    def flashmla_sparse_fwd_bf16(  # this kernel only supports mixed 1-batch forward
        self,
        q,  # [num_tokens, local_h_q, qk_nope_pe_dim]
        kv,
        softmax_scale=None,
        topk_indices: torch.Tensor = None,
        attn_sink: Optional[torch.Tensor] = None,
        topk_length: Optional[torch.Tensor] = None,
        return_lse: bool = False,
    ):
        assert (
            topk_indices is not None
        ), "flashmla_sparse_fwd_bf16 only support sparse attn"

        num_tokens, local_h_q, _ = q.shape

        q = self.pad_h_q(q, num_tokens, local_h_q)
        if attn_sink is not None:
            attn_sink = self.pad_attn_sink(attn_sink, q.shape[1], local_h_q)

        topk_indices = topk_indices.to(q.device)
        assert topk_indices.is_cuda, f"indices is on {topk_indices.device}"
        topk_indices = topk_indices.unsqueeze(1)  # add h_kv dim

        output, _, lse = flash_mla.flash_mla_sparse_fwd(
            q,
            kv.view(
                -1, 1, kv.shape[-1]
            ),  # ragged kv format(s_kv, h_kv, d) for flash_mla_sparse_fwd()
            topk_indices,
            sm_scale=softmax_scale,
            attn_sink=attn_sink,
            topk_length=topk_length,
        )

        output = output[:, :local_h_q, :]
        return (output, lse[:, :local_h_q]) if return_lse else output

    def flashmla_sparse_fwd_split_q_bf16(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv: torch.Tensor,
        softmax_scale,
        topk_indices: torch.Tensor,
        attn_sink: Optional[torch.Tensor] = None,
        topk_length: Optional[torch.Tensor] = None,
        return_lse: bool = False,
    ):
        output, _, lse = flash_mla.flash_mla_sparse_fwd_split_q(
            q_nope=q_nope,
            q_pe=q_pe,
            kv=kv.view(-1, 1, kv.shape[-1]),
            indices=topk_indices.to(q_nope.device).unsqueeze(1),
            sm_scale=softmax_scale,
            d_v=512,
            attn_sink=attn_sink,
            topk_length=topk_length,
        )
        return (output, lse) if return_lse else output

    def _update_local_paged_mla_kv(
        self,
        kv_cache,
        kv: torch.Tensor,
        seq_len_delta: BatchedSeqLenDelta,
    ) -> None:

        if self.use_fp8_cache:
            kv = quant_pertoken_kvcache_dsa(kv)
        super()._update_local_paged_mla_kv(kv_cache, kv, seq_len_delta)

    @override
    def mla_dcp_local(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        flash_indices: torch.Tensor,
        topk_length: torch.Tensor,
        softmax_scale=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return local attention and FP32 LSE for compact physical KV indices."""
        if q_nope.shape[0] == 0:
            return (
                q_nope.new_empty(q_nope.shape),  # o.shape = q_nope.shape
                q_nope.new_empty(q_nope.shape[:2], dtype=torch.float32),
            )

        # `index_topk` is clamped to `max_alloc_seq_len(max_seq_len)`, which can
        # produce a non-128-aligned width (e.g. 2047 at max_seq_len=2048).
        flash_indices = self.pad_indices(flash_indices)

        if softmax_scale is None:
            softmax_scale = (self.qk_nope_head_dim + q_pe.shape[-1]) ** -0.5

        if self.use_fp8_cache:
            q = self.pad_h_q(_merge_q_nope_pe(q_nope, q_pe), *q_nope.shape[:2])
            if has_flash_mla_sched_meta:
                # Compact rows have no cache_seqlens or topk_length. Within
                # one step the plan depends only on the shapes. The loop's
                # additional window can change the index width.
                key = (q.shape[:2], kv_cache.size(1), flash_indices.size(-1))
                if key not in self._compact_metadata:
                    self._compact_metadata[key], _ = flash_mla.get_mla_metadata()
                metadata = self._compact_metadata[key]
            else:
                metadata = (
                    self.hygon_metadata_decode if is_hygon() else self.metadata_decode
                )
            if metadata is None:
                raise RuntimeError("miss metadata to run FP8 attention")
            # Treat each query row as an independent single-token batch item.
            # -1 indices carry validity without changing shared scheduler metadata.
            output, lse = flash_mla.flash_mla_with_kvcache(
                q=q.unsqueeze(1),
                k_cache=kv_cache.unsqueeze(2),
                block_table=None,
                head_dim_v=512,
                cache_seqlens=None,
                tile_scheduler_metadata=metadata,
                num_splits=None,
                is_fp8_kvcache=True,
                indices=flash_indices.unsqueeze(1),
                softmax_scale=softmax_scale,
            )
            output = output[:, 0, : q_nope.shape[1]]
            lse = lse[:, : q_nope.shape[1], 0]
        elif (
            hasattr(flash_mla, "flash_mla_sparse_fwd_split_q")
            and q_nope.shape[1] == 64
            and q_nope.shape[-1] == 512
            and q_pe.shape[-1] == 64
            and flash_indices.shape[-1] == 2048
        ):
            output, lse = self.flashmla_sparse_fwd_split_q_bf16(
                q_nope,
                q_pe,
                kv_cache,
                softmax_scale,
                flash_indices,
                topk_length=topk_length,
                return_lse=True,
            )
        else:
            # NVIDIA FlashMLA has no split-Q entry point. Its sparse prefill
            # kernel accepts the concatenated 576-wide Q and the same topk_length,
            # so the DCP partial result is unchanged.
            output, lse = self.flashmla_sparse_fwd_bf16(
                _merge_q_nope_pe(q_nope, q_pe),
                kv_cache,
                softmax_scale,
                flash_indices,
                topk_length=topk_length,
                return_lse=True,
            )

        # A token with zero local KV contributes zero weight to distributed softmax.
        lse.masked_fill_(topk_length[:, None] == 0, -torch.inf)

        return output, lse

    def flashmla_sparse_fwd_fp8(  # fp8 attn forward
        self,
        q: torch.Tensor,  # [s_q, h_q, q_nope_pe_dim]
        paged_kv_fp8: torch.Tensor,  # paged_kv
        topk_indices: torch.Tensor,  # [s_q, topk], h_kv=1 dim is not required in flash_mla_with_kvcache()
        block_table: torch.Tensor,
        seq_len_delta: BatchedSeqLenDelta,
        softmax_scale,
        is_decode: bool = False,  # different batching strategies for prefill and decode
    ) -> torch.Tensor:
        num_tokens, local_h_q, d_q = q.shape

        q = self.pad_h_q(q, num_tokens, local_h_q)

        if not is_decode:  # mixed (prefill) batch: add batch_dim=1
            q = q.as_strided(
                (1, q.shape[0], q.shape[1], q.shape[2]),
                (0, q.stride(0), q.stride(1), q.stride(2)),
            )
            topk_indices = topk_indices.unsqueeze(0)
            cache_seqlens = seq_len_delta.new.lens_tensor_device.sum(
                0, keepdim=True, dtype=torch.int32
            )
            batch_block_table = block_table.view(1, -1)  # merged as one batch
        else:  # decode batch: reshape to [bsz, s_q, ...]
            s_q = 1 if seq_len_delta.is_classic_decoding else self.mtp_size
            assert num_tokens == s_q * seq_len_delta.batch_size
            q = q.view(seq_len_delta.batch_size, s_q, q.shape[-2], q.shape[-1])
            topk_indices = topk_indices.view(
                seq_len_delta.batch_size, s_q, topk_indices.shape[-1]
            )
            cache_seqlens = seq_len_delta.new.lens_tensor_device
            batch_block_table = block_table

        if is_hygon() or is_muxi():
            if has_flash_mla_sched_meta:
                # 新版 FlashMLA 接口
                metadata = (
                    self.hygon_metadata_decode if is_decode else self.metadata_prefill
                )
                num_splits = None  # 新版接口使用 None
            else:
                # 旧版 FlashMLA 接口
                metadata, num_splits = (
                    (
                        self.hygon_metadata_decode.get(),
                        self.hygon_num_splits_decode.get(),
                    )
                    if is_decode
                    else (self.metadata_prefill, self.num_splits_prefill)
                )
        else:
            metadata = self.metadata_decode if is_decode else self.metadata_prefill
            num_splits = self.num_splits

        output, _ = flash_mla.flash_mla_with_kvcache(
            q=q,
            k_cache=paged_kv_fp8.unsqueeze(2),
            block_table=batch_block_table,
            head_dim_v=512,
            cache_seqlens=cache_seqlens,
            tile_scheduler_metadata=metadata,
            num_splits=num_splits,
            is_fp8_kvcache=True,
            indices=topk_indices,
            softmax_scale=softmax_scale,
        )

        output = output.view(-1, output.shape[-2], output.shape[-1])
        return output[:, :local_h_q, :]

    def flashmla_sparse_fwd_split_q_fp8(
        self,
        q_nope: torch.Tensor,  # [num_tokens, 64, 512]
        q_pe: torch.Tensor,  # [num_tokens, 64, 64]
        paged_kv_fp8: torch.Tensor,
        topk_indices: torch.Tensor,
        block_table: torch.Tensor,
        seq_len_delta: BatchedSeqLenDelta,
        softmax_scale,
    ) -> torch.Tensor:
        bsz = seq_len_delta.batch_size
        s_q = 1 if seq_len_delta.is_classic_decoding else self.mtp_size
        q_nope = q_nope.unflatten(0, (bsz, s_q))
        q_pe = q_pe.unflatten(0, (bsz, s_q))
        topk_indices = topk_indices.unflatten(0, (bsz, s_q))

        output, _ = flash_mla.flash_mla_with_kvcache_fp8_split_q(
            q_nope=q_nope,
            q_pe=q_pe,
            k_cache=paged_kv_fp8.unsqueeze(2),
            block_table=block_table,
            head_dim_v=512,
            cache_seqlens=seq_len_delta.new.lens_tensor_device,
            tile_scheduler_metadata=self.hygon_metadata_decode,
            num_splits=None,
            is_fp8_kvcache=True,
            indices=topk_indices,
            softmax_scale=softmax_scale,
        )
        return output.flatten(0, 1)

    @override
    def csa_hca_prefill_ragged_qkvo(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        softmax_scale: float,
        *,
        compress_ratio: Optional[int] = None,
    ) -> torch.Tensor:
        if q.dim() == 4 and q.size(0) == 1:
            q = q.squeeze(0)
        if kv.dim() == 2:
            kv = kv.unsqueeze(1)
        elif kv.dim() == 3 and kv.size(1) != 1:
            raise ValueError(
                f"DeepSeek-V4 FlashMLA prefill expects kv [S, 1, D], got {kv.shape}"
            )
        if topk_idxs.dim() == 3 and topk_idxs.size(0) == 1:
            topk_idxs = topk_idxs.squeeze(0)

        topk_idxs, topk_length = self._csa_hca_prepare_flash_mla_indices(
            topk_idxs.to(torch.int32)
        )
        output = self.flashmla_sparse_fwd_bf16(
            q,
            kv,
            softmax_scale=softmax_scale,
            topk_indices=topk_idxs,
            attn_sink=attn_sink,
            topk_length=topk_length,
        )
        return output

    def _csa_hca_cache_as_flash_mla_k_cache(
        self,
        cache_accessor: PagedKVCacheAccessor,
        cache_key: str,
    ) -> torch.Tensor:
        cache = cache_accessor.kv[cache_key]
        if cache.dim() not in (3, 4):
            raise ValueError(
                f"DeepSeek-V4 FlashMLA cache must be 3D/4D, got {cache.shape}"
            )
        if cache.dtype != torch.uint8:
            raise ValueError(
                f"DeepSeek-V4 FlashMLA cache must be torch.uint8, got {cache.dtype}"
            )
        if cache.dim() == 4:
            if cache.shape[-2] != 1:
                raise ValueError(
                    "DeepSeek-V4 FlashMLA cache h_kv dim must be 1, "
                    f"got {cache.shape}"
                )
            return cache
        return cache.unsqueeze(2)

    def _csa_hca_prepare_flash_mla_indices(
        self,
        indices: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        topk_length = (indices >= 0).sum(dim=-1).to(torch.int32)
        if topk_length.dim() > 1 and topk_length.shape[-1] == 1:
            topk_length = topk_length.squeeze(-1)
        topk_length = topk_length.contiguous()
        topk = indices.shape[-1]
        # FlashMLA sparse DSV4 uses 128-wide topk rows across prefill/decode.
        topk_alignment = 128
        padded_topk = ceil_div(topk, topk_alignment) * topk_alignment
        if padded_topk != topk:
            padded = indices.new_full((*indices.shape[:-1], padded_topk), -1)
            padded[..., :topk] = indices
            indices = padded
        return indices.contiguous(), topk_length

    def _read_dsv4_cache_flat(
        self,
        cache_accessor: KVCacheAccessor,
        cache_key: str,
        cache_slots: torch.Tensor,
        cache_seq_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        head_dim: int,
        dtype: torch.dtype,
        window_size: Optional[int] = None,
    ) -> torch.Tensor:
        cache = cache_accessor.kv[cache_key]
        if isinstance(cache_accessor, PagedKVCacheAccessor) and (
            _is_deepseek_v4_flashmla_packed_cache(cache)
        ):
            positions = positions.to(device=cache.device, dtype=torch.long)
            if window_size is not None:
                positions = positions % int(window_size)
            if positions.numel() == 0:
                return torch.empty(0, head_dim, dtype=dtype, device=cache.device)
            return _read_deepseek_v4_flashmla_paged_cache(
                cache,
                cache_accessor.block_table,
                cache_seq_ids.to(device=cache.device, dtype=torch.long),
                positions.unsqueeze(1),
            ).squeeze(1)
        return super()._read_dsv4_cache_flat(
            cache_accessor,
            cache_key,
            cache_slots,
            cache_seq_ids,
            positions,
            head_dim=head_dim,
            dtype=dtype,
            window_size=window_size,
        )

    def _write_dsv4_sliding_cache_flat(
        self,
        cache_accessor: KVCacheAccessor,
        cache_slots: torch.Tensor,
        cache_seq_ids: torch.Tensor,
        positions: torch.Tensor,
        values: torch.Tensor,
        *,
        window_size: int,
    ):
        cache = cache_accessor.kv["sliding_window"]
        if isinstance(cache_accessor, PagedKVCacheAccessor) and (
            _is_deepseek_v4_flashmla_packed_cache(cache)
        ):
            _append_deepseek_v4_flashmla_paged_cache(
                cache,
                cache_accessor.block_table,
                values,
                positions,
                cache_seq_ids,
                window_size=window_size,
            )
            return
        return super()._write_dsv4_sliding_cache_flat(
            cache_accessor,
            cache_slots,
            cache_seq_ids,
            positions,
            values,
            window_size=window_size,
        )

    def _csa_hca_global_kvcache_indices(
        self,
        cache_accessor: PagedKVCacheAccessor,
        cache_key: str,
        local_indices: torch.Tensor,
        *,
        cache_seq_ids: Optional[torch.Tensor],
        upper_idx_bound_per_token: torch.Tensor,
        return_topk_length: bool = True,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if cache_seq_ids is None:
            raise ValueError("DeepSeek-V4 FlashMLA decode requires cache_seq_ids")
        indices = (
            local_indices
            if local_indices.dtype == torch.int32
            else local_indices.to(torch.int32)
        )
        topk = indices.shape[-1]
        # FlashMLA sparse DSV4 and the Triton converter both use 128-wide rows.
        padded_topk = ceil_div(topk, 128) * 128
        if padded_topk != topk:
            padded = indices.new_full((*indices.shape[:-1], padded_topk), -1)
            padded[..., :topk] = indices
            indices = padded

        row_shape = indices.shape[:-1]
        flat_indices = indices.contiguous().view(-1, padded_topk)

        seq_ids = cache_seq_ids
        if seq_ids.device != indices.device or seq_ids.dtype != torch.int32:
            seq_ids = seq_ids.to(device=indices.device, dtype=torch.int32)
        while seq_ids.dim() < len(row_shape):
            seq_ids = seq_ids.unsqueeze(-1)
        seq_ids = seq_ids.expand(row_shape).contiguous().view(-1)

        upper = upper_idx_bound_per_token
        if upper.device != indices.device or upper.dtype != torch.int32:
            upper = upper.to(device=indices.device, dtype=torch.int32)
        while upper.dim() < len(row_shape):
            upper = upper.unsqueeze(-1)
        upper = upper.expand(row_shape).contiguous().view(-1)

        cache = cache_accessor.kv[cache_key]
        block_table = cache_accessor.block_table
        if block_table.device != indices.device or block_table.dtype != torch.int32:
            block_table = block_table.to(device=indices.device, dtype=torch.int32)
        block_size = cache.shape[1]
        flat_global_indices = convert_req_index_to_global_paged_index_triton(
            seq_ids,
            block_table,
            flat_indices,
            upper,
            BLOCK_SIZE=block_size,
            NUM_TOPK_TOKENS=padded_topk,
        )
        global_indices = flat_global_indices.view(*row_shape, padded_topk)
        topk_length = None
        if return_topk_length:
            topk_length = (global_indices >= 0).sum(dim=-1).to(torch.int32)
            if topk_length.dim() > 1 and topk_length.shape[-1] == 1:
                topk_length = topk_length.squeeze(-1)
        return (
            global_indices.contiguous(),
            topk_length.contiguous() if topk_length is not None else None,
        )

    @override
    def csa_hca_decode(
        self,
        q: torch.Tensor,
        slidingwindow_cache: PagedKVCacheAccessor,
        attn_sink: torch.Tensor,
        slidingwindow_topk_idxs: torch.Tensor,
        softmax_scale: float,
        *,
        current_kv: Optional[torch.Tensor] = None,
        compressed_cache: Optional[PagedKVCacheAccessor] = None,
        compressed_topk_idxs: Optional[torch.Tensor] = None,
        split_offset: Optional[int] = None,
        start_positions: torch.Tensor,
        cache_slots: Optional[torch.Tensor] = None,
        cache_seq_ids: Optional[torch.Tensor] = None,
        window_size: Optional[int] = None,
        physical_window_size: Optional[int] = None,
        compress_ratio: Optional[int] = None,
    ) -> torch.Tensor:
        if not isinstance(slidingwindow_cache, PagedKVCacheAccessor):
            raise TypeError(
                "DeepSeek-V4 FlashMLA decode requires PagedKVCacheAccessor "
                f"for slidingwindow_cache, got {type(slidingwindow_cache)}"
            )
        if compressed_cache is not None and not isinstance(
            compressed_cache, PagedKVCacheAccessor
        ):
            raise TypeError(
                "DeepSeek-V4 FlashMLA decode requires PagedKVCacheAccessor "
                f"for compressed_cache, got {type(compressed_cache)}"
            )
        if q.dim() != 4:
            raise ValueError(f"DeepSeek-V4 FlashMLA decode expects 4D q, got {q.shape}")
        if is_hygon() or is_muxi():
            raise NotImplementedError("DeepSeek-V4 FlashMLA decode is CUDA-only")
        if cache_seq_ids is None:
            cache_seq_ids = cache_slots
        if window_size is None:
            window_size = slidingwindow_topk_idxs.size(-1)
        physical_window_size = int(
            physical_window_size
            if physical_window_size is not None
            else slidingwindow_cache.kv["sliding_window"].shape[1]
        )
        self._write_dsv4_decode_current_kv(
            slidingwindow_cache,
            current_kv,
            start_positions=start_positions,
            cache_slots=cache_slots,
            cache_seq_ids=cache_seq_ids,
            window_size=physical_window_size,
        )
        has_compressed = (
            compressed_cache is not None
            and compressed_topk_idxs is not None
            and compressed_topk_idxs.size(-1) > 0
        )

        slidingwindow_k_cache = self._csa_hca_cache_as_flash_mla_k_cache(
            slidingwindow_cache,
            "sliding_window",
        )

        slidingwindow_upper = torch.full_like(start_positions, physical_window_size)
        slidingwindow_indices, slidingwindow_topk_length = (
            self._csa_hca_global_kvcache_indices(
                slidingwindow_cache,
                "sliding_window",
                slidingwindow_topk_idxs,
                cache_seq_ids=cache_seq_ids,
                upper_idx_bound_per_token=slidingwindow_upper,
            )
        )

        compressed_k_cache = None
        compressed_indices = None
        compressed_topk_length = None
        if has_compressed:
            if compress_ratio is None:
                raise ValueError("compressed csa_hca_decode requires compress_ratio")
            assert compressed_cache is not None
            assert compressed_topk_idxs is not None
            compressed_k_cache = self._csa_hca_cache_as_flash_mla_k_cache(
                compressed_cache,
                "compressed",
            )
            compressed_upper = (start_positions + 1) // compress_ratio
            compressed_indices, compressed_topk_length = (
                self._csa_hca_global_kvcache_indices(
                    compressed_cache,
                    "compressed",
                    compressed_topk_idxs,
                    cache_seq_ids=cache_seq_ids,
                    upper_idx_bound_per_token=compressed_upper,
                )
            )

        metadata_decode, _ = flash_mla.get_mla_metadata()

        bsz, q_len, local_h_q, head_dim = q.shape
        q = self.pad_h_q(q.flatten(0, 1), bsz * q_len, local_h_q).view(
            bsz, q_len, -1, head_dim
        )
        attn_sink = self.pad_attn_sink(attn_sink, q.shape[-2], local_h_q)

        output, _ = flash_mla.flash_mla_with_kvcache(
            q=q,
            k_cache=slidingwindow_k_cache,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=q.shape[-1],
            tile_scheduler_metadata=metadata_decode,
            softmax_scale=softmax_scale,
            is_fp8_kvcache=True,
            indices=slidingwindow_indices,
            topk_length=slidingwindow_topk_length,
            attn_sink=attn_sink,
            extra_k_cache=compressed_k_cache,
            extra_indices_in_kvcache=compressed_indices,
            extra_topk_length=compressed_topk_length,
        )
        return output[:, :, :local_h_q, :].contiguous()

    @staticmethod
    def _compressed_pack_len(compressed_topk_idxs, compressed_len_bound):
        """Width of the packed compressed KV, as a host constant.

        `compressed_topk_idxs` holds positions in the compressed cache, so the
        buffer has to span the largest of them. Reading that maximum back to
        the host is a device-to-host copy, which a captured region forbids;
        `compressed_len_bound` is the caller's host-side upper bound on those
        indices (the length it used to build them), so a capture-capable
        caller passes it and this stays device-only. Without a bound the exact
        device maximum is used, which is what the eager path always did.
        """
        if compressed_len_bound is not None:
            return int(compressed_len_bound)
        valid = compressed_topk_idxs[compressed_topk_idxs >= 0]
        return int(valid.max().item()) + 1 if valid.numel() > 0 else 0

    @override
    def csa_hca_decode_mtp(
        self,
        q: torch.Tensor,
        slidingwindow_cache: PagedKVCacheAccessor,
        attn_sink: torch.Tensor,
        slidingwindow_topk_idxs: Optional[torch.Tensor],
        softmax_scale: float,
        *,
        current_kv: torch.Tensor,
        compressed_cache: Optional[PagedKVCacheAccessor] = None,
        compressed_topk_idxs: Optional[torch.Tensor] = None,
        start_positions: torch.Tensor,
        cache_slots: Optional[torch.Tensor] = None,
        cache_seq_ids: Optional[torch.Tensor] = None,
        window_size: Optional[int] = None,
        physical_window_size: Optional[int] = None,
        prewrite_current: bool = False,
        compress_ratio: Optional[int] = None,
        compressed_len_bound: Optional[int] = None,
    ) -> torch.Tensor:
        if not isinstance(slidingwindow_cache, PagedKVCacheAccessor):
            raise TypeError(
                "DeepSeek-V4 FlashMLA MTP decode requires PagedKVCacheAccessor "
                f"for slidingwindow_cache, got {type(slidingwindow_cache)}"
            )
        if compressed_cache is not None and not isinstance(
            compressed_cache, PagedKVCacheAccessor
        ):
            raise TypeError(
                "DeepSeek-V4 FlashMLA MTP decode requires PagedKVCacheAccessor "
                f"for compressed_cache, got {type(compressed_cache)}"
            )
        if q.dim() != 4:
            raise ValueError(
                f"DeepSeek-V4 FlashMLA MTP decode expects 4D q, got {q.shape}"
            )
        if current_kv.dim() != 3:
            raise ValueError(
                "DeepSeek-V4 FlashMLA MTP decode current_kv must be [B, S, D], "
                f"got {current_kv.shape}"
            )
        if is_hygon() or is_muxi():
            raise NotImplementedError("DeepSeek-V4 FlashMLA MTP decode is CUDA-only")
        if cache_slots is None:
            raise ValueError("csa_hca_decode_mtp requires cache_slots")
        if cache_seq_ids is None:
            cache_seq_ids = cache_slots
        if window_size is None:
            if slidingwindow_topk_idxs is None:
                raise ValueError(
                    "csa_hca_decode_mtp requires window_size when "
                    "slidingwindow_topk_idxs is fused"
                )
            window_size = slidingwindow_topk_idxs.size(-1)
        logical_window_size = int(window_size)
        physical_window_size = int(
            physical_window_size
            if physical_window_size is not None
            else slidingwindow_cache.kv["sliding_window"].shape[1]
        )

        bsz, q_len, local_h_q, head_dim = q.shape
        if current_kv.shape[:2] != (bsz, q_len):
            raise ValueError(
                "DeepSeek-V4 FlashMLA MTP decode current_kv must match q batch/seq, "
                f"got q={q.shape}, current_kv={current_kv.shape}"
            )
        device = q.device
        start_positions = start_positions.to(device=device, dtype=torch.long)
        cache_slots = cache_slots.to(device=device, dtype=torch.long)
        cache_seq_ids = cache_seq_ids.to(device=device, dtype=torch.long)

        slidingwindow_k_cache = self._csa_hca_cache_as_flash_mla_k_cache(
            slidingwindow_cache,
            "sliding_window",
        )
        if slidingwindow_topk_idxs is None:
            if not prewrite_current:
                raise ValueError(
                    "fused DeepSeek-V4 MTP sliding-window indices require "
                    "prewrite_current=True"
                )
            cache_seq_ids_i32 = cache_seq_ids
            if (
                cache_seq_ids_i32.device != device
                or cache_seq_ids_i32.dtype != torch.int32
            ):
                cache_seq_ids_i32 = cache_seq_ids_i32.to(
                    device=device, dtype=torch.int32
                )
            block_table = slidingwindow_cache.block_table
            if block_table.device != device or block_table.dtype != torch.int32:
                block_table = block_table.to(device=device, dtype=torch.int32)
            slidingwindow_indices = build_dsv4_mtp_sliding_window_global_indices_triton(
                cache_seq_ids_i32,
                block_table,
                start_positions,
                q_len=q_len,
                logical_window_size=logical_window_size,
                physical_window_size=physical_window_size,
                block_size=slidingwindow_cache.kv["sliding_window"].shape[1],
            )
        else:
            slidingwindow_upper = torch.full(
                slidingwindow_topk_idxs.shape[:-1],
                physical_window_size,
                device=device,
                dtype=torch.long,
            )
            slidingwindow_indices, _ = self._csa_hca_global_kvcache_indices(
                slidingwindow_cache,
                "sliding_window",
                slidingwindow_topk_idxs,
                cache_seq_ids=cache_seq_ids,
                upper_idx_bound_per_token=slidingwindow_upper,
                return_topk_length=False,
            )

        current_cols = torch.arange(q_len, device=device, dtype=torch.long)
        req_ids = (
            torch.arange(bsz, device=device, dtype=torch.long)
            .unsqueeze(1)
            .expand(bsz, q_len)
        )
        write_positions = start_positions.unsqueeze(1) + current_cols.unsqueeze(0)

        metadata_decode, _ = flash_mla.get_mla_metadata()
        q_padded = self.pad_h_q(q.flatten(0, 1), bsz * q_len, local_h_q).view(
            bsz, q_len, -1, head_dim
        )
        attn_sink = self.pad_attn_sink(attn_sink, q_padded.shape[-2], local_h_q)

        decode_rows = bsz * q_len
        q_flash = q_padded.reshape(decode_rows, 1, q_padded.shape[-2], head_dim)
        slidingwindow_indices_flash = slidingwindow_indices.reshape(
            decode_rows, 1, slidingwindow_indices.shape[-1]
        )

        if prewrite_current:
            self._write_dsv4_sliding_cache_flat(
                slidingwindow_cache,
                cache_slots[req_ids],
                cache_seq_ids[req_ids],
                write_positions,
                current_kv,
                window_size=physical_window_size,
            )

            compressed_k_cache = None
            compressed_indices = None
            if (
                compressed_cache is not None
                and compressed_topk_idxs is not None
                and compressed_topk_idxs.size(-1) > 0
            ):
                if compress_ratio is None:
                    raise ValueError(
                        "compressed csa_hca_decode_mtp requires compress_ratio"
                    )
                compressed_k_cache = self._csa_hca_cache_as_flash_mla_k_cache(
                    compressed_cache,
                    "compressed",
                )
                compressed_topk_idxs = compressed_topk_idxs.to(
                    device=device, dtype=torch.int32
                )
                compressed_upper = (
                    start_positions.unsqueeze(1) + current_cols.unsqueeze(0) + 1
                ) // int(compress_ratio)
                compressed_indices, _ = self._csa_hca_global_kvcache_indices(
                    compressed_cache,
                    "compressed",
                    compressed_topk_idxs,
                    cache_seq_ids=cache_seq_ids,
                    upper_idx_bound_per_token=compressed_upper,
                    return_topk_length=False,
                )

            compressed_indices_flash = (
                compressed_indices.reshape(decode_rows, 1, compressed_indices.shape[-1])
                if compressed_indices is not None
                else None
            )

            output, _ = flash_mla.flash_mla_with_kvcache(
                q=q_flash,
                k_cache=slidingwindow_k_cache,
                block_table=None,
                cache_seqlens=None,
                head_dim_v=q_flash.shape[-1],
                tile_scheduler_metadata=metadata_decode,
                softmax_scale=softmax_scale,
                is_fp8_kvcache=True,
                indices=slidingwindow_indices_flash,
                topk_length=None,
                attn_sink=attn_sink,
                extra_k_cache=compressed_k_cache,
                extra_indices_in_kvcache=compressed_indices_flash,
                extra_topk_length=None,
            )
            output = output.reshape(bsz, q_len, output.shape[-2], output.shape[-1])
            return output[:, :, :local_h_q, :].contiguous()

        compressed_topk_for_extra = None
        compressed_values = None
        if (
            compressed_cache is not None
            and compressed_topk_idxs is not None
            and compressed_topk_idxs.size(-1) > 0
        ):
            if compress_ratio is None:
                raise ValueError(
                    "compressed csa_hca_decode_mtp requires compress_ratio"
                )
            compressed_topk_idxs = compressed_topk_idxs.to(
                device=device, dtype=torch.long
            )
            max_compressed_len = self._compressed_pack_len(
                compressed_topk_idxs, compressed_len_bound
            )
            if max_compressed_len > 0:
                comp_cols = torch.arange(
                    max_compressed_len, device=device, dtype=torch.long
                )
                per_req_valid = compressed_topk_idxs >= 0
                compressed_lens = (
                    torch.where(
                        per_req_valid,
                        compressed_topk_idxs,
                        torch.full_like(compressed_topk_idxs, -1),
                    ).amax(dim=(1, 2))
                    + 1
                )
                comp_valid = comp_cols.unsqueeze(0) < compressed_lens.unsqueeze(1)
                comp_req_ids = torch.arange(bsz, device=device, dtype=torch.long)
                compressed_values = current_kv.new_zeros(
                    bsz, max_compressed_len, current_kv.shape[-1]
                )
                if comp_valid.any():
                    req_grid = comp_req_ids.unsqueeze(1).expand(bsz, max_compressed_len)
                    pos_grid = comp_cols.unsqueeze(0).expand(bsz, -1)
                    compressed_values[comp_valid] = self._read_dsv4_cache_flat(
                        compressed_cache,
                        "compressed",
                        cache_slots[req_grid[comp_valid]],
                        cache_seq_ids[req_grid[comp_valid]],
                        pos_grid[comp_valid],
                        head_dim=current_kv.shape[-1],
                        dtype=current_kv.dtype,
                    )
                compressed_topk_for_extra = torch.where(
                    compressed_topk_idxs >= 0,
                    compressed_topk_idxs + q_len,
                    compressed_topk_idxs,
                )

        if compressed_values is None:
            extra_values = current_kv
        else:
            extra_values = torch.cat([current_kv, compressed_values], dim=1)

        from chitu.ops.triton_ops import append_to_paged_kv_cache_flashmla_dsv4

        extra_logical_len = extra_values.size(1)
        # DSV4's packed token layout uses 576B token payload plus 8B scales.
        # Hopper sparse decode needs each extra block base to stay 16B-aligned;
        # Blackwell's TMA path additionally requires the block stride to be a
        # multiple of the 576B payload stride.
        extra_page_alignment = 2
        if torch.cuda.get_device_capability(device)[0] >= 10:
            extra_page_alignment = 72
        extra_page_size = (
            ceil_div(extra_logical_len, extra_page_alignment) * extra_page_alignment
        )
        extra_k_cache = torch.empty(
            bsz,
            extra_page_size,
            _DEEPSEEK_V4_FLASHMLA_TOKEN_BYTES,
            device=device,
            dtype=torch.uint8,
        )
        extra_k_cache.zero_()
        extra_block_table = torch.arange(bsz, device=device, dtype=torch.int32).view(
            bsz, 1
        )
        extra_positions = (
            torch.arange(extra_logical_len, device=device, dtype=torch.long)
            .unsqueeze(0)
            .expand(bsz, extra_logical_len)
        )
        extra_seq_ids = (
            torch.arange(bsz, device=device, dtype=torch.long)
            .unsqueeze(1)
            .expand(bsz, extra_logical_len)
        )
        append_to_paged_kv_cache_flashmla_dsv4(
            extra_k_cache,
            extra_block_table,
            extra_values,
            extra_positions,
            extra_seq_ids,
        )

        current_extra_indices = torch.where(
            current_cols.view(1, 1, q_len) <= current_cols.view(1, q_len, 1),
            current_cols.view(1, 1, q_len).expand(bsz, q_len, q_len),
            torch.full((bsz, q_len, q_len), -1, device=device, dtype=torch.long),
        )
        if compressed_topk_for_extra is None:
            extra_indices = current_extra_indices
        else:
            extra_indices = torch.cat(
                [current_extra_indices, compressed_topk_for_extra], dim=-1
            )
        extra_base = (
            torch.arange(bsz, device=device, dtype=torch.long).view(bsz, 1, 1)
            * extra_page_size
        )
        extra_indices = torch.where(
            extra_indices >= 0,
            extra_indices + extra_base,
            extra_indices,
        )
        extra_indices, _ = self._csa_hca_prepare_flash_mla_indices(
            extra_indices.to(torch.int32)
        )

        extra_indices_flash = extra_indices.reshape(
            decode_rows, 1, extra_indices.shape[-1]
        )

        output, _ = flash_mla.flash_mla_with_kvcache(
            q=q_flash,
            k_cache=slidingwindow_k_cache,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=q_flash.shape[-1],
            tile_scheduler_metadata=metadata_decode,
            softmax_scale=softmax_scale,
            is_fp8_kvcache=True,
            indices=slidingwindow_indices_flash,
            topk_length=None,
            attn_sink=attn_sink,
            extra_k_cache=extra_k_cache.unsqueeze(2),
            extra_indices_in_kvcache=extra_indices_flash,
            extra_topk_length=None,
        )
        output = output.reshape(bsz, q_len, output.shape[-2], output.shape[-1])

        write_keep_start = torch.clamp(
            start_positions + q_len - logical_window_size, min=0
        )
        write_mask = write_positions >= write_keep_start.unsqueeze(1)
        self._write_dsv4_sliding_cache_flat(
            slidingwindow_cache,
            cache_slots[req_ids][write_mask],
            cache_seq_ids[req_ids][write_mask],
            write_positions[write_mask],
            current_kv[write_mask],
            window_size=physical_window_size,
        )
        return output[:, :, :local_h_q, :].contiguous()

    @override
    def mla_prefill_ragged_qkvo(
        self,
        q_nope,
        q_pe,
        kv,  # ragged format
        seq_len_delta,
        causal=False,
        softmax_scale=None,
        topk_indices=None,
    ):
        if topk_indices is None:  # fall back for bf16 dense attn
            return super().mla_prefill_ragged_qkvo(
                q_nope,
                q_pe,
                kv,
                seq_len_delta,
                causal=causal,
                softmax_scale=softmax_scale,
                topk_indices=None,
            )

        assert (
            kv.dtype == torch.bfloat16
        ), "mla_prefill_ragged_qkvo() only supports bf16"

        # handle the potential empty tensor
        if q_nope.numel() == 0:
            return torch.empty_like(q_nope)

        topk_indices = self.convert_indices_ragged(
            topk_indices,
            seq_len_delta,
            causal,
        )

        if self.sparse_split_q_supported and q_nope.is_contiguous():
            return self.flashmla_sparse_fwd_split_q_bf16(
                q_nope,
                q_pe,
                kv,
                softmax_scale,
                topk_indices,
            )

        q = torch.cat([q_nope, q_pe], dim=-1)

        return self.flashmla_sparse_fwd_bf16(
            q,
            kv,
            softmax_scale,
            topk_indices,
        )

    def update_paged_mla_kv(
        self,
        kv_lora_rank,
        kv,
        kv_cache: PagedKVCacheAccessor,
        seq_len_delta: BatchedSeqLenDelta,
        return_ragged=False,
    ):
        # get paged kv cache
        if "kv_lora_k_pe" in kv_cache.kv:
            append_to_paged_kv_cache(
                kv_cache.kv["kv_lora_k_pe"],
                kv_cache.block_table,
                kv,
                seq_len_delta.delta_position_ids_tensor_device,
                seq_len_delta.delta_seq_ids_tensor_device,
                get_page_ids=kv_cache.get_page_ids,
                get_offs_in_page=kv_cache.get_offs_in_page,
                use_i64_offsets=kv_cache.use_i64_offsets,
            )
            if return_ragged:  # fall back to prefill_ragged_qkvo when necessary
                ragged = read_from_paged_kv_cache(
                    kv_cache.kv["kv_lora_k_pe"],
                    kv_cache.block_table,
                    seq_len_delta.new.position_ids_tensor_device,
                    seq_len_delta.new.seq_ids_tensor_device,
                    use_i64_offsets=kv_cache.use_i64_offsets,
                )
                return ragged.to(torch.bfloat16) if self.use_e5m2_cache else ragged
            return kv_cache.kv["kv_lora_k_pe"]
        elif "kv_lora" in kv_cache.kv and "k_pe" in kv_cache.kv:
            logger.warning_once(
                '"kv_lora"-and-"k_pe"-separated KV cache is insuffcient for '
                "FlashMLABackend.mla_decode_paged_kv, due to an additional `torch.cat` operation. "
                'It is recommended to use "kv_lora_k_pe"-holistic KV cache instead.'
            )
            append_to_paged_kv_cache(
                kv_cache.kv["kv_lora"],
                kv_cache.block_table,
                kv[..., :kv_lora_rank],
                seq_len_delta.old.lens_tensor_device,
                get_page_ids=kv_cache.get_page_ids,
                get_offs_in_page=kv_cache.get_offs_in_page,
                use_i64_offsets=kv_cache.use_i64_offsets,
            )
            append_to_paged_kv_cache(
                kv_cache.kv["k_pe"],
                kv_cache.block_table,
                kv[..., kv_lora_rank:],
                seq_len_delta.old.lens_tensor_device,
                get_page_ids=kv_cache.get_page_ids,
                get_offs_in_page=kv_cache.get_offs_in_page,
                use_i64_offsets=kv_cache.use_i64_offsets,
            )
            kv_lora_k_pe = torch.cat(
                [kv_cache.kv["kv_lora"], kv_cache.kv["k_pe"]], dim=-1
            )
            assert not return_ragged
            return kv_lora_k_pe
        else:
            raise ValueError(
                f'For MLA, the KV cache should either have a "kv_lora_k_pe" tensor '
                f'or both "kv_lora" and "k_pe" tensors, but we got {list(kv_cache.kv.keys())}'
            )

    def prepare_flashmla_metadata(
        self,
        num_q_tokens_per_head_k,
        seq_len_delta: BatchedSeqLenDelta,
        is_prefill=False,
    ):
        """海光等平台绑定的旧版 FlashMLA：`get_mla_metadata` 必须传入 cache 长度与 head 信息。"""
        if self.index_topk is not None:
            metadata, num_splits = flash_mla.get_mla_metadata(
                (
                    seq_len_delta.new.lens_tensor_device.sum(
                        0, keepdim=True, dtype=torch.int32
                    )
                    if is_prefill
                    else seq_len_delta.new.lens_tensor_device
                ),
                num_q_tokens_per_head_k=num_q_tokens_per_head_k,
                num_heads_q=self.local_n_heads,
                num_heads_k=1,
                is_fp8_kvcache=True,
                topk=self.index_topk,
            )
        else:
            metadata, num_splits = flash_mla.get_mla_metadata(
                seq_len_delta.new.lens_tensor_device,
                num_q_tokens_per_head_k,
                self.kv_heads,
            )
        return metadata, num_splits

    def prepare_metadata_for_prefill(
        self,
        seq_len_delta: BatchedSeqLenDelta,
    ):
        if not self.use_fp8_cache:  # bf16不需要走prepare metadata
            return

        self._compact_metadata.clear()

        # fp8 sparse attn
        # prefill does not go through graph
        if is_hygon() or is_muxi():
            num_q_tokens_per_head_k = seq_len_delta.delta_total_len * self.local_n_heads
            self.metadata_prefill, self.num_splits_prefill = (
                self.prepare_flashmla_metadata(
                    num_q_tokens_per_head_k,
                    seq_len_delta,
                    True,
                )
            )
        else:
            # new version
            self.metadata_prefill, _ = flash_mla.get_mla_metadata()

    @override
    def mla_prefill_ragged_qo_paged_kv(  # support both bf16/fp8 sparse attn
        self,
        q_nope,
        q_pe,
        kv_cache: PagedKVCacheAccessor,
        kv,
        seq_len_delta: BatchedSeqLenDelta | BatchedSeqLenDeltaView,
        causal=False,
        softmax_scale=None,
        topk_indices=None,
    ):
        # process empty batch
        if q_nope.numel() == 0:
            return torch.empty_like(q_nope)

        kv_lora_rank = q_nope.shape[-1]

        if topk_indices is None:  # fall back for bf16 dense attn
            assert not self.use_fp8_cache, "FlashMLA dense attn only support bf16"
            ragged_kv = self.update_paged_mla_kv(
                kv_lora_rank,
                kv,
                kv_cache,
                getattr(seq_len_delta, "base_delta", seq_len_delta),
                return_ragged=True,
            )

            # NOTE: current FlashMLA backend does not support dense bf16 prefill
            # call triton backend for dense bf16 prefill
            return super().mla_prefill_ragged_qkvo(
                q_nope,
                q_pe,
                ragged_kv,
                seq_len_delta,
                causal=causal,
                softmax_scale=softmax_scale,
                topk_indices=None,
            )
        # NOTE: currently use bf16 kv with fp8 kv chunked prefill make inaccurate output

        if self.use_fp8_cache:
            kv = quant_pertoken_kvcache_dsa(kv)

        # update paged kv with new kv
        paged_kv = self.update_paged_mla_kv(
            kv_lora_rank,
            kv,
            kv_cache,
            getattr(seq_len_delta, "base_delta", seq_len_delta),
        )

        topk_indices = topk_indices.to(torch.int32)

        if softmax_scale is None:
            softmax_scale = 1.0 / ((q_pe.shape[-1] + self.qk_nope_head_dim) ** 0.5)

        if self.use_fp8_cache:
            # For FP8 KV prefill, use dequantized BF16 KV intentionally rather
            # than the FP8 sparse attention path. Sparse MLA prefill can visit
            # the same KV entries multiple times, so doing dequant inside the
            # attention kernel would repeat that work. The BF16 sparse prefill
            # kernel is also the path tuned for prefill behavior. Decode still
            # keeps the FP8 sparse attention path.
            attn_kv = dsa_fp8_paged_kvcache_read_dequant(
                paged_kv,
                kv_cache.block_table,
                seq_len_delta.new.position_ids_tensor_device,
                seq_len_delta.new.seq_ids_tensor_device,
            )
            topk_indices = self.convert_indices_ragged(
                topk_indices,
                seq_len_delta,
                causal,
            )
        else:
            # BF16 paged KV and dequantized BF16 ragged KV can both use the
            # same FlashMLA sparse prefill wrapper, but their index layouts must
            # match their KV layouts.
            attn_kv = paged_kv
            topk_indices = self.convert_indices_paged_triton(
                topk_indices,
                seq_len_delta,
                block_table=kv_cache.block_table,
                block_size=paged_kv.shape[-2],
                causal=causal,
            )
            topk_indices.squeeze_(1)

        if self.sparse_split_q_supported and q_nope.is_contiguous():
            output = self.flashmla_sparse_fwd_split_q_bf16(
                q_nope,
                q_pe,
                attn_kv,
                softmax_scale,
                topk_indices,
            )
        else:
            q = torch.cat([q_nope, q_pe], dim=-1)
            output = self.flashmla_sparse_fwd_bf16(
                q,
                attn_kv,
                softmax_scale,
                topk_indices,
            )

        return output

    def prepare_metadata_for_decode(
        self,
        seq_len_delta: BatchedSeqLenDelta,
        block_table,
        block_size,
        softmax_scale=None,
    ):
        self._compact_metadata.clear()
        # metadata is not necessary when decoding with bf16 sparse attn
        if not self.use_fp8_cache and self.index_topk is not None:
            return

        if seq_len_delta.batch_size == 0:
            return

        if is_hygon() or is_muxi():
            # 新版 FlashMLA 接口：直接创建 FlashMLASchedMeta
            if has_flash_mla_sched_meta:
                self.hygon_metadata_decode, _ = flash_mla.get_mla_metadata()
                return
            # 参考旧版FlashMLA的实现，将metadata和num_splits存储为static tensor
            s_q = 1 if seq_len_delta.is_classic_decoding else self.mtp_size
            num_q_tokens_per_head_k = s_q * self.local_n_heads // self.kv_heads

            max_batch_size_per_dp = ceil_div(
                self.args.infer.max_batch_size, get_dp_size()
            )

            if self.index_topk is not None:
                metadata, num_splits = flash_mla.get_mla_metadata(
                    seq_len_delta.new.lens_tensor_device,
                    num_q_tokens_per_head_k=num_q_tokens_per_head_k,
                    num_heads_q=self.local_n_heads,
                    num_heads_k=1,
                    is_fp8_kvcache=True,
                    topk=self.index_topk,
                )
            else:
                metadata, num_splits = flash_mla.get_mla_metadata(
                    seq_len_delta.new.lens_tensor_device,
                    num_q_tokens_per_head_k,
                    self.kv_heads,
                )

            # 旧版 FlashMLA 接口：使用 StaticTensor 存储
            if self.hygon_metadata_decode is None:
                self.hygon_metadata_decode = StaticTensor(metadata)
            else:
                self.hygon_metadata_decode.set(metadata)
            if self.hygon_num_splits_decode is None:
                self.hygon_num_splits_decode = StaticTensor(
                    num_splits, max_nelem=max_batch_size_per_dp + 1
                )
            else:
                self.hygon_num_splits_decode.set(num_splits)
        else:
            # NOTE: the actual metadata intialization in the updated version of
            # FlashMLA occurs during the first execution of flash_mla_with_kvcache in
            # decode, which should be captured in decode graph. Thus static tensor is
            # not needed anymore. The input params are reserved for compatibility.
            self.metadata_decode, _ = flash_mla.get_mla_metadata()

    @override
    def mla_decode_paged_kv(
        self,
        q_nope,
        q_pe,
        kv_cache: PagedKVCacheAccessor,
        kv,
        seq_len_delta: BatchedSeqLenDelta,
        softmax_scale=None,
        topk_indices: Optional[torch.Tensor] = None,
        topk_page_table: Optional[torch.Tensor] = None,
    ):
        if topk_page_table is not None:
            raise NotImplementedError()
        # handle the potential emtpy tensor
        if q_nope.numel() == 0:
            return torch.empty_like(q_nope)

        # get paged kv cache
        kv_lora_rank = q_nope.shape[-1]
        if self.use_fp8_cache:
            kv = quant_pertoken_kvcache_dsa(kv)

        if softmax_scale is None:  # TODO: move to prepare_metadata
            softmax_scale = 1.0 / ((q_pe.shape[-1] + self.qk_nope_head_dim) ** 0.5)

        if topk_indices is None:
            assert not self.use_fp8_cache
            kv_lora_k_pe = self.update_paged_mla_kv(
                kv_lora_rank,
                kv,
                kv_cache,
                seq_len_delta,
            )
            if self.use_e5m2_cache:
                return self.flashmla_dense_fwd_e5m2(
                    q_nope,
                    q_pe,
                    kv_lora_k_pe,
                    kv_cache.block_table,
                    seq_len_delta,
                    softmax_scale,
                )
            return self.flashmla_dense_fwd_bf16(
                _merge_q_nope_pe(q_nope, q_pe),
                kv_lora_k_pe,
                kv_cache.block_table,
                seq_len_delta,
                softmax_scale,
            )

        ### indices is not None: convert indices
        topk_indices = topk_indices.to(torch.int32)
        topk_indices = self.pad_indices(topk_indices)

        if self.use_fp8_cache:
            kv_lora_k_pe = self.update_paged_mla_kv(
                kv_lora_rank,
                kv,
                kv_cache,
                seq_len_delta,
            )
            topk_indices = self.convert_indices_paged_triton(
                topk_indices,
                seq_len_delta,
                block_table=kv_cache.block_table,
                block_size=kv_cache.kv["kv_lora_k_pe"].size(1),
                causal=True,
            )
        else:
            # Fused append + convert for BF16 sparse path
            if "kv_lora_k_pe" in kv_cache.kv:
                kv_cache_tensor = kv_cache.kv["kv_lora_k_pe"]
                page_size = kv_cache_tensor.size(1)
                kv_lora_k_pe, topk_indices = fused_append_and_convert_paged_kv_cache(
                    kv_cache_tensor,
                    kv_cache.block_table,
                    kv,
                    seq_len_delta.delta_position_ids_tensor_device,
                    seq_len_delta.delta_seq_ids_tensor_device,
                    topk_indices,
                    NUM_TOPK_TOKENS=topk_indices.size(-1),
                    PAGE_SIZE=page_size,
                    use_i64_offsets=kv_cache.use_i64_offsets,
                )
            else:
                # Legacy split cache fallback
                kv_lora_k_pe = self.update_paged_mla_kv(
                    kv_lora_rank,
                    kv,
                    kv_cache,
                    seq_len_delta,
                )
                topk_indices = self.convert_indices_paged_triton(
                    topk_indices,
                    seq_len_delta,
                    block_table=kv_cache.block_table,
                    block_size=kv_lora_k_pe.size(1),
                    causal=True,
                )

        if self.use_fp8_cache:
            if (
                self.sparse_fp8_split_q_supported
                and q_nope.stride(-1) == 1
                and q_pe.stride(-1) == 1
            ):
                return self.flashmla_sparse_fwd_split_q_fp8(
                    q_nope,
                    q_pe,
                    kv_lora_k_pe,
                    topk_indices,
                    kv_cache.block_table,
                    seq_len_delta,
                    softmax_scale,
                )
            return self.flashmla_sparse_fwd_fp8(
                _merge_q_nope_pe(q_nope, q_pe),
                kv_lora_k_pe,
                topk_indices,
                kv_cache.block_table,
                seq_len_delta,
                softmax_scale,
                is_decode=True,
            )

        if self.sparse_split_q_supported and q_nope.is_contiguous():
            return self.flashmla_sparse_fwd_split_q_bf16(
                q_nope,
                q_pe,
                kv_lora_k_pe,
                softmax_scale,
                topk_indices,
            )

        return self.flashmla_sparse_fwd_bf16(
            _merge_q_nope_pe(q_nope, q_pe),
            kv_lora_k_pe,
            softmax_scale,
            topk_indices,
        )
