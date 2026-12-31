# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.2 model — extends DeepSeek-V3 with a shared top-k indexer schedule.

Backbone layers are tagged "full" or "shared" via config.json
``indexer_types``.  A "full" layer computes top-k and writes the result into a
per-step ``_IndexerBuffer``; "shared" layers read from that buffer without
recomputation.  Backbone buffer routing is bound once during layer
initialization; MTP decode temporarily switches the same indexer hook at call
time because its skip state is runtime-controlled.
"""

from typing import Any, Optional
from typing_extensions import override
import re

import torch

from chitu.checkpoint_prefix import CheckpointPrefix, as_checkpoint_prefix
from chitu.kv_cache import KVCacheBase
from chitu.batched_freqs_cis import BatchedFreqsCis
from chitu.dsa_indexer_backend import DSAIndexer
from chitu.models.registry import ModelType, register_model
from chitu.quantization import QuantizationRegistry
from chitu.quantization.utils import get_layer_id_from_checkpoint_prefix
from chitu.models.model import (
    TransformerBlock,
    RMSNorm,
    RMSNormResidual,
    maybe_fused_norm_fp8_quant,
)
from chitu.models.model_deepseek_v3 import (
    Indexer,
    AttentionDeepSeekV3,
    TransformerDeepSeekV3,
    MLPDeepSeekV3,
    ParallelMoeBlockDeepSeekV3,
    SharedHeadDeepSeekV3,
)
from chitu.quantization import get_quant_types_from_checkpoint_prefix
from chitu.tensor_parallel import VocabParallelEmbedding
from chitu.utils import parse_dtype, ceil_div, max_alloc_seq_len
from chitu.muxi_utils import NormalMoeExpertsMuxiLayout, Blockfp8MoeExpertsMuxiLayout
from chitu.distributed.parallel_state import get_dp_size
from chitu.global_vars import get_global_args


def make_mlp_for_layer(
    args,
    layer_id: int,
    op_impl: str,
    *,
    checkpoint_prefix: str | CheckpointPrefix,
    use_layer_mlp_type: bool,
):
    """Construct the dense or sparse MLP used by GLM-5.x blocks."""
    base_moe_experts_class = None
    if op_impl == "muxi_custom_kernel":
        weight_type, _ = get_quant_types_from_checkpoint_prefix(
            f"{checkpoint_prefix}.mlp", args.weight_act_quant.rules
        )
        if weight_type is None:
            base_moe_experts_class = NormalMoeExpertsMuxiLayout
        elif weight_type == "blockfp8":
            base_moe_experts_class = Blockfp8MoeExpertsMuxiLayout
        else:
            raise NotImplementedError(
                "Unsupported quantization type for muxi_custom_kernel"
            )

    mlp_is_dense = (
        args.mlp_layer_types[layer_id] == "dense"
        if use_layer_mlp_type
        else layer_id < args.n_dense_layers
    )
    if mlp_is_dense:
        return MLPDeepSeekV3(
            args,
            role="standalone",
            op_impl=op_impl,
            checkpoint_prefix=f"{checkpoint_prefix}.mlp",
        )
    return ParallelMoeBlockDeepSeekV3(
        args,
        op_impl=op_impl,
        base_moe_experts_class=base_moe_experts_class,
        checkpoint_prefix=f"{checkpoint_prefix}.mlp",
        layer_id=layer_id,
    )


# ---------------------------------------------------------------------------
# Shared buffer
# ---------------------------------------------------------------------------


class _IndexerBuffer:
    """Two-slot cell shared between a "full" layer and its downstream "shared" layers.

    ``topk``            — filled by :py:meth:`IndexerGLM52.forward`.
    ``topk_page_table`` — filled by
    :py:meth:`IndexerGLM52.build_decode_topk_page_table`.

    A full layer writes the slot used by the current path and clears the other;
    shared layers read back the most recently produced value.
    """

    __slots__ = ("topk", "topk_page_table")

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.topk: Optional[torch.Tensor] = None
        self.topk_page_table: Optional[torch.Tensor] = None


# ---------------------------------------------------------------------------
# IndexerGLM52
# ---------------------------------------------------------------------------


class IndexerGLM52(Indexer):
    """Indexer subclass with GLM-5.2 top-k buffer routing."""

    def __init__(
        self,
        args,
        *,
        checkpoint_prefix: str | CheckpointPrefix,
        indexer_impl: DSAIndexer,
        buffer_mode: Optional[str] = None,
        indexer_buffer: Optional[_IndexerBuffer] = None,
    ):
        super().__init__(
            args,
            checkpoint_prefix=checkpoint_prefix,
            indexer_impl=indexer_impl,
        )
        self.set_indexer_buffer(buffer_mode, indexer_buffer)

    def set_indexer_buffer(
        self,
        mode: Optional[str],
        buffer: Optional[_IndexerBuffer],
    ) -> None:
        assert mode in (None, "write", "read")
        assert (mode is None) == (buffer is None)
        self._indexer_buffer_mode = mode
        self._indexer_buffer = buffer

    @override
    def must_materialize_topk_indices(self) -> bool:
        return self._indexer_buffer_mode is not None

    def read_reused_topk_for_mla(
        self, *, use_page_table: bool
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        assert self._indexer_buffer_mode == "read"
        buffer = self._indexer_buffer
        assert buffer is not None
        if use_page_table and buffer.topk_page_table is not None:
            return None, buffer.topk_page_table
        assert buffer.topk is not None
        return buffer.topk, None

    def build_decode_topk_page_table(
        self,
        x: torch.Tensor,
        q,
        k,
        seq_len_delta,
        freqs_cis: BatchedFreqsCis,
        is_causal: bool,
        cache_accessor,
        source_page_table: torch.Tensor,
        freqs_cis_k: Optional[BatchedFreqsCis] = None,
        k_pre_normed: bool = False,
    ) -> torch.Tensor:
        mode = self._indexer_buffer_mode
        buffer = self._indexer_buffer
        if mode == "read":
            assert buffer is not None and buffer.topk_page_table is not None
            return buffer.topk_page_table
        out = super().build_decode_topk_page_table(
            x,
            q,
            k,
            seq_len_delta,
            freqs_cis,
            is_causal,
            cache_accessor,
            source_page_table,
            freqs_cis_k=freqs_cis_k,
            k_pre_normed=k_pre_normed,
        )
        if mode == "write":
            assert buffer is not None
            buffer.topk_page_table = out
            buffer.topk = None
        return out

    def forward(
        self,
        x: torch.Tensor,
        q,
        k,
        seq_len_delta,
        freqs_cis: BatchedFreqsCis,
        is_causal: bool,
        cache_accessor,
        freqs_cis_k: Optional[BatchedFreqsCis] = None,
        k_pre_normed: bool = False,
    ):
        mode = self._indexer_buffer_mode
        buffer = self._indexer_buffer
        if mode == "read":
            assert buffer is not None and buffer.topk is not None
            return buffer.topk
        out = super().forward(
            x,
            q,
            k,
            seq_len_delta,
            freqs_cis,
            is_causal,
            cache_accessor,
            freqs_cis_k=freqs_cis_k,
            k_pre_normed=k_pre_normed,
        )
        if mode == "write":
            assert buffer is not None
            buffer.topk = out
            buffer.topk_page_table = None
        return out


# ---------------------------------------------------------------------------
# AttentionGLM52
# ---------------------------------------------------------------------------


class AttentionGLM52(AttentionDeepSeekV3):
    """MLA attention with GLM-5.2 shared-indexer buffer routing."""

    def __init__(
        self,
        args,
        layer_id,
        cache,
        attn_backend,
        op_impl: str,
        mla_absorb,
        *,
        checkpoint_prefix: str | CheckpointPrefix,
        indexer_cache,
        indexer_impl,
        indexer_role: str,
        indexer_buffer: Optional[_IndexerBuffer] = None,
    ):
        has_local_indexer = indexer_role == "full"
        self._indexer_role_for_make = indexer_role
        self._indexer_buffer_for_make = indexer_buffer
        super().__init__(
            args,
            layer_id,
            cache,
            attn_backend,
            op_impl,
            mla_absorb,
            checkpoint_prefix=checkpoint_prefix,
            indexer_cache=indexer_cache,
            indexer_impl=indexer_impl,
            has_local_indexer=has_local_indexer,
        )
        if not has_local_indexer:
            # Shared layer: checkpoint has no k_norm/weights_proj weights.
            # Remove them so strict load_state_dict passes.
            del self.indexer.k_norm
            del self.indexer.weights_proj
        del self._indexer_role_for_make
        del self._indexer_buffer_for_make

    @override
    def make_indexer(
        self,
        args,
        *,
        checkpoint_prefix: str | CheckpointPrefix,
        indexer_impl: DSAIndexer,
    ) -> IndexerGLM52:
        indexer_role = self._indexer_role_for_make
        indexer_buffer = self._indexer_buffer_for_make
        buffer_mode = None
        if indexer_role == "shared":
            buffer_mode = "read"
        elif indexer_buffer is not None:
            buffer_mode = "write"
        return IndexerGLM52(
            args,
            checkpoint_prefix=checkpoint_prefix,
            indexer_impl=indexer_impl,
            buffer_mode=buffer_mode,
            indexer_buffer=indexer_buffer,
        )

    def set_indexer_buffer(
        self, mode: Optional[str], buffer: Optional[_IndexerBuffer]
    ) -> None:
        self.indexer.set_indexer_buffer(mode, buffer)


# ---------------------------------------------------------------------------
# TransformerBlockGLM52
# ---------------------------------------------------------------------------


class TransformerBlockGLM52(TransformerBlock):
    """Transformer block that constructs AttentionGLM52 directly.

    Inherits directly from TransformerBlock (not TransformerBlockDeepSeekV3)
    so that AttentionGLM52 is constructed exactly once — avoiding the double
    hook registration that would occur if we called super().__init__() on
    TransformerBlockDeepSeekV3 and then replaced self.self_attn.
    """

    attention_cls = AttentionGLM52

    def __init__(
        self,
        layer_id: int,
        args,
        cache_dict: dict[str, KVCacheBase],
        attn_backend,
        op_impl,
        mla_absorb,
        *,
        checkpoint_prefix,
        indexer_impl,
        indexer_role: str,
        is_first_local_layer: bool,
        indexer_buffer: Optional[_IndexerBuffer] = None,
    ):
        super().__init__(
            layer_id, args, cache_dict, attn_backend=attn_backend, op_impl=op_impl
        )
        self.layer_id = layer_id
        self.self_attn = self.attention_cls(
            args,
            layer_id,
            cache_dict["main"],
            attn_backend,
            op_impl=op_impl,
            mla_absorb=mla_absorb,
            checkpoint_prefix=f"{checkpoint_prefix}.self_attn",
            indexer_cache=cache_dict.get("indexer"),
            indexer_impl=indexer_impl,
            indexer_role=indexer_role,
            indexer_buffer=indexer_buffer,
        )
        self.mlp = make_mlp_for_layer(
            args,
            layer_id,
            op_impl,
            checkpoint_prefix=checkpoint_prefix,
            use_layer_mlp_type=False,
        )
        self.input_layernorm = (
            RMSNorm(
                args.dim,
                dtype=parse_dtype(args.rms_norm_dtype),
                eps=args.rms_norm_eps,
            )
            if is_first_local_layer
            else RMSNormResidual(
                args.dim,
                dtype=parse_dtype(args.rms_norm_dtype),
                eps=args.rms_norm_eps,
            )
        )
        self.post_attention_layernorm = RMSNormResidual(
            args.dim,
            dtype=parse_dtype(args.rms_norm_dtype),
            eps=args.rms_norm_eps,
        )
        self.input_layernorm.prequant_spec = self.self_attn.input_prequant_spec()
        shared_spec_fn = getattr(self.mlp, "shared_experts_prequant_spec", None)
        self.post_attention_layernorm.prequant_spec = (
            shared_spec_fn() if shared_spec_fn is not None else None
        )

    @override
    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: BatchedFreqsCis,
        is_mtp: bool = False,
        residual: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        combined, normed_x, x_quant = maybe_fused_norm_fp8_quant(
            self.input_layernorm, x, residual, compute_dtype=x.dtype
        )
        if combined is not None:
            x = combined
        attn_out = self.self_attn(normed_x, freqs_cis, is_mtp, x_quant=x_quant)
        # the post-attention norm feeds the router
        # gate and the token dispatcher in BF16, and the shared experts' gate_up
        # GEMM in block FP8. The fused kernel emits both, so the standalone
        # act-quant kernel in front of the shared expert disappears while routing
        # and dispatch are untouched.
        x, normed_x, shared_quant = maybe_fused_norm_fp8_quant(
            self.post_attention_layernorm,
            attn_out,
            x,
            compute_dtype=x.dtype,
            want_normed=True,
        )
        residual_x = x
        if shared_quant is None:
            x = self.mlp(normed_x)
        else:
            x = self.mlp(normed_x, shared_experts_input=shared_quant)
        return x, residual_x


# ---------------------------------------------------------------------------
# TransformerBlockGLM52MTP
# ---------------------------------------------------------------------------


class TransformerBlockGLM52MTP(TransformerBlockGLM52):
    """MTP block: TransformerBlockGLM52 + MTP-specific enorm/hnorm/eh_proj/shared_head."""

    def __init__(
        self,
        layer_id: int,
        args,
        cache_dict: dict[str, KVCacheBase],
        attn_backend,
        op_impl,
        mla_absorb,
        *,
        checkpoint_prefix,
        indexer_impl,
    ):
        # MTP layers always own their indexer weights (full role).
        super().__init__(
            layer_id,
            args,
            cache_dict,
            attn_backend,
            op_impl,
            mla_absorb,
            checkpoint_prefix=checkpoint_prefix,
            indexer_impl=indexer_impl,
            indexer_role="full",
            is_first_local_layer=True,
        )
        self.enorm = RMSNorm(
            args.dim,
            dtype=parse_dtype(args.rms_norm_dtype),
            eps=args.rms_norm_eps,
        )
        self.hnorm = RMSNorm(
            args.dim,
            dtype=parse_dtype(args.rms_norm_dtype),
            eps=args.rms_norm_eps,
        )
        self.eh_proj = torch.nn.Linear(args.dim * 2, args.dim, bias=False)
        self.max_batch_size_per_dp = ceil_div(
            int(get_global_args().infer.max_batch_size), get_dp_size()
        )
        self.shared_head = SharedHeadDeepSeekV3(args, self.max_batch_size_per_dp)
        if not getattr(args, "mtp_tie_word_embeddings", False):
            self.embed_tokens = VocabParallelEmbedding(
                args.vocab_size,
                args.dim,
                decode_max_num_tokens=self.max_batch_size_per_dp,
            )

    @override
    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: BatchedFreqsCis,
        previous_hidden_states: torch.Tensor,
        is_mtp: bool = False,
    ):
        inputs_embeds = self.enorm(x)
        previous_hidden_states = self.hnorm(previous_hidden_states)
        x = self.eh_proj(torch.cat([inputs_embeds, previous_hidden_states], dim=-1))
        x, residual = super().forward(x, freqs_cis, is_mtp)
        return x + residual

    def forward_draft(self, x, freqs_cis, previous_hidden_states, buffer, skip_topk):
        self.self_attn.set_indexer_buffer("read" if skip_topk else "write", buffer)
        try:
            return self(x, freqs_cis, previous_hidden_states, is_mtp=True)
        finally:
            self.self_attn.set_indexer_buffer(None, None)


# ---------------------------------------------------------------------------
# TransformerGLM52
# ---------------------------------------------------------------------------


@register_model(ModelType.GLM_5_2)
class TransformerGLM52(TransformerDeepSeekV3):
    """GLM-5.2 transformer: DeepSeek-V3 backbone + shared indexer schedule."""

    block_cls = TransformerBlockGLM52
    residual_start_layers: tuple[int, ...] = ()

    @override
    def _init_layers(self, cache_dict: dict[str, KVCacheBase], attn_backend, op_impl):
        import logging
        import resource

        logger = logging.getLogger(__name__)
        self.layers = torch.nn.ModuleList()
        memory_usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

        indexer_types = self.params.indexer_types

        # Backbone buffer (written by "full" layers, read by "shared" layers).
        self._backbone_buf = _IndexerBuffer()
        # MTP buffer (reused across draft steps in spec-decode).
        self._mtp_buf = _IndexerBuffer()
        # When True, the MTP layer reads from the MTP buffer instead of computing.
        self._mtp_skip: bool = False

        for layer_id in range(self.local_begin_layer_id, self.local_end_layer_id):
            logger.debug(
                f"initing layer : {layer_id}  cpu memory usage: "
                f"{memory_usage / 1024**2} GB  gpu memory usage : RANK : "
                f"{torch.cuda.current_device()} "
                f"{torch.cuda.memory_allocated()/(1024**3)} GB"
            )
            if layer_id < self.params.n_layers:
                block = self.block_cls(
                    layer_id,
                    self.params,
                    cache_dict,
                    attn_backend,
                    self.op_impl,
                    mla_absorb=self.mla_absorb,
                    checkpoint_prefix=f"layers.{layer_id}",
                    indexer_impl=self.indexer_backend,
                    indexer_role=indexer_types[layer_id],
                    is_first_local_layer=layer_id == self.local_begin_layer_id
                    or layer_id in self.residual_start_layers,
                    indexer_buffer=self._backbone_buf,
                )
            else:
                block = TransformerBlockGLM52MTP(
                    layer_id,
                    self.params,
                    cache_dict,
                    attn_backend,
                    self.op_impl,
                    mla_absorb=self.mla_absorb,
                    checkpoint_prefix=f"layers.{layer_id}",
                    indexer_impl=self.indexer_backend,
                )

            self.layers.append(block)

        # A shared indexer at the PP boundary needs the previous stage's topk.
        def needs_topk(layer_id: int) -> bool:
            return (
                layer_id < self.params.n_layers and indexer_types[layer_id] == "shared"
            )

        self._cross_stage_recv_topk = self.pp_stage > 0 and needs_topk(
            self.local_begin_layer_id
        )
        self._cross_stage_send_topk = self.pp_stage < self.pp_end_stage and needs_topk(
            self.local_end_layer_id
        )

    @override
    def _run_non_mtp_layers(self, h, freqs_cis: BatchedFreqsCis):
        self._backbone_buf.clear()
        if self._cross_stage_recv_topk:
            h, self._backbone_buf.topk = self._unpack_topk(h)
        h = self._run_residual_layers(self.non_mtp_layers, h, freqs_cis)
        if self._cross_stage_send_topk:
            topk = self._backbone_buf.topk
            assert topk is not None and topk.shape[0] == h.shape[0]
            h = self._pack_topk(h, topk)
        return h

    # ------------------------------------------------------------------
    # PP cross-stage topk transport: pack into / unpack from hidden state
    # ------------------------------------------------------------------

    def _payload_index_topk(self) -> int:
        """Return the top-k width actually produced by the Indexer."""
        return min(
            int(self.params.index_topk),
            int(max_alloc_seq_len(get_global_args().infer.max_seq_len)),
        )

    def get_pipeline_payload_shape(self, num_tokens: int) -> list[int]:
        """Declare hidden payload cols, including incoming topk when needed."""
        topk_bf16_cols = (
            self._payload_index_topk() * 2 if self._cross_stage_recv_topk else 0
        )
        return [num_tokens, self.params.dim + topk_bf16_cols]

    def get_pipeline_payload_dtype(self) -> torch.dtype:
        return torch.get_default_dtype()

    def _pack_topk(self, h: torch.Tensor, topk: torch.Tensor) -> torch.Tensor:
        # topk: [T, effective_index_topk] int32 — reinterpret as BF16 columns.
        # view() is zero-copy; contiguous() ensures the layout is compatible.
        assert topk.dtype == torch.int32
        target_topk = self._payload_index_topk()
        if topk.shape[-1] < target_topk:
            pad = topk.new_full((*topk.shape[:-1], target_topk - topk.shape[-1]), -1)
            topk = torch.cat([topk, pad], dim=-1)
        topk_bf16 = topk.contiguous().view(torch.bfloat16)
        return torch.cat([h, topk_bf16], dim=-1)

    def _unpack_topk(self, packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        topk_bf16_cols = self._payload_index_topk() * 2
        h = packed[:, :-topk_bf16_cols].contiguous()
        topk = packed[:, -topk_bf16_cols:].contiguous().view(torch.int32)
        return h, topk

    @override
    @torch.inference_mode()
    def mtp_decode_no_pipeline(self, tokens, freqs_cis: BatchedFreqsCis):
        mtp_layer = self.layers[-1]
        h = mtp_layer.forward_draft(
            self._pre_layers_mtp(tokens),
            freqs_cis,
            self.read_mtp_hidden_states(is_draft=True),
            self._mtp_buf,
            self._mtp_skip,
        )
        shared_head = mtp_layer.shared_head
        # The next draft consumes the same post-norm hidden as the logits head.
        h = shared_head.norm(h, compute_dtype=h.dtype)
        self.update_mtp_hidden_states(h, is_draft=True)
        head = self.lm_head if shared_head.mtp_tie_lm_head else shared_head.head
        return head(h).float()

    # ------------------------------------------------------------------
    # MTP skip toggle (used by spec-decode driver)
    # ------------------------------------------------------------------

    def set_mtp_skip_topk(self, skip: bool) -> None:
        self._mtp_skip = skip

    # ------------------------------------------------------------------
    # Checkpoint merging — route by has_local_indexer
    # ------------------------------------------------------------------

    @override
    def process_state_dict_for_merging_qkv(self, checkpoint: dict[str, Any]):
        def enable_callback(checkpoint_prefix: str | CheckpointPrefix):
            checkpoint_prefix = as_checkpoint_prefix(checkpoint_prefix)
            representative_path = next(iter(checkpoint_prefix.paths))
            layer_id = get_layer_id_from_checkpoint_prefix(
                representative_path, self.params.weight_act_quant.rules
            )
            return QuantizationRegistry.allowed_merge_qkv(
                checkpoint_prefix,
                (
                    (
                        self.layers[layer_id].self_attn.mla_prologue_int8_partial
                        or self.layers[layer_id].self_attn.mla_prologue_int8_full
                    )
                    if layer_id > -1
                    else False
                ),
            )

        def _layer_id_from_key(checkpoint_prefix: str | CheckpointPrefix) -> int:
            checkpoint_prefix = as_checkpoint_prefix(checkpoint_prefix)
            representative_path = next(iter(checkpoint_prefix.paths))
            match = re.search(r"layers\.(\d+)\.", representative_path)
            return int(match.group(1)) if match else -1

        def enable_for_local_indexer_layer(
            checkpoint_prefix: str | CheckpointPrefix,
        ) -> bool:
            if not enable_callback(checkpoint_prefix):
                return False
            layer_id = _layer_id_from_key(checkpoint_prefix)
            if layer_id < 0 or layer_id >= len(self.layers):
                return True
            return self.layers[layer_id].self_attn.has_local_indexer

        def enable_for_shared_indexer_layer(
            checkpoint_prefix: str | CheckpointPrefix,
        ) -> bool:
            if not enable_callback(checkpoint_prefix):
                return False
            layer_id = _layer_id_from_key(checkpoint_prefix)
            if layer_id < 0 or layer_id >= len(self.layers):
                return False
            return not self.layers[layer_id].self_attn.has_local_indexer

        checkpoint = self.process_state_dict_for_merging_tensors(
            checkpoint,
            tgt_layer="wqkv_a_indexer_k",
            src_layers=["indexer_wk", "q_a_proj", "kv_a_proj_with_mqa"],
            enable_callback=enable_for_local_indexer_layer,
        )
        checkpoint = self.process_state_dict_for_merging_tensors(
            checkpoint,
            tgt_layer="wq_b_indexer_q_b",
            src_layers=["indexer_wq_b", "q_b_proj"],
            enable_callback=enable_for_local_indexer_layer,
        )
        checkpoint = self.process_state_dict_for_merging_tensors(
            checkpoint,
            tgt_layer="wqkv_a",
            src_layers=["q_a_proj", "kv_a_proj_with_mqa"],
            enable_callback=enable_for_shared_indexer_layer,
        )
        return checkpoint
