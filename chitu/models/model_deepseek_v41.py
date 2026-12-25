# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1-Flash text backbone with shared compressed KV and index selections."""

from copy import copy
from functools import cached_property
from typing import Sequence, cast

import torch
import torch.nn.functional as F
from torch import nn

from chitu.attn_backend.flash_mla_backend import (
    _append_deepseek_v4_flashmla_paged_cache,
)
from chitu.cuda_graph import make_dispatched_graphed_callables
from chitu.distributed.parallel_state import get_tp_group
from chitu.kv_cache import (
    DeepSeekV4SlidingWindowPagedKVCache,
    PagedKVCache,
    PagedKVCacheAccessor,
)
from chitu.kv_cache.deepseek_v41_prefix import DeepSeekV41PrefixCache
from chitu.models.deepseek_v41_engram import (
    Engram,
    EngramHashes,
    HistoryIndices,
    NgramHash,
    engram_dp_group,
    engram_table_slice,
)
from chitu.models.model import RMSNorm
from chitu.models.model_deepseek_v4 import (
    DeepSeekV4AttentionBase,
    DeepSeekV4IndexProjections,
    DeepSeekV4RuntimeContext,
    ParallelEmbeddingDeepSeekV4,
    ParallelHeadDeepSeekV4,
    TransformerBlockDeepSeekV4,
    TransformerDeepSeekV4,
    apply_rotary_emb_v4,
    get_decode_window_topk_idxs_v4,
    get_chunked_prefill_topk_idxs_v4_flat,
    left_pack_prefill_window_and_compress_topk_v4_flat,
)
from chitu.models.registry import ModelType, register_model
from chitu.ops.deepseek_compressor import masked_write_kv_cache
from chitu.ops.deepseek_v4_decode_plan import apply_per_position, project_fp32
from chitu.ops.indexer_score_bf16 import bf16_index_score_paged_kv
from chitu.ops.mhc import mhc_post
from chitu.optdep import chitu_backend, triton
from chitu.quantization import NormalLinear
from chitu.tensor_parallel import LocalLinear
from chitu.utils import pad_tensor

if triton:
    from chitu.ops.triton_ops.deepseek_v41 import quantize_activation_
    from chitu.ops.triton_ops.mhc import mhc_delayed_pre


def candidate_blocks(
    scores: torch.Tensor, lengths: torch.Tensor, count: int, block_size: int
) -> torch.Tensor:
    """Rank blocks by maximum score, always keeping the newest visible block."""
    width = scores.shape[-1]
    maxima = F.pad(scores, (0, -width % block_size), value=-torch.inf)
    maxima = maxima.unflatten(-1, (-1, block_size)).amax(-1)
    last = (lengths - 1) // block_size
    maxima.masked_fill_(
        torch.arange(maxima.size(-1), device=scores.device) == last, torch.inf
    )
    values, indices = maxima.topk(count, sorted=False)
    keep = torch.zeros_like(maxima, dtype=torch.bool)
    keep.scatter_(-1, indices, values > -torch.inf)
    return keep.repeat_interleave(block_size, -1)[..., :width]


class RuntimeContext(DeepSeekV4RuntimeContext):
    """State shared by successive layers of one forward pass."""

    hashes: EngramHashes
    prefix: DeepSeekV41PrefixCache | None = None

    def reset(self, slots, h, pre=None):
        self.verify_width = 1
        self.slots = slots
        if pre is None:
            pre = h.new_zeros(h.shape[:2], dtype=torch.float32)
            pre[:, 0] = 1
        self.pre = pre
        self.freqs = {}

    def begin(self, delta, slots, h, width=1, pre=None):
        self.reset(slots, h, pre)
        self.delta = delta
        self.history = HistoryIndices(slots, delta, width)
        self.targets: list[torch.Tensor] = []
        self.verify_width = width if self.history.verify else 1
        self.positions = delta.delta_position_ids_tensor_device
        self.seq = delta.delta_seq_ids_tensor_device
        self.starts = delta.old.lens_tensor_device
        self.lengths = delta.delta_lens_tensor_device
        self.offsets = self.positions - self.starts[self.seq]
        self.candidates: torch.Tensor | None = None
        self.compressed: PagedKVCacheAccessor | None = None
        self.latent = None
        self.initial_prefill = not delta.is_decode_stage and delta.old.max_len == 0
        self.compressed_indices = None
        self.compressed_lens = None
        self.query_starts = self.positions if delta.is_decode_stage else self.starts
        self.seq_ids = torch.arange(
            delta.batch_size, device=h.device, dtype=torch.int32
        )

    def begin_draft(self, h, starts, slots, size, window_size, capacity):
        batch = starts.size(0)
        self.reset(slots, h)
        cols = torch.arange(size + window_size, device=h.device)
        self.positions = (starts[:, None] + cols[:size]).flatten()
        self.window_positions = (
            (starts - window_size).clamp_min(0)[:, None] + cols[:window_size]
        ) % capacity
        # Place the complete noise block first so all valid indices form a prefix.
        base = torch.arange(batch, device=h.device)[:, None] * cols.numel()
        indices = torch.where(cols < starts[:, None] + size, base + cols, -1)
        self.indices = indices.int().repeat_interleave(size, dim=0)

    def prepare_window(self, size: int, physical_size: int):
        self.window_size = size
        self.physical_size = physical_size
        if self.delta.is_decode_stage:
            self.indices = get_decode_window_topk_idxs_v4(
                size, self.query_starts, physical_size
            ).int()
        else:
            self.sliding = self.starts.clamp(max=size) + self.lengths
            self.indices = get_chunked_prefill_topk_idxs_v4_flat(
                size, self.starts, self.seq, self.offsets, self.sliding
            )

            if self.initial_prefill:
                self.write_mask = self.positions >= self.lengths[self.seq] - size
                self.query_base = self.delta.delta_prefix_lens_tensor_device[
                    self.seq, None
                ]
                self.indices = self._global_indices(self.indices)

    def _global_indices(self, indices):
        return torch.where(indices >= 0, indices + self.query_base, -1).int()

    def select(self, indices: torch.Tensor, ratio: int):
        # The packed selection stays valid until the next index source.
        if self.delta.is_decode_stage:
            self.compressed_indices = indices.unsqueeze(1)
        else:
            sliding = self.sliding
            if self.initial_prefill:
                # FlashMLA reads [all window rows, all latent rows]. The last
                # token of each group holds its completed latent.
                indices = torch.where(indices >= 0, (indices + 1) * ratio - 1, -1)
                sliding = torch.full_like(self.lengths, self.positions.numel())
            self.indices = left_pack_prefill_window_and_compress_topk_v4_flat(
                self.window_size,
                self.starts,
                self.seq,
                self.offsets,
                sliding,
                indices,
            )
            if self.initial_prefill:
                self.indices = self._global_indices(self.indices)
            else:
                self.compressed_lens = self.delta.new.lens_tensor_device // ratio


class Compressor(nn.Module):
    def __init__(self, args, ratio):
        super().__init__()
        dtype = torch.float32 if ratio == 2 else torch.bfloat16
        self.wkv = NormalLinear(args.dim, args.head_dim, has_bias=False, dtype=dtype)
        if ratio == 2:
            self.wgate = NormalLinear(
                args.dim, args.head_dim, has_bias=False, dtype=dtype
            )
        self.norm = RMSNorm(args.head_dim, args.norm_eps)
        self.ratio = ratio

    def forward(self, x: torch.Tensor, ctx: RuntimeContext, window) -> torch.Tensor:
        if self.ratio == 1:
            return self.norm(apply_per_position(self.wkv, ctx.verify_width, x))
        # Preserve the left half of a pair across chunks and speculative steps.
        inputs = x.float()
        kv = project_fp32(self.wkv, inputs, ctx.verify_width)
        score = project_fp32(self.wgate, inputs, ctx.verify_width)
        prev = torch.arange(x.size(0), device=x.device) - 1
        first = (ctx.offsets == 0)[:, None]

        def previous(rows, state):
            carry = window.kv[state]
            result = torch.where(first, ctx.history.read(carry)[ctx.seq], rows[prev])
            ctx.history.save(carry, rows)
            return result

        left = previous(kv, "pending_kv_state")
        gate = previous(score, "pending_score_state")
        pooled = torch.lerp(left, kv, torch.sigmoid(score - gate))
        return self.norm(pooled.to(x.dtype))


class Indexer(DeepSeekV4IndexProjections):
    def __init__(self, args, prefix, layer_id):
        super().__init__(
            args,
            checkpoint_prefix=prefix,
            compress_ratio=args.compress_ratios[layer_id],
        )
        self.layer_id = layer_id
        self.source = args.candidate_source_layer
        self.count = args.candidate_topk_blocks
        self.block_size = args.candidate_block_size
        if layer_id in args.kv_source_layers:
            self.wk = NormalLinear(args.head_dim, self.head_dim, has_bias=False)
            self.k_norm = RMSNorm(self.head_dim, args.norm_eps)

    def forward(self, x, qr, freqs, ctx: RuntimeContext) -> torch.Tensor:
        ratio = self.compress_ratio
        width = (
            self.max_seq_len if ctx.delta.is_decode_stage else ctx.delta.new.max_len
        ) // ratio
        lengths = (ctx.positions[:, None] + 1) // ratio
        # No scores are needed when every visible key is selected.
        if width <= self.index_topk:
            indices = torch.arange(width, device=x.device)
            return torch.where(indices < lengths, indices, -1).int()
        q = self.wq_b(qr).view(-1, self.n_local_heads, self.head_dim)
        apply_rotary_emb_v4(q.unsqueeze(0), freqs, rope_dim=self.rope_head_dim)
        quantize_activation_(q, fp4=True)
        weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads**-0.5)
        assert ctx.compressed is not None
        table = ctx.compressed.block_table
        if not ctx.delta.is_decode_stage or ctx.verify_width > 1:
            table = table[ctx.seq]
        scores = bf16_index_score_paged_kv(
            q.unsqueeze(1),
            weights,
            ctx.compressed.kv["indexer_compressed"],
            table,
            lengths,
            width,
        )
        scores = get_tp_group().all_reduce(scores)
        if width > self.count * self.block_size:
            if self.layer_id == self.source:
                ctx.candidates = candidate_blocks(
                    scores, lengths, self.count, self.block_size
                )
            elif self.layer_id > self.source:
                assert ctx.candidates is not None
                scores.masked_fill_(~ctx.candidates, -torch.inf)
        indices = scores.topk(self.index_topk, sorted=False).indices.sort(-1).values
        return torch.where(indices < lengths, indices, -1).int()


class Attention(DeepSeekV4AttentionBase):
    def _init_compression(self, args, checkpoint_prefix):
        self.quantize_wo_a_input = getattr(args, "quantize_wo_a_input", False)
        self.compressor = (
            Compressor(args, self.compress_ratio)
            if self.layer_id in args.kv_source_layers
            else None
        )
        self.indexer = (
            Indexer(args, f"{checkpoint_prefix}.indexer", self.layer_id)
            if self.layer_id in args.index_source_layers
            else None
        )

    def _publish(self, x, window, ctx: RuntimeContext):
        assert self.compressor is not None and self.indexer is not None
        assert isinstance(self.compressed_cache, PagedKVCache)
        assert self.freqs_cis is not None
        cache = self.compressed_cache.get_accessor(self.layer_id)
        ctx.compressed = cache
        ratio = self.compress_ratio
        positions = ctx.positions // ratio
        valid = (ctx.positions + 1) % ratio == 0
        latent = self.compressor(x, ctx, window)
        # The index projection consumes the unrotated latent. Both keys use
        # the position of the first token in the group.
        key = self.indexer.k_norm(
            apply_per_position(self.indexer.wk, ctx.verify_width, latent)
        )
        freqs = self.freqs_cis[positions * ratio]
        apply_rotary_emb_v4(key.unsqueeze(0), freqs, rope_dim=self.rope_head_dim)
        apply_rotary_emb_v4(latent.unsqueeze(0), freqs, rope_dim=self.rope_head_dim)
        quantize_activation_(key, fp4=True)
        quantize_activation_(latent, fp4=True, group_size=16)
        if ctx.initial_prefill:
            ctx.latent = latent
        masked_write_kv_cache(
            key,
            cache.kv["indexer_compressed"],
            cache.block_table,
            ctx.slots,
            positions,
            ctx.seq,
            valid,
        )
        _append_deepseek_v4_flashmla_paged_cache(
            cache.kv["compressed"],
            cache.block_table,
            latent,
            positions,
            ctx.seq,
            valid_mask=valid,
        )

    def forward(self, x, freqs_cis, is_mtp: bool = False) -> torch.Tensor:
        ctx = cast(RuntimeContext, self.runtime_context)
        if self.rope_theta not in ctx.freqs:
            assert self.freqs_cis is not None
            ctx.freqs[self.rope_theta] = self.freqs_cis[ctx.positions]
        freqs = ctx.freqs[self.rope_theta]
        # The low-rank query is replicated across TP. Independently tuned
        # RMSNorm reductions can cross an FP8 rounding boundary before wq_b.
        qr = self.q_norm(self.wq_a(x), impl="cuda" if chitu_backend else "torch")
        q = self.wq_b(qr).view(-1, self.n_local_heads, self.head_dim)
        kv = self.kv_norm(self.wkv(x))
        apply_rotary_emb_v4(
            q.unsqueeze(0), freqs, rope_dim=self.rope_head_dim, k=kv.unsqueeze(0)
        )
        quantize_activation_(kv, fp4=False)
        out = self._attend(q, kv, ctx, x, qr, freqs).view(
            -1, self.n_local_heads, self.head_dim
        )
        apply_rotary_emb_v4(
            out.unsqueeze(0), freqs, rope_dim=self.rope_head_dim, inverse=True
        )
        # The grouped projection bypasses the linear layer's activation quantizer.
        if self.quantize_wo_a_input:
            # FlashMLA prefill can return a slice of a padded head dimension.
            out = out.contiguous()
            quantize_activation_(out, fp4=False)
        weight = self._dequant_wo_a().view(self.n_local_groups, self.o_lora_rank, -1)
        return self._project_output(out, weight)

    def _attend(self, q, kv, ctx: RuntimeContext, x, qr, freqs) -> torch.Tensor:
        assert isinstance(self.cache, PagedKVCache)
        window = self.cache.get_accessor(self.layer_id)
        if ctx.prefix is not None:
            ctx.prefix.save_window(self.layer_id, kv)
        if self.compressor is not None:
            self._publish(x, window, ctx)
        if self.indexer is not None:
            ctx.select(self.indexer(x, qr, freqs, ctx), self.compress_ratio)
        if ctx.initial_prefill:
            # No history to gather. Keep the training precision for attention,
            # and write only the tail that will be read by subsequent steps.
            _append_deepseek_v4_flashmla_paged_cache(
                window.kv["sliding_window"],
                window.block_table,
                kv,
                ctx.positions,
                ctx.seq,
                window_size=ctx.physical_size,
                valid_mask=ctx.write_mask,
            )
            if ctx.latent is not None:
                kv = torch.cat((kv, ctx.latent))
            return self.attn_backend.csa_hca_prefill_ragged_qkvo(
                q, kv, self.attn_sink, ctx.indices, self.softmax_scale
            )
        if ctx.delta.is_decode_stage:
            q = q.unsqueeze(1)

        def attend(query, current, starts, indices, compressed):
            return self.attn_backend.csa_hca(
                query,
                window,
                self.attn_sink,
                indices,
                self.softmax_scale,
                current_kv=current,
                compressed_cache=ctx.compressed,
                start_positions=starts,
                cache_slots=ctx.slots,
                cache_seq_ids=ctx.seq_ids,
                window_size=ctx.window_size,
                physical_window_size=ctx.physical_size,
                compress_ratio=self.compress_ratio or None,
                seqlens=None if ctx.delta.is_decode_stage else ctx.lengths,
                compressed_lens=ctx.compressed_lens,
                compressed_topk_idxs=compressed,
            )

        return apply_per_position(
            attend,
            ctx.verify_width,
            q,
            kv,
            ctx.query_starts,
            ctx.indices,
            ctx.compressed_indices,
        )


class Block(TransformerBlockDeepSeekV4):
    attention_cls = Attention

    def __init__(
        self, layer_id, args, cache_dict, attn_backend, op_impl, runtime_context
    ):
        super().__init__(
            layer_id, args, cache_dict, attn_backend, op_impl, runtime_context
        )
        self.engram = (
            Engram(layer_id, args) if layer_id in args.engram_layer_ids else None
        )
        self.is_last = layer_id == args.n_layers - 1
        self.capture_input = (
            self.attn.cache.mtp_size > 1 and layer_id in args.dspark_target_layer_ids
        )

    def forward(self, x, freqs_cis, is_mtp: bool = False) -> torch.Tensor:
        ctx = cast(RuntimeContext, self.attn.runtime_context)
        if self.engram is not None:
            x = self.engram(x, ctx.hashes)
        if self.capture_input:
            ctx.targets.append(x.mean(dim=1))
        for hc, norm, sublayer in (
            (self.hc_attn, self.attn_norm, self.attn),
            (self.hc_ffn, self.ffn_norm, self.ffn),
        ):
            ctx.pre, post, comb, h = mhc_delayed_pre(
                x,
                ctx.pre,
                hc.fn,
                hc.hc_scale,
                hc.hc_base,
                hc.rms_eps,
                hc.hc_pre_eps,
                hc.sinkhorn_repeat,
            )
            h = norm(h)
            output = sublayer(h, freqs_cis) if sublayer is self.attn else sublayer(h)
            x = mhc_post(output, x, post, comb)
        if self.is_last:
            return (ctx.pre[..., None] * x.float()).sum(1).to(x.dtype)
        return x


class DSparkAttention(Attention):
    """Attend to the committed target window and the entire noncausal noise block."""

    def reset_runtime_buffers(self, device):
        super().reset_runtime_buffers(device)
        self.kv_cache = torch.empty(
            self.cache.num_hot_req,
            self.window_size + self.cache.mtp_size,
            self.head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        assert isinstance(self.cache, DeepSeekV4SlidingWindowPagedKVCache)
        self.cache.register_slot_state(
            f"dspark.{self.layer_id}", self.layer_id, self.kv_cache
        )

    def seed(self, main_x, freqs, slots, positions, seq, mask, prefix):
        kv = self.kv_norm(self.wkv(main_x))
        apply_rotary_emb_v4(kv.unsqueeze(0), freqs, rope_dim=self.rope_head_dim)
        quantize_activation_(kv, fp4=False)
        masked_write_kv_cache(kv, self.kv_cache, None, slots, positions, seq, mask)
        if prefix is not None:
            prefix.save_draft(self.layer_id, kv)

    def _attend(self, q, kv, ctx, x, qr, freqs):
        history = self.kv_cache[ctx.slots[:, None], ctx.window_positions]
        kv = torch.cat((kv.unflatten(0, (len(ctx.slots), -1)), history), dim=1)
        return self.attn_backend.csa_hca_prefill_ragged_qkvo(
            q, kv.flatten(0, 1), self.attn_sink, ctx.indices, self.softmax_scale
        )


class DSparkBlock(Block):
    attention_cls = DSparkAttention
    main_proj: nn.Module
    main_norm: RMSNorm
    norm: RMSNorm
    markov_head: nn.Sequential

    @property
    def draft_attention(self) -> DSparkAttention:
        return cast(DSparkAttention, self.attn)


class DSpark(nn.ModuleList):
    """The checkpoint stores several stages under one logical MTP head."""

    def __init__(
        self, layer_id, args, cache_dict, attn_backend, op_impl, runtime_context
    ):
        args = copy(args)
        # A short draft still runs the full noise block, including its RoPE lookups.
        args.max_seq_len += max(
            0, args.dspark_block_size + 1 - cache_dict["main"].mtp_size
        )
        args.n_routed_experts = args.dspark_n_routed_experts
        args.n_activated_experts = args.dspark_n_activated_experts
        super().__init__(
            DSparkBlock(
                layer_id + i, args, cache_dict, attn_backend, op_impl, runtime_context
            )
            for i in range(args.dspark_n_layers)
        )
        first, last = self.stages[0], self.stages[-1]
        first.main_proj = LocalLinear(
            args.dim * len(args.dspark_target_layer_ids),
            args.dim,
            has_bias=False,
            checkpoint_prefix=f"layers.{layer_id}.0.main_proj",
        )
        first.main_norm = RMSNorm(args.dim, args.norm_eps)
        last.is_last = True
        last.norm = RMSNorm(args.dim, args.norm_eps)
        last.markov_head = nn.Sequential()
        last.markov_head.add_module(
            "embed",
            ParallelEmbeddingDeepSeekV4(args.vocab_size, args.dspark_markov_rank),
        )
        last.markov_head.add_module(
            "head", ParallelHeadDeepSeekV4(args.vocab_size, args.dspark_markov_rank)
        )
        self.block_size = args.dspark_block_size
        self.noise = args.dspark_noise_token_id
        self.window_size = args.window_size
        self.hc_mult = args.hc_mult

    @property
    def stages(self) -> Sequence[DSparkBlock]:
        return cast(Sequence[DSparkBlock], self)

    def seed(self, ctx: RuntimeContext):
        # The same target features seed every stage. Keep speculative rows
        # beyond the visible window until verification selects a prefix.
        first = self.stages[0]
        main_x = first.main_norm(first.main_proj(torch.cat(ctx.targets, dim=-1)))
        ctx.targets.clear()
        attn = first.draft_attention
        assert attn.freqs_cis is not None
        freqs = attn.freqs_cis[ctx.positions]
        slots = ctx.slots[ctx.seq]
        positions = ctx.positions % attn.kv_cache.size(1)
        mask = ctx.offsets >= ctx.lengths[ctx.seq] - self.window_size
        for stage in self.stages:
            stage.draft_attention.seed(
                main_x, freqs, slots, positions, ctx.seq, mask, ctx.prefix
            )

    def forward(self, tokens, starts, slots, embed, head, count):
        attn = self.stages[0].draft_attention
        ctx = cast(RuntimeContext, attn.runtime_context)
        batch = tokens.size(0)
        size = self.block_size
        ids = tokens.new_full((batch, size), self.noise)
        ids[:, 0] = tokens
        h = embed(ids.flatten()).unsqueeze(1).repeat(1, self.hc_mult, 1)
        ctx.begin_draft(h, starts, slots, size, self.window_size, attn.kv_cache.size(1))
        for stage in self.stages:
            h = stage(h, None)
        h = h.view(batch, size, -1)[:, :count]
        return head(self.stages[-1].norm(h.contiguous().flatten(0, 1))).view(
            batch, count, -1
        )


@register_model(ModelType.DEEPSEEK_V41)
class TransformerDeepSeekV41(TransformerDeepSeekV4):
    block_cls = Block
    mtp_block_cls = DSpark

    @cached_property
    def runtime_context(self) -> RuntimeContext:
        return RuntimeContext()

    @property
    def dspark(self) -> DSpark:
        return cast(DSpark, self.layers[-1])

    @property
    def main_cache(self) -> DeepSeekV4SlidingWindowPagedKVCache:
        return cast(DeepSeekV4SlidingWindowPagedKVCache, self.cache_dict["main"])

    def _init_pre_layers(self):
        from chitu.backend import Backend

        if not triton:
            raise NotImplementedError("DeepSeek-V4.1 requires Triton")
        super()._init_pre_layers()
        if self.pp_stage != 0:
            return
        assert Backend.tokenizer is not None
        self.hash_ngrams = NgramHash(
            self.params,
            Backend.tokenizer.model,
            self.max_batch_size_per_dp,
            self.device,
            self.mtp_size,
        )
        self.main_cache.register_slot_state(
            "engram_history", 0, self.hash_ngrams.history
        )

    def _init_post_layers(self):
        self.norm = RMSNorm(self.params.dim, self.params.norm_eps)
        self.head = ParallelHeadDeepSeekV4(self.params.vocab_size, self.params.dim)

    def _begin_stage(self, h, pre=None):
        cache = self.main_cache
        delta = cache.seq_len_delta
        slots = (
            self.runtime_context.decode_cache_slots if delta.is_decode_stage else None
        )
        if slots is None:
            slots = torch.as_tensor(
                cache.get_deepseek_v4_cache_slots(delta), device=h.device
            )
        self.runtime_context.begin(delta, slots, h, self.mtp_size, pre)
        self.runtime_context.prepare_window(self.params.window_size, cache.block_size)
        prefix = self.cache_dict.get("compressed_1")
        self.runtime_context.prefix = (
            prefix
            if not delta.is_decode_stage
            and isinstance(prefix, DeepSeekV41PrefixCache)
            and prefix.recording
            else None
        )

    def _pre_layers(self, h, **args):
        x = super()._pre_layers(h, **args)
        self._begin_stage(x)
        ctx = self.runtime_context
        hashes = self.hash_ngrams(h, ctx.history, ctx.delta, ctx.prefix)
        ctx.hashes = self._gather_hashes(hashes, decode=ctx.delta.is_decode_stage)
        return x

    def _gather_hashes(self, hashes: torch.Tensor, *, decode: bool) -> EngramHashes:
        group = engram_dp_group()
        if group is None:
            return EngramHashes(hashes)
        if decode:
            width = self.max_batch_size_per_dp * self.mtp_size
        else:
            counts = hashes.new_empty(group.group_size)
            group.all_gather_into_tensor(counts, hashes.new_tensor([len(hashes)]))
            sizes = counts.tolist()
            width = max(sizes)
            if width == 0:
                return EngramHashes(hashes)
            # Uneven collectives cost more launches. Keep the fast path for
            # small batches and when padding costs less than 1K embeddings.
            total = sum(sizes)
            if total > 1024 and group.group_size * width - total >= 1024:
                gathered = group.all_gatherv_into_tensor(
                    hashes.flatten(1).contiguous(), input_size_per_rank=sizes
                )
                return EngramHashes(gathered.unflatten(1, hashes.shape[1:]), sizes)
        gathered = hashes.new_empty((group.group_size * width, *hashes.shape[1:]))
        group.all_gather_into_tensor(gathered, pad_tensor(hashes, width).contiguous())
        return EngramHashes(gathered)

    def _requires_empty_token_collective(self) -> bool:
        return (
            engram_dp_group() is not None or super()._requires_empty_token_collective()
        )

    def _empty_forward(self, *, decode: bool) -> None:
        # An idle rank still owns rows requested by peers. Interleave their
        # lookups with the expert collectives in the same order as Block.forward.
        hashes = None
        if self.pp_stage == 0:
            offsets = self.hash_ngrams.offsets
            hashes = self._gather_hashes(
                offsets.new_empty((0, *offsets.shape)), decode=decode
            )
        needs_ffn = super()._requires_empty_token_collective()
        for layer in cast(Sequence[Block], self.non_mtp_layers):
            if layer.engram is not None:
                assert hashes is not None
                layer.engram.lookup(hashes, self.dummy_input)
            if needs_ffn:
                layer.ffn(self.dummy_input)

    @torch.inference_mode()
    def empty_prefill(self):
        """Participate in prefill collectives without changing request history."""
        if engram_dp_group() is None:
            return super().empty_prefill()
        self.cp_context.set_step_active(False)
        self._empty_forward(decode=False)

    @torch.inference_mode()
    def empty_decode(self):
        """Participate in decode collectives without a local batch."""
        if engram_dp_group() is None:
            return super().empty_decode()
        self._empty_forward(decode=True)
        return self.graph_dummy_output

    def get_pipeline_payload_shape(self, num_tokens: int) -> list[int]:
        # Delayed mHC needs one FP32 pre-mix coefficient per BF16 stream.
        return [num_tokens, self.params.hc_mult * (self.params.dim + 2)]

    def _pack_pipeline(self, h):
        if self.pp_stage == self.pp_end_stage:
            return h
        pre = self.runtime_context.pre.view(h.dtype)
        return torch.cat((h.flatten(), pre.flatten())).view(
            self.get_pipeline_payload_shape(len(h))
        )

    def _unpack_pipeline(self, payload):
        if self.pp_stage == 0:
            return payload
        # The async prefill receive can own this buffer on a different stream.
        if payload.is_cuda:
            payload.record_stream(torch.cuda.current_stream())
        n, hc, dim = len(payload), self.params.hc_mult, self.params.dim
        flat = payload.view(-1)
        end = n * hc * dim
        h = flat[:end].view(n, hc, dim)
        pre = flat[end:].view(torch.float32).view(n, hc)
        self._begin_stage(h, pre)
        return h

    def prefill_pipeline(self, tokens, hiddens, output_token_offsets, **args):
        h = super().prefill_pipeline(
            tokens, self._unpack_pipeline(hiddens), output_token_offsets, **args
        )
        return self._pack_pipeline(h)

    def decode_pipeline(self, tokens, freqs_cis):
        h = super().decode_pipeline(self._unpack_pipeline(tokens), freqs_cis)
        return self._pack_pipeline(h)

    def _post_layers(self, h):
        return self.head(self.norm(h), self.runtime_context.verify_width)

    def _get_layer_mtp_prefix_mapping(self, i):
        # All three checkpoint stages belong to a single speculative step.
        return ("mtp.", f"layers.{self.params.n_layers}.", {})

    def _layer_expert_ids(self, layer_id, local_experts):
        if layer_id == self.params.n_layers:
            return range(self.params.dspark_n_routed_experts)
        return local_experts

    def _pre_layers_mtp(self, h, **args):
        # DSpark only embeds the anchor and noise when a draft is requested.
        return h

    def mtp_prefill(self, x, h, freqs_cis):
        self.dspark.seed(self.runtime_context)

    def update_mtp_hidden_states(self, mtp_hidden_states, *, is_draft) -> None:
        self.dspark.seed(self.runtime_context)

    def prepare_draft_hidden_states(self, tasks):
        # Acceptance has already updated each request's committed length.
        self.main_cache.prepare_mtp_cache_decode(tasks, 1)

    @cached_property
    def _dspark_forward(self):
        # A single DSpark forward predicts the whole block. Only the Markov
        # correction and sampling depend on earlier proposals in the block.
        @make_dispatched_graphed_callables(
            args_max_nelem=(self.max_batch_size_per_dp,) * 3,
            kwargs_max_nelem={},
            enable=self.use_cuda_graph,
            graph_pool=self._mtp_graph_pool,
        )
        def project(tokens, starts, slots):
            return self.dspark(
                tokens, starts, slots, self.embed, self.head, self.mtp_size - 1
            )

        return project

    @torch.inference_mode()
    def draft(self, tasks, last_tokens):
        from chitu.backend import Backend

        if self.pp_stage != self.pp_end_stage or not last_tokens.numel():
            return None
        cache = self.main_cache
        delta = cache.mtp_seq_len_delta
        slots = torch.as_tensor(
            cache.get_deepseek_v4_cache_slots(delta), device=last_tokens.device
        )
        logits = self._dspark_forward(
            len(last_tokens), last_tokens, delta.old.lens_tensor_device, slots
        )
        markov_head = self.dspark.stages[-1].markov_head

        def forward(step, previous):
            return logits[:, step - 1].float() + markov_head(previous).float()

        assert Backend.executor is not None
        sampler = Backend.executor.sampler
        drafts = self._sample_draft_eager(last_tokens, sampler, forward)
        return drafts if sampler is not None else None

    def _get_non_layer_prefix_mappings(self):
        return [
            (f"{name}.", f"{name}.")
            for name in ("embed", "norm", "head")
            if hasattr(self, name)
        ]

    def _get_tensor_column_parallel_layer_names(self):
        return super()._get_tensor_column_parallel_layer_names() + [r"\.engram\.wkv\."]

    def prefetch_state_dict(self, state_dict):
        if not self.params.engram_offload:
            return super().prefetch_state_dict(state_dict)

        # Keep the mmap slices out of GPU staging and CPU prefetch clones.
        # GPU preprocessing uses load_state_dict(assign=False) to copy them.
        pending = {}
        for name, tensor in state_dict.items():
            if ".engram.table." not in name:
                pending[name] = tensor
            elif not self.gpu_preprocess:
                dst = self.get_parameter(name).detach()
                # Leave shape errors to load_state_dict. copy_ would broadcast.
                if dst.shape == tensor.shape:
                    state_dict[name] = dst.copy_(tensor)
        state_dict.update(super().prefetch_state_dict(pending))
        return state_dict

    def _normalize_hf_state_dict_keys(self, state_dict):
        checkpoint = super()._normalize_hf_state_dict_keys(state_dict)
        for name in list(checkpoint):
            if ".engram.embed." in name:
                # Slice the mmap before any device transfer or dtype conversion.
                value = checkpoint.pop(name)
                value = value[engram_table_slice(value.size(0))]
                if name.endswith(".scale"):
                    value = value.view(torch.uint8)
                checkpoint[name.replace(".engram.embed.", ".engram.table.")] = value
        return checkpoint
