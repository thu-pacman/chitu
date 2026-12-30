# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 backbone with shared loop weights and two causal KV banks."""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from typing_extensions import override

from chitu.attn_backend import FlashMLABackend, TritonAttnBackend
from chitu.batched_freqs_cis import BatchedFreqsCis
from chitu.distributed.parallel_state import get_dcp_group
from chitu.kv_cache import DenseKVCache, PagedKVCache
from chitu.models.model import RMSNormResidual
from chitu.models.model_glm52 import (
    AttentionGLM52,
    TransformerBlockGLM52,
    TransformerGLM52,
)
from chitu.models.model_glm5_next import TransformerGLMVision
from chitu.models.registry import ModelType, register_model
from chitu.ops import append_to_dense_kv_cache
from chitu.ops.decode_cp import compact_dcp_indices


def prepare_loop_indices(
    positions: torch.Tensor,
    seq_ids: torch.Tensor | None,
    cache: DenseKVCache | PagedKVCache,
    window: int,
) -> Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Prepare the shared virtual table and causal window once per step."""
    if isinstance(cache, DenseKVCache):
        # Each active dense request occupies a single page. The prepared
        # view can start part-way through the underlying batch allocation.
        view = cache.prepared_cache["kv_lora_k_pe"]
        first = view.storage_offset() // view.stride(1)
        table = torch.arange(
            first, first + view.shape[1], device=positions.device, dtype=torch.int32
        )[:, None]
        block_size = view.shape[2]
        rank, size = 0, 1
    else:
        table = cache.get_gpu_block_table()
        block_size = cache.block_size
        rank, size = cache.dcp_rank, cache.dcp_size
    pages = cache.num_blocks
    # The high half of the virtual sequence maps to the second bank. The
    # same position may contribute once from each bank to the joint softmax.
    bank_stride = table.shape[1] * block_size * size
    pos = positions.to(torch.int32)[:, None]
    tail = pos - torch.arange(window, dtype=torch.int32, device=pos.device)
    tail = torch.where(tail >= 0, tail + bank_stride, -1)
    table = torch.cat((table, torch.where(table >= 0, table + pages, -1)), dim=1)

    def map_topk(topk):
        # The short-prefill indexer emits an unmasked arange.
        prefix = topk.masked_fill(topk > pos, -1)
        return compact_dcp_indices(
            torch.cat((prefix, tail), dim=1),
            table,
            seq_ids,
            block_size,
            rank,
            size,
            2 * pages,
        )

    return map_topk


def mrope_axes(section):
    """Interleave temporal, height and width pairs until each quota is filled."""
    remaining = list(section)
    axes = []
    for pair in range(sum(remaining)):
        axis = pair % 3
        while not remaining[axis]:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return axes


def vision_positions(positions, seq_ids, grids, merge_size, batch_size):
    """Map a ragged prefill chunk to THW coordinates and decode offsets."""
    coords = positions[:, None].expand(-1, 3).clone()
    deltas = [0] * batch_size
    for frames, height, width, start, owner in grids:
        h, w = height // merge_size, width // merge_size
        length = frames * h * w
        offset = positions - start
        in_request = seq_ids == owner
        inside = in_request & (offset >= 0) & (offset < length)
        shift = max(frames, h, w) - length
        # Fixed-size operations avoid a device synchronization per image span.
        after = in_request & (offset >= length)
        thw = torch.stack((offset // (h * w), offset // w % h, offset % w), -1)
        coords = torch.where(
            inside[:, None],
            thw + start + deltas[owner],
            coords + after[:, None] * shift,
        )
        deltas[owner] += shift
    return coords, deltas


class AttentionGLM54(AttentionGLM52):
    @override
    def forward(self, x, freqs_cis, is_mtp=False, *, replay=None):
        if replay is None:
            return super().forward(x, freqs_cis, is_mtp)

        # The first pass already wrote the indexer cache. Only the new
        # latent KV is appended, at the same positions in the second bank.
        delta = self.cache.get_seq_len_delta()
        q_nope_out, q_pe_out = self._alloc_q_out(x, x.shape[0], delta)
        _, kv, q_nope, q_pe, kv_lora, *_ = self._project_mla_q_latent_kv(
            x,
            freqs_cis,
            x.shape[0],
            cp_active=self.cp_context.step_active and not delta.is_decode_stage,
            skip_indexer=True,
            seq_len_delta=delta,
            q_rotary_out=q_pe_out,
        )
        q_nope = self._absorb_query_and_norm_kv(q_nope, kv_lora, kv.dtype, q_nope_out)
        backend = self.attn_backend
        q_pe, kv = backend._unpack_mla_inputs(q_nope, q_pe, kv)
        local = self.cache.layer_id_map.to_local(self.layer_id)
        second = self.cache.layer_id_map.to_global(local + 1)
        accessor = self.cache.get_accessor(second)
        if isinstance(self.cache, DenseKVCache):
            append_to_dense_kv_cache(
                accessor.kv["kv_lora_k_pe"],
                kv,
                delta.delta_position_ids_tensor_device,
                delta.delta_seq_ids_tensor_device,
                use_i64_offsets=accessor.use_i64_offsets,
            )
            storage = self.cache.kv_buffer
        else:
            backend._update_local_paged_mla_kv(accessor, kv, delta)
            storage = self.cache.paged_kv_cache
        banks = storage["kv_lora_k_pe"][local : local + 2].flatten(0, 1)
        indices, lengths = replay
        output = backend.mla_from_slots(
            q_nope,
            q_pe,
            banks,
            indices,
            lengths,
            softmax_scale=self.softmax_scale,
            comm_group=(get_dcp_group() if backend._should_use_dcp(accessor) else None),
        )
        output = self.kv_b_proj_absorb_2(output, contiguous_output=True)
        return self._final_output(output, x, x.shape[0])


class TransformerBlockGLM54(TransformerBlockGLM52):
    attention_cls = AttentionGLM54

    @override
    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: BatchedFreqsCis,
        is_mtp: bool = False,
        residual: torch.Tensor | None = None,
        *,
        replay: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """On the second loop pass, replay supplies KV slots and valid counts per query."""
        if residual is None:
            assert not isinstance(self.input_layernorm, RMSNormResidual)
            normed_x = self.input_layernorm(x, compute_dtype=x.dtype)
        else:
            assert isinstance(self.input_layernorm, RMSNormResidual)
            x, normed_x = self.input_layernorm(x, residual, compute_dtype=x.dtype)
        x, normed_x = self.post_attention_layernorm(
            self.self_attn(normed_x, freqs_cis, is_mtp, replay=replay),
            x,
            compute_dtype=x.dtype,
        )
        residual_x = x
        x = self.mlp(normed_x)
        return x, residual_x


@register_model(ModelType.GLM_5_4)
class TransformerGLM54(TransformerGLM52, TransformerGLMVision):
    block_cls = TransformerBlockGLM54
    gate_names = ("loop_region_gate_1_0", "loop_region_gate_1_1")

    @override
    def _init_layers(self, cache_dict, attn_backend, op_impl):
        p = self.params
        self.loop_start = p.loop_prelude_layers
        self.loop_end = self.loop_start + p.loop_layers
        if (
            p.loop_cycles != len(self.gate_names)
            or p.loop_layers < 1
            or p.loop_swa_window < 1
            or self.loop_end + p.loop_coda_layers != p.n_layers
        ):
            raise ValueError(
                "GLM-5.4 requires two cycles and a complete prelude, loop and coda"
            )
        if (
            not isinstance(cache_dict["main"], (DenseKVCache, PagedKVCache))
            or type(attn_backend) not in (FlashMLABackend, TritonAttnBackend)
            or self.mla_absorb != "absorb-without-precomp"
        ):
            raise NotImplementedError(
                "GLM-5.4 requires FlashMLA or Triton with mla_absorb=absorb-without-precomp"
            )
        # Both loop gates and the coda consume the complete residual.
        self.residual_start_layers = (self.loop_start, self.loop_end)
        super()._init_layers(cache_dict, attn_backend, op_impl)
        self.owns_loop = (
            self.local_begin_layer_id <= self.loop_start < self.local_end_layer_id
        )
        if self.owns_loop:
            for name in self.gate_names:
                self.add_module(name, torch.nn.Linear(p.dim, 1))

    @override
    def _get_layer_i_prefixes(self, i):
        prefixes = super()._get_layer_i_prefixes(i)
        if i == self.loop_start:
            prefixes.extend(f"{name}." for name in self.gate_names)
        return prefixes

    @override
    def _get_non_layer_prefix_mappings(self):
        mappings = super()._get_non_layer_prefix_mappings()
        if self.owns_loop:
            mappings.extend((f"{name}.", f"{name}.") for name in self.gate_names)
        return mappings

    @override
    def _prefill_freqs(self, tokens, args):
        if not self._has_visual_payload(args):
            return self.prepare_freqs_cis()
        self._mm_cache_cleanup()
        cache = self.cache_dict["main"]
        delta = cache.seq_len_delta
        grids = args["grid_thw"].tolist()
        args["image_to_req"] = [row[-1] for row in grids]
        if self.cp_context.step_active and tokens is not None:
            args["global_tokens"] = tokens
        coords, offsets = vision_positions(
            delta.delta_position_ids_tensor_device,
            delta.delta_seq_ids_tensor_device,
            grids,
            self.vision_config.spatial_merge_size,
            len(cache.curr_tids),
        )
        for tid, offset in zip(cache.curr_tids, offsets):
            self._mm_state_for_req(tid)["rope_delta"] = offset
        axes = mrope_axes(self.params.mrope_section)
        pairs = torch.arange(len(axes), device=coords.device)
        index = (coords[:, axes], pairs)
        return BatchedFreqsCis(self.freqs_cis_real[index], self.freqs_cis_imag[index])

    @override
    def _pre_layers(self, h, **args):
        # The encoder and its cache consume complete images before CP slicing.
        tokens = args.pop("global_tokens", None)
        if tokens is None:
            return super()._pre_layers(h, **args)
        embeds = super()._pre_layers(tokens, **args)
        return self.cp_context.slice_for_local(embeds, h.shape[0], tokens.shape[0])

    @override
    def _decode_graph_extra_inputs(self, tokens, batch_size):
        if self.mm_cache is None:
            return (), ()
        # MTP flattens several positions per request into the token batch.
        tids = self.cache_dict["main"].curr_tids or ()
        offsets = [self._mm_state_get(tid, {}).get("rope_delta", 0) for tid in tids]
        rope = torch.tensor(offsets, device=tokens.device, dtype=torch.int32)
        return (rope,), (self.max_batch_size_per_dp,)

    _decode_graph_extra_inputs_mtp = _decode_graph_extra_inputs

    def _decode_freqs(self, is_mtp, offsets):
        delta = self.cache_dict["main"].get_seq_len_delta(is_mtp)
        positions = delta.delta_position_ids_tensor_device
        if offsets:
            positions = positions + offsets[0][delta.delta_seq_ids_tensor_device]
        return BatchedFreqsCis(
            self.freqs_cis_real[positions], self.freqs_cis_imag[positions]
        )

    @override
    def _prepare_freqs_cis_for_decode(self, *extra_inputs):
        return self._decode_freqs(False, extra_inputs)

    @override
    def _prepare_freqs_cis_for_decode_mtp(self, *extra_inputs):
        return self._decode_freqs(True, extra_inputs)

    def _split_regions(self, layers):
        layers = tuple(layers)
        start = self.loop_start - self.local_begin_layer_id
        end = self.loop_end - self.local_begin_layer_id
        return layers[:start], layers[start:end], layers[end:]

    @override
    def _run_empty_moe_layers(self, layers):
        # Empty EP peers still participate in both sets of MoE collectives.
        if self.owns_loop:
            prelude, loop, coda = self._split_regions(layers)
            layers = prelude + loop * self.params.loop_cycles + coda
        super()._run_empty_moe_layers(layers)

    @override
    def _run_residual_layers(self, layers, h, freqs_cis):
        if not self.owns_loop:
            return super()._run_residual_layers(layers, h, freqs_cis)
        prelude, loop, coda = self._split_regions(layers)
        h = super()._run_residual_layers(prelude, h, freqs_cis)
        # Keep one tensor per indexer group for this step only. Repeated
        # layers must see their own group's indices, even after later writes.
        anchors = []
        for cycle, name in enumerate(self.gate_names):
            gate = getattr(self, name)
            entry = h
            beta = torch.sigmoid(gate(F.rms_norm(entry, (entry.shape[-1],))))
            residual = None
            if cycle:
                cache = self.cache_dict["main"]
                delta = cache.get_seq_len_delta()
                if self.cp_context.step_active and not delta.is_decode_stage:
                    delta = self.cp_context.get_seq_len_delta_view()
                    assert delta is not None
                map_topk = prepare_loop_indices(
                    delta.delta_position_ids_tensor_device,
                    delta.delta_seq_ids_tensor_device,
                    cache,
                    self.params.loop_swa_window,
                )
            replay = None
            for i, layer in enumerate(loop):
                if cycle and (i == 0 or anchors[i] is not anchors[i - 1]):
                    replay = map_topk(anchors[i])
                h, residual = layer(h, freqs_cis, residual=residual, replay=replay)
                if cycle == 0:
                    assert self._backbone_buf.topk is not None
                    anchors.append(self._backbone_buf.topk)
            h = entry + beta * ((h + residual) - entry)
        return super()._run_residual_layers(coda, h, freqs_cis)
