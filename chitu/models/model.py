# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import itertools
import functools
import operator
from logging import getLogger
from collections import OrderedDict
from typing import Any, Mapping, Optional, Callable, Tuple, cast
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn

from chitu.lazy import eval_lazy
from chitu.task_type import TaskType
from chitu.device_type import is_muxi, is_hygon
from chitu.attn_backend import AttnBackend, NpuAttnBackend
from chitu.batched_freqs_cis import BatchedFreqsCis
from chitu.kv_cache import KVCacheBase, PagedKVCache, DenseKVCache
from chitu.cuda_graph import (
    make_dispatched_graphed_callables,
    cuda_graph_safe_cached_property,
)
from chitu.device_type import is_ascend
from chitu.global_vars import get_global_args, get_timers
from chitu.logging_utils import ChituLogger
from chitu.muxi_utils import (
    Blockfp8LinearMuxiLayoutContigY,
    LinearMuxiLayoutContigY,
    LinearMuxiLayoutNativeY,
)
from chitu.ops.norm import rms_norm_fp8_quant, rms_norm_fp8_quant_available
from chitu.quantization.blockfp8 import PreQuantizedBlockFp8Activation
from chitu.ops import (
    apply_rotary_pos_emb,
    rms_norm,
    rms_norm_residual,
    layer_norm,
    moe_gate,
    add_shared_experts,
)
from chitu.cp_utils import get_cp_context, to_layout
from chitu.cp_linear_attention import build_contiguous_cp_plan, merge_prefix_states
from chitu.distributed.comm_group import CommGroup
from chitu.distributed.parallel_state import (
    get_tp_group,
    get_tp_size,
    get_etp_group,
    get_etp_size,
    get_ep_group,
    get_ep_size,
    get_dp_group,
    get_dp_size,
    get_pp_group,
    get_pp_size,
    get_embed_tokens_lm_head_tp_group,
    get_embed_tokens_lm_head_tp_size,
)
from chitu.distributed.partition import (
    compute_layer_dist_in_pp,
    compute_expert_dist_in_ep,
)
from chitu.moe import get_moe_impl, MoEImplBase
from chitu.moe.token_dispatchers import (
    MoELowLatencyTokenDispatcher,
    MoENormalTokenDispatcher,
)
from chitu.moe.batched_routed_activation import IndexedBatchedRoutedActivation
from chitu.moe.load_balancer import get_moe_load_planner

from chitu.utils import (
    is_layer,
    ceil_div,
    proportion_split,
    prefetch_state_dict,
    fetch_state_dict_to_device,
)
from chitu.quantization import (
    QuantTypes,
    QuantizationRegistry,
    QuantizedLinearBase,
    QuantizedMoeExpertsBase,
    QuantizedAbsorbGemmBase,
    is_lossless_dtype_upcast,
    get_quant_types_from_checkpoint_prefix,
    get_weight_quant_kwargs_from_checkpoint_prefix,
    get_backend_from_checkpoint_prefix,
)
from chitu.quantization.on_load import convert_state_dict_quantization_on_load
from chitu.checkpoint_prefix import CheckpointPrefix
from chitu.hybrid_device import CPUParameter
from chitu.native_layout.base import TensorWithNativeLayout
from chitu.static_tensor import StaticTensor
from chitu.ops.kv_cache import (
    read_from_singleton_paged_kv_cache,
    update_singleton_paged_kv_cache,
)

from chitu.optdep import triton, cinfer_ascendc

_ = bool(cinfer_ascendc)


logger = cast(ChituLogger, getLogger(__name__))
_SHARED_EXPERTS_STREAM: torch.cuda.Stream | None = None


def _make_shared_experts_stream() -> torch.cuda.Stream:
    global _SHARED_EXPERTS_STREAM
    if _SHARED_EXPERTS_STREAM is None:
        _SHARED_EXPERTS_STREAM = torch.cuda.Stream()
    return _SHARED_EXPERTS_STREAM


def prepare_linear_attention_cp_chunk(x, seq_len_delta, cp_ctx, cache_accessor, kernel):
    """Prepare the common KDA/linear-attention CP prefill state.

    Returns ``(plan, x_local, restore_route, local_cu, conv_state,
    recurrent_state, conv_state_local, seq_lens, cu)`` or ``None`` when
    contiguous CP is not applicable. Projections and operator selection stay in
    the model layer.
    """
    group = cp_ctx.cp_group.gpu_group if cp_ctx.cp_group is not None else None
    if group is None:
        return None

    seq_lens = list(seq_len_delta.delta_lens_list)
    total = int(seq_len_delta.delta_total_len)
    if len(seq_lens) == 0 or total == 0 or total < cp_ctx.pcp_size:
        return None
    if cache_accessor.get_ckpt_write_pages() is not None:
        return None

    kernel = int(kernel)
    if total // cp_ctx.pcp_size < kernel - 1:
        return None

    cu = [0]
    for n in seq_lens:
        cu.append(cu[-1] + n)
    plan = build_contiguous_cp_plan(cu, cp_ctx.cp_rank, cp_ctx.pcp_size)

    x_local, restore_route = to_layout(x, cp_ctx, total, "contiguous")
    if x_local.shape[0] != plan.part_len:
        raise RuntimeError(
            f"rank {cp_ctx.cp_rank}/{cp_ctx.pcp_size} holds {x_local.shape[0]} "
            f"local rows, but the contiguous plan expects {plan.part_len}"
        )

    conv_state = read_from_singleton_paged_kv_cache(
        cache_accessor.kv["conv_state"], cache_accessor.get_read_page_ids()
    )
    recurrent_state = read_from_singleton_paged_kv_cache(
        cache_accessor.kv["recurrent_state"], cache_accessor.get_read_page_ids()
    )
    conv_state_local = conv_state[plan.global_seq_indices].clone()
    local_cu = torch.tensor(plan.local_cu_seqlens, dtype=torch.int32, device=x.device)
    return (
        plan,
        x_local,
        restore_route,
        local_cu,
        conv_state,
        recurrent_state,
        conv_state_local,
        seq_lens,
        cu,
    )


def patch_conv_state_with_prev_tail(qkv, conv_state_local, plan, cp_ctx, kernel):
    """Patch a rank's first local conv window from the previous rank's tail."""
    if kernel <= 1:
        return conv_state_local

    world = cp_ctx.pcp_size
    rank = cp_ctx.cp_rank
    n_tail = int(kernel) - 1
    if qkv.shape[0] >= n_tail:
        tail = qkv[-n_tail:]
    else:
        tail = torch.cat(
            [qkv.new_zeros(n_tail - qkv.shape[0], qkv.shape[1]), qkv], dim=0
        )

    gathered_tail = torch.empty(
        world * n_tail, qkv.shape[1], dtype=qkv.dtype, device=qkv.device
    )
    cp_ctx.cp_group.all_gather_into_tensor(gathered_tail, tail.contiguous())
    tails = gathered_tail.view(world, n_tail, qkv.shape[1])
    valid = min(n_tail, plan.pre_conv_tokens)
    if plan.continues_from_prev_rank and valid > 0:
        window = conv_state_local[0]
        window[:, -valid:] = tails[rank - 1][-valid:].transpose(0, 1)
        conv_state_local[0] = window
    return conv_state_local


def all_gather_cp_last(value, cp_ctx):
    """All-gather the last local sequence's affine map from every rank."""
    flat = value[-1].reshape(-1).contiguous()
    out = torch.empty(
        cp_ctx.pcp_size * flat.numel(), dtype=torch.float32, device=flat.device
    )
    cp_ctx.cp_group.all_gather_into_tensor(out, flat)
    return out.view(cp_ctx.pcp_size, *value[-1].shape)


def merge_cp_initial_state(
    recurrent_state, plan, m_all, ext_all, rank, *, state_v_first: bool = False
):
    """Merge the affine prefix maps that precede the first local sequence."""
    initial_state = recurrent_state[plan.global_seq_indices].to(torch.float32)
    if plan.continues_from_prev_rank and plan.chain_len[0] > 0:
        first_slot = rank - plan.chain_len[0]
        merge_kwargs = {"state_v_first": True} if state_v_first else {}
        initial_state[0] = merge_prefix_states(
            m_all[first_slot:rank],
            ext_all[first_slot:rank],
            initial_state[0],
            **merge_kwargs,
        )
    return initial_state


def reduce_linear_attention_cp_state(
    conv_state,
    new_conv_state_local,
    recurrent_state,
    last_state_local,
    seq_lens,
    cu,
    plan,
    cp_ctx,
):
    """Collect each request's final conv/recurrent state from its owner rank."""
    bsz = len(seq_lens)
    conv_full = conv_state.new_zeros((bsz,) + tuple(conv_state.shape[1:]))
    rec_full = last_state_local.new_zeros((bsz,) + tuple(last_state_local.shape[1:]))
    local_pos = {g_idx: i for i, g_idx in enumerate(plan.global_seq_indices)}
    for seq_idx in range(bsz):
        if seq_lens[seq_idx] <= 0:
            continue
        last_pos = cu[seq_idx + 1] - 1
        if not (plan.interval_start <= last_pos < plan.interval_end):
            continue
        local_idx = local_pos[seq_idx]
        conv_full[seq_idx] = new_conv_state_local[local_idx]
        rec_full[seq_idx] = last_state_local[local_idx]

    conv_full = cp_ctx.cp_group.all_reduce(conv_full)
    rec_full = cp_ctx.cp_group.all_reduce(rec_full)
    for seq_idx in range(bsz):
        if seq_lens[seq_idx] <= 0:
            conv_full[seq_idx] = conv_state[seq_idx]
            rec_full[seq_idx] = recurrent_state[seq_idx]
    return conv_full, rec_full


def write_linear_attention_cp_state(cache_accessor, conv_full, rec_full):
    """Write the reduced final conv/recurrent state back to the paged cache."""
    state_page_ids = cache_accessor.get_write_page_ids()[:, 0]
    conv_cache = cache_accessor.kv["conv_state"]
    rec_cache = cache_accessor.kv["recurrent_state"]
    update_singleton_paged_kv_cache(
        conv_cache, state_page_ids, conv_full.to(conv_cache.dtype)
    )
    update_singleton_paged_kv_cache(
        rec_cache, state_page_ids, rec_full.to(rec_cache.dtype)
    )


class LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, dtype=None):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(dim, dtype=dtype), requires_grad=False)

    def forward(self, x: torch.Tensor, compute_dtype=None):
        if compute_dtype is None:
            compute_dtype = torch.float32
        else:
            compute_dtype = self.weight.dtype
        return layer_norm(
            x,
            self.weight,
            self.bias,
            eps=self.eps,
            compute_dtype=compute_dtype,
        )


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).

    Args:
        dim (int): Dimension of the input tensor.
        eps (float): Epsilon value for numerical stability. Defaults to 1e-6.
    """

    def __init__(self, dim: int, eps: float = 1e-6, dtype=None):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype), requires_grad=False)
        # Recipe for emitting a pre-quantized FP8 activation alongside the norm
        # output. Bound once at model construction; None means plain norm only.
        self.prequant_spec = None

    def forward(
        self,
        x: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        compute_dtype=None,
        impl: str = "auto",
    ):
        """
        Forward pass for RMSNorm.

        Args:
            x (torch.Tensor): Input tensor.
            out (torch.Tensor, optional): If set, the output will be written to this tensor.
            compute_dtype (torch.dtype, optional): The dtype to use for computation. Defaults to the
                dtype of the input tensor.

        Returns:
            torch.Tensor: Normalized tensor with the same shape as input.
        """
        # NOTE: Although F.rms_norm uses different dtypes inside itself, and some models directly
        # pass float16 tensors to it, our CI shows it does not work for some models, especially GPTQ
        # quantized models. Maybe we should make the dtype optional.
        if compute_dtype is None:
            compute_dtype = torch.float32

        return rms_norm(
            x,
            self.weight,
            eps=self.eps,
            out=out,
            compute_dtype=compute_dtype,
            impl=impl,
        )


class RMSNormResidual(RMSNorm):
    """
    RMSNorm fused with residual connection.
    """

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        compute_dtype=None,
        impl: str = "auto",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for RMSNormResidual.

        Args:
            x (torch.Tensor): Input tensor to add to the residual.
            residual (torch.Tensor): Residual tensor.
            compute_dtype (torch.dtype, optional): The dtype to use for computation.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: The residual sum and RMS-normalized residual sum.
        """

        if compute_dtype is None:
            compute_dtype = torch.float32

        return rms_norm_residual(
            x,
            residual,
            self.weight,
            eps=self.eps,
            compute_dtype=compute_dtype,
            impl=impl,
        )


def maybe_fused_norm_fp8_quant(
    norm: RMSNorm,
    x: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    *,
    compute_dtype=None,
    want_normed: bool = True,
):
    """Run `norm` (with optional residual add), also emitting a pre-quantized FP8 activation.

    The single condition for fusing is the norm's `prequant_spec`: when it is
    set and the fused kernel supports this input, the norm emits the FP8 values
    and scales in the same kernel. Otherwise the plain norm path runs.

    Returns ``(combined, normed, quant)``:

    * ``combined`` is None when ``residual`` is None.
    * ``normed`` is None only on the fused path with ``want_normed=False``.
    * ``quant`` is a `PreQuantizedBlockFp8Activation` on the fused path and
      None on the fallback path.
    """
    if compute_dtype is None:
        compute_dtype = torch.float32
    if residual is None:
        assert not isinstance(norm, RMSNormResidual)
    else:
        assert isinstance(norm, RMSNormResidual)

    spec = norm.prequant_spec
    if (
        spec is not None
        and x.dim() == 2
        and x.shape[-1] == spec["in_features"]
        and rms_norm_fp8_quant_available(
            x.shape,
            block_size=spec["block_size"],
            packed_ue8m0=spec["packed_ue8m0"],
        )
    ):
        combined, normed, x_fp8, x_scale = rms_norm_fp8_quant(
            x,
            norm.weight,
            residual=residual,
            eps=norm.eps,
            compute_dtype=compute_dtype,
            block_size=spec["block_size"],
            round_scale_to_pow2=spec["round_scale_to_pow2"],
            packed_ue8m0=spec["packed_ue8m0"],
            want_normed=want_normed,
        )
        return combined, normed, PreQuantizedBlockFp8Activation(x_fp8, x_scale)

    if residual is None:
        return None, norm(x, compute_dtype=compute_dtype), None
    combined, normed = norm(x, residual, compute_dtype=compute_dtype)
    return combined, normed, None


class RMSNormBias(RMSNorm):
    def __init__(self, dim: int, eps: float = 1e-6, dtype=None, bias_dtype=None):
        super().__init__(dim=dim, eps=eps, dtype=dtype)
        self.bias = nn.Parameter(
            torch.zeros(self.dim, dtype=bias_dtype), requires_grad=False
        )

    def forward(
        self,
        x: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        compute_dtype=None,
        impl: str = "auto",
    ):
        return (
            super()
            .forward(x, out, compute_dtype if compute_dtype else torch.float32, impl)
            .add_(self.bias)
        )


class Attention(nn.Module):
    def __init__(self, layer_id, cache: KVCacheBase, attn_backend):
        super().__init__()
        self.layer_id = layer_id
        self.cache = cache
        self.attn_backend = attn_backend

    def _run_linear(self, x):
        raise NotImplementedError

    def _run_output_linear(self, x):
        raise NotImplementedError

    def forward(self, x: torch.Tensor, freqs_cis: BatchedFreqsCis) -> torch.Tensor:
        bs_seq, _ = x.shape
        xq, xk, xv = self._run_linear(x)
        xq = xq.view(bs_seq, self.n_local_heads, self.head_dim)
        xk = xk.view(bs_seq, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bs_seq, self.n_local_kv_heads, self.head_dim)
        xq, xk = apply_rotary_pos_emb(xq, xk, freqs_cis, rotary_type="interleaved")
        output = self.attn_backend(
            xq,
            self.cache.get_accessor(self.layer_id),
            xk,
            xv,
            seq_len_delta=self.cache.seq_len_delta,
            causal=True,
        ).view(bs_seq, -1)
        return self._run_output_linear(output)


class TransformerBlock(nn.Module):

    def __init__(
        self,
        layer_id: int,
        args,
        cache_dict: dict[str, KVCacheBase],
        attn_backend,
        op_impl,
    ):
        super().__init__()
        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = args.dim // args.n_heads
        self.layer_id = layer_id
        self.timers = get_timers()

    def forward(self, x: torch.Tensor, freqs_cis: BatchedFreqsCis):
        raise NotImplementedError


class Transformer(nn.Module):
    """
    Base class for model architectures in Chitu.
    """

    def __init__(
        self,
        params,
        cache_dict: dict[str, KVCacheBase],
        *,
        max_position_embeddings: int,
        attn_backend: AttnBackend,
        op_impl: str,
        **kvargs,
    ):
        super().__init__()
        self.cache_dict = cache_dict
        self.attn_backend = attn_backend
        self.op_impl = op_impl
        self.rank = torch.distributed.get_rank()
        self.world_size = torch.distributed.get_world_size()
        self.device = torch.device(
            "cpu" if get_global_args().infer.op_impl == "cpu" else "cuda"
        )

        self.tp_size = get_tp_size()
        self.tp_group = get_tp_group()
        self.cp_context = get_cp_context()
        self.pp_size = get_pp_size()
        self.dp_size = get_dp_size()
        self.ep_group = get_ep_group()
        self.ep_size = get_ep_size()
        self.etp_size = get_etp_size()
        self.etp_group = get_etp_group()
        self.embed_tokens_lm_head_tp_size = get_embed_tokens_lm_head_tp_size()
        self.embed_tokens_lm_head_tp_rank = (
            get_embed_tokens_lm_head_tp_group().rank_in_group
        )
        self.pp_stage = get_pp_group().rank_in_group
        non_pp_size = self.tp_size * self.cp_context.pcp_size * self.dp_size
        self.pp_main_rank = (self.rank // non_pp_size) * non_pp_size
        self.pp_end_stage = self.pp_size - 1

        # `get_global_args()` can be a Hydra/OmegaConf object; force to plain int for type checkers.
        self.mtp_size = int(get_global_args().infer.mtp_size)
        self.mtp_tie_word_embeddings = getattr(params, "mtp_tie_word_embeddings", False)
        """ share word embedding between main model and mtp model """

        self.params = params
        self.vocab_size = params.vocab_size
        self.global_n_layers = params.n_layers + (1 if self.mtp_size > 1 else 0)
        self.max_batch_size_per_dp = ceil_div(
            int(get_global_args().infer.max_batch_size), get_dp_size()
        )
        if self.pp_size > 1:
            num_layers_of_each_rank = compute_layer_dist_in_pp(self.pp_size)
            first_layer_id_of_each_rank = list(
                itertools.accumulate([0] + num_layers_of_each_rank)
            )
            self.local_begin_layer_id = first_layer_id_of_each_rank[self.pp_stage]
            self.local_end_layer_id = first_layer_id_of_each_rank[self.pp_stage + 1]
        else:
            self.local_begin_layer_id = 0
            self.local_end_layer_id = self.global_n_layers

        mtp_dup_pre_layer = (
            self.mtp_size > 1
            and self.mtp_tie_word_embeddings
            and self.pp_stage == self.pp_size - 1
        )
        if self.pp_size == 1 or self.pp_stage == 0 or mtp_dup_pre_layer:
            self._init_pre_layers()
        self._init_layers(cache_dict, attn_backend=attn_backend, op_impl=op_impl)
        if self.pp_size == 1 or self.pp_stage == self.pp_size - 1:
            self._init_post_layers()

        with self.device:
            # precomputed freqs_cis has real data, so we can't put it on "meta" device
            self.precompute_freqs_cis(max_position_embeddings, self.device)

        self.do_decode_callable = None
        self.do_decode_callable_mtp = None
        # The single-graph draft callable, plus the batch it was last called for
        # (the before-replay callback rewinds that batch's MTP cache position).
        # Its proposal width is fixed by `self.max_top_k_samples`, so one callable per
        # model serves every batch it is asked to draft for.
        self._mtp_draft_single_graph_callable = None
        self._mtp_draft_single_graph_tasks = None
        self.do_empty_decode_callable = None
        self.do_empty_decode_callable_mtp = None
        self.args = get_global_args()
        self.gpu_preprocess = False
        self.model_type = self.args.models.type
        self.use_cuda_graph = self.args.infer.use_cuda_graph
        # `Optional` only marks "not initialized yet": a model is always built
        # from the serve config, so the global args are set here.
        args = self.args
        assert args is not None
        # Experimental: capture the whole K-1 step MTP draft loop into a single
        # CUDA graph. Requires a supported attention backend; disabled by
        # default.
        self.mtp_draft_single_graph = bool(args.infer.mtp_draft_single_graph)
        # Candidate width the single-graph draft samples its proposal p' from:
        # a config constant rather than the widest top_k in the running batch,
        # so one callable serves every batch -- a per-batch width would capture
        # its own graph per (batch size, width) pair.
        self.max_top_k_samples = max(int(args.infer.max_top_k_samples), 1)
        self.specialize_embed_tokens_lm_head_parallel = (
            self.tp_size == 1 and self.embed_tokens_lm_head_tp_size > 1
        )

        self.moe_impl = get_moe_impl()

        if self.mtp_size > 1:
            self.mtp_accept_indices = StaticTensor(
                max_nelem=self.max_batch_size_per_dp,
                dtype=torch.int64,
                device=self.device,
            )

        dummy_input_shape = [0, self.params.dim]
        self.dummy_input = torch.empty(
            dummy_input_shape,
            dtype=torch.get_default_dtype(),
            device=self.device,
        )

        if self.specialize_embed_tokens_lm_head_parallel:
            dummy_embed_tokens_input_shape = [0, 1]
            self.dummy_embed_tokens_input = torch.empty(
                dummy_embed_tokens_input_shape,
                dtype=torch.int64,
                device=self.device,
            )

        self.graph_dummy_output = torch.empty(
            [1],
            dtype=torch.get_default_dtype(),
            device=self.device,
        )

    def _get_tensor_column_parallel_layer_names(self) -> list[str]:
        raise NotImplementedError

    def _get_tensor_row_parallel_layer_names(self) -> list[str]:
        raise NotImplementedError

    def _get_pre_layer_prefixes(self) -> list[str]:
        raise NotImplementedError

    def _get_post_layer_prefixes(self) -> list[str]:
        raise NotImplementedError

    def _get_layer_i_prefixes(self, i: int) -> list[str]:
        raise NotImplementedError

    def _get_non_layer_prefix_mappings(self) -> list[tuple[str, str]]:
        raise NotImplementedError

    def _get_layer_i_prefix_mapping(self, i: int) -> tuple[str, str]:
        raise NotImplementedError

    def _get_layer_mtp_prefix_mapping(self, i: int) -> tuple[str, str, dict[str, str]]:
        raise NotImplementedError

    def _get_2d_out_x_in_tensor_names(
        self, weight_type: Optional[str], weight_kwargs: dict[str, Any]
    ) -> list[str]:
        ret = ["weight"]
        if weight_type == "blockfp8" or weight_type == "q4km":
            ret += ["scale", "weight_scale_inv"]
        elif weight_type in ("fp8_per_channel", "mxfp4"):
            ret += ["weight_scale"]
        elif weight_type == "blockfp4" or weight_type == "blockfp4_merged":
            ret += ["weight_scale", "weight_scale_2", "input_scale"]
        elif weight_type in (
            "w4a8_per_token_per_channel_asymm",
            "w4a8_per_token_per_group_asymm",
        ):
            ret += ["qweight"]
        elif weight_type == "mixq":
            ret += ["fp_weight"]
        elif weight_type == "w8a8_per_token_per_channel_dyn" and weight_kwargs.get(
            "weight_scale_has_singleton_last_dim", False
        ):
            ret += ["weight_scale", "weight_offset"]
        elif weight_type == "blockint4":
            ret += ["qweight", "scales"]
        elif weight_type == "hygon_w4a8":
            ret += ["weight_scale"]
        return ret

    def _get_2d_in_x_out_tensor_names(self, weight_type) -> list[str]:
        ret = []
        if weight_type == "autoawq":
            ret += ["qweight", "qzeros", "scales"]
        elif weight_type == "gptqmodel":
            ret += ["qweight", "qzeros", "scales"]
        return ret

    def _get_1d_in_tensor_names(self, weight_type) -> list[str]:
        ret = []
        if weight_type == "gptqmodel":
            ret += ["g_idx"]
        return ret

    def _get_1d_out_tensor_names(
        self, weight_type: Optional[str], weight_kwargs: dict[str, Any]
    ) -> list[str]:
        ret = ["bias"]
        if weight_type == "w8a8_per_token_per_channel_dyn" and not weight_kwargs.get(
            "weight_scale_has_singleton_last_dim", False
        ):
            ret += ["weight_scale"]
        elif weight_type == "simple_w8a8_muxi":
            ret += ["scale_channel"]
        elif weight_type == "w4a8_per_token_per_channel_asymm":
            ret += ["s1_scales", "s1_szeros"]
        elif weight_type == "w4a8_per_token_per_group_asymm":
            ret += ["s1_scales", "s2_scales", "s2_zeros"]
        elif weight_type == "w4_g128_symm_a8_symm":
            ret += ["s2_scales", "s1_scales"]
        elif weight_type == "mixq":
            ret += ["fp_idx", "weight_scale"]
        elif weight_type == "ascend_w8a8":
            ret += ["input_scale", "input_offset", "quant_bias", "deq_scale"]
        return ret

    def _get_module_by_prefix(self, prefix: str) -> nn.Module | None:
        prefix = prefix[:-1] if prefix.endswith(".") else prefix
        module = self
        for part in prefix.split("."):
            if part.isdigit():
                module = module[int(part)]
            else:
                module = getattr(module, part, None)
        return module

    def _get_quantized_module_owning_param(
        self, param_name: str
    ) -> QuantizedLinearBase | QuantizedMoeExpertsBase | QuantizedAbsorbGemmBase | None:
        """
        Return the nearest ancestor module of the parameter `param_name` that is
        a quantized Linear/MoeExperts/AbsorbGemm instance, or None if there is
        no such ancestor.
        """
        prefix, _, _ = param_name.rpartition(".")
        while True:
            module = self._get_module_by_prefix(prefix)
            if isinstance(
                module,
                (
                    QuantizedLinearBase,
                    QuantizedMoeExpertsBase,
                    QuantizedAbsorbGemmBase,
                ),
            ):
                return module
            if not prefix:
                return None
            prefix, _, _ = prefix.rpartition(".")

    def load_state_dict_by_prefix(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        skip_preprocess: bool = False,
        replace: bool = True,
    ) -> nn.Module:
        module = self._get_module_by_prefix(prefix)
        state_dict = self.preprocess_state_dict_parallel(
            state_dict, skip_preprocess=skip_preprocess, replace=replace
        )
        module_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith(prefix):
                module_state_dict[key[len(prefix) :]] = value
        state_dict = module_state_dict
        assert module is not None, f"Module {prefix} not found"
        module.load_state_dict(
            state_dict,
            strict=True,
            assign=not self.gpu_preprocess,
        )
        return module

    def _chunk_checkpoint_for_expert_parallel(
        self, checkpoint: dict[str, Any], rank: int, ep_size: int
    ):
        local_experts = compute_expert_dist_in_ep(
            self.global_n_layers - self.moe_impl.n_dense_layers,  # MTP layer included
            self.moe_impl,
        )[rank]

        for key in list(checkpoint.keys()):
            key_split = key.split(".")
            if key_split[0] != "layers":
                continue
            layer_id = int(key_split[1])
            if (".experts." in key) and all(
                f"{layer_id}.mlp.experts.{x}." not in key
                for x in local_experts[layer_id - self.moe_impl.n_dense_layers]
            ):
                checkpoint.pop(key, None)

        return checkpoint

    def _chunk_checkpoint_for_pipeline_parallel(
        self, checkpoint: dict[str, Any], rank: int, pp_size: int
    ):
        keys = checkpoint.keys()
        partial_checkpoint = {}

        num_layers_of_each_rank = compute_layer_dist_in_pp(pp_size)
        first_layer_id_of_each_rank = list(
            itertools.accumulate([0] + num_layers_of_each_rank)
        )

        for i in range(
            first_layer_id_of_each_rank[rank], first_layer_id_of_each_rank[rank + 1]
        ):
            for key in keys:
                if i == 0:
                    for prefix in self._get_pre_layer_prefixes():
                        if key.startswith(prefix):
                            partial_checkpoint[key] = checkpoint[key]
                for prefix in self._get_layer_i_prefixes(i):
                    if key.startswith(prefix):
                        local_i = i - first_layer_id_of_each_rank[rank]
                        partial_checkpoint[
                            key.replace(f"layers.{i}.", f"layers.{local_i}.", 1)
                        ] = checkpoint[key]
                if i == self.params.n_layers - 1:
                    for prefix in self._get_post_layer_prefixes():
                        if key.startswith(prefix):
                            partial_checkpoint[key] = checkpoint[key]
                if (
                    self.mtp_size > 1
                    and self.mtp_tie_word_embeddings
                    and i == self.params.n_layers
                ):
                    for prefix in self._get_pre_layer_prefixes():
                        if key.startswith(prefix):
                            partial_checkpoint[key] = checkpoint[key]

        return partial_checkpoint

    def _chunk_checkpoint_for_tensor_parallel(
        self,
        checkpoint: dict[str, Any],
        tp_rank: int,
        etp_rank: int,
        tp_size: int,
        etp_size: int,
    ):
        partial_checkpoint = {}

        cpl_names = self._get_tensor_column_parallel_layer_names()
        rpl_names = self._get_tensor_row_parallel_layer_names()

        for name, param in checkpoint.items():
            weight_type, _ = get_quant_types_from_checkpoint_prefix(name)
            weight_kwargs = get_weight_quant_kwargs_from_checkpoint_prefix(name)
            backend = get_backend_from_checkpoint_prefix(name)
            is_moe_expert_tensor = ".experts." in name or (
                get_global_args().infer.fuse_shared_experts
                and ".shared_experts." in name
            )
            if is_moe_expert_tensor:
                tp_or_etp_size = etp_size
                tp_or_etp_rank = etp_rank
            else:
                tp_or_etp_size = tp_size
                tp_or_etp_rank = tp_rank
            if backend == "cpuinfer":
                if tp_or_etp_rank == 0:
                    partial_checkpoint[name] = param
            elif any(is_layer(s, name) for s in cpl_names):
                if name.split(".")[-1] in self._get_1d_out_tensor_names(
                    weight_type, weight_kwargs
                ):
                    assert (
                        param.dim() == 1
                    ), f"{name} is expected to be 1D, but got {param.dim()}D"
                    if param.shape[-1] == 1:  # Broadcast
                        partial_checkpoint[name] = param
                    else:
                        if param.shape[-1] % tp_or_etp_size != 0:
                            raise RuntimeError(
                                f"Tensor {name}'s last dim {param.shape[-1]} should be divisible by tp_or_etp_size {tp_or_etp_size}"
                            )
                        chunks = torch.chunk(param, tp_or_etp_size, dim=-1)
                        partial_checkpoint[name] = chunks[tp_or_etp_rank]
                elif name.split(".")[-1] in self._get_1d_in_tensor_names(weight_type):
                    assert (
                        param.dim() == 1
                    ), f"{name} is expected to be 1D, but got {param.dim()}D"
                    if get_tp_group().rank_in_group == 0:
                        partial_checkpoint[name] = param
                elif name.split(".")[-1] in self._get_2d_out_x_in_tensor_names(
                    weight_type, weight_kwargs
                ):
                    assert (
                        param.dim() >= 2
                    ), f"{name} is expected to be >=2D, but got {param.dim()}D"
                    if param.shape[-2] == 1:  # Broadcast
                        partial_checkpoint[name] = param
                    else:
                        if param.shape[-2] % tp_or_etp_size != 0:
                            raise RuntimeError(
                                f"Tensor {name}'s out dim {param.shape[-2]} should be divisible by tp_or_etp_size {tp_or_etp_size}"
                            )
                        chunks = torch.chunk(param, tp_or_etp_size, dim=-2)
                        partial_checkpoint[name] = chunks[tp_or_etp_rank]
                elif name.split(".")[-1] in self._get_2d_in_x_out_tensor_names(
                    weight_type
                ):
                    assert (
                        param.dim() >= 2
                    ), f"{name} is expected to be >=2D, but got {param.dim()}D"
                    if param.shape[-1] == 1:  # Broadcast
                        partial_checkpoint[name] = param
                    else:
                        if param.shape[-1] % tp_or_etp_size != 0:
                            raise RuntimeError(
                                f"Tensor {name}'s out dim {param.shape[-1]} should be divisible by tp_or_etp_size {tp_or_etp_size}"
                            )
                        chunks = torch.chunk(param, tp_or_etp_size, dim=-1)
                        partial_checkpoint[name] = chunks[tp_or_etp_rank]
                else:
                    # FIXME: Support weight_type=llmint8 for TP
                    assert False, f"Illegal parallel tensor {name}"

            elif any(is_layer(s, name) for s in rpl_names):
                if name.split(".")[-1] in self._get_1d_in_tensor_names(weight_type):
                    assert (
                        param.dim() == 1
                    ), f"{name} is expected to be 1D, but got {param.dim()}D"
                    if param.shape[-1] == 1:  # Broadcast
                        partial_checkpoint[name] = param
                    else:
                        if param.shape[-1] % tp_or_etp_size != 0:
                            raise RuntimeError(
                                f"Tensor {name}'s last dim {param.shape[-1]} should be divisible by tp_or_etp_size {tp_or_etp_size}"
                            )
                        chunks = torch.chunk(param, tp_or_etp_size, dim=-1)
                        partial_checkpoint[name] = chunks[tp_or_etp_rank]
                elif name.split(".")[-1] in self._get_1d_out_tensor_names(
                    weight_type, weight_kwargs
                ):
                    assert (
                        param.dim() == 1
                    ), f"{name} is expected to be 1D, but got {param.dim()}D"
                    if name.split(".")[-1] == "bias":
                        if get_tp_group().rank_in_group != 0:
                            continue
                    partial_checkpoint[name] = param
                elif name.split(".")[-1] in self._get_2d_out_x_in_tensor_names(
                    weight_type, weight_kwargs
                ):
                    assert (
                        param.dim() >= 2
                    ), f"{name} is expected to be >=2D, but got {param.dim()}D"
                    if param.shape[-1] == 1:  # Broadcast
                        partial_checkpoint[name] = param
                    else:
                        if param.shape[-1] % tp_or_etp_size != 0:
                            raise RuntimeError(
                                f"Tensor {name}'s in dim {param.shape[-1]} should be divisible by tp_or_etp_size {tp_or_etp_size}"
                            )
                        chunks = torch.chunk(param, tp_or_etp_size, dim=-1)
                        partial_checkpoint[name] = chunks[tp_or_etp_rank]
                elif name.split(".")[-1] in self._get_2d_in_x_out_tensor_names(
                    weight_type
                ):
                    assert (
                        param.dim() >= 2
                    ), f"{name} is expected to be >=2D, but got {param.dim()}D"
                    if param.shape[-2] == 1:  # Broadcast
                        partial_checkpoint[name] = param
                    else:
                        assert param.shape[-2] % tp_or_etp_size == 0
                        chunks = torch.chunk(param, tp_or_etp_size, dim=-2)
                        partial_checkpoint[name] = chunks[tp_or_etp_rank]
                else:
                    # FIXME: Support weight_type=llmint8 for TP
                    assert False, f"Illegal parallel tensor {name}"

            else:
                partial_checkpoint[name] = param

        return partial_checkpoint

    def _chunk_checkpoint_for_specialize_embed_tokens_lm_head_parallel(
        self,
        checkpoint: dict[str, Any],
        rank: int,
        dp_size: int,
    ):
        partial_checkpoint = {}
        cpl_names = ["embed_tokens", "lm_head", "shared_head.head.weight"]
        for name, param in checkpoint.items():
            if any(is_layer(s, name) for s in cpl_names):
                chunks = torch.chunk(param, dp_size, dim=0)
                partial_checkpoint[name] = chunks[rank]
            else:
                partial_checkpoint[name] = param
        return partial_checkpoint

    def process_state_dict_for_blockfp4_before_chunk(self, state_dict: dict[str, Any]):
        # TODO: move it into utils
        BLOCKFP4_VARIANTS = ("blockfp4", "blockfp4_merged")

        state_dict_keys = list(state_dict.keys())
        for key in state_dict_keys:
            value = state_dict[key]
            weight_type, _ = get_quant_types_from_checkpoint_prefix(
                key, self.params.weight_act_quant.rules
            )
            if weight_type in BLOCKFP4_VARIANTS and (
                key.endswith(".weight_scale_2") or key.endswith(".input_scale")
            ):
                state_dict[key] = value.view(1, 1)
            else:
                continue
        return state_dict

    def anti_quant_fp8(self, scale1, scale2):
        shape_w = scale1.shape
        shape_nw = list(shape_w)
        scale_fp8_to_32 = torch.tensor(0x7B80, dtype=torch.uint16)
        scale1 = scale1.to(torch.int16)
        new_weight = ((scale1 & 0x0080) << 8) | ((scale1 & 0x007F) << 4)
        new_weight = new_weight.view(torch.bfloat16) * scale_fp8_to_32.view(
            torch.bfloat16
        )
        new_weight = new_weight.to(torch.float32)
        if scale2.shape[-2] == 1:
            new_weight *= scale2
        else:
            new_weight[..., : shape_nw[-2] // 2, :] *= scale2[..., 0, :].unsqueeze(-1)
            new_weight[..., shape_nw[-2] // 2 :, :] *= scale2[..., 1, :].unsqueeze(-1)
        return new_weight.to(torch.bfloat16)

    def _process_fp4_weight_scale_for_npu_fusion(self, param, scale_2):
        old_device = param.device
        param.data = self.anti_quant_fp8(
            param.data.to(device="npu"), scale_2.data.to(device="npu")
        ).to(old_device)
        param.data = param.data.transpose(-2, -1).contiguous().transpose(-2, -1)
        return param

    def process_state_dict_for_blockfp4_after_chunk(self, state_dict: dict[str, Any]):
        state_dict_keys = list(state_dict.keys())
        for k in state_dict_keys:
            weight_type, _ = get_quant_types_from_checkpoint_prefix(
                k, self.params.weight_act_quant.rules
            )
            if weight_type == "blockfp4":
                param = state_dict.pop(k)
                if get_global_args().infer.npu_fusion_fp4 and k.endswith(
                    "weight_scale"
                ):
                    scale_name = k + "_2"
                    scale_2 = state_dict[scale_name]
                    param = self._process_fp4_weight_scale_for_npu_fusion(
                        param, scale_2
                    )
                state_dict[k] = param
        return state_dict

    def process_state_dict_for_hygon_mixq_index_select(
        self, state_dict: dict[str, Any]
    ):
        from chitu.optdep import sugon_mixQ4_kernels as hygon_mixq_kernels

        if not hygon_mixq_kernels:
            return state_dict

        TILE = 512
        state_dict_keys = list(state_dict.keys())

        for k in state_dict_keys:
            # Only care about mixq quantized tensors
            weight_type, _ = get_quant_types_from_checkpoint_prefix(
                k, self.params.weight_act_quant.rules
            )
            if weight_type != "mixq":
                continue

            if not k.endswith(".fp_idx"):
                continue

            # Pop the original fp_idx tensor, derive its prefix
            fp_idx = state_dict.pop(k)
            if "." in k:
                prefix, _name = k.rsplit(".", 1)
            else:
                prefix = ""

            # Sort indices then group them
            sorted_idx = torch.sort(fp_idx).values
            outliers_idx_grouped, outliers_idx_start = (
                hygon_mixq_kernels.group_outliers(sorted_idx, TILE)
            )

            state_dict[f"{prefix}.outliers_idx_grouped"] = outliers_idx_grouped
            state_dict[f"{prefix}.outliers_idx_start"] = outliers_idx_start
            state_dict[f"{prefix}.fp_idx"] = fp_idx

        return state_dict

    def process_state_dict_for_splitting_tensors(
        self,
        checkpoint: dict[str, Any],
        src_layer: str,
        *,
        tgt_layer_to_proportion: Optional[OrderedDict[str, int]] = None,
        equally_split_tgt_layers: Optional[list[str]] = None,
        dim_type: str | int = "out",
    ):
        """
        Split tensors in the checkpoint, useful for splitting merged Q/K/V or gate/up.

        All the tensors with named {prefix...}.{src_layer}.{tensor_name} will be split into
        {prefix...}.{tgt_layer}.{tensor_name}, where `prefix` (e.g. "layer.0") can be any
        strings joined by ".", `tgt_layer` (e.g. "q_proj") are set by `tgt_layer_to_proportion`
        or `equally_split_tgt_layers`, `src_layer` (e.g. "qkv_proj") is set by `src_layer`,
        and `tensor_name` (e.g. "weight") are the tensors in the layers according to the
        quantization config.

        Args:
            checkpoint: Checkpoint to process.
            src_layer: Source layer name.
            tgt_layer_to_proportion: Map from source layer names to their proportions, if
                you want to split with proportions. The proportions have no need to be
                exact sizes (for the sake of blocked quantizations). One of
                `tgt_layer_to_proportion` and `equally_split_tgt_layers` must be provided.
            equally_split_tgt_layers: Source layer names, if you want to split with equal
                sizes. One of `tgt_layer_to_proportion` and `equally_split_tgt_layers` must be
                provided.
            dim_type: Can be one of: 1) "in" means the input dimension of a linear layer,
                which dimension ID follows quantization config; 2) "out" means the output
                dimension of a linear layer, which dimension ID follows quantization config;
                3) int means the explicit dimension ID to split.
        """

        if tgt_layer_to_proportion is None and equally_split_tgt_layers is None:
            raise ValueError(
                "Either tgt_layer_to_proportion or equally_split_tgt_layers must be provided."
            )
        if tgt_layer_to_proportion is not None and equally_split_tgt_layers is not None:
            raise ValueError(
                "Only one of tgt_layer_to_proportion or equally_split_tgt_layers can be provided."
            )

        if tgt_layer_to_proportion is not None:
            tgt_layers = list(tgt_layer_to_proportion.keys())
        elif equally_split_tgt_layers is not None:
            tgt_layers = equally_split_tgt_layers
        else:
            assert False

        checkpoint_keys = list(checkpoint.keys())
        for k in checkpoint_keys:
            weight_type, _ = get_quant_types_from_checkpoint_prefix(
                k, self.params.weight_act_quant.rules
            )
            weight_kwargs = get_weight_quant_kwargs_from_checkpoint_prefix(
                k, self.params.weight_act_quant.rules
            )

            _2d_out_x_in_tensor_names = self._get_2d_out_x_in_tensor_names(
                weight_type, weight_kwargs
            )
            _2d_in_x_out_tensor_names = self._get_2d_in_x_out_tensor_names(weight_type)
            _1d_out_tensor_names = self._get_1d_out_tensor_names(
                weight_type, weight_kwargs
            )
            _1d_in_tensor_names = self._get_1d_in_tensor_names(weight_type)
            all_tensor_names = (
                _2d_out_x_in_tensor_names
                + _2d_in_x_out_tensor_names
                + _1d_out_tensor_names
                + _1d_in_tensor_names
            )

            if any(
                k.endswith(f".{src_layer}.{tensor_name}")
                for tensor_name in all_tensor_names
            ):
                tensor_name = k.split(".")[-1]

                if dim_type == "out":
                    if tensor_name in _2d_in_x_out_tensor_names + _1d_out_tensor_names:
                        split_dim = -1
                    elif tensor_name in _2d_out_x_in_tensor_names:
                        split_dim = -2
                    else:
                        continue
                elif dim_type == "in":
                    if tensor_name in _2d_out_x_in_tensor_names + _1d_in_tensor_names:
                        split_dim = -1
                    elif tensor_name in _2d_in_x_out_tensor_names:
                        split_dim = -2
                    else:
                        continue
                elif isinstance(dim_type, int):
                    split_dim = dim_type
                else:
                    raise ValueError(f"Invalid dim_type: {dim_type}")

                prefix = k[: -len(f".{src_layer}.{tensor_name}")]
                for tgt_layer in tgt_layers:
                    assert f"{prefix}.{tgt_layer}.{tensor_name}" not in checkpoint
                src_weight = checkpoint.pop(k)
                if src_weight.shape[split_dim] == 1:
                    checkpoint[k] = src_weight
                    continue
                if tgt_layer_to_proportion is not None:
                    tgt_weights = proportion_split(
                        src_weight,
                        list(tgt_layer_to_proportion.values()),
                        dim=split_dim,
                    )
                else:
                    tgt_weights = src_weight.chunk(len(tgt_layers), dim=split_dim)
                for tgt_layer, tgt_weight in zip(tgt_layers, tgt_weights):
                    checkpoint[f"{prefix}.{tgt_layer}.{tensor_name}"] = tgt_weight
        return checkpoint

    def process_state_dict_for_merging_tensors(
        self,
        checkpoint: dict[str, Any],
        tgt_layer: str,
        src_layers: list[str],
        *,
        enable_callback: Callable[[str | CheckpointPrefix], bool] = lambda _: True,
        dim_type: str | int = "out",
    ):
        """
        Merge tensors in the checkpoint, useful for merging Q/K/V or gate/up.

        All the tensors with named {prefix...}.{src_layer}.{tensor_name} will be merged into
        {prefix...}.{tgt_layer}.{tensor_name}, where `prefix` (e.g. "layer.0") can be any
        strings joined by ".", `src_layer` (e.g. "q_proj") are set by `src_layers`,
        `tgt_layer` (e.g. "qkv_proj") is set by `tgt_layer`, and `tensor_name` (e.g. "weight")
        are the tensors in the layers according to the quantization config.
        """

        checkpoint_keys = list(checkpoint.keys())
        for k in checkpoint_keys:
            weight_type, _ = get_quant_types_from_checkpoint_prefix(
                k, self.params.weight_act_quant.rules
            )
            weight_kwargs = get_weight_quant_kwargs_from_checkpoint_prefix(
                k, self.params.weight_act_quant.rules
            )

            _2d_out_x_in_tensor_names = self._get_2d_out_x_in_tensor_names(
                weight_type, weight_kwargs
            )
            _2d_in_x_out_tensor_names = self._get_2d_in_x_out_tensor_names(weight_type)
            _1d_out_tensor_names = self._get_1d_out_tensor_names(
                weight_type, weight_kwargs
            )
            _1d_in_tensor_names = self._get_1d_in_tensor_names(weight_type)
            all_tensor_names = (
                _2d_out_x_in_tensor_names
                + _2d_in_x_out_tensor_names
                + _1d_out_tensor_names
                + _1d_in_tensor_names
            )

            if any(
                k.endswith(f".{src_layers[0]}.{tensor_name}")
                for tensor_name in all_tensor_names
            ):
                tensor_name = k.split(".")[-1]
                prefix = k[: -len(f".{src_layers[0]}.{tensor_name}")]
                callback_checkpoint_prefix = CheckpointPrefix.merged(
                    *(f"{prefix}.{src_layer}" for src_layer in src_layers)
                )
                if not enable_callback(callback_checkpoint_prefix):
                    continue

                src_weights = [
                    checkpoint.pop(f"{prefix}.{src_layer}.{tensor_name}")
                    for src_layer in src_layers
                ]

                if dim_type == "out":
                    if tensor_name in _2d_in_x_out_tensor_names + _1d_out_tensor_names:
                        cat_dim = -1
                    elif tensor_name in _2d_out_x_in_tensor_names:
                        cat_dim = -2
                    else:
                        continue
                elif dim_type == "in":
                    if tensor_name in _2d_out_x_in_tensor_names + _1d_in_tensor_names:
                        cat_dim = -1
                    elif tensor_name in _2d_in_x_out_tensor_names:
                        cat_dim = -2
                    else:
                        continue
                elif isinstance(dim_type, int):
                    cat_dim = dim_type
                else:
                    raise ValueError(f"Invalid dim_type: {dim_type}")

                # For MixQ quantized models, all the tensors share the same fp_idx
                merged_weight = (
                    src_weights[0]
                    if tensor_name == "fp_idx"
                    else torch.cat(src_weights, dim=cat_dim)
                )
                checkpoint[f"{prefix}.{tgt_layer}.{tensor_name}"] = merged_weight
        return checkpoint

    def process_state_dict_for_splitting_qkv(self, checkpoint: dict[str, Any]):
        return checkpoint  # Inherit to preprocess. Leave it empty if not needed.

    def process_state_dict_for_splitting_gate_up(self, checkpoint: dict[str, Any]):
        return checkpoint  # Inherit to preprocess. Leave it empty if not needed.

    def process_state_dict_for_merging_qkv(self, checkpoint: dict[str, Any]):
        return checkpoint  # Inherit to preprocess. Leave it empty if not needed.

    def process_state_dict_for_merging_gate_up(self, checkpoint: dict[str, Any]):
        return checkpoint  # Inherit to preprocess. Leave it empty if not needed.

    def process_state_dict_for_merging_experts(self, checkpoint: dict[str, Any]):
        return checkpoint  # Inherit to preprocess. Leave it empty if not needed.

    def process_state_dict_for_repeat_kv_head(self, checkpoint: dict[str, Any]):
        return checkpoint  # Inherit to preprocess. Leave it empty if not needed.

    def preprocess_state_dict_parallel(
        self,
        state_dict: dict[str, Any],
        *,
        skip_preprocess: bool = False,
        replace: bool = True,
    ) -> dict[str, Any]:
        if not skip_preprocess:
            state_dict = self.process_state_dict_for_blockfp4_before_chunk(state_dict)
            if self.ep_size > 1:
                state_dict = self._chunk_checkpoint_for_expert_parallel(
                    state_dict, self.ep_group.rank_in_group, self.ep_size
                )
            if self.pp_size > 1:
                state_dict = self._chunk_checkpoint_for_pipeline_parallel(
                    state_dict, self.pp_stage, self.pp_size
                )
            # Quantization-on-load runs after EP/PP chunking (so each rank converts
            # only its local tensors) and before TP chunking (so scales are computed
            # on full-TP weights, like a natively quantized checkpoint).
            state_dict = convert_state_dict_quantization_on_load(
                state_dict, self.params.weight_act_quant.rules
            )
            if self.tp_size > 1:
                # QKV and gate/up layers might already be merged in the checkpoint, but they should be split
                # for TP. After we process for TP, we merge them back.
                state_dict = self.process_state_dict_for_splitting_qkv(state_dict)
                state_dict = self.process_state_dict_for_splitting_gate_up(state_dict)

                # Repeat kv_head weights in case tp_size > n_kv_heads
                # FIXME: 与后面的chunk tp合并，消除可能的内存复制，否则prefetch会失效
                state_dict = self.process_state_dict_for_repeat_kv_head(state_dict)

            if self.tp_size > 1 or self.etp_size > 1:
                state_dict = self._chunk_checkpoint_for_tensor_parallel(
                    state_dict,
                    self.tp_group.rank_in_group,
                    self.etp_group.rank_in_group,
                    self.tp_size,
                    self.etp_size,
                )
            if self.specialize_embed_tokens_lm_head_parallel:
                state_dict = (
                    self._chunk_checkpoint_for_specialize_embed_tokens_lm_head_parallel(
                        state_dict,
                        self.embed_tokens_lm_head_tp_rank,
                        self.embed_tokens_lm_head_tp_size,
                    )
                )

        return self.preprocess_state_dict(state_dict, skip_preprocess=skip_preprocess)

    def prefetch_state_dict(self, state_dict: dict):
        if self.gpu_preprocess:
            fetch_state_dict_to_device(state_dict)
        else:
            prefetch_state_dict(state_dict)
        return state_dict

    def preprocess_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        skip_preprocess: bool = False,
        prefetch: bool = True,
    ) -> dict[str, Any]:
        if prefetch:
            self.prefetch_state_dict(state_dict)

        if not skip_preprocess:
            state_dict = self.process_state_dict_for_merging_qkv(state_dict)
            state_dict = self.process_state_dict_for_merging_gate_up(state_dict)
            state_dict = self.process_state_dict_for_merging_experts(state_dict)
            state_dict = self.process_state_dict_for_blockfp4_after_chunk(state_dict)
            state_dict = self.process_state_dict_for_hygon_mixq_index_select(state_dict)

        # Check inconsistent dtype
        keep_dtype_in_checkpoint = get_global_args().keep_dtype_in_checkpoint
        for name, param in self.named_parameters():
            if isinstance(param, TensorWithNativeLayout):
                model_dtype = param.native_layout.state_dict_dtype
            else:
                model_dtype = param.dtype
            if name in state_dict and model_dtype != state_dict[name].dtype:
                quantized_module = self._get_quantized_module_owning_param(name)
                if (
                    quantized_module is not None
                    and quantized_module.try_convert_checkpoint_weight(
                        state_dict, name, model_dtype
                    )
                ):
                    continue
                if quantized_module is not None and is_lossless_dtype_upcast(
                    state_dict[name].dtype, model_dtype
                ):
                    # Quantized Linear/MoeExperts/AbsorbGemm modules are allowed
                    # to use a dtype different from the one defined by their
                    # quantization method in the checkpoint, as long as loading
                    # the checkpoint weights into the model is a lossless upcast
                    # (small dtype -> large dtype). Convert silently, overriding
                    # `keep_dtype_in_checkpoint`.
                    logger.debug(
                        f"Parameter {name} has inconsistent dtype in the checkpoint "
                        f"({state_dict[name].dtype}) and the model ({model_dtype}), "
                        f"losslessly upcasting to the model dtype for "
                        f"{type(quantized_module).__name__}."
                    )
                    state_dict[name] = state_dict[name].to(model_dtype)
                elif keep_dtype_in_checkpoint:
                    logger.info(
                        f"Parameter {name} has inconsistent dtype in the checkpoint "
                        f"({state_dict[name].dtype}) and the model ({model_dtype}), "
                        f"using the dtype in the checkpoint. Set `keep_dtype_in_checkpoint=False` "
                        f"when starting chitu if you want to use the dtype in the model."
                    )
                else:
                    logger.info(
                        f"Parameter {name} has inconsistent dtype in the checkpoint "
                        f"({state_dict[name].dtype}) and the model ({model_dtype}), "
                        f"converting the checkpoint dtype to the model dtype. Set "
                        f"`keep_dtype_in_checkpoint=True` when starting chitu if you "
                        f"want to use the dtype in the checkpoint."
                    )
                    state_dict[name] = state_dict[name].to(model_dtype)

        for k in state_dict:
            if isinstance(self.get_parameter(k), CPUParameter):
                state_dict[k] = CPUParameter(state_dict[k], requires_grad=False)
            else:
                # Work around a bug on torch<2.2.2 that creates requires_grad=True inside
                # `super().load_state_dict`:
                # See https://github.com/pytorch/pytorch/pull/121157.
                state_dict[k] = torch.nn.Parameter(state_dict[k], requires_grad=False)

        return state_dict

    def load_state_dict_parallel(
        self,
        state_dict: dict[str, Any],
        *args,
        skip_preprocess: bool = False,
        replace: bool = True,
        **kwargs,
    ):
        state_dict = self.preprocess_state_dict_parallel(
            state_dict, skip_preprocess=skip_preprocess, replace=replace
        )
        super().load_state_dict(state_dict, *args, **kwargs)

    def _init_pre_layers(self):
        raise NotImplementedError

    def _init_layers(self, cache_dict: dict[str, KVCacheBase], attn_backend, op_impl):
        raise NotImplementedError

    def _layer_expects_residual_input(self) -> bool:
        return False

    def _init_post_layers(self):
        raise NotImplementedError

    def _pre_layers(self, h, **args):
        raise NotImplementedError

    def _pre_layers_mtp(self, h, **args):
        raise NotImplementedError

    def _post_layers(self, h):
        """NOTE: _post_layers is assumed to be a token-wise computation"""
        raise NotImplementedError

    def _post_layers_mtp(self, h):
        raise NotImplementedError

    def precompute_freqs_cis(self, max_position_embeddings, device):
        dim = self.params.dim // self.params.n_heads
        freqs = 1.0 / (
            self.params.rope_theta
            ** (torch.arange(0, dim, 2, device=device)[: (dim // 2)].float() / dim)
        )
        t = torch.arange(
            max_position_embeddings * 2, device=device, dtype=torch.float32
        )
        freqs = torch.outer(t, freqs)
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
        rotary_dtype = (
            torch.float32
            if get_global_args().use_float32_rotary
            else torch.get_default_dtype()
        )
        self.freqs_cis_real = freqs_cis.real.contiguous().to(rotary_dtype)
        self.freqs_cis_imag = freqs_cis.imag.contiguous().to(rotary_dtype)

    def prepare_freqs_cis(self) -> BatchedFreqsCis:
        return BatchedFreqsCis(
            self.freqs_cis_real[
                self.cache_dict["main"].seq_len_delta.delta_position_ids_tensor_device
            ],
            self.freqs_cis_imag[
                self.cache_dict["main"].seq_len_delta.delta_position_ids_tensor_device
            ],
        )

    def prepare_freqs_cis_mtp(self) -> BatchedFreqsCis:
        return BatchedFreqsCis(
            self.freqs_cis_real[
                self.cache_dict[
                    "main"
                ].mtp_seq_len_delta.delta_position_ids_tensor_device
            ],
            self.freqs_cis_imag[
                self.cache_dict[
                    "main"
                ].mtp_seq_len_delta.delta_position_ids_tensor_device
            ],
        )

    def prepare_global_num_tokens(self, tasks, comm_group: CommGroup):
        device = torch.cuda.current_device()

        if tasks.task_type == TaskType.Prefill:
            # prepare prefill embed_tokens num_tokens (by num_tokens)
            embed_num_tokens = tasks.num_tokens
            embed_num_tokens_tensor = torch.tensor(
                embed_num_tokens, dtype=torch.int32, device=device
            )
            self.global_embed_num_tokens = torch.zeros(
                [comm_group.group_size + 1], dtype=torch.int32, device=device
            )
            comm_group.all_gather_into_tensor(
                self.global_embed_num_tokens[1:], embed_num_tokens_tensor
            )

            self.embed_tokens_cum_num_tokens = (
                torch.cumsum(self.global_embed_num_tokens, dim=0).cpu().tolist()
            )

            # prepare prefill lm_head num_tokens (by max(num_tasks))
            lm_head_num_tokens = tasks.num_tasks
            lm_head_num_tokens_tensor = torch.tensor(
                lm_head_num_tokens, dtype=torch.int32, device=device
            )
            self.global_lm_head_num_tokens = torch.zeros(
                [comm_group.group_size + 1], dtype=torch.int32, device=device
            )
            comm_group.all_gather_into_tensor(
                self.global_lm_head_num_tokens[1:], lm_head_num_tokens_tensor
            )

            self.lm_head_cum_num_tokens = (
                torch.cumsum(self.global_lm_head_num_tokens, dim=0).cpu().tolist()
            )

        # prepare decode embed_tokens num_tokens (by max_batch_size_per_dp * mtp_size), nothing to do here
        if tasks.task_type == TaskType.Decode:
            self.global_embed_num_tokens = self.global_lm_head_num_tokens = None
            self.embed_tokens_cum_num_tokens = self.lm_head_cum_num_tokens = None

    def prepare_draft_hidden_states(self, tasks) -> None:
        """Select the last accepted target state as the next draft's input."""
        self.update_mtp_hidden_states(
            self.read_mtp_hidden_states(is_draft=False), is_draft=True
        )

    def read_mtp_hidden_states(self, *, is_draft: bool) -> torch.Tensor:
        cache_accessor = self.cache_dict["mtp"].get_accessor(self.global_n_layers - 1)
        if is_draft:
            # draft 链只借用第 0 个 in-place page：进 draft 之前 postprocess_generate_draft
            # 已经把 accept_index 那一页的隐藏态复制到第 0 页，之后每一轮 draft 读到的都是
            # 上一轮 draft 写回第 0 页的隐藏态（见 update_mtp_hidden_states(is_draft=True)）
            page_ids = cache_accessor.get_write_page_ids()[:, 0]  # (bsz,)
        else:
            # 读哪一页由 cache 按上一 step 的接受长度算好（_read_page_ids）：通常是一个请求
            # 的第 accept_index 个原地 page，存的正是最后被接受的那个 token 的隐藏态，也就是
            # MTP 层要的上一 token 隐藏态（该页是 ckpt block 时同样指向这份 state）
            page_ids = cache_accessor.get_read_page_ids()
        return read_from_singleton_paged_kv_cache(
            cache_accessor.kv["hidden_states"],
            page_ids,
        )

    def update_mtp_hidden_states(
        self, mtp_hidden_states: torch.Tensor, *, is_draft: bool
    ):
        cache_accessor = self.cache_dict["mtp"].get_accessor(self.global_n_layers - 1)
        if is_draft:
            # prefill / draft 链 / 把接受的隐藏态挪回第 0 个 in-place block：这些情况下
            # 一个请求只有一份 state，写第 0 个 in-place block，draft 链读写的就是这一页
            page_ids = cache_accessor.get_write_page_ids()[:, 0]  # (bsz,)
        else:
            # Draft model decode：第 i 个位置之后的隐藏态写第 i 个 in-place block，
            # 下次读的时候再按接受的 draft token 个数取对应那一列（_read_page_ids）
            mtp_hidden_states = mtp_hidden_states.view(
                -1, self.mtp_size, self.params.dim
            )
            page_ids = cache_accessor.get_write_page_ids()  # (bsz, mtp_size)
        update_singleton_paged_kv_cache(
            cache_accessor.kv["hidden_states"],
            page_ids,
            mtp_hidden_states,
        )

    @torch.inference_mode()
    def mtp_prefill(self, x, h, freqs_cis):
        for mgr in self.cache_dict.values():
            mgr.seq_len_delta.is_decode_stage = False

        mtp_delta = self.cache_dict["mtp"].mtp_seq_len_delta
        cp_ctx = self.cp_context
        cp_active = (
            cp_ctx.is_active
            and mtp_delta.delta_total_len >= cp_ctx.pcp_size
            and h.shape[0] != mtp_delta.delta_total_len
        )
        if cp_active:
            self._mtp_prefill_cp(x, h, freqs_cis)
            return

        last_token_offsets = mtp_delta.delta_prefix_lens_tensor_device[1:] - 1
        h = self.norm(h, compute_dtype=h.dtype)
        # 一个请求只有一份 state（本 chunk 最后一个 token 的隐藏态），写第 0 页
        self.update_mtp_hidden_states(h[last_token_offsets], is_draft=True)
        # For the first token of each request, set the embedding to zero to avoid using the wrong hidden state
        x[mtp_delta.delta_position_ids_tensor_device == 0] = 0
        # match embedding of token i with hidden of token i-1, so roll h by 1
        # NOTE: h should contain at least 2 tokens, otherwise the rolled h will be the same as original h
        h = torch.roll(h, shifts=1, dims=0)
        _ = self.layers[-1](x, freqs_cis, h, is_mtp=False)

    @property
    def non_mtp_layers(self):
        if self.mtp_size > 1 and self.pp_stage == self.pp_end_stage:
            return self.layers[:-1]
        return self.layers

    def _mtp_prefill_cp(self, x, h, freqs_cis):
        """CP-aware MTP prefill for the active context-parallel layout."""
        cp_ctx = self.cp_context
        mtp_delta = self.cache_dict["mtp"].mtp_seq_len_delta
        total_tokens = int(mtp_delta.delta_total_len)
        n_local = h.shape[0]

        h = self.norm(h, compute_dtype=h.dtype)

        last_token_offsets = mtp_delta.delta_prefix_lens_tensor_device[1:] - 1
        last_token_owner_ranks, last_token_offsets_local = (
            cp_ctx.position_owner_and_local_index(last_token_offsets, total_tokens)
        )
        owned_mask = last_token_owner_ranks == cp_ctx.cp_rank
        last_token_num = last_token_offsets.shape[0]
        hidden_dim = h.shape[-1]
        mtp_hidden_states = torch.zeros(
            last_token_num,
            hidden_dim,
            device=h.device,
            dtype=h.dtype,
        )

        if bool(owned_mask.any()):
            mtp_hidden_states[owned_mask] = h[last_token_offsets_local[owned_mask]]
        mtp_hidden_states = cp_ctx.cp_group.all_reduce(mtp_hidden_states)
        # gather last tokens' hidden states from all CP ranks
        self.update_mtp_hidden_states(mtp_hidden_states, is_draft=True)

        # get local embeddings and freqs for this rank's real local tokens
        if x.shape[0] != n_local:
            x = self.cp_context.slice_for_local(x, n_local, total_tokens)
        if freqs_cis.cos.shape[0] != n_local:
            freqs_cis = BatchedFreqsCis(
                self.cp_context.slice_for_local(freqs_cis.cos, n_local, total_tokens),
                self.cp_context.slice_for_local(freqs_cis.sin, n_local, total_tokens),
            )

        local_flat_indices, valid_mask = self.cp_context.local_flat_indices(
            n_local, total_tokens, x.device
        )
        main_mtp_delta = self.cache_dict["main"].mtp_seq_len_delta
        local_position_ids = main_mtp_delta.delta_position_ids_tensor_device[
            local_flat_indices
        ]
        # zero the first token embedding of each request
        x[valid_mask & (local_position_ids == 0)] = 0

        h_full = self.cp_context.allgather_hidden_states(h, None, None)
        prev_h_full = torch.roll(h_full, shifts=1, dims=0)
        prev_h = prev_h_full[local_flat_indices]
        _ = self.layers[-1](x, freqs_cis, prev_h, is_mtp=False)

    def _prefill_freqs(self, tokens, args) -> BatchedFreqsCis:
        return self.prepare_freqs_cis()

    def _run_residual_layers(self, layers, h, freqs_cis: BatchedFreqsCis):
        residual = None
        for layer in layers:
            h, residual = layer(h, freqs_cis, residual=residual)
        return h + residual if residual is not None else h

    def _run_non_mtp_layers(self, h, freqs_cis: BatchedFreqsCis):
        if self._layer_expects_residual_input():
            return self._run_residual_layers(self.non_mtp_layers, h, freqs_cis)
        for layer in self.non_mtp_layers:
            h = layer(h, freqs_cis)
        return h

    def _post_decode(self, h):
        if self.mtp_size > 1:
            self.update_mtp_hidden_states(
                self.norm(h, compute_dtype=h.dtype), is_draft=False
            )
        return self._post_layers(h).float()

    @torch.inference_mode()
    def prefill_no_pipeline(
        self, tokens: torch.Tensor, output_token_offsets: torch.Tensor, **args
    ) -> torch.Tensor:
        freqs_cis = self._prefill_freqs(tokens, args)

        delta_total = self.cache_dict["main"].seq_len_delta.delta_total_len
        tokens, _, freqs_cis = self.cp_context.split_prefill(
            tokens=tokens,
            hiddens=None,
            freqs_cis=freqs_cis,
            total_tokens=delta_total,
        )
        if self.cp_context.step_active:
            self.cp_context.prepare_local_lengths(
                self.cache_dict["main"].seq_len_delta,
                int(tokens.shape[0]),
                is_decode_stage=False,
            )

        h = self._pre_layers(tokens, **args)

        h = self._run_non_mtp_layers(h, freqs_cis)
        if self.mtp_size > 1:
            self.mtp_prefill(
                x=self._pre_layers_mtp(tokens, **args),
                h=h,
                freqs_cis=freqs_cis,
            )

        # CP: allgather back to full token order before output selection
        return self.cp_context.allgather_hidden_states(
            h,
            output_token_offsets,
            self._post_layers,
        )

    @torch.inference_mode()
    def decode_no_pipeline(self, tokens, freqs_cis: BatchedFreqsCis):
        h = self._pre_layers(tokens)
        h = self._run_non_mtp_layers(h, freqs_cis)
        return self._post_decode(h)

    @torch.inference_mode()
    def mtp_decode_no_pipeline(self, tokens, freqs_cis: BatchedFreqsCis):
        h = self._pre_layers_mtp(tokens)
        # draft 链的隐藏态读写都固定在第 0 个 in-place page 上（draft 只借用它一份 state）
        h = self.layers[-1](
            h, freqs_cis, self.read_mtp_hidden_states(is_draft=True), is_mtp=True
        )
        self.update_mtp_hidden_states(h, is_draft=True)
        h = self._post_layers_mtp(h)
        h = h.float()
        return h

    @torch.inference_mode()
    def draft(
        self, tasks, last_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None] | None:
        from chitu.backend import Backend

        sampler = Backend.executor.sampler

        if self.pp_size > 1 and self.pp_stage != self.pp_end_stage:
            return None

        bs = last_tokens.shape[0]
        if bs == 0:
            if self.do_empty_decode_callable_mtp is None:
                self._init_empty_mtp_draft_callable()
            # No moe_impl.prepare here: the executor's step body already ran
            # _prepare_moe_decode for this step.
            for i in range(1, self.mtp_size):
                self.do_empty_decode_callable_mtp((1,) + ("empty_mtp",))
            return None

        tokens = last_tokens

        if self.do_decode_callable_mtp is None:
            self._init_mtp_draft_callable(bs, tokens)
        if isinstance(self.cache_dict["main"], DenseKVCache):
            cache = self.cache_dict["main"]
            start_slot = (
                cache.req2slot[tasks.output_task_ids[0]]
                if tasks.task_type == TaskType.Prefill
                else cache.get_start_and_end_idx()[0]
            )
            key_mtp = (bs, start_slot, "mtp")
        elif isinstance(self.cache_dict["main"], PagedKVCache):
            key_mtp = (bs, get_global_args().infer.num_blocks) + ("mtp",)
        else:
            assert False
        extra_inputs_mtp, _ = self._decode_graph_extra_inputs_mtp(tokens, bs)

        # Both paths run the same K-1-step loop (`_mtp_draft_loop`) and return
        # the same drafts; only the loop's steps differ. Whether it can be
        # captured as a whole is up to the attention backend and the indexer,
        # which say so through `decode_supports_prepare_in_graph`.
        if self._use_mtp_draft_single_graph():
            next_tokens, draft_probs = self._draft_single_graph(
                tasks, tokens, key_mtp, extra_inputs_mtp, sampler
            )
        else:
            next_tokens, draft_probs = self._draft_eager(
                tasks, tokens, key_mtp, extra_inputs_mtp, sampler
            )

        # Only the sample rank carries a sampler, and only it uses drafts.
        if sampler is not None:
            return next_tokens, draft_probs
        return None

    def _init_mtp_draft_callable(self, bs: int, tokens: torch.Tensor):
        """Lazily build the CUDA-graph callable for the MTP draft decode."""
        infer_args = get_global_args().infer
        decode_graph_pool_handle = self._mtp_graph_pool
        before_replay_callback = None
        if is_ascend() and not (
            infer_args.cache_type == "skew"
            and NpuAttnBackend.should_use_attn_from_cinfer_ascendc(
                self.args.models.type, infer_args.max_batch_size
            )
        ):
            if hasattr(self.args.models, "index_topk"):
                # DSA sparse MLA reads only min(seq_len, topk) KV positions, NOT the
                # full context length. `prepare_decoding_attn` ->
                # `prepare_sparse_mla_metadata` recomputes this host list on every
                # decode step (before each replay).
                actual_seq_lengths_kv_fn = (
                    lambda: self.attn_backend.actual_seq_lengths_kv
                )
            else:
                actual_seq_lengths_kv_fn = lambda: self.cache_dict[
                    "main"
                ].seq_len_delta.new.lens_list
            before_replay_callback = lambda graph: graph.update(
                cpu_update_input=[{"actual_seq_lengths_kv": actual_seq_lengths_kv_fn()}]
            )

        tokens_max_nelem = self.max_batch_size_per_dp * self._numel_per_seq(bs, tokens)
        _, extra_inputs_mtp_max_nelem = self._decode_graph_extra_inputs_mtp(tokens, bs)

        @make_dispatched_graphed_callables(
            args_max_nelem=(tokens_max_nelem, *extra_inputs_mtp_max_nelem),
            kwargs_max_nelem={},
            before_capture_callback=lambda: self.prepare_decoding_attn(is_mtp=True),
            before_replay_callback=before_replay_callback,
            enable=self.use_cuda_graph,
            graph_pool=decode_graph_pool_handle,
        )
        def do_decode_mtp(tokens, *extra_inputs_mtp):
            return self._mtp_decode(tokens, extra_inputs_mtp)

        self.do_decode_callable_mtp = do_decode_mtp

    # ------------------------------------------------------------------
    # MTP draft: one K-1-step loop, optionally captured as a single graph.
    # ------------------------------------------------------------------

    def _use_mtp_draft_single_graph(self) -> bool:
        """Whether the whole MTP draft loop can run inside one captured graph.

        The captured loop advances the MTP cache position on the device and
        re-prepares the attention metadata per step, so the attention backend
        and the indexer (when the model has one) both have to build that
        metadata from device tensors alone. See
        `AttnBackend.decode_supports_prepare_in_graph`,
        `DSAIndexer.decode_supports_prepare_in_graph`, and
        `chitu/attn_backend/README.md` for which ones qualify.

        The answer must be identical on every TP rank -- it decides whether the
        loop's per-step collectives run at all, so a rank-dependent answer would
        deadlock -- and never looks at `sampler` state, which only the sample
        rank has. Greedy vs non-greedy is not part of it either: one callable
        draws every step in-graph, greedy rows keeping their argmax and the rest
        sampling p' over the configured `infer.max_top_k_samples` candidates.
        """
        if not self.mtp_draft_single_graph:
            return False

        blockers = []
        if self.mtp_size <= 1:
            blockers.append("mtp_size <= 1")
        if not self.use_cuda_graph:
            blockers.append("use_cuda_graph is off")
        if not self._decode_prepare_in_graph():
            blockers.append(
                "the attention backend or the indexer prepares decode metadata "
                "on the host"
            )

        if blockers:
            logger.warning_once(
                "infer.mtp_draft_single_graph is enabled but the draft loop cannot be "
                f"captured ({'; '.join(blockers)}); running the per-step draft instead"
            )
            return False
        logger.info_once(
            "MTP draft: capturing all "
            f"{self.mtp_size - 1} draft steps into one CUDA graph"
        )
        return True

    def _decode_prepare_in_graph(self) -> bool:
        """Whether a decode step's prepares may run inside the captured region.

        Both sides have to agree: the attention backend, and the indexer when
        the model has one.
        """
        return (
            self.attn_backend.decode_supports_prepare_in_graph()
            and self._indexer_decode_supports_prepare_in_graph()
        )

    def _indexer_decode_supports_prepare_in_graph(self) -> bool:
        """Whether the indexer's per-step metadata can be built in-graph.

        Models without an indexer (`indexer_backend is None`) trivially qualify.
        """
        indexer = getattr(self, "indexer_backend", None)
        return indexer is None or indexer.decode_supports_prepare_in_graph()

    def _prepare_mtp_caches(self, tasks, step: int) -> None:
        """Move the MTP cache position to `step` of the draft loop, on the host."""
        for cache in self.cache_dict.values():
            cache.prepare_mtp_cache_decode(tasks, step)

    def _advance_mtp_caches(self) -> None:
        """Advance the MTP cache position by one step, on the device."""
        for cache in self.cache_dict.values():
            cache.advance_mtp_cache_decode()

    def _mtp_decode(self, tokens, extra_inputs_mtp) -> torch.Tensor:
        """One MTP forward step, on the decode graph's extra inputs."""
        freqs_cis = self._prepare_freqs_cis_for_decode_mtp(*extra_inputs_mtp)
        return self.mtp_decode_no_pipeline(tokens, freqs_cis)

    def _mtp_draft_loop(self, tokens, prepare_step, forward, sample):
        """Run the K-1 MTP draft steps, returning their tokens and proposals.

        Eager and captured MTP prepare the cache and attention for each
        step. DSpark projects the entire block first, so only its Markov
        correction and sampling depend on the previous token. All paths
        share proposal collection and TP broadcast.
        """
        token_list = []
        proposal_list = []
        for step in range(1, self.mtp_size):
            if prepare_step is not None:
                prepare_step(step)
                self.prepare_decoding_attn(is_mtp=True)
            logits = forward(step, tokens)
            token, proposal = sample(logits)
            self.tp_group.broadcast(token, src=self.tp_group.rank_list[0])
            tokens = token
            token_list.append(token)
            if proposal is not None:
                proposal_list.append(proposal)
        return token_list, proposal_list

    @staticmethod
    def _numel_per_seq(batch_size: int, x: torch.Tensor) -> int:
        """Elements per sequence in a decode-graph tensor."""
        if batch_size > 0:
            return x.numel() // batch_size
        assert x.shape[0] == 0
        return functools.reduce(operator.mul, x.shape[1:], 1)

    @torch.inference_mode()
    def _draft_eager(self, tasks, tokens, key_mtp, extra_inputs_mtp, sampler):
        """Run the draft loop eagerly, one captured decode graph per step.

        The fallback whenever the loop cannot be captured as a whole: the
        feature is off, or the attention backend still prepares host-side
        metadata per step (`decode_supports_prepare_in_graph()` is False). The per-step
        forward is still a captured graph, `do_decode_callable_mtp`, and the
        attention metadata and the sampling stay outside it, on the host.
        """

        forward = self.do_decode_callable_mtp
        assert forward is not None  # initialized by `_init_mtp_draft_callable`

        def prepare_step(step):
            self._prepare_mtp_caches(tasks, step)
            # This path prepares each phase on the host, outside the per-step
            # graph, so each phase pins the indexer's bound for itself. The
            # attention backend is left alone: its own reservation is about a
            # capture that holds several phases, and this path still captures
            # one phase per graph.
            self._reserve_decoding_indexer(is_mtp=True)

        return self._sample_draft_eager(
            tokens,
            sampler,
            forward=lambda step, tokens: forward(key_mtp, tokens, *extra_inputs_mtp),
            prepare_step=prepare_step,
        )

    def _sample_draft_eager(self, tokens, sampler, forward, prepare_step=None):
        def sample(logits):
            if sampler is not None and sampler.draft_params_match(logits.shape[0]):
                return sampler.sample_draft_tokens(logits)
            return torch.argmax(logits, dim=-1), None

        token_list, proposal_list = self._mtp_draft_loop(
            tokens, prepare_step, forward, sample
        )
        # All-greedy batches never produce p', so proposal_list stays empty.
        draft_probs = None
        if proposal_list:
            draft_probs = (
                torch.stack([probs for probs, _ in proposal_list], dim=1),
                torch.stack([token_ids for _, token_ids in proposal_list], dim=1),
            )
        return torch.stack(token_list, dim=1), draft_probs  # (bs, K-1), p' or None

    def _prepare_mtp_draft_step1(self, tasks) -> None:
        """Reset the MTP cache position to the first draft step (offset=1).

        The captured loop advances the position by one per step, so it must
        start from step 1 on every run: on a new graph key's warmup pass, before
        the capture itself, and before every replay.

        It also declares the draft's decode shape to the attention backend: this
        out-of-graph call says "the metadata for this shape is prepared inside a
        captured region", so the backend builds whatever it has to build on the
        next prepare -- which precedes the capture -- instead of while
        capturing. See `AttnBackend.reserve_metadata_for_decode`.

        The reservation covers the whole captured loop, not just this step:
        every further step is one token longer, so that is how far
        `phases_after` reaches (see `reserve_decoding_attn`).
        """
        self._prepare_mtp_caches(tasks, 1)
        self.reserve_decoding_attn(is_mtp=True, phases_after=self.mtp_size - 2)

    def _draft_proposal_inputs(self, sampler, bs: int, device):
        """The per-request proposal knobs as graph inputs.

        Ranks without a sampler still run the same callable -- the sample
        rank's in-graph broadcast overwrites their draft tokens -- so their
        knobs only have to match in shape and dtype. So does a batch the sampler
        has not prepared: the backend warmup calls `draft()` without the
        executor's per-step `prepare_draft_sample_params`, and the knobs must
        still carry one row per request. The graph bounds its proposal width.
        """
        if sampler is not None and sampler.draft_params_match(bs):
            return sampler.draft_sample_params()
        return (
            torch.ones(bs, dtype=torch.float32, device=device),
            torch.full((bs,), self.max_top_k_samples, dtype=torch.int32, device=device),
            torch.ones(bs, dtype=torch.float32, device=device),
            torch.zeros(bs, dtype=torch.bool, device=device),
        )

    @torch.inference_mode()
    def _draft_single_graph(self, tasks, tokens, key_mtp, extra_inputs_mtp, sampler):
        """Run all K-1 MTP draft steps in one captured graph replay."""
        # Make the current batch visible to the before-replay callback that
        # rewinds the MTP position before each replay.
        self._mtp_draft_single_graph_tasks = tasks
        bs = tokens.shape[0]

        # The before-replay callback does not run for the warmup pass or for
        # the capture itself, so rewind here as well; this is also what declares
        # the draft's attention metadata shape to the backend.
        self._prepare_mtp_draft_step1(tasks)

        if self._mtp_draft_single_graph_callable is None:
            self._init_mtp_draft_single_graph_callable(bs, tokens)
        assert self._mtp_draft_single_graph_callable is not None
        out = self._mtp_draft_single_graph_callable(
            key_mtp,
            tokens,
            *self._draft_proposal_inputs(sampler, bs, tokens.device),
            *extra_inputs_mtp,
        )
        # Graph output: (bs, K-1, 1 + 2*max_top_k_samples) float32 -- the drafted token,
        # then the sparse proposal p' as probs followed by token ids.
        max_top_k_samples = self.max_top_k_samples
        return (
            out[..., 0].to(torch.int64),
            (
                out[..., 1 : 1 + max_top_k_samples],
                out[..., 1 + max_top_k_samples :].to(torch.int64),
            ),
        )

    def _init_mtp_draft_single_graph_callable(self, bs: int, tokens: torch.Tensor):
        """Lazily build the single-graph callable for the whole MTP draft.

        Unlike `_init_mtp_draft_callable`, the captured function runs every
        draft step (K-1 of them): it advances the MTP cache position on device,
        prepares the attention metadata, runs the MTP forward, draws the next
        token -- argmax for greedy rows, Gumbel-max from p' for the rest -- and
        broadcasts it across TP ranks.

        The proposal knobs are graph inputs (the sample rank rebuilds them on
        every decode step, see `prepare_draft_sample_params`) and the Gumbel
        noise comes from this callable's graph-registered RNG, so neither the
        draw nor the buffers it writes to leave the captured region. The single
        output packs the K-1 drafted tokens (as float32) followed by the sparse
        proposal p' (top-k probs, then top-k token ids), all `self.max_top_k_samples`
        wide, which is what lets one callable serve any batch whose graphs are
        already captured.
        """
        # The builder is rank-uniform: the same callable is created on every TP
        # rank, so the eager warmup pass it runs issues the same collectives
        # everywhere. The sampling itself is a static helper, so it does not
        # need the (sample-rank-only) `sampler` object.
        from chitu.sampling.sampler import Sampler

        bs_max = self.max_batch_size_per_dp
        max_top_k_samples = self.max_top_k_samples
        # One generator per callable: it is registered on the graphs this
        # callable captures, so the RNG state rides along with them and every
        # replay draws fresh noise.
        generator = torch.Generator(device=tokens.device)

        def do_decode_mtp_all(
            tokens,
            draft_temperatures,
            draft_top_ks,
            draft_top_ps,
            draft_greedy_mask,
            *extra_inputs_mtp,
        ):
            def prepare_step(step):
                # Step 1 is prepared outside the graph, see
                # `_prepare_mtp_draft_step1`; the rest only move on by one.
                if step > 1:
                    self._advance_mtp_caches()

            def sample(logits):
                return Sampler.sample_draft_token(
                    logits,
                    draft_temperatures,
                    draft_top_ks,
                    draft_top_ps,
                    draft_greedy_mask,
                    max_top_k_samples,
                    generator,
                )

            token_list, proposal_list = self._mtp_draft_loop(
                tokens,
                prepare_step=prepare_step,
                forward=lambda step, tokens: self._mtp_decode(tokens, extra_inputs_mtp),
                sample=sample,
            )
            # A graphed callable may only return a single tensor, so pack the
            # drafted token, the sparse proposal probs and its token ids into one
            # (bs, K-1, 1 + 2*max_top_k_samples) float32 tensor. Vocab ids below 2**24
            # round-trip through float32 exactly, and the proposal rows are
            # zero-padded to `max_top_k_samples`, exactly like the eager draft path.
            return torch.cat(
                [
                    torch.stack(token_list, dim=1).to(torch.float32).unsqueeze(-1),
                    torch.stack([probs for probs, _ in proposal_list], dim=1),
                    torch.stack(
                        [token_ids for _, token_ids in proposal_list], dim=1
                    ).to(torch.float32),
                ],
                dim=-1,
            )

        def rewind():
            """Restart the draft loop at its first step, out of the graph.

            Runs on the before-capture callback -- a backend may initialize
            metadata on a first execution, which must not land in the graph --
            and before every replay, since the captured loop leaves the MTP
            position at its last step.
            """
            self._prepare_mtp_draft_step1(self._mtp_draft_single_graph_tasks)

        def before_capture():
            rewind()
            # The loop's own `prepare_decoding_attn` runs inside the captured
            # region; run it once more here so nothing the backend builds on a
            # first execution ends up in the graph.
            self.prepare_decoding_attn(is_mtp=True)

        _, extra_inputs_mtp_max_nelem = self._decode_graph_extra_inputs_mtp(tokens, bs)
        self._mtp_draft_single_graph_callable = make_dispatched_graphed_callables(
            args_max_nelem=(
                bs_max * self._numel_per_seq(bs, tokens),
                bs_max,
                bs_max,
                bs_max,
                bs_max,
                *extra_inputs_mtp_max_nelem,
            ),
            kwargs_max_nelem={},
            before_capture_callback=before_capture,
            before_replay_callback=lambda graph: rewind(),
            enable=self.use_cuda_graph,
            graph_pool=self._mtp_graph_pool,
            generators=[generator],
        )(do_decode_mtp_all)

    @functools.cached_property
    def _mtp_graph_pool(self):
        # Empty and populated draft paths never run at the same time.
        return torch.cuda.graph_pool_handle() if self.use_cuda_graph else None

    def _init_empty_mtp_draft_callable(self):
        """Lazily build the CUDA-graph callable for the EMPTY MTP draft.

        The empty-batch MTP draft (K-1 layer-(n-1) MoE dispatches, no tokens)
        runs from postprocess_generate_draft -> draft(bs==0) BEFORE any empty
        main decode. Its graph callable is therefore created here, in the
        draft/postprocess side, NOT in decode() — draft and MTP concerns must
        not live in decode().
        """

        @make_dispatched_graphed_callables(
            args_max_nelem=(),
            kwargs_max_nelem={},
            before_replay_callback=None,
            enable=self.use_cuda_graph,
            graph_pool=self._mtp_graph_pool,
        )
        def do_empty_decode_mtp():
            return self.empty_mtp_decode()

        self.do_empty_decode_callable_mtp = do_empty_decode_mtp

    @torch.inference_mode()
    def prefill_pipeline(
        self,
        tokens: torch.Tensor | None,
        hiddens: torch.Tensor | None,
        output_token_offsets: torch.Tensor,
        **args,
    ) -> torch.Tensor:
        freqs_cis = self._prefill_freqs(tokens, args)

        delta_total = self.cache_dict["main"].seq_len_delta.delta_total_len

        if self.pp_stage == 0:
            tokens, _, freqs_cis = self.cp_context.split_prefill(
                tokens=tokens,
                hiddens=None,
                freqs_cis=freqs_cis,
                total_tokens=delta_total,
            )
            batch_size = tokens.shape[0]
            assert hiddens is None
            h = self._pre_layers(tokens, **args)
        else:
            if self.pp_stage == self.pp_end_stage and self.mtp_size > 1:
                tokens, hiddens, freqs_cis = self.cp_context.split_prefill(
                    tokens=tokens,
                    hiddens=hiddens,
                    freqs_cis=freqs_cis,
                    total_tokens=delta_total,
                )
            else:
                _, hiddens, freqs_cis = self.cp_context.split_prefill(
                    tokens=None,
                    hiddens=hiddens,
                    freqs_cis=freqs_cis,
                    total_tokens=delta_total,
                )

            batch_size = hiddens.shape[0]
            h = hiddens
            del hiddens

        if self.cp_context.step_active:
            self.cp_context.prepare_local_lengths(
                self.cache_dict["main"].seq_len_delta,
                int(batch_size),
                is_decode_stage=False,
            )

        h = self._run_non_mtp_layers(h, freqs_cis)

        if self.pp_stage == self.pp_end_stage:
            if self.mtp_size > 1:
                assert tokens is not None
                self.mtp_prefill(
                    x=self._pre_layers_mtp(tokens, **args),
                    h=h,
                    freqs_cis=freqs_cis,
                )
            return self.cp_context.allgather_hidden_states(
                h,
                output_token_offsets,
                self._post_layers,
            )
        return h

    @torch.inference_mode()
    def decode_pipeline(self, tokens, freqs_cis: BatchedFreqsCis):
        if self.pp_stage == 0:
            h = self._pre_layers(tokens)
        else:
            h = tokens
        h = self._run_non_mtp_layers(h, freqs_cis)
        return self._post_decode(h) if self.pp_stage == self.pp_end_stage else h

    def _run_empty_moe_layers(self, layers):
        for it, layer in enumerate(layers):
            if self.local_begin_layer_id + it < self.moe_impl.n_dense_layers:
                continue
            layer.mlp(self.dummy_input)

    @torch.inference_mode()
    def empty_prefill(self) -> torch.Tensor:
        self.cp_context.set_step_active(False)
        # No moe_impl.prepare here: the executor's step body already ran
        # _prepare_moe_prefill for this step.
        if self.specialize_embed_tokens_lm_head_parallel and self.pp_stage == 0:
            self.embed_tokens(
                self.dummy_embed_tokens_input,
                self.global_embed_num_tokens,
                self.embed_tokens_cum_num_tokens,
            )
        if self._requires_empty_token_collective():
            self._run_empty_moe_layers(self.layers)
        if (
            self.specialize_embed_tokens_lm_head_parallel
            and self.pp_stage == self.pp_end_stage
        ):
            if not getattr(self.params, "tie_word_embeddings", False):
                self.lm_head(
                    self.dummy_input,
                    self.global_lm_head_num_tokens,
                    self.lm_head_cum_num_tokens,
                )
            else:
                self.embed_tokens.forward_as_lm_head(
                    self.dummy_input,
                    self.global_lm_head_num_tokens,
                    self.lm_head_cum_num_tokens,
                )
        return None

    def _requires_empty_token_collective(self) -> bool:
        return self.ep_size > 1 or bool(
            self.moe_impl is not None
            and getattr(self.moe_impl, "requires_empty_token_collective", False)
        )

    @torch.inference_mode()
    def empty_decode(self):
        # No moe_impl.prepare here: the executor's step body already ran
        # _prepare_moe_decode for this step.
        if self.specialize_embed_tokens_lm_head_parallel and self.pp_stage == 0:
            self.embed_tokens(
                self.dummy_embed_tokens_input,
                self.global_embed_num_tokens,
                self.embed_tokens_cum_num_tokens,
            )
        self._run_empty_moe_layers(self.non_mtp_layers)
        if (
            self.specialize_embed_tokens_lm_head_parallel
            and self.pp_stage == self.pp_end_stage
        ):
            if not getattr(self.params, "tie_word_embeddings", False):
                self.lm_head(
                    self.dummy_input,
                    self.global_lm_head_num_tokens,
                    self.lm_head_cum_num_tokens,
                )
            else:
                self.embed_tokens.forward_as_lm_head(
                    self.dummy_input,
                    self.global_lm_head_num_tokens,
                    self.lm_head_cum_num_tokens,
                )
        return self.graph_dummy_output

    @torch.inference_mode()
    def empty_mtp_decode(self):
        if self.specialize_embed_tokens_lm_head_parallel:
            self._pre_layers_mtp(self.dummy_embed_tokens_input)
        self.layers[-1].mlp(self.dummy_input)
        if self.specialize_embed_tokens_lm_head_parallel:
            self._post_layers_mtp(self.dummy_input)
        return self.graph_dummy_output

    @torch.inference_mode()
    def prefill(
        self,
        tokens: torch.Tensor | None,
        hiddens: torch.Tensor | None,
        output_token_offsets: torch.Tensor,
        **args,
    ) -> torch.Tensor:
        """Run the prefill forward pass.

        Prefill caches KV states for prompt tokens and returns the selected
        hidden states or logits for the last prompt token of each request
        (specified by ``output_token_offsets``).

        In PP mode, ``tokens`` is None on non-first stages (hidden states are
        received from the preceding stage).  The first stage embeds tokens and
        sends hidden states downstream; intermediate stages process hidden
        states only; the last stage projects to logits.

        Args:
            tokens: Flat tensor of token IDs for the first PP stage; None
                   for later stages (which receive hidden states).
            hiddens: Hidden states from the previous PP stage (None for stage 0).
            output_token_offsets: Per-request positions of the last prompt token
                                  (used to select outputs for sampling).
        Returns:
            Logits for the last prompt token of each request (on the last PP
            stage), or hidden states to forward to the next PP stage.
        """
        if hiddens is not None and len(hiddens) == 0:
            return self.empty_prefill()
        if tokens is not None and len(tokens) == 0:
            return self.empty_prefill()

        for cache in self.cache_dict.values():
            cache.seq_len_delta.is_decode_stage = False
        # Decide Whether the current step enable prefill cp
        self.cp_context.set_step_active(
            self.cp_context._should_split_prefill(
                self.cache_dict["main"].seq_len_delta.delta_total_len
            )
        )

        # 元数据准备必须与 attn_backend 的路由判定保持一致，不能由 prefill/decode
        # 函数身份决定：开启 prefix caching 后，若 prefill 请求的前缀全部命中(PD分离)，
        # 该 step会路由到 decode kernel，此时应准备 decode 元数据，
        # 否则 metadata 中的 batchsize 会与实际 q 不一致。
        if self.attn_backend.route_to_decode(self.cache_dict["main"].seq_len_delta):
            # A prefill step that routes to the decode kernels prepares decode
            # metadata, so it reserves it the same way a decode step does.
            self.reserve_decoding_attn()
            self.prepare_decoding_attn()
        else:
            self.reserve_prefilling_attn()
            self.attn_backend.prepare_metadata_for_prefill(
                self.cache_dict["main"].seq_len_delta
            )
            indexer = getattr(self, "indexer_backend", None)
            if indexer is not None:
                indexer.prepare_metadata_for_prefill(
                    self.cache_dict["main"].seq_len_delta
                )
        if self.pp_size > 1:
            return self.prefill_pipeline(tokens, hiddens, output_token_offsets, **args)
        else:
            assert hiddens is None
            return self.prefill_no_pipeline(tokens, output_token_offsets, **args)

    def reserve_prefilling_attn(self) -> None:
        """Reserve one prefill step's attention metadata, from allocated sizes.

        Runs immediately before this step's `prepare_metadata_for_prefill`.
        """
        self.attn_backend.reserve_metadata_for_prefill(
            self.cache_dict["main"].seq_len_delta,
            self.cache_dict["main"].get_gpu_block_table(),
            self.cache_dict["main"].block_size,
        )

    def reserve_decoding_attn(self, is_mtp=False, phases_after: int = 0):
        """Reserve one decode step's attention metadata, from allocated sizes.

        Runs once per decode step, outside any captured region, before
        `prepare_decoding_attn`. `is_mtp` picks the delta that describes the
        step -- the MTP verify phase's `mtp_size`, or a draft phase's one -- and
        `phases_after` the phases that follow it, for a capture that runs
        several. See `AttnBackend.reserve_metadata_for_decode`. The indexer
        reserves alongside, since it has per-capture state of its own.
        """
        seq_len_delta = self.cache_dict["main"].get_seq_len_delta(is_mtp)
        self.attn_backend.reserve_metadata_for_decode(
            seq_len_delta,
            self.cache_dict["main"].get_gpu_block_table(),
            self.cache_dict["main"].block_size,
        )
        self._reserve_decoding_indexer(is_mtp, phases_after)

    def _reserve_decoding_indexer(self, is_mtp: bool, phases_after: int = 0) -> None:
        """Pin the indexer's per-capture decode state, outside any capture.

        Separate from `reserve_decoding_attn` because some callers need only
        this one: an eager MTP draft captures one phase per graph, but the
        indexer's state still has to be reserved for every step it runs.
        """
        indexer = getattr(self, "indexer_backend", None)
        if indexer is not None:
            indexer.reserve_metadata_for_decode(
                self.cache_dict["main"].get_seq_len_delta(is_mtp), phases_after
            )

    def prepare_decoding_attn(self, is_mtp=False):
        self.attn_backend.prepare_metadata_for_decode(
            self.cache_dict["main"].get_seq_len_delta(is_mtp),
            self.cache_dict["main"].get_gpu_block_table(),
            self.cache_dict["main"].block_size,
        )

    def _decode_graph_extra_inputs(
        self, tokens: torch.Tensor, batch_size: int
    ) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...]]:
        """
        Optional extra tensor inputs for CUDA-graphed decode.

        Why this exists:
        - In CUDA graph replay, Python-side logic in `prepare_freqs_cis()` is NOT re-executed.
        - If a model needs per-step dynamic values (e.g. per-request RoPE deltas) to affect freqs,
          it must be provided as a tensor argument to the graphed callable so StaticTensor can update it.

        Returns:
            (extra_inputs, extra_inputs_max_nelem)
            - extra_inputs: tuple of tensors passed to the graphed callable after `tokens`
            - extra_inputs_max_nelem: matching tuple of maximum nelem for StaticTensor allocation
        """
        return (), ()

    def _decode_graph_extra_inputs_mtp(
        self, tokens: torch.Tensor, batch_size: int
    ) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...]]:
        """
        Optional extra tensor inputs for CUDA-graphed MTP decode.

        Same motivation as `_decode_graph_extra_inputs()`, but for the MTP decode callable.
        """
        return (), ()

    def _prepare_freqs_cis_for_decode(
        self, *extra_inputs: torch.Tensor
    ) -> BatchedFreqsCis:
        """
        Build freqs_cis for decode inside the CUDA-graphed callable.

        Default behavior: ignore extra inputs and defer to `prepare_freqs_cis()`.
        Models may override this to incorporate extra tensor inputs (e.g. RoPE deltas).
        """
        return self.prepare_freqs_cis()

    def _prepare_freqs_cis_for_decode_mtp(
        self, *extra_inputs: torch.Tensor
    ) -> BatchedFreqsCis:
        """
        Build freqs_cis for MTP decode inside the CUDA-graphed callable.

        Default behavior: ignore extra inputs and defer to `prepare_freqs_cis_mtp()`.
        Models may override this to incorporate extra tensor inputs (e.g. RoPE deltas).
        """
        return self.prepare_freqs_cis_mtp()

    @torch.inference_mode()
    def decode(self, tokens: torch.Tensor):
        batch_size = len(tokens)
        self.cp_context.set_step_active(False)

        if isinstance(self.cache_dict["main"], DenseKVCache):
            key = (batch_size, self.cache_dict["main"].get_start_and_end_idx()[0])
        elif isinstance(self.cache_dict["main"], PagedKVCache):
            # get_global_args().infer.num_blocks is in key to re-trace after warming-up
            key = (batch_size, get_global_args().infer.num_blocks)
        else:
            assert False

        for cache in self.cache_dict.values():
            cache.seq_len_delta.is_decode_stage = True

        prepare_in_graph = self._decode_prepare_in_graph()
        if batch_size != 0:
            # One reserve per decode step, then the step's prepares: outside
            # the capture when the backend needs the host, inside it otherwise.
            self.reserve_decoding_attn()
            if not prepare_in_graph:
                self.prepare_decoding_attn()

        infer_args = get_global_args().infer

        extra_inputs, extra_inputs_max_nelem = self._decode_graph_extra_inputs(
            tokens, batch_size
        )

        if self.do_decode_callable is None:
            decode_graph_pool_handle = (
                torch.cuda.graph_pool_handle() if self.use_cuda_graph else None
            )

            before_replay_callback = None

            if is_ascend() and not (
                infer_args.cache_type == "skew"
                and NpuAttnBackend.should_use_attn_from_cinfer_ascendc(
                    self.args.models.type, infer_args.max_batch_size
                )
            ):
                if hasattr(self.args.models, "index_topk"):
                    # DSA sparse MLA read only min(seq_len, topk) KV positions, NOT the full context length.
                    # `prepare_decoding_attn` -> `prepare_sparse_mla_metadata` recomputes this host list on
                    # every decode step (before each replay).
                    actual_seq_lengths_kv_fn = (
                        lambda: self.attn_backend.actual_seq_lengths_kv
                    )
                else:
                    actual_seq_lengths_kv_fn = lambda: self.cache_dict[
                        "main"
                    ].seq_len_delta.new.lens_list

                before_replay_callback = lambda graph: graph.update(
                    cpu_update_input=[
                        {"actual_seq_lengths_kv": actual_seq_lengths_kv_fn()}
                    ]
                )

            tokens_max_nelem = self.max_batch_size_per_dp * self._numel_per_seq(
                batch_size, tokens
            )

            @make_dispatched_graphed_callables(
                args_max_nelem=(
                    self.mtp_size * tokens_max_nelem,
                    *extra_inputs_max_nelem,
                ),
                kwargs_max_nelem={},
                before_capture_callback=(
                    None if prepare_in_graph else self.prepare_decoding_attn
                ),
                before_replay_callback=before_replay_callback,
                enable=self.use_cuda_graph,
                graph_pool=decode_graph_pool_handle,
            )
            def do_decode(tokens, *extra_inputs):
                if prepare_in_graph:
                    self.prepare_decoding_attn()
                freqs_cis = self._prepare_freqs_cis_for_decode(*extra_inputs)
                if self.pp_size > 1:
                    return self.decode_pipeline(tokens, freqs_cis)
                else:
                    return self.decode_no_pipeline(tokens, freqs_cis)

            self.do_decode_callable = do_decode

            if self._requires_empty_token_collective():

                @make_dispatched_graphed_callables(
                    args_max_nelem=(),
                    kwargs_max_nelem={},
                    before_replay_callback=None,
                    enable=self.use_cuda_graph,
                    # Empty and populated decode paths never run together.
                    graph_pool=decode_graph_pool_handle,
                )
                def do_empty_decode():
                    return self.empty_decode()

                self.do_empty_decode_callable = do_empty_decode

        if batch_size != 0:
            return self.do_decode_callable(key, tokens, *extra_inputs)
        else:
            if not self._requires_empty_token_collective():
                return None
            if self.mtp_size > 1:
                return self.do_empty_decode_callable((1,) + ("empty_main",))
            else:
                return self.do_empty_decode_callable((1,) + ("empty",))


class MoeGate(nn.Module):
    def __init__(
        self,
        op_impl,
        dim,
        topk,
        *,
        n_groups,
        topk_groups,
        topk_as_topk_group_criteria,
        score_func,
        route_scale,
        n_experts,
        bias,
        e_score_correction_bias,
        norm_prob,
        n_fused_shared_experts: int,
        _debug_force_moe_balance: Optional[bool] = None,
    ):
        """
        Initializes the Gate module.
        """
        super().__init__()
        self.op_impl = op_impl
        self.dim = dim
        self.topk = topk
        self.n_groups = n_groups
        self.topk_groups = topk_groups
        self.topk_as_topk_group_criteria = topk_as_topk_group_criteria
        self.score_func = score_func
        self.route_scale = route_scale
        self.n_experts = n_experts
        self.weight = nn.Parameter(torch.empty((n_experts, self.dim)))
        self.bias = bias
        self.e_score_correction_bias = e_score_correction_bias
        self.norm_prob = norm_prob
        self.n_fused_shared_experts = n_fused_shared_experts
        self.output_dtypes: Optional[tuple[torch.dtype, torch.dtype]] = None

        if _debug_force_moe_balance is None:
            _debug_force_moe_balance = get_global_args().debug.force_moe_balance
        self._debug_force_moe_balance = _debug_force_moe_balance
        if self._debug_force_moe_balance:
            self._debug_force_moe_balance_mask_cache = (
                self._debug_gen_force_moe_balance_mask(
                    ceil_div(get_global_args().infer.max_batch_size, get_dp_size())
                )
            )

    def _debug_gen_force_moe_balance_mask(self, bs):
        # Strategy: For token i, pick ((i to i + topk) % n_experts)-th expert.
        # Note that the picked experts should have contiguous ids, so it is compatible
        # with expert grouping.
        mask = torch.ones((bs, self.n_experts), dtype=torch.bool, device="cuda")
        for k in range(self.topk):
            r = torch.arange(bs, device=mask.device)
            mask[r, (bs * get_dp_group().rank_in_group + r + k) % self.n_experts] = (
                False
            )
        return mask

    def forward(self, x):
        """
        Forward pass for the gating mechanism.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Routing weights and selected expert indices.
        """
        if x.shape[0] == 0:
            return torch.empty(
                (0, self.topk + self.n_fused_shared_experts),
                dtype=(
                    self.output_dtypes[1] if self.output_dtypes else self.weight.dtype
                ),
                device=self.weight.device,
            ), torch.empty(
                (0, self.topk + self.n_fused_shared_experts),
                dtype=self.output_dtypes[0] if self.output_dtypes else torch.int32,
                device=self.weight.device,
            )
        scores = F.linear(x, self.weight, self.bias)

        e_score_correction_bias = self.e_score_correction_bias
        if self._debug_force_moe_balance:
            if x.shape[0] <= self._debug_force_moe_balance_mask_cache.shape[0]:
                # decode
                mask = self._debug_force_moe_balance_mask_cache[: x.shape[0]]
            else:
                # prefill
                mask = self._debug_gen_force_moe_balance_mask(x.shape[0])
            scores.masked_fill_(mask, float("-inf"))
            e_score_correction_bias = None

        indices, weights = moe_gate(
            scores,
            self.topk,
            num_expert_group=self.n_groups,
            topk_group=self.topk_groups,
            topk_as_topk_group_criteria=self.topk_as_topk_group_criteria,
            e_score_correction_bias=e_score_correction_bias,
            score_func=self.score_func,
            norm_prob=self.norm_prob,
            routed_scaling_factor=self.route_scale,
            output_dtypes=self.output_dtypes,
        )
        if self.output_dtypes is None:
            weights = weights.type_as(x)
            indices = indices.to(torch.int32)

        if self.n_fused_shared_experts > 0:
            weights, indices = add_shared_experts(
                weights, indices, self.n_experts, self.n_fused_shared_experts
            )

        return weights, indices


class ParallelMoeBlock(nn.Module):
    """
    Mixture-of-Experts (MoE) block.

    An object of this class includes MoeGate, MoeExperts, and maybe shared experts in a separated object
    (if fuse_shared_experts=False). This object maybe in parallel.

    Args:
        gate (MoeGate): The gating layer.
        experts (QuantizedMoeExpertsBase): The layer containing routed experts + fused shared experts
        non_fused_shared_experts (Optional[nn.Module]): Optional layer for shared experts if not fused.
        layer_id (int): The layer id of this MoE block.
        enable_dynamic_load_balance: If True, enable dynamic load balancing. If None, the value will
            be read from global args.
    """

    def __init__(
        self,
        gate: MoeGate,
        experts: QuantizedMoeExpertsBase,
        non_fused_shared_experts: Optional[nn.Module] = None,
        layer_id: int = 0,
        moe_impl: Optional[MoEImplBase] = None,
        *,
        enable_dynamic_load_balance: Optional[bool] = None,
        prefill_memory_tolerance: Optional[float] = None,
        checkpoint_prefix: str | CheckpointPrefix,
    ):
        super().__init__()

        if moe_impl is None:
            moe_impl = get_moe_impl()

        self.gate = gate
        # Both DeepEP dispatchers consume int64 IDs and float32 weights.
        # Request that storage directly when both phases use DeepEP.
        if (
            type(gate).forward is MoeGate.forward
            and gate.n_fused_shared_experts == 0
            and isinstance(
                getattr(moe_impl, "prefill_token_dispatcher", None),
                MoENormalTokenDispatcher,
            )
            and isinstance(
                getattr(moe_impl, "decode_token_dispatcher", None),
                MoELowLatencyTokenDispatcher,
            )
        ):
            gate.output_dtypes = (torch.int64, torch.float32)
        self.experts = experts
        self.shared_experts = non_fused_shared_experts

        self.shared_experts_stream = None
        if self.shared_experts is not None and not is_muxi() and not is_hygon():
            # NOTE on hygon: Although Hygon supports multi-stream, we observed memory
            # leak on main memory in this case, and therefore we disable it.
            self.shared_experts_stream = _make_shared_experts_stream()

        self.moe_impl = moe_impl
        self.expert_mapping = None
        if self.moe_impl is not None and self.moe_impl.ep_size > 1:
            if (m := self.moe_impl.get_expert_mapping(layer_id)).tolist() != list(
                range(self.gate.n_experts)
            ):
                # Only do permutation on run time if the mapping is not identical
                self.expert_mapping = m

        self.checkpoint_prefix = CheckpointPrefix(checkpoint_prefix)
        self.layer_id = layer_id

        # The experts module's act-quantization contract: the act type the
        # experts compute with, the act quantization's semantic parameters,
        # and the preferred storage format of the act scales. The token
        # dispatchers read it when fusing this quantization into dispatch
        # communication. `QuantizedMoeExpertsBase` documents the contract.
        assert isinstance(
            experts, QuantizedMoeExpertsBase
        ), f"MoE experts must be a QuantizedMoeExpertsBase, got {type(experts)}"
        self.experts_act_type = experts.act_type
        self.experts_act_quant_kwargs = experts.act_quant_kwargs
        self.experts_act_scale_format = experts.act_scale_format

        from chitu.backend import Backend

        if self.layer_id is not None:
            Backend.register_moe_layer_experts(self.layer_id, self.experts)
        self.layer_id = layer_id

        if enable_dynamic_load_balance is None:
            enable_dynamic_load_balance = get_global_args().infer.moe_lb_trigger > 0
        self.enable_dynamic_load_balance = enable_dynamic_load_balance

        if prefill_memory_tolerance is None:
            prefill_memory_tolerance = (
                get_global_args().infer.moe.prefill_memory_tolerance
            )
        self.prefill_memory_tolerance = prefill_memory_tolerance

    def shared_experts_prequant_spec(self) -> Optional[dict]:
        """Recipe for the shared experts' merged gate_up input, or None.

        The post-attention norm feeds the router gate and token dispatcher in
        BF16, and the shared experts' gate_up GEMM in block FP8. Only the last
        consumer takes a pre-quantized activation. A non-merged gate/up pair
        would need the same activation for two linears with possibly different
        recipes, so it is not offered as a consumer.
        """
        shared = self.shared_experts
        if shared is None or not getattr(shared, "merge_gate_up", False):
            return None
        gate_up_proj = getattr(shared, "gate_up_proj", None)
        if gate_up_proj is None:
            return None
        return gate_up_proj.prequantized_activation_spec()

    def forward(
        self,
        x: torch.Tensor,
        inplace: bool = True,
        *,
        experts_impl: str = "auto",
        shared_experts_input: Optional[PreQuantizedBlockFp8Activation] = None,
    ) -> torch.Tensor:
        """
        Forward pass for the MoE block.

        Args:
            x (torch.Tensor): Input tensor.
            inplace (bool): If True, this function may touch `x`.
            shared_experts_input: The same activation as `x`, already
                block-FP8-quantized by the producing RMSNorm to
                `maybe_fused_norm_fp8_quant`. Used *only* for the
                shared experts; the gate and the token dispatcher keep reading
                the BF16 `x`.
        Returns:
            torch.Tensor: Output tensor after expert routing and computation.
        """
        assert (
            shared_experts_input is None or self.shared_experts is not None
        ), "shared_experts_input given but this block has no separate shared experts"
        shape = x.shape  # [TODO] unify decode hidden states shape
        hidden_size = x.shape[-1]
        x = x.view(-1, hidden_size)

        weights, indices = self.gate(x)
        rerouted_indices = None

        if self.enable_dynamic_load_balance:
            planner = get_moe_load_planner()
            if planner is not None:
                global_slot_idx = planner.route_expert_ids(self.layer_id, indices)
                rerouted_indices = global_slot_idx.to(
                    dtype=indices.dtype, device=indices.device
                ).contiguous()
        elif self.expert_mapping is not None:
            rerouted_indices = self.expert_mapping[indices].contiguous()
        else:
            rerouted_indices = None
        if rerouted_indices is None:
            rerouted_indices = indices

        # Hook for models that wrap the routed-expert path in a latent space
        # (Kimi-K3): compress the tokens before they are dispatched, so EP
        # communication carries routed_dim-wide tokens. Identity for everyone else.
        x_routed, routed_dim = self._routed_input(x, hidden_size)

        routed_x = IndexedBatchedRoutedActivation(
            x_routed,
            rerouted_indices,
            expected_n_tokens_per_expert=ceil_div(
                weights.numel(), self.experts.global_n_experts
            ),
            expert_ids_are_local=self.moe_impl.ep_size == 1,
        )

        shared_y = None
        x_in_use_simultenously = False
        need_token_dispatch = self.moe_impl.need_token_dispatch()
        dispatch_stream = None
        if need_token_dispatch:
            routed_x_old = routed_x
            routed_x, weights, dispatch_stream = (
                self.moe_impl.enter_moe_dispatch_streaming(
                    routed_x,
                    weights,
                    may_fuse_quant=self.experts_act_type,
                    may_fuse_quant_act_kwargs=self.experts_act_quant_kwargs,
                    may_fuse_quant_scale_format=self.experts_act_scale_format,
                    layer_id=self.layer_id,
                )
            )

        if self.shared_experts is not None:
            ctx = nullcontext()
            if self.shared_experts_stream is not None:
                self.shared_experts_stream.wait_stream(torch.cuda.current_stream())
                ctx = torch.cuda.stream(self.shared_experts_stream)
                x_in_use_simultenously = True
            with ctx:
                # `shared_experts_input` is `x` in FP8 with the scales
                # this projection would otherwise compute itself.
                shared_y = self.shared_experts(
                    x if shared_experts_input is None else shared_experts_input
                )

        if need_token_dispatch:
            if dispatch_stream is not None:
                torch.cuda.current_stream().wait_stream(dispatch_stream)
            x_in_use_simultenously = x_in_use_simultenously and (
                routed_x_old is routed_x
            )

        if need_token_dispatch and self.moe_impl.exit_moe_prefer_before_local_sum():
            if (
                self.moe_impl.task_type == TaskType.Prefill
                and self.prefill_memory_tolerance < self.moe_impl.ep_size
                and get_global_args().infer.prefill_chunk_size is not None
            ):
                logger.warning_once(
                    "`prefill_memory_tolerance` is not implemented when `exit_moe_prefer_before_local_sum` is True, ignoring."
                )

            y_before_local_sum = self.experts.forward_no_sum(
                routed_x, impl=experts_impl
            )
            y = self.moe_impl.exit_moe_before_local_sum(y_before_local_sum)

        else:
            if (
                self.moe_impl.task_type == TaskType.Prefill
                and self.moe_impl.ep_size > 1
                and self.prefill_memory_tolerance < self.moe_impl.ep_size
                and get_global_args().infer.prefill_chunk_size is not None
            ):
                # prefill_chunk_size is the GLOBAL budget; routed_x is already the
                # local (post-CP-split) token set, so bound the per-chunk memory by
                # the per-rank chunk = global // pcp_size to keep the tolerance guard
                # effective.
                _pcs = get_global_args().infer.prefill_chunk_size
                _per_rank_chunk = _pcs // max(get_global_args().infer.pcp_size, 1)
                max_n_tokens_x_topk_per_chunk = int(
                    _per_rank_chunk
                    * self.gate.topk
                    / self.moe_impl.ep_size
                    * self.prefill_memory_tolerance
                )
                try:
                    chunks = routed_x.get_chunks_no_larger_than(
                        weights,
                        max_n_tokens_x_topk_per_chunk,
                        self.experts.global_n_experts,
                        self.experts.experts_start_idx,
                        self.experts.experts_end_idx,
                    )
                except Exception as e:
                    logger.warning(
                        f"Unable to chunk {type(routed_x)}: {e}. Ignoring `prefill_memory_tolerance`."
                    )
                    chunks = [(routed_x, weights)]
            else:
                chunks = [(routed_x, weights)]

            y_list = []
            for routed_x_item, weights_item in chunks:
                y_item = self.experts(
                    routed_x_item,
                    weights_item,
                    inplace=inplace and not x_in_use_simultenously,
                    impl=experts_impl,
                )
                assert y_item.ndim == 2 and y_item.shape[-1] == routed_dim
                y_list.append(y_item)
            assert len(y_list) > 0
            if len(y_list) == 1:
                y = y_list[0]
            else:
                y = torch.cat([eval_lazy(y_item) for y_item in y_list], dim=0)

            if (
                shared_y is not None
                and self.moe_impl.tp_size > 1
                # Latent-MoE models: y is still in the latent space here, so the
                # shared-experts output (model hidden space) cannot be fused
                # into it; such models take the separate shared_y reduce below.
                and routed_dim == hidden_size
            ):
                # Note that shared experts are partitioned among TP groups instead of ETP groups,
                # so we need to reduce shared_y on tp group. If this group equals the group reduce
                # y on EP and/or ETP group, we can merge them together.
                if (
                    self.moe_impl.tp_group.rank_lists
                    == self.moe_impl.exit_moe_reduce_rank_lists()
                ):
                    if self.shared_experts_stream:
                        torch.cuda.current_stream().wait_stream(
                            self.shared_experts_stream
                        )
                    y += shared_y
                    shared_y = None

            y = self.moe_impl.exit_moe_after_local_sum(y)

        # Hook for latent-MoE models: project the experts' combined output back
        # to the model hidden space before it is merged with the shared experts.
        # Identity for everyone else.
        y = self._routed_output(y)

        if shared_y is not None:
            if self.shared_experts_stream is not None:
                torch.cuda.current_stream().wait_stream(self.shared_experts_stream)
            if self.moe_impl.tp_size > 1:
                shared_y = self.moe_impl.tp_group.all_reduce(shared_y)
            y += shared_y
        return eval_lazy(y).view(shape)

    def _routed_input(
        self, x: torch.Tensor, hidden_size: int
    ) -> tuple[torch.Tensor, int]:
        """Transform the tokens entering the routed-expert path.

        Returns the routed activation source and its last-dim size. The default
        is the identity; models that wrap the routed path in a latent space
        (Kimi-K3) override this to compress the tokens first, so dispatch
        carries the smaller latent width.
        """
        return x, hidden_size

    def _routed_output(self, y: torch.Tensor) -> torch.Tensor:
        """Transform the experts' combined output (after the MoE reduce).

        The default is the identity; latent-MoE models override this to map the
        combined output back to the model hidden space before it is added to
        the shared-experts output.
        """
        return y


def get_linear_layout_native_y(
    op_impl: str,
    checkpoint_prefix: str | CheckpointPrefix,
    weight_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
    act_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
):
    if op_impl == "muxi_custom_kernel":
        weight_type, act_type = get_quant_types_from_checkpoint_prefix(
            checkpoint_prefix
        )
        if weight_type is None:
            assert (
                len(weight_quant_kwargs.get((None, None), {})) == 0
                and len(act_quant_kwargs.get((None, None), {})) == 0
            ), "quant kwargs are not supported for muxi_custom_kernel"
            return LinearMuxiLayoutNativeY
        elif weight_type == "blockfp8":
            assert (
                len(weight_quant_kwargs.get(("blockfp8", act_type), {})) == 0
                and len(act_quant_kwargs.get(("blockfp8", act_type), {})) == 0
            ), "quant kwargs are not supported for muxi_custom_kernel"
            # Blockfp8LinearMuxiLayoutNativeY is not implemented. Fall back.
            return Blockfp8LinearMuxiLayoutContigY
        else:
            raise NotImplementedError(
                f'Quantization method {weight_type} is not implemented for "muxi_custom_kernel"'
            )

    else:
        return QuantizationRegistry.get_quantized_linear_class_from_global_args(
            weight_quant_kwargs=weight_quant_kwargs,
            act_quant_kwargs=act_quant_kwargs,
            checkpoint_prefix=checkpoint_prefix,
        )


def get_linear_layout_contig_y(
    op_impl: str,
    checkpoint_prefix: str | CheckpointPrefix,
    weight_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
    act_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
):
    if op_impl == "muxi_custom_kernel":
        weight_type, act_type = get_quant_types_from_checkpoint_prefix(
            checkpoint_prefix
        )
        if weight_type is None:
            assert (
                len(weight_quant_kwargs.get((None, None), {})) == 0
                and len(act_quant_kwargs.get((None, None), {})) == 0
            ), "quant kwargs are not supported for muxi_custom_kernel"
            return LinearMuxiLayoutContigY
        elif weight_type == "blockfp8":
            assert (
                len(weight_quant_kwargs.get(("blockfp8", act_type), {})) == 0
                and len(act_quant_kwargs.get(("blockfp8", act_type), {})) == 0
            ), "quant kwargs are not supported for muxi_custom_kernel"
            return Blockfp8LinearMuxiLayoutContigY
        else:
            raise NotImplementedError(
                f'Quantization method {weight_type} is not implemented for "muxi_custom_kernel"'
            )

    else:
        return QuantizationRegistry.get_quantized_linear_class_from_global_args(
            weight_quant_kwargs=weight_quant_kwargs,
            act_quant_kwargs=act_quant_kwargs,
            checkpoint_prefix=checkpoint_prefix,
        )
