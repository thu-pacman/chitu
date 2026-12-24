# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING, Any, Mapping, Optional

import torch
import torch.distributed as dist
from omegaconf import ListConfig

from chitu.optdep import bitsandbytes as bnb
from chitu.quant_kwargs import resolve_quant_defaults, WEIGHT_KWARGS
from chitu.quantization.registry import QuantizationRegistry
from chitu.quantization.base import QuantizedLinearBase
from chitu.quantization.utils import _match_rule_for_checkpoint_prefix

if TYPE_CHECKING:
    from chitu.distributed.comm_group import CommGroup


# Embedding layers also have 2D weights, but `llmint8` only quantizes linear layers.
_EMBEDDING_MODULE_NAMES = frozenset(
    {"embed", "embed_tokens", "embedding", "tok_embeddings", "word_embeddings", "wte"}
)


def _is_embedding_weight_key(key: str) -> bool:
    module_path, _, _ = key.rpartition(".")
    return module_path.rsplit(".", 1)[-1] in _EMBEDDING_MODULE_NAMES


def _prepare_weight(
    state_dict: dict[str, torch.Tensor], prefix: str, has_fp16_weights: bool
) -> None:
    weight = state_dict[prefix + "weight"]
    # bitsandbytes serializes the row-major layout as a scalar, not a shard.
    layout = state_dict.pop(prefix + "weight_format", None)
    if layout is not None and layout.item() != 0:
        raise ValueError(f"Expected row-major LLM.int8 weights for {prefix}weight")

    scale_key = prefix + "SCB"
    if weight.dtype == torch.int8:
        if has_fp16_weights:
            raise ValueError(f"Expected floating-point weights for {prefix}weight")
        if (
            scale_key not in state_dict
            or state_dict[scale_key].shape != weight.shape[:1]
        ):
            raise ValueError(f"Expected one {scale_key} scale per output channel")
    elif not weight.is_floating_point() or scale_key in state_dict:
        raise ValueError(f"Invalid LLM.int8 weight or scales for {prefix}weight")
    elif not has_fp16_weights:
        # Match Linear8bitLt.cuda(): CPU and CUDA round some values differently.
        device = weight.device
        if device.type == "cpu" and torch.cuda.is_available():
            device = torch.device("cuda")
        quantized, scales, _ = bnb.functional.int8_vectorwise_quant(
            weight.contiguous().to(device=device, dtype=torch.float16)
        )
        state_dict[prefix + "weight"] = quantized.to(weight.device)
        state_dict[scale_key] = scales.to(weight.device)


def prepare_llmint8_checkpoint(
    state_dict: dict[str, torch.Tensor], rules: list | ListConfig
) -> None:
    """Compute row absmax over the full input width before TP splits it."""
    if not any(rule.get("weight_type") == "llmint8" for rule in rules):
        return
    for key in list(state_dict):
        if key.rsplit(".", 1)[-1] != "weight" or state_dict[key].ndim != 2:
            continue
        if _is_embedding_weight_key(key):
            continue
        rule = _match_rule_for_checkpoint_prefix(key, rules)
        if rule is None or rule.get("weight_type") != "llmint8":
            continue
        kwargs = rule.get("weight_kwargs") or {}
        _prepare_weight(
            state_dict,
            key.removesuffix("weight"),
            kwargs.get(
                "has_fp16_weights", WEIGHT_KWARGS["llmint8"]["has_fp16_weights"]
            ),
        )


@QuantizationRegistry.register_linear("llmint8", "llmint8")
@resolve_quant_defaults(WEIGHT_KWARGS["llmint8"])
class LLMInt8Linear(QuantizedLinearBase):
    """
    8-bit linear layer implementation using bitsandbytes.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = True,
        *,
        weight_kwargs: Optional[Mapping[str, Any]] = None,
        act_kwargs: Optional[Mapping[str, Any]] = None,
    ):
        super().__init__(
            in_features,
            out_features,
            has_bias,
            weight_kwargs=weight_kwargs,
            act_kwargs=act_kwargs,
        )
        has_fp16_weights = self.weight_kwargs["has_fp16_weights"]
        threshold = self.weight_kwargs["threshold"]

        # Chitu replaces parameters when materializing meta modules. Keep the
        # scales in the state dict so they follow the weight across devices.
        self.weight = torch.nn.Parameter(
            torch.empty(
                out_features,
                in_features,
                dtype=torch.float16 if has_fp16_weights else torch.int8,
            ),
            requires_grad=False,
        )
        self.SCB = (
            None
            if has_fp16_weights
            else torch.nn.Parameter(
                torch.empty(out_features, dtype=torch.float32), requires_grad=False
            )
        )
        self.bias = (
            torch.nn.Parameter(
                torch.empty(out_features, dtype=torch.float16), requires_grad=False
            )
            if has_bias
            else None
        )
        self.state = bnb.MatmulLtState()
        self.state.has_fp16_weights = has_fp16_weights
        self.state.threshold = threshold
        self.state.use_pool = threshold > 0 and not has_fp16_weights
        self.state.is_training = False
        self._cached_weight_key = None

    def _weight_cache_key(self):
        return (
            self.weight.data_ptr(),
            self.weight._version,
            self.weight.dtype,
            self.weight.device,
        )

    def _sync_weight_cache(self):
        if not self.state.has_fp16_weights:
            return
        key = self._weight_cache_key()
        if self._cached_weight_key != key:
            self.state.reset_grads()
            self._cached_weight_key = key

    def _apply(self, fn, recurse=True):
        module = super()._apply(fn, recurse=recurse)
        module.state.reset_grads()
        module._cached_weight_key = None
        return module

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key = prefix + "weight"
        if key in state_dict:
            _prepare_weight(state_dict, prefix, self.state.has_fp16_weights)
            # Input-dimension shards are strided views of the full weight.
            state_dict[key] = state_dict[key].contiguous()
        self.state.reset_grads()
        self._cached_weight_key = None
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.state.has_fp16_weights:
            self.state.CB = self.weight
            self.state.SCB = self.SCB
        else:
            self._sync_weight_cache()
        bias = self.bias.to(torch.float16) if self.bias is not None else None
        return bnb.matmul(
            x.to(torch.float16).contiguous(), self.weight, bias=bias, state=self.state
        ).to(x.dtype)

    def _parallel_weight(self, group: "CommGroup", row_parallel: bool):
        if not self.state.has_fp16_weights:
            return self.weight, self.SCB
        self._sync_weight_cache()
        if self.state.CB is None:
            weight = self.weight.half()
            if row_parallel:
                # Include each row's global maximum when quantizing a shard.
                maxima = weight.abs().amax(dim=1, keepdim=True)
                dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=group.gpu_group)
                weight = torch.cat((weight, maxima), dim=1)
            quantized, self.state.SCB, _ = bnb.functional.int8_vectorwise_quant(weight)
            self.state.CB = quantized[:, : self.in_features].contiguous()
            self._cached_weight_key = self._weight_cache_key()
        return self.state.CB, self.state.SCB

    def forward_parallel(
        self,
        x: torch.Tensor,
        group: "CommGroup",
        *,
        row_parallel: bool,
        input_is_parallel: bool = False,
        has_bias: bool = False,
        dst: int = -1,
    ) -> torch.Tensor:
        """Reduce integer products before the single FP16 rounding step."""
        if not x.numel():
            return x.new_empty(*x.shape[:-1], self.out_features)

        width = self.in_features
        start = group.rank_in_group * width
        # All ranks need the same activation scales and outlier column order.
        inputs = x.half().reshape(-1, x.shape[-1]).contiguous()
        if input_is_parallel:
            gathered = inputs.new_empty(group.group_size, *inputs.shape)
            group.all_gather_into_tensor(gathered, inputs)
            inputs = gathered.transpose(0, 1).reshape(inputs.size(0), -1)
        activations, scales, outliers = bnb.functional.int8_vectorwise_quant(
            inputs, threshold=self.state.threshold
        )
        weight, weight_scales = self._parallel_weight(group, row_parallel)
        if row_parallel:
            activations = activations[:, start : start + width].contiguous()
        products = bnb.functional.int8_linear_matmul(activations, weight)
        if row_parallel:
            if dst == -1:
                dist.all_reduce(products, group=group.gpu_group)
            else:
                group.reduce(products, dst=dst)

        bias = self.bias.half() if self.bias is not None else None
        if row_parallel and has_bias:
            if bias is None:
                bias = inputs.new_empty(self.out_features)
            group.broadcast(bias, src=group.rank_list[0])
        output = bnb.functional.int8_mm_dequant(
            products, scales, weight_scales, bias=bias
        )
        if outliers is not None and outliers.numel():
            if row_parallel:
                # Reassemble only the outlier columns, in global input order.
                local = outliers - start
                columns = weight[:, local.clamp(0, width - 1)]
                columns.masked_fill_((local < 0) | (local >= width), 0)
                dist.all_reduce(columns, group=group.gpu_group)
            else:
                columns = weight[:, outliers].contiguous()
            correction = bnb.functional.int8_vectorwise_dequant(columns, weight_scales)
            correction = correction.half()
            if not row_parallel:
                # Changing the output width can select a different cuBLAS
                # reduction order. Pad only the correction GEMM to its TP1 shape.
                left = group.rank_in_group * self.out_features
                right = (group.group_size - 1) * self.out_features - left
                output = torch.nn.functional.pad(output, (left, right))
                correction = torch.nn.functional.pad(correction, (0, 0, left, right))
            output.addmm_(inputs[:, outliers].contiguous(), correction.t())
            if not row_parallel:
                output = output[:, left : left + self.out_features].contiguous()
        return output.view(*x.shape[:-1], self.out_features).to(x.dtype)
