# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Mapping, Optional

import torch

from chitu.quant_kwargs import resolve_quant_defaults, WEIGHT_KWARGS
from chitu.quantization.registry import QuantizationRegistry
from chitu.quantization.base import QuantizedLinearBase


from chitu.optdep import bitsandbytes as bnb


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

        bnb_module = bnb.nn.Linear8bitLt(
            in_features,
            out_features,
            bias=has_bias,
            has_fp16_weights=has_fp16_weights,
            threshold=threshold,
        )
        for name, buffer in bnb_module.named_buffers():
            self.register_buffer(name, buffer)
        for name, param in bnb_module.named_parameters():
            self.register_parameter(name, param)

        self.state = bnb_module.state
        self.init_8bit_state = bnb_module.init_8bit_state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.float16:
            x = x.to(torch.float16)

        self.state.is_training = False
        if self.weight.CB is not None:
            self.init_8bit_state()

        # weights are cast automatically as Int8Params, but the bias has to be cast manually
        if self.bias is not None and self.bias.dtype != x.dtype:
            self.bias.data = self.bias.data.to(x.dtype)

        out = bnb.matmul(x, self.weight, bias=self.bias, state=self.state)  # type: ignore

        if not self.state.has_fp16_weights and self.state.CB is not None:
            self.weight.data = self.state.CB

        return out  # type: ignore
