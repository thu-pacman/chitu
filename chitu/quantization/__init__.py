# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from chitu.quantization.registry import (
    QuantizationRegistry,
    is_lossless_dtype_upcast,
)
from chitu.quantization.base import (
    QuantizedLinearBase,
    QuantizedMoeExpertsBase,
    QuantizedMoeExpertsUnmerged,
    QuantizedMoeExpertsMerged,
    QuantizedAbsorbGemmBase,
)
from chitu.quantization.utils import (
    QuantTypes,
    get_quant_types_from_checkpoint_prefix,
    get_backend_from_checkpoint_prefix,
    get_weight_quant_kwargs_from_checkpoint_prefix,
    get_act_quant_kwargs_from_checkpoint_prefix,
    get_layer_id_from_checkpoint_prefix,
    get_on_load_source_weight_type_from_checkpoint_prefix,
)
from chitu.checkpoint_prefix import CheckpointPrefix
from chitu.quantization.normal import (
    NormalLinear,
    NormalMoeExpertsUnmerged,
    NormalMoeExpertsMerged,
    NormLinearCPUInfer,
    NormalMoeExpertsCPUInfer,
)
from chitu.quantization.llmint8 import LLMInt8Linear
from chitu.quantization.autoawq import AutoAWQLinear
from chitu.quantization.gptqmodel import GPTQLinear
from chitu.quantization.blockint4 import (
    TritonBlockInt4MoeExpertsUnmerged,
    TritonBlockInt4MoeExpertsMerged,
    MarlinBlockInt4MoeExpertsUnmerged,
    MarlinBlockInt4MoeExpertsMerged,
    AiterBlockInt4MoeExpertsMerged,
)
from chitu.quantization.w8a8_per_token_per_channel_dyn import (
    W8A8PerTokenPerChannelDynLinear,
    AscendW8A8PerTokenPerChannelDynLinear,
    AscendW8A8PerTokenPerChannelDynMoeExperts,
    TritonW8A8PerTokenPerChannelDynMoeExpertsMerged,
    HygonAiterW8A8PerTokenPerChannelDynMoeExpertsMerged,
    HygonLightopW8A8PerTokenPerChannelDynMoeExpertsMerged,
    HygonDeepGemmW8A8PerTokenPerChannelDynMoeExpertsMerged,
)
from chitu.quantization.simple_w8a8_muxi import W8A8MuxiLinear
from chitu.quantization.w4a8_per_token_per_channel_asymm import (
    W4A8PerTokenPerChannelAsymmLinear,
)
from chitu.quantization.w4a8_per_token_per_group_asymm import (
    W4A8PerTokenPerGroupAsymmLinear,
)
from chitu.quantization.w4_g128_symm_a8_symm import (
    HygonW4G128SymmA8Linear,
)
from chitu.quantization.ascend_w8a8 import AscendW8A8Linear
from chitu.quantization.mixq import MixQLinear
from chitu.quantization.fp8_per_channel import (
    Fp8PerChannelLinear,
    Fp8PerChannelMoeExpertsMerged,
)
from chitu.quantization.blockfp8 import (
    Blockfp8Linear,
    Blockfp8LinearWeightOnly,
    Blockfp8MoeExpertsUnmerged,
    Blockfp8MoeExpertsUnmergedWeightOnly,
    Blockfp8MoeExpertsMerged,
    Blockfp8MoeExpertsMergedWeightOnly,
)
from chitu.quantization.blockfp4 import (
    Blockfp4LinearPackKStride64,
    Blockfp4LinearPackKStride64WeightOnly,
    Blockfp4LinearPackNPUNative,
    Blockfp4MoeExpertsPackKStride64,
    Blockfp4MoeExpertsPackKStride64WeightOnly,
    Blockfp4MoeExpertsUnmergedPackNPUNative,
    Blockfp4MoeExpertsMergedPackNPUNative,
)
from chitu.quantization.mxfp4 import MXFP4LinearBase, MXFP4MoeExpertsBase
from chitu.quantization.mxfp4_gcu import Mxfp4MoeExpertsUnmergedGCU
from chitu.quantization.q4km import MoeExpertsDeepSeekV3CPUInfer
from chitu.quantization.hygon_utils import InXOutLinear
from chitu.quantization.hygon_w4a8 import HygonW4A8MoeExpertsMerged
