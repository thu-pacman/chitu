# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""Selection semantics of the `(weight_type, act_type)` registry key.

Two groups of tests:

1. Chain-semantics tests with synthetic implementations, registered under a dedicated
   `backend_type` so they never interfere with the real registrations. These pin the
   fallback-chain behavior: the order the act types are tried, priority among the
   implementations of one act type, the no-fallback rule for legacy type names, and
   the error cases.

2. A resolution test over every in-repo model config (GPU machines only): composing
   each model and resolving the linear / MoE experts classes for every quant rule
   must either select a class or fail with the "no available implementation" error -
   never with an unknown-name or malformed-rule error.
"""

import glob
import os

import pytest
import torch
from omegaconf import OmegaConf

import chitu
import chitu.schemas  # noqa: F401 -- register the Hydra config schema
from hydra import compose, initialize_config_dir

from chitu.device_type import is_blackwell, is_nvidia
from chitu.global_vars import (
    set_backend_variables,
    set_global_args,
    set_quant_variables,
)
from chitu.optdep import deep_gemm, flashinfer, triton
from chitu.quantization.base import QuantizedLinearBase
from chitu.quantization.blockfp8 import has_marlin
from chitu.quantization.registry import QuantizationRegistry

# A backend reserved for these tests; nothing else registers under it, so the
# synthetic implementations below are the only candidates.
_TEST_BACKEND = "registry_selection_test"


def _register_linear(weight_type, act_type, name, priority=0, when=lambda _: True):
    impl = type(name, (QuantizedLinearBase,), {})
    QuantizationRegistry.register_linear(
        weight_type,
        act_type,
        impl,
        backend_type=_TEST_BACKEND,
        when=when,
        priority=priority,
    )
    return impl


def _select_linear(weight_type, act_type, quant_kwargs={}):
    return QuantizationRegistry._get_quantized_class(
        "linear",
        weight_type,
        act_type,
        quant_kwargs=quant_kwargs,
        backend_type=_TEST_BACKEND,
    )


class TestActTypeFallbackChain:
    @pytest.fixture(autouse=True)
    def _drop_test_backend_registrations(self):
        # The registry is global class state; drop everything this test class
        # registered so tests cannot see each other's synthetic implementations.
        yield
        QuantizationRegistry._linear_registry.pop(_TEST_BACKEND, None)

    def test_mxfp4_chain_walks_int8_before_fp8(self):
        # The mxfp4 chain is mxfp4 -> int8_per_token -> blockfp8 -> none: when the
        # requested fp4 act type has no implementation, an int8-act one is preferred
        # over an fp8-act one.
        fp8_act = _register_linear("mxfp4", "blockfp8", "_SyntheticMxfp4Fp8Act")
        int8_act = _register_linear("mxfp4", "int8_per_token", "_SyntheticMxfp4Int8Act")
        no_act = _register_linear("mxfp4", None, "_SyntheticMxfp4NoAct")

        assert issubclass(_select_linear("mxfp4", "mxfp4"), int8_act)
        assert issubclass(_select_linear("mxfp4", "int8_per_token"), int8_act)
        assert issubclass(_select_linear("mxfp4", "blockfp8"), fp8_act)
        assert issubclass(_select_linear("mxfp4", None), no_act)

    def test_blockfp8_chain_falls_back_to_no_act(self):
        # The weight-only shape of the blockfp8 chain: when no blockfp8-act
        # implementation is available, a no-act implementation serves the request.
        no_act = _register_linear("blockfp8", None, "_SyntheticBlockfp8NoAct")
        assert issubclass(_select_linear("blockfp8", "blockfp8"), no_act)

    def test_priority_ranks_implementations_of_the_same_act_type(self):
        # Priority only ranks implementations registered for the same act type; the
        # fallback to another act type happens only when the requested one has no
        # available implementation at all.
        _register_linear("mxfp4", None, "_SyntheticLowPriority", priority=0)
        high = _register_linear("mxfp4", None, "_SyntheticHighPriority", priority=1)
        assert issubclass(_select_linear("mxfp4", None), high)

    def test_fallback_never_selects_a_more_aggressive_act_type(self):
        # The fallback only moves toward less aggressively quantizing act types:
        # requesting `none` never selects an act-quantized implementation, even if
        # only that one has implementations.
        _register_linear("mxfp4", "mxfp4", "_SyntheticCeilingFp4Act")
        with pytest.raises(ValueError, match="No available implementation"):
            _select_linear("mxfp4", None)

    def test_legacy_type_names_have_no_fallback(self):
        # Weight types without a chain entry must be served exactly: the requested
        # act type is the only one tried.
        exact = _register_linear("legacy_test_w", "legacy_test_w", "_SyntheticLegacy")
        assert issubclass(_select_linear("legacy_test_w", "legacy_test_w"), exact)
        with pytest.raises(ValueError, match="No available implementation"):
            _select_linear("legacy_test_w", "blockfp8")

    def test_unquantized_weight_takes_no_act_type(self):
        normal = _register_linear(None, None, "_SyntheticNormal")
        assert _select_linear(None, None) is normal
        with pytest.raises(ValueError, match="weight_type is null"):
            _select_linear(None, "blockfp8")

    def test_unknown_weight_type_and_unknown_act_type_errors(self):
        # A registration from an earlier test may have been dropped by the fixture,
        # so make sure the test backend exists before probing the error cases.
        _register_linear("blockfp8", None, "_SyntheticForErrorProbes")
        with pytest.raises(ValueError, match="Unknown weight_type"):
            _select_linear("no_such_weight_type", "blockfp8")
        with pytest.raises(ValueError, match="not in the fallback chain"):
            _select_linear("blockfp8", "mxfp4")

    def test_kwargs_apply_to_the_requested_pair_even_after_fallback(self):
        # The user quant_kwargs are keyed by the *requested* (weight_type, act_type)
        # pair and injected into whatever implementation the chain walk selects, so
        # a fallback implementation still receives the rule's kwargs.
        received = {}

        class _SyntheticKwargs(QuantizedLinearBase):
            def __init__(self, *args, marker=None, **kwargs):
                received["marker"] = marker

        QuantizationRegistry.register_linear(
            "mxfp4",
            None,
            _SyntheticKwargs,
            backend_type=_TEST_BACKEND,
        )
        selected = _select_linear(
            "mxfp4",
            "mxfp4",
            quant_kwargs={("mxfp4", "mxfp4"): {"marker": "injected"}},
        )
        assert selected is not _SyntheticKwargs  # wrapped to inject the kwargs
        selected(2, 2, False)
        assert received["marker"] == "injected"


class TestBlockfp8ActTypeSelection:
    """The blockfp8 hard/weight-only split across `infer.raise_lower_bit_float_to`."""

    @staticmethod
    def _set_raise(raise_to: str):
        set_global_args(
            OmegaConf.create(
                {
                    "infer": {
                        "raise_lower_bit_float_to": raise_to,
                        "op_impl": "auto",
                    },
                    "models": {
                        "name": "Test-Model",
                        "weight_act_quant": {
                            "rules": [
                                {
                                    "regex": "layers\\.",
                                    "weight_type": "blockfp8",
                                    "act_type": "blockfp8",
                                }
                            ]
                        },
                        "backend_config": {"rules": []},
                    },
                    "skip_preprocess": False,
                }
            ),
            need_ensure=False,
            need_preprocess=False,
        )

    def test_weight_only_mode_selects_a_no_act_implementation(self):
        from chitu.quantization.blockfp8 import Blockfp8LinearWeightOnly

        self._set_raise("bfloat16")
        selected = QuantizationRegistry.get_quantized_linear_class_from_global_args(
            checkpoint_prefix="layers.0.self_attn.q_proj"
        )
        assert issubclass(selected, Blockfp8LinearWeightOnly)
        assert selected.act_type is None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_hard_mode_selects_a_blockfp8_act_implementation(self):
        from chitu.quantization.blockfp8 import Blockfp8Linear, Blockfp8LinearWeightOnly

        self._set_raise("float8_e4m3fn")
        selected = QuantizationRegistry.get_quantized_linear_class_from_global_args(
            checkpoint_prefix="layers.0.self_attn.q_proj"
        )
        assert issubclass(selected, Blockfp8Linear)
        assert not issubclass(selected, Blockfp8LinearWeightOnly)
        assert selected.act_type == "blockfp8"


class TestFp8PerChannelRequiresFp8Instructions:
    """The fp8_per_channel classes compute on FP8-quantized activations.

    The GEMMs run `torch._scaled_mm` / the triton fused-experts FP8 path, and no
    weight-only FP8 runtime exists for this weight format (the on-load conversion
    rejects it with the same condition), so with FP8 instructions disallowed the
    chain finds no implementation and the registry reports the error.
    """

    @staticmethod
    def _set_raise(raise_to: str):
        set_global_args(
            OmegaConf.create(
                {
                    "infer": {
                        "raise_lower_bit_float_to": raise_to,
                        "op_impl": "auto",
                    },
                    "models": {
                        "name": "Test-Model",
                        "weight_act_quant": {
                            "rules": [
                                {
                                    "regex": "layers\\.",
                                    "weight_type": "fp8_per_channel",
                                    "act_type": "fp8_per_token",
                                }
                            ]
                        },
                        "backend_config": {"rules": []},
                    },
                    "skip_preprocess": False,
                }
            ),
            need_ensure=False,
            need_preprocess=False,
        )

    def test_bfloat16_raise_reports_no_implementation(self):
        self._set_raise("bfloat16")
        with pytest.raises(ValueError, match="No available implementation"):
            QuantizationRegistry.get_quantized_linear_class_from_global_args(
                checkpoint_prefix="layers.0.self_attn.q_proj"
            )

    @pytest.mark.skipif(not triton, reason="the classes require triton")
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_fp8_allowed_selects_the_fp8_per_token_classes(self):
        from chitu.quantization.fp8_per_channel import (
            Fp8PerChannelLinear,
            Fp8PerChannelMoeExpertsMerged,
        )

        self._set_raise("float8_e4m3fn")
        assert issubclass(
            QuantizationRegistry.get_quantized_linear_class_from_global_args(
                checkpoint_prefix="layers.0.self_attn.q_proj"
            ),
            Fp8PerChannelLinear,
        )
        assert issubclass(
            QuantizationRegistry.get_quantized_moe_experts_class_from_global_args(
                checkpoint_prefix="layers.0.mlp.experts",
                merge_gate_up=True,
            ),
            Fp8PerChannelMoeExpertsMerged,
        )


class TestHwInstructionsAllowed:
    """The `infer.raise_lower_bit_float_to` helpers behind the class guards."""

    @staticmethod
    def _set_raise(raise_to):
        set_global_args(
            OmegaConf.create(
                {
                    "infer": {"raise_lower_bit_float_to": raise_to},
                    "models": {
                        "name": "Test-Model",
                        "weight_act_quant": {"rules": []},
                        "backend_config": {"rules": []},
                    },
                    "skip_preprocess": False,
                }
            ),
            need_ensure=False,
            need_preprocess=False,
        )

    @pytest.mark.parametrize(
        "raise_to,fp8_allowed,fp4_allowed",
        [
            (None, True, True),
            ("float8_e4m3fn", True, False),
            ("bfloat16", False, False),
            ("float16", False, False),
            ("float32", False, False),
        ],
    )
    def test_truth_table(self, raise_to, fp8_allowed, fp4_allowed):
        from chitu.utils import fp4_hw_instructions_allowed, fp8_hw_instructions_allowed

        self._set_raise(raise_to)
        assert fp8_hw_instructions_allowed() == fp8_allowed
        assert fp4_hw_instructions_allowed() == fp4_allowed


class TestWeightOnlySelectionOnFp8CapablePlatform:
    """Weight-only (no-act-quant) implementations stay selectable with FP8 allowed.

    The chain walk prefers the FP8-compute selections whenever their kernels are
    available, so the weight-only implementations only serve requests that
    explicitly ask for them (or fall through) - they must not be disabled by
    `infer.raise_lower_bit_float_to`.
    """

    @staticmethod
    def _set_rules(rules):
        set_global_args(
            OmegaConf.create(
                {
                    "infer": {
                        "raise_lower_bit_float_to": "float8_e4m3fn",
                        "op_impl": "auto",
                    },
                    "models": {
                        "name": "Test-Model",
                        "weight_act_quant": {"rules": rules},
                        "backend_config": {"rules": []},
                    },
                    "skip_preprocess": False,
                }
            ),
            need_ensure=False,
            need_preprocess=False,
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_blockfp8_weight_only_rule_selects_the_weight_only_class(self):
        from chitu.quantization.blockfp8 import Blockfp8LinearWeightOnly

        self._set_rules(
            [
                {
                    "regex": "layers\\.",
                    "weight_type": "blockfp8",
                    "act_type": None,
                }
            ]
        )
        selected = QuantizationRegistry.get_quantized_linear_class_from_global_args(
            checkpoint_prefix="layers.0.self_attn.q_proj"
        )
        assert issubclass(selected, Blockfp8LinearWeightOnly)
        assert selected.act_type is None

    @pytest.mark.skipif(
        not is_nvidia(), reason="pins the NVIDIA-platform weight-only class"
    )
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_blockfp4_weight_only_rule_selects_the_weight_only_class(self):
        from chitu.quantization.blockfp4 import Blockfp4LinearPackKStride64WeightOnly

        self._set_rules(
            [
                {
                    "regex": "layers\\.",
                    "weight_type": "blockfp4",
                    "act_type": None,
                }
            ]
        )
        selected = QuantizationRegistry.get_quantized_linear_class_from_global_args(
            checkpoint_prefix="layers.0.self_attn.q_proj"
        )
        assert issubclass(selected, Blockfp4LinearPackKStride64WeightOnly)

    @pytest.mark.parametrize(
        "raise_to,expected_dtype",
        [
            ("float8_e4m3fn", torch.float8_e4m3fn),
            ("bfloat16", torch.uint8),
        ],
    )
    def test_blockfp8_weight_storage_follows_the_platform(
        self, raise_to, expected_dtype
    ):
        # The payload storage is a platform compatibility concern: it follows
        # what the platform can hold, not the selected implementation.
        from chitu.quantization.blockfp8 import Blockfp8LinearWeightOnly

        self._set_rules([])
        set_global_args(
            OmegaConf.create(
                {
                    "infer": {"raise_lower_bit_float_to": raise_to},
                    "models": {
                        "name": "Test-Model",
                        "weight_act_quant": {"rules": []},
                        "backend_config": {"rules": []},
                    },
                    "skip_preprocess": False,
                }
            ),
            need_ensure=False,
            need_preprocess=False,
        )
        module = Blockfp8LinearWeightOnly(64, 32)
        assert module.weight.dtype == expected_dtype


@pytest.mark.skipif(not is_nvidia(), reason="pins the NVIDIA-platform blockfp4 classes")
class TestBlockfp4ActTypeSelection:
    """The blockfp4 hard/weight-only split across `infer.raise_lower_bit_float_to`.

    The classes this pins are registered for NVIDIA platforms; other platforms
    resolve the same rules to their own implementations (e.g. Ascend to the NPU
    class).
    """

    @staticmethod
    def _set_raise(raise_to: str):
        set_global_args(
            OmegaConf.create(
                {
                    "infer": {
                        "raise_lower_bit_float_to": raise_to,
                        "op_impl": "auto",
                    },
                    "models": {
                        "name": "Test-Model",
                        "weight_act_quant": {
                            "rules": [
                                {
                                    "regex": "layers\\.",
                                    "weight_type": "blockfp4",
                                    "act_type": "blockfp4",
                                }
                            ]
                        },
                        "backend_config": {"rules": []},
                    },
                    "skip_preprocess": False,
                }
            ),
            need_ensure=False,
            need_preprocess=False,
        )

    def test_weight_only_mode_selects_a_no_act_implementation(self):
        from chitu.quantization.blockfp4 import Blockfp4LinearPackKStride64WeightOnly

        self._set_raise("bfloat16")
        selected = QuantizationRegistry.get_quantized_linear_class_from_global_args(
            checkpoint_prefix="layers.0.self_attn.q_proj"
        )
        assert issubclass(selected, Blockfp4LinearPackKStride64WeightOnly)
        assert selected.act_type is None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_hard_mode_selects_a_blockfp8_act_implementation(self):
        from chitu.quantization.blockfp4 import (
            Blockfp4LinearPackKStride64,
            Blockfp4LinearPackKStride64WeightOnly,
        )

        self._set_raise("float8_e4m3fn")
        selected = QuantizationRegistry.get_quantized_linear_class_from_global_args(
            checkpoint_prefix="layers.0.self_attn.q_proj"
        )
        assert issubclass(selected, Blockfp4LinearPackKStride64)
        assert not issubclass(selected, Blockfp4LinearPackKStride64WeightOnly)
        assert selected.act_type == "blockfp8"

    @pytest.mark.skipif(
        is_blackwell(), reason="FP4 hardware takes the (blockfp4, blockfp4) selection"
    )
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_no_raise_selects_the_same_class_as_fp8_without_fp4_hardware(self):
        # `raise_lower_bit_float_to=None` only adds the FP4-hardware classes; on
        # hardware without them the selection matches the FP8 value.
        from chitu.quantization.blockfp4 import Blockfp4LinearPackKStride64

        self._set_raise(None)
        selected = QuantizationRegistry.get_quantized_linear_class_from_global_args(
            checkpoint_prefix="layers.0.self_attn.q_proj"
        )
        assert issubclass(selected, Blockfp4LinearPackKStride64)
        assert selected.act_type == "blockfp8"


class TestBlockfp4Fp4HardwareRequiresNoRaise:
    """FP4 hardware instructions are only allowed with `raise_lower_bit_float_to=None`.

    The Blackwell guard is patched in so the test does not need Blackwell hardware;
    only the (pure Python) selection runs.
    """

    @staticmethod
    def _set_raise(raise_to):
        set_global_args(
            OmegaConf.create(
                {
                    "infer": {
                        "raise_lower_bit_float_to": raise_to,
                        "op_impl": "auto",
                    },
                    "models": {
                        "name": "Test-Model",
                        "weight_act_quant": {
                            "rules": [
                                {
                                    "regex": "layers\\.",
                                    "weight_type": "blockfp4",
                                    "act_type": "blockfp4",
                                }
                            ]
                        },
                        "backend_config": {"rules": []},
                    },
                    "skip_preprocess": False,
                }
            ),
            need_ensure=False,
            need_preprocess=False,
        )

    def _selected(self):
        return QuantizationRegistry.get_quantized_linear_class_from_global_args(
            checkpoint_prefix="layers.0.self_attn.q_proj"
        )

    @pytest.fixture(autouse=True)
    def _patch_blackwell(self, monkeypatch):
        monkeypatch.setattr("chitu.quantization.blockfp4.is_blackwell", lambda: True)

    def test_no_raise_selects_the_fp4_act_implementation(self):
        from chitu.quantization.blockfp4 import Blockfp4LinearPackKStride1

        self._set_raise(None)
        selected = self._selected()
        assert issubclass(selected, Blockfp4LinearPackKStride1)
        assert selected.act_type == "blockfp4"

    @pytest.mark.skipif(
        not is_nvidia(), reason="pins the NVIDIA-platform fallback classes"
    )
    def test_fp8_raise_falls_back_past_the_fp4_act_implementation(self):
        # FP4 hardware instructions are narrower than FP8, so the FP8 value forbids
        # them: the chain falls back to the blockfp8 act type.
        from chitu.quantization.blockfp4 import (
            Blockfp4LinearPackKStride64,
            Blockfp4LinearPackKStride1,
        )

        self._set_raise("float8_e4m3fn")
        selected = self._selected()
        assert issubclass(selected, Blockfp4LinearPackKStride64)
        assert not issubclass(selected, Blockfp4LinearPackKStride1)
        assert selected.act_type == "blockfp8"

    @pytest.mark.skipif(
        not is_nvidia(), reason="pins the NVIDIA-platform weight-only class"
    )
    def test_bfloat16_raise_selects_the_weight_only_implementation(self):
        from chitu.quantization.blockfp4 import Blockfp4LinearPackKStride64WeightOnly

        self._set_raise("bfloat16")
        assert issubclass(self._selected(), Blockfp4LinearPackKStride64WeightOnly)


class TestMxfp4ActTypeSelection:
    """The mxfp4 chain resolutions on Hopper-like platforms.

    The pinned selections need the kernels the expectations name (deep_gemm,
    flashinfer, marlin); platforms without them resolve the same rules to other
    implementations and skip these tests.
    """

    @staticmethod
    def _set_raise(raise_to: str):
        set_global_args(
            OmegaConf.create(
                {
                    "infer": {
                        "raise_lower_bit_float_to": raise_to,
                        "op_impl": "auto",
                    },
                    "models": {
                        "name": "Test-Model",
                        "weight_act_quant": {
                            "rules": [
                                {
                                    "regex": "layers\\.",
                                    "weight_type": "mxfp4",
                                    "act_type": "mxfp4",
                                }
                            ]
                        },
                        "backend_config": {"rules": []},
                    },
                    "skip_preprocess": False,
                }
            ),
            need_ensure=False,
            need_preprocess=False,
        )

    @pytest.mark.skipif(
        not (is_nvidia() and bool(deep_gemm) and bool(flashinfer)),
        reason="pins the deep_gemm W4A8 linear and flashinfer MoE selections",
    )
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_fp8_allowed_selects_w4a8_linear_and_w4a16_moe(self):
        # Hopper: the linear falls through the (empty) FP4 and int8 selections to
        # the deep_gemm W4A8 one; the MoE has no W4A8 implementation and falls to
        # the flashinfer W4A16 one.
        from chitu.quantization.mxfp4 import (
            MXFP4LinearPackNStride8,
            MXFP4MoeExpertsFlashinfer,
        )

        self._set_raise("float8_e4m3fn")
        selected = QuantizationRegistry.get_quantized_linear_class_from_global_args(
            checkpoint_prefix="layers.0.self_attn.q_proj"
        )
        assert issubclass(selected, MXFP4LinearPackNStride8)
        assert selected.act_type == "blockfp8"

        moe = QuantizationRegistry.get_quantized_moe_experts_class_from_global_args(
            merge_gate_up=True, checkpoint_prefix="layers.0.mlp.experts"
        )
        assert issubclass(moe, MXFP4MoeExpertsFlashinfer)
        assert moe.act_type is None

    @pytest.mark.skipif(
        not (has_marlin and bool(flashinfer)),
        reason="pins the marlin weight-only linear and flashinfer MoE selections",
    )
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_bfloat16_raise_selects_weight_only_linear(self):
        # Without FP8 instructions the W4A8 linear is unavailable; the marlin
        # W4A16 one serves the request. The flashinfer MoE needs no low-bit
        # instructions and is unchanged.
        from chitu.quantization.mxfp4 import (
            MXFP4LinearMarlin,
            MXFP4MoeExpertsFlashinfer,
        )

        self._set_raise("bfloat16")
        selected = QuantizationRegistry.get_quantized_linear_class_from_global_args(
            checkpoint_prefix="layers.0.self_attn.q_proj"
        )
        assert issubclass(selected, MXFP4LinearMarlin)
        assert selected.act_type is None

        moe = QuantizationRegistry.get_quantized_moe_experts_class_from_global_args(
            merge_gate_up=True, checkpoint_prefix="layers.0.mlp.experts"
        )
        assert issubclass(moe, MXFP4MoeExpertsFlashinfer)


class TestMxfp4MoeExpertsImplRouting:
    """The mxfp4 MoE classes resolve `impl="auto"` to their own kernel.

    The MoE block threads `experts_impl="auto"` through every call, so the
    classes cannot rely on parameter defaults or on the fused-experts op's
    availability-ordered auto (which would e.g. run the triton W4A16 kernel for
    the flashinfer class).
    """

    @pytest.mark.parametrize(
        "cls,kernel",
        [
            ("MXFP4MoeExpertsFlashinfer", "flashinfer"),
            ("MXFP4MoeExpertsPackKStride", "triton"),
            ("MXFP4MoeExpertsBlackwell", "blackwell"),
            ("MXFP4MoeExpertsMetax", "metax"),
        ],
    )
    def test_auto_resolves_to_the_class_kernel(self, monkeypatch, cls, kernel):
        import chitu.quantization.mxfp4 as mxfp4_mod
        from chitu.moe.batched_routed_activation import IndexedBatchedRoutedActivation

        recorded = {}

        def fake_sum_op(hidden_states, w1, w2, topk_weights, *, impl, **kwargs):
            recorded["impl"] = impl
            return torch.zeros(1)

        monkeypatch.setattr(mxfp4_mod, "fused_experts_sum_mxfp4_indexed", fake_sum_op)

        experts_cls = getattr(mxfp4_mod, cls)
        with torch.device("meta"):
            module = experts_cls(
                dim=64,
                moe_inter_dim=32,
                global_n_experts=4,
                experts_start_idx=0,
                experts_end_idx=4,
                n_activated_experts=2,
                checkpoint_prefix="experts",
            )
        routed_x = IndexedBatchedRoutedActivation(
            activation=torch.zeros(2, 64, dtype=torch.bfloat16, device="meta"),
            token_to_expert_indices=torch.zeros(2, 2, dtype=torch.int64),
            expected_n_tokens_per_expert=1,
            expert_ids_are_local=False,
        )
        module(routed_x, torch.ones(2, 2))
        assert recorded["impl"] == kernel


def _compose_all_models():
    config_dir = os.path.join(os.path.dirname(chitu.__file__), "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        for model_file in sorted(
            glob.glob(os.path.join(config_dir, "models", "*.yaml"))
        ):
            name = os.path.basename(model_file)[:-5]
            if name == "none":
                continue
            cfg = compose(config_name="serve_config", overrides=[f"models={name}"])
            set_quant_variables(cfg)
            set_backend_variables(cfg)
            yield name, cfg


class TestRegisteredActTypeAttribute:
    """Every registered implementation carries its registration's act type.

    `ParallelMoeBlock` reads `.act_type` from the experts module to decide
    whether the token dispatchers may fuse the activation quantization into the
    communication, so the attribute must match the registration pair on every
    registered class.
    """

    def test_every_registered_class_carries_its_act_type(self):
        for class_type in (
            "linear",
            "moe_experts_unmerged",
            "moe_experts_merged",
            "absorb_gemm",
            "mlp",
        ):
            registry = QuantizationRegistry._get_module_registry(class_type)
            for backend_impls in registry.values():
                for (weight_type, act_type), impls in backend_impls.items():
                    for impl, _, _ in impls:
                        assert impl.act_type == act_type, (class_type, impl)

    def test_conflicting_act_type_registrations_are_rejected(self):
        impl = _register_linear("legacy_test_w", "act_a", "_SyntheticActA")

        with pytest.raises(ValueError, match="conflicting act"):
            QuantizationRegistry.register_linear(
                "legacy_test_w", "act_b", impl, backend_type=_TEST_BACKEND
            )
        # The class keeps the act type of its first registration.
        assert impl.act_type == "act_a"


class TestRecordedQuantization:
    """The selected module reports the quantization it was constructed with.

    Every registry-selected quantized module carries the triple
    (weight_type, act_type, quant_kwargs) it runs with - the rule's requested
    weight type, the act type the fallback chain selected, and the effective
    rule/model kwargs. `ParallelMoeBlock` reads them to decide whether the token
    dispatchers may fuse the activation quantization into the communication.
    """

    @staticmethod
    def _set_rules(rules):
        set_global_args(
            OmegaConf.create(
                {
                    "infer": {
                        "op_impl": "auto",
                        "raise_lower_bit_float_to": "float8_e4m3fn",
                    },
                    "models": {
                        "name": "Test-Model",
                        "weight_act_quant": {"rules": rules},
                        "backend_config": {"rules": []},
                    },
                    "skip_preprocess": False,
                }
            ),
            need_ensure=False,
            need_preprocess=False,
        )

    @staticmethod
    def _build_experts():
        cls = QuantizationRegistry.get_quantized_moe_experts_class_from_global_args(
            merge_gate_up=True, checkpoint_prefix="layers.0.mlp.experts"
        )
        return cls(
            dim=64,
            moe_inter_dim=32,
            global_n_experts=1,
            experts_start_idx=0,
            experts_end_idx=1,
            n_activated_experts=1,
            checkpoint_prefix="experts",
        )

    def test_module_reports_its_rule_kwargs(self):
        self._set_rules(
            [
                {
                    "regex": "layers\\.",
                    "weight_type": "blockfp8",
                    "act_type": "blockfp8",
                    "kwargs": {"round_scale_to_pow2": True},
                }
            ]
        )
        module = self._build_experts()
        assert module.weight_type == "blockfp8"
        assert module.act_type == "blockfp8"
        assert module.quant_kwargs == {"round_scale_to_pow2": True}

    def test_module_reports_no_kwargs_without_rule_kwargs(self):
        self._set_rules(
            [
                {
                    "regex": "layers\\.",
                    "weight_type": "blockfp8",
                    "act_type": "blockfp8",
                }
            ]
        )
        module = self._build_experts()
        assert module.weight_type == "blockfp8"
        assert module.act_type == "blockfp8"
        assert module.quant_kwargs == {}


class TestAllModelConfigsResolve:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_every_rule_resolves_a_class_or_reports_no_impl(self):
        # Composing every model config and resolving the linear and MoE experts
        # classes for every quant rule must never fail with a wiring error
        # (unknown type name, act type outside the fallback chain, malformed rule).
        # Either a class is selected, or the registry reports that no implementation
        # is available for this platform.
        #
        # "Unknown weight_type" is acceptable only for a class type the rule's
        # weight format does not participate in at all (e.g. ascend_w8a8 has no
        # MoE experts implementation): the name must still be registered under at
        # least one class type, or it is a typo.
        all_class_registries = [
            QuantizationRegistry._get_module_registry(class_type)
            for class_type in (
                "linear",
                "moe_experts_unmerged",
                "moe_experts_merged",
                "absorb_gemm",
                "mlp",
            )
        ]
        known_weight_types = {
            pair[0]
            for registry in all_class_registries
            for backend_impls in registry.values()
            for pair in backend_impls
        }

        n_rules = 0
        for name, cfg in _compose_all_models():
            set_global_args(cfg, need_ensure=False, need_preprocess=False)
            try:
                for rule in cfg.models.weight_act_quant.rules:
                    prefix = f"layers.0.{rule.regex}"
                    for resolver, kwargs in (
                        (
                            QuantizationRegistry.get_quantized_linear_class_from_global_args,
                            {},
                        ),
                        (
                            QuantizationRegistry.get_quantized_moe_experts_class_from_global_args,
                            {"merge_gate_up": True},
                        ),
                    ):
                        n_rules += 1
                        try:
                            resolver(checkpoint_prefix=prefix, **kwargs)
                        except ValueError as error:
                            if "No available implementation" in str(error):
                                continue
                            assert "Unknown weight_type" in str(error) and (
                                rule.weight_type in known_weight_types
                            ), (name, rule.regex, str(error))
                        except Exception as error:
                            raise AssertionError(
                                f"{name} rule {rule.regex}: {error!r}"
                            ) from error
            finally:
                # Keep the observed-request log bounded across models.
                QuantizationRegistry._observed_module_impl_requests.clear()
                QuantizationRegistry._observed_module_impl_summary_emitted = False
        assert n_rules > 0
