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


def _register_linear(
    weight_type,
    act_type,
    name,
    priority=0,
    when=lambda weight_kwargs, act_kwargs: True,
):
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


def _select_linear(weight_type, act_type, weight_quant_kwargs={}, act_quant_kwargs={}):
    return QuantizationRegistry._get_quantized_class(
        "linear",
        weight_type,
        act_type,
        weight_quant_kwargs=weight_quant_kwargs,
        act_quant_kwargs=act_quant_kwargs,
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
        # An act type outside the fallback chain is served exactly (like the
        # chainless legacy types), so an unknown one surfaces as "no available
        # implementation" naming it.
        with pytest.raises(ValueError, match="No available implementation"):
            _select_linear("blockfp8", "no_such_act_type")

    def test_an_unsupported_act_type_falls_back_through_the_chain(self):
        # The chain is a property of the act schemes alone; which (weight,
        # act) pairs have implementations comes from the registry. A request
        # whose exact pair has none - here blockfp8 weights with an mxfp4 act
        # - proceeds toward less-quantized act schemes, and the blockfp8-act
        # step serves it (the selection log shows `act=mxfp4 -> blockfp8`).
        blockfp8_act = _register_linear("blockfp8", "blockfp8", "_SyntheticW8A8")
        selected = _select_linear("blockfp8", "mxfp4")
        assert issubclass(selected, blockfp8_act)

    def test_weight_kwargs_apply_to_the_requested_pair_even_after_fallback(self):
        # The model weight kwargs are keyed by the *requested* (weight_type,
        # act_type) pair and injected into whatever implementation the chain walk
        # selects, so a fallback implementation still receives them.
        received = {}

        class _SyntheticKwargs(QuantizedLinearBase):
            def __init__(self, *args, weight_kwargs=None, act_kwargs=None):
                received["weight_kwargs"] = weight_kwargs

        QuantizationRegistry.register_linear(
            "mxfp4",
            None,
            _SyntheticKwargs,
            backend_type=_TEST_BACKEND,
        )
        selected = _select_linear(
            "mxfp4",
            "mxfp4",
            weight_quant_kwargs={("mxfp4", "mxfp4"): {"block_size": 64}},
        )
        assert selected is not _SyntheticKwargs  # wrapped to inject the kwargs
        selected(2, 2, False)
        assert received["weight_kwargs"] == {"block_size": 64}

    def test_act_kwargs_of_the_requested_pair_reach_the_selected_variant(self):
        # The model act kwargs are keyed by the requested pair like the weight
        # kwargs; the chain resolves them into the act kwargs of the selected
        # fallback step.
        received = {}

        class _SyntheticActKwargs(QuantizedLinearBase):
            def __init__(self, *args, weight_kwargs=None, act_kwargs=None):
                received["act_kwargs"] = act_kwargs

        QuantizationRegistry.register_linear(
            "blockfp4",
            None,
            _SyntheticActKwargs,
            backend_type=_TEST_BACKEND,
        )
        selected = _select_linear(
            "blockfp4",
            "blockfp4",
            act_quant_kwargs={("blockfp4", "blockfp4"): {"scale_block_size": 64}},
        )
        selected(2, 2, False)
        # The `none` fallback step drops the act kwargs: no activation
        # quantization happens there.
        assert received["act_kwargs"] == {}


class TestActVariantFallbackChain:
    """Variant semantics within one act type of the fallback chains.

    The relaxable act kwargs describe variants of the act scheme (e.g. UE8M0
    vs FP32 scales, 128- vs 32-wide scale groups). The chain tries the
    requested variant first and relaxes each declared relaxable key toward
    the more precise values, enumerating the combinations in descending
    lexicographic order (the first-declared key varies slowest); it never
    selects a more aggressively quantizing value of a key.
    """

    @pytest.fixture(autouse=True)
    def _drop_test_backend_registrations(self):
        # The registry is global class state; drop everything this test class
        # registered so tests cannot see each other's synthetic implementations.
        yield
        QuantizationRegistry._linear_registry.pop(_TEST_BACKEND, None)

    def test_variant_fallback_within_the_requested_act_type(self):
        # A class serving only the FP32-scale variant serves a UE8M0 request
        # after the chain relaxes the variant.
        fp32_variant = _register_linear(
            "blockfp8",
            "blockfp8",
            "_SyntheticFp32Var",
            when=lambda weight_kwargs, act_kwargs: (
                act_kwargs.get("round_scale_to_pow2") is not True
            ),
        )
        selected = _select_linear(
            "blockfp8",
            "blockfp8",
            act_quant_kwargs={("blockfp8", "blockfp8"): {"round_scale_to_pow2": True}},
        )
        assert issubclass(selected, fp32_variant)

    def test_variant_fallback_never_selects_a_stricter_variant(self):
        # A class serving only the UE8M0 variant must not serve a request for
        # the default (FP32-scale) variant, even when nothing else is
        # registered: the fallback only moves toward more precise variants.
        _register_linear(
            "blockfp8",
            "blockfp8",
            "_SyntheticUe8m0Var",
            when=lambda weight_kwargs, act_kwargs: (
                act_kwargs.get("round_scale_to_pow2") is True
            ),
        )
        with pytest.raises(ValueError, match="No available implementation"):
            _select_linear("blockfp8", "blockfp8")

    def test_requested_variant_is_preferred_over_the_relaxed_one(self):
        # Priority ranks implementations of one variant only; the relaxed
        # variant is tried strictly after the requested one, whatever the
        # priorities are.
        _register_linear(
            "blockfp8",
            "blockfp8",
            "_SyntheticRelaxedHighPrio",
            priority=100,
            when=lambda weight_kwargs, act_kwargs: (
                act_kwargs.get("round_scale_to_pow2") is not True
            ),
        )
        ue8m0 = _register_linear(
            "blockfp8",
            "blockfp8",
            "_SyntheticUe8m0LowPrio",
            priority=0,
            when=lambda weight_kwargs, act_kwargs: (
                act_kwargs.get("round_scale_to_pow2") is True
            ),
        )
        selected = _select_linear(
            "blockfp8",
            "blockfp8",
            act_quant_kwargs={("blockfp8", "blockfp8"): {"round_scale_to_pow2": True}},
        )
        assert issubclass(selected, ue8m0)

    def test_incomparable_fallback_variants_are_tried_in_lexicographic_order(self):
        # From (round=True, size=128), the incomparable fallbacks (True, 32)
        # and (False, 128) get a deterministic try order: the later-declared
        # key relaxes first, so (True, 32) is tried before (False, 128). A
        # class serving only the (True, 32) combination is selected without
        # relaxing round.
        received = {}

        class _SyntheticTrueVar32Size(QuantizedLinearBase):
            def __init__(self, *args, weight_kwargs=None, act_kwargs=None):
                received["act_kwargs"] = act_kwargs

        QuantizationRegistry.register_linear(
            "blockfp8",
            "blockfp8",
            _SyntheticTrueVar32Size,
            backend_type=_TEST_BACKEND,
            when=lambda weight_kwargs, act_kwargs: (
                act_kwargs.get("round_scale_to_pow2") is True
                and act_kwargs.get("scale_block_size") == 32
            ),
        )
        selected = _select_linear(
            "blockfp8",
            "blockfp8",
            act_quant_kwargs={
                ("blockfp8", "blockfp8"): {
                    "round_scale_to_pow2": True,
                    "scale_block_size": 128,
                }
            },
        )
        assert issubclass(selected, _SyntheticTrueVar32Size)
        selected(2, 2, False)
        assert received["act_kwargs"] == {
            "round_scale_to_pow2": True,
            "scale_block_size": 32,
        }

    def test_a_declared_value_without_fallback_values_does_not_relax(self):
        # `scale_block_size` falls back from 128 to 32; a declared 64 has
        # no fallback values, so it never relaxes - no implementation serves
        # the request and the chain falls through to the next act type.
        _register_linear(
            "blockfp8",
            "blockfp8",
            "_SyntheticFallbackValuesOnly",
            when=lambda weight_kwargs, act_kwargs: (
                act_kwargs.get("scale_block_size") in (128, 32)
            ),
        )
        with pytest.raises(ValueError, match="No available implementation"):
            _select_linear(
                "blockfp8",
                "blockfp8",
                act_quant_kwargs={("blockfp8", "blockfp8"): {"scale_block_size": 64}},
            )

    def test_an_explicitly_declared_default_is_served_without_fallback(self):
        # A request declaring `round_scale_to_pow2: False` explicitly is the
        # default variant: the first step carries the request verbatim, so
        # the registration serving every variant accepts it and the module
        # records exactly what the rule declared.
        default_variant = _register_linear("blockfp8", "blockfp8", "_SyntheticDefault")
        selected = _select_linear(
            "blockfp8",
            "blockfp8",
            act_quant_kwargs={("blockfp8", "blockfp8"): {"round_scale_to_pow2": False}},
        )
        assert issubclass(selected, default_variant)

    def test_non_relaxable_act_kwargs_ride_to_the_selected_fallback_step(self):
        # `scale_block_size` configures the blockfp8-act fallback of the blockfp4
        # chain; it rides along to whichever implementation the chain selects.
        received = {}

        class _SyntheticRiding(QuantizedLinearBase):
            def __init__(self, *args, weight_kwargs=None, act_kwargs=None):
                received["act_kwargs"] = act_kwargs

        QuantizationRegistry.register_linear(
            "blockfp4",
            "blockfp8",
            _SyntheticRiding,
            backend_type=_TEST_BACKEND,
        )
        selected = _select_linear(
            "blockfp4",
            "blockfp4",
            act_quant_kwargs={("blockfp4", "blockfp4"): {"scale_block_size": 64}},
        )
        selected(2, 2, False)
        assert received["act_kwargs"] == {"scale_block_size": 64}

    def test_module_reports_the_act_variant_of_the_selected_fallback_step(self):
        # The module reports the act kwargs of the fallback step the chain
        # selected, never the requested variant's.
        received = {}

        class _SyntheticFp32Variant(QuantizedLinearBase):
            def __init__(self, *args, weight_kwargs=None, act_kwargs=None):
                received["act_kwargs"] = act_kwargs

        QuantizationRegistry.register_linear(
            "blockfp8",
            "blockfp8",
            _SyntheticFp32Variant,
            backend_type=_TEST_BACKEND,
            when=lambda weight_kwargs, act_kwargs: (
                act_kwargs.get("round_scale_to_pow2") is not True
            ),
        )
        selected = _select_linear(
            "blockfp8",
            "blockfp8",
            act_quant_kwargs={("blockfp8", "blockfp8"): {"round_scale_to_pow2": True}},
        )
        selected(2, 2, False)
        assert received["act_kwargs"] == {"round_scale_to_pow2": False}

    def test_unknown_act_kwargs_are_rejected(self):
        # Act-kwargs keys outside the act type's allowed set are
        # misconfigurations; the chain reports them instead of ignoring them.
        _register_linear("blockfp8", "blockfp8", "_SyntheticForKwargProbe")
        with pytest.raises(ValueError, match="not valid for act_type 'blockfp8'"):
            _select_linear(
                "blockfp8",
                "blockfp8",
                act_quant_kwargs={
                    ("blockfp8", "blockfp8"): {"no_such_act_kwarg": True}
                },
            )

    def test_relaxable_kwargs_of_other_act_types_are_rejected(self):
        # A blockfp4-act request cannot carry the blockfp8 variant's key: the
        # request describes one act scheme.
        _register_linear("blockfp4", "blockfp4", "_SyntheticForCrossProbe")
        with pytest.raises(ValueError, match="not valid for act_type 'blockfp4'"):
            _select_linear(
                "blockfp4",
                "blockfp4",
                act_quant_kwargs={
                    ("blockfp4", "blockfp4"): {"round_scale_to_pow2": True}
                },
            )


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
        module = selected(2, 2, False)
        assert module.act_type is None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_hard_mode_selects_a_blockfp8_act_implementation(self):
        from chitu.quantization.blockfp8 import Blockfp8Linear, Blockfp8LinearWeightOnly

        self._set_raise("float8_e4m3fn")
        selected = QuantizationRegistry.get_quantized_linear_class_from_global_args(
            checkpoint_prefix="layers.0.self_attn.q_proj"
        )
        assert issubclass(selected, Blockfp8Linear)
        assert not issubclass(selected, Blockfp8LinearWeightOnly)
        module = selected(2, 2, False)
        assert module.act_type == "blockfp8"

    def test_declared_act_scale_block_size_falls_back_to_the_weight_scale_blocks(
        self,
    ):
        # The act quant's K-axis scale block size may be declared (e.g.
        # MXFP8's per-token 32-wide groups). The GEMM kernels index the act
        # and weight scale grids with the same K-group, so a declared size
        # that differs from the weight's has no available implementation (the
        # `when=` alignment guard) - the fallback chain then relaxes the
        # declared size through its fallback values to the weight's K group.
        set_global_args(
            OmegaConf.create(
                {
                    "infer": {
                        "raise_lower_bit_float_to": "float8_e4m3fn",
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
                                    "weight_kwargs": {
                                        "round_scale_to_pow2": True,
                                        "scale_block_shape": [1, 32],
                                    },
                                    "act_kwargs": {
                                        "round_scale_to_pow2": True,
                                        "scale_block_size": 128,
                                    },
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
        selected = QuantizationRegistry.get_quantized_linear_class_from_global_args(
            checkpoint_prefix="layers.0.self_attn.q_proj"
        )
        module = selected(128, 256, False)
        assert module.act_scale_block_size == 32

    def test_direct_construction_rejects_a_mismatched_act_scale_block_size(self):
        # The class-level validation is the backstop for direct construction
        # (the registry path resolves the mismatch via the fallback chain).
        from chitu.quantization.blockfp8 import Blockfp8Linear

        with pytest.raises(ValueError, match="K-group"):
            Blockfp8Linear(
                128,
                256,
                False,
                weight_kwargs={
                    "round_scale_to_pow2": True,
                    "scale_block_shape": [1, 32],
                },
                act_kwargs={"round_scale_to_pow2": True, "scale_block_size": 128},
            )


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
        module = selected(2, 2, False)
        assert module.act_type is None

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
                        "type": "Test",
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
        module = selected(2, 2, False)
        assert module.act_type is None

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
        module = selected(2, 2, False)
        assert module.act_type == "blockfp8"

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
        module = selected(2, 2, False)
        assert module.act_type == "blockfp8"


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
                        "type": "Test",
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
        module = selected(2, 2, False)
        assert module.act_type == "blockfp4"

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
        module = selected(2, 2, False)
        assert module.act_type == "blockfp8"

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
        module = selected(2, 2, False)
        assert module.act_type == "blockfp8"

        moe = QuantizationRegistry.get_quantized_moe_experts_class_from_global_args(
            merge_gate_up=True, checkpoint_prefix="layers.0.mlp.experts"
        )
        assert issubclass(moe, MXFP4MoeExpertsFlashinfer)
        module = moe(
            dim=64,
            moe_inter_dim=32,
            global_n_experts=1,
            experts_start_idx=0,
            experts_end_idx=1,
            n_activated_experts=1,
            checkpoint_prefix="experts",
        )
        assert module.act_type is None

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
        module = selected(2, 2, False)
        assert module.act_type is None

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


class TestRegisteredConstructorSignatures:
    """Every class the registry may construct accepts the kwargs injection.

    The registry wrapper injects `weight_kwargs=` / `act_kwargs=` into every
    class selected under a quantized weight type; a constructor that does not
    accept them fails with a TypeError at model build time - the gptqmodel CI
    case caught exactly that after the kwargs split. A `*args, **kwargs`
    pass-through signature also accepts the injection (it forwards to the
    migrated parent).
    """

    def test_every_registered_class_accepts_the_kwargs_injection(self):
        import inspect

        for class_type in [
            "linear",
            "moe_experts_unmerged",
            "moe_experts_merged",
            "absorb_gemm",
            "mlp",
        ]:
            registry = QuantizationRegistry._get_module_registry(class_type)
            for backend_impls in registry.values():
                for (weight_type, act_type), impls in backend_impls.items():
                    if weight_type is None:
                        continue  # unquantized: no wrapper, no injection
                    for impl, _, _ in impls:
                        params = inspect.signature(impl.__init__).parameters
                        var_keyword = any(
                            p.kind is inspect.Parameter.VAR_KEYWORD
                            for p in params.values()
                        )
                        assert var_keyword or all(
                            p in params for p in ("weight_kwargs", "act_kwargs")
                        ), (class_type, impl)


class TestRecordedQuantization:
    """The selected module reports the quantization it was constructed with.

    Every registry-selected quantized module carries the types and the kwargs
    mappings it runs with - the rule's requested weight type, the act type the
    fallback chain selected, the effective rule/model weight kwargs, and the act
    kwargs of the selected fallback step. `ParallelMoeBlock` reads them to decide
    whether the token dispatchers may fuse the activation quantization into the
    communication.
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
                    "weight_kwargs": {"round_scale_to_pow2": True},
                }
            ]
        )
        module = self._build_experts()
        assert module.weight_type == "blockfp8"
        assert module.act_type == "blockfp8"
        # The recorded kwargs are resolved: the request's values with the
        # declared defaults filled under them.
        assert module.weight_kwargs == {
            "round_scale_to_pow2": True,
            "scale_block_shape": [128, 128],
        }
        assert module.act_kwargs == {"round_scale_to_pow2": False}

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
        assert module.weight_kwargs == {
            "round_scale_to_pow2": False,
            "scale_block_shape": [128, 128],
        }
        assert module.act_kwargs == {"round_scale_to_pow2": False}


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
