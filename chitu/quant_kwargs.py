# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""The kwargs each quantization type accepts in `weight_act_quant` rules.

This module is the single definition site of the rule kwargs: their allowed
keys, their defaults, and the act kwargs the act-type fallback chains relax.
Implementations read the same defaults from here, so a rule omitting a kwarg
means the same thing in the config, in the registry, and in the classes.

This is a leaf module on purpose: `chitu.global_vars` validates rules against
it at config load, and the op signatures under `chitu/ops` default their
parameters to the blockfp8 constants defined here. The op modules sit below
the `chitu.quantization` package (whose `__init__` imports them), so this
spec cannot live inside that package.
"""

import functools

from typing import Any, Mapping, Optional

# The blockfp8 format constants: the canonical weight scale blocks and the
# K-axis block size of the act scales when neither the rule nor the weight
# declares it. No other quantization type uses these values. They are format
# properties shared by the op signatures and the kwargs spec below, not
# per-type kwargs defaults - those live only in the `WEIGHT_KWARGS` /
# `ACT_KWARGS` tables.
BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE: list[int] = [128, 128]
BLOCKFP8_DEFAULT_ACT_SCALE_BLOCK_SIZE: int = BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE[1]

# Sentinel table value for a kwarg a rule must set: no default exists.
MISSING: Any = object()


# The weight-format kwargs each weight type accepts, with their defaults. The
# keys of an entry are the allowed set. Types not listed accept no weight kwargs.
# The `None` (unquantized) entry holds module construction parameters that ride
# the same field and are read by the model code, not weight-format parameters.
# blockfp8: `round_scale_to_pow2` selects UE8M0 (power-of-2) scale values over
# raw FP32; `scale_block_shape` is the [out, in] block shape of the scales.
# blockfp4 (nvfp4): FP4-E2M1 payloads with a second-level scale per
# `block_shape` elements plus a global scale; `block_shape_2` = None means one
# second-level scale for the whole matrix; `merged_global_scale` applies to
# `blockfp4_merged` only - the merged gate+up projection shares one global
# scale instead of separate gate/up scales. autoawq's `zero_point` describes
# the checkpoint format (zero-point quantized weights); the AWQ GEMM kernel
# has no knob for it.
WEIGHT_KWARGS: dict[Optional[str], dict[str, Any]] = {
    None: {"bias": None},
    "blockfp8": {
        "round_scale_to_pow2": False,
        "scale_block_shape": BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE,
    },
    "blockfp4": {
        "block_shape": (16, 1),
        "block_shape_2": None,
        "no_input_scale": False,
    },
    "blockfp4_merged": {
        "block_shape": (16, 1),
        "block_shape_2": None,
        "no_input_scale": False,
        "merged_global_scale": False,
    },
    "mxfp4": {
        "block_size": 32,
        # The SM120 kernel dispatch switches below this batch size.
        "batch_size_threshold": 128,
    },
    "blockint4": {"group_size": 128},
    "w4a8_per_token_per_group_asymm": {"group_size": 128},
    "ascend_w8a8": {"is_rpl": False},
    "mixq": {
        "w_bits": 4,
        "a_bits": 4,
        "fp_features_num": 128,
        # The Hygon kernel's processing block; ignored on other platforms.
        "process_block_size": 512,
    },
    "llmint8": {
        "has_fp16_weights": False,
        "threshold": 6.0,
    },
    "autoawq": {
        "w_bit": 4,
        "group_size": 128,
        "zero_point": True,
    },
    "q4km": {"ggml_type": MISSING},
    "w8a8_per_token_per_channel_dyn": {
        "weight_scale_dtype": None,
        "weight_scale_has_singleton_last_dim": False,
    },
}

# The act-scheme kwargs each act type accepts, with their defaults. Act types
# not listed (including `None`) accept no act kwargs.
#
# The act scales are blocked along the K axis only (per-token groups), so the
# act kwarg is 1D - `scale_block_size`, the K-axis block size. blockfp8's
# defaults to None, meaning the weight's `scale_block_shape[1]`: the GEMM
# kernels index the act and weight scale grids with the same K-group, so the
# act's K-group must equal the weight's. Declaring it documents the act
# scheme's groups (e.g. MXFP8's per-token 32-wide groups) and asserts the
# match; the classes route it to their act quantization. blockfp4's configures
# the W4A8 fallback's blockfp8 act quantization; its default 128 is the W4A8
# GEMM's act group, not a blockfp8 derivation.
ACT_KWARGS: dict[Optional[str], dict[str, Any]] = {
    "blockfp8": {"round_scale_to_pow2": False, "scale_block_size": None},
    "blockfp4": {"scale_block_size": 128},
}

# The act kwargs the fallback chains relax, with the values each key falls
# back through: per key, the values in fallback order, each strictly more
# precise than the one before (e.g. UE8M0 scales fall back to FP32 scales; a
# 128-wide scale group falls back to a 32-wide one). A requested value falls
# back through the values after it; a value not listed does not relax that
# key. Keys not listed here at all ride along to whichever implementation the
# chain selects.
#
# The chain enumerates the fallback variants of all the declared relaxable
# keys together, in descending lexicographic order (the first-declared key
# varies slowest), so variants that are incomparable - e.g.
# `(round=False, size=128)` vs `(round=True, size=32)` - get a deterministic
# try order.
#
# Act-variant distinctions are `when=` guards on the implementations, not
# part of the registry key. Weight-relative keys (a None default, e.g.
# blockfp8's `scale_block_size`: an implementation computes the requested
# size or, when undeclared, the selecting module's weight K block) are
# guarded per selection - e.g. the K-axis alignment with the weight's scale
# blocks - which marks values with no available implementation without
# affecting the fallback order. Every key here must be in the act type's
# `ACT_KWARGS` entry.
RELAXABLE_ACT_KWARGS: dict[str, dict[str, tuple]] = {
    "blockfp8": {
        "round_scale_to_pow2": (True, False),
        "scale_block_size": (128, 32),
    },
}


def resolve_quant_defaults(
    weight_kwargs_defaults: Optional[Mapping[str, Any]] = None,
    act_kwargs_defaults: Optional[Mapping[str, Any]] = None,
):
    """Fill default kwargs before the decorated module's `__init__` runs.

    The decorated class's `__init__` receives `weight_kwargs` / `act_kwargs`
    with the defaults filled under the request's values, so the class reads
    `self.weight_kwargs[key]` without querying the spec tables. Keys whose
    default is None (the value is derived at runtime) or MISSING (required;
    rule validation rejects requests missing them) are not filled.

    The decorator takes the default dicts, not quantization types: a class
    declares the defaults it computes with, sourced from the spec entries
    that own them. A class serving several weight types merges the entries
    it serves (their shared defaults agree); the W4A8 blockfp4 classes take
    the act group from the blockfp4 chain entry that owns it, not from
    their registered act type's entry. This keeps the default resolving
    decoupled from the registration types.

    A subclass re-declaring its defaults re-wraps the original `__init__`
    beneath (the fills would otherwise nest); a subclass defining no
    `__init__` of its own inherits the parent's decoration.
    """

    def decorator(cls):
        orig_init = cls.__init__
        if getattr(orig_init, "_resolves_quant_defaults", False):
            orig_init = orig_init.__wrapped__

        @functools.wraps(orig_init)
        def init(self, *args, weight_kwargs=None, act_kwargs=None, **kwargs):
            orig_init(
                self,
                *args,
                weight_kwargs=_with_quant_defaults(
                    weight_kwargs_defaults, weight_kwargs
                ),
                act_kwargs=_with_quant_defaults(act_kwargs_defaults, act_kwargs),
                **kwargs,
            )

        init._resolves_quant_defaults = True
        cls.__init__ = init
        return cls

    return decorator


def _with_quant_defaults(
    defaults: Optional[Mapping[str, Any]], request: Optional[Mapping[str, Any]]
) -> dict[str, Any]:
    filled = {
        key: value
        for key, value in (defaults or {}).items()
        if value is not MISSING and value is not None
    }
    filled.update(request or {})
    return filled


def _validate_kwargs_side(
    side_name: str,
    type_name: str,
    quant_type: Optional[str],
    kwargs: Mapping[str, Any],
    allowed: dict[Optional[str], dict[str, Any]],
) -> None:
    spec = allowed.get(quant_type, {})
    unknown_keys = set(kwargs) - set(spec)
    if unknown_keys:
        raise ValueError(
            f"{side_name} keys {sorted(unknown_keys)} are not valid for "
            f"{type_name} {quant_type!r} (allowed: {sorted(spec)})"
        )
    missing_keys = {key for key, default in spec.items() if default is MISSING} - set(
        kwargs
    )
    if missing_keys:
        raise ValueError(
            f"{side_name} keys {sorted(missing_keys)} are required for "
            f"{type_name} {quant_type!r} but not set"
        )


def validate_quant_kwargs(
    weight_type: Optional[str],
    weight_kwargs: Mapping[str, Any],
    act_type: Optional[str],
    act_kwargs: Mapping[str, Any],
) -> None:
    """Validate rule or model kwargs against the kwargs spec.

    Raises `ValueError` on unknown keys (with mappings replacing named
    constructor parameters, a typo would otherwise be silently ignored) and on
    required keys (`MISSING` in the spec) that are not set. Also rejects an
    act type set on an unquantized weight: an unquantized weight cannot carry
    a quantized act scheme.
    """
    if weight_type is None and act_type is not None:
        raise ValueError(
            f"act_type {act_type!r} is set but weight_type is null (unquantized)"
        )
    _validate_kwargs_side(
        "weight_kwargs", "weight_type", weight_type, weight_kwargs, WEIGHT_KWARGS
    )
    _validate_kwargs_side("act_kwargs", "act_type", act_type, act_kwargs, ACT_KWARGS)
