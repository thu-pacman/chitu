# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""Runtime type check of a configuration against the dataclass schema in `serve_config.py`.

Hydra checks the values it composes (config files, config groups and command-line overrides)
against `ServeConfig`. Values written after composition are not seen by Hydra: the values derived
by `resolve_default_args` and `resolve_full_default_args`, the values assigned at run time (e.g.
`infer.num_blocks`), and the configurations that unit tests install through `set_global_args`.
`check_config_types` applies the same check to such a configuration where it is set.

The check has the same semantics as Hydra's: a value is accepted when OmegaConf can convert it
to the declared type (e.g. `"4096"` for an `int` field), and rejected otherwise. Fields typed
`Any` (`models`, `boot`, ...) are not checked. Missing fields are accepted, so unit tests may set
partial configurations. Keys that the schema does not declare are rejected: a typo or a stale
field fails here instead of being ignored by the code that would have read it.
"""

import dataclasses
import types
import typing
from typing import Any, Mapping

from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

from chitu.schemas.serve_config import ServeConfig, StaticConfig

_templates: dict[type, DictConfig] = {}


def _schema_template(schema: type) -> DictConfig:
    """Return a cached `DictConfig` built from `schema`.

    `OmegaConf.merge` deep-copies its first argument and leaves it unchanged, so one template can
    be reused. Building the template costs more than the merge itself for small configurations.
    """
    template = _templates.get(schema)
    if template is None:
        template = OmegaConf.structured(schema)
        _templates[schema] = template
    return template


def _to_container(value: Any) -> Any:
    """Convert a configuration (`StaticConfig`, `DictConfig` or plain container) to plain Python."""
    if isinstance(value, StaticConfig):
        # `StaticConfig` keeps its values as plain attributes. Its `_data` is not updated by
        # later assignments, so it cannot be used here.
        return {
            k: _to_container(v) for k, v in vars(value).items() if not k.startswith("_")
        }
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, Mapping):
        return {k: _to_container(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_container(v) for v in value]
    return value


def _dataclass_in(hint: Any) -> type | None:
    """Return the dataclass that `hint` declares, if any (`X`, `Optional[X]`, `X | Y`)."""
    if dataclasses.is_dataclass(hint) and isinstance(hint, type):
        return hint
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        for arg in typing.get_args(hint):
            if dataclasses.is_dataclass(arg) and isinstance(arg, type):
                return arg
    return None


def _collect_unknown_keys(value: Any, hint: Any, path: str, unknown: list[str]) -> None:
    """Append the keys of `value` that the dataclass described by `hint` does not declare."""
    if value is None:
        return
    if typing.get_origin(hint) is list:
        element_hint = typing.get_args(hint)[0]
        if isinstance(value, list):
            for i, element in enumerate(value):
                _collect_unknown_keys(element, element_hint, f"{path}[{i}].", unknown)
        return
    schema = _dataclass_in(hint)
    if schema is None or not isinstance(value, Mapping):
        return
    fields = dataclasses.fields(schema)
    for key in value:
        if key not in {field.name for field in fields}:
            unknown.append(f"{path}{key}")
    for field in fields:
        if field.name in value:
            _collect_unknown_keys(
                value[field.name], field.type, f"{path}{field.name}.", unknown
            )


def check_config_types(args: Any, schema: type = ServeConfig) -> None:
    """Raise `ValueError` if `args` does not conform to the dataclass `schema`.

    `args` may be a `StaticConfig`, a `DictConfig` or a plain container.
    """
    schema_name = f"{schema.__module__}.{schema.__name__}"
    container = _to_container(args)

    unknown: list[str] = []
    _collect_unknown_keys(container, schema, "", unknown)
    if unknown:
        raise ValueError(
            f"Configuration has keys that {schema_name} does not declare: "
            f"{', '.join(unknown)}. Remove them, or declare them in the schema and in "
            f"`chitu/config/serve_config.yaml`."
        )

    try:
        OmegaConf.merge(_schema_template(schema), container)
    except OmegaConfBaseException as e:
        raise ValueError(f"Configuration does not match {schema_name}: {e}") from e
