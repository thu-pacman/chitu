# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import importlib
from pathlib import Path

import pytest


def _is_source_checkout() -> bool:
    return (Path(__file__).resolve().parents[2] / "chitu" / "__init__.py").is_file()


def test_module_and_submodules_are_importable():
    try:
        module = importlib.import_module("chitu_rs")
    except ModuleNotFoundError:
        if _is_source_checkout():
            pytest.skip(
                "chitu_rs is not built in this source checkout; "
                "run `bash script/build_rust.sh` first"
            )
        raise

    frontend = importlib.import_module("chitu_rs.frontend")
    parse = importlib.import_module("chitu_rs.parse")

    assert module.frontend is frontend
    assert module.parse is parse
