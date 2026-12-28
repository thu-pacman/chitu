#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

# Build the shared Rust extension module and copy it into the source root as
# `chitu_rs`, where setup.py installs it as a top-level Python extension.
#
# The copy is a rename, not a wheel: the chitu wheel ships the module as a
# top-level extension so Python can import `chitu_rs` and its submodules.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
crate_dir="${repo_root}/csrc/rust"

# run from the workspace so rustup picks up csrc/rust/rust-toolchain.toml
cd "${crate_dir}"
cargo build --locked --release \
    -p chitu-rs-native \
    --features extension-module

# The cdylib is named after the crate; the copy gives it the suffix Python
# imports for an abi3 extension.
cp "${crate_dir}/target/release/libchitu_rs.so" \
   "${repo_root}/chitu_rs.abi3.so"
echo "installed ${repo_root}/chitu_rs.abi3.so"
