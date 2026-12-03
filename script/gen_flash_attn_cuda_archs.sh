#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Qingcheng.AI
# SPDX-License-Identifier: Apache-2.0

# Map a TORCH_CUDA_ARCH_LIST-style value to the architecture list that flash-attn accepts.
#
# flash-attn reads FLASH_ATTN_CUDA_ARCHS from its setup.py and only understands "80", "90",
# "100", "110" and "120". Any other value (for example "89") is silently ignored, and flash-attn
# then builds without the requested GPU code. TORCH_CUDA_ARCH_LIST uses "major.minor" instead
# (for example "8.9+PTX" or "12.0a"), so an architecture that flash-attn does not know is mapped
# to the one it knows in the same major version, for example 8.9 -> 80. That is correct because
# a cubin built for compute capability 8.0 runs on every 8.x GPU.
#
# Usage: gen_flash_attn_cuda_archs.sh "<torch_cuda_arch_list>"
#
# Prints a ";"-separated list such as "80" or "80;90". Prints nothing when none of the requested
# architectures has a mapping, so the caller can leave FLASH_ATTN_CUDA_ARCHS unset and let
# flash-attn use its own default list.

set -euo pipefail

arch_list="${1:-}"
if [ -z "${arch_list}" ]; then
    exit 0
fi

archs=""
for arch in ${arch_list}; do
    # "9.0+PTX" -> "9.0", "12.0a" -> "12.0"
    arch="${arch%%+*}"
    arch="${arch%%[a-zA-Z]*}"
    major="${arch%%.*}"
    case "${major}" in
        8) candidate=80 ;;
        9) candidate=90 ;;
        10) candidate=100 ;;
        11) candidate=110 ;;
        12) candidate=120 ;;
        *) continue ;;
    esac
    case ";${archs};" in
        *";${candidate};"*) ;;
        *) archs="${archs:+${archs};}${candidate}" ;;
    esac
done

printf '%s\n' "${archs}"
