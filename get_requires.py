# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import Optional
import os
import packaging.version
import torch

import csrc.setup_build as operators

setup_dir = os.path.dirname(os.path.abspath(__file__))


def get_bool_env(name: str, default: Optional[bool] = None):
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"Environment variable {name} must be a boolean value, got {value!r}"
    )


if get_bool_env("CHITU_HYGON_BUILD", False):
    deep_gemm = "deepgemm @ file://localhost" + os.path.join(
        setup_dir, "third_party/hygon/deepgemm_hygon"
    )

    flash_mla = "flash_mla @ file://localhost" + os.path.join(
        setup_dir, "third_party/hygon/flashmla_hygon"
    )

    if get_bool_env("CHITU_HYGON_BUILD_FOR_SHCA", False):
        mooncake = "mooncake-transfer-engine-shca @ file://localhost" + os.path.join(
            setup_dir,
            "third_party/hygon/hygon_wheels/mooncake_transfer_engine_shca-0.3.10.post1+das.opt1.dtk2604.2605131044.gd34f6f-cp310-cp310-manylinux_2_35_x86_64.whl",
        )

        deep_ep = "deep_ep @ file://localhost" + os.path.join(
            setup_dir,
            "third_party/hygon/hygon_wheels/deep_ep-1.1.0+das.opt1.dtk2604.shca-cp310-cp310-linux_x86_64.whl",
        )
    else:
        mooncake = "mooncake-transfer-engine==0.3.7.post2+das.opt1.dtk2604.torch290"

        deep_ep = "deep-ep==1.1.0+das.opt1.dtk2604.torch290"

else:
    cuda_major = int((torch.version.cuda or "0").split(".")[0])

    flash_mla = "flash_mla @ file://localhost" + os.path.join(
        setup_dir, "third_party/nvidia/FlashMLA"
    )

    deep_gemm = "deep_gemm @ file://localhost" + os.path.join(
        setup_dir, "third_party/nvidia/DeepGEMM"
    )

    # NOTE: Please make sure `requirements-build-deep_ep-cu12.txt` is installed at BUILD TIME
    deep_ep = "deep_ep @ file://localhost" + os.path.join(
        setup_dir, "third_party/nvidia/DeepEP"
    )

    if cuda_major == 13:
        mooncake = "mooncake-transfer-engine-cuda13"
    else:
        mooncake = "mooncake-transfer-engine"

install_requires = [
    # Special notes on torch:
    # 1. Users should not expect the installing of chitu to automatically
    #    install torch, because different variants of torch should be used
    #    on different platforms.
    # 2. For the same reason, we don't set specific torch version here.
    # 3. In order to prevent `pip` from upgrading your platform-specifc
    #    torch back to the official version, please use `-c` on `pip`.
    "torch",
    "torchvision",
    "transformers[torch]>=5.20.0",  # >=5.20.0 required by `sanitize_control_tokens` in `apply_chat_template`
    "safetensors",
    "fire",
    "tiktoken>=0.7.0",  # Required by glm4
    "blobfile",
    "faker",
    "hydra-core",
    "fastapi",
    "pydantic>=2,<3",
    "pydantic-extra-types[all]",
    "uvicorn[standard]",
    "tqdm",
    "einops",
    "typing-extensions",
    "pyzmq>=27.0.0",
    "msgpack",
    "plum-dispatch",
    "netifaces",
    "prometheus-client>=0.20.0",
    "prometheus-api-client>=0.7.0",
    "xgrammar>=0.2",
    "openai",
    "anthropic",
    "build==1.4.0",
    "aiohttp",
    "tabulate",
]


extras_require = {
    "quant": [
        "optimum",
        "bitsandbytes",
        "autoawq-kernels==0.0.9",
        "autoawq[kernels]",
        # 6.0.3 is the last release shipping the prebuilt
        # `gptqmodel_marlin_kernels` module that chitu imports: 7.x moved
        # marlin to runtime JIT. chitu's marlin path targets this kernel API,
        # so the pin is unconditional: 6.0.3 builds on any torch (the
        # Dockerfile patches its hardcoded `-std=c++17` when torch headers
        # require C++20), while older releases use a different kernel API.
        "gptqmodel==6.0.3",
        "tokenizers>=0.20.3",
    ],
    ##########################################################################
    # Our own kernels for various architectures
    "muxi_layout_kernels": [
        "muxi_layout_kernels @ file://localhost"
        + os.path.join(setup_dir, "third_party/muxi/muxi_layout_kernels"),
    ],
    "muxi_w8a8_kernels": [
        "tbsgemm @ file://localhost"
        + os.path.join(setup_dir, "third_party/muxi/muxi_w8a8_kernels/w8a8"),
    ],
    "ascend_kernels": [
        "cinfer_ascendc @ file://localhost"
        + os.path.join(setup_dir, "third_party/ascend/ascend-kernel"),
    ],
    "sugon_mixq4_kernels": [
        "sugon_mixq4_kernels @ file://localhost"
        + os.path.join(setup_dir, "third_party/hygon/sugon_mixq4_kernels"),
    ],
    "sugon_w4a8_kernels": [
        "sugon_w4a8_kernels @ file://localhost"
        + os.path.join(setup_dir, "third_party/hygon/sugon_w4a8_kernels"),
    ],
    "boltops": [
        "boltops[triton] @ file://localhost"
        + os.path.join(setup_dir, "third_party/hygon/boltops-hygon"),
    ],
    ##########################################################################
    # Really third-party kernels
    "flash_attn": [
        "flash_attn @ file://localhost"
        + os.path.join(setup_dir, "third_party/nvidia/flash-attention"),
        # Although `flash-attn` is available in PyPI, don't make it a required
        # dependency, because its installation runs forever on some platforms.
    ],
    "flash_attn_interface": [
        "flash_attn_3 @ file://localhost"
        + os.path.join(setup_dir, "third_party/nvidia/flash-attention/hopper"),
    ],
    # TODO: Upgrade to latest flashInfer version and resolve environment compatibility issues
    "flashinfer": [
        (
            "flashinfer-python==0.6.8.post1"
            if packaging.version.parse(torch.__version__)
            >= packaging.version.parse("2.7.0")
            else "flashinfer-python<=0.2.5"
        ),
        (
            "flashinfer-cubin==0.6.8.post1"
            if packaging.version.parse(torch.__version__)
            >= packaging.version.parse("2.7.0")
            else "flashinfer-cubin<=0.2.5"
        ),
    ],
    "flash_linear_attention": [
        "flash-linear-attention",
    ],
    "flash_mla": [flash_mla],
    "deep_gemm": [deep_gemm],
    "deep_ep": [deep_ep],
    "hard_fp4_kernels": [
        "hard_fp4_kernels @ file://localhost"
        + os.path.join(setup_dir, "third_party/nvidia/hard_fp4_kernels"),
    ],
    "scipy": ["scipy"],
    "video": ["av"],
    "fast_hadamard_transform": [
        "fast-hadamard-transform @ file://localhost"
        + os.path.join(setup_dir, "third_party/nvidia/fast-hadamard-transform")
    ],
    "hpc_ops": [
        "hpc-ops @ file://localhost"
        + os.path.join(setup_dir, "third_party/nvidia/hpc-ops"),
    ],
    "numa": ["numa"],
    "mooncake": [mooncake],
    "tilelang": ["tilelang<=0.1.9", "apache-tvm-ffi<=0.1.11"],
    **operators.get_extras_require(),
    "nvidia-ml-py": ["nvidia-ml-py"],
}
