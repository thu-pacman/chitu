# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from chitu.distributed.comm_group import CommGroup
from chitu.distributed.infiniband import auto_set_ib_envs
from chitu.global_vars import set_global_args
from chitu.models.model import Transformer
from chitu.quantization.llmint8 import LLMInt8Linear
from chitu.tensor_parallel import ColumnParallelLinear, RowParallelLinear

IN_FEATURES = 1024
OUT_FEATURES = 3072


def _assert_same_bits(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def _assert_close(actual, expected):
    # Deferred reduction sums rank-local dequantized partials in the output
    # dtype, so it matches TP1 up to FP16/BF16 summation rounding instead of
    # bit for bit.
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    atol, rtol = (1.5, 2e-2) if expected.dtype == torch.bfloat16 else (0.25, 1e-2)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    rel_l2 = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert rel_l2 < 1e-2


def _assert_deferred_reduction_matches(layer, partial_input, expected, group):
    layer.reduce_output = False
    try:
        partial = layer(partial_input)
        dist.all_reduce(partial, group=group.gpu_group)
        _assert_close(partial, expected)
    finally:
        layer.reduce_output = True


class _Projections(Transformer):
    def __init__(self, params, group, has_bias, input_is_parallel):
        torch.nn.Module.__init__(self)
        self.params = params
        self.tp_group = self.etp_group = group
        self.tp_size = group.group_size
        self.ep_size = self.pp_size = self.etp_size = 1
        self.specialize_embed_tokens_lm_head_parallel = False
        self.gpu_preprocess = False
        self.q_proj = ColumnParallelLinear(
            IN_FEATURES,
            OUT_FEATURES,
            has_bias,
            gather_output=True,
            tp_group=group,
            checkpoint_prefix="q_proj",
        )
        self.o_proj = RowParallelLinear(
            IN_FEATURES,
            OUT_FEATURES,
            has_bias,
            input_is_parallel=input_is_parallel,
            tp_group=group,
            checkpoint_prefix="o_proj",
        )

    def _get_tensor_column_parallel_layer_names(self):
        return ["q_proj"]

    def _get_tensor_row_parallel_layer_names(self):
        return ["o_proj"]

    def prefetch_state_dict(self, state_dict):
        return state_dict


@pytest.fixture(scope="module")
def tp_world():
    pytest.importorskip("bitsandbytes")
    if not torch.cuda.is_available() or "LOCAL_RANK" not in os.environ:
        pytest.skip("Run with torchrun on CUDA")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    owns_group = not dist.is_initialized()
    if owns_group:
        auto_set_ib_envs()
        dist.init_process_group("nccl")
    try:
        yield dist.get_world_size(), dist.get_rank()
    finally:
        if owns_group:
            dist.destroy_process_group()


@pytest.mark.parametrize(
    "prequantized,keep_fp16", [(True, False), (False, False), (False, True)]
)
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("input_is_parallel", [True, False])
@pytest.mark.parametrize("threshold", [0.0, 6.0])
@torch.no_grad()
def test_llmint8_tensor_parallel(
    monkeypatch,
    tp_world,
    prequantized,
    keep_fp16,
    has_bias,
    input_is_parallel,
    threshold,
):
    bnb = pytest.importorskip("bitsandbytes")
    args = OmegaConf.create(
        {
            "models": {
                "weight_act_quant": {
                    "rules": [
                        {
                            "regex": ".*",
                            "weight_type": "llmint8",
                            "act_type": "llmint8",
                            "weight_kwargs": {
                                "has_fp16_weights": keep_fp16,
                                "threshold": threshold,
                            },
                        }
                    ]
                },
                "backend_config": {"rules": []},
            },
            "infer": {
                "fuse_shared_experts": False,
                "process_group_timeout_seconds": None,
            },
            "keep_dtype_in_checkpoint": False,
        }
    )
    set_global_args(args, need_ensure=False, need_preprocess=False)
    size, rank = tp_world
    if IN_FEATURES % size or OUT_FEATURES % size:
        pytest.skip("Projection width must be divisible by the TP size")
    group = CommGroup([list(range(size))], rank, enable_custom_allreduce=False)
    monkeypatch.setattr("chitu.models.model.get_tp_group", lambda: group)

    generator = torch.Generator().manual_seed(125)
    weight = torch.randn(
        OUT_FEATURES, IN_FEATURES, generator=generator, dtype=torch.float16
    )
    weight[:, : IN_FEATURES // 2] *= 0.125
    source = {"weight": weight}
    if has_bias:
        source["bias"] = torch.randn(
            OUT_FEATURES, generator=generator, dtype=torch.float16
        )
    reference = (
        bnb.nn.Linear8bitLt(
            IN_FEATURES,
            OUT_FEATURES,
            bias=has_bias,
            has_fp16_weights=keep_fp16,
            threshold=threshold,
        )
        .half()
        .eval()
    )
    reference.load_state_dict(source)
    reference.cuda()
    checkpoint = reference.state_dict() if prequantized else source
    # Keep a full, unsharded layer independent of TP checkpoint conversion.
    tp1 = LLMInt8Linear(
        IN_FEATURES,
        OUT_FEATURES,
        has_bias,
        weight_kwargs={"has_fp16_weights": keep_fp16, "threshold": threshold},
    )
    tp1.load_state_dict(checkpoint, strict=True)
    tp1.cuda().eval()
    with torch.device("meta"):
        model = _Projections(args.models, group, has_bias, input_is_parallel)
    model.load_state_dict_parallel(
        {
            f"{name}.{key}": value
            for name in ("q_proj", "o_proj")
            for key, value in checkpoint.items()
        },
        strict=True,
        assign=True,
    )
    model.cuda()
    if not keep_fp16:
        scales = reference.state_dict()["SCB"]
        assert torch.equal(model.q_proj.SCB, scales.chunk(size)[rank])
        assert torch.equal(model.o_proj.SCB, scales)

    for dtype in (torch.float16, torch.bfloat16):
        x = torch.randn(64, IN_FEATURES, generator=generator, dtype=dtype).cuda()
        # A 64 x 36 correction can select different addmm algorithms at
        # output widths 1536 and 3072. Spread the outliers across shards.
        x[0, ::31], x[1, 512], x[2, -17] = 8, -9, 10
        expected = tp1(x)
        _assert_same_bits(expected, reference(x.half()).to(dtype))
        local = x.chunk(size, dim=-1)[rank] if input_is_parallel else x
        _assert_same_bits(model.q_proj(x), expected)
        _assert_same_bits(model.o_proj(local), expected)

        if size > 1:
            model.q_proj.gather_output = False
            _assert_same_bits(model.q_proj(x), expected.chunk(size, dim=-1)[rank])
            model.q_proj.gather_output = True
            reduced = model.o_proj(local, dst=size - 1)
            if rank == size - 1:
                _assert_same_bits(reduced, expected)
            _assert_deferred_reduction_matches(model.o_proj, local, expected, group)

    # Exercise a non-contiguous, outlier-free input and the exact threshold.
    x = torch.zeros(IN_FEATURES, 3, device="cuda", dtype=torch.float16).t()
    for peak in (1.0, 6.0):
        x[1, -1] = peak
        expected = tp1(x)
        _assert_same_bits(expected, reference(x.contiguous()))
        _assert_same_bits(model.q_proj(x), expected)
        local = x.chunk(size, dim=-1)[rank] if input_is_parallel else x
        _assert_same_bits(model.o_proj(local), expected)
        if size > 1:
            _assert_deferred_reduction_matches(model.o_proj, local, expected, group)
    if size > 1:
        _assert_same_bits(model.o_proj(local[:0]), expected[:0])
        _assert_same_bits(model.q_proj(x[:0]), expected[:0])


@torch.no_grad()
def test_row_parallel_shard_alignment(tp_world):
    size, rank = tp_world
    if size not in (2, 4):
        pytest.skip("Exercise a shard whose input width is not divisible by four")
    set_global_args(
        OmegaConf.create({"infer": {"process_group_timeout_seconds": None}}),
        need_ensure=False,
        need_preprocess=False,
    )
    group = CommGroup([list(range(size))], rank, enable_custom_allreduce=False)
    # 4100 is aligned for TP1, but 2050 and 1025 both trigger a float fallback.
    width = 4100
    full = LLMInt8Linear(width, 128, False).cuda()
    full.weight.fill_(127)
    full.SCB.fill_(1.0)
    local = RowParallelLinear(
        width,
        128,
        False,
        input_is_parallel=True,
        tp_group=group,
        base_linear_class=LLMInt8Linear,
        checkpoint_prefix="o_proj",
    ).cuda()
    local.weight.copy_(full.weight.chunk(size, dim=1)[rank])
    local.SCB.copy_(full.SCB)
    x = torch.ones(4, width, device="cuda", dtype=torch.float16)
    x[0, 0] = 8
    _assert_same_bits(local(x.chunk(size, dim=-1)[rank]), full(x))
