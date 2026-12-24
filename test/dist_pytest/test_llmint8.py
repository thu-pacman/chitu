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
from chitu.tensor_parallel import ColumnParallelLinear, RowParallelLinear

IN_FEATURES = 1024
OUT_FEATURES = 3072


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


@pytest.mark.parametrize(
    "prequantized,keep_fp16", [(True, False), (False, False), (False, True)]
)
@pytest.mark.parametrize("has_bias,input_is_parallel", [(True, True), (False, False)])
@pytest.mark.parametrize("threshold", [0.0, 6.0])
@torch.no_grad()
def test_llmint8_tensor_parallel(
    monkeypatch, prequantized, keep_fp16, has_bias, input_is_parallel, threshold
):
    bnb = pytest.importorskip("bitsandbytes")
    if not torch.cuda.is_available() or "LOCAL_RANK" not in os.environ:
        pytest.skip("Run with torchrun on CUDA")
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
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if not dist.is_initialized():
        auto_set_ib_envs()
        dist.init_process_group("nccl")
    size, rank = dist.get_world_size(), dist.get_rank()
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
        expected = reference(x.half()).to(dtype).view(torch.int16)
        local = x.chunk(size, dim=-1)[rank] if input_is_parallel else x
        column = model.q_proj(x)
        row = model.o_proj(local)
        assert torch.equal(column.contiguous().view(torch.int16), expected)
        assert torch.equal(row.view(torch.int16), expected)
