# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""Check Engram DP lookup against an unsharded table, including idle ranks."""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from chitu.cp_utils import NoOpCPContext
from chitu.device_type import is_ascend_910b
from chitu.distributed import parallel_state
from chitu.distributed.comm_group import CommGroup
from chitu.distributed.infiniband import auto_set_ib_envs
from chitu.models.deepseek_v41_engram import Engram
from chitu.models.model_deepseek_v41 import TransformerDeepSeekV41


@pytest.mark.skipif(is_ascend_910b(), reason="Engram requires FP8 table lookups")
def test_engram_dp_lookup(monkeypatch):
    size = (
        dist.get_world_size()
        if dist.is_initialized()
        else int(os.getenv("WORLD_SIZE", "1"))
    )
    if size < 2:
        pytest.skip("Run with torchrun and at least two ranks")
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        # CommGroup's initialization barrier passes a CUDA device index.
        monkeypatch.setattr(CommGroup, "barrier", lambda self: dist.barrier())
    if not dist.is_initialized():
        if device.type == "cuda":
            auto_set_ib_envs()
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    rank = dist.get_rank()
    group = CommGroup([list(range(size))], rank, enable_custom_allreduce=False)
    monkeypatch.setattr(parallel_state, "_DP_GROUP", group)
    monkeypatch.setattr(parallel_state, "_TP_GROUP", None)
    monkeypatch.setattr(
        "chitu.models.deepseek_v41_engram.ColumnParallelLinear",
        lambda *args, **kwargs: torch.nn.Identity(),
    )
    model = TransformerDeepSeekV41.__new__(TransformerDeepSeekV41)
    torch.nn.Module.__init__(model)
    model.pp_stage = 0
    model.mtp_size = 1
    model.ep_size = size
    model.max_batch_size_per_dp = 4
    model.cp_context = NoOpCPContext()
    model.dummy_input = torch.empty(0, 8, dtype=torch.bfloat16, device=device)
    model.graph_dummy_output = model.dummy_input
    model.hash_ngrams = SimpleNamespace(
        offsets=torch.zeros(2, 2, dtype=torch.long, device=device)
    )
    args = SimpleNamespace(
        engram_layer_ids=[1, 2],
        engram_num_embeddings=[2 * size - 1, 2 * size + 1],
        engram_head_dim=32,
        engram_max_ngram_size=2,
        engram_n_heads=2,
        norm_eps=1e-6,
        dim=8,
        hc_mult=2,
    )

    # A real collective in place of the experts checks the order on idle ranks.
    def ffn(x):
        dist.all_reduce(x.new_ones(1))

    model.layers = []
    tables = []
    for layer_id, rows in zip(args.engram_layer_ids, args.engram_num_embeddings):
        layer = Engram(layer_id, args).to(device)
        table = torch.arange(1, rows + 1, device=device).float()[:, None].repeat(1, 32)
        layer.table["weight"].copy_(table[layer.start : layer.end])
        layer.table["scale"].fill_(127)
        model.layers.append(SimpleNamespace(engram=layer, ffn=ffn))
        tables.append(table.to(torch.float8_e4m3fn).to(torch.bfloat16))

    if device.type == "cpu":
        # Gloo requires equal all-gather sizes. Broadcast each rank's slice
        # separately to exercise the same uneven layout as NCCL.
        def gather_uneven(outputs, local, group):
            outputs[rank].copy_(local)
            for src, part in enumerate(outputs):
                if part.numel():
                    dist.broadcast(part, src, group=group)

        monkeypatch.setattr(dist, "all_gather", gather_uneven)

    for decode, n, expected_rows in [
        (False, int(rank != 0), size),
        (False, 1024 if rank == 0 else 0, 1024 * size),
        (False, 2048 if rank == 0 else 0, 2048),
        (False, 2048 if rank == size - 1 else 0, 2048),
        (False, 1024 if rank == 0 else 2048, 2048 * size - 1024),
        (False, 3 if rank == 0 else 2048, 3 + 2048 * (size - 1)),
        (False, 2048 - int(rank == 0), 2048 * size),
        (True, int(rank == 0), 4 * size),
        (False, 0, 0),
        (True, 4, 4 * size),
    ]:
        if not n:
            if decode:
                assert model.empty_decode() is model.graph_dummy_output
            else:
                assert model.empty_prefill() is None
            continue
        # Read opposite ends of each table, including rows owned by idle peers.
        positions = torch.arange(n, device=device) + rank
        pairs = torch.stack((positions, positions - 1), dim=1)
        ids = torch.stack([pairs % rows for rows in args.engram_num_embeddings], dim=1)
        hashes = model._gather_hashes(ids, decode=decode)
        assert hashes.ids.shape == (expected_rows, 2, 2)
        x = model.dummy_input.new_empty((n, 8))
        for i, layer in enumerate(model.layers):
            actual = layer.engram.lookup(hashes, x)
            layer.ffn(x)
            torch.testing.assert_close(
                actual, tables[i][ids[:, i]].flatten(1), rtol=0, atol=0
            )
