# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import hydra
import pytest
import torch

from chitu.attn_backend.flash_mla_backend import FlashMLABackend
from chitu.batched_seq_len import BatchedSeqLenDelta
from chitu.distributed import parallel_state
from chitu.distributed.partition import compute_layer_dist_in_pp
from chitu.kv_cache.providers.deepseek_v4 import build_deepseek_v4_cache_managers
from chitu.models.registry import ModelType
from chitu.models.deepseek_v41_engram import Engram, HistoryIndices, NgramHash
from chitu.models.model_deepseek_v41 import (
    Compressor,
    RuntimeContext,
    TransformerDeepSeekV41,
    candidate_blocks,
)
from chitu.ops.deepseek_v4_decode_plan import apply_per_position
from chitu.ops.indexer_score_bf16 import bf16_index_score_paged_kv
from chitu.ops.mhc import mhc_pre_torch
from chitu.ops.quant.blockfp4.convert import fp4_rtn
from chitu.optdep import triton
from chitu.utils import get_config_dir_path

cuda = pytest.mark.skipif(
    not (triton and torch.cuda.is_available()), reason="Requires CUDA Triton"
)


def _delta(old, new):
    return BatchedSeqLenDelta(old, new, device="cpu", max_total_delta_len=sum(new))


def test_pp_keeps_dspark_and_shared_kv_on_last_stage(monkeypatch):
    args = SimpleNamespace(
        models=SimpleNamespace(
            type=ModelType.DEEPSEEK_V41, n_layers=40, candidate_source_layer=20
        ),
        infer=SimpleNamespace(mtp_size=1, pp_layer_partition=None),
    )
    monkeypatch.setattr("chitu.distributed.partition.get_global_args", lambda: args)
    assert compute_layer_dist_in_pp(2) == [20, 20]
    args.infer.mtp_size = 3
    assert compute_layer_dist_in_pp(2) == [20, 21]
    args.infer.pp_layer_partition = [21, 20]
    with pytest.raises(ValueError, match="pp_layer_partition"):
        compute_layer_dist_in_pp(2)


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_pd_requires_matching_history_width(monkeypatch, role):
    monkeypatch.setattr("chitu.global_vars.get_multi_inst_ids_by_role", lambda _: [1])
    monkeypatch.setattr(
        "chitu.global_vars.get_multi_inst_config",
        lambda _: SimpleNamespace(infer=SimpleNamespace(mtp_size=1)),
    )
    args = SimpleNamespace(
        models=SimpleNamespace(type=ModelType.DEEPSEEK_V41),
        infer=SimpleNamespace(cache_type="paged", dcp_size=1, mtp_size=3),
        multi_inst=SimpleNamespace(role=role),
    )
    with pytest.raises(ValueError, match="matching mtp_size"):
        build_deepseek_v4_cache_managers(args, FlashMLABackend)


@pytest.fixture
def dp_ep_args(monkeypatch):
    with hydra.initialize_config_dir(
        version_base=None, config_dir=get_config_dir_path()
    ):
        args = hydra.compose(
            config_name="serve_config",
            overrides=[
                "models=DeepSeek-V4.1-Flash-1214",
                "infer.op_impl=cpu",
                "infer.cache_type=paged",
                "infer.attn_type=flash_mla",
                "infer.max_batch_size=9",
                "infer.max_seq_len=1024",
                "infer.prefill_chunk_size=2048",
                "infer.enable_prefix_caching=false",
                "infer.dp_size=8",
                "infer.ep_size=8",
            ],
        )
    monkeypatch.setattr("chitu.global_vars._GLOBAL_ARGS", args)
    return args


def test_dp_ep_cache_ownership(dp_ep_args, monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    bundle = build_deepseek_v4_cache_managers(dp_ep_args, FlashMLABackend)
    # Nine requests on eight ranks require two local slots, even on the last rank.
    assert len(bundle.cache_managers) == 8
    assert len(bundle.cache_dict) == 5
    for rank, managers in enumerate(bundle.cache_managers):
        assert set(managers) == {"main", "compressed_1", "compressed_2"}
        for cache in bundle.cache_dict.values():
            manager = managers[cache.manager_name]
            assert manager.dp_rank == rank
            assert manager.num_hot_req == 2
            assert cache.num_blocks == manager.num_blocks


@pytest.mark.parametrize(
    "override, reason",
    [
        ({"ep_size": 1}, "DP = EP"),
        ({"dp_size": 1, "tp_size": 8}, "DP = EP"),
        ({"tp_size": 2}, "TP = PP"),
        ({"pp_size": 2}, "TP = PP"),
        ({"pcp_size": 2}, "Prefill CP"),
        ({"mtp_size": 3}, "DSpark"),
    ],
)
def test_dp_ep_unsupported_modes(dp_ep_args, override, reason):
    dp_ep_args.infer.update(override)
    with pytest.raises(NotImplementedError, match=reason):
        build_deepseek_v4_cache_managers(dp_ep_args, FlashMLABackend)


@pytest.mark.parametrize("tp,dp", [(1, 1), (1, 8), (4, 1), (4, 2)])
@pytest.mark.parametrize("rows", [3, 30, 32])
def test_engram_table_shards(monkeypatch, tp, dp, rows):
    # The projection stays TP-only. Exercise the checkpoint and lookup paths
    # without instantiating its quantized kernels.
    monkeypatch.setattr(
        "chitu.models.deepseek_v41_engram.ColumnParallelLinear",
        lambda *args, **kwargs: torch.nn.Identity(),
    )
    model = TransformerDeepSeekV41.__new__(TransformerDeepSeekV41)
    model.mtp_size = 1
    args = SimpleNamespace(
        engram_layer_ids=[1],
        engram_num_embeddings=[rows],
        engram_head_dim=64,
        engram_max_ngram_size=2,
        engram_n_heads=1,
        norm_eps=1e-6,
        dim=8,
        hc_mult=2,
    )
    weight = (
        torch.arange(1, rows + 1).float()[:, None].repeat(1, 64).to(torch.float8_e4m3fn)
    )
    scale = (torch.arange(rows * 2) % 3 + 126).to(torch.uint8).view(rows, 2)
    ids = torch.arange(rows).view(-1, 1)
    parts = []
    for rank in range(tp if tp > 1 else dp):
        monkeypatch.setattr(
            parallel_state,
            "_TP_GROUP",
            SimpleNamespace(group_size=tp, rank_in_group=rank % tp),
        )
        monkeypatch.setattr(
            parallel_state,
            "_DP_GROUP",
            SimpleNamespace(group_size=dp, rank_in_group=rank % dp),
        )
        layer = Engram(1, args)
        assert (layer.dp_group is not None) == (tp == 1 and dp > 1)
        state = model._normalize_hf_state_dict_keys(
            {
                "model.layers.1.engram.embed.weight": weight,
                "model.layers.1.engram.embed.weight_scale_inv": scale,
            }
        )
        layer.table.load_state_dict(
            {
                "weight": state["layers.1.engram.table.weight"],
                "scale": state["layers.1.engram.table.scale"],
            }
        )
        parts.append(layer._lookup_local(ids, torch.float32).squeeze(1))
    scales = torch.exp2(scale.float() - 127).repeat_interleave(32, dim=1)
    torch.testing.assert_close(sum(parts), weight.float() * scales)


def test_engram_ragged_history(monkeypatch):
    monkeypatch.setattr(
        "chitu.models.deepseek_v41_engram.compressed_token_map",
        lambda _: list(range(8)),
    )
    args = SimpleNamespace(
        engram_max_ngram_size=4,
        engram_pad_id=2,
        engram_compressed_vocab_size=8,
        engram_layer_ids=[1, 14],
        engram_num_embeddings=[25874, 30058],
        engram_vocab_size=1000,
        engram_n_heads=8,
    )
    state = NgramHash(args, None, 3, "cpu")

    def run(tokens, slots, old, new):
        delta = _delta(old, new)
        return state(
            torch.tensor(tokens), HistoryIndices(torch.tensor(slots), delta, 1), delta
        )

    full = run([3, 4, 5, 6, 1, 7, 0, 6], [0, 1], [0, 0], [5, 3])
    first = run([3, 4, 5, 7], [2, 1], [0, 0], [3, 1])
    second = run([0, 6, 6], [1, 2], [1, 3], [3, 4])
    third = run([1], [2], [4], [5])
    torch.testing.assert_close(first, full[[0, 1, 2, 5]])
    torch.testing.assert_close(second, full[[6, 7, 3]])
    torch.testing.assert_close(third, full[4:5])
    torch.testing.assert_close(run([7], [2], [0], [1]), full[5:6])


@pytest.mark.parametrize("accepted", [1, 2, 3, 4, 5, 6])
def test_partial_verify_restores_per_request_history(accepted):
    # Both the compressor and Engram select state from the accepted prefix.
    width = 6
    state = torch.full((2, width, 2), -1, dtype=torch.int64)
    prefix = _delta([0, 0], [129, 3])
    slots = torch.tensor([0, 1])
    rows = torch.arange(132 * 2).view(132, 2)
    HistoryIndices(slots, prefix, width).save(state, rows)
    delta = _delta([3, 129], [9, 135])
    delta.is_decode_stage = True
    ctx = RuntimeContext()
    ctx.begin(delta, slots.flip(0), torch.empty(12, 4, 8), width)
    ctx.prepare_window(4, 16)
    assert ctx.query_starts.tolist() == list(range(3, 9)) + list(range(129, 135))
    assert ctx.seq_ids.tolist() == [0, 1]
    assert ctx.verify_width == width

    def check_step(rows, optional):
        assert optional is None
        assert rows.shape == (2,)
        assert rows[1] - rows[0] == 126
        return rows

    torch.testing.assert_close(
        apply_per_position(check_step, ctx.verify_width, ctx.query_starts, None),
        ctx.query_starts,
    )
    for i, pos in enumerate(ctx.query_starts.tolist()):
        assert ctx.indices[i, 0].tolist() == [(pos - j) % 16 for j in (3, 2, 1, 0)]
    verify = ctx.history
    torch.testing.assert_close(verify.read(state), rows[[131, 128]])
    verify.save(state, rows[:12])
    starts = [129 + accepted, 3 + (7 - accepted)]
    delta = _delta(starts, [n + width for n in starts])
    delta.is_decode_stage = True
    after = HistoryIndices(slots, delta, width)
    torch.testing.assert_close(after.read(state), rows[[5 + accepted, 6 - accepted]])


@pytest.mark.parametrize("ratio", [1, 2])
def test_initial_prefill_indices_do_not_cross_requests(ratio):
    lengths = [3, 5, 1]
    total = sum(lengths)
    ctx = RuntimeContext()
    ctx.begin(
        _delta([0, 0, 0], lengths),
        torch.tensor([2, 0, 1]),
        torch.empty(total, 4, 8),
    )
    ctx.prepare_window(2, 4)
    assert ctx.write_mask.tolist() == [
        False,
        True,
        True,
        False,
        False,
        False,
        True,
        True,
        True,
    ]

    columns = torch.arange(max(lengths) // ratio)
    selected = torch.where(columns < (ctx.positions[:, None] + 1) // ratio, columns, -1)
    ctx.select(selected, ratio)
    start = 0
    for length in lengths:
        for pos in range(length):
            window = list(range(start + max(0, pos - 1), start + pos + 1))
            latent = [total + start + i for i in range(ratio - 1, pos + 1, ratio)]
            row = ctx.indices[start + pos]
            expected = window + latent
            assert row.tolist() == expected + [-1] * (len(row) - len(expected))
        start += length


def test_draft_window_excludes_rejected_rows_and_other_requests():
    ctx = RuntimeContext()
    ctx.begin_draft(
        torch.empty(6, 4, 8),
        starts=torch.tensor([2, 10]),
        slots=torch.tensor([1, 0]),
        size=3,
        window_size=4,
        capacity=8,
    )
    assert ctx.positions.tolist() == [2, 3, 4, 10, 11, 12]
    assert ctx.window_positions.tolist() == [[0, 1, 2, 3], [6, 7, 0, 1]]
    # All queries see the entire noise block and only their own committed prefix.
    assert (
        ctx.indices.tolist() == [[0, 1, 2, 3, 4, -1, -1]] * 3 + [list(range(7, 14))] * 3
    )


def test_candidate_blocks_pin_partial_and_mask_unreachable():
    scores = torch.tensor(
        [
            [5.0, 4.0, 8.0, 3.0, 1.0],
            [2.0, -torch.inf, -torch.inf, -torch.inf, -torch.inf],
        ]
    )
    keep = candidate_blocks(scores, torch.tensor([[5], [1]]), count=2, block_size=2)
    assert keep.tolist() == [
        [False, False, True, True, True],
        [True, True, False, False, False],
    ]


def test_compressor_odd_chunks_and_slot_reordering():
    args = SimpleNamespace(dim=4, head_dim=4, norm_eps=1e-20)
    compressor = Compressor(args, 2)
    compressor.norm = torch.nn.Identity()
    compressor.wkv.weight.data.copy_(torch.eye(4))
    compressor.wgate.weight.data.copy_(torch.eye(4) * 0.25)
    x = torch.arange(24, dtype=torch.float32).reshape(6, 4) / 10
    window = SimpleNamespace(
        kv={
            key: torch.zeros(3, 2, 4)
            for key in ("pending_kv_state", "pending_score_state")
        }
    )

    def run(tokens, slots, old, new):
        ctx = RuntimeContext()
        ctx.begin(_delta(old, new), torch.tensor(slots), tokens)
        return compressor(tokens, ctx, window)

    first = run(x[[0, 1, 2, 4]], [1, 2], [0, 0], [3, 1])
    second = run(x[[5, 3]], [2, 1], [1, 3], [2, 4])
    pairs = x.view(3, 2, 4)
    expected = (pairs * (pairs * 0.25).softmax(1)).sum(1)
    torch.testing.assert_close(torch.stack([first[1], second[1], second[0]]), expected)


@cuda
@pytest.mark.parametrize("impl", ["auto", "torch"])
@pytest.mark.parametrize("heads", [4, 8, 16])
def test_paged_score_small_tp_heads(heads, impl):
    # The op computes in BF16, like the official reference inference, so its
    # result differs from this FP32 reference by BF16 rounding. The score is
    # a weighted sum over heads whose terms mostly cancel. Near a zero
    # result, the terms' rounding errors do not cancel with them: the errors
    # remain while the result approaches zero, so the relative error is
    # unbounded (a 0.05 result can carry 0.04 of rounding). The comparison
    # therefore relies on the atol, not the rtol. The test is seeded so the
    # error is deterministic, and the atol is set just above the measured
    # error.
    torch.manual_seed(0)
    q = torch.randn(3, 1, heads, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(3, heads, device="cuda")
    kv = torch.randn(4, 128, 128, device="cuda", dtype=q.dtype)
    table = torch.tensor([[3, 1], [0, -1], [2, -1]], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([[155], [0], [11]], device="cuda", dtype=torch.int32)
    result = bf16_index_score_paged_kv(q, weights, kv, table, lengths, 200, impl=impl)
    for i, n in enumerate([155, 0, 11]):
        keys = kv[table[i].long()].flatten(0, 1)[:n].float()
        expected = weights[i] @ (q[i, 0].float() @ keys.T).relu()
        torch.testing.assert_close(result[i, :n], expected, rtol=1e-2, atol=1.0)
        assert result[i, n:].isneginf().all()


@cuda
@pytest.mark.parametrize("fp4,group", [(True, 16), (True, 32), (False, 32)])
def test_activation_training_quantization(fp4, group):
    from chitu.ops.triton_ops.deepseek_v41 import quantize_activation_

    generator = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(33, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
    x[0].zero_()
    # Exercise midpoint ties for every E4M3 mantissa, including non-power-of-two scales.
    ties = x.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
    scales = torch.arange(8, 16, device=x.device) / 8
    x[1:9, :group] = 0
    x[1:9, :8] = ties * scales[:, None]
    groups = x.float().reshape(-1, group)
    amax = groups.abs().amax(-1, keepdim=True)
    if group == 16:
        scale = (amax / 6).clamp_min(2**-9).to(torch.float8_e4m3fn).float()
    else:
        scale = (
            (amax.clamp_min(6 * 2**-126 if fp4 else 1e-4) / (6 if fp4 else 448))
            .log2()
            .ceil()
            .exp2()
        )
    values = groups / scale
    quant = (
        fp4_rtn(values.abs()) * values.sign()
        if fp4
        else values.to(torch.float8_e4m3fn).float()
    )
    expected = (quant * scale).reshape_as(x).bfloat16()
    quantize_activation_(x, fp4=fp4, group_size=group)
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


@cuda
def test_delayed_mhc_uses_previous_mix():
    from chitu.ops.triton_ops.mhc import mhc_delayed_pre

    x = torch.randn(7, 4, 5120, dtype=torch.bfloat16, device="cuda")
    fn = torch.randn(24, 4 * 5120, device="cuda") * 0.001
    scale = torch.randn(3, device="cuda")
    base = torch.randn(24, device="cuda")
    previous = torch.zeros(7, 4, device="cuda")
    previous[:, 0] = 1
    pre, post, comb, h = mhc_delayed_pre(x, previous, fn, scale, base, 1e-20, 1e-6, 20)
    expected_post, expected_comb, expected_h = mhc_pre_torch(
        x, fn, scale, base, 1e-20, 1e-6, 1e-6, 2.0, 20
    )
    torch.testing.assert_close(h, x[:, 0])
    torch.testing.assert_close(post, expected_post)
    torch.testing.assert_close(comb, expected_comb)
    torch.testing.assert_close(
        (x.float() * pre[..., None]).sum(1).bfloat16(), expected_h
    )

    # Finishing neighboring requests can switch the next decode to batch one.
    single = mhc_delayed_pre(x[:1], previous[:1], fn, scale, base, 1e-20, 1e-6, 20)
    for grouped, solo in zip((pre, post, comb, h), single):
        torch.testing.assert_close(grouped[:1], solo, atol=0, rtol=0)


@cuda
def test_engram_gate_is_independent_of_verify_batch():
    from chitu.ops.triton_ops.deepseek_v41 import engram_gate

    n, hc, dim = 12, 4, 5120
    x = torch.randn(n, hc, dim, device="cuda", dtype=torch.bfloat16)
    # TP all-gather returns a transposed view.
    kv = torch.randn((hc + 1) * dim, n, device="cuda", dtype=x.dtype).t()
    q, k = torch.randn(2, hc, dim, device="cuda", dtype=x.dtype)
    eps = 1e-20
    actual = engram_gate(x, kv, q, k, eps)
    for count in (1, 2, 4, 6):
        partial = engram_gate(x[:count], kv[:count], q, k, eps)
        torch.testing.assert_close(partial, actual[:count], atol=0, rtol=0)

    key, value = kv.float().split([hc * dim, dim], -1)
    query = torch.nn.functional.rms_norm(x.float(), (dim,), eps=eps) * q.float()
    key = torch.nn.functional.rms_norm(key.view_as(x), (dim,), eps=eps) * k.float()
    dot = (query * key).sum(-1, keepdim=True) * dim**-0.5
    gate = torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot).sigmoid()
    expected = x.float() + gate * value[:, None]
    torch.testing.assert_close(actual.float(), expected, rtol=0.005, atol=1e-4)
