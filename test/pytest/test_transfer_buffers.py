# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for TransferBuffers, static TransferPlan, and create_transfer_plan().

These tests do NOT require CUDA — they use CPU tensors and verify
the static-plan generation and numpy-based sort/merge algorithms.
"""

import pytest
import torch
import numpy as np

from chitu.distributed.pd_disaggregation.kv_transfer.transfer_buffers import (
    TransferBuffers,
)
from chitu.distributed.pd_disaggregation.kv_transfer.transfer_plan import (
    TransferPlanPerRank,
    TransferPlan,
    create_transfer_plan,
)
from chitu.distributed.pd_disaggregation.kv_transfer.static_transfer_plan import (
    StaticTransferPlan,
    StaticTransferPlanPerCache,
    sort_and_merge,
    generate_transfer_addrs,
)

# =============================================================================
# TransferBuffers
# =============================================================================


class TestTransferBuffers:
    def test_empty(self):
        assert not TransferBuffers().cache_block_ids

    def test_serialization_roundtrip(self):
        bufs = TransferBuffers()
        bufs.cache_block_ids["main"] = np.array([1, 2, 3], dtype=np.int32)
        bufs.cache_block_ids["linear"] = np.array([4, 5], dtype=np.int32)
        serialized = bufs.to_msgpackable()
        restored = TransferBuffers.from_msgpackable(serialized)
        assert not restored.sequence_page_indices
        assert "main" in restored.cache_block_ids
        assert "linear" in restored.cache_block_ids
        assert list(restored.cache_block_ids["main"]) == [1, 2, 3]
        assert list(restored.cache_block_ids["linear"]) == [4, 5]

    def test_bool(self):
        bufs = TransferBuffers()
        assert not bufs
        bufs.cache_block_ids["main"] = np.array([1], dtype=np.int32)
        assert bufs


# =============================================================================
# TransferPlanPerRank
# =============================================================================


class TestTransferPlanPerRank:
    def test_create(self):
        p = TransferPlanPerRank(
            ptrs=np.array([100, 200], dtype=np.int64),
            lengths=np.array([64, 128], dtype=np.int64),
            remote_ptrs=np.array([300, 400], dtype=np.int64),
        )
        assert list(p.ptrs) == [100, 200]
        assert list(p.lengths) == [64, 128]
        assert list(p.remote_ptrs) == [300, 400]


# =============================================================================
# TransferPlan — execution
# =============================================================================


class MockEngine:
    def __init__(self):
        self.calls = []

    def batch_transfer_async_write(self, sid, ptrs, rptrs, lengths):
        self.calls.append((sid, ptrs, rptrs, lengths))
        return 1

    def get_batch_transfer_status(self, batch_ids):
        return 0


class TestTransferPlan:
    def test_execute_send(self):
        eng = MockEngine()
        plan = TransferPlan(
            plans={
                "s1": TransferPlanPerRank(
                    ptrs=np.array([100], dtype=np.int64),
                    lengths=np.array([64], dtype=np.int64),
                    remote_ptrs=np.array([200], dtype=np.int64),
                ),
            }
        )
        plan.execute_send(eng)
        assert len(eng.calls) == 1
        assert eng.calls[0][0] == "s1"

    def test_total_bytes(self):
        plan = TransferPlan(
            plans={
                "s1": TransferPlanPerRank(
                    ptrs=np.array([100, 300], dtype=np.int64),
                    lengths=np.array([64, 128], dtype=np.int64),
                    remote_ptrs=np.array([200, 400], dtype=np.int64),
                ),
            }
        )
        assert plan.total_bytes_per_session() == {"s1": 192}


# =============================================================================
# sort_and_merge
# =============================================================================


class TestSortAndMergeNumpy:
    def test_single_entry(self):
        src = np.array([100], dtype=np.int64)
        dst = np.array([200], dtype=np.int64)
        s, d, l = sort_and_merge(src, dst, np.full(len(src), 64, dtype=np.int64))
        assert list(s) == [100]
        assert list(d) == [200]
        assert list(l) == [64]

    def test_empty(self):
        s, d, l = sort_and_merge(
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
        )
        assert len(s) == 0
        assert len(d) == 0
        assert len(l) == 0

    def test_no_merge_non_contiguous(self):
        src = np.array([100, 300, 500], dtype=np.int64)
        dst = np.array([200, 400, 600], dtype=np.int64)
        s, d, l = sort_and_merge(src, dst, np.full(len(src), 64, dtype=np.int64))
        assert list(s) == [100, 300, 500]
        assert list(d) == [200, 400, 600]
        assert list(l) == [64, 64, 64]

    def test_merge_contiguous(self):
        src = np.array([100, 164, 228], dtype=np.int64)
        dst = np.array([200, 264, 328], dtype=np.int64)
        s, d, l = sort_and_merge(src, dst, np.full(len(src), 64, dtype=np.int64))
        assert list(s) == [100]
        assert list(d) == [200]
        assert list(l) == [192]  # 3 * 64

    def test_sort_by_dst(self):
        src = np.array([228, 100, 164], dtype=np.int64)
        dst = np.array([328, 200, 264], dtype=np.int64)
        s, d, l = sort_and_merge(src, dst, np.full(len(src), 64, dtype=np.int64))
        assert list(s) == [100]
        assert list(d) == [200]
        assert list(l) == [192]

    def test_mixed_contiguous_and_not(self):
        src = np.array([100, 164, 500, 564], dtype=np.int64)
        dst = np.array([200, 264, 700, 764], dtype=np.int64)
        s, d, l = sort_and_merge(src, dst, np.full(len(src), 64, dtype=np.int64))
        assert list(s) == [100, 500]
        assert list(d) == [200, 700]
        assert list(l) == [128, 128]


# =============================================================================
# generate_transfer_addrs
# =============================================================================


class TestGenerateTransferAddrs:
    def _make_plan(self, src_base, dst_base, buf_sz=128):
        return StaticTransferPlanPerCache(
            src_base_ptrs=np.array(src_base, dtype=np.int64),
            dst_base_ptrs=np.array(dst_base, dtype=np.int64),
            src_block_stride=256,
            dst_block_stride=256,
            buffer_size=buf_sz,
        )

    def test_single_layer_single_block(self):
        plan = self._make_plan([1000], [2000])
        src_ids = np.array([0], dtype=np.int32)
        dst_ids = np.array([5], dtype=np.int32)
        s, d = generate_transfer_addrs(plan, src_ids, dst_ids)
        assert len(s) == 1
        assert s[0] == 1000
        assert d[0] == 2000 + 5 * 256

    def test_two_layers_two_blocks(self):
        plan = self._make_plan([1000, 10000], [2000, 20000])
        src_ids = np.array([0, 2], dtype=np.int32)
        dst_ids = np.array([1, 3], dtype=np.int32)
        s, d = generate_transfer_addrs(plan, src_ids, dst_ids)
        assert len(s) == 4
        assert s[0] == 1000
        assert s[1] == 1000 + 2 * 256
        assert s[2] == 10000
        assert s[3] == 10000 + 2 * 256


# =============================================================================
# create_transfer_plan  (static path)
# =============================================================================


class TestCreateTransferPlan:
    def _make_plan(self, src_base, dst_base, buf_sz=128):
        return StaticTransferPlanPerCache(
            src_base_ptrs=np.array(src_base, dtype=np.int64),
            dst_base_ptrs=np.array(dst_base, dtype=np.int64),
            src_block_stride=256,
            dst_block_stride=256,
            buffer_size=buf_sz,
        )

    def test_single_cache_single_block(self):
        plan = StaticTransferPlan(
            per_session={
                "s1": {
                    "main": self._make_plan([1000], [2000], buf_sz=256),
                }
            }
        )
        send = TransferBuffers()
        send.cache_block_ids["main"] = np.array([0, 1], dtype=np.int32)
        recv = TransferBuffers()
        recv.cache_block_ids["main"] = np.array([5, 6], dtype=np.int32)

        result = create_transfer_plan(plan, send, {"s1": recv})
        assert "s1" in result.plans
        p = result.plans["s1"]
        assert p.lengths[0] == 512  # 2 × 256

    @pytest.mark.parametrize(
        "first_page, source_count, dst_pages",
        [(0, 5, [1, 4]), (4, 5, [5, 8]), (4, 0, [])],
    )
    def test_owner_page_alignment(self, first_page, source_count, dst_pages):
        plan = StaticTransferPlan(
            per_session={
                "owner-2": {
                    "main": StaticTransferPlanPerCache(
                        src_base_ptrs=np.array([1000], dtype=np.int64),
                        dst_base_ptrs=np.array([2000], dtype=np.int64),
                        src_block_stride=100,
                        dst_block_stride=200,
                        buffer_size=16,
                    )
                }
            }
        )
        send = TransferBuffers(
            cache_block_ids={"main": np.arange(10, 10 + source_count, dtype=np.int32)},
            sequence_page_indices={
                "main": np.arange(first_page, first_page + source_count, dtype=np.int32)
            },
        )
        recv = TransferBuffers(
            cache_block_ids={
                "main": np.array([7, 8][: len(dst_pages)], dtype=np.int32)
            },
            sequence_page_indices={"main": np.array(dst_pages, dtype=np.int32)},
        )

        result = create_transfer_plan(plan, send, {"owner-2": recv})
        if not dst_pages:
            assert not result.plans
            return
        per_rank = result.plans["owner-2"]

        # The selected sequence pages map to Prefill physical pages 11 and 14.
        assert per_rank.ptrs.tolist() == [2100, 2400]
        assert per_rank.remote_ptrs.tolist() == [3400, 3600]
        assert per_rank.lengths.tolist() == [16, 16]

    def test_multi_cache(self):
        plan = StaticTransferPlan(
            per_session={
                "s1": {
                    "k": self._make_plan([1000, 2000], [3000, 4000]),
                    "v": self._make_plan([5000], [6000]),
                }
            }
        )
        send = TransferBuffers()
        send.cache_block_ids["k"] = np.array([0], dtype=np.int32)
        send.cache_block_ids["v"] = np.array([0], dtype=np.int32)
        recv = TransferBuffers()
        recv.cache_block_ids["k"] = np.array([1], dtype=np.int32)
        recv.cache_block_ids["v"] = np.array([2], dtype=np.int32)

        result = create_transfer_plan(plan, send, {"s1": recv})
        assert "s1" in result.plans
        p = result.plans["s1"]
        assert len(p.ptrs) >= 2

    def test_missing_session(self):
        plan = StaticTransferPlan(
            per_session={"s1": {"main": self._make_plan([1000], [2000])}}
        )
        send = TransferBuffers()
        send.cache_block_ids["main"] = np.array([0], dtype=np.int32)
        result = create_transfer_plan(plan, send, {})
        assert len(result.plans) == 0

    def test_block_count_mismatch_raises(self):
        plan = StaticTransferPlan(
            per_session={"s1": {"main": self._make_plan([1000], [2000])}}
        )
        send = TransferBuffers()
        send.cache_block_ids["main"] = np.array([0, 1], dtype=np.int32)
        recv = TransferBuffers()
        recv.cache_block_ids["main"] = np.array([3], dtype=np.int32)

        with pytest.raises(AssertionError, match="block count mismatch"):
            create_transfer_plan(plan, send, {"s1": recv})

    def test_empty_cache_block_ids(self):
        plan = StaticTransferPlan(
            per_session={"s1": {"main": self._make_plan([1000], [2000])}}
        )
        send = TransferBuffers()
        send.cache_block_ids["main"] = np.array([], dtype=np.int32)
        recv = TransferBuffers()
        recv.cache_block_ids["main"] = np.array([], dtype=np.int32)

        result = create_transfer_plan(plan, send, {"s1": recv})
        assert len(result.plans) == 0

    def test_cpu_transfer(self):
        """create_transfer_plan with matching CPU tensors."""
        src = torch.zeros(8, dtype=torch.int32)
        dst = torch.zeros(8, dtype=torch.int32)
        src[:] = torch.arange(8, dtype=torch.int32)

        plan = StaticTransferPlan(
            per_session={
                "default": {
                    "main": self._make_plan(
                        [src.data_ptr()], [dst.data_ptr()], buf_sz=32
                    ),
                }
            }
        )
        send = TransferBuffers()
        send.cache_block_ids["main"] = np.array([0], dtype=np.int32)
        recv = TransferBuffers()
        recv.cache_block_ids["main"] = np.array([0], dtype=np.int32)

        eng = _MemTransferEngine()
        create_transfer_plan(plan, send, {"default": recv}).execute_send(eng)
        assert torch.all(dst == src)


# =============================================================================
# Mock engine for CPU memcpy
# =============================================================================

import ctypes


class _MemTransferEngine:
    def register(self, ptr, length):
        pass

    def batch_transfer_async_write(self, session_id, src_ptrs, dst_ptrs, lengths):
        for s, d, l in zip(src_ptrs, dst_ptrs, lengths):
            ctypes.memmove(d, s, l)
        return 1

    def get_batch_transfer_status(self, batch_ids):
        return 0


@pytest.mark.parametrize("prefix_len,width", [(1, 1), (512, 1), (513, 3), (514, 3)])
@pytest.mark.parametrize("decode_stage", [None, 0, 1])
def test_v41_pd_transfer(monkeypatch, prefix_len, width, decode_stage):
    _check_v41_transfer(monkeypatch, prefix_len, width, decode_stage, dp_size=1)


@pytest.mark.parametrize("prefix_len", [127, 128, 129, 255, 256, 257, 1024, 1025, 1026])
def test_v41_dp_ep_transfer(monkeypatch, prefix_len):
    _check_v41_transfer(monkeypatch, prefix_len, 1, None, dp_size=8)


def _check_v41_transfer(monkeypatch, prefix_len, width, decode_stage, dp_size):
    """Cross the window, compressed-page and incomplete-pair boundaries."""
    from pathlib import Path
    from types import SimpleNamespace

    import chitu
    from hydra import compose, initialize_config_dir
    from chitu.attn_backend.flash_mla_backend import FlashMLABackend
    from chitu.backend import Backend
    from chitu.distributed.pd_disaggregation.kv_transfer.cache_info import (
        collect_rank_cache_infos,
        InstanceCacheInfos,
    )
    from chitu.distributed.pd_disaggregation.kv_transfer.decode import KVManagerDecode
    from chitu.distributed.pd_disaggregation.kv_transfer.prefill import KVManagerPrefill
    from chitu.distributed.pd_disaggregation.kv_transfer.static_transfer_plan import (
        build_static_transfer_plan,
    )
    from chitu.distributed.pd_disaggregation.kv_transfer.task_info import TaskInfo
    from chitu.kv_cache.builders import build_cache_managers
    from chitu.kv_cache.providers import register_all_providers

    register_all_providers()
    config_dir = Path(chitu.__file__).resolve().parent / "config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        args = compose(
            config_name="serve_config",
            overrides=[
                "models=DeepSeek-V4.1-Flash-1214",
                "infer.op_impl=cpu",
                "infer.cache_type=paged",
                "infer.attn_type=flash_mla",
                f"infer.mtp_size={width}",
                f"infer.dp_size={dp_size}",
                f"infer.ep_size={dp_size}",
                f"infer.max_batch_size={2*dp_size}",
                "infer.max_seq_len=1536",
                "infer.num_blocks=12",
                "infer.prefill_chunk_size=512",
            ],
        )
    monkeypatch.setattr("chitu.global_vars._GLOBAL_ARGS", args)
    monkeypatch.setattr("chitu.global_vars.get_multi_inst_ids_by_role", lambda _: [1])
    monkeypatch.setattr("chitu.global_vars.get_multi_inst_config", lambda _: args)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(
        "chitu.distributed.parallel_state.get_tp_group",
        lambda: SimpleNamespace(rank_in_group=0, group_size=1),
    )

    def build(role, stage=None):
        args.multi_inst.role = role
        args.infer.pp_size = 1 if stage is None else 2
        monkeypatch.setattr(
            "chitu.kv_cache.utils.get_pp_group",
            lambda: SimpleNamespace(rank_in_group=stage),
        )
        bundle = build_cache_managers(args, FlashMLABackend)
        monkeypatch.setattr(Backend, "cache_dict", bundle.cache_dict)
        main = bundle.cache_dict["main"]
        if stage != 1:
            main.register_slot_state(
                "engram_history", 0, torch.zeros(2, width, 3, dtype=torch.long)
            )
        if width > 1 and stage != 0:
            for i in range(args.models.dspark_n_layers):
                layer = args.models.n_layers + i
                main.register_slot_state(
                    f"dspark.{layer}",
                    layer,
                    torch.zeros(
                        2,
                        args.models.window_size + width,
                        args.models.head_dim,
                        dtype=torch.bfloat16,
                    ),
                )
        return bundle, collect_rank_cache_infos(role)

    sender, local = build("prefill")
    for cache in sender.cache_dict.values():
        cache.block_table["r"] = list(range(cache.max_blocks_per_req))
        cache.tid_to_cached_len["r"] = prefix_len
        for _, tensor, layers in cache.iter_transfer_tensors():
            for i, layer in enumerate(tensor):
                for page in range(layer.size(0)):
                    layer[page].fill_(layers.to_global(i) + page + 1)
    send = object.__new__(KVManagerPrefill).get_send_buffers("r", None)
    receiver, remote = build("decode", decode_stage)
    info = TaskInfo(
        req_id="r",
        prefix_len=prefix_len,
        cache_manager_new_block_ids={
            "main": [1],
            "compressed_1": [5, 4, 3, 2, 1, 0],
            "compressed_2": [3, 2, 1],
        },
    )
    decoder = object.__new__(KVManagerDecode)
    decoder._task_infos = {"r": info}
    recv = decoder.get_recv_buffers("r")
    static = build_static_transfer_plan(
        local, InstanceCacheInfos({"decode": remote.caches})
    )
    plan = create_transfer_plan(StaticTransferPlan(static), send, {"decode": recv})
    assert plan.total_bytes_per_session() == {"decode": info.recv_bytes}
    plan.execute_send(_MemTransferEngine())

    assert local.caches["sliding_window.0"].layer_ids == [0, 1]
    assert local.caches["pending_kv_state.2"].layer_ids == [2, 8, 14]
    assert set(local.caches) >= {
        "engram_history",
        "sliding_window.0",
        "sliding_window.1",
        "sliding_window.2",
        "compressed.1",
        "compressed.2",
        "indexer_compressed.1",
        "indexer_compressed.2",
        "pending_score_state.2",
    }
    assert ("engram_history" in remote.caches) == (decode_stage != 1)
    assert "pending_kv_state.1" not in remote.caches
    assert "mtp" not in receiver.cache_dict
    assert "mtp" not in receiver.cache_managers[0]
    assert sum(name.startswith("dspark.") for name in remote.caches) == (
        args.models.dspark_n_layers if width > 1 and decode_stage != 0 else 0
    )
    for name, cache in receiver.cache_dict.items():
        manager = receiver.cache_managers[dp_size - 1][cache.manager_name]
        count = manager.num_token_mapped_blocks_for_seq_len(prefix_len)
        blocks = info.cache_manager_new_block_ids[cache.manager_name][:count]
        assert info.cache_transfer_block_ids[name] == blocks
        for key, tensor, layers in cache.iter_transfer_tensors():
            expected = torch.zeros_like(tensor)
            for i, layer in enumerate(expected):
                for page, block in enumerate(blocks):
                    layer[block] = layers.to_global(i) + page + 1
            torch.testing.assert_close(tensor, expected, msg=key)
