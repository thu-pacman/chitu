# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""GPU block-table synchronization tests for the MTP decode path.

The MTP decode loop calls, per iteration:

    update_mtp_cache_accept()          (rewind the accepted length)
    prepare_mtp_cache_decode(offset)   (x mtp_size - 1, one per draft step)
    prepare_cache_decode()             (reserve mtp_size more tokens)

Only the last one can change the CPU block table (through the scheduler's
``new_cache_ids_list``); the first two never do.  These tests pin that
invariant down: the GPU block table must always agree with the CPU
``block_table`` on every row's valid prefix, the incremental path must produce
exactly the same table as the old full-rewrite path, and the two MTP calls must
issue no host-to-device block-table transfers at all while a request stays bound
to the same batch index.
"""

import math
import random

import pytest
import torch
from omegaconf import OmegaConf

from chitu.global_vars import set_global_args
from chitu.kv_cache import GlobalLocalMap, PagedKVCache
from chitu.task import PackedTasksBase
from chitu.task_type import TaskType

MTP_SIZE = 4
BLOCK_SIZE = 8
NUM_HOT_REQ = 4
MAX_SEQ_LEN = 512


@pytest.fixture(autouse=True)
def setup_global_args():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_seq_len": MAX_SEQ_LEN,
                    "max_batch_size": NUM_HOT_REQ,
                    "op_impl": "torch",
                    "cache_type": "paged",
                    "schedule_overlap": True,
                    "prefill_chunk_size": None,
                    "mtp_size": MTP_SIZE,
                    "dp_size": 1,
                    "use_cuda_graph": False,
                    "enable_prefix_caching": False,
                    "sync_free_decode": False,
                }
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )


def _devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def _make_cache(device="cpu", num_blocks=512):
    return PagedKVCache(
        GlobalLocalMap.from_range(0, 2),
        num_hot_req=NUM_HOT_REQ,
        max_seq_len=MAX_SEQ_LEN,
        num_blocks=num_blocks,
        n_local_kv_heads=1,
        head_dim=8,
        block_size=BLOCK_SIZE,
        device=device,
    )


class _BlockAllocator:
    """Hands out block ids the way the cache manager would."""

    def __init__(self, first=0):
        self._next = first

    def alloc(self, count):
        ids = list(range(self._next, self._next + count))
        self._next += count
        return ids


def _decode_tasks(task_ids, new_cache_ids_list):
    return PackedTasksBase(
        num_tasks=len(task_ids),
        task_ids=list(task_ids),
        task_type=TaskType.Decode,
        new_cache_ids_list=new_cache_ids_list,
        has_outputs=[1] * len(task_ids),
    )


def _assert_gpu_matches_cpu(cache, task_ids, where):
    """Every row's valid prefix on the GPU must equal the CPU block table."""
    gpu = cache.get_gpu_block_table()
    assert gpu.shape[0] == len(task_ids), where
    for batch_index, tid in enumerate(task_ids):
        rows = cache.block_table[tid]
        got = gpu[batch_index, : len(rows)].tolist()
        assert got == rows, f"{where}: row {batch_index} ({tid}) {got} != {rows}"


class _CopySpy:
    """Counts block-table host->device transfers issued by a cache."""

    def __init__(self, cache):
        self.cache = cache
        self.rows = 0
        self.blocks = 0
        self._original = cache._copy_gpu_block_table_updates

        def wrapper(gpu_block_table, updates):
            self.rows += len(updates)
            self.blocks += sum(len(block_ids) for _, _, block_ids in updates)
            return self._original(gpu_block_table, updates)

        cache._copy_gpu_block_table_updates = wrapper

    def reset(self):
        self.rows = 0
        self.blocks = 0


def _force_full_rewrite(cache):
    """Emulate the pre-optimization path: every sync rewrites whole rows."""
    original = cache._upd_gpu_block_table

    def wrapper(task_ids, incremental=False):
        return original(task_ids, incremental=False)

    cache._upd_gpu_block_table = wrapper


def _seed_request(cache, allocator, tid, length):
    """Install a prefilled request (as the PD transfer path would)."""
    num_blocks = max(1, math.ceil(length / BLOCK_SIZE))
    cache.insert_kv_cache_from_transfer(tid, allocator.alloc(num_blocks), length)


def _new_cache_ids(cache, allocator, task_ids):
    """Blocks the scheduler must add so `mtp_size` more tokens fit."""
    out = []
    for tid in task_ids:
        target = cache.tid_to_cached_len[tid] + 2 * MTP_SIZE
        needed = math.ceil(target / BLOCK_SIZE) - len(cache.block_table[tid])
        out.append({"main": allocator.alloc(needed) if needed > 0 else []})
    return out


def _run_mtp_schedule(cache, seed, iterations=30, spy=None, check=True):
    """Drive `iterations` MTP decode iterations with random accept counts.

    Request lengths are chosen so that one request stays inside a block, one
    sits exactly on a block boundary and one spans several blocks; at iteration
    10 the request bound to batch index 1 finishes and is replaced by a new one
    (batch-index rebinding).
    """
    rng = random.Random(seed)
    allocator = _BlockAllocator()
    lengths = {"short": 5, "aligned": BLOCK_SIZE, "long": 30}
    task_ids = ["short", "aligned", "long"]
    for tid in task_ids:
        _seed_request(cache, allocator, tid, lengths[tid])

    history = []
    for iteration in range(iterations):
        if iteration == 10:
            # Batch index 1 is rebound to a different request.
            done = _decode_tasks(["aligned"], [])
            cache.finalize_cache_all_decode(done)
            task_ids = ["short", "fresh", "long"]
            _seed_request(cache, allocator, "fresh", 17)

        tasks = _decode_tasks(task_ids, _new_cache_ids(cache, allocator, task_ids))
        cache.prepare_cache_decode(tasks)
        if check:
            _assert_gpu_matches_cpu(cache, task_ids, f"iter {iteration} decode")
        history.append(_snapshot(cache, task_ids))

        if spy is not None and iteration > 10:
            spy.reset()

        accepted = [rng.randrange(0, MTP_SIZE) for _ in task_ids]
        cache.update_mtp_cache_accept(tasks.task_ids, accepted)
        if check:
            _assert_gpu_matches_cpu(cache, task_ids, f"iter {iteration} accept")
        history.append(_snapshot(cache, task_ids))

        for offset in range(1, MTP_SIZE):
            cache.prepare_mtp_cache_decode(tasks, offset)
            if check:
                _assert_gpu_matches_cpu(
                    cache, task_ids, f"iter {iteration} draft {offset}"
                )
            history.append(_snapshot(cache, task_ids))

        if spy is not None and iteration > 10:
            assert spy.rows == 0, (
                "MTP accept/draft preparation must not touch the GPU block "
                f"table (iteration {iteration}, {spy.rows} row copies)"
            )
    return history


def _snapshot(cache, task_ids):
    gpu = cache.get_gpu_block_table()
    return [
        gpu[batch_index, : len(cache.block_table[tid])].tolist()
        for batch_index, tid in enumerate(task_ids)
    ]


@pytest.mark.parametrize("device", _devices())
def test_incremental_block_table_matches_cpu(device):
    """多轮 MTP decode 后，GPU block table 的每行有效前缀与 CPU block table 一致。"""
    cache = _make_cache(device)
    _run_mtp_schedule(cache, seed=1234)


@pytest.mark.parametrize("device", _devices())
def test_incremental_matches_full_rewrite(device):
    """The incremental path must produce exactly the old table, every call."""
    incremental = _make_cache(device)
    full = _make_cache(device)
    _force_full_rewrite(full)

    incremental_history = _run_mtp_schedule(incremental, seed=7)
    full_history = _run_mtp_schedule(full, seed=7)

    assert len(incremental_history) == len(full_history)
    for step, (lhs, rhs) in enumerate(zip(incremental_history, full_history)):
        assert lhs == rhs, f"block tables diverge at step {step}: {lhs} != {rhs}"


@pytest.mark.parametrize("device", _devices())
def test_mtp_calls_issue_no_block_table_copies(device):
    """MTP accept 和 draft 准备阶段不产生任何 block table H2D 拷贝。"""
    cache = _make_cache(device)
    spy = _CopySpy(cache)
    _run_mtp_schedule(cache, seed=99, spy=spy)


@pytest.mark.parametrize("device", _devices())
def test_decode_copies_only_the_appended_suffix(device):
    """block table 行增长时只传新增 suffix，不重传已有前缀。"""
    cache = _make_cache(device)
    allocator = _BlockAllocator()
    _seed_request(cache, allocator, "long", 30)  # 4 blocks
    task_ids = ["long"]

    tasks = _decode_tasks(task_ids, _new_cache_ids(cache, allocator, task_ids))
    cache.prepare_cache_decode(tasks)
    _assert_gpu_matches_cpu(cache, task_ids, "first decode")

    spy = _CopySpy(cache)
    total_appended = 0
    for _ in range(20):
        cache.update_mtp_cache_accept(tasks.task_ids, [MTP_SIZE - 1])
        before = len(cache.block_table["long"])
        tasks = _decode_tasks(task_ids, _new_cache_ids(cache, allocator, task_ids))
        cache.prepare_cache_decode(tasks)
        total_appended += len(cache.block_table["long"]) - before
        _assert_gpu_matches_cpu(cache, task_ids, "decode")

    assert spy.blocks == total_appended, (
        f"copied {spy.blocks} blocks but only {total_appended} were appended; "
        "the whole row is being rewritten"
    )


@pytest.mark.parametrize("device", _devices())
def test_rebinding_a_batch_index_rewrites_the_row(device):
    """batch index 绑定到新请求时整行重写，结果与 CPU 一致。"""
    cache = _make_cache(device)
    allocator = _BlockAllocator()
    _seed_request(cache, allocator, "a", 30)
    tasks_a = _decode_tasks(["a"], _new_cache_ids(cache, allocator, ["a"]))
    cache.prepare_cache_decode(tasks_a)
    _assert_gpu_matches_cpu(cache, ["a"], "a decode")

    cache.finalize_cache_all_decode(tasks_a)
    _seed_request(cache, allocator, "b", 40)
    tasks_b = _decode_tasks(["b"], _new_cache_ids(cache, allocator, ["b"]))
    cache.prepare_cache_decode(tasks_b)
    _assert_gpu_matches_cpu(cache, ["b"], "b decode")


@pytest.mark.parametrize("device", _devices())
def test_shrinking_row_keeps_the_resident_prefix(device):
    """行缩短时不重传 block，GPU 保留仍然有效的前缀。"""
    cache = _make_cache(device)
    allocator = _BlockAllocator()
    _seed_request(cache, allocator, "a", 30)
    tasks = _decode_tasks(["a"], _new_cache_ids(cache, allocator, ["a"]))
    cache.prepare_cache_decode(tasks)
    _assert_gpu_matches_cpu(cache, ["a"], "full row")

    cache.block_table["a"] = cache.block_table["a"][:2]
    cache._upd_gpu_block_table(["a"], incremental=True)
    _assert_gpu_matches_cpu(cache, ["a"], "shrunk row")
    assert cache._gpu_block_table_sync_state.get(0)[1] == 2
