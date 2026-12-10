# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import os
import time
import traceback
from logging import getLogger
from typing import Optional, Callable
import re
from tqdm import tqdm
import math

import torch
import torch.distributed
import zmq
import zmq.asyncio
import msgpack

from chitu.backend import Backend, BackendState
from chitu.device_type import is_nvidia, has_accelerator
from chitu.finish_reason import FinishReason
from chitu.global_vars import (
    get_global_args,
    get_multi_inst_config,
    get_slot_handle,
    is_classic_pd_disagg,
    is_independent_multi_inst,
    set_global_variables,
    set_rank,
)
from chitu.models.registry import ModelType
from chitu.moe.load_balancer import get_moe_load_planner
from chitu.scheduler import Scheduler
from chitu.sync_free_decode import build_executor
from chitu.task import (
    PackedTasks,
    PackedTasksBase,
    SerializedPackedTasksPayloadType,
    Task,
    TaskPool,
    TaskType,
    UserRequest,
    TaskCollector,
    DPTaskCollector,
    TaskStatus,
    abort_task,
)
from chitu.utils import (
    cap_max_new_tokens_for_instance,
    gen_req_id,
    max_alloc_seq_len,
    ceil_div,
    get_chitu_bool_env,
    should_pretty_log,
)
from chitu.distributed.parallel_state import (
    get_pp_group,
    get_embed_tokens_lm_head_tp_group,
)
from chitu.distributed.partition import compute_prefill_chunk_size_dist_in_dp
from chitu.log_categories import LogCategory, PD_STAGE_LOG, get_category_logger
from chitu.logging_utils import setup_chitu_logging
from chitu.metrics import (
    PrometheusMetricsCollector,
    metrics_runtime_context,
    start_prometheus_server_and_metrics_monitor,
    stop_metrics_monitor,
)
from chitu.ops.utils import (
    clear_observed_op_impl_selections,
    emit_observed_op_impl_summary,
)
from chitu.distributed.coordinator import get_endpoint, set_endpoint
from chitu.distributed.pd_disaggregation.pd_scheduler import (
    PDSchedulerMode,
    get_pd_scheduler_instance,
)
from chitu.boot.arg_utils import calculate_parallelism_sizes
from chitu.boot.tcp_ip import get_local_ip
from chitu.dp_token_sender import get_dp_token_manager, start_dp_token_manager
from chitu.dp_request_router import (
    is_terminate_engine_message,
    is_profile_message,
    is_flush_cache_message,
    is_abort_request_message,
)
from chitu.kv_cache.manager_names import MAIN_CACHE_NAME
from chitu.kv_cache.utils import (
    is_reallocable_kv_cache,
    is_singleton_kv_cache,
    kv_cache_block_layout,
    kv_cache_num_blocks_for_tokens,
    reduce_num_block_plan_across_ranks,
    get_peak_live_and_target_bytes,
    cleanup_cuda_if_needed,
    allreduce_min_int,
    clamp_int,
)
from chitu.dsa_indexer_backend import DSAIndexer

from chitu.optdep import torch_npu  # noqa: F401

logger = getLogger(__name__)
pd_stage_logger = get_category_logger(LogCategory.PD_STAGE)


_last_step_task_type: Optional[TaskType] = None


def get_last_step_task_type() -> Optional[TaskType]:
    """Return the TaskType (Prefill / Decode) of the most recent local step."""
    return _last_step_task_type


def _infer_schedule_task_type_order(role: str) -> tuple[TaskType, ...]:
    if role == "decode":
        return (TaskType.Decode,)
    if role == "prefill":
        return (TaskType.Prefill,)
    return (TaskType.Prefill, TaskType.Decode)


def init_logger():
    setup_chitu_logging()


def init_cache_static():
    if has_accelerator():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _deepseek_v4_compressed_ratio_from_manager_name(manager_name: str) -> Optional[int]:
    """Extract the compression ratio from a DeepSeek-V4 KV cache manager name.

    DeepSeek-V4 compressed cache manager names encode the compression ratio:
        - "compressed_csa" -> 4x
        - "compressed_hca" -> 128x
        - "compressed_<ratio>" -> that ratio

    Returns None if the manager does not represent a compressed cache.
    """
    if manager_name == "compressed_csa":
        return 4
    if manager_name == "compressed_hca":
        return 128
    match = re.fullmatch(r"compressed_(\d+)", str(manager_name))
    if match:
        return int(match.group(1))
    return None


def _deepseek_v4_compressed_blocks_for_seq_len(
    seq_len: int,
    *,
    ratio: int,
    block_size: int,
    num_reqs: int,
) -> int:
    """Compute the number of compressed KV cache blocks needed for a given sequence length.

    DeepSeek-V4's compressed attention stores tokens at reduced resolution.
    For example, with a 128x compression ratio, every 128 tokens map to a single
    compressed token.  The compressed tokens are then stored in paged blocks.

    Args:
        seq_len: Logical sequence length (uncompressed).
        ratio: Compression ratio (e.g. 4 for CSA, 128 for HCA).
        block_size: Number of compressed tokens per physical block.
        num_reqs: Number of concurrent requests.

    Returns:
        Total number of compressed blocks required across all requests.
    """
    compressed_len = max(0, int(seq_len)) // int(ratio)
    if compressed_len == 0:
        return 0
    return int(num_reqs) * ceil_div(compressed_len, int(block_size))


def _direct_warmup_target_lens(
    local_max_bs: int,
    decode_steps: int,
    bs_descend: int,
    skip_model_decode: bool,
    prefill_seq_len: int = 1,
) -> list[int]:
    """Build a list of target token lengths for direct warmup requests.

    Direct warmup bypasses the scheduler and drives the model directly with mock
    requests.  Each request starts with ``prefill_seq_len`` tokens.  If decode is enabled,
    the warmup simulates multiple decode steps where each step advances the
    sequence by ``mtp_size`` tokens (for multi-token prediction models).
    Later decode steps use progressively smaller batch sizes when ``bs_descend``
    is non-zero.
    """
    local_max_bs = int(local_max_bs)
    if local_max_bs <= 0:
        return []

    # Decode-only workers keep the default one-token cache initialization.
    target_lens = [int(prefill_seq_len) for _ in range(local_max_bs)]
    if skip_model_decode:
        return target_lens

    mtp_size = int(get_global_args().infer.mtp_size)
    for i in range(max(1, int(decode_steps))):
        curr_bs = local_max_bs - i * int(bs_descend)
        if curr_bs <= 0:
            break
        curr_bs = min(curr_bs, local_max_bs)
        for req_idx in range(curr_bs):
            target_lens[req_idx] += mtp_size
    # The final MTP draft writes beyond the length reached by main-model decode.
    return [length + max(0, mtp_size - 1) for length in target_lens]


def _cache_consumes_direct_warmup_new_cache_ids(cache) -> bool:
    if not bool(getattr(cache, "has_token_block_table", False)):
        # SingletonPagedKVCache 没有 token -> block 的页表（block_table 属性会直接报错），
        # 但它同样按 new_cache_ids_list 里的 [in-place block | ckpt block] 分配页
        return type(cache).__name__ == "SingletonPagedKVCache"

    if not all(
        hasattr(cache, attr) for attr in ("block_size", "num_blocks", "manager_name")
    ):
        return False

    # MMPagedKVCache manages its own block allocation and does not consume
    # PackedTasks.new_cache_ids_list in prepare_cache_prefill/decode.
    if type(cache).__name__ in {"MMPagedKVCache"}:
        return False

    return True


def _direct_warmup_num_blocks_for_cache(
    cache,
    manager_name: str,
    target_len: int,
) -> int:
    target_len = int(target_len)
    if target_len <= 0:
        return 0

    # SingletonPagedKVCache: mtp_size 个 in-place block；开了 linear 的 prefix
    # caching（checkpoint_interval 不为 None）时，target_len 这一路上每个 checkpoint
    # 都要一个 ckpt block（cache 的 block_size 固定是 1，不能按它算）
    if type(cache).__name__ == "SingletonPagedKVCache":
        checkpoint_interval = getattr(cache, "checkpoint_interval", None)
        if checkpoint_interval is None:
            return int(cache.mtp_size)
        return int(cache.mtp_size) + ceil_div(target_len, int(checkpoint_interval))

    # DeepSeek-V4 sliding-window cache is scheduler-managed even though each
    # request owns exactly one ring-buffer page.
    if bool(getattr(cache, "fixed_num_blocks", False)):
        return 1

    ratio = _deepseek_v4_compressed_ratio_from_manager_name(manager_name)
    storage_len = target_len // int(ratio) if ratio is not None else target_len
    if storage_len <= 0:
        return 0
    return ceil_div(storage_len, kv_cache_block_layout(cache)[1])


def _build_direct_warmup_new_cache_ids_list(
    local_max_bs: int,
    decode_steps: int,
    bs_descend: int,
    skip_model_decode: bool,
    prefill_seq_len: int = 1,
) -> list[dict[str, list[int]]]:
    """Build scheduler-style cache block metadata for direct warmup.

    Direct warmup bypasses the scheduler, but PagedKVCache.prepare_cache_* still
    expects the scheduler-produced request -> block ids mapping.  Allocate that
    metadata deterministically here, grouped by manager_name, so all caches owned
    by the same logical manager share the same block ids.
    """

    local_max_bs = int(local_max_bs)
    target_lens = _direct_warmup_target_lens(
        local_max_bs,
        decode_steps,
        bs_descend,
        skip_model_decode,
        prefill_seq_len=prefill_seq_len,
    )
    new_cache_ids_list: list[dict[str, list[int]]] = [{} for _ in range(local_max_bs)]

    manager_groups = {}
    for cache in Backend.cache_dict.values():
        if not _cache_consumes_direct_warmup_new_cache_ids(cache):
            continue
        manager_name = str(cache.manager_name)
        manager_groups.setdefault(manager_name, []).append(cache)

    for manager_name, caches in manager_groups.items():
        capacity = min(int(cache.num_blocks) for cache in caches)
        blocks_per_req = [0 for _ in range(local_max_bs)]
        for cache in caches:
            for req_idx, target_len in enumerate(target_lens):
                blocks_per_req[req_idx] = max(
                    blocks_per_req[req_idx],
                    _direct_warmup_num_blocks_for_cache(
                        cache, manager_name, target_len
                    ),
                )

        total_blocks = sum(blocks_per_req)
        if total_blocks > capacity:
            raise RuntimeError(
                "direct warmup needs "
                f"{total_blocks} blocks for cache manager {manager_name}, "
                f"but only {capacity} are allocated; "
                f"blocks_per_req={blocks_per_req}, target_lens={target_lens}"
            )

        next_block = 0
        for req_idx, num_blocks in enumerate(blocks_per_req):
            if num_blocks > 0:
                new_cache_ids_list[req_idx][manager_name] = list(
                    range(next_block, next_block + num_blocks)
                )
            next_block += num_blocks

    return new_cache_ids_list


def _deepseek_v4_effective_seq_len_for_targets(
    max_seq_len: int,
    compressed_groups: dict[str, dict],
    targets: dict[str, int],
    *,
    num_reqs: int,
) -> int:
    if not compressed_groups:
        return int(max_seq_len)

    lo, hi = 0, int(max_seq_len)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        enough_blocks = True
        for manager_name, group in compressed_groups.items():
            needed = _deepseek_v4_compressed_blocks_for_seq_len(
                mid,
                ratio=int(group["ratio"]),
                block_size=int(group["block_size"]),
                num_reqs=int(num_reqs),
            )
            if int(needed) > int(targets[manager_name]):
                enough_blocks = False
                break
        if enough_blocks:
            best = int(mid)
            lo = mid + 1
        else:
            hi = mid - 1
    return int(min(best, int(max_seq_len)))


def _solve_deepseek_v4_kv_targets_from_seq_len(
    args,
    group_infos: dict[str, dict],
    allowed_group_bytes: int,
) -> tuple[dict[str, int], int, dict[str, int], int]:
    """Solve DeepSeek-V4 KV blocks by logical sequence length.

    The solver keeps sliding-window groups fixed at one page per hot request and
    sizes compressed groups from a single effective logical sequence length.
    It also enforces a one-request max_seq_len floor for each compressed group.
    """

    max_seq_len = int(args.infer.max_seq_len)
    num_hot_req = ceil_div(args.infer.max_batch_size, args.infer.dp_size)

    min_targets: dict[str, int] = {}
    compressed_groups: dict[str, dict] = {}

    for manager_name, info in group_infos.items():
        cap = int(info["cap"])
        ratio = info.get("compress_ratio")
        if ratio is None:
            ratio = _deepseek_v4_compressed_ratio_from_manager_name(manager_name)
        if ratio is not None:
            block_size = int(info["block_size"])
            one_req_blocks = _deepseek_v4_compressed_blocks_for_seq_len(
                max_seq_len,
                ratio=int(ratio),
                block_size=block_size,
                num_reqs=1,
            )
            # PagedKVCache cannot be reallocated to zero blocks. Even when
            # max_seq_len < ratio, keep a minimal physical allocation.
            min_targets[manager_name] = clamp_int(max(1, one_req_blocks), 1, cap)
            compressed_groups[manager_name] = {
                "ratio": int(ratio),
                "block_size": block_size,
            }
            continue

        if info["fixed_num_blocks"] or manager_name == MAIN_CACHE_NAME:
            min_targets[manager_name] = cap
            continue

        logger.warning(
            "DeepSeek-V4 KV solve found unknown non-compressed manager group %s; "
            "keeping its current blocks as the minimum target",
            manager_name,
        )
        min_targets[manager_name] = clamp_int(int(info["blocks"]), 1, cap)

    def target_for_seq_len(seq_len: int) -> dict[str, int]:
        targets = dict(min_targets)
        for manager_name, group in compressed_groups.items():
            info = group_infos[manager_name]
            batch_blocks = _deepseek_v4_compressed_blocks_for_seq_len(
                seq_len,
                ratio=int(group["ratio"]),
                block_size=int(group["block_size"]),
                num_reqs=int(num_hot_req),
            )
            targets[manager_name] = clamp_int(
                max(int(min_targets[manager_name]), int(batch_blocks)),
                1,
                int(info["cap"]),
            )
        return targets

    def target_bytes(targets: dict[str, int]) -> int:
        return sum(
            int(targets[manager_name])
            * int(group_infos[manager_name]["bytes_per_block"])
            for manager_name in group_infos
        )

    targets = dict(min_targets)
    if target_bytes(targets) <= int(allowed_group_bytes):
        lo, hi = 0, max_seq_len
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = target_for_seq_len(mid)
            if target_bytes(candidate) <= int(allowed_group_bytes):
                targets = candidate
                lo = mid + 1
            else:
                hi = mid - 1
    else:
        logger.warning(
            "DeepSeek-V4 KV warmup budget %.2fGB is below one-request max_seq_len "
            "floor %.2fGB; using one-request floor targets",
            float(allowed_group_bytes) / 1e9,
            float(target_bytes(targets)) / 1e9,
        )

    effective_max_seq_len = _deepseek_v4_effective_seq_len_for_targets(
        max_seq_len,
        compressed_groups,
        targets,
        num_reqs=1,
    )
    batch_effective_max_seq_len = _deepseek_v4_effective_seq_len_for_targets(
        max_seq_len,
        compressed_groups,
        targets,
        num_reqs=num_hot_req,
    )

    return (
        targets,
        int(effective_max_seq_len),
        min_targets,
        int(batch_effective_max_seq_len),
    )


def _auto_set_deepseek_v4_num_blocks_after_warmup(
    args,
    paged_caches,
):
    """Resize DeepSeek-V4 KV cache blocks after warmup based on memory budget.

    DeepSeek-V4 has multiple KV cache groups (main and compressed groups) that
    must be jointly sized.  This solver uses a binary search over the effective
    logical sequence length to find the largest per-group block allocation that
    fits within the GPU memory budget.

    Fixed-size groups are kept at their capacity, compressed groups are sized
    proportionally to the effective sequence length, and results are reduced
    across all ranks to ensure consistency.
    """
    reserve_bytes = 512 << 20
    cache_groups = {}
    for name, cache in paged_caches.items():
        manager_name = getattr(cache, "manager_name", name)
        cache_groups.setdefault(manager_name, []).append((name, cache))

    group_infos = {}
    num_hot_req = ceil_div(args.infer.max_batch_size, args.infer.dp_size)
    for manager_name, caches in cache_groups.items():
        block_counts = {int(cache.num_blocks) for _, cache in caches}
        if len(block_counts) != 1:
            logger.warning(
                "DeepSeek-V4 manager group %s has mismatched cache block counts: %s; "
                "using the minimum for warmup solve",
                manager_name,
                sorted(block_counts),
            )
        cap = min(int(cache.get_allocatable_max_num_blocks()) for _, cache in caches)
        block_sizes = {int(cache.block_size * cache.dcp_size) for _, cache in caches}
        if len(block_sizes) != 1:
            logger.warning(
                "DeepSeek-V4 manager group %s has mismatched block sizes: %s; "
                "using the maximum for warmup solve",
                manager_name,
                sorted(block_sizes),
            )
        group_infos[manager_name] = {
            "caches": caches,
            "blocks": min(block_counts),
            "bytes_per_block": sum(
                int(cache.estimate_bytes_per_block()) for _, cache in caches
            ),
            "cap": int(cap),
            "block_size": max(block_sizes),
            "compress_ratio": _deepseek_v4_compressed_ratio_from_manager_name(
                manager_name
            ),
            "fixed_num_blocks": any(
                bool(getattr(cache, "fixed_num_blocks", False)) for _, cache in caches
            ),
            "max_blocks_per_req": max(1, ceil_div(int(cap), int(num_hot_req))),
        }

    if not group_infos:
        logger.warning(
            "skip DeepSeek-V4 KV resize because no paged cache groups were found"
        )
        return

    for manager_name, info in group_infos.items():
        if info["bytes_per_block"] <= 0:
            logger.warning(
                "skip DeepSeek-V4 KV resize because manager group %s has zero bytes_per_block",
                manager_name,
            )
            return

    live_bytes, target_budget_bytes, allocator_debug_bytes = (
        get_peak_live_and_target_bytes(
            memory_utilization=args.infer.memory_utilization,
            reserve_bytes=reserve_bytes,
        )
    )
    current_group_bytes = sum(
        info["blocks"] * info["bytes_per_block"] for info in group_infos.values()
    )
    baseline_bytes = max(0, int(live_bytes) - int(current_group_bytes))
    allowed_group_bytes = max(0, int(target_budget_bytes) - int(baseline_bytes))

    targets, effective_max_seq_len, min_targets, batch_effective_max_seq_len = (
        _solve_deepseek_v4_kv_targets_from_seq_len(
            args,
            group_infos,
            allowed_group_bytes,
        )
    )

    targets = reduce_num_block_plan_across_ranks(targets)
    effective_max_seq_len = allreduce_min_int(int(effective_max_seq_len))
    batch_effective_max_seq_len = allreduce_min_int(int(batch_effective_max_seq_len))

    logger.info(
        "DeepSeek-V4 KV solve: live=%.2fGB target_budget=%.2fGB "
        "baseline=%.2fGB allowed_group=%.2fGB effective_max_seq_len=%d "
        "batch_effective_max_seq_len=%d num_hot_req=%d targets=%s "
        "min_targets=%s caps=%s bytes_per_block=%s graph_pool=%.2fGB "
        "reserved_peak_gap=%.2fGB",
        float(live_bytes) / 1e9,
        float(target_budget_bytes) / 1e9,
        float(baseline_bytes) / 1e9,
        float(allowed_group_bytes) / 1e9,
        int(effective_max_seq_len),
        int(batch_effective_max_seq_len),
        int(num_hot_req),
        targets,
        min_targets,
        {name: info["cap"] for name, info in group_infos.items()},
        {name: info["bytes_per_block"] for name, info in group_infos.items()},
        float(allocator_debug_bytes["graph_pool_bytes"]) / 1e9,
        float(allocator_debug_bytes["reserved_peak_gap_bytes"]) / 1e9,
    )

    for manager_name, info in group_infos.items():
        target_blocks = int(targets[manager_name])
        for cache_name, cache in info["caches"]:
            current_blocks = int(cache.num_blocks)
            if current_blocks != target_blocks:
                cache.realloc(target_blocks)
                logger.info(
                    "DeepSeek-V4 %s cache resized from %d to %d blocks for manager %s",
                    cache_name,
                    current_blocks,
                    target_blocks,
                    manager_name,
                )
                cleanup_cuda_if_needed()

    get_global_args().infer.num_blocks = int(
        targets.get(MAIN_CACHE_NAME, next(iter(targets.values())))
    )
    if Backend.cache_managers:
        for dp_rank, dp_rank_managers in enumerate(Backend.cache_managers):
            for manager_name, target_blocks in targets.items():
                manager = dp_rank_managers.get(manager_name)
                if manager is None:
                    continue
                if int(manager.num_blocks) != int(target_blocks):
                    manager.realloc(int(target_blocks))
                    logger.info(
                        "scheduler dp_rank=%d DeepSeek-V4 %s cache manager synced to %d blocks",
                        dp_rank,
                        manager_name,
                        int(target_blocks),
                    )

    if torch.distributed.get_rank() == 0:
        for scheduler in Backend.schedulers:
            scheduler.reset_kvcache_block_threshold()


def _kv_cache_target_blocks(cache, max_tokens: int) -> int:
    """realloc 后 cache（或对应的 manager）应有的 block 数。

    按 token 容量对齐：``kv_cache_num_blocks_for_tokens`` 把 token 容量换算成 block 数，singleton
    的 ckpt block 同样按 ``ceil_div(max_tokens, C)`` 取，因此它 checkpoint 覆盖的 token 数与 main
    cache 的容量一致。
    """
    target_blocks = kv_cache_num_blocks_for_tokens(cache, max_tokens)
    if is_singleton_kv_cache(cache) and target_blocks < int(cache.num_blocks):
        logger.warning(
            "%s cache: token capacity %d allows only %d blocks, fewer than the %d blocks "
            "warmup needs; keeping %d blocks (raise infer.memory_utilization or lower "
            "infer.max_batch_size for checkpoint blocks to follow the token capacity)",
            cache.manager_name,
            int(max_tokens),
            target_blocks,
            int(cache.num_blocks),
            int(cache.num_blocks),
        )
        target_blocks = int(cache.num_blocks)
    return target_blocks


def _auto_set_num_blocks_after_warmup(args):
    if not (args.infer.cache_type == "paged" and args.infer.num_blocks == -1):
        logger.info(
            f"skip auto set num blocks after warmup because {args.infer.num_blocks=}"
        )
        return

    if is_classic_pd_disagg():
        is_pd_decode_role = args.multi_inst.role == "decode"
    else:
        is_pd_decode_role = False
    full_warmup = args.infer.full_warmup

    # All paged KV caches (including fixed-capacity ones such as
    # SingletonPagedKVCache / DeepSeek-V4 sliding-window).
    paged_caches = {
        name: cache
        for name, cache in Backend.cache_dict.items()
        if hasattr(cache, "realloc")
        and hasattr(cache, "num_blocks")
        and hasattr(cache, "max_num_blocks")
    }
    # Token-scaled caches only: these are sized jointly from one token capacity.
    # Fixed-capacity caches are excluded (their block count is per-request, not
    # token-scaled).
    reallocable_caches = {
        name: cache
        for name, cache in paged_caches.items()
        if is_reallocable_kv_cache(cache)
    }

    if MAIN_CACHE_NAME not in paged_caches:
        logger.warning(
            "skip auto set num blocks after warmup because main cache manager is missing"
        )
        return

    if is_pd_decode_role and not full_warmup:
        if args.models.type == ModelType.DEEPSEEK_V4:
            current_targets = {}
            for name, cache in paged_caches.items():
                manager_name = getattr(cache, "manager_name", name)
                current_targets[manager_name] = min(
                    int(cache.num_blocks),
                    current_targets.get(manager_name, int(cache.num_blocks)),
                )
            current_main_blocks = int(
                current_targets.get(
                    MAIN_CACHE_NAME, next(iter(current_targets.values()))
                )
            )
        else:
            current_targets = {
                MAIN_CACHE_NAME: int(paged_caches[MAIN_CACHE_NAME].num_blocks)
            }
            current_main_blocks = int(current_targets[MAIN_CACHE_NAME])
        get_global_args().infer.num_blocks = int(current_main_blocks)
        if Backend.cache_managers:
            for dp_rank_managers in Backend.cache_managers:
                for manager_name, target_blocks in current_targets.items():
                    manager = dp_rank_managers.get(manager_name)
                    if manager is None:
                        continue
                    mgr_current = int(manager.num_blocks)
                    if int(target_blocks) != int(mgr_current):
                        manager.realloc(int(target_blocks))
                        logger.info(
                            "scheduler %s cache manager synced to %d blocks after warmup skip",
                            manager_name,
                            int(target_blocks),
                        )
        if torch.distributed.get_rank() == 0:
            for scheduler in Backend.schedulers:
                scheduler.reset_kvcache_block_threshold()
        logger.warning(
            "skip auto set num blocks after warmup for PD decode role without "
            "full_warmup; direct warmup captures only the largest batch size, and "
            "CUDA graphs for other batch sizes are captured while serving and may "
            "grow their private pools, so keeping current KV blocks=%s",
            current_targets,
        )
        return

    for name, cache in paged_caches.items():
        bytes_per_block = (
            int(cache.estimate_bytes_per_block())
            if hasattr(cache, "estimate_bytes_per_block")
            else -1
        )
        effective_cap = cache.get_allocatable_max_num_blocks()
        logger.info(
            "%s warmup stats before realloc: bytes_per_block=%s current_blocks=%s "
            "max_num_blocks=%s effective_cap=%s",
            name,
            bytes_per_block,
            int(cache.num_blocks),
            int(cache.max_num_blocks),
            int(effective_cap),
        )

    if args.models.type == ModelType.DEEPSEEK_V4 and len(paged_caches) > 1:
        _auto_set_deepseek_v4_num_blocks_after_warmup(
            args,
            paged_caches,
        )
        return

    reserve_bytes = 512 << 20  # 512 MiB

    # ---- live-memory budget observed during warmup ----
    live_bytes, target_budget_bytes, allocator_debug_bytes = (
        get_peak_live_and_target_bytes(
            memory_utilization=args.infer.memory_utilization,
            reserve_bytes=reserve_bytes,
        )
    )

    current_reallocable_kv_bytes = sum(
        int(cache.num_blocks) * int(cache.estimate_bytes_per_block())
        for cache in reallocable_caches.values()
    )  # current footprint of token-scaled (reallocable) KV caches
    # baseline = everything except the reallocable KV caches (weights + activation
    # peak + fixed-capacity caches + others).
    baseline_bytes = max(0, int(live_bytes) - int(current_reallocable_kv_bytes))
    allowed_bytes = max(0, int(target_budget_bytes) - int(baseline_bytes))

    total_paged_bpt = 0  # sum of per-token bytes over all reallocable caches
    block_sizes = set()  # tokens covered by one block, over all reallocable caches
    fixed_bytes = 0  # bytes of the blocks that do not scale with the token capacity
    cap_tokens = math.inf
    for cache_name, cache in reallocable_caches.items():
        # 一块覆盖多少 token：singleton 的 ckpt block 覆盖的是 C 个 token
        fixed_blocks, tokens_per_block = kv_cache_block_layout(cache)
        block_sizes.add(tokens_per_block)
        bytes_per_block = int(cache.estimate_bytes_per_block())
        fixed_bytes += fixed_blocks * bytes_per_block
        bytes_per_token = bytes_per_block / tokens_per_block
        total_paged_bpt += bytes_per_token
        cap_tokens = min(
            cap_tokens,
            max(0, cache.get_allocatable_max_num_blocks() - fixed_blocks)
            * tokens_per_block,
        )

    # 固定 block（singleton 每请求 mtp_size 个 in-place block）不随 token 容量变化，也不参与
    # 上面的按 token 换算，先从预算里扣掉，剩下的才按 token 容量分给各 cache
    allowed_bytes = max(0, int(allowed_bytes) - int(fixed_bytes))

    # 可重分配的KVCache应该被realloc相同的token容量
    max_tokens = int(allowed_bytes / total_paged_bpt)  # floor, never ceil

    # align down to lcm(block_sizes)
    block_lcm = math.lcm(*block_sizes)
    max_tokens = (max_tokens // block_lcm) * block_lcm

    # never exceed any group's allocatable capacity
    max_tokens = min(max_tokens, (cap_tokens // block_lcm) * block_lcm)

    # all ranks must agree; each rank already aligned to block_lcm so min stays aligned
    max_tokens = allreduce_min_int(int(max_tokens))

    # hard floor: a single max-length request must fit; otherwise fail
    # (a request can be addressed up to max_alloc_seq_len tokens; see chitu/utils.py)
    floor_tokens = int(max_alloc_seq_len(args.infer.max_seq_len))
    if int(max_tokens) < floor_tokens:
        logger.warning(
            f"KV cache token capacity {int(max_tokens)} < max_alloc_seq_len {floor_tokens}: "
            f"insufficient GPU memory to hold a single max-length request "
            f"(role={getattr(args.multi_inst, 'role', None)}, "
            f"target_budget={int(target_budget_bytes)}, baseline={int(baseline_bytes)}). "
            f"Reduce max_seq_len, raise memory_utilization, or add GPUs."
        )

    # Shrink first, then grow, to release memory before any later growth and
    # avoid a transient peak that could OOM.
    for name, cache in reallocable_caches.items():
        target_blocks = _kv_cache_target_blocks(cache, max_tokens)
        if target_blocks < cache.num_blocks:
            cache.realloc(target_blocks)
            logger.info(
                "%s cache resized down to %d blocks after warmup", name, target_blocks
            )
            cleanup_cuda_if_needed()

    for name, cache in reallocable_caches.items():
        target_blocks = _kv_cache_target_blocks(cache, max_tokens)
        if target_blocks > cache.num_blocks:
            cache.realloc(target_blocks)
            logger.info(
                "%s cache resized up to %d blocks after warmup", name, target_blocks
            )
            cleanup_cuda_if_needed()

    get_global_args().infer.num_blocks = max_tokens // (
        Backend.cache_dict[MAIN_CACHE_NAME].block_size
        * Backend.cache_dict[MAIN_CACHE_NAME].dcp_size
    )

    # reallocate blocks for cache managers (skip fixed-capacity managers, whose
    # block count is per-request rather than token-scaled). A manager gets the same
    # target as its cache, so both end up with the same num_blocks — including the
    # singleton ones, whose ckpt blocks scale with the token capacity and whose
    # in-place blocks are the same fixed count on both sides.
    if Backend.cache_managers:
        for dp_rank, manager_dict in enumerate(Backend.cache_managers):
            for name, manager in manager_dict.items():
                if not is_reallocable_kv_cache(manager):
                    continue
                target_blocks = _kv_cache_target_blocks(manager, max_tokens)
                current_blocks = int(manager.num_blocks)
                if target_blocks != current_blocks:
                    manager.realloc(target_blocks)
                    logger.info(
                        "scheduler dp_rank=%d %s cache manager synced to %d blocks after warmup",
                        dp_rank,
                        name,
                        target_blocks,
                    )

    for name, cache in reallocable_caches.items():
        logger.info(
            "%s cache keeps %d blocks after warmup", name, int(cache.num_blocks)
        )

    if torch.distributed.get_rank() == 0:
        for scheduler in Backend.schedulers:
            scheduler.reset_kvcache_block_threshold()


def _emit_observed_op_impl_summary_after_warmup():
    if (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_rank() != 0
    ):
        return False
    return emit_observed_op_impl_summary(target_logger=logger)


def _warmup_via_taskpool(args):
    """Warm up the inference engine by running mock requests through the full scheduler -> executor pipeline.

    This is the standard warmup path for standalone (non-PD-disaggregated)
    deployments.  It exercises both prefill and decode phases using the real
    scheduler and executor, capturing CUDA graphs at representative batch sizes
    and sequence lengths.  After warmup completes, the MoE load planner is
    switched from warmup to production mode.

    The warmup starts ``max_batch_size`` mock requests with prompt length derived
    from ``prefill_chunk_size``.  Rank 0 drives the loop; other ranks follow via
    the executor until termination is signaled.
    """

    rank = torch.distributed.get_rank()

    # Turn ON MoE planner warmup mode on all ranks
    planner = get_moe_load_planner()
    if planner is not None:
        planner.set_warmup_mode(True)

    logger.info("Starting inference system warmup...")

    init_cache_static()
    num_warmup_reqs = args.infer.max_batch_size
    prefill_chunk_size = args.infer.prefill_chunk_size
    _mtp_size = get_global_args().infer.mtp_size
    _n_decode_steps = 2 if get_global_args().infer.schedule_overlap else 1
    _warmup_max_new_tokens = (1 + _n_decode_steps) * _mtp_size
    if prefill_chunk_size is not None:
        warmup_seq_len = max(
            min(
                prefill_chunk_size // num_warmup_reqs,
                args.infer.max_seq_len - _warmup_max_new_tokens,
            ),
            1,
        )
    else:
        logger.warning(
            "infer.prefill_chunk_size is not set, GPU memory usage estimation may be incorrect (may cause OOM)"
        )
        warmup_seq_len = 1
        prefill_chunk_size = args.infer.max_seq_len * args.infer.max_batch_size
    warmup_tasks: list[Task] = []
    if rank == 0:
        for i in range(num_warmup_reqs):
            req = UserRequest.create_mock(
                input_len=warmup_seq_len,
                request_id=f"{gen_req_id()}",
                max_new_tokens=_warmup_max_new_tokens,
                temperature=0.7,
                top_k=1,
                random_tokens=True,
            )
            task = Task(f"{req.request_id}", req, stop_with_eos=False)
            TaskPool.add(task)
            warmup_tasks.append(task)
        logger.info(f"Added {num_warmup_reqs} warmup requests to TaskPool")
        for scheduler in Backend.schedulers:
            scheduler.start_warmup()

    # Prefill phase
    # In DP chunk prefill, each schedule processes approximately `prefill_chunk_size` tokens across the whole DP group.
    # infer.prefill_chunk_size is the GLOBAL (total) prefill chunk size across all DP and CP ranks,
    # so the effective per-step budget for the whole system is just `prefill_chunk_size` itself.
    # Due to per-rank budget constraints and uneven task distribution, some tokens may be left unprocessed.
    # Example: DP2, chunk=16, max_batch_size=5 (5 warmup tasks), 3 tokens per task
    #   - Budget: Rank0=8, Rank1=8 (an uneven split gives the remainder to the low ranks)
    #   - Tasks: Rank0 gets 3 tasks (round robin), Rank1 gets 2 tasks
    #   - Actual: Rank0 processes 8 tokens (3+3+2, 1 token of the 3rd task left), Rank1 processes 6 tokens (3+3)
    #   - Result: 2 iterations are needed to process all 15 tokens
    total_tokens = warmup_seq_len * num_warmup_reqs

    # Calculate required iterations considering DP task distribution
    # NOTE: required iterations may be wrong when pp_size > 1
    if get_global_args().infer.dp_size > 1:
        # In DP mode, tasks are distributed via round-robin, and each rank has a limited budget.
        # Worst case: most tasks go to one rank, requiring more iterations.
        # Round-robin gives rank 0 the most tasks, so rank 0 is the busiest rank. Rank 0 also
        # has the largest per-rank budget (the remainder of an uneven chunk split goes to the
        # low ranks, see `compute_prefill_chunk_size_dist_in_dp`), which is never zero even
        # when chunk < dp_size — then the high ranks get zero budget and cannot prefill at all.
        # Example:
        # dp_size = 2 prefill_chunk_size = 16
        # per_rank_budget = 16 // 2 + (0 < 16 % 2) = 8
        # max_tasks_per_rank = ceil_div(5, 2) = 3  # round-robin gives rank 0 at most 3 tasks
        # max_tokens_per_rank = 3 × 3 = 9
        # num_required = ceil_div(9, 8) = 2
        dp_size = get_global_args().infer.dp_size
        per_rank_budget = compute_prefill_chunk_size_dist_in_dp(
            prefill_chunk_size, dp_size
        )[0]
        max_tasks_per_rank = ceil_div(num_warmup_reqs, dp_size)
        max_tokens_per_rank = max_tasks_per_rank * warmup_seq_len
        # Iterations needed for the busiest rank (rank 0)
        num_required_prefill_schedules = ceil_div(max_tokens_per_rank, per_rank_budget)
    else:
        num_required_prefill_schedules = ceil_div(total_tokens, prefill_chunk_size)
    num_required_decode_schedules = _n_decode_steps * _mtp_size

    logger.info(
        f"Warmup: total_tokens={total_tokens}, chunk_size={prefill_chunk_size}, "
        f"prefill_iters={num_required_prefill_schedules}"
    )

    if rank == 0:
        prefill_iter = 0
        while True:
            status = chitu_run()
            if status != SerializedPackedTasksPayloadType.NoneType:
                prefill_iter += 1
            prefill_remaining = sum(
                1
                for task in TaskPool.pool.values()
                if task.task_type == TaskType.Prefill
            )
            if prefill_remaining == 0:
                break
        if prefill_iter != num_required_prefill_schedules:
            logger.warning(
                f"Warmup incomplete: # of prefill iterations is {prefill_iter}, "
                f"which is expected to be {num_required_prefill_schedules}."
            )
        # A warmup task may complete its whole lifecycle during the prefill phase: a
        # DP rank with a zero prefill budget (prefill_chunk_size < dp_size) cannot
        # prefill, and its tasks wait for a budgeted rank to go idle, so an earlier
        # task can finish decoding before a later one starts prefilling. Every
        # warmup task must still be running, or have finished cleanly.
        for task in warmup_tasks:
            if task.task_id not in TaskPool.pool:
                assert (
                    task.req.finished
                ), f"Warmup task {task.task_id} left the TaskPool without finishing"
        # End warmup prefill phase before starting decode phase
        for scheduler in Backend.schedulers:
            scheduler.end_warmup()

        decode_iter = 0
        while not TaskPool.all_finished():
            status = chitu_run()
            if status != SerializedPackedTasksPayloadType.NoneType:
                decode_iter += 1
        if decode_iter != num_required_decode_schedules:
            logger.warning(
                f"Warmup incomplete: # of decode iterations is {decode_iter}, "
                f"which is expected to be {num_required_decode_schedules}."
            )
        # stop other ranks
        Backend.executor.step(
            PackedTasksBase(
                num_tasks=0,
                payload_type=SerializedPackedTasksPayloadType.TerminateBackend,
            )
        )
    else:
        while not chitu_is_terminated():
            chitu_run()
    # restart backend
    chitu_start()

    logger.info("Inference system warmup completed")

    planner = get_moe_load_planner()
    if planner is not None:
        planner.set_warmup_mode(False)


def _warmup_backend_direct(
    args,
    local_max_bs=1,
    decode_steps=2,
    bs_descend=0,
    *,
    skip_model_prefill: bool = False,
    skip_model_decode: bool = False,
    prefill_seq_len: int = 1,
):
    """Warm up the model backend directly, bypassing the scheduler.

    This is used in two scenarios:
    1. **PD disaggregation** — decode-only workers skip model prefill and
       prefill-only workers skip decode, so each role only warms the operators
       it actually runs.
    2. **Full warmup** — after the KV cache is resized, the engine runs decode
       steps at every possible batch size (descending from ``local_max_bs`` to 1)
       to capture CUDA graphs and JIT-compile all operator variants.

    The warmup prepares cache state for mock requests, optionally runs one
    prefill model call, then optionally runs ``decode_steps`` decode model calls
    with descending batch size controlled by ``bs_descend``.
    """
    logger.info(
        f"Starting local backend warmup (direct) with local max batch size {local_max_bs}..."
    )
    assert prefill_seq_len >= 1
    assert prefill_seq_len == 1 or skip_model_decode
    init_cache_static()

    req_ids = [f"__warmup_{i}__" for i in range(local_max_bs)]
    tokens = torch.randint(
        1,
        args.models.vocab_size,
        size=(local_max_bs * prefill_seq_len,),
        device="cuda",
        dtype=torch.int64,
    )
    prefill_hiddens = None
    decode_hiddens = None
    if not get_pp_group().is_first_rank:
        payload_dtype = Backend.executor.get_payload_dtype()
        if not skip_model_prefill:
            # Match executor._recv_hiddens(): PP prefill receives CP-local
            # hidden rows, while direct warmup bypasses the real pipe receiver.
            prefill_tokens = Backend.model.cp_context.compute_pp_num_tokens(
                local_max_bs * prefill_seq_len
            )
            prefill_hiddens = torch.randn(
                Backend.executor.get_payload_shape(prefill_tokens),
                device="cuda",
                dtype=payload_dtype,
            )
        if not skip_model_decode:
            # Decode is not CP-split; each PP stage receives the full local batch.
            decode_hiddens = torch.randn(
                Backend.executor.get_payload_shape(local_max_bs),
                device="cuda",
                dtype=payload_dtype,
            )
    all_tasks = PackedTasksBase(local_max_bs, task_ids=req_ids)
    all_tasks.task_type = TaskType.Prefill
    all_tasks.num_tokens = local_max_bs * prefill_seq_len
    all_tasks.new_cache_ids_list = _build_direct_warmup_new_cache_ids_list(
        local_max_bs,
        decode_steps,
        bs_descend,
        bool(skip_model_decode),
        prefill_seq_len=prefill_seq_len,
    )
    all_tasks.tokens = [[1] * prefill_seq_len for _ in range(local_max_bs)]

    # Prefill
    for cache in Backend.cache_dict.values():
        cache.prepare_cache_prefill(all_tasks)
    PrometheusMetricsCollector.update_GPU_usage()

    # Decode-role instances do not run model.prefill during warmup, but cache
    # seq_len and block_table still need initialization for prepare_cache_decode.
    # Cache prepare is enough here, and avoids executing Prefill kernels in Decode processes.
    # MoE task_type is set on moe_impl so Decode warmup has an explicit task type.

    output_token_offsets = (
        torch.arange(1, local_max_bs + 1, dtype=torch.int32, device=tokens.device)
        * prefill_seq_len
        - 1
    )
    if args.infer.mtp_size > 1:
        mtp_accept_indices = torch.zeros(
            local_max_bs, dtype=torch.int64, device=tokens.device
        )
        Backend.model.mtp_accept_indices.set(mtp_accept_indices)

    if not skip_model_prefill:
        # Direct warmup bypasses the executor's per-step MoE preparation.
        if Backend.model.specialize_embed_tokens_lm_head_parallel:
            Backend.model.prepare_global_num_tokens(
                all_tasks, get_embed_tokens_lm_head_tp_group()
            )
        num_tokens = Backend.model.cp_context.prepare_prefill(
            local_max_bs * prefill_seq_len
        )
        if Backend.model.moe_impl is not None:
            Backend.model.moe_impl.prepare(TaskType.Prefill, num_tokens)
        Backend.model.prefill(tokens, prefill_hiddens, output_token_offsets)

    # Decode steps
    if not skip_model_decode:
        for i in tqdm(
            range(max(1, decode_steps)),
            desc="finished warmup decode iterations",
            disable=not should_pretty_log(args),
        ):
            curr_bs = local_max_bs - i * bs_descend
            curr_req_ids = req_ids[:curr_bs]

            cur_tasks = PackedTasksBase(
                curr_bs, task_ids=curr_req_ids, has_outputs=[True] * curr_bs
            )
            cur_tasks.task_type = TaskType.Decode
            cur_tasks.num_tokens = curr_bs
            cur_tasks.new_cache_ids_list = []
            cur_tasks.tokens = [[1] for _ in range(curr_bs)]

            for cache in Backend.cache_dict.values():
                cache.prepare_cache_decode(cur_tasks)
            PrometheusMetricsCollector.update_GPU_usage()

            # Direct warmup skips the executor. Prepare vocabulary-parallel
            # token counts before embedding or LM head.
            if Backend.model.specialize_embed_tokens_lm_head_parallel:
                Backend.model.prepare_global_num_tokens(
                    cur_tasks, get_embed_tokens_lm_head_tp_group()
                )

            # direct warmup 绕过了 executor，因此必须在这里显式设置
            if Backend.model.moe_impl is not None:
                Backend.model.moe_impl.prepare(TaskType.Decode, curr_bs)

            if args.infer.mtp_size > 1:
                mtp_accept_indices = torch.zeros(
                    curr_bs, dtype=torch.int64, device=tokens.device
                )
                Backend.model.mtp_accept_indices.set(mtp_accept_indices)

            if get_pp_group().is_first_rank:
                payload = tokens[:curr_bs]
                if args.infer.mtp_size > 1:
                    payload = payload.repeat_interleave(args.infer.mtp_size)
            else:
                payload = decode_hiddens[:curr_bs]
                if args.infer.mtp_size > 1:
                    payload = payload.repeat_interleave(args.infer.mtp_size, dim=0)

            _ = Backend.model.decode(payload)

            if args.infer.mtp_size > 1:
                if get_pp_group().is_last_rank:
                    # Prepare slot 0 with the accepted hidden state before drafting.
                    # 此处的is_draft参数并不是当前是否为draft_model的语义，而是利用该参数读写正确的位置：
                    # is_draft=False读上个step的accpet indice对应的hidden_state
                    # is_draft=True上读到的hidden_state复制到inplace_block_0上
                    accept_hidden = Backend.model.read_mtp_hidden_states(is_draft=False)
                    Backend.model.update_mtp_hidden_states(accept_hidden, is_draft=True)
                Backend.model.draft(cur_tasks, tokens[:curr_bs])

    if (
        not skip_model_decode
        and args.infer.use_cuda_graph
        and Backend.model._requires_empty_token_collective()
    ):
        # The empty-token replay bypasses the executor, so it must prepare
        # the MoE dispatchers explicitly (inside the step body this is
        # _prepare_moe_decode's job; empty_decode itself deliberately does
        # not re-prepare — a second prepare per step desyncs the DP-rank
        # collective sequence).
        if Backend.model.moe_impl is not None:
            Backend.model.moe_impl.prepare(TaskType.Decode, 0)
        Backend.model.draft(all_tasks, torch.empty(0, dtype=torch.int64, device="cuda"))
        _ = Backend.model.decode(torch.empty(0, dtype=torch.int64, device="cuda"))

    # Clean KV for this request
    for cache in Backend.cache_dict.values():
        cache.finalize_cache_all_decode(all_tasks)
    PrometheusMetricsCollector.update_GPU_usage()
    logger.info("Local backend warmup (direct) completed")


def _warmup_direct_prefill_token_buckets(args):
    """Exercise short Prefill token counts before serving real requests.

    Full-chunk and batch-size warmup do not cover the token-count buckets of
    Triton MoE autotuning (including BF16 MTP experts in mixed checkpoints).
    These representatives cover 16/32/128/256/512 in
    triton_fused_experts._bucket_m_for_autotune_key, also under CP8 padding.
    """
    limit = min(
        args.infer.prefill_chunk_size or args.infer.max_seq_len,
        args.infer.max_seq_len - 1,
    )
    for length in (8, 32, 128, 256, 512):
        if length > limit:
            continue
        logger.info(f"[warmup][direct] Prefill token-count warmup: {length}")
        _warmup_backend_direct(
            args,
            local_max_bs=1,
            skip_model_prefill=False,
            skip_model_decode=True,
            prefill_seq_len=length,
        )


def _decode_warmup_local_max_bs(args) -> int:
    """Largest decode batch size a rank runs during warm-up.

    Decode CUDA graphs are captured per batch size, and the largest batch size needs
    the most activation memory and CUDA graph private pool memory, so warm-up must
    exercise it.
    """
    max_reqs_per_dp = ceil_div(args.infer.max_batch_size, args.infer.dp_size)
    if args.infer.pp_size > 1:
        if (
            args.scheduler.pp_config.pp_micro_batch_size_decode in {"auto", "max"}
            or get_slot_handle()
        ):
            return ceil_div(max_reqs_per_dp, args.infer.pp_size)
        else:
            return int(args.scheduler.pp_config.pp_micro_batch_size_decode)
    else:
        return max_reqs_per_dp


def warmup_engine(args):
    """Three-phase engine warmup: light run → KV resize → full CUDA graph capture.

    Phase 1 (light run):
        Run one forward pass at a representative batch size to trigger JIT
        compilation and estimate peak GPU memory.  Routes through either
        ``_warmup_via_taskpool`` (standalone) or ``_warmup_backend_direct``
        (PD disaggregation).

    Phase 2 (KV reallocation):
        Resize KV cache blocks based on measured memory usage, reclaiming
        any excess for the CUDA allocator or growing if room permits.
        Captured CUDA graphs are invalidated and re-captured after resizing.

    Phase 3 (full warmup, optional):
        If ``full_warmup`` is enabled, run decode steps at every batch size
        from ``local_max_bs`` down to 1.  This ensures all CUDA graphs are
        captured and all operator variants are tuned before serving traffic.
    """
    # Router 进程不做 warmup
    if args.multi_inst.router.is_router:
        return

    clear_observed_op_impl_selections()

    full_warmup = args.infer.full_warmup

    # 告知 DeepGEMM 预热范围，使其在首次遇到某个 (n,k) 时提前编译所有可能的 m 值对应的 kernel，
    # 避免推理过程中因 m 变化触发 JIT 编译导致延迟波动。
    # DG_WARMUP_MAX_M 若已由外部设置则不覆盖。
    if "DG_WARMUP_MAX_M" not in os.environ and full_warmup:
        _pcs = getattr(args.infer, "prefill_chunk_size", None)
        if not (_pcs and isinstance(_pcs, int) and _pcs > 0):
            _pcs = getattr(args.infer, "max_seq_len", 0) * getattr(
                args.infer, "max_batch_size", 0
            )
        if _pcs and isinstance(_pcs, int) and _pcs > 0:
            # DG_WARMUP_MAX_M bounds the per-rank token count (m) DeepGEMM must
            # warm kernels for. prefill_chunk_size is the GLOBAL budget, so a
            # single rank processes at most _pcs // pcp_size // dp_size tokens.
            _dp_size = max(getattr(args.infer, "dp_size", 1), 1)
            _pcp_size = max(getattr(args.infer, "pcp_size", 1), 1)
            _warmup_max_m = _pcs // _pcp_size // _dp_size
            os.environ["DG_WARMUP_MAX_M"] = str(_warmup_max_m)
            logger.info(
                f"[warmup] Set DG_WARMUP_MAX_M={_warmup_max_m} "
                f"(prefill_chunk_size={_pcs} / pcp_size={_pcp_size} / dp_size={_dp_size})"
            )

    #######################################################################################
    # Warmup with maximal possible prefill chunk or batch, to estimate GPU memory usage
    DSAIndexer.start_auto_deciding_chunk_size()

    if is_classic_pd_disagg():
        runner = "direct"
    elif is_independent_multi_inst():
        runner = "taskpool"
    else:
        raise NotImplementedError(
            "Mixing prefill_and_decode with prefill/decode roles is not supported"
        )

    role = args.multi_inst.role
    skip_model_prefill = role == "decode"
    skip_model_decode = role == "prefill"

    def _log_skip_prefill():
        if skip_model_prefill:
            logger.info(
                "[warmup][direct] decode role detected, skipping model.prefill in warmup"
            )

    # Largest decode batch size of the warm-up. Full warm-up runs every batch size
    # down from it.
    local_max_bs = _decode_warmup_local_max_bs(args)

    if runner == "taskpool":
        _warmup_via_taskpool(args)
    elif runner == "direct":
        _log_skip_prefill()
        # Warm up the decode role with the largest decode batch size, so that the KV
        # cache sizing below observes the decode activation and the CUDA graph private
        # pool of that batch size, and so that the largest decode CUDA graph is
        # captured before serving. The prefill role keeps batch size 1: its warm-up is
        # sized by `prefill_seq_len` below instead.
        _warmup_backend_direct(
            args,
            local_max_bs=local_max_bs if role == "decode" else 1,
            decode_steps=2,
            skip_model_prefill=bool(skip_model_prefill),
            skip_model_decode=bool(skip_model_decode),
            # A one-token request under CP does not exercise the regular Prefill
            # kernels when small-row Decode kernels have a separate dispatch path.
            # Cover the configured chunk before readiness and KV memory estimation.
            # Like real prompts, leave room for the first generated token; without
            # MTP, the RoPE table only has max_seq_len - 1 rows.
            prefill_seq_len=(
                min(args.infer.prefill_chunk_size, args.infer.max_seq_len - 1)
                if full_warmup and role == "prefill" and args.infer.prefill_chunk_size
                else 1
            ),
        )
    else:
        assert False

    DSAIndexer.stop_auto_deciding_chunk_size()

    #######################################################################################
    # Reallocate KV cache with respect to the estimated GPU memory usage
    #
    # Captured CUDA graph will be reset after KV cache reallocation since the base pointer
    # has been changed.
    _auto_set_num_blocks_after_warmup(args)

    #######################################################################################
    # If full_warmup is enabled, run for all possible batch sizes, to ensure the operators
    # are tuned, and to re-capture all CUDA graphs.
    if full_warmup:
        _log_skip_prefill()
        _warmup_backend_direct(
            args,
            local_max_bs=local_max_bs,
            decode_steps=local_max_bs,
            bs_descend=1,
            skip_model_prefill=bool(skip_model_prefill),
            skip_model_decode=bool(skip_model_decode),
        )

    if full_warmup and runner == "direct" and role == "prefill":
        _warmup_direct_prefill_token_buckets(args)

    _emit_observed_op_impl_summary_after_warmup()

    # warmup后的存活的变量为常驻变量，使用gc.freeze()冻结这些变量
    # 防止后续gc.collect()时遍历这些常驻变量，降低gc.collect()耗
    # 时，减少性能抖动
    import gc

    gc.collect()
    gc.freeze()
    frozen = gc.get_freeze_count() if hasattr(gc, "get_freeze_count") else -1
    logger.info(
        f"[rank {torch.distributed.get_rank()}] gc.freeze() after warmup: "
        f"{frozen if frozen >= 0 else '(count unavailable)'} objects moved to the "
        "permanent generation; subsequent collections skip them",
    )

    Backend.warmup_done = True


def chitu_init(args):
    """
    Initialize the computation thread of Chitu.

    Args:
        args: Hydra config.

    Returns:
        Preprocessed config.
    """

    debug = get_chitu_bool_env("CHITU_DEBUG", False)

    if (
        is_nvidia()
        and torch.distributed.is_nccl_available()
        and torch.cuda.nccl.version() <= (2, 21, 5)
    ):
        os.environ["NCCL_NVLS_NCHANNELS"] = "32"

    init_logger()

    set_global_variables(args, debug=debug)
    # 配置已就绪，应用 logging.level 和 logging.loggers。
    setup_chitu_logging()
    args = get_global_args()  # Get the pre-processed global args

    ###################################################################
    # Initialize backend

    try:
        Backend.build(args)
        rank = torch.distributed.get_rank()
        set_rank(rank)
        if rank == 0:
            Backend.schedulers = [
                Scheduler.build(args.scheduler, args.infer, dp_rank=i)
                for i in range(args.infer.dp_size)
            ]
        executor = build_executor(args)
        Backend.executor = executor
        PackedTasks.configure(max_num_tasks=args.infer.max_batch_size)
        logger.info("Chitu has been initialized")

        metrics_runtime_context(
            PrometheusMetricsCollector.metric_context_from_distributed()
        ).__enter__()
        collector = PrometheusMetricsCollector.get_instance(is_create=True)
        assert collector.ip is not None
        assert collector.port is not None
        assert collector.addr is not None
        set_endpoint(
            f"instance_{collector.instance_id}_rank_{collector.rank}",
            "prometheus_collector_port",
            collector.ip,
            collector.port,
        )
        PrometheusMetricsCollector.addrs = [collector.addr]

        logger.info(f"Prometheus collector address:{collector.addr}")

        # Only rank 0 monitors (it has all TaskPool data)
        should_start_monitor = rank == 0 and args.multi_inst.n_insts == 1
        if should_start_monitor:
            launch_timeout = float(args.multi_inst.router.launch_timeout)
            collector_addrs = []
            world_size = calculate_parallelism_sizes(
                get_multi_inst_config(collector.instance_id)
            ).world_size
            for endpoint_rank in range(world_size):
                ip, port = get_endpoint(
                    f"instance_{collector.instance_id}_rank_{endpoint_rank}",
                    "prometheus_collector_port",
                    timeout=launch_timeout,
                )
                collector_addrs.append(f"{ip}:{port}")
            start_prometheus_server_and_metrics_monitor(collector_addrs)
    except Exception:
        # Startup failure: the model is not fully loaded, no request/Router/crash
        # reporter exists yet, and no response channel is up — there is no graceful
        # window to serve. Enter the unified crash protocol immediately
        # (immediate=True) so diagnostics are logged and flushed before the hard
        # exit, instead of exiting with a bare traceback.
        if torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
            # Prepend rank ID before the message
            header = ""
            if args.multi_inst.router.is_router:
                header += "[Router]"
            else:
                header += f"[Inst {args.multi_inst.inst_id}]"
            header += f" [Rank {rank}]"
            msg = "\n".join(
                [f"{header} {line}" for line in traceback.format_exc().split("\n")]
            )
        else:
            msg = traceback.format_exc()
        from chitu.serve.crash import report_and_exit

        report_and_exit(f"chitu_init failed:\n{msg}", immediate=True)

    return args


def _update_tasks_preferred_dp_rank(
    task_selector: Optional[Callable[[Task], bool]] = None,
):
    """
    In a multi-DP deployment, each request can be routed to any DP rank.
    This function picks the best rank by balancing two factors:

    1. **Load-balance gate.** If the projected running-task
       spread across ranks is BOTH absolutely and relatively large
       (``(max - min) > abs_threshold`` AND ``max > min * rel_threshold``),
       the fleet is imbalanced -> route to the least-loaded rank, ignoring
       prefix.
    2. **Prefix-cache gate.** Otherwise pick the rank with the best cache hit
       rate. If it clears ``cache_threshold`` -> stick to that rank. Else the
       task has no useful prefix affinity -> seed it onto the least-loaded
       rank so future same-prefix tasks follow the load distribution.

    config via: ``dp_prefix_caching_cache_threshold``,
    ``dp_prefix_caching_balance_abs_threshold``,
    ``dp_prefix_caching_balance_rel_threshold``.

    Args:
        task_selector: An optional predicate that determines whether a task
                       should be assigned the preferred_dp_rank.This function
                       only considers tasks whose ``dp_rank`` is currently ``None``.
                       For such tasks:
                        - Returns True : The task is selected and will receive
                                          the preferred_dp_rank.
                        - Returns False: The task is skipped and no action is taken.
                       If not provided (None), all tasks are considered eligible.
    Returns:
        task_ids_by_dp: List[List[str]]
            A list of length ``dp_size``, where each inner list contains the
            task IDs that are currently assigned to the corresponding DP rank
            (including both task.dp_rank and task.preferred_dp_rank). This list
            reflects the final task distribution after the update and is used
            for subsequent load‑balancing decisions.
    """
    args = get_global_args()
    dp_size = int(args.infer.dp_size)
    enable_prefix_caching = bool(args.infer.enable_prefix_caching)

    if dp_size <= 1:
        return

    # two-layer gate knobs.
    cache_threshold = float(
        getattr(args.infer, "dp_prefix_caching_cache_threshold", 0.5)
    )
    balance_abs_threshold = float(
        getattr(args.infer, "dp_prefix_caching_balance_abs_threshold", 4)
    )
    balance_rel_threshold = float(
        getattr(args.infer, "dp_prefix_caching_balance_rel_threshold", 1.5)
    )

    max_load = -math.inf
    task_ids_by_dp = [[] for _ in range(dp_size)]

    def _min_load_and_rank() -> tuple[int, int]:
        return min(
            [(len(tids), dp_rank) for dp_rank, tids in enumerate(task_ids_by_dp)],
            key=lambda load_and_rank: load_and_rank[0],
        )

    if Backend.cache_managers is not None:
        # paged kv cache
        for dp_rank in range(dp_size):
            task_ids_by_dp[dp_rank] = list(
                Backend.schedulers[dp_rank]
                .cache_manager_dict[MAIN_CACHE_NAME]
                .task_to_cache_ids.keys()
            )
            max_load = max(max_load, len(task_ids_by_dp[dp_rank]))
    else:
        # dense kv cache
        for task in TaskPool.pool.values():
            if task.dp_rank is not None and 0 <= task.dp_rank < dp_size:
                task_ids_by_dp[task.dp_rank].append(task.task_id)
        max_load = max(len(tids) for tids in task_ids_by_dp)

    for task in TaskPool.pool.values():
        if task.dp_rank is not None:
            continue
        if task_selector and not task_selector(task):
            # 跳过task_selector(task)为false的任务
            continue

        min_load, min_load_rank = _min_load_and_rank()

        best_dp_rank = None
        # --- Layer 1: load-balance gate ---
        is_imbalanced = (
            max_load - min_load
        ) > balance_abs_threshold and max_load > min_load * balance_rel_threshold
        if is_imbalanced or not enable_prefix_caching or Backend.cache_managers is None:
            best_dp_rank = min_load_rank
        else:
            # --- Layer 2: prefix-cache gate ---
            best_cached_rate = -1.0
            best_dp_rank = min_load_rank
            for dp_rank in range(dp_size):
                cache_managers = list(Backend.cache_managers[dp_rank].values())
                cached_tokens = task.prefix_tokens_len
                for cache_manager in cache_managers:
                    manager_cached_tokens = (
                        cache_manager.num_cached_blocks(task)
                        * cache_manager.block_size
                        * cache_manager.dcp_size
                    )
                    cached_tokens = min(cached_tokens, manager_cached_tokens)
                if task.prefix_tokens_len > 0:
                    cached_rate = cached_tokens / task.prefix_tokens_len
                else:
                    cached_rate = 0.0
                if cached_rate > best_cached_rate:
                    best_cached_rate = cached_rate
                    best_dp_rank = dp_rank
            if best_cached_rate <= cache_threshold:
                # Weak prefix affinity: seed onto the least-loaded rank so
                # future same-prefix tasks follow the load distribution.
                best_dp_rank = min_load_rank

        task.preferred_dp_rank = best_dp_rank
        if best_dp_rank is not None:
            task_ids_by_dp[best_dp_rank].append(task.task_id)
            max_load = max(max_load, len(task_ids_by_dp[best_dp_rank]))

    return task_ids_by_dp


def _do_pd_scheduler():
    pd_scheduler = get_pd_scheduler_instance()

    if Backend.args.multi_inst.role == "prefill":
        pd_scheduler._bootstrap_check_and_promote()
    elif Backend.args.multi_inst.role == "decode":
        pd_scheduler._decode_check_and_promote()
    else:
        return


@torch.inference_mode()
def chitu_run_main_rank():
    """Execute one inference step on the main (rank-0) process.

    The step is split into three phases:

    1. **Schedule** — schedulers select ready prefill or decode tasks. In DP,
       tasks are assigned to preferred DP ranks for a better load and prefix
       cache hit. In DP, also ensure either all the ranks are running prefill or
       all the ranks are running decode.

    2. **Run** — the Executor dispatches task metadata across TP/PP/DP ranks,
       runs the model (prefill or decode), samples tokens, and collects results.

    3. **Update TaskPool** — completed tasks are removed, running tasks are
       updated with new tokens and status changes.
    """

    # 1. Schedule
    global _last_step_task_type
    task_count_before_schedule = len(TaskPool.pool)
    if (
        Backend.args.multi_inst.role == "prefill"
        or Backend.args.multi_inst.role == "decode"
    ):
        if Backend.args.multi_inst.role == "decode":
            _update_tasks_preferred_dp_rank(
                task_selector=lambda task: task.dp_rank is None
                and task.status == TaskStatus.PDDecodeIncoming
            )
        _do_pd_scheduler()
    for scheduler in Backend.schedulers:
        scheduler.prepare_for_schedule()
    schedule_task_type_order = _infer_schedule_task_type_order(
        Backend.args.multi_inst.role
    )
    if Backend.args.infer.dp_size == 1:
        assert len(Backend.schedulers) == 1
        task_ids = Backend.schedulers[0].schedule(
            strict_allowed_task_type=set(schedule_task_type_order)
        )
    else:
        # New prefill tasks are routed by DP preference assignment above.
        id_and_scheduler_list = list(enumerate(Backend.schedulers))
        task_ids_list = [[]] * len(id_and_scheduler_list)
        for task_type in schedule_task_type_order:
            ready_task_ids_by_dp = _update_tasks_preferred_dp_rank(
                task_selector=lambda task: task.dp_rank is None
                and task.task_type == task_type
                and task.can_schedule()
            )

            for i, scheduler in id_and_scheduler_list:
                task_ids = scheduler.schedule(
                    strict_allowed_task_type={task_type},
                    ready_task_ids=ready_task_ids_by_dp[i],
                )
                task_ids_list[i] = task_ids
            if any((len(task_ids) > 0 for task_ids in task_ids_list)):
                DPTaskCollector.prepare_dp_tasks(task_ids_list)
                for task_ids in task_ids_list:
                    for task_id in task_ids:
                        task = TaskPool.pool.get(task_id)
                        if task is None:
                            continue
                        if getattr(task, "task_type", None) != TaskType.Decode:
                            continue
                        if getattr(task, "pd_sched_wait_end_logged", False):
                            continue
                        task.pd_sched_wait_end_logged = True
                        req_id = getattr(
                            getattr(task, "req", None), "request_id", task_id
                        )
                        pd_stage_logger.debug(
                            PD_STAGE_LOG,
                            "decode.sched_wait.end",
                            req_id,
                        )
                break
        if all(len(task_ids) == 0 for task_ids in task_ids_list):
            DPTaskCollector.prepare_dp_tasks([])
        task_ids = task_ids_list[0]
    all_rank_task_ids = (
        task_ids
        if Backend.args.infer.dp_size == 1
        else [task_id for task_ids in task_ids_list for task_id in task_ids]
    )
    _last_step_task_type = (
        TaskType.Special
        if len(all_rank_task_ids) == 0
        else TaskPool.pool[all_rank_task_ids[0]].task_type
    )

    for task_id in all_rank_task_ids:
        task = TaskPool.pool[task_id]
        task.req.trace_data.debug(
            {
                "name": "Task Scheduled",
                "task_type": task.task_type.name,
                "rank": task.dp_rank or 0,
                "length": task.prefix_tokens_len,
            }
        )

    # 2. Run
    if task_ids or DPTaskCollector.has_available_tasks():
        logger.debug(f"Processing {task_ids}")
        if task_ids:
            for task_id in task_ids:
                task = TaskPool.pool.get(task_id)
                if task is None:
                    continue
                if getattr(task, "task_type", None) != TaskType.Decode:
                    continue
                if getattr(task, "pd_sched_wait_end_logged", False):
                    continue
                task.pd_sched_wait_end_logged = True
                req_id = getattr(getattr(task, "req", None), "request_id", task_id)
                pd_stage_logger.debug(
                    PD_STAGE_LOG,
                    "decode.sched_wait.end",
                    req_id,
                )
        tasks = PackedTasks(task_ids)
    else:
        tasks = PackedTasksBase(
            num_tasks=len(task_ids),
            task_ids=task_ids,
            task_type=TaskType.Special,
            payload_type=SerializedPackedTasksPayloadType.Empty,
        )
    backend_payload_type = Backend.executor.step(tasks)
    _last_step_task_type = (
        tasks.task_type
        if tasks.payload_type != SerializedPackedTasksPayloadType.Empty
        and tasks.task_type in (TaskType.Prefill, TaskType.Decode)
        else None
    )

    # 3. Update TaskPool
    task_ids = TaskCollector.get_update_task_ids()
    if Backend.args.multi_inst.role == "prefill":
        pd_scheduler = get_pd_scheduler_instance()
        transfer_done_ids = pd_scheduler.kv_manager.get_all_transfer_done()
        for task_id in transfer_done_ids:
            task = TaskPool.pool.get(task_id)
            if task is None:
                continue  # already cleaned up (e.g. pd_decode_fail won the race)
            task.req.set_finish_reason(FinishReason.PREFILL_ONLY)
            task.set_stopped()
        task_ids += transfer_done_ids
    task_ids = TaskPool.id_list
    task_ids = [task_id for task_id in task_ids if TaskPool.pool.get(task_id)]
    # Partition: tasks with dp_rank go through scheduler.update(); tasks
    # without dp_rank (P-side, where only D sets it) that need removal are
    # removed directly. Stopped tasks without a DP assignment must not block
    # terminate-drain forever.
    has_dp = []
    no_dp_remove = []
    for task_id in task_ids:
        if TaskPool.pool[task_id].dp_rank is not None:
            has_dp.append(task_id)
        elif TaskPool.pool[task_id].need_remove():
            no_dp_remove.append(task_id)
    for task_id in no_dp_remove:
        TaskPool.remove(task_id)
    if no_dp_remove:
        logger.info(f"[chitu_run] removed no-dp_rank stopped tasks: {no_dp_remove}")
    task_ids = has_dp
    DPTaskCollector.clear_last_packedtasks()

    # Collect tasks by DP rank. All tasks that have run should have dp_rank.
    task_ids_per_dp = [[] for _ in range(Backend.args.infer.dp_size)]
    for task_id in task_ids:
        dp_rank = TaskPool.pool[task_id].dp_rank
        task_ids_per_dp[dp_rank].append(task_id)

    # tasks from the model-running tasks (task_ids) which will not run anymore
    removed_task_ids = []
    for i in range(Backend.args.infer.dp_size):
        dp_local_removed_task_ids = Backend.schedulers[i].update(task_ids_per_dp[i])
        removed_task_ids += dp_local_removed_task_ids
    Backend.executor.end_task_step(removed_task_ids)
    if Backend.args.multi_inst.role == "decode":
        # Reap after the final task is removed: an idle service may not run
        # another scheduling step to finish its deferred transfer cleanup.
        get_pd_scheduler_instance()._reap_deferred_kv_teardown()
    # Rank zero owns scheduling. Sample after removals and deferred KV cleanup.
    PrometheusMetricsCollector.refresh_worker_metrics(
        request_event=backend_payload_type == SerializedPackedTasksPayloadType.Prefill
        or len(TaskPool.pool) != task_count_before_schedule
        or bool(removed_task_ids or no_dp_remove)
    )
    return backend_payload_type


@torch.inference_mode()
def chitu_run():
    rank = torch.distributed.get_rank()
    try:
        global _last_step_task_type
        check_alloc_retries()
        if rank != 0:
            payload_type = Backend.executor.step(None)
            _last_step_task_type = None
            return payload_type
        return chitu_run_main_rank()
    except Exception as e:
        # Prepend rank ID before the message
        msg = "\n".join(
            [f"[Rank {rank}] {line}" for line in traceback.format_exc().split("\n")]
        )
        raise Exception(
            msg
        ) from None  # `msg` already contains traceback, so raise from None


_last_alloc_retries = 0


def check_alloc_retries():
    """Log a warning if PyTorch's CUDA allocator had to retry allocations.

    Retried allocations indicate memory fragmentation — the allocator had to
    free cached memory and re-request it from CUDA.  Frequent retries degrade
    performance significantly and usually mean ``memory_utilization`` is set too
    high for the current workload.
    """
    global _last_alloc_retries
    cur_alloc_retries = torch.cuda.memory_stats(torch.cuda.current_device())[
        "num_alloc_retries"
    ]
    if cur_alloc_retries > _last_alloc_retries:
        logger.warning(
            f"{cur_alloc_retries - _last_alloc_retries} allocations succeeded only "
            f"after retrying (freeing memory from PyTorch allocator to CUDA and then "
            f"allocating them back). This will significantly reduce the performance. "
            f"Please try reducing memory usage, for example by lowering "
            f"`infer.memory_utilization`."
        )
    _last_alloc_retries = cur_alloc_retries


async def start_enhanced_scheduler_service(rank: int, multi_inst, args):
    # only main rank of dp group start enhanced scheduler service
    instance_id = args.multi_inst.inst_id
    if rank != 0:
        logger.warning(
            f"[Enhanced Scheduler {instance_id}] only main rank of dp group start Enhanced Scheduler service"
        )
        return

    logger.warning(f"[Enhanced Scheduler {instance_id}] Starting...")

    # Initialize ZMQ
    context = zmq.asyncio.Context()

    # Receive request socket
    request_socket = context.socket(zmq.PULL)
    request_socket.setsockopt(zmq.LINGER, 0)
    # Bind the TCP server to a random port on the non-wildcard ip, then
    # register it in the coordinator under role `instance_<id>`.
    request_ip = get_local_ip()
    request_port = request_socket.bind_to_random_port(f"tcp://{request_ip}")
    set_endpoint(f"instance_{instance_id}", "request_port", request_ip, request_port)
    request_address = f"tcp://{request_ip}:{request_port}"
    logger.warning(
        f"[Enhanced Scheduler {instance_id}] Listening to requests: {request_address}"
    )

    # Send statistics socket
    stats_socket = context.socket(zmq.PUSH)
    stats_socket.setsockopt(zmq.LINGER, 0)
    # Get the router stats endpoint from the coordinator, then connect to it.
    stats_ip, stats_port = get_endpoint("router", "stats_port")
    stats_address = f"tcp://{stats_ip}:{stats_port}"  # Router stats endpoint
    stats_socket.connect(stats_address)
    logger.warning(
        f"[Enhanced Scheduler {instance_id}] connected to stats service: {stats_address}"
    )

    # Start the crash reporter (instance -> Router, msg_type="crash") so the DP
    # Router can terminate in-flight requests when this instance crashes — same
    # mechanism as PD. Mirrors pd_service._init_sockets.
    from chitu.serve.crash import start_crash_reporter, maybe_start_test_crash_injection

    start_crash_reporter(stats_address, instance_id, PDSchedulerMode.UNIFIED.value)
    maybe_start_test_crash_injection(PDSchedulerMode.UNIFIED.value)

    # Start DP Token Manager
    try:
        logger.warning(
            f"[Enhanced Scheduler {instance_id}] Starting DP Token Manager, group ID={instance_id}"
        )
        await start_dp_token_manager(instance_id)
        logger.warning(
            f"[Enhanced Scheduler {instance_id}] DP Token Manager started successfully"
        )
    except Exception as e:
        logger.exception(
            f"[Enhanced Scheduler {instance_id}] DP Token Manager failed to start"
        )
        return

    # Wire capacity-exceeded callback (mirrors PDInstanceRequestManager.set_token_manager).
    # Without it, stop_stream emits no "error" keyword, making the termination invisible.
    token_manager = get_dp_token_manager(instance_id)
    if token_manager is not None:
        _token_sender = token_manager.token_sender

        def _capacity_error(request_id: str, message: str) -> None:
            _token_sender.send_error(request_id, message)

        for scheduler in Backend.schedulers or []:
            scheduler._pd_exceeds_capacity_callback = _capacity_error

    # Performance statistics
    processed_requests = 0
    start_time = time.time()

    logger.warning(
        f"[Enhanced Scheduler {instance_id}] Starting to process requests, scheduler listening to requests on {request_address}"
    )
    last_num_blocks = 0
    last_block_size = 0
    try:
        while True:
            if Backend.state == BackendState.Terminated:
                break

            # Check if there are requests
            if await request_socket.poll(timeout=100):  # 100ms timeout
                try:
                    # Receive request
                    data = await request_socket.recv()
                    request_data = msgpack.unpackb(data, raw=False)

                    logger.info(
                        f"[Enhanced Scheduler {instance_id}] Received request: {request_data.get('request_id', 'unknown')}"
                    )

                    # Process request
                    await process_scheduler_request(rank, request_data)
                    processed_requests += 1

                except Exception as e:
                    logger.error(
                        f"[Enhanced Scheduler {instance_id}] Failed to process request: {e}"
                    )

            # Send statistics periodically
            current_time = time.time()
            # Send statistics every second
            if (current_time - start_time) >= 1.0:
                elapsed = current_time - start_time
                throughput = processed_requests / elapsed

                # Router load stats for this scheduler process.
                from chitu.metrics.task_stats import count_router_load

                running_requests, waiting_requests = count_router_load()
                evicted_blk_hashes = []
                num_blocks = 0
                block_size = None
                try:
                    num_managers = len(Backend.cache_managers)
                    for cache_manager_dict in Backend.cache_managers:
                        if block_size is None:
                            # Router's wire block_size is the prefix-hash token span:
                            # physical page tokens * DCP size, matching manager hashes.
                            block_size = (
                                cache_manager_dict[MAIN_CACHE_NAME].block_size
                                * cache_manager_dict[MAIN_CACHE_NAME].dcp_size
                            )
                        assert (
                            block_size
                            == cache_manager_dict[MAIN_CACHE_NAME].block_size
                            * cache_manager_dict[MAIN_CACHE_NAME].dcp_size
                        ), f"The block size of all main cache managers in the same instance should be the same. "

                        num_blocks += cache_manager_dict[MAIN_CACHE_NAME].num_blocks

                        # Send only incremental evictions
                        if hasattr(
                            cache_manager_dict[MAIN_CACHE_NAME],
                            "pop_evicted_blk_hashes",
                        ):
                            evicted_blk_hashes.extend(
                                cache_manager_dict[
                                    MAIN_CACHE_NAME
                                ].pop_evicted_blk_hashes(
                                    max_items=(512 // num_managers)
                                )
                            )

                except Exception as cache_e:
                    logger.error(
                        f"[Enhanced Scheduler {instance_id}] collect cache stats failed: {cache_e}"
                    )

                try:
                    stats = {
                        "local_instance_id": instance_id,
                        "running_requests": int(running_requests),
                        "waiting_requests": int(waiting_requests),
                        "pending_tokens": 0,  # TODO: calculate pending tokens
                        "throughput_tokens_per_sec": throughput,
                        "last_update_time": current_time,
                        "heartbeat": True,
                        # A non-PD instance sends no KV to a peer; the field keeps
                        # the heartbeat shape identical to the PD one.
                        "kv_send_inflight": 0,
                    }

                    # num_blocks, block_size, evicted_blk_hashes这3个参数有变动时才传输
                    if num_blocks != last_num_blocks:
                        stats["num_blocks"] = num_blocks
                        last_num_blocks = num_blocks
                    if block_size != last_block_size:
                        stats["block_size"] = block_size
                        last_block_size = block_size
                    if evicted_blk_hashes:
                        stats["evicted_blk_hashes"] = evicted_blk_hashes

                    stats_data = msgpack.packb(stats)
                    await stats_socket.send(stats_data)
                    logger.debug(
                        f"[Enhanced Scheduler {instance_id}] throughput: {throughput:.2f}"
                    )
                except Exception as e:
                    logger.error(
                        f"[Enhanced Scheduler {instance_id}] throughput send failed: {e}"
                    )

                # Reset counter
                processed_requests = 0
                start_time = current_time

    except KeyboardInterrupt:
        logger.warning(f"[Enhanced Scheduler {instance_id}] Received interrupt signal")
    except Exception as e:
        logger.error(f"[Enhanced Scheduler {instance_id}] Service exception: {e}")
    finally:
        # Notify the router that this instance has fully drained before tearing
        # down sockets. This lets /terminate_engine keep token/request routers
        # alive until late tokens and finish messages have been received.
        try:
            terminated_stats = {
                "local_instance_id": instance_id,
                "running_requests": 0,
                "waiting_requests": 0,
                "pending_tokens": 0,
                "throughput_tokens_per_sec": 0.0,
                "last_update_time": time.time(),
                "heartbeat": False,
                "terminated": True,
            }
            await stats_socket.send(msgpack.packb(terminated_stats))
        except Exception:
            logger.exception(
                f"[Enhanced Scheduler {instance_id}] failed to send termination ack"
            )

        # Clean up resources
        request_socket.close(0)
        stats_socket.close(0)
        context.destroy(linger=0)
        logger.warning(f"[Enhanced Scheduler {instance_id}] Service stopped")


def flush_local_prefix_cache() -> dict:
    """Drop idle prefix-cache metadata on this instance.
    The function only flushes when no request is active locally. Active KV blocks
    are left untouched to avoid invalidating an in-flight task.
    """
    if len(TaskPool.pool) + len(TaskPool.pending_queue) > 0:
        raise RuntimeError("cannot flush cache while requests are active")
    cache_managers = Backend.cache_managers or []

    # 先探测是否有busy状态
    busy = []
    for dp_rank, cache_manager_dict in enumerate(cache_managers):
        for name, manager in cache_manager_dict.items():
            if not hasattr(manager, "has_active_blocks"):
                continue
            if manager.has_active_blocks():
                busy.append(
                    {
                        "dp_rank": dp_rank,
                        "manager": name,
                        "active_blocks": len(getattr(manager, "active_blocks", [])),
                    }
                )
    if busy:
        raise RuntimeError(f"cannot flush cache while KV blocks are active: {busy}")

    # 实施flush
    flushed_blocks = 0
    touched = []
    for dp_rank, cache_manager_dict in enumerate(cache_managers):
        for name, manager in cache_manager_dict.items():
            if not hasattr(manager, "clear_prefix_cache"):
                continue
            n_idle_blocks = len(getattr(manager, "cached_idle_blocks", {}))
            manager.clear_prefix_cache()
            flushed_blocks += n_idle_blocks
            touched.append(
                {"dp_rank": dp_rank, "manager": name, "flushed_blocks": n_idle_blocks}
            )
    return {"status": "success", "flushed_blocks": flushed_blocks, "managers": touched}


async def process_scheduler_request(rank: int, request_data: dict):
    """Handle scheduling requests from Router"""
    try:
        if is_terminate_engine_message(request_data):
            Backend.state = BackendState.Terminating
            logger.info("Terminate_engine received. Draining in-flight requests")
            return

        if is_flush_cache_message(request_data):
            try:
                result = flush_local_prefix_cache()
                logger.info("flush_cache applied: %s", result)
            except Exception as e:
                logger.exception(f"flush_cache failed: {e}")
            return

        if is_abort_request_message(request_data):
            # The user connection went away: stop this request instead of
            # running it to completion for nobody. Regular (non-PD) instances run
            # the plain engine-side abort; PD instances never reach here (their
            # scheduler service handles the message in pd_scheduler).
            request_id = request_data.get("request_id")
            if request_id:
                found = abort_task(request_id)
                logger.info(
                    "abort_request received: req_id=%s reason=%s stopped=%s",
                    request_id,
                    request_data.get("reason", ""),
                    found,
                )
            else:
                logger.warning("abort_request received without request_id")
            return

        if is_profile_message(request_data):
            from chitu.serve.common import enqueue_profile_payload

            enqueue_profile_payload(request_data["payload"])
            return

        # Create UserRequest
        from chitu.testing.exception import test_inject_exception_request_build_failure

        test_inject_exception_request_build_failure()
        user_request = UserRequest.from_dict(request_data)
        request_id = user_request.request_id

        # Create Task, honoring stop/ignore_eos semantics from request_data
        stop_with_eos = True
        if request_data.get("ignore_eos"):
            stop_with_eos = False
        elif not request_data.get("stop_with_eos"):
            stop_with_eos = False

        task = Task(task_id=request_id, req=user_request, stop_with_eos=stop_with_eos)

        # Router capping only knows the global `infer.max_seq_len`, but this
        # instance may be smaller. Re-cap against this instance's own limit.
        max_seq_len = get_global_args().infer.max_seq_len
        capped_max_new_tokens = cap_max_new_tokens_for_instance(
            task.req.max_new_tokens,
            task.prefix_tokens_len,
            len(task.req.generated_tokens),
            max_seq_len,
        )
        if capped_max_new_tokens < task.req.max_new_tokens:
            logger.warning(
                f"clamp max_new_tokens: req_id={request_id} "
                f"prompt_len={task.prompt_len} max_seq_len={max_seq_len} "
                f"max_new_tokens={task.req.max_new_tokens} -> {capped_max_new_tokens}"
            )
            task.req.max_new_tokens = capped_max_new_tokens

        try:
            instance_id = get_global_args().multi_inst.inst_id
            token_manager = get_dp_token_manager(instance_id)
            # ensure token manager started
            await token_manager.start()
            if token_manager is not None:
                # Wrap Task to enable token sending
                wrapped_task = token_manager.wrap_task(task)
                TaskPool.add(wrapped_task)
            else:
                # If Token Manager not initialized, add the original Task directly
                TaskPool.add(task)

        except Exception as e:
            # If DP Token Manager acquisition fails, fall back to original Task
            logger.error(
                f"[Enhanced Scheduler {instance_id}] Failed to get DP Token Manager: {e}"
            )
            TaskPool.add(task)
            logger.warning(
                f"[Enhanced Scheduler {instance_id}] Fallback to original task: {request_id}"
            )

        logger.debug(
            f"[Enhanced Scheduler {instance_id}] Request handled: {request_id}"
        )

    except Exception as e:
        instance_id = get_global_args().multi_inst.inst_id
        logger.error(
            f"[Enhanced Scheduler {instance_id}] Failed to process request: {e}"
        )
        logger.error(
            f"[Enhanced Scheduler {instance_id}] Error details: {traceback.format_exc()}"
        )


def chitu_start():
    Backend.state = BackendState.Running


def chitu_terminate():
    if torch.distributed.get_rank() == 0:
        Backend.state = BackendState.Terminated
        terminated_task = PackedTasksBase(
            num_tasks=0,
            payload_type=SerializedPackedTasksPayloadType.TerminateBackend,
        )
        Backend.executor.step(terminated_task)
        try:
            from chitu.dp_token_sender import close_dp_token_managers

            close_dp_token_managers()
        except Exception:
            logger.exception("Failed to close DP token managers")
    stop_metrics_monitor()
    PrometheusMetricsCollector.stop_instance()


def chitu_is_terminated():
    return Backend.state == BackendState.Terminated
