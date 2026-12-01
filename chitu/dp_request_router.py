# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""
Request Router for lightweight two-level data parallel scheduling.
Handles inter-batch data parallel request distribution.
"""

import asyncio
import os
import logging
import random
import math
import time
import traceback
from collections import defaultdict, deque, OrderedDict
from dataclasses import dataclass, field
from chitu.finish_reason import FinishReason
from chitu.global_vars import (
    get_global_args,
    get_multi_inst_config,
    is_classic_pd_disagg,
    is_independent_multi_inst,
    get_multi_inst_ids_by_role,
)
from chitu.distributed.coordinator import set_endpoint, get_endpoint
from chitu.boot.arg_utils import calculate_parallelism_sizes
from chitu.boot.tcp_ip import get_local_ip
import zmq
import zmq.asyncio
import msgpack
from typing import Optional


def _global_args():
    """get_global_args() with the None case ruled out for the type checker."""
    args = get_global_args()
    assert args is not None, "global args are not initialised"
    return args


from chitu.task import UserRequest
from chitu.kv_cache.prefix_caching import (
    NONE_BLK_HASH,
    hash_fn_cached,
)
from chitu.metrics import start_prometheus_server_and_metrics_monitor
from chitu.metrics.prometheus_collector import (
    PrometheusMetricsCollector,
    inc_request_timeouts,
    observe_e2e_duration,
)
from chitu.metrics.registry import get_active_metrics_runtime
from chitu.dp_router import (
    get_request_router,
    get_token_router,
    set_global_request_router,
    remove_request_everywhere,
)
from chitu.serve.crash import (
    MSG_TYPE_CRASH,
    is_dying,
    is_shutting_down,
    report_and_exit,
    get_crash_reason,
    set_shutting_down,
)

logger = logging.getLogger(__name__)


@dataclass
class SchedulerStats:
    """Statistics from Enhanced Schedulers for load balancing."""

    local_instance_id: int
    running_requests: int
    waiting_requests: int
    pending_tokens: int
    throughput_tokens_per_sec: float
    last_update_time: float
    last_heartbeat_time: float = 0.0  # last heartbeat timestamp
    is_alive: bool = True  # alive status flag
    max_seq_len: Optional[int] = None
    num_blocks: Optional[int] = (
        None  # total number of blocks of cache_managers in instance
    )
    block_size: Optional[int] = None  # block size of cache_managers in instance
    evicted_blk_hashes: list[str] = field(
        default_factory=list
    )  # evicted block hash values returned from the instance
    kv_send_inflight: int = 0  # this instance's KV transfers on the wire


@dataclass
class RouterLoadReservation:
    local_instance_id: int
    pending_tokens: int
    reserved_at: float


from chitu.schemas.serve_config import RouterConfig as ServeRouterConfig

NUM_ESTIMATED_TOKENS_PER_REQ = 100
PENDING_TOKENS_WEIGHT = 1 / NUM_ESTIMATED_TOKENS_PER_REQ  # 0.01

TERMINATE_ENGINE_MESSAGE_TYPE = "terminate_engine"
FLUSH_CACHE_MESSAGE_TYPE = "flush_cache"
ABORT_REQUEST_MESSAGE_TYPE = "abort_request"


def is_terminate_engine_message(request_data: dict) -> bool:
    return request_data.get("type") == TERMINATE_ENGINE_MESSAGE_TYPE


def build_terminate_engine_message() -> dict:
    return {"type": TERMINATE_ENGINE_MESSAGE_TYPE}


def is_flush_cache_message(request_data: dict) -> bool:
    return request_data.get("type") == FLUSH_CACHE_MESSAGE_TYPE


def build_flush_cache_message() -> dict:
    return {"type": FLUSH_CACHE_MESSAGE_TYPE}


def is_abort_request_message(request_data: dict) -> bool:
    return request_data.get("type") == ABORT_REQUEST_MESSAGE_TYPE


def build_abort_request_message(
    request_id: str, reason: str = "client disconnected"
) -> dict:
    """Control message asking an instance to stop one in-flight request.

    Sent by the Router when the user connection goes away: the instance must
    drop the task (and the KV blocks it holds) instead of generating a response
    nobody will read.
    """
    return {
        "type": ABORT_REQUEST_MESSAGE_TYPE,
        "request_id": request_id,
        "reason": reason,
    }


def is_profile_message(request_data: dict) -> bool:
    return request_data.get("__chitu_msg_type") == "profile"


class RoutePolicy:
    def __init__(self, config):
        self.config = config
        self.scheduler_stats: dict[int, SchedulerStats] = {}
        self.algorithm = getattr(
            self.config,
            "routing_algorithm",
            "power_of_two_choices",
        )
        # admission control: per-scheduler running_requests cap
        self.max_inflight_per_scheduler = max(
            1, int(getattr(config, "max_inflight_per_instance", "24"))
        )

    @property
    def max_support_prompt_length(self):
        """The max supported length of prompt tokens."""

        def max_prompt_length_from_stats(stats: SchedulerStats):
            return min(
                (stats.num_blocks or 0) * (stats.block_size or 0),
                stats.max_seq_len or 0,
            )

        max_prompt_lengths = [
            max_prompt_length_from_stats(stats)
            for stats in self.scheduler_stats.values()
        ]
        max_support_prompt_length = max(max_prompt_lengths + [0])
        if max_support_prompt_length == 0:
            logger.warning_once(
                f"KV Cache num_block and block_size are unknown, skip checking prompt token length"
            )
            max_support_prompt_length = float("inf")
        return max_support_prompt_length

    def update_stats(self, stats: SchedulerStats):
        """Update statistics from Enhanced Schedulers."""
        self.scheduler_stats[stats.local_instance_id] = stats
        logger.debug(
            f"Updated stats for scheduler {stats.local_instance_id}, stats: {stats}"
        )

    def _running_requests_for_routing(self, local_instance_id: int) -> int:
        # FIXME: worker currently hard-code running_requests to 0, so this will
        # always return 0. This fuction should be overrided/prohibited
        return self.scheduler_stats[local_instance_id].running_requests

    def eligible_schedulers(
        self,
        candidate_ids: Optional[list[int]] = None,
        *,
        allow_overflow: bool = True,
    ) -> list[int]:
        """Prefer under-cap alive candidates, optionally allowing overflow.

        Length buckets disable overflow so a full bucket can spill into a
        larger compatible bucket instead of admitting more requests locally.
        """
        alive: list[int] = []
        under_cap: list[int] = []
        candidates = self.scheduler_stats if candidate_ids is None else candidate_ids
        for s_id in candidates:
            stats = self.scheduler_stats[s_id]
            if stats.is_alive:
                alive.append(s_id)
                if (
                    self._running_requests_for_routing(s_id)
                    < self.max_inflight_per_scheduler
                ):
                    under_cap.append(s_id)
        return under_cap if under_cap or not allow_overflow else alive

    def remember_request(
        self,
        request: UserRequest,
        local_instance_id: int,
        pending_tokens: Optional[int] = None,
    ) -> None:
        pass

    def forget_request(self, request_id: str) -> None:
        pass

    def remove_request(self, request_id: str):
        pass

    def request_instance(self, request_id: str) -> Optional[int]:
        """local_instance_id currently serving ``request_id``, if known."""
        return None

    def reap_stale_reservations(self) -> None:
        """Drop load reservations whose owner is assumed to be gone.

        Policies that reserve capacity must override this. Callers invoke it
        before admission decisions that can reject a request without going
        through ``select_scheduler``, so a leaked reservation cannot block a
        scheduler forever.
        """
        pass


class LoadBalancer(RoutePolicy):
    """Load balancing algorithms for request routing."""

    def __init__(self, config: ServeRouterConfig):
        super().__init__(config)
        # One cursor per candidate set. A single shared cursor is modulo-indexed
        # by the current candidate count, so it keeps landing on the same index
        # whenever the candidate set size alternates — which it does once the
        # candidates are length buckets.
        self.round_robin_counters: dict[tuple[int, ...], int] = {}
        self.last_selected_scheduler_id: Optional[int] = None
        self.w_pending_tokens = float(PENDING_TOKENS_WEIGHT)
        # Prefill-token equivalents charged for one request that is past its first
        # token, used by the token-denominated queue estimate below.
        self.decode_token_equiv = float(
            getattr(config, "router_decode_token_equiv", 16.0)
        )

        # router maintains its own state to comupte load score
        self.router_reservations: OrderedDict[str, RouterLoadReservation] = (
            OrderedDict()
        )
        self.router_running_requests: dict[int, int] = defaultdict(int)
        self.router_pending_tokens: dict[int, int] = defaultdict(int)
        self.router_reservation_timeout_s = max(
            0.0, float(config.router_local_reservation_timeout_s)
        )
        logger.info(
            f"[LOAD_BALANCER] max_inflight_per_scheduler: {self.max_inflight_per_scheduler}"
        )

    def _running_requests_for_routing(self, local_instance_id: int) -> int:
        return self.router_running_requests[local_instance_id]

    def _pending_tokens_for_routing(self, local_instance_id: int) -> int:
        return self.router_pending_tokens[local_instance_id]

    def _reserve_router_load(
        self, request_id: str, local_instance_id: int, pending_tokens: int
    ) -> None:
        self._release_router_reservation(request_id)
        self.router_reservations[request_id] = RouterLoadReservation(
            local_instance_id=local_instance_id,
            pending_tokens=pending_tokens,
            reserved_at=time.monotonic(),
        )
        self.router_running_requests[local_instance_id] += 1
        self.router_pending_tokens[local_instance_id] += pending_tokens

    def _release_router_reservation(self, request_id: str) -> None:
        reservation = self.router_reservations.pop(request_id, None)
        if reservation is None:
            return
        local_instance_id = reservation.local_instance_id
        self.router_running_requests[local_instance_id] -= 1
        self.router_pending_tokens[local_instance_id] -= reservation.pending_tokens

    def _release_router_pending_tokens(self, request_id: str) -> None:
        reservation = self.router_reservations.get(request_id)
        if reservation is None:
            return
        local_instance_id = reservation.local_instance_id
        self.router_pending_tokens[local_instance_id] -= reservation.pending_tokens
        reservation.pending_tokens = 0

    def reap_stale_reservations(self) -> None:
        self._reap_stale_router_reservations()

    def _reap_stale_router_reservations(self) -> None:
        """Release timed-out reservations in monotonic insertion order."""
        if self.router_reservation_timeout_s == 0:
            return
        deadline = time.monotonic() - self.router_reservation_timeout_s
        while self.router_reservations:
            request_id, reservation = next(iter(self.router_reservations.items()))
            if reservation.reserved_at > deadline:
                break
            logger.warning(
                "[REQUEST_ROUTER] expiring stale router load reservation, "
                f"request_id={request_id}, local_instance_id={reservation.local_instance_id}, "
                f"age_s={time.monotonic() - reservation.reserved_at:.1f}"
            )
            self._release_router_reservation(request_id)

    def get_router_load(self, local_instance_id: int) -> tuple[int, int]:
        self._reap_stale_router_reservations()
        return (
            self.router_running_requests[local_instance_id],
            self.router_pending_tokens[local_instance_id],
        )

    def _estimate_pending_tokens(
        self, request: UserRequest, local_instance_id: int
    ) -> int:
        return len(request.prompt_tokens)

    def remember_request(
        self,
        request: UserRequest,
        local_instance_id: int,
        pending_tokens: Optional[int] = None,
    ) -> None:
        if pending_tokens is None:
            pending_tokens = self._estimate_pending_tokens(request, local_instance_id)
        self._reserve_router_load(
            request.request_id,
            local_instance_id,
            pending_tokens,
        )

    def forget_request(self, request_id: str) -> None:
        if is_independent_multi_inst():
            # prefill is done but dp instance still need to do decode task
            self._release_router_pending_tokens(request_id)
        else:
            # prefill is done and prefill instance dont need to do decode task
            self._release_router_reservation(request_id)

    def remove_request(self, request_id: str):
        self._release_router_reservation(request_id)

    def request_instance(self, request_id: str) -> Optional[int]:
        reservation = self.router_reservations.get(request_id)
        if reservation is None:
            return None
        return reservation.local_instance_id

    def _round_robin(self, eligible_ids: list[int]) -> int:
        candidates = tuple(eligible_ids)
        idx = self.round_robin_counters.get(candidates, 0) % len(candidates)
        self.round_robin_counters[candidates] = idx + 1
        return eligible_ids[idx]

    def _least_loaded(self, eligible_ids: list[int]) -> int:
        min_load = float("inf")
        best_scheduler = eligible_ids[0]
        for s_id in eligible_ids:
            load_score = self._load_score(s_id)
            if load_score < min_load:
                min_load = load_score
                best_scheduler = s_id
        return best_scheduler

    def _power_of_two_choices(self, eligible_ids: list[int]) -> int:
        if len(eligible_ids) < 2:
            return eligible_ids[0]
        c1, c2 = random.sample(eligible_ids, 2)
        load1 = self._load_score(c1)
        load2 = self._load_score(c2)
        logger.info(
            f"[LOAD_BALANCER] power_of_two_choices: c1={c1}, load1={load1:.3f}; c2={c2}, load2={load2:.3f}"
        )
        if load1 == load2 and self.last_selected_scheduler_id in (c1, c2):
            return c2 if c1 == self.last_selected_scheduler_id else c1
        return c1 if load1 <= load2 else c2

    def _load_score(self, local_instance_id: int) -> float:
        return self._pending_tokens_for_routing(
            local_instance_id
        ) * self.w_pending_tokens + self._running_requests_for_routing(
            local_instance_id
        )

    def prefill_queue_tokens(self, local_instance_id: int) -> float:
        """Prefill work queued ahead of a new request, in prompt tokens.

        ``_load_score`` answers the same question in request units, which is all
        the pure load-balancing algorithms need. Weighing queueing against cached
        tokens needs it denominated in tokens instead, because the same queue
        depth is cheap when it holds short prompts and ruinous when it holds long
        ones.

        Router-local pending tokens already cover every request that still owes a
        prefill. Under unified DP a request that has produced its first token
        keeps its slot in ``router_running_requests`` while its pending tokens
        drop to zero, so it only steals decode step time from a new prefill, which
        ``decode_token_equiv`` prices in. Requests still owing a prefill are
        counted by both terms; at a few tokens each that overlap is noise next to
        a prompt, and it usefully breaks ties on equal pending tokens.
        """
        return (
            self._pending_tokens_for_routing(local_instance_id)
            + self._running_requests_for_routing(local_instance_id)
            * self.decode_token_equiv
        )

    def select_scheduler(
        self,
        request: Optional[UserRequest] = None,
        *,
        eligible_ids: Optional[list[int]] = None,
        algorithm: Optional[str] = None,
    ) -> int:
        """Select scheduler by the configured load-balancing strategy."""
        self._reap_stale_router_reservations()
        if eligible_ids is None:
            eligible_ids = self.eligible_schedulers()
        if not eligible_ids:
            raise RuntimeError("No eligible schedulers available for request routing.")

        logger.debug(
            f"[LOAD_BALANCER] Starting scheduler selection with algorithm: {algorithm}, candidates={eligible_ids}"
        )

        if algorithm is None:
            algorithm = self.algorithm

        if algorithm == "round_robin":
            selected_scheduler_id = self._round_robin(eligible_ids)
        elif algorithm == "least_loaded":
            selected_scheduler_id = self._least_loaded(eligible_ids)
        elif algorithm == "power_of_two_choices":
            selected_scheduler_id = self._power_of_two_choices(eligible_ids)
        else:
            raise ValueError(f"Unknown load balance algorithm: {algorithm}")

        self.last_selected_scheduler_id = selected_scheduler_id
        return selected_scheduler_id


class PrefixCacheAwarePolicy(LoadBalancer):
    """Prefix cache aware policy"""

    def __init__(self, config: ServeRouterConfig):
        super().__init__(config)

        # Two-layer gate prefix cache aware
        #  - cache_threshold: min prefix match_rate to stick to the prefix host.
        #  - balance_abs/rel_threshold: only rebalance when the load spread is
        #    BOTH absolutely and relatively large.
        self.cache_threshold = float(getattr(config, "router_cache_threshold", 0.5))
        self.balance_abs_threshold = float(
            getattr(config, "router_balance_abs_threshold", 32)
        )
        self.balance_rel_threshold = float(
            getattr(config, "router_balance_rel_threshold", 1.1)
        )

        # Router-side per-instance shadow cache (LRU by block hash).
        # The element lifecycle of the LRU :
        #  - insert block hashes of the request at SELECT time (remember_request),
        #    so same-burst requests see prior placements; refreshed at first token.
        #  - evict the oldest hash when over LRU capacity.
        self.cached_blocks: dict[int, OrderedDict[str, None]] = {}

        # Per-instance cache metadata from stats channel.
        self.instances_num_total_blocks: dict[int, int] = {}
        self.instances_block_size: dict[int, int] = {}

        # Remember routed requests until first token; hashes are built lazily in
        # ``insert_req_blocks`` so shadow-cache insert sees ``block_size`` from stats
        # even when routing happened before the first prefill stats heartbeat.
        self.req_to_request: dict[str, UserRequest] = {}
        self.req_to_scheduler: dict[str, int] = {}

        # Remember hashes evicted from the shadow LRU until instance eviction reports arrive.
        self.evict_buffer: dict[int, OrderedDict[str, float]] = {}
        self.evict_buffer_size = max(
            1, int(getattr(config, "router_evict_buffer_size", 64))
        )

    def clear_prefix_cache(self):
        self.cached_blocks.clear()
        self.evict_buffer.clear()
        self.req_to_request.clear()
        self.req_to_scheduler.clear()

    def update_stats(self, stats: SchedulerStats):
        super().update_stats(stats)
        if isinstance(stats.num_blocks, int) and stats.num_blocks > 0:
            self.instances_num_total_blocks[stats.local_instance_id] = stats.num_blocks
        if isinstance(stats.block_size, int) and stats.block_size > 0:
            self.instances_block_size[stats.local_instance_id] = stats.block_size
        self.apply_instance_evicts(stats.local_instance_id, stats.evicted_blk_hashes)

    def build_req_block_hashes(
        self,
        request: UserRequest,
        local_instance_id: int,
        *,
        include_generated_tokens: bool = False,
    ) -> list[Optional[str]]:
        block_size = self.instances_block_size.get(local_instance_id)
        if not block_size or block_size <= 0:
            return []
        prompt_tokens = request.prompt_tokens
        if include_generated_tokens:
            prompt_tokens = [*prompt_tokens, *request.generated_tokens]
        if not prompt_tokens:
            return []

        block_hashes: list[Optional[str]] = []
        pre_blk_hash = NONE_BLK_HASH
        for start in range(0, len(prompt_tokens), block_size):
            tokens = tuple(prompt_tokens[start : start + block_size])
            if len(tokens) < block_size:
                block_hashes.append(None)
                break
            pre_blk_hash = hash_fn_cached((pre_blk_hash, tokens))
            block_hashes.append(pre_blk_hash)
        return block_hashes

    def num_hit_blocks(
        self, local_instance_id: int, req_block_hashes: list[Optional[str]]
    ) -> int:
        # Count contiguous prefix hits from the beginning of block chain.
        if not req_block_hashes:
            return 0
        lru = self.cached_blocks.get(local_instance_id)
        num_hits = 0
        if not lru:
            return num_hits
        for blk_hash in req_block_hashes:
            if not blk_hash:
                break
            if blk_hash not in lru:
                break
            num_hits += 1
        return num_hits

    def select_scheduler(
        self,
        request: UserRequest,
        *,
        eligible_ids: Optional[list[int]] = None,
    ) -> int:
        """Two-layer gate: load-balance is a brake, cache is default.
        1. Compute load spread over eligible ranks. If BOTH the absolute and the
           relative spread exceed the thresholds -> route to the least-loaded
           rank regardless of prefix.
        2. Otherwise (balanced) compute the best prefix match_rate. If it clears
           ``cache_threshold`` -> stick to the rank holding that prefix. Else the
           request has no useful prefix affinity -> seed it onto the least-loaded
           rank so future same-prefix requests follow the load distribution.
        """
        self._reap_stale_router_reservations()
        if eligible_ids is None:
            eligible_ids = self.eligible_schedulers()
        if not eligible_ids:
            raise RuntimeError("No eligible schedulers available for request routing.")
        if len(eligible_ids) == 1:
            return eligible_ids[0]

        # --- Layer 1: load-balance gate ---
        min_load_score = math.inf
        max_load_score = -math.inf
        min_load_sid = eligible_ids[0]
        for sid in eligible_ids:
            load_score = self._load_score(sid)
            if load_score <= min_load_score:
                min_load_sid = sid
                min_load_score = load_score
            max_load_score = max(max_load_score, load_score)

        is_imbalanced = (
            (max_load_score - min_load_score) > self.balance_abs_threshold
            and max_load_score > min_load_score * self.balance_rel_threshold
        )
        if is_imbalanced:
            logger.debug(
                f"[PREFIX_ROUTER] req[{request.request_id}] imbalanced "
                f"(min={min_load_score:.2f} max={max_load_score:.2f}) -> min-load sid={min_load_sid}"
            )
            return min_load_sid

        # --- Layer 2: prefix-cache gate ---
        best_scheduler = eligible_ids[0]
        best_num_hits = 0
        best_total = 0
        hashes_by_block_size: dict[Optional[int], list[Optional[str]]] = {}
        first_hashes: dict[int, str] = {}
        prompt = request.prompt_tokens
        for sid in eligible_ids:
            block_size = self.instances_block_size.get(sid)
            cache = self.cached_blocks.get(sid)
            if not cache or not block_size or block_size <= 0:
                continue
            if len(prompt) < block_size:
                continue
            if block_size not in first_hashes:
                first_hashes[block_size] = hash_fn_cached(
                    (NONE_BLK_HASH, tuple(prompt[:block_size]))
                )
            # A cache miss on the first block rules out the entire chain.
            if first_hashes[block_size] not in cache:
                continue
            if block_size not in hashes_by_block_size:
                hashes_by_block_size[block_size] = self.build_req_block_hashes(
                    request, sid
                )
            req_block_hashes = hashes_by_block_size[block_size]
            num_hits = self.num_hit_blocks(sid, req_block_hashes)
            if num_hits > best_num_hits:
                best_num_hits = num_hits
                best_total = len(req_block_hashes)
                best_scheduler = sid

        match_rate = (best_num_hits / best_total) if best_total > 0 else 0.0
        if match_rate > self.cache_threshold:
            logger.debug(
                f"[PREFIX_ROUTER] req[{request.request_id}] sticky sid={best_scheduler} "
                f"match_rate={match_rate:.2f} hits={best_num_hits}/{best_total}"
            )
            return best_scheduler

        logger.debug(
            f"[PREFIX_ROUTER] req[{request.request_id}] weak match_rate={match_rate:.2f} "
            f"-> seed on min-load sid={min_load_sid}"
        )
        return min_load_sid

    def remember_request(
        self,
        request: UserRequest,
        local_instance_id: int,
        pending_tokens: Optional[int] = None,
    ) -> None:
        hashes = self.build_req_block_hashes(request, local_instance_id)
        if pending_tokens is None:
            block_size = self.instances_block_size.get(local_instance_id, 0)
            hit_tokens = self.num_hit_blocks(local_instance_id, hashes) * block_size
            pending_tokens = max(0, len(request.prompt_tokens) - hit_tokens)
        super().remember_request(request, local_instance_id, pending_tokens)
        self.req_to_scheduler[request.request_id] = local_instance_id
        self.req_to_request[request.request_id] = request
        self._insert_block_hashes(local_instance_id, hashes)

    def insert_req_blocks(
        self, request_id: str, *, include_generated_tokens: bool = False
    ) -> None:
        """Refresh one request's cacheable prefix hashes in the shadow LRU."""
        local_instance_id = self.req_to_scheduler.get(request_id)
        request = self.req_to_request.get(request_id)
        if local_instance_id is None or request is None:
            logger.error(
                f"[REQUEST_ROUTER] skip insert_req_blocks for unknown request_id={request_id}"
            )
            return
        req_block_hashes = self.build_req_block_hashes(
            request,
            local_instance_id,
            include_generated_tokens=include_generated_tokens,
        )
        self._insert_block_hashes(local_instance_id, req_block_hashes)

    def _insert_block_hashes(
        self, local_instance_id: int, req_block_hashes: list[Optional[str]]
    ) -> None:
        lru = self.cached_blocks.setdefault(local_instance_id, OrderedDict())
        cap = self.instances_num_total_blocks.get(local_instance_id, 0)
        if cap <= 0:
            return
        for blk_hash in req_block_hashes:
            if not blk_hash:
                # Prefix-cache hit chain must be contiguous;
                break
            if blk_hash in lru:
                lru.move_to_end(blk_hash, last=True)
            else:
                lru[blk_hash] = None
            while len(lru) > cap:
                # Router local LRU eviction (shadow cache only).
                evicted_hash, _ = lru.popitem(last=False)
                self._push_evict_buffer(local_instance_id, evicted_hash)

    def forget_request(self, request_id: str) -> None:
        super().forget_request(request_id)
        self.req_to_request.pop(request_id, None)
        self.req_to_scheduler.pop(request_id, None)

    def apply_instance_evicts(self, local_instance_id: int, evicted_hashes) -> None:
        """Evict hash blocks based on the stats information returned by the instance."""
        if not isinstance(evicted_hashes, list) or not evicted_hashes:
            return
        lru = self.cached_blocks.setdefault(local_instance_id, OrderedDict())
        buffer = self.evict_buffer.setdefault(local_instance_id, OrderedDict())
        for blk_hash in evicted_hashes:
            if blk_hash in buffer or blk_hash in lru:
                buffer.pop(blk_hash, None)
                lru.pop(blk_hash, None)

    def _push_evict_buffer(self, local_instance_id: int, blk_hash: str) -> None:
        buffer = self.evict_buffer.setdefault(local_instance_id, OrderedDict())
        buffer[blk_hash] = time.time()
        buffer.move_to_end(blk_hash, last=True)
        if len(buffer) > self.evict_buffer_size:
            overflow_hash, _ = buffer.popitem(last=False)

    def remove_request(self, request_id: str):
        super().remove_request(request_id)
        self.req_to_request.pop(request_id, None)
        self.req_to_scheduler.pop(request_id, None)

    def request_instance(self, request_id: str) -> Optional[int]:
        # While the request is being set up, the prefix-cache bookkeeping knows
        # its instance; from the first token on that state is dropped with the
        # rest of the prefix-cache bookkeeping, and the owner is the load
        # reservation, which independent multi-instance keeps until the request
        # finishes.
        local_instance_id = self.req_to_scheduler.get(request_id)
        if local_instance_id is not None:
            return local_instance_id
        return super().request_instance(request_id)


class RequestRouter:
    """Main Request Router for two-level data parallel scheduling."""

    #: Delay between two attempts to discover the Prometheus collector endpoints
    #: while some declared instances are not online yet.
    PROMETHEUS_REDISCOVERY_INTERVAL_S = 10.0

    def __init__(self, config: ServeRouterConfig):
        self.config = config
        self.prefill_and_decode_schedulers: dict[int, dict] = {}
        self.routing_by_req_len = bool(
            getattr(self.config, "routing_by_req_len", False)
        )
        if self.routing_by_req_len:
            self._parse_scheduler_configs()
        if config.routing_algorithm == "prefix_cache_aware":
            assert get_global_args().infer.enable_prefix_caching, (
                "multi_inst.router.routing_algorithm=prefix_cache_aware requires "
                "infer.enable_prefix_caching=true"
            )
            self.policy = PrefixCacheAwarePolicy(config)
        else:
            self.policy = LoadBalancer(config)
        self.context = zmq.asyncio.Context()
        # 轮询游标
        self._rr_cursor: int = 0

        # ZMQ sockets for communication with Enhanced Schedulers
        self.scheduler_sockets = {}
        self.stats_socket = None

        # Request queues and routing state
        self.pending_requests: deque[UserRequest] = deque()

        # Scheduler addresses are resolved lazily from the coordinator in
        # `_init_sockets`, after instance schedulers have registered their
        # endpoints under roles `instance_0`, `instance_1`, ...
        self._scheduler_addresses: list[str] = []
        try:
            self._n_insts = max(1, int(_global_args().multi_inst.n_insts))
        except Exception:
            self._n_insts = 1

        # Performance monitoring
        self.total_requests = 0
        self.total_tokens = 0
        self.start_time = time.time()
        self.collector_addrs: dict[int | str, list[str]] = {}
        self.router_collector = None
        self._shutdown = False
        self._drain_complete: dict[int, bool] = {i: False for i in range(self._n_insts)}
        self._tasks: list[asyncio.Task] = []

        self.heartbeat_timeout: float = 20.0
        self.stop_on_heartbeat_timeout: bool = os.environ.get("CI_TESTS") == "true"
        # Set once the Router has entered the crash-handling flow (idempotency guard).
        self._crash_handled = False

        logger.info(f"RequestRouter initialized for {self._n_insts} instance(s)")

    def _scheduler_max_seq_len(self, inst_id: int) -> int:
        inst_override = get_multi_inst_config(inst_id)
        infer_cfg = getattr(inst_override, "infer", None)
        max_seq_len = getattr(infer_cfg, "max_seq_len", 10240)
        return max_seq_len

    def _parse_scheduler_configs(self):
        for i, inst_id in enumerate(get_multi_inst_ids_by_role("prefill_and_decode")):
            self.prefill_and_decode_schedulers[i] = {
                "global_instance_id": inst_id,
                "max_seq_len": self._scheduler_max_seq_len(inst_id),
            }

    def _ensure_ttft_deadline(self, request: UserRequest) -> None:
        if request.ttft_deadline_ts is not None:
            return
        timeout_s = getattr(request, "ttft_timeout_s", None)
        if timeout_s is None:
            return
        try:
            timeout_s = float(timeout_s)
        except (TypeError, ValueError):
            logger.warning(
                "[TTFT_TIMEOUT][router] invalid ttft_timeout_s=%r req_id=%s",
                timeout_s,
                request.request_id,
            )
            return
        if timeout_s > 0:
            request.ttft_deadline_ts = time.time() + timeout_s

    def _reject_ttft_timeout(
        self, request: UserRequest, stage: str = "ttft_router"
    ) -> bool:
        now = time.time()
        if not request.ttft_expired(now):
            return False

        inc_request_timeouts(stage)
        logger.warning(
            "[TTFT_TIMEOUT][router] req_id=%s stage=%s overdue_s=%.3f",
            request.request_id,
            stage,
            max(0.0, now - request.ttft_deadline_ts),
        )
        self.finish_request_before_recv_stop(
            request, finish_reason=FinishReason.ERROR, error="TTFT timeout"
        )
        return True

    def _reject_overlong_request(self, request: UserRequest) -> bool:
        """Reject a request that can never fit any length bucket.

        Length-bucket admission uses ``prompt_len + max_new_tokens``. If that
        total exceeds every instance's ``max_seq_len`` no bucket will ever
        accept the request, so requeueing it would wait forever.
        """
        if not self.routing_by_req_len or not self.prefill_and_decode_schedulers:
            return False
        req_len = request.prompt_len + request.max_new_tokens
        if any(
            info["max_seq_len"] >= req_len
            for info in self.prefill_and_decode_schedulers.values()
        ):
            return False
        logger.warning(
            "[LENGTH_EXCEED][router] req_id=%s stage=unified req_len=%s max_seq_len=%s",
            request.request_id,
            req_len,
            max(
                info["max_seq_len"]
                for info in self.prefill_and_decode_schedulers.values()
            ),
        )
        self.finish_request_before_recv_stop(request, finish_reason=FinishReason.LENGTH)
        return True

    @property
    def scheduler_addresses(self) -> list[str]:
        return self._scheduler_addresses

    async def start(self):
        """Start the Request Router service."""
        try:
            # Initialize ZMQ sockets
            await self._init_sockets()

            # Start background tasks
            self._tasks = [
                asyncio.create_task(self._stats_collector_task()),
                asyncio.create_task(self._request_processor_task()),
                asyncio.create_task(self._prometheus_manager_task()),
                # Performance logging only.
                # asyncio.create_task(self._health_monitor_task()),
                # Instance-death fallback when crash notification is lost.
                asyncio.create_task(self._heartbeat_monitor_task()),
            ]
            await asyncio.gather(*self._tasks)
        except (Exception, SystemExit):
            # A fatal fault in a background task would leave the Router half-alive
            # serving 503s. SystemExit: uvicorn/framework calls sys.exit() on bind
            # failures — must enter crash protocol so peer instances are notified.
            # CancelledError (normal asyncio shutdown from gather cancellation) is
            # NOT caught — it propagates normally.
            logger.exception(
                "[CRASH_PROTOCOL] request router background task fatal error"
            )
            report_and_exit("request router background task crashed")

    async def _init_sockets(self):
        """Initialize ZMQ sockets for communication."""
        # Resolve each instance scheduler's request endpoint from the coordinator.
        # Instance schedulers register their endpoint under roles
        # `instance_0`, `instance_1`, ... before the router connects. Instances
        # need to initialize their model first, so wait up to `launch_timeout`
        # seconds for each endpoint to be registered.
        launch_timeout = float(_global_args().multi_inst.router.launch_timeout)
        self._scheduler_addresses = []
        for instance_id in range(self._n_insts):
            ip, port = get_endpoint(
                f"instance_{instance_id}", "request_port", timeout=launch_timeout
            )
            self._scheduler_addresses.append(f"tcp://{ip}:{port}")

        # Create sockets to Enhanced Schedulers
        for i, address in enumerate(self._scheduler_addresses):
            socket = self.context.socket(zmq.PUSH)
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.IMMEDIATE, 1)
            socket.connect(address)
            self.scheduler_sockets[i] = socket
            logger.info(
                f"[REQUEST_ROUTER] Connected to Enhanced Scheduler {i}: {address}"
            )
            if hasattr(self.policy, "cached_blocks"):
                self.policy.cached_blocks[i] = OrderedDict()
            if hasattr(self.policy, "evict_buffer"):
                self.policy.evict_buffer[i] = OrderedDict()

        # Create socket for receiving stats
        self.stats_socket = self.context.socket(zmq.PULL)
        self.stats_socket.setsockopt(zmq.LINGER, 0)
        # Bind the TCP server to a random port on the non-wildcard ip, then
        # register it in the coordinator.
        stats_ip = get_local_ip()
        stats_port = self.stats_socket.bind_to_random_port(f"tcp://{stats_ip}")
        set_endpoint("router", "stats_port", stats_ip, stats_port)
        logger.info(
            f"[REQUEST_ROUTER] Listening for statistics: tcp://{stats_ip}:{stats_port}"
        )

    async def _prometheus_manager_task(self):
        if get_active_metrics_runtime() is None:
            logger.info(
                "Router metrics runtime is not active; Prometheus/Grafana startup is skipped"
            )
            return

        try:
            router_collector = PrometheusMetricsCollector.get_router_instance(
                is_create=True
            )
            assert router_collector is not None
            assert router_collector.ip is not None
            assert router_collector.port is not None
            assert router_collector.addr is not None
            self.router_collector = router_collector
            self.collector_addrs["router"] = [router_collector.addr]
            set_endpoint(
                "router",
                "prometheus_collector_port",
                router_collector.ip,
                router_collector.port,
            )
            # Same wording as the worker ranks (`chitu_main.py`): benchmark
            # tooling discovers every scrape target by grepping the logs for
            # this line, and without it the Router's own metrics (its stage
            # histograms, TTFT and e2e histograms) were never collected.
            logger.info(f"Prometheus collector address:{router_collector.addr}")
            logger.info("Discovering Prometheus collector endpoints from coordinator")
            await asyncio.to_thread(self._discover_prometheus_collectors)
            while self._retry_prometheus_collector_discovery() and (
                not self._collector_targets_ready()
            ):
                # Some declared instances are not online yet and may be started
                # later, one by one, so keep watching for their collectors.
                await asyncio.sleep(self.PROMETHEUS_REDISCOVERY_INTERVAL_S)
                await asyncio.to_thread(self._discover_prometheus_collectors)
            logger.info(
                f"Discovered Prometheus collector endpoints: {self.collector_addrs}"
            )
            await asyncio.to_thread(self._start_prometheus_manager)
        except Exception:
            logger.exception("Failed to start Prometheus/Grafana manager")

    async def _stats_collector_task(self):
        """Collect statistics from Enhanced Schedulers."""
        while not self._shutdown:
            # Local crash watch: if this process is dying (report_and_exit from
            # any thread, e.g. Mooncake bootstrap), terminate in-flight requests
            # before the hard exit (R-side crash).
            if is_dying() and not self._crash_handled:
                crash_reason = get_crash_reason() or "local crash detected"
                await self.handle_crash(crash_reason)
            try:
                # Receive stats with timeout
                if self.stats_socket and await self.stats_socket.poll(
                    timeout=100
                ):  # 100ms timeout
                    data = await self.stats_socket.recv()
                    # A malformed stats frame must not kill the Router: isolate the
                    # unpack (reviewed swallow) and skip the frame.
                    try:
                        stats_dict = msgpack.unpackb(data, raw=False)
                    except Exception as e:
                        logger.error(f"[REQUEST_ROUTER] malformed stats frame: {e}")
                        continue
                    # Crash notification from an instance (msg_type="crash"). The
                    # Router is the termination authority: it enters the dying
                    # state, terminates all in-flight requests, and exits after the
                    # graceful window.
                    if stats_dict.get("msg_type") == MSG_TYPE_CRASH:
                        reason = stats_dict.get("reason", "peer instance crashed")
                        crashed_instance = stats_dict.get("instance")
                        crashed_role = stats_dict.get("role")
                        logger.error(
                            "[CRASH_PROTOCOL] received crash notification: "
                            "role=%s instance=%s reason=%s",
                            crashed_role,
                            crashed_instance,
                            reason,
                        )
                        await self.handle_crash(reason=reason)
                        continue

                    local_instance_id = stats_dict.get("local_instance_id", 0)

                    # Safely get statistics data with default values
                    stats = SchedulerStats(
                        local_instance_id=local_instance_id,
                        running_requests=stats_dict.get("running_requests", 0),
                        waiting_requests=stats_dict.get("waiting_requests", 0),
                        pending_tokens=stats_dict.get("pending_tokens", 0),
                        throughput_tokens_per_sec=stats_dict.get(
                            "throughput_tokens_per_sec", 0.0
                        ),
                        last_update_time=stats_dict.get(
                            "last_update_time", time.time()
                        ),
                        last_heartbeat_time=time.time(),  # update heartbeat timestamp
                        is_alive=stats_dict.get("heartbeat", False),  # mark alive
                        max_seq_len=stats_dict.get("max_seq_len", None),
                        kv_send_inflight=stats_dict.get("kv_send_inflight", 0),
                        num_blocks=stats_dict.get("num_blocks", None),
                        block_size=stats_dict.get("block_size", None),
                        evicted_blk_hashes=stats_dict.get("evicted_blk_hashes", []),
                    )

                    # Termination acknowledgement from an instance.  The router
                    # keeps receiving stats while /terminate_engine drains so it
                    # can avoid shutting down token/request sockets too early.
                    if stats_dict.get("terminated", False):
                        self._drain_complete[local_instance_id] = True

                    self.policy.update_stats(stats)

            except KeyError as e:
                logger.error(f"Missing required field in stats data: {e}")
                await asyncio.sleep(0.1)
            except Exception as e:
                # Stats/heartbeat channel fault (unpack, construction). Only the
                # KeyError above is a reviewed isolation point; anything else is a
                # real fault -> crash per the unified protocol.
                logger.exception(f"Error in stats collector: {e}")
                report_and_exit("stats collector crashed")

    def remove_request(self, request_id: str):
        """[called by remove_request_everywhere] Finish request data in Request Router"""
        self.policy.remove_request(request_id)

    async def handle_prefill_failed(self, request_id: str) -> None:
        """No-op in the base class. PDRequestRouter overrides to forward
        Prefill-side request-level failures to the paired Decode instance."""
        pass

    async def handle_decode_req_failed(self, request_id: str) -> None:
        """No-op in the base class. PDRequestRouter overrides to forward
        Decode-side request-level failures to the paired Prefill instance."""
        pass

    async def handle_decode_inst_failed(
        self, decode_sid: int, decode_generation: int
    ) -> None:
        """No-op in the base class. PDRequestRouter removes failed Decode instances."""
        pass

    async def handle_crash(self, reason: str) -> None:
        """Router-side crash handling (unified crash protocol).

        Enter the dying state (reject new requests), terminate every
        in-flight request, then exit after the graceful crash window. The Router
        is the sole termination authority on the user side.
        Idempotent: called from either the stats collector (external crash
        notification) or the local dying watcher (internal report_and_exit).
        """
        from chitu.serve import crash

        if self._crash_handled:
            return
        self._crash_handled = True
        crash.set_dying()
        logger.error("[CRASH_PROTOCOL] router entering dying state: %s", reason)
        error_msg = "service temporarily unavailable"
        try:
            await self.terminate_all_inflight(error_msg)
        except Exception:
            # Even if in-flight termination fails, the Router must still exit within
            # the bounded window: a stuck dying Router would serve 503 forever.
            logger.exception(
                "[CRASH_PROTOCOL] terminate_all_inflight failed; exiting anyway"
            )
        # Schedule the bounded hard exit via the crash protocol (flushes logs)
        # rather than a raw os._exit.
        crash.report_and_exit(f"router crash: {reason}", notify=False)

    async def terminate_all_inflight(self, error_msg: str) -> None:
        """Terminate every in-flight user request (skip already-finished)."""
        token_router = get_token_router(check_exist=False)
        seen = set()
        if token_router is not None:
            for request_id, req in list(token_router.active_requests.items()):
                if req.finished:
                    continue
                seen.add(request_id)
                token_router.finish_request(req, FinishReason.ERROR, error=error_msg)
        for request in list(self.pending_requests):
            request_id = request.request_id
            if request_id is None or request_id in seen:
                continue
            if request.finished:
                continue
            self.finish_request_before_recv_stop(
                request, FinishReason.ERROR, error=error_msg
            )

    def finish_request_before_recv_stop(
        self,
        request: UserRequest,
        finish_reason: FinishReason,
        error: Optional[str] = None,
    ):
        """Finish request before receiving stop signal."""
        was_finished = request.finished
        request.stop_stream(finish_reason, error=error)
        if not was_finished and request.completion_time > 0:
            observe_e2e_duration(request.completion_time - request.start_time)
        token_router = get_token_router()
        if token_router is not None:
            token_router.active_requests.pop(request.request_id, None)
        remove_request_everywhere(request.request_id)

    def _find_inflight_request(self, request_id: str) -> Optional[UserRequest]:
        """Router-side UserRequest for ``request_id``, if it is still in flight."""
        token_router = get_token_router(check_exist=False)
        if token_router is not None:
            request = token_router.active_requests.get(request_id)
            if request is not None:
                return request
        for request in self.pending_requests:
            if request.request_id == request_id:
                return request
        return None

    async def abort_request(
        self, request_id: str, reason: str = "client disconnected"
    ) -> bool:
        """Terminate engine-side processing of a request whose client went away.

        The Router is the only component that knows which instance owns an
        in-flight request, so the user-facing disconnect signal is turned into
        an ``abort_request`` control message here. Not finding an owner is not
        an error: the request may still be queued for routing, or may have
        completed between the disconnect and this call.
        """
        if not request_id:
            return False

        local_instance_id = self.policy.request_instance(request_id)
        if local_instance_id is None:
            logger.info(
                "[CLIENT_ABORT] req_id=%s has no owning instance yet (reason=%s)",
                request_id,
                reason,
            )
        else:
            socket = self.scheduler_sockets.get(local_instance_id)
            if socket is None:
                logger.warning(
                    "[CLIENT_ABORT] req_id=%s owner instance %s has no socket; "
                    "engine-side stop skipped",
                    request_id,
                    local_instance_id,
                )
            else:
                logger.info(
                    "[CLIENT_ABORT] req_id=%s aborting on instance %s (reason=%s)",
                    request_id,
                    local_instance_id,
                    reason,
                )
                payload = (
                    msgpack.packb(build_abort_request_message(request_id, reason))
                    or b""
                )
                await self._send_control_message(
                    socket, payload, f"abort:{local_instance_id}"
                )

        # Finalize the Router-side request so the HTTP handler stops streaming,
        # and release the load reservation / prefix-cache state for this request.
        request = self._find_inflight_request(request_id)
        if request is not None and not request.finished:
            self.finish_request_before_recv_stop(
                request, finish_reason=FinishReason.ABORTED
            )
        return True

    def _length_routing_candidates(
        self,
        *,
        policy: RoutePolicy,
        schedulers: dict[int, dict],
        req_seq_len: int,
    ) -> list[int]:
        """Select the smallest compatible length bucket with admission capacity.

        Admission is scoped to each bucket. Full buckets may spill into larger
        ones, but no bucket bypasses its in-flight limit when all are full.
        """
        # This is a hard admission path: when every compatible bucket is full we
        # return no candidates, and the caller never reaches
        # ``select_scheduler``, which is where stale reservations are normally
        # reaped. Without an explicit reap here a single leaked reservation can
        # keep the only compatible bucket full forever.
        policy.reap_stale_reservations()
        buckets: dict[int, list[int]] = {}
        for sid, info in schedulers.items():
            max_seq_len = info["max_seq_len"]
            if max_seq_len >= req_seq_len:
                buckets.setdefault(max_seq_len, []).append(sid)
        for max_seq_len in sorted(buckets):
            eligible_ids = policy.eligible_schedulers(
                buckets[max_seq_len], allow_overflow=False
            )
            if eligible_ids:
                return eligible_ids
        return []

    async def _request_processor_task(self):
        """Process pending requests and route them to schedulers."""
        logger.info(f"[REQUEST_ROUTER] Request processor task started")
        request_counter = 0

        while not self._shutdown:
            if is_dying():
                # During the crash window, stop dispatching new requests.
                await asyncio.sleep(0.1)
                continue
            try:
                if self.pending_requests:
                    request_counter += 1
                    request = self.pending_requests.popleft()
                    if request.finished:
                        # The user connection went away (or a crash protocol
                        # finished it) while the request was queued here: it must
                        # not be dispatched to an instance anymore.
                        continue
                    if self._reject_ttft_timeout(request):
                        self.total_requests += 1
                        continue
                    if self._reject_overlong_request(request):
                        self.total_requests += 1
                        continue

                    if (
                        len(request.prompt_tokens)
                        > self.policy.max_support_prompt_length
                    ):
                        # Prompt length exceeds the prefill kv cache capacity, stop request with finish_reason=length
                        self.finish_request_before_recv_stop(
                            request, finish_reason=FinishReason.LENGTH
                        )
                        self.total_requests += 1
                        await asyncio.sleep(0.001)
                        continue

                    # Admission + selection delegated to LoadBalancer (soft admission inside)
                    start_time = time.time()
                    try:
                        eligible_ids = (
                            self._length_routing_candidates(
                                policy=self.policy,
                                schedulers=self.prefill_and_decode_schedulers,
                                req_seq_len=request.prompt_len + request.max_new_tokens,
                            )
                            if self.routing_by_req_len
                            else None
                        )
                        local_instance_id = self.policy.select_scheduler(
                            request, eligible_ids=eligible_ids
                        )
                    except Exception:
                        # No eligible/alive schedulers currently; push back briefly
                        self.pending_requests.appendleft(request)
                        logger.warning(
                            f"[REQUEST_ROUTER] No capacity now; push back and wait a bit"
                        )
                        await asyncio.sleep(0.001)
                        continue
                    selection_time = time.time() - start_time
                    logger.info(
                        f"[REQUEST_ROUTER] Scheduler id: {local_instance_id}, processing request #{request_counter}: {request.request_id}"
                    )

                    # Send request to selected scheduler
                    send_start_time = time.time()
                    self.policy.remember_request(request, local_instance_id)
                    try:
                        await self._send_request(local_instance_id, request)
                    except Exception:
                        self.pending_requests.appendleft(request)
                        self.policy.remove_request(request.request_id)
                        await asyncio.sleep(0.001)
                        continue
                    send_time = time.time() - send_start_time

                    # Update statistics
                    self.total_requests += 1
                    estimated_tokens = (
                        len(request.input_ids)
                        if hasattr(request, "input_ids")
                        else NUM_ESTIMATED_TOKENS_PER_REQ
                    )
                    self.total_tokens += estimated_tokens

                    logger.debug(
                        f"[REQUEST_ROUTER] Request {request.request_id} routed to Instance {local_instance_id} in {(send_time + selection_time)*1000:.1f}ms"
                    )

                else:
                    await asyncio.sleep(0.001)  # 1ms when no requests

            except Exception as e:
                # Blanket fault in the request-processing loop. The inner
                # select-scheduler pushback / send-requeue are reviewed isolation
                # points; reaching here masks a systemic routing bug -> crash.
                logger.exception(f"[REQUEST_ROUTER] Request processor exception: {e}")
                report_and_exit("request processor task crashed")

    async def _heartbeat_monitor_task(self, timeout: Optional[float] = None):
        """Monitor scheduler heartbeat status.

        Heartbeat is the crash-notification-loss fallback: if an
        instance dies without sending msg_type="crash" (segfault / OOM-kill /
        failed notification), its heartbeat stops and this task detects it. A
        dead instance means in-flight requests routed to it are lost — terminate
        them and, per the unified crash protocol, exit the whole deployment in
        the bounded window.
        """
        HEARTBEAT_TIMEOUT = timeout or self.heartbeat_timeout  # 60s default
        while not self._shutdown:
            current_time = time.time()
            dead = []

            # Check heartbeat status for all schedulers
            for local_instance_id, stats in self.policy.scheduler_stats.items():
                if current_time - stats.last_heartbeat_time > HEARTBEAT_TIMEOUT:
                    logger.warning(
                        f"--- [HEARTBEAT_MONITOR] Scheduler {local_instance_id} heartbeat timeout! ---"
                        f"Last heartbeat: {current_time - stats.last_heartbeat_time:.2f}s ago"
                    )
                    # Mark as dead; only trigger the crash protocol if it was
                    # previously alive (first timeout) — avoids a transient stats
                    # gap killing the whole deployment.
                    if stats.is_alive:
                        dead.append(local_instance_id)
                        stats.is_alive = False
            if dead:
                # A dead instance (heartbeat lost): terminate only the in-flight
                # requests routed to it (handle_dead_instance). Only when every
                # scheduler has gone silent — crash notification was lost on all
                # instances (e.g. simultaneous segfault / OOM) — does the Router
                # enter the crash protocol and exit the deployment.
                for instance_id in dead:
                    await self.handle_dead_instance(instance_id)
                if len(self.policy.scheduler_stats) >= self._n_insts and all(
                    not stats.is_alive for stats in self.policy.scheduler_stats.values()
                ):
                    await self.handle_crash(f"all instances heartbeat timeout: {dead}")
                    return
            await asyncio.sleep(5.0)  # Check every 5 seconds

    async def _health_monitor_task(self):
        """Monitor system health and log performance metrics."""
        while not self._shutdown:
            try:
                await asyncio.sleep(30)  # Log every 30 seconds

                current_time = time.time()
                elapsed_time = current_time - self.start_time

                if elapsed_time > 0:
                    requests_per_sec = self.total_requests / elapsed_time
                    tokens_per_sec = self.total_tokens / elapsed_time

                    logger.info(
                        f"Router Performance: {requests_per_sec:.2f} req/s, "
                        f"{tokens_per_sec:.2f} tokens/s, "
                        f"Total: {self.total_requests} requests, {self.total_tokens} tokens"
                    )

                    # Log scheduler stats
                    for (
                        local_instance_id,
                        stats,
                    ) in self.policy.scheduler_stats.items():
                        logger.debug(
                            f"Instance {local_instance_id}: "
                            f"running={stats.running_requests}, "
                            f"waiting={stats.waiting_requests}, "
                            f"pending_tokens={stats.pending_tokens}, "
                            f"throughput={stats.throughput_tokens_per_sec:.2f} tokens/s, "
                            f"Prometheus "
                            f"{'online' if self.collector_addrs.get(local_instance_id, None) is not None else 'offline'}"
                        )

            except Exception as e:
                logger.error(f"Error in health monitor: {e}")

    async def handle_dead_instance(self, dead_instance_id: int):
        # Terminate in-flight requests routed to the dead instance. Two tracking
        # sources: req_to_scheduler (PrefixCacheAwarePolicy) or router_reservations
        # (LoadBalancer, the default policy).
        remove_requests = []
        if hasattr(self.policy, "req_to_request") and hasattr(
            self.policy, "req_to_scheduler"
        ):
            remove_requests = [
                self.policy.req_to_request[rid]
                for rid, iid in self.policy.req_to_scheduler.items()
                if iid == dead_instance_id
            ]
        else:
            token_router = get_token_router(check_exist=False)
            if token_router is not None:
                for rid, reservation in list(
                    getattr(self.policy, "router_reservations", {}).items()
                ):
                    if reservation.local_instance_id != dead_instance_id:
                        continue
                    req = token_router.active_requests.get(rid)
                    if req is not None and not req.finished:
                        remove_requests.append(req)
        for request in remove_requests:
            self.finish_request_before_recv_stop(
                request, FinishReason.ERROR, error="chitu serve is down"
            )

    async def submit_request(self, request: UserRequest):
        """Add request to processing queue."""
        self._ensure_ttft_deadline(request)
        queue_size_before = len(self.pending_requests)
        self.pending_requests.append(request)
        queue_size_after = len(self.pending_requests)

        logger.debug(f"Request queue size: {queue_size_before} -> {queue_size_after})")

        logger.debug(f"Submitted request {request.request_id} to queue")

    async def _send_request(self, local_instance_id: int, request: UserRequest):
        """Send request to specified Enhanced Scheduler."""
        logger.debug(
            f"[REQUEST_ROUTER] Sending request {request.request_id} to instance {local_instance_id}"
        )

        socket = self.scheduler_sockets[local_instance_id]

        request_data = request.to_dict()
        try:
            data = msgpack.packb(request_data)
            send_t0 = time.time()
            await socket.send(data)
            send_elapsed_ms = (time.time() - send_t0) * 1000.0
            if send_elapsed_ms > 10.0:
                logger.warning(
                    f"[REQUEST_ROUTER] slow send to sched {local_instance_id}: {send_elapsed_ms:.1f} ms, bytes={len(data)}"
                )

            logger.debug(
                f"[REQUEST_ROUTER] Request {request.request_id} sent successfully ({len(data)} bytes)"
            )

        except Exception as e:
            logger.error(
                f"[REQUEST_ROUTER] Failed to send request {request.request_id} to instance {local_instance_id}: {e}"
            )
            raise

    async def _send_control_message(
        self, socket, payload: Optional[bytes], label: str, timeout_s: float = 5.0
    ) -> None:
        payload = b"" if payload is None else payload
        try:
            await self._send_with_retry(socket, payload, label, timeout_s=timeout_s)
            logger.info(f"[REQUEST_ROUTER] control message sent to {label}")
        except Exception:
            logger.exception(f"[REQUEST_ROUTER] control message failed for {label}")

    async def terminate_instances(self) -> None:
        payload = msgpack.packb(build_terminate_engine_message()) or b""

        for local_instance_id, socket in list(self.scheduler_sockets.items()):
            await self._send_control_message(
                socket, payload, f"instance:{local_instance_id}"
            )

    async def add_request(self, request: UserRequest) -> bool:
        """Add new request to processing queue."""
        if is_shutting_down():
            logger.info(
                "[REQUEST_ROUTER] rejecting request %s during termination",
                request.request_id,
            )
            self.finish_request_before_recv_stop(
                request,
                finish_reason=FinishReason.ERROR,
                error="service shutting down",
            )
            return False
        self._ensure_ttft_deadline(request)
        self.pending_requests.append(request)

        # Update request stats for monitoring
        logger.debug(
            f"Added request {request.request_id} to queue (queue size: {len(self.pending_requests)})"
        )
        return True

    async def _send_with_retry(
        self,
        socket,
        payload: bytes,
        label: str,
        *,
        timeout_s: float | None = None,
        retry_s: float | None = None,
    ):
        if timeout_s is None:
            timeout_s = float(
                os.getenv(
                    "ROUTER_SEND_TIMEOUT_S", os.getenv("PD_ROUTER_SEND_TIMEOUT_S", "5")
                )
            )
        if retry_s is None:
            retry_s = float(
                os.getenv(
                    "ROUTER_SEND_RETRY_S", os.getenv("PD_ROUTER_SEND_RETRY_S", "0.05")
                )
            )
        start_time = time.time()
        while True:
            try:
                await socket.send(payload, flags=zmq.DONTWAIT)
                return
            except zmq.Again as e:
                if time.time() - start_time > timeout_s:
                    raise RuntimeError(
                        f"send to {label} timed out after {timeout_s:.1f}s: {e}"
                    ) from e
                await asyncio.sleep(retry_s)

    async def broadcast_flush_cache(self) -> dict:
        """Router broadcast flush_cache command to all instances"""
        if hasattr(self.policy, "clear_prefix_cache"):
            self.policy.clear_prefix_cache()

        data = msgpack.packb(build_flush_cache_message())
        sent, errors = [], []
        for sid, socket in self.scheduler_sockets.items():
            try:
                await self._send_with_retry(socket, data, sid)
                sent.append(sid)
            except Exception as e:
                errors.append(f"{sid}: {e}")
        return {"sent_to": sent, "errors": errors}

    async def broadcast_profile(self, payload: dict) -> dict:
        """Broadcast a profile command to all Workers (PD混部)."""
        control_msg = {"__chitu_msg_type": "profile", "payload": payload}
        data = msgpack.packb(control_msg)
        sent, errors = [], []
        for sid, socket in self.scheduler_sockets.items():
            try:
                await self._send_with_retry(socket, data, f"instance:{sid}")
                sent.append(sid)
            except Exception as e:
                errors.append(f"{sid}: {e}")
        return {"sent_to": sent, "errors": errors}

    def record_generated_token(self, request_id: str, count: int = 1):
        """Record generated tokens and update total token count."""
        self.total_tokens += count

    def get_performance_stats(self) -> dict:
        """Get current performance statistics."""
        current_time = time.time()
        elapsed_time = current_time - self.start_time

        return {
            "total_requests": self.total_requests,
            "total_tokens": self.total_tokens,
            "requests_per_sec": (
                self.total_requests / elapsed_time if elapsed_time > 0 else 0
            ),
            "tokens_per_sec": (
                self.total_tokens / elapsed_time if elapsed_time > 0 else 0
            ),
            "queue_size": len(self.pending_requests),
            "elapsed_time": elapsed_time,
            "scheduler_stats": dict(self.policy.scheduler_stats),
        }

    def _discover_prometheus_collectors(self) -> None:
        launch_timeout = float(_global_args().multi_inst.router.launch_timeout)
        for instance_id in range(self._n_insts):
            world_size = calculate_parallelism_sizes(
                get_multi_inst_config(instance_id)
            ).world_size
            addrs = []
            for rank in range(world_size):
                ip, port = get_endpoint(
                    f"instance_{instance_id}_rank_{rank}",
                    "prometheus_collector_port",
                    timeout=launch_timeout,
                )
                addrs.append(f"{ip}:{port}")
            self.collector_addrs[instance_id] = addrs

    def _collector_targets_ready(self) -> bool:
        router_addrs = self.collector_addrs.get("router")
        if not router_addrs:
            return False
        return all(
            self.collector_addrs.get(instance_id) is not None
            for instance_id in range(self._n_insts)
        )

    def _retry_prometheus_collector_discovery(self) -> bool:
        """Whether to keep discovering collectors while some instances are offline."""
        return False

    def _start_prometheus_manager(self):
        if not self._collector_targets_ready():
            return
        start_prometheus_server_and_metrics_monitor(
            [addr for addr_list in self.collector_addrs.values() for addr in addr_list]
        )

    def _has_inflight_requests(self) -> bool:
        """Whether the Router still owns any unfinished user request."""
        token_router = get_token_router(check_exist=False)
        if token_router is not None and any(
            not request.finished for request in token_router.active_requests.values()
        ):
            return True
        return any(not request.finished for request in self.pending_requests)

    async def _wait_for_requests_drained(self) -> None:
        from chitu.testing.exception import (
            test_inject_exception_terminate_drain_stuck,
        )

        while (
            self._has_inflight_requests()
            or test_inject_exception_terminate_drain_stuck()
        ):
            await asyncio.sleep(0.05)

    async def wait_for_requests_drained(
        self, timeout_s: Optional[float] = None
    ) -> bool:
        """Wait until the Router has no accepted requests left.

        ``None`` waits indefinitely. A non-positive timeout does not wait and
        reports whether the Router is already drained; the caller force-stops any
        remaining work otherwise.
        """
        if timeout_s is not None and timeout_s <= 0:
            return not self._has_inflight_requests()
        if timeout_s is None:
            await self._wait_for_requests_drained()
            return True
        try:
            await asyncio.wait_for(
                self._wait_for_requests_drained(),
                timeout=timeout_s,
            )
        except asyncio.TimeoutError:
            logger.warning("[REQUEST_ROUTER] timed out waiting for in-flight requests")
            return False
        return True

    def _expected_termination_ids(self) -> set[int]:
        """Global instance IDs that should send a termination acknowledgement."""
        return set(range(self._n_insts))

    async def wait_for_instances_terminated(self, timeout_s: float = 30.0) -> bool:
        """Wait until all instances report termination through the stats channel."""
        expected = self._expected_termination_ids()
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if all(self._drain_complete.get(i, False) for i in expected):
                return True
            await asyncio.sleep(0.05)

        pending = sorted(i for i in expected if not self._drain_complete.get(i, False))
        logger.warning(
            f"[REQUEST_ROUTER] timed out waiting for instance termination: {pending}"
        )
        return False

    async def shutdown(self):
        """Gracefully shutdown the Request Router."""
        logger.info("Shutting down Request Router...")
        self._shutdown = True
        current = asyncio.current_task()
        to_cancel = [t for t in self._tasks if t is not current]
        for task in to_cancel:
            task.cancel()
        if to_cancel:
            await asyncio.gather(*to_cancel, return_exceptions=True)
        self._tasks.clear()

        # Close ZMQ sockets
        for socket in self.scheduler_sockets.values():
            socket.close(0)
        self.scheduler_sockets.clear()
        if self.stats_socket:
            self.stats_socket.close(0)
            self.stats_socket = None

        self.context.destroy(linger=0)
        logger.info("Request Router shutdown complete")


async def start_request_router():
    """Start Request Router"""

    # Check if there's already a created router instance
    existing_request_router = get_request_router(check_exist=False)
    if existing_request_router is not None:
        logger.info(
            f"Using existing Request Router instance with {len(getattr(existing_request_router, 'scheduler_addresses', []))} schedulers"
        )

        # Start the existing Router
        await existing_request_router.start()
        return

    # If no pre-created instance, create according to original logic (backward compatibility)
    logger.info("Creating new Request Router instance...")

    args = get_global_args()
    assert args is not None, "global args are not initialised"
    multi_inst = args.multi_inst

    if is_classic_pd_disagg():
        logger.info("Creating PD disaggregation router...")
        # NOTE: keep local import to avoid circular dependency:
        # pd_request_router.py imports RequestRouter from this module.
        from chitu.distributed.pd_disaggregation.pd_request_router import (
            PDRequestRouter,
        )

        # The PD router uses router policy settings and PD transfer settings.
        router = PDRequestRouter(
            multi_inst.router,
            multi_inst.pd_disaggregation,
            fail_fast=multi_inst.fail_fast,
        )
    elif is_independent_multi_inst():
        logger.info("Creating DP unified router...")

        # Instance scheduler endpoints are resolved from the coordinator at
        # socket-init time (roles `instance_0`, `instance_1`, ...).
        router = RequestRouter(multi_inst.router)
    else:
        raise NotImplementedError(
            "Mixing prefill_and_decode with prefill/decode roles is not supported"
        )

    set_global_request_router(router)
    logger.info("Request Router configured successfully")

    # Start Router
    await router.start()
