# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PD prefill routing policies (same style as ``test_dp_request_router``).

Exercises ``PrefixCacheAwarePolicy`` / ``LoadBalancer`` via ``policy.update_stats`` and
selection helpers — no ZMQ or ``_pd_stats_collector_task`` integration.
"""

import asyncio
import time
import msgpack
import pytest
import torch
from omegaconf import OmegaConf
from dataclasses import dataclass, field
from typing import Any, Optional
from types import SimpleNamespace

import chitu.dp_router as dp_router
from chitu.distributed.coordinator import find_endpoint, init_coordinator, set_endpoint
from chitu.distributed.pd_disaggregation.pd_request_router import (
    PDRequestRouter,
    _pack_scheduler_message,
)
from chitu.dp_request_router import LoadBalancer, PrefixCacheAwarePolicy, SchedulerStats
from chitu.dp_token_router import TokenRouter
from chitu.global_vars import get_global_args, set_global_args
from chitu.schemas.serve_config import (
    PDDisaggregationConfig,
    RouterConfig,
)
from chitu.distributed.pd_disaggregation.pd_types import (
    PDRequestStatus,
    PendingPDRequest,
    SchedulerType,
)
from chitu.finish_reason import FinishReason
from chitu.task import UserRequest


@dataclass
class MockReq:
    """Minimal stand-in for :class:`~chitu.task.UserRequest` in routing tests."""

    request_id: str
    prompt_tokens: list[int] = field(default_factory=list)
    max_new_tokens: int = 1
    ttft_deadline_ts: Optional[float] = None
    finish_reason: FinishReason = FinishReason.UNKNOWN
    # The router drops a queued request whose client already went away, which it
    # reads from ``UserRequest.finished``.
    finished: bool = False

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_tokens)

    def ttft_expired(self, now):
        return self.ttft_deadline_ts is not None and now >= self.ttft_deadline_ts


class TestPDRequestRouter(PDRequestRouter):
    """A testing PD request router without communication"""

    def __init__(self, config: RouterConfig, pd_config: PDDisaggregationConfig):
        super().__init__(config, pd_config)
        self._test_prefill_msg_queue: dict[int, list[dict[str, Any]]] = {}
        self._test_decode_msg_queue: dict[int, list[dict[str, Any]]] = {}
        self._test_prefill_packed_requests: list[bytes | None] = []
        self._test_decode_packed_requests: list[bytes | None] = []
        self._test_finished_reqs: set[str] = set()

    # override communications

    async def _send_to_prefill_scheduler(
        self,
        local_instance_id: int,
        request_data: dict,
        *,
        packed_request: bytes | None = None,
    ):
        prefill_data = request_data.copy()
        prefill_data["target_role"] = "prefill"
        prefill_data["local_instance_id"] = local_instance_id
        if self._test_prefill_msg_queue.get(local_instance_id) is None:
            self._test_prefill_msg_queue[local_instance_id] = []
        self._test_prefill_msg_queue[local_instance_id].append(prefill_data)
        self._test_prefill_packed_requests.append(packed_request)

    async def _send_to_decode_scheduler(
        self,
        local_instance_id: int,
        request_data: dict,
        prefill_scheduler_id: int,
        *,
        packed_request: bytes | None = None,
    ):
        decode_data = request_data.copy()
        decode_data["target_role"] = "decode"
        decode_data["local_instance_id"] = local_instance_id
        decode_data["prefill_scheduler_id"] = prefill_scheduler_id
        if self._test_decode_msg_queue.get(local_instance_id) is None:
            self._test_decode_msg_queue[local_instance_id] = []
        self._test_decode_msg_queue[local_instance_id].append(decode_data)
        self._test_decode_packed_requests.append(packed_request)

    def finish_request_before_recv_stop(
        self, request, finish_reason: Optional[str] = None, error: Optional[str] = None
    ):
        self._test_finished_reqs.add(request.request_id)
        request.finish_reason = finish_reason
        request.error = error
        request.finished = True
        self.remove_request(request.request_id)

    # tests

    def _test_create_mock_pd_request(
        self, request_id: str, prefill_scheduler_id: int, decode_scheduler_id: int
    ):
        request = MockReq(request_id=request_id)
        pd_request = PendingPDRequest(
            request_id=request_id,
            original_request=request,
            prefill_scheduler_id=prefill_scheduler_id,
            decode_scheduler_id=decode_scheduler_id,
            status=PDRequestStatus.DISPATCHED,
        )
        self.pending_pd_requests[request_id] = pd_request

    def _test_check_prefill_msg(self, local_instance_id, target_type, request_ids):
        real_request_ids = []
        if self._test_prefill_msg_queue.get(local_instance_id) is not None:
            real_request_ids = [
                msg["request_id"]
                for msg in self._test_prefill_msg_queue[local_instance_id]
                if msg["type"] == target_type
            ]
        assert set(request_ids) == set(
            real_request_ids
        ), f"Prefill instance {local_instance_id} message type {target_type}, except {request_ids}, find {real_request_ids}"

    def _test_check_decode_msg(self, local_instance_id, target_type, request_ids):
        real_request_ids = []
        if self._test_decode_msg_queue.get(local_instance_id) is not None:
            real_request_ids = [
                msg["request_id"]
                for msg in self._test_decode_msg_queue[local_instance_id]
                if msg["type"] == target_type
            ]
        assert set(request_ids) == set(
            real_request_ids
        ), f"Decode instance {local_instance_id} message type {target_type}, except {request_ids}, find {real_request_ids}"


def set_default_global_args():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_seq_len": 8192,
                    "enable_prefix_caching": True,
                    "mtp_size": 1,
                    "max_top_k_samples": 50,
                },
                "multi_inst": {
                    "n_insts": 3,
                    "inst_id": None,
                    "role": "prefill_and_decode",
                    "pd_disaggregation": {
                        "prefill_scheduler": None,
                        "decode_scheduler": None,
                    },
                    "inst_overrides": {
                        0: {
                            "multi_inst": {
                                "role": "prefill",
                                "pd_disaggregation": {
                                    "prefill_scheduler": {
                                        "max_batch_size": 32,
                                        "max_total_tokens": 8192,
                                        "batching_strategy": "varlen",
                                    },
                                },
                            }
                        },
                        1: {
                            "multi_inst": {
                                "role": "prefill",
                                "pd_disaggregation": {
                                    "prefill_scheduler": {
                                        "max_batch_size": 32,
                                        "max_total_tokens": 8192,
                                        "batching_strategy": "varlen",
                                    },
                                },
                            }
                        },
                        2: {
                            "multi_inst": {
                                "role": "decode",
                                "pd_disaggregation": {
                                    "decode_scheduler": {
                                        "scheduling_strategy": "immediate",
                                    },
                                },
                            }
                        },
                    },
                    "router": {
                        "is_router": True,
                    },
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )


def _pd_router_config(
    *,
    routing_algorithm: str,
    routing_algorithm_for_decode: str = "power_of_two_choices",
    launch_timeout: float = 3600.0,
) -> RouterConfig:
    set_default_global_args()
    return RouterConfig(
        is_router=True,
        max_inflight_per_instance=24,
        routing_algorithm=routing_algorithm,
        routing_algorithm_for_decode=routing_algorithm_for_decode,
        router_cache_threshold=0.5,
        router_balance_abs_threshold=32,
        router_balance_rel_threshold=1.1,
        router_evict_buffer_size=64,
        router_local_reservation_timeout_s=600.0,
        launch_timeout=launch_timeout,
        routing_by_req_len=False,
        decode_routing_by_req_len=False,
    )


@pytest.mark.parametrize(
    "timeout_s,age_s,status,expired",
    [
        (None, 2000.0, PDRequestStatus.PENDING, False),
        (30.0, 29.0, PDRequestStatus.PENDING, False),
        (30.0, 30.0, PDRequestStatus.PENDING, True),
        (120.0, 31.0, PDRequestStatus.PENDING, False),
        (30.0, 31.0, PDRequestStatus.DISPATCHED, False),
    ],
)
def test_pd_pending_request_ttft_deadline(
    monkeypatch, timeout_s, age_s, status, expired
):
    cfg = _pd_router_config(routing_algorithm="round_robin")
    router = PDRequestRouter(cfg, PDDisaggregationConfig())
    token_router = TokenRouter(SimpleNamespace())
    monkeypatch.setattr(dp_router, "_request_router", router)
    monkeypatch.setattr(dp_router, "_token_router", token_router)
    user_request = UserRequest.create_mock(4, "timeout-test", enable_thinking=False)
    if timeout_s is not None and timeout_s > 0:
        user_request.ttft_deadline_ts = 1000.0 + timeout_s
    request = PendingPDRequest(
        request_id=user_request.request_id,
        original_request=user_request,
        prefill_scheduler_id=0,
        decode_scheduler_id=0,
        status=status,
        # Pairing happens later and must not restart the request's TTFT budget.
        created_time=1000.0 + age_s,
    )
    router.pending_pd_requests[request.request_id] = request
    router.pending_requests.append(request)
    asyncio.run(token_router.register_request(user_request))
    monkeypatch.setattr(
        "chitu.distributed.pd_disaggregation.pd_request_router.time.time",
        lambda: 1000.0 + age_s,
    )

    try:
        asyncio.run(router._check_pd_request_status())
        assert request.status == (PDRequestStatus.FAILED if expired else status)
        assert user_request.finished == expired
        assert (request in router.pending_requests) == (not expired)
        assert (request.request_id in router.pending_pd_requests) == (not expired)
        assert (request.request_id in token_router.active_requests) == (not expired)
        assert request.error_message == ("TTFT timeout" if expired else None)
    finally:
        router.context.destroy(linger=0)
        token_router.context.destroy(linger=0)


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_prepacked_request_keeps_the_scheduler_wire_format(role):
    request = {
        "prompt_tokens": [0, 256, 65536] * 500,
        "generated_tokens": [17, 23],
        "sample_params": {"temperature": 0.8},
    }
    message = {
        "request_id": "r",
        "request": request,
        "type": "pd_request",
        "prefill_generation": 2,
        "decode_generation": 3,
        "target_role": role,
        "local_instance_id": 0,
    }
    if role == "decode":
        message["prefill_scheduler_id"] = 1
    expected = msgpack.packb(message)
    assert _pack_scheduler_message(message, msgpack.packb(request)) == expected
    assert _pack_scheduler_message(message, None) == expected


@pytest.mark.parametrize(
    "prompt_len,pixel_values",
    [
        (4, None),
        (4, [[0.25, 0.5]]),
        (4, torch.tensor([[0.25, 0.5]])),
        (1024, None),
    ],
)
def test_pd_dispatch_prepacks_request(prompt_len, pixel_values):
    cfg = _pd_router_config(routing_algorithm="round_robin")
    router = TestPDRequestRouter(cfg, PDDisaggregationConfig())
    request = UserRequest.create_mock(
        prompt_len, "prepack-request", enable_thinking=False
    )
    request.pixel_values = pixel_values
    pd_request = PendingPDRequest(
        request_id=request.request_id,
        original_request=request,
        prefill_scheduler_id=0,
        decode_scheduler_id=0,
        status=PDRequestStatus.PENDING,
    )
    router.pending_pd_requests[request.request_id] = pd_request

    try:
        asyncio.run(router._process_pd_request(pd_request))
    finally:
        router.context.destroy(linger=0)

    prefill_packed = router._test_prefill_packed_requests[-1]
    decode_packed = router._test_decode_packed_requests[-1]
    prefill_request = UserRequest.from_dict(msgpack.unpackb(prefill_packed, raw=False))
    assert prefill_request.prompt_tokens == request.prompt_tokens
    if torch.is_tensor(pixel_values):
        torch.testing.assert_close(prefill_request.pixel_values, pixel_values)
    else:
        assert prefill_request.pixel_values == pixel_values

    decode_request = UserRequest.from_dict(msgpack.unpackb(decode_packed, raw=False))
    assert decode_request.prompt_tokens == request.prompt_tokens
    assert decode_request.pixel_values is None
    assert decode_request.grid_thw is None


def test_pd_prefill_prefix_among_prefers_more_prefix_hits():
    cfg = _pd_router_config(routing_algorithm="prefix_cache_aware")
    policy = PrefixCacheAwarePolicy(cfg)

    for local_instance_id in (0, 1):
        policy.update_stats(
            SchedulerStats(
                local_instance_id=local_instance_id,
                running_requests=0,
                waiting_requests=0,
                pending_tokens=0,
                throughput_tokens_per_sec=0.0,
                last_update_time=0.0,
                is_alive=True,
                num_blocks=64,
                block_size=4,
            )
        )

    # 16 full blocks of 4 tokens. Both score terms are prompt tokens, so the
    # prompt has to be long enough for the cache hit to be worth more than the
    # load the routed request itself puts on instance 0.
    req = MockReq("r1", list(range(64)))
    policy.remember_request(req, local_instance_id=0)
    policy.insert_req_blocks(req.request_id)
    assert policy.get_router_load(0) == (1, 64)

    chosen = policy.select_scheduler(req)
    assert chosen == 0


def test_pd_prefill_prefix_among_prefers_higher_hit_prefill_with_real_block_size():
    cfg = _pd_router_config(routing_algorithm="prefix_cache_aware")
    policy = PrefixCacheAwarePolicy(cfg)
    block_size = 256

    policy.update_stats(
        SchedulerStats(
            local_instance_id=0,
            running_requests=0,
            waiting_requests=0,
            pending_tokens=0,
            throughput_tokens_per_sec=0.0,
            last_update_time=0.0,
            is_alive=True,
            num_blocks=16,
            block_size=block_size,
        )
    )
    policy.update_stats(
        SchedulerStats(
            local_instance_id=1,
            running_requests=20,
            waiting_requests=0,
            pending_tokens=0,
            throughput_tokens_per_sec=0.0,
            last_update_time=0.0,
            is_alive=True,
            num_blocks=16,
            block_size=block_size,
        )
    )

    block0 = list(range(0, block_size))
    block1 = list(range(block_size, block_size * 2))
    block2 = list(range(block_size * 2, block_size * 3))
    block3 = list(range(block_size * 3, block_size * 4))

    p0_warm_req = MockReq("p0-warm", block0)
    policy.remember_request(p0_warm_req, local_instance_id=0)
    policy.insert_req_blocks(p0_warm_req.request_id)

    p1_warm_req = MockReq("p1-warm", block0 + block1 + block2)
    policy.remember_request(p1_warm_req, local_instance_id=1)
    policy.insert_req_blocks(p1_warm_req.request_id)

    req = MockReq("pick-best-prefix", block0 + block1 + block2 + block3)

    assert policy.num_hit_blocks(0, policy.build_req_block_hashes(req, 0)) == 1
    assert policy.num_hit_blocks(1, policy.build_req_block_hashes(req, 1)) == 3
    assert policy.select_scheduler(req) == 1


def test_pd_prefill_prefix_fallback_uses_router_local_load_when_no_hits():
    cfg = _pd_router_config(routing_algorithm="prefix_cache_aware")
    policy = PrefixCacheAwarePolicy(cfg)

    policy.update_stats(
        SchedulerStats(
            local_instance_id=0,
            running_requests=3,
            waiting_requests=0,
            pending_tokens=200,
            throughput_tokens_per_sec=0.0,
            last_update_time=0.0,
            is_alive=True,
            num_blocks=8,
            block_size=4,
        )
    )
    policy.update_stats(
        SchedulerStats(
            local_instance_id=1,
            running_requests=1,
            waiting_requests=0,
            pending_tokens=0,
            throughput_tokens_per_sec=0.0,
            last_update_time=0.0,
            is_alive=True,
            num_blocks=8,
            block_size=4,
        )
    )

    req = MockReq("r-worker-load", [11, 12, 13, 14])
    # Worker-reported running_requests are ignored; with equal router-local load,
    # the two-gate min-load tie-breaker picks the last eligible scheduler.
    assert policy.select_scheduler(req) == 1

    policy.remember_request(MockReq("busy", list(range(200))), local_instance_id=0)
    req = MockReq("r-router-load", [21, 22, 23, 24])
    assert policy.select_scheduler(req) == 1


def test_pd_prefill_prefix_releases_router_load_on_first_token():
    cfg = _pd_router_config(routing_algorithm="prefix_cache_aware")
    policy = PrefixCacheAwarePolicy(cfg)
    for local_instance_id in (0, 1):
        policy.update_stats(
            SchedulerStats(
                local_instance_id=local_instance_id,
                running_requests=0,
                waiting_requests=0,
                pending_tokens=0,
                throughput_tokens_per_sec=0.0,
                last_update_time=0.0,
                is_alive=True,
                num_blocks=8,
                block_size=4,
            )
        )

    req = MockReq("r-local", list(range(20)))
    policy.remember_request(req, local_instance_id=0)

    assert policy.get_router_load(0) == (1, 20)
    assert policy.select_scheduler(MockReq("r-next", [100, 101, 102, 103])) == 1

    policy.forget_request(req.request_id)

    assert policy.get_router_load(0) == (0, 0)


def test_pd_load_balancer_least_loaded_with_eligible_subset():
    """Keep ``LoadBalancer`` explicit eligible subset behavior covered."""
    cfg = _pd_router_config(routing_algorithm="least_loaded")
    policy = LoadBalancer(cfg)
    policy.update_stats(
        SchedulerStats(
            local_instance_id=0,
            running_requests=10,
            waiting_requests=0,
            pending_tokens=0,
            throughput_tokens_per_sec=0.0,
            last_update_time=0.0,
            is_alive=True,
        )
    )
    policy.update_stats(
        SchedulerStats(
            local_instance_id=1,
            running_requests=1,
            waiting_requests=0,
            pending_tokens=0,
            throughput_tokens_per_sec=0.0,
            last_update_time=0.0,
            is_alive=True,
        )
    )

    policy.remember_request(MockReq("busy", list(range(20))), local_instance_id=0)

    req = MockReq("lb", [])
    assert policy.select_scheduler(req, eligible_ids=[0, 1]) == 1


def test_pd_router_round_robin_policies():
    cfg = _pd_router_config(
        routing_algorithm="round_robin", routing_algorithm_for_decode="round_robin"
    )
    router = PDRequestRouter(cfg, PDDisaggregationConfig())

    assert isinstance(router.prefill_policy, LoadBalancer)
    assert router.prefill_policy.algorithm == "round_robin"
    assert router.decode_policy.algorithm == "round_robin"

    assert router.prefill_policy.select_scheduler(MockReq("r1")) == 0
    assert router.prefill_policy.select_scheduler(MockReq("r2")) == 1


def test_pd_router_prefix_prefill_decode_uses_decode_policy():
    cfg = _pd_router_config(
        routing_algorithm="prefix_cache_aware",
        routing_algorithm_for_decode="round_robin",
    )
    router = PDRequestRouter(cfg, PDDisaggregationConfig())

    assert isinstance(router.prefill_policy, PrefixCacheAwarePolicy)
    assert router.decode_policy.algorithm == "round_robin"


def _length_test_router(
    prefill_limits,
    decode_limits,
    *,
    length_routing=True,
    decode_length_routing=True,
    routing_algorithm="prefix_cache_aware",
    decode_algorithm="prefix_cache_aware",
):
    cfg = _pd_router_config(
        routing_algorithm=routing_algorithm,
        routing_algorithm_for_decode=decode_algorithm,
    )
    cfg.routing_by_req_len = length_routing
    cfg.decode_routing_by_req_len = decode_length_routing
    args = get_global_args()
    instances = [("prefill", limit) for limit in prefill_limits] + [
        ("decode", limit) for limit in decode_limits
    ]
    args.multi_inst.n_insts = len(instances)
    args.multi_inst.inst_overrides = {
        i: {"multi_inst": {"role": role}} for i, (role, _) in enumerate(instances)
    }
    set_global_args(args, need_ensure=False, need_preprocess=False)

    class LengthTestPDRequestRouter(TestPDRequestRouter):
        def _scheduler_max_seq_len(self, inst_id):
            return instances[inst_id][1]

        def _reject_ttft_timeout(self, request, stage="ttft_router"):
            return False

    router = LengthTestPDRequestRouter(cfg, PDDisaggregationConfig())
    return router


@pytest.mark.parametrize("total_len,expected_sid", [(8, 0), (9, 1), (16, 1), (17, 2)])
def test_pd_length_buckets_precede_load(total_len, expected_sid):
    router = _length_test_router(
        [32], [8, 16, 32], decode_algorithm="power_of_two_choices"
    )
    # A less-loaded larger bucket must not steal a request from a smaller one.
    router.decode_policy.remember_request(MockReq("busy"), 0, pending_tokens=0)
    request = MockReq("boundary", [1] * (total_len - 1), 1)

    asyncio.run(router.add_request(request))

    assert (
        router.pending_pd_requests[request.request_id].decode_scheduler_id
        == expected_sid
    )


def test_pd_length_bucket_prefix_cache_miss_uses_least_loaded_replica():
    router = _length_test_router([32], [8, 8])
    router.decode_policy.remember_request(MockReq("busy"), 0, pending_tokens=0)
    request = MockReq("no-affinity", [1] * 7, 1)

    asyncio.run(router.add_request(request))

    assert router.pending_pd_requests[request.request_id].decode_scheduler_id == 1


def test_pd_length_bucket_round_robin_cycles_within_bucket():
    router = _length_test_router([32], [8, 8], decode_algorithm="round_robin")

    picked = []
    for i in range(4):
        request = MockReq(f"rr-{i}", [1] * 7, 1)
        asyncio.run(router.add_request(request))
        picked.append(
            router.pending_pd_requests[request.request_id].decode_scheduler_id
        )

    assert picked == [0, 1, 0, 1]


def test_pd_length_bucket_round_robin_leaves_no_replica_idle():
    router = _length_test_router([32], [8, 16, 16], decode_algorithm="round_robin")

    picked = []
    for i in range(4):
        # 7 + 1 tokens fit the 8k bucket only; 15 + 1 need one of the 16k replicas.
        requests = [
            MockReq(f"short-{i}", [1] * 7, 1),
            MockReq(f"long-{i}", [1] * 15, 1),
        ]
        for request in requests:
            asyncio.run(router.add_request(request))
            picked.append(
                router.pending_pd_requests[request.request_id].decode_scheduler_id
            )

    assert picked == [0, 1, 0, 2, 0, 1, 0, 2]


def test_pd_length_bucket_balances_same_capacity_replicas():
    router = _length_test_router(
        [32], [8, 8, 16], decode_algorithm="power_of_two_choices"
    )
    router.decode_policy.remember_request(MockReq("busy"), 0, pending_tokens=0)
    request = MockReq("balanced", [1] * 7, 1)

    asyncio.run(router.add_request(request))

    assert router.pending_pd_requests[request.request_id].decode_scheduler_id == 1


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("rejected_prompt_len", [7, 9])
def test_pd_length_bucket_admission_and_spillover(role, rejected_prompt_len):
    router = _length_test_router(
        [8, 16],
        [8, 16],
        routing_algorithm="power_of_two_choices",
        decode_algorithm="power_of_two_choices",
    )
    policy = router.prefill_policy if role == "prefill" else router.decode_policy
    for i in range(policy.max_inflight_per_scheduler):
        policy.remember_request(MockReq(f"busy-{i}"), 0, pending_tokens=0)

    request = MockReq("spill", [1] * 7, 1)
    asyncio.run(router.add_request(request))
    pair = router.pending_pd_requests[request.request_id]
    assert (pair.prefill_scheduler_id, pair.decode_scheduler_id) == (
        (1, 0) if role == "prefill" else (0, 1)
    )

    # A full compatible bucket cannot fall back to an incompatible short one.
    for i in range(policy.max_inflight_per_scheduler):
        policy.remember_request(MockReq(f"long-busy-{i}"), 1, pending_tokens=0)
    rejected = MockReq("full", [1] * rejected_prompt_len, 1)
    asyncio.run(router.add_request(rejected))
    assert rejected.error == "No available prefill/decode workers"
    assert rejected.request_id not in router.pending_pd_requests
    assert rejected.request_id not in router.prefill_policy.router_reservations
    assert rejected.request_id not in router.decode_policy.router_reservations


def test_pd_length_bucket_keeps_cache_affinity_within_bucket():
    router = _length_test_router([32], [8, 16])
    policy = router.decode_policy
    policy.instances_num_total_blocks[1] = 16
    policy.instances_block_size[1] = 1
    request = MockReq("cached", [1] * 7, 1)
    policy.remember_request(MockReq("warm-cache", [1] * 7), 1, pending_tokens=0)
    assert policy.num_hit_blocks(1, policy.build_req_block_hashes(request, 1)) == 7

    asyncio.run(router.add_request(request))

    assert router.pending_pd_requests[request.request_id].decode_scheduler_id == 0


def test_pd_length_bucket_skips_dead_short_replica():
    router = _length_test_router([32], [8, 16], decode_algorithm="power_of_two_choices")
    router.decode_policy.scheduler_stats[0].is_alive = False
    request = MockReq("live", [1] * 7, 1)

    asyncio.run(router.add_request(request))

    assert router.pending_pd_requests[request.request_id].decode_scheduler_id == 1


def test_pd_length_bucket_reaps_stale_reservation():
    router = _length_test_router([32], [8], decode_algorithm="power_of_two_choices")
    policy = router.decode_policy
    policy.max_inflight_per_scheduler = 1
    policy.remember_request(MockReq("stale"), 0, pending_tokens=0)
    policy.router_reservations["stale"].reserved_at = (
        time.monotonic() - policy.router_reservation_timeout_s - 1
    )
    request = MockReq("fresh", [1] * 7, 1)

    asyncio.run(router.add_request(request))

    assert router.pending_pd_requests[request.request_id].decode_scheduler_id == 0
    assert "stale" not in policy.router_reservations
    assert not request.finished


def test_pd_without_length_routing_keeps_soft_overflow():
    router = _length_test_router(
        [8],
        [8],
        length_routing=False,
        decode_length_routing=False,
        decode_algorithm="power_of_two_choices",
    )
    for i in range(router.decode_policy.max_inflight_per_scheduler):
        router.decode_policy.remember_request(MockReq(f"busy-{i}"), 0, pending_tokens=0)
    request = MockReq("overflow", [1], 1)

    asyncio.run(router.add_request(request))

    assert router.pending_pd_requests[request.request_id].decode_scheduler_id == 0


async def _run_pd_router_iteration(router):
    router._shutdown = False
    task = asyncio.create_task(router._pd_request_processor_task())
    await asyncio.sleep(0)
    router._shutdown = True
    await asyncio.wait_for(task, timeout=1)


def test_pd_router_length_admission_respects_routing_flags():
    cases = [
        ([8], [16], 9, 1, True, True, True),
        ([16], [8], 9, 1, True, True, True),
        ([16], [8], 7, 2, True, True, True),
        ([4, 8], [4, 8], 7, 2, True, True, True),
        ([8], [16], 9, 1, True, False, True),
        ([16], [8], 7, 2, False, True, True),
        ([8], [16], 9, 1, False, True, False),
        ([16], [8], 7, 2, True, False, False),
        ([8], [8], 9, 1, False, False, False),
    ]
    for (
        prefill_limits,
        decode_limits,
        prompt_len,
        max_new_tokens,
        length_routing,
        decode_length_routing,
        rejected,
    ) in cases:
        router = _length_test_router(
            prefill_limits,
            decode_limits,
            length_routing=length_routing,
            decode_length_routing=decode_length_routing,
        )
        assert ("max_seq_len" in router.prefill_schedulers[0]) == length_routing
        assert ("max_seq_len" in router.decode_schedulers[0]) == decode_length_routing
        request = MockReq("oversize", [1] * prompt_len, max_new_tokens)
        selected_requests = []

        async def select(request):
            selected_requests.append(request)
            return True

        router._add_pd_request = select
        asyncio.run(router.add_request(request))

        if rejected:
            assert not selected_requests
            assert request.finish_reason == "length"
            assert router._test_finished_reqs == {request.request_id}
            assert router.total_requests == 1
        else:
            assert selected_requests == [request]
            assert request.finish_reason is FinishReason.UNKNOWN
            assert not router._test_finished_reqs
            assert router.total_requests == 0
        assert not router.pending_pd_requests
        assert not router.pending_requests


def test_pd_router_length_boundary_and_queue_progress():
    cases = [
        ([8], [16], 8, 8, 0),
        ([16], [8], 7, 1, 0),
        ([4, 8], [4, 8], 7, 1, 1),
    ]
    for (
        prefill_limits,
        decode_limits,
        prompt_len,
        max_new_tokens,
        expected_sid,
    ) in cases:
        router = _length_test_router(prefill_limits, decode_limits)
        oversize = MockReq("oversize", [1] * (max(prefill_limits) + 1))
        valid = MockReq("valid", [1] * prompt_len, max_new_tokens)
        dispatched_requests = []

        async def dispatched(pd_request):
            dispatched_requests.append(pd_request)
            router._shutdown = True

        router._process_pd_request = dispatched
        asyncio.run(router.add_request(oversize))
        asyncio.run(router.add_request(valid))
        asyncio.run(asyncio.wait_for(router._pd_request_processor_task(), timeout=1))

        assert router._test_finished_reqs == {oversize.request_id}
        assert router.total_requests == 1
        pair = router.pending_pd_requests[valid.request_id]
        assert pair.prefill_scheduler_id == expected_sid
        assert pair.decode_scheduler_id == expected_sid
        assert dispatched_requests == [pair]


def test_pd_router_rejects_unavailable_capable_worker(monkeypatch):
    monkeypatch.setattr(
        "chitu.distributed.pd_disaggregation.pd_request_router.report_and_exit",
        pytest.fail,
    )
    for unavailable_role in ("prefill", "decode"):
        router = _length_test_router([4, 8], [4, 8])
        policy = (
            router.prefill_policy
            if unavailable_role == "prefill"
            else router.decode_policy
        )
        policy.scheduler_stats[1].is_alive = False
        request = MockReq("rejected", [1] * 7, 1)

        asyncio.run(router.add_request(request))

        assert router._test_finished_reqs == {request.request_id}
        assert request.finish_reason == "error"
        assert request.error == "No available prefill/decode workers"
        assert router.total_requests == 1
        assert not router.pending_pd_requests
        assert not router.pending_requests
        assert not router.prefill_policy.router_reservations
        assert not router.decode_policy.router_reservations

        policy.scheduler_stats[1].is_alive = True
        asyncio.run(_run_pd_router_iteration(router))

        assert not router.pending_pd_requests
        assert request.finished
        replacement = MockReq("replacement", [1] * 7, 1)
        asyncio.run(router.add_request(replacement))
        pair = router.pending_pd_requests[replacement.request_id]
        assert pair.prefill_scheduler_id == 1
        assert pair.decode_scheduler_id == 1


def test_pd_router_rejects_no_live_workers():
    for unavailable_role in ("prefill", "decode"):
        cfg = _pd_router_config(routing_algorithm="round_robin")
        router = TestPDRequestRouter(cfg, PDDisaggregationConfig())
        policy = (
            router.prefill_policy
            if unavailable_role == "prefill"
            else router.decode_policy
        )
        for stats in policy.scheduler_stats.values():
            stats.is_alive = False
        request = MockReq("unavailable", [1, 2])

        asyncio.run(router.add_request(request))

        assert request.error == "No available prefill/decode workers"
        assert router._test_finished_reqs == {request.request_id}
        assert not router.pending_requests
        assert not router.pending_pd_requests
        assert not router.prefill_policy.router_reservations
        assert not router.decode_policy.router_reservations
        assert not router.pd_coordination_service.pd_pairs


def test_pd_router_pending_pair_failure():
    for failed_role in ("prefill", "decode"):
        for has_alternative in (True, False):
            router = _length_test_router([8, 8], [8, 8])
            request = MockReq("pending", [1] * 7, 1)
            asyncio.run(router.add_request(request))
            original_pair = router.pending_pd_requests[request.request_id]
            policy = (
                router.prefill_policy
                if failed_role == "prefill"
                else router.decode_policy
            )
            failed_sid = (
                original_pair.prefill_scheduler_id
                if failed_role == "prefill"
                else original_pair.decode_scheduler_id
            )
            policy.scheduler_stats[failed_sid].is_alive = False
            if not has_alternative:
                for stats in policy.scheduler_stats.values():
                    stats.is_alive = False

            handler = (
                router.handle_dead_instance_prefill
                if failed_role == "prefill"
                else router.handle_dead_instance_decode
            )
            asyncio.run(handler(failed_sid))

            if has_alternative:
                replacement = router.pending_pd_requests[request.request_id]
                assert replacement is not original_pair
                assert list(router.pending_requests) == [replacement]
                assert not router._test_finished_reqs
                selected_sid = (
                    replacement.prefill_scheduler_id
                    if failed_role == "prefill"
                    else replacement.decode_scheduler_id
                )
                assert selected_sid != failed_sid
                assert request.request_id in router.pd_coordination_service.pd_pairs
            else:
                assert request.error == "No available prefill/decode workers"
                assert router._test_finished_reqs == {request.request_id}
                assert not router.pending_requests
                assert not router.pending_pd_requests
                assert not router.prefill_policy.router_reservations
                assert not router.decode_policy.router_reservations
                assert not router.pd_coordination_service.pd_pairs


def test_pd_router_liveness_heartbeat_refreshes_online_worker():
    cfg = _pd_router_config(routing_algorithm="round_robin")
    router = PDRequestRouter(cfg, PDDisaggregationConfig())
    stats = router.prefill_policy.scheduler_stats[0]
    stats.last_heartbeat_time = 0.0
    router.prefill_schedulers[0]["instance_uuid"] = "prefill-uuid"

    router._record_liveness_heartbeat(
        {
            "pd_mode": "prefill_only",
            "local_instance_id": 0,
            "instance_uuid": "prefill-uuid",
        }
    )

    assert stats.last_heartbeat_time > 0.0
    assert stats.is_alive


def test_pd_router_handle_instance_fail():
    cfg = _pd_router_config(routing_algorithm="round_robin")
    router = TestPDRequestRouter(cfg, PDDisaggregationConfig())

    req_list = [
        ("test0", 0, 0),
        ("test1", 1, 0),
        ("test2", 0, 1),
    ]
    for request_id, prefill_id, decode_id in req_list:
        router._test_create_mock_pd_request(request_id, prefill_id, decode_id)

    asyncio.run(router.handle_dead_instance_prefill(1))
    router._test_check_decode_msg(0, "pd_prefill_fail", ["test1"])
    # prefill fail should not finish request
    assert len(router._test_finished_reqs) == 0

    asyncio.run(router.handle_dead_instance_decode(0))
    router._test_check_prefill_msg(0, "pd_decode_fail", ["test0"])
    router._test_check_prefill_msg(1, "pd_decode_fail", [])
    assert router._test_finished_reqs == {"test0"}


# ---------------------------------------------------------------------------
# A Router started without instances
#
# With `multi_inst.fail_fast=False` the Router must come up while its instances
# are still starting, park the slots that are not online and connect each one when
# it registers. The strict startup path (True) must stay unchanged.
# ---------------------------------------------------------------------------

#: Schedulers are indexed by their role-local id, not by their global instance
#: id: the decode instance of `_pd_router_config` has global instance id 2 and
#: registers itself as `decode_instance_0`.
DECODE_SLOT = 0


@pytest.fixture
def isolated_coordinator():
    """Give one test its own endpoint store, so registered roles do not leak."""
    init_coordinator("127.0.0.1", 0, is_coordinator_host=True, override_existing=True)
    yield


def _destroy_router(router: PDRequestRouter) -> None:
    """Close a test router's ZMQ sockets, and then its context.

    A `zmq.Context` garbage collected before its sockets blocks in `term()`
    forever, which hangs the whole test session instead of failing one test.
    """
    for socket in list(router.prefill_sockets.values()) + list(
        router.decode_sockets.values()
    ):
        socket.close(linger=0)
    if router.stats_socket is not None:
        router.stats_socket.close(linger=0)
        router.stats_socket = None
    router.context.destroy(linger=0)


@pytest.fixture
def make_pd_router(isolated_coordinator):
    """Build PD request routers, and destroy every one of them after the test."""
    routers: list[PDRequestRouter] = []

    def _make(*, fail_fast: bool, launch_timeout: float = 3600.0) -> PDRequestRouter:
        cfg = _pd_router_config(
            routing_algorithm="round_robin", launch_timeout=launch_timeout
        )
        # `fail_fast` is a `multi_inst` setting; the service passes it to the
        # Router separately from the router config.
        router = PDRequestRouter(cfg, PDDisaggregationConfig(), fail_fast=fail_fast)
        routers.append(router)
        return router

    yield _make

    for router in routers:
        _destroy_router(router)


def _tolerant_router(make_pd_router) -> PDRequestRouter:
    """A Router of a standalone deployment, which does not wait for instances."""
    return make_pd_router(fail_fast=False)


def _strict_router(make_pd_router, *, launch_timeout: float = 3600.0):
    """A Router launched together with all of its instances."""
    return make_pd_router(fail_fast=True, launch_timeout=launch_timeout)


def test_find_endpoint_returns_none_until_endpoint_is_registered(isolated_coordinator):
    assert find_endpoint("prefill_instance_0", "request_port") is None

    set_endpoint("prefill_instance_0", "request_port", "127.0.0.1", 39801)

    assert find_endpoint("prefill_instance_0", "request_port") == (
        "127.0.0.1",
        39801,
    )


def test_pd_router_tolerant_startup_parks_the_schedulers_that_are_not_online(
    make_pd_router,
):
    router = _tolerant_router(make_pd_router)

    asyncio.run(router._init_pd_sockets())

    # Nothing is online yet, so every declared slot is parked as `pending`.
    # Neither the routing policies nor the heartbeat monitor may treat a parked
    # slot as an online scheduler.
    for slot in (0, 1):
        assert router.prefill_schedulers[slot]["status"] == "pending"
        assert not router.prefill_policy.scheduler_stats[slot].is_alive
    assert router.decode_schedulers[DECODE_SLOT]["status"] == "pending"
    assert not router.decode_policy.scheduler_stats[DECODE_SLOT].is_alive
    assert router.prefill_sockets == {}
    assert router.decode_sockets == {}


def test_pd_router_tolerant_startup_connects_the_schedulers_that_are_online(
    make_pd_router,
):
    set_endpoint("prefill_instance_1", "request_port", "127.0.0.1", 39802)
    router = _tolerant_router(make_pd_router)

    asyncio.run(router._init_pd_sockets())

    assert router.prefill_schedulers[1]["status"] == "online"
    assert router.prefill_schedulers[1]["address"] == "tcp://127.0.0.1:39802"
    assert list(router.prefill_sockets) == [1]
    # Slot 0 has not registered, so it is parked instead of stopping the Router.
    assert router.prefill_schedulers[0]["status"] == "pending"


def test_pd_router_tolerant_first_connect_does_not_bump_generation(make_pd_router):
    router = _tolerant_router(make_pd_router)
    asyncio.run(router._init_pd_sockets())
    assert router.prefill_schedulers[0]["status"] == "pending"

    # The instance registers, and the statistics collector connects it. No peer
    # ever saw this slot online, so this is a first connect, not a reconnection:
    # the peers must keep the metadata they built for it.
    set_endpoint("prefill_instance_0", "request_port", "127.0.0.1", 39803)
    connected = asyncio.run(router._connect_scheduler("prefill", 0))

    assert connected
    assert router.prefill_schedulers[0]["status"] == "online"
    assert router.prefill_schedulers[0]["generation"] == 0


def test_pd_router_reconnect_of_a_scheduler_that_was_online_bumps_generation(
    make_pd_router,
):
    router = _tolerant_router(make_pd_router)
    decode_role = f"decode_instance_{DECODE_SLOT}"
    set_endpoint(decode_role, "request_port", "127.0.0.1", 39804)
    assert asyncio.run(router._connect_scheduler("decode", DECODE_SLOT))

    # The slot goes offline, and a new incarnation of it reconnects with a new
    # endpoint, which the peers have to refresh.
    router.decode_schedulers[DECODE_SLOT]["status"] = "offline"
    router.decode_policy.scheduler_stats[DECODE_SLOT].is_alive = False
    set_endpoint(decode_role, "request_port", "127.0.0.1", 39805)
    assert asyncio.run(
        router._connect_scheduler("decode", DECODE_SLOT, new_generation=True)
    )

    assert router.decode_schedulers[DECODE_SLOT]["generation"] == 1
    assert router.decode_schedulers[DECODE_SLOT]["address"] == "tcp://127.0.0.1:39805"


def test_pd_router_strict_startup_fails_when_a_scheduler_never_registers(
    make_pd_router,
):
    router = _strict_router(make_pd_router, launch_timeout=0.2)

    with pytest.raises(RuntimeError):
        asyncio.run(router._init_pd_sockets())


def test_pd_router_tolerant_router_stays_up_with_no_scheduler_online(make_pd_router):
    router = _tolerant_router(make_pd_router)
    asyncio.run(router._init_pd_sockets())
    shutdowns = []

    async def _record_shutdown():
        shutdowns.append(True)

    router._shutdown_service_after_all_workers_down = _record_shutdown
    stopped = asyncio.run(router._handle_dead_workers({"prefill": [], "decode": []}))

    # Instances of a standalone Router are started and restarted separately, so
    # the Router does not stop when none of them is online.
    assert not stopped
    assert shutdowns == []


def test_pd_router_strict_router_stops_when_no_scheduler_is_online(make_pd_router):
    router = _strict_router(make_pd_router)
    for slot in (0, 1):
        router.prefill_policy.scheduler_stats[slot].is_alive = False
    router.decode_policy.scheduler_stats[DECODE_SLOT].is_alive = False
    shutdowns = []

    async def _record_shutdown():
        shutdowns.append(True)

    router._shutdown_service_after_all_workers_down = _record_shutdown
    stopped = asyncio.run(router._handle_dead_workers({"prefill": [], "decode": []}))

    assert stopped
    assert shutdowns == [True]
