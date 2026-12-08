# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import logging
import time
import threading
from contextlib import contextmanager
from typing import Optional
from prometheus_client import Counter, Gauge, Histogram, start_http_server
import atexit
import torch

from chitu.backend import Backend
from chitu.distributed.coordinator import find_endpoint
from chitu.distributed.parallel_state import (
    get_dp_group,
    get_tp_group,
    get_pp_group,
    get_pcp_group,
    get_dp_size,
)
from chitu.boot.tcp_ip import get_local_ip
from chitu.global_vars import get_global_args
from chitu.kv_cache.manager_names import MAIN_CACHE_NAME
from chitu.metrics.cache_stats import kvcache_stats, get_prealloc_blocks
from chitu.metrics.task_stats import count_tasks_for_dp_rank, count_tasks_non_dp
from chitu.accelerator_monitor import get_accelerator_memory_bytes
from chitu.metrics.registry import (
    close_active_metrics_runtime,
    get_active_metrics_runtime,
)
from chitu.metrics.definitions import (
    MetricContext,
    MetricType,
    get_metric_definition,
    raw_metrics_for_context,
    should_collect_metric,
)

logger = logging.getLogger(__name__)


def _metrics_interval_s(name: str) -> float:
    try:
        return max(0.0, float(getattr(get_global_args().metrics, name)))
    except (AssertionError, AttributeError, TypeError, ValueError):
        return 1.0


_COLLECTOR_ATTR_BY_METRIC_NAME = {
    "chitu_total_generated_tokens": "total_generated_tokens",
    "chitu_total_prompt_tokens": "total_prompt_tokens",
    "chitu_total_hit_tokens": "total_hit_tokens",
    "chitu_total_task_evictions": "total_task_evictions",
    "chitu_mtp_proposed_tokens": "mtp_proposed_tokens",
    "chitu_mtp_accepted_tokens": "mtp_accepted_tokens",
    "chitu_mtp_accepted_draft_tokens": "mtp_accepted_draft_tokens",
    "chitu_kv_cache_usage_ratio": "kv_cache_usage",
    "chitu_used_blocks": "used_blocks",
    "chitu_prefix_cache_idle_blocks": "prefix_cache_idle_blocks",
    "chitu_total_blocks": "total_blocks",
    "chitu_cuda_total_bytes": "cuda_total_bytes",
    "chitu_cuda_used_bytes": "cuda_used_bytes",
    "chitu_torch_allocated_bytes": "torch_allocated_bytes",
    "chitu_torch_reserved_bytes": "torch_reserved_bytes",
    "chitu_running_requests": "running_requests",
    "chitu_waiting_requests": "waiting_requests",
    "chitu_prealloc_blocks": "prealloc_blocks",
}

_COLLECTOR_ZERO_INIT_METRICS = {
    "chitu_total_generated_tokens",
    "chitu_total_prompt_tokens",
    "chitu_total_hit_tokens",
    "chitu_total_task_evictions",
    "chitu_mtp_proposed_tokens",
    "chitu_mtp_accepted_tokens",
    "chitu_cuda_total_bytes",
    "chitu_cuda_used_bytes",
    "chitu_torch_allocated_bytes",
    "chitu_torch_reserved_bytes",
    "chitu_running_requests",
    "chitu_waiting_requests",
}


# 部分参考自 sglang 的 metrics.py和 vllm
# ---------------------------------------------------------------------------
# PD Disaggregation Metrics
# ---------------------------------------------------------------------------

_ROLE_CONTEXT = lambda role: MetricContext(inst_role=role)
_SERVICE_CONTEXT = MetricContext(is_router=True)


def _current_instance_rank_labels() -> dict[str, str]:
    collector = PrometheusMetricsCollector.get_instance()
    if collector is None:
        raise RuntimeError("Prometheus metrics collector is not initialized")
    return {"instance_id": str(collector.instance_id), "rank": str(collector.rank)}


def _role_metric(name: str, role: str):
    runtime = get_active_metrics_runtime()
    if runtime is None:
        return None
    metric = runtime.registry.get_for_context(name, _ROLE_CONTEXT(role))
    if metric is None:
        raise RuntimeError(f"Metric {name} is not collected for role {role}")
    return metric


def _service_metric(name: str):
    runtime = get_active_metrics_runtime()
    if runtime is None:
        return None
    metric = runtime.registry.get_for_context(name, _SERVICE_CONTEXT)
    if metric is None:
        raise RuntimeError(f"Metric {name} is not collected by the service context")
    return metric


def _rank_metric(name: str):
    runtime = get_active_metrics_runtime()
    if runtime is None:
        return None
    collector = PrometheusMetricsCollector.get_instance()
    if collector is None:
        raise RuntimeError("Prometheus metrics collector is not initialized")
    metric = runtime.registry.get_for_context(name, collector.metric_context)
    if metric is None:
        raise RuntimeError(
            f"Metric {name} is not collected for rank={collector.rank} instance={collector.instance_id}"
        )
    return metric


# ---------------------------------------------------------------------------
# Lightweight helpers (zero-allocation hot path)
# ---------------------------------------------------------------------------


@contextmanager
def observe_pd_stage(role: str, stage: str):
    """Context-manager that records stage duration into the Histogram.

    Uses ``time.monotonic()`` to avoid wall-clock jumps.  The cost is a
    single ``Histogram.observe(float)`` call on exit -- no string formatting
    or memory allocation on the hot path.
    """
    start = time.monotonic()
    try:
        yield
    finally:
        duration = time.monotonic() - start
        metric = _role_metric("chitu_pd_stage_duration_seconds", role)
        if metric is not None:
            metric.labels(role=role, stage=stage).observe(duration)


def observe_stage_duration(role: str, stage: str, duration_s: float):
    """Record a pre-computed stage duration (seconds) into the Histogram."""
    if duration_s >= 0:
        metric = _role_metric("chitu_pd_stage_duration_seconds", role)
        if metric is not None:
            metric.labels(role=role, stage=stage).observe(duration_s)


#: Stages of the Router's own per-request timeline, all recorded into
#: ``chitu_pd_stage_duration_seconds{role="router"}`` so the existing
#: before/after collector-dump tooling picks them up unchanged.
#:
#: * ``req_received``  HTTP handler entry -> request params assembled
#: * ``tokenize``      the chat-template + tokenizer call itself
#: * ``routed``        HTTP handler entry -> request dispatched to P and D
#: * ``first_token``   HTTP handler entry -> first token forwarded to the client
#:
#: ``recv`` (scheduler selection) and ``dispatch`` (the ZMQ dual send) already
#: existed and are unchanged.
ROUTER_STAGES = ("req_received", "tokenize", "routed", "first_token")


def observe_router_stage(stage: str, duration_s: float):
    """Record one Router-side stage duration (seconds).

    A no-op when no metrics runtime is active (offline tests, worker-only
    processes), so call sites need no guard.
    """
    if duration_s < 0:
        return
    metric = _role_metric("chitu_pd_stage_duration_seconds", "router")
    if metric is not None:
        metric.labels(role="router", stage=stage).observe(duration_s)


def observe_e2e_duration(duration_s: float):
    """Record end-to-end request duration."""
    if duration_s >= 0:
        metric = _service_metric("chitu_e2e_request_duration_seconds")
        if metric is not None:
            metric.observe(duration_s)


def observe_ttft(duration_s: float):
    """Record time-to-first-token."""
    if duration_s >= 0:
        metric = _service_metric("chitu_time_to_first_token_seconds")
        if metric is not None:
            metric.observe(duration_s)


def observe_tpot(duration_s: float):
    """Record one successful request's mean time per output token."""
    if duration_s >= 0:
        metric = _service_metric("chitu_time_per_output_token_seconds")
        if metric is not None:
            metric.observe(duration_s)


def observe_inter_token_intervals(gap_s: float | None, num_tokens: int):
    """Record delivery gaps; tokens in one output batch share a timestamp."""
    metric = _service_metric("chitu_inter_token_latency_seconds")
    if metric is None:
        return
    if gap_s is not None:
        metric.observe(gap_s)
    for _ in range(num_tokens - 1):
        metric.observe(0)


def observe_kv_transfer(size_bytes: float = 0, duration_s: float | None = None):
    """Record KV transfer size and duration."""
    if get_active_metrics_runtime() is None:
        return
    labels = _current_instance_rank_labels()
    if size_bytes > 0:
        metric = _rank_metric("chitu_kv_transfer_size_bytes")
        assert metric is not None
        metric.labels(**labels).observe(size_bytes)
    if duration_s is not None and duration_s >= 0:
        metric = _rank_metric("chitu_kv_transfer_duration_seconds")
        assert metric is not None
        metric.labels(**labels).observe(duration_s)


def set_queue_size(role: str, queue_name: str, size: int):
    """Set a queue depth gauge."""
    metric = _role_metric("chitu_pd_queue_size", role)
    if metric is not None:
        metric.labels(role=role, queue_name=queue_name).set(size)


def inc_completed_requests(role: str, count: int = 1):
    """Increment completed requests counter."""
    if get_active_metrics_runtime() is None:
        return
    metric = _rank_metric("chitu_completed_requests_total")
    assert metric is not None
    metric.labels(role=role, **_current_instance_rank_labels()).inc(count)


def inc_kv_transfer_failures(role: str, count: int = 1):
    """Increment KV transfer failure counter."""
    if get_active_metrics_runtime() is None:
        return
    metric = _rank_metric("chitu_kv_transfer_failures_total")
    assert metric is not None
    metric.labels(role=role, **_current_instance_rank_labels()).inc(count)


def inc_request_timeouts(stage: str, count: int = 1):
    """Increment request timeout counter."""
    metric = _service_metric("chitu_request_timeouts_total")
    if metric is not None:
        metric.labels(stage=stage).inc(count)


def set_router_pending_requests(size: int):
    """Set the service-level router pending-request gauge."""
    metric = _service_metric("chitu_router_pending_requests")
    if metric is not None:
        metric.set(size)


def set_active_requests(role: str, size: int):
    """Set the active-request gauge for a role."""
    metric = _role_metric("chitu_active_requests", role)
    if metric is not None:
        metric.labels(role=role).set(size)


class PrometheusMetricsCollector:
    """Singleton metrics collector for Prometheus"""

    _instance: Optional["PrometheusMetricsCollector"] = None
    _lock = threading.RLock()
    _shutting_down = False
    addrs: Optional[list[str]] = None

    @classmethod
    def metric_context_from_distributed(cls) -> MetricContext:
        dp_group = get_dp_group()
        tp_pcp_pp_group = (
            get_tp_group()
            .cartesian_product(get_pcp_group())
            .cartesian_product(get_pp_group())
        )
        multi_inst = getattr(get_global_args(), "multi_inst", None)
        inst_id = 0 if multi_inst is None else multi_inst.inst_id
        inst_role = None if multi_inst is None else getattr(multi_inst, "role", None)
        return MetricContext(
            rank=dp_group.global_rank,
            rank_in_dp=tp_pcp_pp_group.rank_in_group,
            dp_rank=dp_group.rank_in_group,
            inst_id=inst_id,
            inst_role=inst_role,
            is_frontend=(
                multi_inst is not None
                and multi_inst.n_insts == 1
                and dp_group.global_rank == 0
            ),
        )

    @classmethod
    def get_instance(
        cls, is_create: bool = False
    ) -> Optional["PrometheusMetricsCollector"]:
        if cls._shutting_down:
            return None

        if cls._instance is not None:
            return cls._instance

        if not is_create:
            return None

        with cls._lock:
            if cls._instance is None:
                runtime = get_active_metrics_runtime()
                if runtime is None:
                    raise RuntimeError(
                        "Prometheus metrics collector requires an active metrics runtime context"
                    )
                metric_context = runtime.metric_context
                cls._instance = cls(
                    rank=0 if metric_context.rank is None else metric_context.rank,
                    rank_in_dp=(
                        0
                        if metric_context.rank_in_dp is None
                        else metric_context.rank_in_dp
                    ),
                    dp_rank=(
                        0 if metric_context.dp_rank is None else metric_context.dp_rank
                    ),
                    inst_id=(
                        0 if metric_context.inst_id is None else metric_context.inst_id
                    ),
                    is_router=metric_context.is_router,
                    metric_context=metric_context,
                )
                if cls._instance.addr is not None:
                    cls.addrs = [cls._instance.addr]
                else:
                    cls.addrs = []
        return cls._instance

    @classmethod
    def get_router_instance(
        cls, is_create: bool = False
    ) -> Optional["PrometheusMetricsCollector"]:
        if cls._shutting_down:
            return None

        if cls._instance is not None:
            return cls._instance

        if not is_create:
            return None

        with cls._lock:
            if cls._instance is None:
                runtime = get_active_metrics_runtime()
                if runtime is None:
                    raise RuntimeError(
                        "Prometheus router metrics collector requires an active metrics runtime context"
                    )
                if not runtime.metric_context.is_router:
                    raise RuntimeError(
                        "Router metrics collector requires a router context"
                    )
                cls._instance = cls(
                    is_router=True,
                    metric_context=runtime.metric_context,
                )
                if cls._instance.addr is not None:
                    cls.addrs = [cls._instance.addr]
                else:
                    cls.addrs = []
        return cls._instance

    def __init__(
        self,
        rank: int = 0,
        rank_in_dp: int = 0,
        dp_rank: int = 0,
        inst_id: int = 0,
        is_router: bool = False,
        metric_context: MetricContext | None = None,
    ):
        self.rank: int = rank
        self.rank_in_dp: int = rank_in_dp
        self.dp_id: int = dp_rank
        self.instance_id: int = inst_id
        self.is_dp_metrics_rank = rank_in_dp == 0
        self.is_main_rank = rank == 0
        self.is_router = is_router
        self.metric_context: MetricContext
        self.dp_size = get_dp_size()

        self.total_generated_tokens: Optional[Counter] = None
        self.total_prompt_tokens: Optional[Counter] = None
        self.total_hit_tokens: Optional[Counter] = None
        self.total_task_evictions: Optional[Counter] = None
        self.mtp_proposed_tokens: Optional[Counter] = None
        self.mtp_accepted_tokens: Optional[Counter] = None
        self.mtp_accepted_draft_tokens: Optional[Histogram] = None
        self.kv_cache_usage: Optional[Gauge] = None
        self.used_blocks: Optional[Gauge] = None
        self.prefix_cache_idle_blocks: Optional[Gauge] = None
        self.total_blocks: Optional[Gauge] = None
        self.cuda_total_bytes: Optional[Gauge] = None
        self.cuda_used_bytes: Optional[Gauge] = None
        self.torch_allocated_bytes: Optional[Gauge] = None
        self.torch_reserved_bytes: Optional[Gauge] = None
        self.running_requests: Optional[Gauge] = None
        self.waiting_requests: Optional[Gauge] = None
        self.prealloc_blocks: Optional[Gauge] = None
        self.collector_server = None
        self.collector_thread = None
        self._memory_thread: threading.Thread | None = None
        self._memory_stop = threading.Event()
        self._memory_wake = threading.Event()
        self._memory_interval_s = _metrics_interval_s("gpu_memory_refresh_interval_s")
        self._step_interval_s = _metrics_interval_s("prometheus_scrape_interval")
        self._next_step_refresh = 0.0
        self.ip: Optional[str] = None
        self.port: Optional[int] = None

        try:
            if metric_context is None:
                metric_context = MetricContext(
                    rank=rank,
                    rank_in_dp=rank_in_dp,
                    dp_rank=dp_rank,
                    inst_id=inst_id,
                    is_router=is_router,
                )
            self.metric_context = metric_context
            runtime = get_active_metrics_runtime()
            if runtime is None:
                raise RuntimeError(
                    "Prometheus metrics collector requires an active metrics runtime context"
                )
            metric_definitions = raw_metrics_for_context(metric_context)
            metrics = runtime.registry.get_all_for_context(metric_context)

            for metric in metric_definitions:
                prometheus_metric = metrics[metric.name]
                attr_name = _COLLECTOR_ATTR_BY_METRIC_NAME.get(metric.name)
                if attr_name is not None:
                    setattr(self, attr_name, prometheus_metric)
                if metric.name not in _COLLECTOR_ZERO_INIT_METRICS:
                    continue
                labeled_metric = prometheus_metric.labels(
                    rank=rank, dp_id=dp_rank, instance_id=inst_id
                )
                if metric.type == MetricType.COUNTER:
                    labeled_metric.inc(0)
                elif metric.type == MetricType.GAUGE:
                    labeled_metric.set(0)
            self._initialize_common_labeled_metrics(metric_context)
            # init kv cache and prealloc blocks via update_kvcache_usage
            self._update_kvcache_usage()

            if runtime.start_http_server:
                try:
                    ip = get_local_ip()
                except Exception as e:
                    logger.warning(
                        f"Failed to get local IP: {e}, use 127.0.0.1 as default"
                    )
                    ip = "127.0.0.1"
                # Port 0 lets the kernel allocate and bind a free port atomically,
                # avoiding a race between probing and binding. The assigned port is
                # read from server_port below. This requires prometheus-client >=
                # 0.20; earlier versions return None from start_http_server().
                #
                # A restarted PD instance reuses its previous collector port so the
                # Prometheus scrape target remains valid.
                port = 0
                if (
                    not is_router
                    and get_global_args().boot.restart_instance_id is not None
                ):
                    host_role = f"instance_{inst_id}_rank_{rank}"
                    endpoint = find_endpoint(host_role, "prometheus_collector_port")
                    if endpoint is not None:
                        previous_ip, port = endpoint
                        if previous_ip != ip:
                            raise RuntimeError(
                                f"Cannot reuse Prometheus collector endpoint for {host_role}: "
                                f"previous IP {previous_ip} differs from local IP {ip}"
                            )
                    else:
                        # An explicitly selected instance may be starting for the
                        # first time, so restart_instance_id does not imply an
                        # endpoint exists. This can also mean coordinator state was
                        # lost, in which case an existing scrape target may go stale.
                        logger.warning(
                            f"No previous Prometheus collector endpoint for {host_role}; "
                            "allocating a new port"
                        )

                    # Keep the existing Prometheus scrape target valid. A bind failure
                    # must propagate instead of selecting another port.
                self.collector_server, self.collector_thread = start_http_server(port)
                self.ip = ip
                self.port = self.collector_server.server_port
                logger.info(f"Prometheus metrics server started on addr {self.addr}")
            else:
                self.ip = "127.0.0.1"
                self.port = 0
            atexit.register(PrometheusMetricsCollector.stop_instance)

        except Exception as e:
            logger.error(f"Failed to start Prometheus metrics collector: {e}")
            raise

    @property
    def addr(self) -> Optional[str]:
        if self.ip is None or self.port is None:
            return None
        return f"{self.ip}:{self.port}"

    def _initialize_common_labeled_metrics(self, metric_context: MetricContext) -> None:
        runtime = get_active_metrics_runtime()
        if runtime is None:
            raise RuntimeError("Prometheus metrics collector is not initialized")
        if self.mtp_accepted_draft_tokens is not None:
            draft_tokens = get_global_args().infer.mtp_size - 1
            if draft_tokens > 0:
                self.mtp_accepted_draft_tokens.labels(
                    rank=self.rank,
                    dp_id=self.dp_id,
                    instance_id=self.instance_id,
                    draft_tokens=draft_tokens,
                )
        if metric_context.inst_role == "prefill":
            # Export zero counts before traffic so rate() includes the first send.
            for name in (
                "chitu_kv_transfer_duration_seconds",
                "chitu_kv_transfer_wait_seconds",
                "chitu_kv_transfer_size_bytes",
                "chitu_kv_transfer_pending_requests",
                "chitu_kv_transfer_inflight_requests",
            ):
                runtime.registry.get(name).labels(
                    instance_id=str(metric_context.inst_id),
                    rank=str(metric_context.rank),
                )
        if metric_context.inst_role in {"prefill", "decode"}:
            role = metric_context.inst_role
            runtime.registry.get("chitu_kv_transfer_failures_total").labels(
                role=role,
                instance_id=str(metric_context.inst_id),
                rank=str(metric_context.rank),
            ).inc(0)
            runtime.registry.get("chitu_completed_requests_total").labels(
                role=role,
                instance_id=str(metric_context.inst_id),
                rank=str(metric_context.rank),
            ).inc(0)
        if metric_context.is_router:
            for stage in (
                "ttft_router",
                "ttft_pd_router",
                "ttft_scheduler",
                "ttft_pd_prefill",
                "ttft_pd_decode_incoming",
                "ttft_pd_decode_prealloc",
            ):
                _service_metric("chitu_request_timeouts_total").labels(stage=stage).inc(
                    0
                )
            _service_metric("chitu_router_pending_requests").set(0)
            set_active_requests("decode", 0)

    @classmethod
    def _metric_attr_or_none(cls, metric_name: str, attr_name: str):
        if get_active_metrics_runtime() is None:
            return None, None
        collector = cls.get_instance()
        if not collector:
            raise RuntimeError("Prometheus metrics collector is not initialized")
        if not should_collect_metric(
            get_metric_definition(metric_name), collector.metric_context
        ):
            return collector, None
        metric = getattr(collector, attr_name)
        if metric is None:
            raise RuntimeError(
                f"Metric {metric_name} is selected but not initialized for rank={collector.rank} instance={collector.instance_id}"
            )
        return collector, metric

    @classmethod
    def inc_generated_tokens(cls, count: int = 1):
        if count < 0:
            return

        collector, metric = cls._metric_attr_or_none(
            "chitu_total_generated_tokens", "total_generated_tokens"
        )
        if collector is None or metric is None:
            return
        try:
            metric.labels(
                rank=collector.rank,
                dp_id=collector.dp_id,
                instance_id=collector.instance_id,
            ).inc(count)
        except Exception as e:
            logger.error(f"inc_generated_tokens failed: {e}")

    @classmethod
    def inc_mtp_tokens(cls, proposed: int, accepted: int):
        if proposed <= 0:
            return

        collector, proposed_metric = cls._metric_attr_or_none(
            "chitu_mtp_proposed_tokens", "mtp_proposed_tokens"
        )
        _, accepted_metric = cls._metric_attr_or_none(
            "chitu_mtp_accepted_tokens", "mtp_accepted_tokens"
        )
        if collector is None or proposed_metric is None or accepted_metric is None:
            return
        try:
            proposed_metric.labels(
                rank=collector.rank,
                dp_id=collector.dp_id,
                instance_id=collector.instance_id,
            ).inc(proposed)
            accepted_metric.labels(
                rank=collector.rank,
                dp_id=collector.dp_id,
                instance_id=collector.instance_id,
            ).inc(accepted)
        except Exception as e:
            logger.error(f"inc_mtp_tokens failed: {e}")

    @classmethod
    def observe_mtp_accepted_draft_tokens(cls, lengths: list[int], draft_tokens: int):
        collector, metric = cls._metric_attr_or_none(
            "chitu_mtp_accepted_draft_tokens", "mtp_accepted_draft_tokens"
        )
        if collector is None or metric is None:
            return
        histogram = metric.labels(
            rank=collector.rank,
            dp_id=collector.dp_id,
            instance_id=collector.instance_id,
            draft_tokens=draft_tokens,
        )
        for length in lengths:
            histogram.observe(length)

    @classmethod
    def get_mtp_stats(cls) -> tuple[int, int]:
        """Return (total_proposed, total_accepted) across all DP ranks on this process."""
        collector = cls.get_instance()
        if not collector:
            return 0, 0
        total_proposed = 0
        total_accepted = 0
        if collector.mtp_proposed_tokens:
            for metric in collector.mtp_proposed_tokens.collect():
                for sample in metric.samples:
                    if sample.name.endswith("_total"):
                        total_proposed += int(sample.value)
        if collector.mtp_accepted_tokens:
            for metric in collector.mtp_accepted_tokens.collect():
                for sample in metric.samples:
                    if sample.name.endswith("_total"):
                        total_accepted += int(sample.value)
        return total_proposed, total_accepted

    @classmethod
    def inc_prompt_tokens(cls, count: int = 1):
        if count < 0:
            return

        collector, metric = cls._metric_attr_or_none(
            "chitu_total_prompt_tokens", "total_prompt_tokens"
        )
        if collector is None or metric is None:
            return
        try:
            metric.labels(
                rank=collector.rank,
                dp_id=collector.dp_id,
                instance_id=collector.instance_id,
            ).inc(count)
        except Exception as e:
            logger.error(f"inc_prompt_tokens failed: {e}")

    @classmethod
    def inc_hit_tokens(cls, count: int = 1):
        if count < 0:
            return

        collector, metric = cls._metric_attr_or_none(
            "chitu_total_hit_tokens", "total_hit_tokens"
        )
        if collector is None or metric is None:
            return

        try:
            metric.labels(
                rank=collector.rank,
                dp_id=collector.dp_id,
                instance_id=collector.instance_id,
            ).inc(count)
        except Exception as e:
            logger.error(f"inc_hit_tokens failed: {e}")

    @classmethod
    def refresh_worker_metrics(cls, *, request_event: bool):
        """Publish request events immediately and sample ongoing decode at scrape cadence."""
        collector = cls.get_instance()
        if collector is None:
            return
        now = time.monotonic()
        if not request_event and now < collector._next_step_refresh:
            return
        collector._next_step_refresh = now + collector._step_interval_s
        cls.update_GPU_usage(request_event=request_event)
        cls.update_task_counts()

    @classmethod
    def update_task_counts(cls):
        """Update running/waiting request count metrics."""
        collector, running_metric = cls._metric_attr_or_none(
            "chitu_running_requests", "running_requests"
        )
        _, waiting_metric = cls._metric_attr_or_none(
            "chitu_waiting_requests", "waiting_requests"
        )
        if collector is None or running_metric is None or waiting_metric is None:
            return
        try:
            if collector.is_main_rank:
                running, waiting = count_tasks_for_dp_rank(collector.dp_id)
            else:
                running, waiting = count_tasks_non_dp()
            running_metric.labels(
                rank=collector.rank,
                dp_id=collector.dp_id,
                instance_id=collector.instance_id,
            ).set(running)
            waiting_metric.labels(
                rank=collector.rank,
                dp_id=collector.dp_id,
                instance_id=collector.instance_id,
            ).set(waiting)
        except Exception as e:
            logger.error(f"update_task_counts failed: {e}")

    def _update_kvcache_usage(self):
        if Backend.cache_dict is None or "main" not in Backend.cache_dict:
            return
        if (
            self.total_blocks is None
            or self.used_blocks is None
            or self.kv_cache_usage is None
            or self.prefix_cache_idle_blocks is None
        ):
            raise RuntimeError(
                f"KV cache metrics are not collected for rank={self.rank} instance={self.instance_id}"
            )

        kvcache_stats_dict = kvcache_stats(self.is_main_rank, self.dp_id)
        for dp_id in kvcache_stats_dict:
            rank = get_dp_group().rank_list[dp_id]
            total_blocks, used_blocks, kvcache_usage, reusable_blocks = (
                kvcache_stats_dict[dp_id]
            )
            self.total_blocks.labels(
                rank=rank, dp_id=dp_id, instance_id=self.instance_id
            ).set(total_blocks)
            self.used_blocks.labels(
                rank=rank, dp_id=dp_id, instance_id=self.instance_id
            ).set(used_blocks)
            self.prefix_cache_idle_blocks.labels(
                rank=rank, dp_id=dp_id, instance_id=self.instance_id
            ).set(reusable_blocks)
            if kvcache_usage >= 0:
                self.kv_cache_usage.labels(
                    rank=rank, dp_id=dp_id, instance_id=self.instance_id
                ).set(kvcache_usage)
            else:
                logger.error(
                    f"Unexpected {type(Backend.cache_dict['main']).__name__}.num_blocks({total_blocks}), update_kvcache_usage failed. "
                )
        if self.prealloc_blocks is not None:
            prealloc_blocks_dict = get_prealloc_blocks(self.dp_size)
            if prealloc_blocks_dict:
                for dp_id in prealloc_blocks_dict:
                    rank = get_dp_group().rank_list[dp_id]
                    prealloc_blocks = prealloc_blocks_dict[dp_id]
                    self.prealloc_blocks.labels(
                        rank=rank, dp_id=dp_id, instance_id=self.instance_id
                    ).set(prealloc_blocks)

    @classmethod
    def update_kvcache_usage(cls):
        """Update KV cache usage metrics."""
        if get_active_metrics_runtime() is None:
            return
        collector, metric = cls._metric_attr_or_none(
            "chitu_kv_cache_usage_ratio", "kv_cache_usage"
        )
        if collector is None or metric is None:
            return

        try:
            collector._update_kvcache_usage()
        except Exception as e:
            logger.error(f"update_kvcache_usage failed: {e}")

    @classmethod
    def update_GPU_usage(cls, *, request_event: bool = True):
        if get_active_metrics_runtime() is None or not Backend.cache_dict:
            return
        main_cache = Backend.cache_dict.get(MAIN_CACHE_NAME)
        if main_cache is None:
            return
        cls.update_kvcache_usage()
        collector = cls.get_instance()
        if collector is None:
            return
        if collector._memory_thread is not None:
            if collector._memory_interval_s == 0 and request_event:
                collector._memory_wake.set()
            return
        if collector._memory_interval_s == 0 and not request_event:
            return
        device = main_cache.device
        if not isinstance(device, torch.device) or device.type != "cuda":
            return
        device_index = device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        # Driver initialization and device queries can block. Keep them off the
        # inference thread; cache metadata is still sampled by its owning worker.
        with cls._lock:
            if (
                cls.get_instance() is not collector
                or collector._memory_thread is not None
            ):
                return
            collector._memory_thread = threading.Thread(
                target=collector._sample_memory,
                args=(device_index,),
                name="chitu-memory-metrics",
                daemon=True,
            )
            collector._memory_thread.start()

    def _sample_memory(self, device_index: int):
        if (
            self.cuda_total_bytes is None
            or self.cuda_used_bytes is None
            or self.torch_allocated_bytes is None
            or self.torch_reserved_bytes is None
        ):
            raise RuntimeError(
                f"GPU memory metrics are not collected for rank={self.rank} instance={self.instance_id}"
            )
        labels = dict(rank=self.rank, dp_id=self.dp_id, instance_id=self.instance_id)
        total_metric = self.cuda_total_bytes.labels(**labels)
        used_metric = self.cuda_used_bytes.labels(**labels)
        allocated_metric = self.torch_allocated_bytes.labels(**labels)
        reserved_metric = self.torch_reserved_bytes.labels(**labels)
        while not self._memory_stop.is_set():
            try:
                # Device usage covers the whole GPU; Torch gauges cover this worker.
                mem_info = get_accelerator_memory_bytes(device_index)
                if mem_info is not None:
                    used_bytes, total_bytes = mem_info
                else:
                    free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
                    used_bytes = total_bytes - free_bytes
                memory_stats = torch.cuda.memory_stats(device_index)
                total_metric.set(total_bytes)
                used_metric.set(used_bytes)
                allocated_metric.set(memory_stats["allocated_bytes.all.current"])
                reserved_metric.set(memory_stats["reserved_bytes.all.current"])
            except Exception as e:
                logger.error(f"update_GPU_usage failed: {e}")
            # In event-driven mode, wait for new work even when the server is idle.
            self._memory_wake.wait(timeout=self._memory_interval_s or None)
            self._memory_wake.clear()

    @classmethod
    def inc_task_eviction(cls):
        """Increment task eviction counter"""
        collector, metric = cls._metric_attr_or_none(
            "chitu_total_task_evictions", "total_task_evictions"
        )
        if collector is None or metric is None:
            return
        try:
            metric.labels(
                rank=collector.rank,
                dp_id=collector.dp_id,
                instance_id=collector.instance_id,
            ).inc()
        except Exception as e:
            logger.error(f"inc_task_eviction failed: {e}")
            pass

    @classmethod
    def _stop_instance_resources(cls):
        cls._shutting_down = True
        with cls._lock:
            instance = cls._instance
            if instance is None:
                cls._shutting_down = False
                return
            try:
                instance._memory_stop.set()
                instance._memory_wake.set()
                if instance._memory_thread:
                    instance._memory_thread.join(timeout=5.0)
                if instance.collector_server:
                    instance.collector_server.shutdown()
                    instance.collector_server.server_close()
                if instance.collector_thread:
                    instance.collector_thread.join(timeout=5.0)
                logger.info(
                    f"[rank {instance.rank}]: Prometheus metrics collector stopped"
                )
            except Exception as e:
                logger.error(f"Error during collector cleanup: {e}")
            finally:
                cls._instance = None
                cls.addrs = None
                cls._shutting_down = False

    @classmethod
    def stop_instance(cls):
        runtime = get_active_metrics_runtime()
        if runtime is not None:
            close_active_metrics_runtime()
            return
        cls._stop_instance_resources()
