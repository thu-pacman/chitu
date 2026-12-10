# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0
from queue import Queue

import pytest
import torch
from chitu.backend import Backend
from chitu.metrics import PrometheusMetricsCollector, metrics_runtime_context
from chitu.metrics.definitions import MetricContext
import re
from unittest.mock import Mock
from omegaconf import OmegaConf
from chitu.global_vars import set_global_args


def set_default_global_args(gpu_memory_refresh_interval_s=1.0):
    set_global_args(
        OmegaConf.create(
            {
                "infer": {"mtp_size": 1},
                "metrics": {
                    "gpu_memory_refresh_interval_s": gpu_memory_refresh_interval_s,
                    "prometheus_scrape_interval": 1,
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )


RANK_LIST = [0, 1, 2, 3, 5, 6, 4, 7]
RANK_DP = [(rank, dp) for dp, rank in enumerate(RANK_LIST)]


class MockGroup:
    def __init__(self, global_rank, rank_in_group):
        self._rank_in_group = rank_in_group
        self.global_rank = global_rank
        self.rank_list = RANK_LIST

    @property
    def is_first_rank(self):
        return True

    @property
    def rank_in_group(self):
        return self._rank_in_group


class Monkcachemanager:
    def __init__(self, num_blocks, num_free_blocks):
        self.num_blocks = num_blocks
        self.num_free_blocks = num_free_blocks
        self.device = "cpu"

    @property
    def num_used_blocks(self):
        return self.num_blocks - self.num_free_blocks


@pytest.mark.parametrize("rank_dp", RANK_DP)
def test_PrometheusMetricsCollector(rank_dp, monkeypatch):
    rank, dp_id = rank_dp
    set_default_global_args()
    monkeypatch.setattr(Backend, "cache_dict", {})
    monkeypatch.setattr(
        "chitu.metrics.prometheus_collector.get_dp_group",
        lambda: MockGroup(rank, dp_id),
    )

    with metrics_runtime_context(
        MetricContext(rank=rank, rank_in_dp=0, dp_rank=dp_id, inst_id=0),
        start_http_server=False,
    ):
        # 测试 get_instance
        collector = PrometheusMetricsCollector.get_instance(is_create=True)
        pattern = r"^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3}):(\d+)$"
        match = re.match(pattern, collector.addr)
        assert match, f"Invalid address: {collector.addr}"
        assert collector.rank == rank
        assert collector.dp_id == dp_id

        # 第一次增加generated_tokens
        PrometheusMetricsCollector.inc_generated_tokens(1)
        samples = collector.total_generated_tokens.collect()[0].samples
        target_sample = None
        for sample in samples:
            if sample.name == "chitu_total_generated_tokens_total":
                target_sample = sample
                break
        assert target_sample is not None, "找不到正确的指标样本"
        assert target_sample.labels["rank"] == str(rank)
        assert target_sample.labels["dp_id"] == str(dp_id)
        assert target_sample.value == 1

        # 第二次增加generated_tokens
        PrometheusMetricsCollector.inc_generated_tokens(3)
        samples = collector.total_generated_tokens.collect()[0].samples
        target_sample = None
        for sample in samples:
            if sample.name == "chitu_total_generated_tokens_total":
                target_sample = sample
                break
        assert target_sample is not None
        assert target_sample.value == 4

        # test inc_prompt_tokens
        # 第一次增加prompt_tokens
        PrometheusMetricsCollector.inc_prompt_tokens(1)
        samples = collector.total_prompt_tokens.collect()[0].samples
        target_sample = None
        for sample in samples:
            if sample.name == "chitu_total_prompt_tokens_total":
                target_sample = sample
                break
        assert target_sample is not None
        assert target_sample.labels["rank"] == str(rank)
        assert target_sample.labels["dp_id"] == str(dp_id)
        assert target_sample.value == 1

        # 第二次增加prompt_tokens
        PrometheusMetricsCollector.inc_prompt_tokens(4)
        samples = collector.total_prompt_tokens.collect()[0].samples
        target_sample = None
        for sample in samples:
            if sample.name == "chitu_total_prompt_tokens_total":
                target_sample = sample
                break
        assert target_sample is not None
        assert target_sample.value == 5

        # test inc_task_eviction
        PrometheusMetricsCollector.inc_task_eviction()
        samples = collector.total_task_evictions.collect()[0].samples
        target_sample = None
        for sample in samples:
            if sample.name == "chitu_total_task_evictions_total":
                target_sample = sample
                break

        assert target_sample.value == 1

        # test update_kvcache_usage
        PrometheusMetricsCollector.update_GPU_usage()
        mock_cache_manager = Monkcachemanager(num_blocks=100, num_free_blocks=50)
        Backend.cache_dict = {"main": mock_cache_manager}
        PrometheusMetricsCollector.update_GPU_usage()
        samples = collector.kv_cache_usage.collect()[0].samples
        assert [sample.value for sample in samples] == [0.5]
        assert collector.used_blocks.collect()[0].samples[0].value == 50
        assert collector.total_blocks.collect()[0].samples[0].value == 100

    assert PrometheusMetricsCollector._instance is None


@pytest.fixture
def collector_endpoint_setup(monkeypatch):
    from chitu.metrics import prometheus_collector as pc

    args = OmegaConf.create(
        {"infer": {"mtp_size": 1}, "boot": {"restart_instance_id": 4}}
    )
    set_global_args(args, need_ensure=False, need_preprocess=False)
    monkeypatch.setattr(Backend, "cache_dict", None)
    monkeypatch.setattr(pc, "get_local_ip", lambda: "10.0.0.4")
    find_endpoint = Mock(return_value=None)
    start_http_server = Mock(
        side_effect=lambda port: (Mock(server_port=port or 19001), Mock())
    )
    monkeypatch.setattr(pc, "find_endpoint", find_endpoint)
    monkeypatch.setattr(pc, "start_http_server", start_http_server)
    return args, find_endpoint, start_http_server


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize(
    "restart_id,inst_id,endpoint,expected_port,expected_bind_port",
    [
        (None, 4, None, 19001, 0),
        (None, 4, ("10.0.0.4", 19002), 19001, 0),
        (4, 4, None, 19001, 0),
        (4, 4, ("10.0.0.4", 19002), 19002, 19002),
        (0, 0, None, 19001, 0),
        (0, 0, ("10.0.0.4", 19002), 19002, 19002),
    ],
)
def test_collector_endpoint_startup(
    collector_endpoint_setup,
    role,
    restart_id,
    inst_id,
    endpoint,
    expected_port,
    expected_bind_port,
):
    args, find_endpoint, start_http_server = collector_endpoint_setup
    args.boot.restart_instance_id = restart_id
    find_endpoint.return_value = endpoint
    with metrics_runtime_context(
        MetricContext(rank=6, rank_in_dp=1, inst_id=inst_id, inst_role=role)
    ):
        collector = PrometheusMetricsCollector.get_instance(is_create=True)
        assert collector.addr == f"10.0.0.4:{expected_port}"
        assert collector.port == expected_port
        start_http_server.assert_called_once_with(expected_bind_port)
        if restart_id is None:
            find_endpoint.assert_not_called()
        else:
            find_endpoint.assert_called_once_with(
                f"instance_{inst_id}_rank_6", "prometheus_collector_port"
            )


@pytest.mark.parametrize("previous_ip", ["10.0.0.5", "10.0.0.4"])
def test_collector_endpoint_reuse_failure(collector_endpoint_setup, previous_ip):
    _, find_endpoint, start_http_server = collector_endpoint_setup
    find_endpoint.return_value = (previous_ip, 19002)
    start_http_server.side_effect = OSError("Address already in use")
    with metrics_runtime_context(
        MetricContext(rank=6, rank_in_dp=1, inst_id=4, inst_role="decode")
    ):
        if previous_ip != "10.0.0.4":
            with pytest.raises(RuntimeError, match="previous IP .* differs"):
                PrometheusMetricsCollector.get_instance(is_create=True)
            start_http_server.assert_not_called()
        else:
            with pytest.raises(OSError, match="Address already in use"):
                PrometheusMetricsCollector.get_instance(is_create=True)
            start_http_server.assert_called_once_with(19002)


@pytest.mark.parametrize("interval", [0.0, 0.05])
def test_background_gpu_memory_sampling(monkeypatch, interval):
    from chitu.metrics import prometheus_collector as pc

    set_default_global_args(gpu_memory_refresh_interval_s=interval)
    monkeypatch.setattr(pc, "get_dp_group", lambda: MockGroup(0, 0))
    cache = Monkcachemanager(num_blocks=100, num_free_blocks=50)
    cache.device = torch.device("cuda:0")
    monkeypatch.setattr(Backend, "cache_dict", {"main": cache})
    monkeypatch.setattr(pc, "get_accelerator_memory_bytes", lambda device: (42, 100))
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda device: {
            "allocated_bytes.all.current": 10,
            "reserved_bytes.all.current": 20,
        },
    )
    with metrics_runtime_context(
        MetricContext(rank=0, rank_in_dp=0, dp_rank=0, inst_id=0),
        start_http_server=False,
    ):
        collector = PrometheusMetricsCollector.get_instance(is_create=True)
        waits = Queue()
        wait = collector._memory_wake.wait

        def record_wait(timeout):
            waits.put(timeout)
            return wait(timeout)

        monkeypatch.setattr(collector._memory_wake, "wait", record_wait)
        collector.update_GPU_usage()
        assert waits.get(timeout=3) == (interval or None)
        assert _gauge_value(collector.cuda_used_bytes, 0, 0, 0) == 42
        if interval == 0:
            collector.update_GPU_usage()
        assert waits.get(timeout=3) == (interval or None)
        thread = collector._memory_thread
    assert not thread.is_alive()


def test_worker_metrics_refresh_on_request_and_during_decode(monkeypatch):
    from chitu.metrics import prometheus_collector as pc

    set_default_global_args(gpu_memory_refresh_interval_s=3600)
    monkeypatch.setattr(pc, "get_dp_group", lambda: MockGroup(0, 0))
    cache = Monkcachemanager(num_blocks=100, num_free_blocks=50)
    monkeypatch.setattr(Backend, "cache_dict", {"main": cache})
    with metrics_runtime_context(
        MetricContext(rank=0, rank_in_dp=0, dp_rank=0, inst_id=0),
        start_http_server=False,
    ):
        collector = PrometheusMetricsCollector.get_instance(is_create=True)
        monkeypatch.setattr(pc.time, "monotonic", lambda: 100.0)
        collector.refresh_worker_metrics(request_event=True)
        cache.num_free_blocks = 80
        collector.refresh_worker_metrics(request_event=False)
        assert _gauge_value(collector.used_blocks, 0, 0, 0) == 50
        monkeypatch.setattr(pc.time, "monotonic", lambda: 101.0)
        collector.refresh_worker_metrics(request_event=False)
        assert _gauge_value(collector.used_blocks, 0, 0, 0) == 20
        cache.num_free_blocks = 100
        collector.refresh_worker_metrics(request_event=True)
        assert _gauge_value(collector.used_blocks, 0, 0, 0) == 0


def _gauge_value(gauge, rank: int, dp_id: int, instance_id: int) -> float:
    for sample in gauge.collect()[0].samples:
        labels = sample.labels
        if (
            labels.get("rank") == str(rank)
            and labels.get("dp_id") == str(dp_id)
            and labels.get("instance_id") == str(instance_id)
        ):
            return sample.value
    raise AssertionError(
        f"no sample for rank={rank} dp_id={dp_id} instance_id={instance_id}"
    )


def test_update_task_counts_is_not_throttled(monkeypatch):
    """Back-to-back request events must both reach the task count gauges."""
    from chitu.metrics import prometheus_collector as pc

    set_default_global_args(gpu_memory_refresh_interval_s=3600)
    monkeypatch.setattr(
        "chitu.metrics.prometheus_collector.get_dp_group",
        lambda: MockGroup(0, 0),
    )
    # A very long interval makes the point sharp: even then, the second event must
    # land. The fix is that task counts do not consult the interval at all.
    counts = iter([(3, 2), (0, 0)])
    monkeypatch.setattr(pc, "count_tasks_for_dp_rank", lambda dp_id: next(counts))

    with metrics_runtime_context(
        MetricContext(rank=0, rank_in_dp=0, dp_rank=0, inst_id=0),
        start_http_server=False,
    ):
        collector = PrometheusMetricsCollector.get_instance(is_create=True)
        PrometheusMetricsCollector.update_task_counts()
        assert _gauge_value(collector.running_requests, 0, 0, 0) == 3
        assert _gauge_value(collector.waiting_requests, 0, 0, 0) == 2

        # No sleep: this call is inside the refresh interval, and it must still win.
        PrometheusMetricsCollector.update_task_counts()
        assert _gauge_value(collector.running_requests, 0, 0, 0) == 0
        assert _gauge_value(collector.waiting_requests, 0, 0, 0) == 0


def test_update_GPU_usage_keeps_kvcache_unthrottled(monkeypatch):
    """Back-to-back request events must both reach the KV cache gauges."""
    set_default_global_args(gpu_memory_refresh_interval_s=3600)
    monkeypatch.setattr(
        "chitu.metrics.prometheus_collector.get_dp_group",
        lambda: MockGroup(0, 0),
    )
    cache = Monkcachemanager(num_blocks=100, num_free_blocks=50)
    monkeypatch.setattr(Backend, "cache_dict", {"main": cache})

    with metrics_runtime_context(
        MetricContext(rank=0, rank_in_dp=0, dp_rank=0, inst_id=0),
        start_http_server=False,
    ):
        collector = PrometheusMetricsCollector.get_instance(is_create=True)
        PrometheusMetricsCollector.update_GPU_usage()
        assert _gauge_value(collector.kv_cache_usage, 0, 0, 0) == 0.5
        assert _gauge_value(collector.used_blocks, 0, 0, 0) == 50

        # Release the last request within the GPU memory sampling interval.
        cache.num_free_blocks = 100
        PrometheusMetricsCollector.update_GPU_usage()
        assert _gauge_value(collector.kv_cache_usage, 0, 0, 0) == 0.0
        assert _gauge_value(collector.used_blocks, 0, 0, 0) == 0
