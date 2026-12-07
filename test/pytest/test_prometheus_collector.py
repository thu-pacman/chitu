# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0
import pytest
from chitu.backend import Backend
from chitu.metrics import PrometheusMetricsCollector, metrics_runtime_context
from chitu.metrics.definitions import MetricContext
import re
from unittest.mock import Mock
from omegaconf import OmegaConf
from chitu.global_vars import set_global_args


def set_default_global_args():
    # global_args here is useless, but it must exists
    set_global_args(
        OmegaConf.create(
            {
                "infer": {"mtp_size": 1},
                "metrics": {"gpu_memory_refresh_interval_s": 1.0},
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
        mock_cache_manager = Monkcachemanager(num_blocks=100, num_free_blocks=50)
        Backend.cache_dict = {"main": mock_cache_manager}
        PrometheusMetricsCollector.update_kvcache_usage()
        samples = collector.kv_cache_usage.collect()[0].samples
        target_sample = None
        for sample in samples:
            if sample.name == "chitu_kv_cache_usage_ratio":
                target_sample = sample
                assert target_sample.value == 0.5  # 50/100 = 0.5

            if sample.name == "chitu_used_blocks":
                target_sample = sample
                assert target_sample.value == 50

            if sample.name == "chitu_total_blocks":
                target_sample = sample
                assert target_sample.value == 100

    assert PrometheusMetricsCollector._instance is None


@pytest.fixture
def collector_endpoint_setup(monkeypatch):
    from chitu.metrics import prometheus_collector as pc

    args = OmegaConf.create(
        {"infer": {"mtp_size": 1}, "boot": {"restart_instance_id": 4}}
    )
    monkeypatch.setattr(pc, "get_global_args", lambda: args)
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


def test_gauge_refresh_is_throttled(monkeypatch):
    """A gauge rebuild is allowed once per interval, not once per call.

    The decode loop asks for one on every step that retires a request, and the rebuild
    itself is what the GPU waits for; the answer only has to be as fresh as a scrape.
    """
    from chitu.metrics import prometheus_collector as pc

    # Pin the interval, so the case does not depend on whatever global config a
    # previous test left behind -- with an interval of 0 the first assertion would flip.
    set_global_args(
        OmegaConf.create(
            {
                "infer": {"mtp_size": 1},
                "metrics": {"gpu_memory_refresh_interval_s": 1.0},
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    monkeypatch.setattr(pc, "_gauge_refreshed_at", {})
    assert pc._gauge_refresh_due("gpu_memory") is True
    assert pc._gauge_refresh_due("gpu_memory") is False
    assert pc._gauge_refresh_due("another_gauge") is True  # per gauge, not global
    assert pc._gauge_refresh_due("another_gauge") is False

    pc._gauge_refreshed_at["gpu_memory"] -= pc._gauge_refresh_interval_s()
    assert pc._gauge_refresh_due("gpu_memory") is True
    # Zero disables throttling, allowing every call to rebuild the gauge.
    set_global_args(
        OmegaConf.create(
            {
                "infer": {"mtp_size": 1},
                "metrics": {"gpu_memory_refresh_interval_s": 0.0},
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    assert pc._gauge_refresh_interval_s() == 0.0
    assert pc._gauge_refresh_due("gpu_memory") is True
    assert pc._gauge_refresh_due("gpu_memory") is True
    set_default_global_args()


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
    """Every request event must reach the task count gauges.

    `update_task_counts` is not periodic: callers run it when a request starts or
    ends, and nothing refreshes the gauges in between. If a call is skipped because
    a timer says "too soon", the count stays stale until the next request event --
    and an idle server never produces one, so `Running: N reqs` stays wrong.
    """
    from chitu.metrics import prometheus_collector as pc

    set_default_global_args()
    monkeypatch.setattr(
        "chitu.metrics.prometheus_collector.get_dp_group",
        lambda: MockGroup(0, 0),
    )
    # A very long interval makes the point sharp: even then, the second event must
    # land. The fix is that task counts do not consult the interval at all.
    monkeypatch.setattr(pc, "_gauge_refresh_interval_s", lambda: 3600.0)
    monkeypatch.setattr(pc, "_gauge_refreshed_at", {})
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
    """The GPU refresh interval must not also freeze the KV cache gauges.

    `update_GPU_usage` used to return as soon as the NVML throttle said "not yet",
    which skipped the KV cache gauges too. Only the NVML memory query is expensive
    enough to throttle; the KV counters are plain reads and must follow every
    request event, or the last update before an idle period is lost.
    """
    from chitu.metrics import prometheus_collector as pc

    set_default_global_args()
    monkeypatch.setattr(
        "chitu.metrics.prometheus_collector.get_dp_group",
        lambda: MockGroup(0, 0),
    )
    monkeypatch.setattr(pc, "_gauge_refresh_interval_s", lambda: 3600.0)
    monkeypatch.setattr(pc, "_gauge_refreshed_at", {})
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

        # The NVML gate is closed now (3600 s), but the KV counters changed.
        cache.num_free_blocks = 100
        PrometheusMetricsCollector.update_GPU_usage()
        assert _gauge_value(collector.kv_cache_usage, 0, 0, 0) == 0.0
        assert _gauge_value(collector.used_blocks, 0, 0, 0) == 0
