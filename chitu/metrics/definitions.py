# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""Typed metric metadata used by runtime construction and documentation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class MetricType(str, Enum):
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"


class MetricCategory(str, Enum):
    THROUGHPUT = "Throughput"
    REQUESTS = "Requests"
    KV_CACHE = "KV cache"
    MEMORY = "Memory"
    PD_DISAGGREGATION = "PD disaggregation"
    ERRORS = "Errors and timeouts"


class MetricScope(str, Enum):
    PER_RANK = "per_rank"
    PER_DP_RANK = "per_dp_rank"
    PER_INSTANCE = "per_instance"
    PER_ROLE = "per_role"
    WHOLE_SERVICE = "whole_service"


@dataclass(frozen=True)
class MetricContext:
    rank: int | None = None
    rank_in_dp: int | None = None
    dp_rank: int | None = None
    inst_id: int | None = None
    inst_role: str | None = None
    is_router: bool = False
    is_frontend: bool = False


@dataclass(frozen=True)
class MetricDefinition:
    name: str
    type: MetricType
    help_en: str
    help_zh: str
    labels: tuple[str, ...] = ()
    unit: str | None = None
    category: MetricCategory | str = "Other"
    scope: MetricScope = MetricScope.WHOLE_SERVICE

    buckets: tuple[float, ...] | None = None
    stdout: bool = False
    grafana: bool = False
    notes_en: tuple[str, ...] = ()
    notes_zh: tuple[str, ...] = ()


@dataclass(frozen=True)
class DerivedMetricDefinition:
    name: str
    help_en: str
    help_zh: str
    expression: str
    category: MetricCategory | str
    source_metrics: tuple[str, ...]
    scope: MetricScope = MetricScope.WHOLE_SERVICE

    stdout: bool = False
    grafana: bool = False
    notes_en: tuple[str, ...] = ()
    notes_zh: tuple[str, ...] = ()


REQUEST_LATENCY_BUCKETS = (
    0.01,
    0.025,
    0.05,
    0.1,
    0.15,
    0.2,
    0.3,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
    3.0,
    5.0,
    10.0,
    20.0,
    30.0,
    60.0,
    120.0,
    300.0,
    600.0,
)

KV_TRANSFER_BUCKETS = (
    0.0001,
    0.00025,
    0.0005,
    0.001,
    0.0025,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    120.0,
    300.0,
    600.0,
)

PD_STAGE_BUCKETS = (
    0.001,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    120.0,
    300.0,
)

RAW_METRICS: tuple[MetricDefinition, ...] = (
    MetricDefinition(
        name="chitu_pd_stage_duration_seconds",
        type=MetricType.HISTOGRAM,
        help_en="PD disaggregation per-stage request latency in seconds.",
        help_zh="PD 分离各阶段请求延迟（秒）。",
        labels=("role", "stage"),
        unit="seconds",
        category=MetricCategory.PD_DISAGGREGATION,
        scope=MetricScope.PER_ROLE,
        buckets=PD_STAGE_BUCKETS,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_e2e_request_duration_seconds",
        type=MetricType.HISTOGRAM,
        help_en="Server request latency from HTTP handler entry to successful stream completion.",
        help_zh="从 HTTP 处理入口到请求成功结束的服务端延迟。",
        notes_en=(
            "Measured in the HTTP-facing process, once per successful request. Excludes warmup and client network time.",
        ),
        notes_zh=(
            "在 HTTP 服务进程中，每个成功请求记录一次。排除预热和客户端网络耗时。",
        ),
        unit="seconds",
        category=MetricCategory.REQUESTS,
        scope=MetricScope.WHOLE_SERVICE,
        buckets=REQUEST_LATENCY_BUCKETS,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_time_to_first_token_seconds",
        type=MetricType.HISTOGRAM,
        help_en="Time from HTTP handler entry to the first output token entering the response stream.",
        help_zh="从 HTTP 处理入口到首个输出 token 进入响应流的时间。",
        notes_en=(
            "Includes tokenization and queueing. Text parsing and client network delivery can delay the first visible text. A first token is counted even if the request later fails.",
        ),
        notes_zh=(
            "包含分词和排队。文本解析及网络传输可能推迟客户端看到首段文本的时间。已有首 token 的请求即使随后失败，也记录此值。",
        ),
        unit="seconds",
        category=MetricCategory.REQUESTS,
        scope=MetricScope.WHOLE_SERVICE,
        buckets=REQUEST_LATENCY_BUCKETS,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_time_per_output_token_seconds",
        type=MetricType.HISTOGRAM,
        help_en="Per-request mean output token time: (last output time - first output time) / (output tokens - 1).",
        help_zh="单请求平均输出 token 耗时：（末 token 时间 - 首 token 时间）/（输出 token 数 - 1）。",
        unit="seconds",
        category=MetricCategory.REQUESTS,
        scope=MetricScope.WHOLE_SERVICE,
        buckets=(
            0.001,
            0.0025,
            0.005,
            0.0075,
            0.01,
            0.0125,
            0.015,
            0.0175,
            0.02,
            0.025,
            0.03,
            0.04,
            0.05,
            0.075,
            0.1,
            0.15,
            0.2,
            0.3,
            0.5,
            1.0,
            2.0,
            5.0,
        ),
        notes_en=(
            "One observation per successful request with at least two output tokens. Quantiles are across request means, not individual token intervals. Warmup and worker copies are excluded.",
        ),
        notes_zh=(
            "每个成功且输出至少两个 token 的请求记录一次；分位数针对各请求的平均耗时，不是逐 token 间隔。排除预热和 worker 副本。",
        ),
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_inter_token_latency_seconds",
        type=MetricType.HISTOGRAM,
        help_en="Time between consecutive output tokens entering the HTTP-facing response stream.",
        help_zh="相邻输出 token 进入 HTTP 服务响应流的时间间隔。",
        unit="seconds",
        category=MetricCategory.REQUESTS,
        scope=MetricScope.WHOLE_SERVICE,
        buckets=(
            0,
            0.001,
            0.0025,
            0.005,
            0.01,
            0.015,
            0.02,
            0.025,
            0.03,
            0.04,
            0.05,
            0.075,
            0.1,
            0.15,
            0.2,
            0.3,
            0.5,
            1,
            2,
            5,
            10,
            30,
            60,
        ),
        notes_en=(
            "Excludes the first token. Tokens delivered in one speculative batch share a timestamp: one gap between batches and zero for the other tokens. No division by batch length. Excludes client network time and text-parser buffering after token delivery.",
            "Counts delivered intervals even if a request later fails. For N delivered tokens there are N-1 observations; EOS and length-clipped tokens are excluded. Not a distribution of request-average TPOT.",
        ),
        notes_zh=(
            "不含首 token。投机批次内 token 使用同一时间戳：批次间记一次等待，其余 token 间隔为 0，不按批次长度平摊等待时间。排除客户端网络及 token 交付后的文本解析缓冲。",
            "即使请求随后失败，也保留已交付的间隔。N 个已交付 token 对应 N-1 个观测；排除 EOS 和超出长度限制的 token。此分布不同于单请求平均 TPOT 的分布。",
        ),
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_kv_transfer_duration_seconds",
        type=MetricType.HISTOGRAM,
        help_en="KV cache transfer duration in seconds.",
        help_zh="KV cache 传输耗时（秒）。",
        labels=("instance_id", "rank"),
        unit="seconds",
        category=MetricCategory.PD_DISAGGREGATION,
        scope=MetricScope.PER_RANK,
        buckets=KV_TRANSFER_BUCKETS,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_kv_transfer_wait_seconds",
        type=MetricType.HISTOGRAM,
        help_en="Time from prefill handoff to transfer submission, including worker queueing, buffer preparation and waiting for GPU readiness.",
        help_zh="从 Prefill 交接到开始传输的等待时间，包含线程池排队、缓冲区准备和等待 GPU 就绪。",
        labels=("instance_id", "rank"),
        unit="seconds",
        category=MetricCategory.PD_DISAGGREGATION,
        scope=MetricScope.PER_RANK,
        buckets=KV_TRANSFER_BUCKETS,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_kv_transfer_pending_requests",
        type=MetricType.GAUGE,
        help_en="Prefill requests handed off but not yet submitting KV transfers, per rank.",
        help_zh="Prefill 已交接但尚未开始 KV 传输的请求数，按 rank 统计。",
        labels=("instance_id", "rank"),
        category=MetricCategory.PD_DISAGGREGATION,
        scope=MetricScope.PER_RANK,
        notes_en=(
            "A request can appear on multiple ranks. Do not sum ranks as a count of unique requests. Short waits can fall between scrapes; use the wait histogram to observe them.",
        ),
        notes_zh=(
            "同一请求可出现在多个 rank，不能对 rank 求和作为去重请求数。短等待可能发生在两次抓取之间，可通过等待直方图观察。",
        ),
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_kv_transfer_inflight_requests",
        type=MetricType.GAUGE,
        help_en="Requests whose KV transfer workers have started submission and have not finished, per rank.",
        help_zh="已开始提交 KV 传输、但传输 worker 尚未结束的请求数，按 rank 统计。",
        notes_en=(
            "Includes transfer completion notification. A request can appear on multiple ranks; do not sum ranks as a count of unique requests.",
        ),
        notes_zh=(
            "包含发送传输完成通知的时间。同一请求可出现在多个 rank，不能对 rank 求和作为去重请求数。",
        ),
        labels=("instance_id", "rank"),
        category=MetricCategory.PD_DISAGGREGATION,
        scope=MetricScope.PER_RANK,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_kv_transfer_size_bytes",
        type=MetricType.HISTOGRAM,
        help_en="KV cache transfer size in bytes per request.",
        help_zh="每个请求的 KV cache 传输大小（字节）。",
        labels=("instance_id", "rank"),
        unit="bytes",
        category=MetricCategory.PD_DISAGGREGATION,
        scope=MetricScope.PER_RANK,
        buckets=(1e6, 1e7, 5e7, 1e8, 5e8, 1e9),
    ),
    MetricDefinition(
        name="chitu_pd_queue_size",
        type=MetricType.GAUGE,
        help_en="Current queue size for PD disaggregation stages.",
        help_zh="PD 分离各阶段当前队列长度。",
        labels=("role", "queue_name"),
        category=MetricCategory.PD_DISAGGREGATION,
        scope=MetricScope.PER_ROLE,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_router_pending_requests",
        type=MetricType.GAUGE,
        help_en="Number of pending requests in router.",
        help_zh="Router 中待处理请求数量。",
        category=MetricCategory.REQUESTS,
        scope=MetricScope.WHOLE_SERVICE,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_active_requests",
        type=MetricType.GAUGE,
        help_en="Requests registered with the token router awaiting completion, including streaming and non-streaming requests.",
        help_zh="Token Router 中尚未完成的请求数，包含流式和非流式请求。",
        labels=("role",),
        category=MetricCategory.REQUESTS,
        scope=MetricScope.PER_ROLE,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_kv_transfer_failures_total",
        type=MetricType.COUNTER,
        help_en="Total KV transfer failures.",
        help_zh="KV 传输失败总数。",
        labels=("role", "instance_id", "rank"),
        category=MetricCategory.ERRORS,
        scope=MetricScope.PER_RANK,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_request_timeouts_total",
        type=MetricType.COUNTER,
        help_en="Total request timeouts.",
        help_zh="总超时请求数。",
        labels=("stage",),
        category=MetricCategory.ERRORS,
        scope=MetricScope.WHOLE_SERVICE,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_completed_requests_total",
        type=MetricType.COUNTER,
        help_en="Total completed requests.",
        help_zh="完成请求总数。",
        labels=("role", "instance_id", "rank"),
        category=MetricCategory.REQUESTS,
        scope=MetricScope.PER_RANK,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_kv_cache_usage_ratio",
        type=MetricType.GAUGE,
        help_en="Main KV pool active block ratio (used_blocks / total_blocks). Excludes idle reusable prefixes; not device memory utilization. Paged caches report one pool per DP rank.",
        help_zh="主 KV 池活动 block 比例（used_blocks / total_blocks），不含空闲可复用前缀，不代表显存使用率。分页缓存按 DP 池上报。",
        labels=("rank", "dp_id", "instance_id"),
        unit="ratio",
        category=MetricCategory.KV_CACHE,
        scope=MetricScope.PER_RANK,
        stdout=True,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_used_blocks",
        type=MetricType.GAUGE,
        help_en="Main KV pool blocks held by requests, including PD reservations. Shared blocks are counted once; idle prefix blocks are excluded.",
        help_zh="主 KV 池中请求持有的 block 数，包含 PD 预分配。共享块只计一次，不含空闲前缀块。",
        labels=("rank", "dp_id", "instance_id"),
        category=MetricCategory.KV_CACHE,
        scope=MetricScope.PER_RANK,
        stdout=True,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_prefix_cache_idle_blocks",
        type=MetricType.GAUGE,
        help_en="Main KV pool idle blocks with a published, reusable prefix. Excludes partial, unpublished and duplicate blocks. These blocks can be evicted for new requests.",
        help_zh="主 KV 池中已发布且可复用的空闲前缀 block 数，不含未满块、未发布块和重复副本。新请求可以逐出这些块。",
        labels=("rank", "dp_id", "instance_id"),
        category=MetricCategory.KV_CACHE,
        scope=MetricScope.PER_RANK,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_total_blocks",
        type=MetricType.GAUGE,
        help_en="Main KV pool capacity in blocks. The pool's device memory stays allocated when blocks become idle.",
        help_zh="主 KV 池的 block 总容量。block 变为空闲时，池的显存仍保持分配。",
        labels=("rank", "dp_id", "instance_id"),
        category=MetricCategory.KV_CACHE,
        scope=MetricScope.PER_RANK,
        stdout=True,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_cuda_total_bytes",
        type=MetricType.GAUGE,
        help_en="Accelerator total memory in bytes.",
        help_zh="加速器总显存（字节）。",
        labels=("rank", "dp_id", "instance_id"),
        unit="bytes",
        category=MetricCategory.MEMORY,
        scope=MetricScope.PER_RANK,
        stdout=True,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_cuda_used_bytes",
        type=MetricType.GAUGE,
        help_en="Whole-device used memory in bytes, including all processes and runtime allocations. Divide by chitu_cuda_total_bytes for device memory utilization.",
        help_zh="整张卡已使用的显存（字节），包含所有进程及运行时分配。除以 chitu_cuda_total_bytes 得到显存使用率。",
        labels=("rank", "dp_id", "instance_id"),
        unit="bytes",
        category=MetricCategory.MEMORY,
        scope=MetricScope.PER_RANK,
        stdout=True,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_torch_allocated_bytes",
        type=MetricType.GAUGE,
        help_en="Torch allocated GPU memory in bytes.",
        help_zh="Torch 已分配 GPU 显存（字节）。",
        labels=("rank", "dp_id", "instance_id"),
        unit="bytes",
        category=MetricCategory.MEMORY,
        scope=MetricScope.PER_RANK,
        stdout=True,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_torch_reserved_bytes",
        type=MetricType.GAUGE,
        help_en="Torch reserved GPU memory in bytes, including allocated memory and reserved but unused memory.",
        help_zh="Torch 已预留 GPU 显存（字节），包括已分配显存和已预留未使用显存。",
        labels=("rank", "dp_id", "instance_id"),
        unit="bytes",
        category=MetricCategory.MEMORY,
        scope=MetricScope.PER_RANK,
        stdout=True,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_prealloc_blocks",
        type=MetricType.GAUGE,
        help_en="Number of pre-allocated blocks for PD disaggregation.",
        help_zh="PD 分离预分配 block 数量。",
        labels=("rank", "dp_id", "instance_id"),
        category=MetricCategory.KV_CACHE,
        scope=MetricScope.PER_INSTANCE,
        stdout=True,
    ),
    MetricDefinition(
        name="chitu_total_generated_tokens",
        type=MetricType.COUNTER,
        help_en="Total tokens generated by executor.",
        help_zh="Executor 生成 token 总数。",
        labels=("rank", "dp_id", "instance_id"),
        category=MetricCategory.THROUGHPUT,
        scope=MetricScope.PER_DP_RANK,
        stdout=True,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_total_prompt_tokens",
        type=MetricType.COUNTER,
        help_en="Total prompt tokens processed by executor.",
        help_zh="Executor 处理 prompt token 总数。",
        labels=("rank", "dp_id", "instance_id"),
        category=MetricCategory.THROUGHPUT,
        scope=MetricScope.PER_DP_RANK,
        stdout=True,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_total_hit_tokens",
        type=MetricType.COUNTER,
        help_en="Total prompt tokens hit by prefix caching.",
        help_zh="Prefix cache 命中的 prompt token 总数。",
        labels=("rank", "dp_id", "instance_id"),
        category=MetricCategory.KV_CACHE,
        scope=MetricScope.PER_DP_RANK,
        stdout=True,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_total_task_evictions",
        type=MetricType.COUNTER,
        help_en="Total number of tasks evicted due to insufficient KV cache.",
        help_zh="由于 KV cache 不足而被驱逐的任务总数。",
        labels=("rank", "dp_id", "instance_id"),
        category=MetricCategory.KV_CACHE,
        scope=MetricScope.PER_DP_RANK,
        stdout=True,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_mtp_accepted_draft_tokens",
        type=MetricType.HISTOGRAM,
        help_en="Accepted draft tokens per request per MTP verification round, excluding the target-model bonus or replacement token.",
        help_zh="每个请求每轮 MTP 验证接受的草稿 token 数，不含主模型的 bonus 或纠正 token。",
        labels=("rank", "dp_id", "instance_id", "draft_tokens"),
        category=MetricCategory.THROUGHPUT,
        scope=MetricScope.PER_DP_RANK,
        buckets=tuple(range(17)) + (24, 32, 64),
        notes_en=(
            "One observation per request, not one per batch. draft_tokens is the maximum draft count per round (infer.mtp_size - 1). Excludes Prefill and warmup. Uses verification results before EOS/max_tokens clipping.",
            "Mean(sum/count) excludes bonus. Mean(sum/count) + 1 includes the single target-model bonus or replacement token and estimates theoretical advancement, not delivered output length at request end.",
        ),
        notes_zh=(
            "按请求逐轮记录，不是每个 batch 记录一次。draft_tokens 是每轮最大草稿数（infer.mtp_size - 1）。排除 Prefill 和预热；使用 EOS/max_tokens 截断前的验证结果。",
            "sum/count 为不含 bonus 的均值；再加 1 包含主模型的一个 bonus 或纠正 token，表示理论推进长度，不等于请求结束时实际交付的长度。",
        ),
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_mtp_proposed_tokens",
        type=MetricType.COUNTER,
        help_en="Total proposed MTP draft tokens, excluding Prefill and warmup (mtp_size-1 per request per verification round).",
        help_zh="MTP 草稿提议总数，不含 Prefill 和预热（每个请求每轮验证为 mtp_size-1）。",
        labels=("rank", "dp_id", "instance_id"),
        category=MetricCategory.THROUGHPUT,
        scope=MetricScope.PER_DP_RANK,
        stdout=True,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_mtp_accepted_tokens",
        type=MetricType.COUNTER,
        help_en="Total accepted MTP draft tokens, excluding bonus/replacement tokens, Prefill and warmup. Counted before EOS/length clipping.",
        help_zh="验证接受的 MTP 草稿总数，不含 bonus/纠正 token、Prefill 和预热；在 EOS/长度截断前统计。",
        labels=("rank", "dp_id", "instance_id"),
        category=MetricCategory.THROUGHPUT,
        scope=MetricScope.PER_DP_RANK,
        stdout=True,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_running_requests",
        type=MetricType.GAUGE,
        help_en="Number of currently running requests.",
        help_zh="当前运行中的请求数量。",
        labels=("rank", "dp_id", "instance_id"),
        category=MetricCategory.REQUESTS,
        scope=MetricScope.PER_DP_RANK,
        stdout=True,
        grafana=True,
    ),
    MetricDefinition(
        name="chitu_waiting_requests",
        type=MetricType.GAUGE,
        help_en="Number of currently waiting requests.",
        help_zh="当前等待中的请求数量。",
        labels=("rank", "dp_id", "instance_id"),
        category=MetricCategory.REQUESTS,
        scope=MetricScope.PER_DP_RANK,
        stdout=True,
        grafana=True,
    ),
)

DERIVED_METRICS: tuple[DerivedMetricDefinition, ...] = (
    DerivedMetricDefinition(
        name="chitu_prompt_throughput_tokens_per_second",
        help_en="Prompt token throughput per DP rank.",
        help_zh="每个 DP rank 的 prompt token 吞吐。",
        expression="rate(chitu_total_prompt_tokens_total[interval])",
        category=MetricCategory.THROUGHPUT,
        source_metrics=("chitu_total_prompt_tokens",),
        scope=MetricScope.PER_DP_RANK,
        stdout=True,
        grafana=True,
    ),
    DerivedMetricDefinition(
        name="chitu_generation_throughput_tokens_per_second",
        help_en="Generated token throughput per DP rank.",
        help_zh="每个 DP rank 的生成 token 吞吐。",
        expression="rate(chitu_total_generated_tokens_total[interval])",
        category=MetricCategory.THROUGHPUT,
        source_metrics=("chitu_total_generated_tokens",),
        scope=MetricScope.PER_DP_RANK,
        stdout=True,
        grafana=True,
    ),
    DerivedMetricDefinition(
        name="chitu_task_eviction_rate_per_second",
        help_en="Task eviction rate per DP rank.",
        help_zh="每个 DP rank 的任务驱逐速率。",
        expression="rate(chitu_total_task_evictions_total[interval])",
        category=MetricCategory.KV_CACHE,
        source_metrics=("chitu_total_task_evictions",),
        scope=MetricScope.PER_DP_RANK,
        stdout=True,
        grafana=True,
    ),
    DerivedMetricDefinition(
        name="chitu_prefix_cache_hit_rate",
        help_en="Ratio of prefix-cache hit prompt tokens to total prompt tokens.",
        help_zh="Prefix cache 命中的 prompt token 占总 prompt token 的比例。",
        expression="chitu_total_hit_tokens_total / chitu_total_prompt_tokens_total",
        category=MetricCategory.KV_CACHE,
        source_metrics=("chitu_total_hit_tokens", "chitu_total_prompt_tokens"),
        scope=MetricScope.PER_DP_RANK,
        stdout=True,
        grafana=True,
    ),
    DerivedMetricDefinition(
        name="chitu_mtp_hit_rate",
        help_en="Ratio of accepted MTP tokens to proposed MTP tokens.",
        help_zh="MTP 接受 token 占提议 token 的比例。",
        expression="rate(chitu_mtp_accepted_tokens_total[interval]) / rate(chitu_mtp_proposed_tokens_total[interval])",
        category=MetricCategory.THROUGHPUT,
        source_metrics=("chitu_mtp_accepted_tokens", "chitu_mtp_proposed_tokens"),
        scope=MetricScope.PER_DP_RANK,
        stdout=True,
        grafana=True,
    ),
    DerivedMetricDefinition(
        name="chitu_pd_stage_latency_quantile",
        help_en="PD stage latency quantiles from stage duration histogram buckets.",
        help_zh="基于阶段延迟直方图 bucket 的 PD 阶段延迟分位数。",
        expression="histogram_quantile(q, sum(rate(chitu_pd_stage_duration_seconds_bucket[interval])) by (le, role, stage))",
        category=MetricCategory.PD_DISAGGREGATION,
        source_metrics=("chitu_pd_stage_duration_seconds",),
        scope=MetricScope.PER_ROLE,
        grafana=True,
    ),
    DerivedMetricDefinition(
        name="chitu_ttft_latency_quantile",
        help_en="Time-to-first-token latency quantiles.",
        help_zh="首 token 延迟分位数。",
        expression="histogram_quantile(q, sum(rate(chitu_time_to_first_token_seconds_bucket[interval])) by (le))",
        category=MetricCategory.REQUESTS,
        source_metrics=("chitu_time_to_first_token_seconds",),
        scope=MetricScope.WHOLE_SERVICE,
        grafana=True,
    ),
    DerivedMetricDefinition(
        name="chitu_tpot_latency_quantile",
        help_en="Quantiles of per-request mean output token time.",
        help_zh="单请求平均输出 token 耗时的分位数。",
        expression="histogram_quantile(q, sum(rate(chitu_time_per_output_token_seconds_bucket[interval])) by (le))",
        category=MetricCategory.REQUESTS,
        source_metrics=("chitu_time_per_output_token_seconds",),
        scope=MetricScope.WHOLE_SERVICE,
        grafana=True,
    ),
    DerivedMetricDefinition(
        name="chitu_e2e_request_latency_quantile",
        help_en="End-to-end request latency quantiles.",
        help_zh="端到端请求延迟分位数。",
        expression="histogram_quantile(q, sum(rate(chitu_e2e_request_duration_seconds_bucket[interval])) by (le))",
        category=MetricCategory.REQUESTS,
        source_metrics=("chitu_e2e_request_duration_seconds",),
        scope=MetricScope.WHOLE_SERVICE,
        grafana=True,
    ),
    DerivedMetricDefinition(
        name="chitu_kv_transfer_speed_bytes_per_second",
        help_en="KV transfer speed in bytes per second, derived from transferred bytes and transfer duration.",
        help_zh="KV 传输速度（字节/秒），由传输字节数和传输耗时计算得到。",
        expression="sum(rate(chitu_kv_transfer_size_bytes_sum[interval])) by (instance_id, rank) / sum(rate(chitu_kv_transfer_duration_seconds_sum[interval])) by (instance_id, rank)",
        category=MetricCategory.PD_DISAGGREGATION,
        source_metrics=(
            "chitu_kv_transfer_size_bytes",
            "chitu_kv_transfer_duration_seconds",
        ),
        scope=MetricScope.PER_RANK,
        grafana=True,
    ),
    DerivedMetricDefinition(
        name="chitu_completed_request_rate_per_second",
        help_en="Completed request rate by instance, rank, and role.",
        help_zh="按实例、rank 和角色统计的完成请求速率。",
        expression="rate(chitu_completed_requests_total[interval])",
        category=MetricCategory.REQUESTS,
        source_metrics=("chitu_completed_requests_total",),
        scope=MetricScope.PER_RANK,
        grafana=True,
    ),
    DerivedMetricDefinition(
        name="chitu_kv_transfer_failure_rate_per_second",
        help_en="KV transfer failure rate by instance, rank, and role.",
        help_zh="按实例、rank 和角色统计的 KV 传输失败速率。",
        expression="rate(chitu_kv_transfer_failures_total[interval])",
        category=MetricCategory.ERRORS,
        source_metrics=("chitu_kv_transfer_failures_total",),
        scope=MetricScope.PER_RANK,
        grafana=True,
    ),
    DerivedMetricDefinition(
        name="chitu_request_timeout_rate_per_second",
        help_en="Request timeout rate by stage.",
        help_zh="按阶段统计的请求超时速率。",
        expression="rate(chitu_request_timeouts_total[interval])",
        category=MetricCategory.ERRORS,
        source_metrics=("chitu_request_timeouts_total",),
        scope=MetricScope.WHOLE_SERVICE,
        grafana=True,
    ),
)

_METRIC_BY_NAME = {metric.name: metric for metric in RAW_METRICS}
_DERIVED_METRIC_BY_NAME = {metric.name: metric for metric in DERIVED_METRICS}
_LABEL_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def get_metric_definition(name: str) -> MetricDefinition:
    return _METRIC_BY_NAME[name]


def raw_metrics_by_name() -> dict[str, MetricDefinition]:
    return dict(_METRIC_BY_NAME)


def derived_metrics_by_name() -> dict[str, DerivedMetricDefinition]:
    return dict(_DERIVED_METRIC_BY_NAME)


def raw_metrics_for_scope(scope: MetricScope) -> tuple[MetricDefinition, ...]:
    return tuple(metric for metric in RAW_METRICS if metric.scope == scope)


def should_collect_metric(metric: MetricDefinition, context: MetricContext) -> bool:
    if metric.scope == MetricScope.PER_RANK:
        return context.rank is not None
    if metric.scope == MetricScope.PER_DP_RANK:
        return context.rank_in_dp == 0 and context.dp_rank is not None
    if metric.scope == MetricScope.PER_INSTANCE:
        return context.rank == 0 and context.inst_id is not None
    if metric.scope == MetricScope.PER_ROLE:
        return context.inst_role is not None
    if metric.scope == MetricScope.WHOLE_SERVICE:
        return context.is_router or context.is_frontend
    return False


def raw_metrics_for_context(context: MetricContext) -> tuple[MetricDefinition, ...]:
    return tuple(
        metric for metric in RAW_METRICS if should_collect_metric(metric, context)
    )


def stdout_raw_metrics() -> tuple[MetricDefinition, ...]:
    return tuple(metric for metric in RAW_METRICS if metric.stdout)


def stdout_derived_metrics() -> tuple[DerivedMetricDefinition, ...]:
    return tuple(metric for metric in DERIVED_METRICS if metric.stdout)


def grafana_raw_metrics() -> tuple[MetricDefinition, ...]:
    return tuple(metric for metric in RAW_METRICS if metric.grafana)


def grafana_derived_metrics() -> tuple[DerivedMetricDefinition, ...]:
    return tuple(metric for metric in DERIVED_METRICS if metric.grafana)


def prometheus_query_name(metric: MetricDefinition) -> str:
    if metric.type != MetricType.COUNTER:
        return metric.name
    return metric.name if metric.name.endswith("_total") else f"{metric.name}_total"


def histogram_series_names(metric: MetricDefinition) -> tuple[str, ...]:
    if metric.type != MetricType.HISTOGRAM:
        return ()
    return (f"{metric.name}_bucket", f"{metric.name}_count", f"{metric.name}_sum")


def validate_metric_definitions() -> list[str]:
    errors: list[str] = []
    names = [metric.name for metric in RAW_METRICS]
    if len(names) != len(set(names)):
        errors.append("raw metric names must be unique")
    derived_names = [metric.name for metric in DERIVED_METRICS]
    if len(derived_names) != len(set(derived_names)):
        errors.append("derived metric names must be unique")
    for metric in RAW_METRICS:
        if not metric.name.startswith("chitu_"):
            errors.append(f"{metric.name}: raw metric names must start with chitu_")
        if not metric.help_en or not metric.help_zh:
            errors.append(f"{metric.name}: help_en and help_zh are required")
        for label in metric.labels:
            if not _LABEL_RE.match(label):
                errors.append(f"{metric.name}: invalid label name {label!r}")
        if metric.type == MetricType.HISTOGRAM:
            if not metric.buckets:
                errors.append(f"{metric.name}: histogram metrics require buckets")
            elif tuple(sorted(metric.buckets)) != metric.buckets:
                errors.append(f"{metric.name}: histogram buckets must be sorted")
        elif metric.buckets is not None:
            errors.append(f"{metric.name}: only histograms may define buckets")
        if metric.unit == "bytes" and not metric.name.endswith("_bytes"):
            errors.append(f"{metric.name}: byte metrics should use the _bytes suffix")
        if metric.unit == "seconds" and not metric.name.endswith("_seconds"):
            errors.append(
                f"{metric.name}: second metrics should use the _seconds suffix"
            )
        if metric.unit == "ratio" and not metric.name.endswith("_ratio"):
            errors.append(f"{metric.name}: ratio metrics should use the _ratio suffix")
    if "chitu_kv_transfer_speed_gbps" in _METRIC_BY_NAME:
        errors.append("chitu_kv_transfer_speed_gbps must not be a raw metric")
    if "chitu_kv_transfer_speed_bytes_per_second" in _METRIC_BY_NAME:
        errors.append(
            "chitu_kv_transfer_speed_bytes_per_second must be a derived metric"
        )
    if "chitu_kv_transfer_speed_bytes_per_second" not in _DERIVED_METRIC_BY_NAME:
        errors.append(
            "chitu_kv_transfer_speed_bytes_per_second must be documented as a derived metric"
        )
    for derived_metric in DERIVED_METRICS:
        if not derived_metric.name.startswith("chitu_"):
            errors.append(
                f"{derived_metric.name}: derived metric names should start with chitu_"
            )
        if not derived_metric.help_en or not derived_metric.help_zh:
            errors.append(f"{derived_metric.name}: help_en and help_zh are required")
        for source_metric in derived_metric.source_metrics:
            if source_metric not in _METRIC_BY_NAME:
                errors.append(
                    f"{derived_metric.name}: unknown source metric {source_metric}"
                )
    return errors
