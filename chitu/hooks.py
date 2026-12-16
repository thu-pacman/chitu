# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0


from typing import Protocol, Optional
import logging
import time

from chitu.finish_reason import FinishReason
from chitu.global_vars import get_global_args
from chitu.log_categories import LogCategory, PD_STAGE_LOG, get_category_logger
from chitu.task import (
    Task,
    TaskType,
    TaskPool,
    PackedTasks,
    PackedTasksBase,
    DPTaskCollector,
    TaskCollector,
)
from chitu.serve.event_loop import get_server_event_loop
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chitu.task import PackedTasksBase
from chitu.distributed.pd_disaggregation.pd_scheduler import get_pd_scheduler_instance
from chitu.distributed.parallel_state import get_dp_group
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chitu.distributed.pd_disaggregation.kv_transfer import (
        KVManagerPrefill,
        KVManagerDecode,
    )

logger = logging.getLogger(__name__)
pd_stage_logger = get_category_logger(LogCategory.PD_STAGE)
pd_trace_logger = get_category_logger(LogCategory.PD_TRACE)


class TokenSink(Protocol):
    """Sink for streaming tokens out of backend.

    Default LocalTokenSink writes into the request object. PD deployments may
    override to push tokens to a distributed token router.
    """

    def emit_batch(
        self,
        task_list: list[Task],
        token_list: list[list[int]],
        logprobs_list: Optional[list[list[float]]] = None,
        token_idxs_list: Optional[list[list[int]]] = None,
    ) -> None:
        pass


class LocalTokenSink:
    def emit_batch(
        self,
        task_list: list[Task],
        token_list: list[list[int]],
        logprobs_list: Optional[list[list[float]]] = None,
        token_idxs_list: Optional[list[list[int]]] = None,
    ) -> None:
        if logprobs_list is None or token_idxs_list is None:
            for task, tokens in zip(task_list, token_list):
                task.req.add_tokens(tokens, notify_server=False)
        else:
            for task, tokens, logprobs, token_idxs in zip(
                task_list, token_list, logprobs_list, token_idxs_list
            ):
                task.req.add_tokens(tokens, logprobs, token_idxs, notify_server=False)
        for task in task_list:
            if task.req is None:
                continue
            if task.user_request_finished():
                # A task that ends here with UNKNOWN means no engine path
                # recorded a reason; the API layer turns that into an error.
                task.req.stop_stream(task.req.finish_reason)

        def notify_all_response_in_batch():
            for task in task_list:
                task.req.notify_server_data_added_from_server_thread()

        if (loop := get_server_event_loop()) is not None:
            # No need to notify if there is no server (e.g. offline inference)
            loop.call_soon_threadsafe(notify_all_response_in_batch)


class KVTransferHook(Protocol):
    """Hook for KV transfer across prefill/decode engines in PD mode.

    Implementations may send KV + first-token metadata after prefill, and/or
    receive KV before decode. Default (NoopKVTransferHook) does nothing.
    """

    def on_prefill_done(self, tasks: PackedTasksBase):
        pass

    def before_decode_step(
        self,
        req_ids: list[str],
    ):
        pass


class NoopKVTransferHook:
    def on_prefill_done(self, tasks: PackedTasksBase):
        return

    def before_decode_step(
        self,
        req_ids: list[str],
    ):
        return


class MooncakeKVTransferHook:
    """KV transfer hook backed by Mooncake KVManager.

    disaggregation_mode:
      - "prefill": send KV after prefill
      - "decode" : receive KV before decode
    """

    def __init__(
        self, kv_manager: "KVManagerPrefill|KVManagerDecode", disaggregation_mode: str
    ):
        self.kv_manager = kv_manager
        self.mode = disaggregation_mode

    def on_prefill_done(self, tasks: PackedTasksBase):
        if self.kv_manager is None:
            return
        if self.mode != "prefill":
            return
        if tasks.num_tasks == 0 and not DPTaskCollector.available():
            return

        generated_result = None
        if isinstance(tasks, PackedTasks) and tasks.generated_result is not None:
            generated_result = tasks.generated_result

        # Send KV cache and first-token metadata to decode side.
        if tasks.num_tasks > 0:
            req_ids_output = tasks.output_task_ids
            request_cached_tokens = {}
            for task in getattr(tasks, "output_tasks", []):
                if task is None or getattr(task, "req", None) is None:
                    continue
                request_cached_tokens[str(task.req.request_id)] = int(
                    task.req.num_hit_tokens
                )
            num_hit_tokens = [
                request_cached_tokens.get(rid, 0) for rid in req_ids_output
            ]
            if logger.isEnabledFor(logging.DEBUG):
                for rid, hit_tokens in zip(req_ids_output, num_hit_tokens):
                    logger.debug(
                        f"[Trace data] ({rid}): prefill_send_num_hit_tokens={hit_tokens}"
                    )
            if generated_result is None:
                # 看到该日志表示：该 rank 只传输 KV Cache（不包含首 token）
                logger.debug(f"[KVHook] sending KV-only for requests: {req_ids_output}")
            else:
                # 看到该日志表示：该 rank 传输 KV Cache + first-token
                logger.debug(
                    f"[KVHook] sending KV+token for requests: {req_ids_output}"
                )

            _kv_send_start = time.monotonic()
            if pd_stage_logger.isEnabledFor(logging.DEBUG):
                for rid in req_ids_output:
                    pd_stage_logger.debug(
                        PD_STAGE_LOG,
                        "prefill.kv_send.start",
                        rid,
                    )

            if pd_trace_logger.isEnabledFor(logging.DEBUG):
                pd_trace_logger.debug(
                    f"[PD_TRACE][prefill.kv_send] req_ids={req_ids_output} batch={len(req_ids_output)} "
                    f"cache_type={get_global_args().infer.cache_type}",
                )

            self.kv_manager.send_kv_cache(
                generated_result=generated_result,
                request_ids=req_ids_output,
                num_hit_tokens=num_hit_tokens,
            )

            # Record KV send duration (covers enqueue; actual RDMA transfer is async)
            _kv_send_dur = time.monotonic() - _kv_send_start
            from chitu.metrics.prometheus_collector import observe_stage_duration

            observe_stage_duration("prefill", "kv_send", _kv_send_dur)

    def before_decode_step(
        self,
        req_ids: list[str],
    ):
        if self.kv_manager is None:
            return
        if self.mode != "decode":
            return
        # Receive KV cache from prefill side and insert into local engine.
        from chitu.backend import Backend  # local import to avoid cycles

        if len(req_ids) == 0:
            return
        # Short-circuit if KV already present for all requests.
        pending: list[str] = []
        for rid in req_ids:
            if self.kv_manager._info(rid, create=False) is not None:
                pending.append(rid)
        if not pending:
            return

        for req_id in pending:
            # The request in this batch already passed the decode scheduler's
            # prealloc->available promotion, which requires is_prefill_done (the
            # Prefill succeeded). A failure here (KV-transfer fault, 10s wait
            # timeout, bytes mismatch) is therefore NOT a request-level
            # prefill-failure — it is an engine fault and must propagate to the
            # compute loop -> crash via the unified protocol.
            first_token, _ = self.kv_manager.recv_kv_cache_and_insert(req_id)

            task = TaskPool.pool.get(req_id)
            if task is None:
                continue
            # A Task shared with the scheduler already accounts for the first
            # token before allocation. Independent worker Tasks still need to
            # update their local token history and generated-token count here.
            if task.num_new_tokens == 0:
                task.update_response_sync([first_token])
            mtp_size = Backend.executor.mtp_size
            if mtp_size > 1:
                # pad next_tokens to (mtp_size,)
                task.next_tokens = [first_token] + [0] * (mtp_size - 1)

        if get_dp_group().group_id == 0:
            from chitu.metrics.prometheus_collector import PrometheusMetricsCollector

            PrometheusMetricsCollector.inc_generated_tokens(len(pending))


class TaskEvictHook(Protocol):
    """Hook for handling task evicting event in Scheduler

    Default hook does nothing
    """

    def get_prefill_task_ids(self) -> list[str]:
        return []

    def check_evict(self, task_id: str) -> bool:
        return True

    def on_evict_done(self, task: Task):
        pass


class NoopTaskEvictHook:
    def get_prefill_task_ids(self) -> list[str]:
        return []

    def check_evict(self, task_id: str) -> bool:
        return TaskPool.pool.get(task_id) is not None

    def on_evict_done(self, task: Task):
        # Restore the task's status to before prefill
        task.task_type = TaskType.Prefill
        task.prefill_chunk_size = None
        task.consumed_req_tokens = 0
        if task.req is not None and task.req.async_stream.input_cached_tokens is None:
            task.req.num_hit_tokens = 0
        task.sched_group_id = None
        task.dp_rank = None

    def on_task_remove(self, task: Task):
        pass


class PDTaskEvictHook:
    def get_prefill_task_ids(self) -> list[str]:
        # TODO: return pd decode preparing tasks
        return []

    def check_evict(self, task_id: str) -> bool:
        if (
            TaskPool.pool.get(task_id) is not None
            and not TaskPool.pool.get(task_id).is_pd_status()
        ):
            return True
        # evict prefilling tasks on decode rank
        pd_scheduler = get_pd_scheduler_instance()
        pd_scheduler.stop_request(task_id, force_stop=True)
        logger.warning(f"Evicted task {task_id} due to insufficient KV cache")
        return False

    def on_evict_done(self, task: Task):
        # Mark stopped so need_remove() returns True and update() drops it
        task.set_stopped()
        TaskCollector.add_update_task_ids([task.task_id])
        if getattr(task, "req", None) is not None and not task.req.finished:
            task.req.set_finish_reason(FinishReason.EVICTED)
            pd_scheduler = get_pd_scheduler_instance()
            if pd_scheduler is None:
                return
            pd_scheduler.kv_manager.remove_request_all_rank(task.req.request_id)

    def on_task_remove(self, task: Task):
        if (
            getattr(task, "req", None) is not None
            and task.req.finish_reason == FinishReason.EVICTED
        ):
            pd_scheduler = get_pd_scheduler_instance()
            if pd_scheduler is None:
                return
            token_manager = pd_scheduler.token_manager
            if token_manager is not None:
                token_manager.token_sender.send_evict(
                    task.req.request_id, task.req.num_hit_tokens
                )
