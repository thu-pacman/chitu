# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""
Common service functions for Chitu serve module.
"""

import asyncio
import os
import queue
from dataclasses import dataclass
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, List, Optional
from logging import getLogger

import torch
import torch.distributed
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from chitu.global_vars import get_global_args
from chitu.finish_reason import FinishReason
from chitu.profiler import MemoryRecorder, ProfileManager
from chitu.task import (
    Task,
    TaskPool,
    UserRequest,
    SerializedPackedTasksPayloadType,
    TaskCollector,
)
from chitu.task_type import TaskType
from chitu.utils import get_chitu_env
from chitu.dp_router import get_request_router, get_token_router
from chitu.serve.crash import report_and_exit
from chitu.serve.errors import ServiceShuttingDown
from chitu.serve.abort import register_client_abort
from chitu.serve.request_id import gen_req_id

logger = getLogger(__name__)


def require_reportable(request: UserRequest) -> FinishReason:
    """Return the reason to report, or raise for reasons a client cannot see.

    A reason whose ``is_error()`` is true raises a ``RuntimeError`` carrying the
    engine's own error message; the interfaces turn that into their error
    response. Other non-reportable reasons are mapped to a protocol value, so
    they only get a log line.
    """
    reason = request.finish_reason
    if reason.is_error():
        logger.error("request %s ended with reason %s", request.request_id, reason)
        raise RuntimeError(
            request.async_stream.error_message
            or (
                "the request ended with an internal engine error"
                if reason is FinishReason.ERROR
                else "the request ended without a recorded finish reason"
            )
        )
    if not reason.is_reportable():
        logger.error(
            "request %s ended with reason %s; reporting the interface's closest value",
            request.request_id,
            reason,
        )
    return reason


# Global variables for serve module
min_batch_size = 1
_profile_manager: Optional[ProfileManager] = None
_profile_cmd_queue: queue.Queue = queue.Queue()
_pending_profile_payload: Optional[dict] = None
_pending_profile_applied = False


def _put_to_profile_queue(payload: dict) -> None:
    _profile_cmd_queue.put(payload)


def set_min_batch_size(value: int):
    global min_batch_size
    min_batch_size = value


def min_batch_size_error(value: int, capacity: Optional[int]) -> Optional[str]:
    """Return why ``value`` cannot gate the queue, or ``None`` when it can.

    ``process_queue`` runs the engine only once ``len(TaskPool.pool)`` reaches
    the threshold, while ``RejectOverloadMiddleware`` stops admitting requests
    at ``capacity`` requests in flight. A threshold above that capacity can
    never be reached, so the request would wait forever and every later request
    would be rejected as overloaded before it could reset the threshold.

    ``capacity`` is the server's ``infer.max_concurrent_requests``. A ``None``
    capacity admits unbounded requests and therefore imposes no upper bound.
    """
    if value < 1:
        return f"min_batch_size ({value}) must be at least 1"
    if capacity is not None and value > capacity:
        return (
            f"min_batch_size ({value}) exceeds the admission capacity "
            f"infer.max_concurrent_requests={capacity}, so the batch can never "
            f"form"
        )
    return None


def get_profile_output_root() -> str:
    output_root = get_chitu_env("CHITU_TORCH_PROFILER_OUTPUT_ROOT", "trace/chitu")
    return os.path.abspath(os.path.normpath(output_root))


def resolve_profile_output_dir(output_dir: str) -> str:
    shared_root = get_profile_output_root()
    requested = os.path.normpath(output_dir)

    if not os.path.isabs(requested):
        runtime_relative_shared_root = os.path.normpath(
            os.path.relpath(shared_root, start=os.getcwd())
        )
        if requested in ("", "."):
            resolved = shared_root
        elif requested == runtime_relative_shared_root or requested.startswith(
            runtime_relative_shared_root + os.sep
        ):
            resolved = os.path.join(os.getcwd(), requested)
        else:
            resolved = os.path.join(shared_root, requested)
    else:
        shared_root_with_sep = shared_root + os.sep
        if requested == shared_root or requested.startswith(shared_root_with_sep):
            resolved = requested
        else:
            resolved = os.path.join(shared_root, os.path.basename(requested))

    return os.path.abspath(os.path.normpath(resolved))


def _resolve_activities(
    activities: Optional[List[str]],
    profile_memory: bool,
) -> List[str]:
    if activities is not None:
        result = list(activities)
    else:
        result = ["CPU", "GPU"]
    if profile_memory and "MEM" not in result:
        result.append("MEM")
    return result


def queue_profile_start(
    output_dir: str = "trace/chitu",
    start_step: int = 0,
    num_steps: int = 10,
    with_stack: bool = False,
    profile_by_stage: bool = False,
    activities: Optional[List[str]] = None,
    profile_memory: bool = False,
    memory_max_entries: int = 100000,
) -> str:
    output_dir = resolve_profile_output_dir(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    resolved_activities = _resolve_activities(activities, profile_memory)

    payload: dict[str, Any] = {
        "action": "start",
        "output_dir": output_dir,
        "start_step": max(start_step, 0),
        "num_steps": max(num_steps, 1),
        "with_stack": bool(with_stack),
        "profile_by_stage": bool(profile_by_stage),
        "activities": resolved_activities,
        "memory_max_entries": max(memory_max_entries, 1),
    }
    _put_to_profile_queue(payload)
    return output_dir


def queue_profile_stop() -> None:
    _put_to_profile_queue({"action": "stop"})


def queue_mem_dump() -> None:
    _put_to_profile_queue({"action": "dump_memory"})


def enqueue_profile_payload(payload: dict) -> None:
    """Enqueue a pre-built profile command payload into the local queue.

    Used by PD scheduler ZMQ handlers to forward commands received from the
    Router into the inference loop's queue. The payload should already be in
    the same shape as what queue_profile_start/queue_profile_stop/queue_mem_dump
    produce (i.e. a dict with an "action" key).

    The actual application happens later in the inference thread via
    process_queue() draining the queue, preserving the
    "torch.profiler runs on the inference thread" invariant.
    """
    _put_to_profile_queue(payload)


# memory profiler
def _dump_memory_snapshot():
    rec = MemoryRecorder.get()
    if not rec.enabled and not rec.recording:
        logger.warning("dump_memory: memory recording not active, skipping")
        return
    path = rec.dump_snapshot(rec.snapshot_dir, tag="api")
    if path:
        logger.warning("dump_memory: snapshot saved -> %s", path)
    else:
        logger.warning("dump_memory: snapshot dump failed")


def _start_local_profiler(
    output_dir: str,
    activities: List[str],
    start_step: int = 0,
    num_steps: int = 10,
    with_stack: bool = False,
    profile_by_stage: bool = False,
    memory_max_entries: int = 100000,
):
    global _profile_manager

    if _profile_manager is not None and _profile_manager.active:
        logger.warning("Restarting an already active profiler.")
        _stop_local_profiler()

    mgr = ProfileManager()
    mgr.configure(
        output_dir=output_dir,
        activities=activities,
        start_step=start_step,
        num_steps=num_steps,
        with_stack=with_stack,
        profile_by_stage=profile_by_stage,
        memory_max_entries=memory_max_entries,
    )
    _profile_manager = mgr


def _stop_local_profiler():
    global _profile_manager
    mgr = _profile_manager
    _profile_manager = None
    if mgr is not None and mgr.active:
        mgr.stop()


def _drain_profile_queue() -> Optional[dict]:
    """Pop all queued payloads and return only the newest one (or None)."""
    drained: Optional[dict] = None
    while True:
        try:
            drained = _profile_cmd_queue.get_nowait()
        except queue.Empty:
            break
    return drained


def _apply_profile_command(payload: dict):
    """Apply a profile command on the local inference thread."""
    action = payload.get("action")
    logger.info("_apply_profile_command action=%s", action)
    if action == "start":
        activities = _resolve_activities(
            payload.get("activities"),
            bool(payload.get("profile_memory", False)),
        )
        _start_local_profiler(
            output_dir=payload["output_dir"],
            activities=activities,
            start_step=int(payload.get("start_step", 0)),
            num_steps=int(payload.get("num_steps", 10)),
            with_stack=bool(payload.get("with_stack", False)),
            profile_by_stage=bool(payload.get("profile_by_stage", False)),
            memory_max_entries=int(payload.get("memory_max_entries", 100000)),
        )
    elif action == "stop":
        _stop_local_profiler()
    elif action == "dump_memory":
        _dump_memory_snapshot()
    else:
        logger.warning("Ignoring unknown profiler action: %s", action)


def _drain_profile_queue_to_pending() -> None:
    global _pending_profile_payload, _pending_profile_applied

    payload = _drain_profile_queue()
    if payload is not None:
        _pending_profile_payload = payload
        _pending_profile_applied = False


def has_pending_profile_payload() -> bool:
    return _pending_profile_payload is not None


def get_pending_profile_payload() -> Optional[dict]:
    return _pending_profile_payload


def clear_pending_profile_payload() -> None:
    global _pending_profile_payload, _pending_profile_applied

    _pending_profile_payload = None
    _pending_profile_applied = False


def apply_pending_profile_command(
    clear_after_apply: bool, defer_stop: bool = False
) -> None:
    """Apply the newest queued profile command once on the inference thread."""
    global _pending_profile_payload, _pending_profile_applied

    _drain_profile_queue_to_pending()
    if _pending_profile_payload is None or _pending_profile_applied:
        return

    if defer_stop and _pending_profile_payload.get("action") == "stop":
        # Forward stop to worker ranks before rank0 performs profiler stop/export.
        return

    _apply_profile_command(_pending_profile_payload)
    _pending_profile_applied = True
    if clear_after_apply:
        _pending_profile_payload = None
        _pending_profile_applied = False


def receive_profile_payload(payload: dict) -> None:
    global _pending_profile_payload, _pending_profile_applied

    if _pending_profile_payload != payload:
        _pending_profile_payload = payload
        _pending_profile_applied = False
    apply_pending_profile_command(clear_after_apply=False)


def apply_profile_command(payload: dict) -> None:
    _apply_profile_command(payload)


def step_profiler(task_type: Optional[TaskType] = None):
    global _profile_manager

    mgr = _profile_manager
    if mgr is None or not mgr.active:
        return

    stage: Optional[str] = None
    if task_type == TaskType.Prefill:
        stage = "Prefill"
    elif task_type == TaskType.Decode:
        stage = "Decode"

    mgr.step(stage)

    if mgr.completed:
        _profile_manager = None


def _task_type_to_profile_stage(task_type: Optional[TaskType]) -> Optional[str]:
    if task_type == TaskType.Prefill:
        return "Prefill"
    if task_type == TaskType.Decode:
        return "Decode"
    return None


def begin_profiler_step(
    task_type: Optional[TaskType] = None, num_tasks: int = 0
) -> bool:
    global _profile_manager

    mgr = _profile_manager
    if mgr is None or not mgr.active:
        return False

    started = mgr.begin_step(_task_type_to_profile_stage(task_type), num_tasks)
    if mgr.completed:
        _profile_manager = None
    return started


def end_profiler_step(task_type: Optional[TaskType] = None, num_tasks: int = 0) -> None:
    global _profile_manager

    mgr = _profile_manager
    if mgr is None or not mgr.active:
        return

    mgr.end_step(_task_type_to_profile_stage(task_type), num_tasks)
    if mgr.completed:
        _profile_manager = None


async def process_queue():
    """Process the task queue - common function used by both normal and DP modes"""
    from chitu.backend import Backend, BackendState
    from chitu.chitu_main import (
        chitu_run,
        chitu_is_terminated,
        chitu_terminate,
    )

    rank = torch.distributed.get_rank()
    global min_batch_size
    while True:
        if chitu_is_terminated():
            break
        if rank == 0:
            can_forward_profile_payload = any(
                getattr(dispatcher, "supports_profile_payload", False)
                for dispatcher in Backend.executor.task_dispatchers
            )
            apply_pending_profile_command(
                clear_after_apply=not can_forward_profile_payload,
                defer_stop=can_forward_profile_payload,
            )
            if Backend.state == BackendState.Terminating and TaskPool.all_finished():
                chitu_terminate()
            if Backend.state == BackendState.Terminating and len(TaskPool.pool) > 0:
                from chitu.distributed.pd_disaggregation.pd_scheduler import (
                    get_pd_scheduler_instance,
                )

                pd_scheduler = get_pd_scheduler_instance()
                if pd_scheduler is not None:
                    for task_id in list(TaskPool.id_list):
                        pd_scheduler.stop_request(task_id, force_stop=True, timeout=0.0)

        has_profile_command = rank == 0 and (
            not _profile_cmd_queue.empty() or has_pending_profile_payload()
        )
        TaskPool.add_all_queued()
        if (
            rank != 0
            or Backend.state == BackendState.Terminating
            or (len(TaskPool.pool) >= min_batch_size)
            or (len(TaskPool.pool) == 0 and not TaskPool.all_finished())
            or has_profile_command
        ):
            min_batch_size = 1
            status = chitu_run()
            if status == SerializedPackedTasksPayloadType.NoneType:
                await asyncio.sleep(0.01)
        elif TaskCollector.has_batch_results():
            TaskCollector.process_last_batch_results()
        else:
            await asyncio.sleep(0.01)


def start_worker():
    """Start worker for processing queue in a new event loop"""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(process_queue())
    except Exception:
        logger.exception("compute worker fatal error, entering crash protocol")
        report_and_exit("compute worker loop crashed")
    finally:
        loop.close()


def get_priority_from_api_key(api_key: str) -> int:
    args = get_global_args()
    for item in args.serve.api_keys:
        if item.key == api_key:
            return item.priority
    if args.serve.validate_api_key == True:
        raise HTTPException(status_code=503, detail="Unauthorized api key")
    return 1


def parse_api_key_from_headers(
    authorization: Optional[str], x_api_key: Optional[str] = None
) -> str:
    if x_api_key:
        return x_api_key

    if not authorization:
        return ""

    value = authorization.strip()
    if not value:
        return ""

    scheme, sep, token = value.partition(" ")

    if sep:
        if scheme.lower() != "bearer":
            return ""
        return token.strip()

    # Handle legacy case where the token is provided without a scheme
    if value.lower().startswith("bearer"):
        legacy_token = value[6:].strip()  # len("Bearer") == 6
        return legacy_token

    return ""


def build_chat_template_kwargs(
    enable_thinking: bool,
    reasoning_effort: Optional[str] = None,
) -> dict[str, Any]:
    chat_template_kwargs = {}
    model_name = get_global_args().models.name
    if (
        "DeepSeek-V3.1" in model_name
        or "DeepSeek-V3.2" in model_name
        or "Kimi-K2" in model_name
        or "Kimi-K3" in model_name
    ):
        # These models' chat templates use `thinking` instead of `enable_thinking`.
        chat_template_kwargs["thinking"] = enable_thinking
    else:
        chat_template_kwargs["enable_thinking"] = enable_thinking
    if reasoning_effort is not None:
        chat_template_kwargs["reasoning_effort"] = reasoning_effort
    return chat_template_kwargs


async def submit_request(req: UserRequest):
    from chitu.metrics.registry import get_active_metrics_runtime

    req.collect_latency_metrics = get_active_metrics_runtime() is not None
    if get_global_args().multi_inst.n_insts > 1:
        logger.debug(f"[HTTP] Using DP mode for request: {req.request_id}")
        token_router = get_token_router()
        request_router = get_request_router()
        if not await request_router.add_request(req):
            raise ServiceShuttingDown()
        await token_router.register_request(req)
    else:
        from chitu.testing.exception import test_inject_exception_request_build_failure

        test_inject_exception_request_build_failure()
        task = Task(
            req.request_id,
            req,
            stop_with_eos=req.stop_with_eos,
            priority=req.priority,
        )
        TaskPool.enqueue(task)


@dataclass(frozen=True)
class PreparedRequest:
    """An engine request and the protocol callbacks that consume its output.

    user_request is submitted to the engine. After submission, the HTTP
    handler calls exactly one callback. Both take no arguments: stream_events
    returns an async iterator of encoded SSE frames, and collect_response_body
    asynchronously returns the complete response body as a dictionary.
    """

    user_request: UserRequest
    stream_events: Callable[[], AsyncIterator[str]]
    collect_response_body: Callable[[], Awaitable[dict[str, Any]]]


async def serve_inference_request(
    http_request: Request,
    request: Any,
    priority: int,
    prepare_request: Callable[
        [Any, int, str], Awaitable[JSONResponse | PreparedRequest]
    ],
) -> JSONResponse | StreamingResponse:
    """Serve an inference request as JSON or SSE.

    Each route passes the `prepare_request` callback implemented by its API
    protocol module for that endpoint. It takes the parsed request, priority,
    and server-generated engine request ID, and returns a protocol-specific
    validation error or a PreparedRequest to submit. `http_request` supplies the
    connection for disconnect detection. `request.stream` selects SSE.
    """
    request_id = gen_req_id()
    # Log both IDs so an AIPing request can be matched to its Chitu request.
    client_request_id = http_request.headers.get("x-request-id", "").strip()
    if client_request_id:
        logger.info(
            "Received inference request: request_id=%s X-Request-ID=%r",
            request_id,
            client_request_id,
        )
    result = await prepare_request(request, priority, request_id)

    if isinstance(result, JSONResponse):
        return result

    await submit_request(result.user_request)

    register_client_abort(http_request, result.user_request.request_id)

    if request.stream:
        return StreamingResponse(result.stream_events(), media_type="text/event-stream")
    return JSONResponse(await result.collect_response_body())
