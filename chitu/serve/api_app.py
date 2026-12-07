# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""FastAPI application, request models, and HTTP route handlers for Chitu serve."""

import asyncio
import os
import time
import traceback
from contextlib import suppress
from dataclasses import asdict, dataclass
from logging import getLogger
from typing import Annotated, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from chitu.serve import anthropic_api, openai_api, responses_api
from chitu.serve.api_docs import DocField
from chitu.serve.errors import ServiceShuttingDown, service_shutting_down_response
from chitu.serve.model_names import available_model_names

DOC_GENERATION = os.environ.get("CHITU_GENERATING_DOCS") == "1"

if not DOC_GENERATION:
    from chitu.backend import Backend
    from chitu.dp_router import get_request_router, get_token_router
    from chitu.global_vars import (
        get_global_args,
        is_classic_pd_disagg,
        is_independent_multi_inst,
    )
    from chitu.profiler import MemoryRecorder
    from chitu.serve.common import (
        _resolve_activities,
        build_chat_template_kwargs,
        get_priority_from_api_key,
        get_profile_output_root,
        parse_api_key_from_headers,
        queue_mem_dump,
        queue_profile_start,
        queue_profile_stop,
        resolve_profile_output_dir,
        serve_inference_request,
    )
    from chitu.serve.crash import is_dying, set_shutting_down
    from chitu.serve.middleware import RejectOverloadMiddleware
    from chitu.task import TaskPool
    from chitu.tokenizer import pin_assistant_reasoning_content
    from chitu.tool_call import (
        adjust_message_for_tool_calls,
        InvalidToolCallArgumentsError,
    )

logger = getLogger(__name__)

_uvicorn_server: Optional[object] = None
_termination_task: Optional[asyncio.Task] = None

app = FastAPI()

if not DOC_GENERATION:
    app.add_middleware(RejectOverloadMiddleware)


@app.exception_handler(ServiceShuttingDown)
async def handle_service_shutting_down(request, error):
    return service_shutting_down_response()


@dataclass
class ServerStatus:
    initialized: bool

    def __bool__(self):
        return self.initialized


server_status = ServerStatus(initialized=False)


def get_server_status():
    global server_status
    return server_status


def set_server_status(*, initialized: Optional[bool] = None):
    if initialized is not None:
        server_status.initialized = initialized


def set_uvicorn_server(server: object | None):
    global _uvicorn_server
    _uvicorn_server = server


def request_server_shutdown():
    """Stop accepting requests and let the Uvicorn event loop exit."""
    set_server_status(initialized=False)
    if _uvicorn_server is not None:
        _uvicorn_server.should_exit = True


class TokenizeRequest(BaseModel):
    # /tokenize accepts ChatRequest-compatible fields such as tools,
    # tool_choice, chat_template_kwargs, extra_body, and reasoning_effort when
    # messages are tokenized with a chat template.
    model_config = ConfigDict(extra="allow")

    prompt: str | None = DocField(
        None,
        en="Plain text to tokenize. Mutually exclusive with messages.",
        zh="要转换为词元串的纯文本。与 messages 互斥。",
    )
    messages: list[openai_api.Message] | None = DocField(
        None,
        en="Messages to tokenize with the chat template. Mutually exclusive with prompt.",
        zh="使用对话模板转换为词元串的消息。与 prompt 互斥。",
    )
    enable_thinking: bool = DocField(
        True,
        en="Whether to enable thinking mode when applying the chat template.",
        zh="应用对话模板时是否启用 thinking 模式。",
    )

    @model_validator(mode="after")
    def validate_input(self):
        if self.prompt is not None and self.messages is not None:
            raise ValueError("prompt and messages cannot be provided together")
        if self.prompt is None and self.messages is None:
            raise ValueError("Either prompt or messages must be provided")
        if self.messages is not None and len(self.messages) == 0:
            raise ValueError("messages must not be empty")
        return self


class DetokenizeRequest(BaseModel):
    tokens: list[int] = DocField(
        en="Token ID list to convert back to text.",
        zh="要转换回文本的 token ID 列表。",
    )


class ProfileRequest(BaseModel):
    output_dir: str = DocField(
        "trace/chitu",
        en="Output directory. Relative paths are written under CHITU_TORCH_PROFILER_OUTPUT_ROOT.",
        zh="输出目录。相对路径会写入 CHITU_TORCH_PROFILER_OUTPUT_ROOT 下。",
    )
    activities: Optional[list[str]] = DocField(
        None,
        en='Activity types to collect. Values can include "CPU", "GPU", and "MEM".',
        zh='采集类型，可包含 "CPU"、"GPU" 和 "MEM"。',
    )
    start_step: int = DocField(
        0,
        ge=0,
        en="Number of inference steps to skip before collecting data.",
        zh="开始采集前跳过的推理步数。",
    )
    num_steps: int = DocField(
        10,
        ge=1,
        en="Number of inference steps to collect before automatic stop.",
        zh="自动停止前采集的推理步数。",
    )
    with_stack: bool = DocField(
        False,
        en="Whether to record Python stack traces.",
        zh="是否记录 Python 调用栈。",
    )
    profile_by_stage: bool = DocField(
        False,
        en="Whether to collect Prefill and Decode stages separately.",
        zh="是否按 Prefill 和 Decode 阶段分别采集。",
    )
    profile_memory: bool = DocField(
        False,
        en='Whether to add "MEM" to activities for CUDA memory profiling during this profile run.',
        zh='是否在本次 profile 中向 activities 加入 "MEM" 以采集 CUDA 显存信息。',
    )
    memory_max_entries: int = DocField(
        100000,
        ge=1,
        en='Ring-buffer size for "MEM" activity collection.',
        zh='"MEM" 采集模式下的环形缓冲区大小。',
    )
    pd_stage: Optional[str] = DocField(
        None,
        en='Target stage in PD disaggregated serving. Values can be "prefill", "decode", or "all".',
        zh='PD 分离部署中的目标阶段，可为 "prefill"、"decode" 或 "all"。',
    )


_DEFAULT_PD_DECODE_PROFILE_START_STEP = 5


def _resolve_profile_start_step(request: "ProfileRequest") -> int:
    start_step = max(request.start_step, 0)
    if request.pd_stage == "decode":
        return max(start_step, _DEFAULT_PD_DECODE_PROFILE_START_STEP)
    return start_step


async def api_guard(
    authorization: Annotated[Optional[str], Header(alias="Authorization")] = None,
    x_api_key: Annotated[Optional[str], Header(alias="x-api-key")] = None,
) -> int:
    """Validate api key, server status, return priority"""

    if not get_server_status():
        raise HTTPException(503, "Service is not started")

    api_key = parse_api_key_from_headers(authorization, x_api_key)
    priority = get_priority_from_api_key(api_key)
    return priority


@app.exception_handler(Exception)
async def handle_generic_exception(request, e: Exception):
    logger.error("Unhandled internal exception", exc_info=e)
    if not DOC_GENERATION and is_dying():
        # The process is within its graceful crash window;
        # tell the client the service is going away rather than a request fault.
        return JSONResponse(
            status_code=503,
            content={"detail": "service temporarily unavailable"},
        )
    return JSONResponse(
        status_code=500,
        content={"detail": str(e)},
    )


@app.get(
    "/v1/models",
    tags=["OpenAI-Compatible API"],
    summary="Models",
    description="Returns the loaded model name and its configured aliases.",
    openapi_extra={
        "x-doc": {
            "zh-summary": "模型列表",
            "zh-description": "返回当前加载的模型名称及其已配置的有效别名。",
        }
    },
)
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": name,
                "object": "model",
                "created": 0,
                "owned_by": "unknown",
            }
            for name in available_model_names(get_global_args())
        ],
    }


@app.post(
    "/v1/chat/completions",
    tags=["OpenAI-Compatible API"],
    summary="Chat Completions",
    description="Creates a model response for the given chat conversation.",
    openapi_extra={
        "x-doc": {
            "zh-summary": "对话补全",
            "zh-description": "根据给定的对话对话创建模型响应。",
        }
    },
)
async def create_chat_completion(
    http_request: Request,
    request: openai_api.ChatRequest,
    priority=Depends(api_guard),
):
    """openai chat.completions endpoint"""

    return await serve_inference_request(
        http_request,
        request,
        priority,
        prepare_request=openai_api.prepare_chat_completion,
    )


@app.post(
    "/v1/completions",
    tags=["OpenAI-Compatible API"],
    summary="Text Completions",
    description=(
        "Completes the user's raw sequence without treating it as chat, so no "
        "chat template is applied. This is useful for benchmarking with precise "
        "input lengths because chat templates can change the actual input length."
    ),
    openapi_extra={
        "x-doc": {
            "zh-summary": "文本补全",
            "zh-description": (
                "补全用户提供的原始序列，不将其视为对话，因此不会应用对话模板。"
                "这适用于需要精确输入长度的基准测试，因为对话模板可能改变实际输入长度。"
            ),
        }
    },
)
async def create_completion(
    http_request: Request,
    request: openai_api.CompletionsRequest,
    priority=Depends(api_guard),
):
    """openai text completions endpoint (raw prompt, no chat template)"""

    return await serve_inference_request(
        http_request,
        request,
        priority,
        prepare_request=openai_api.prepare_completion,
    )


@app.post(
    "/v1/messages",
    tags=["Anthropic-Compatible API"],
    summary="Messages",
    description="Creates a model response using the Anthropic Messages-compatible API.",
    openapi_extra={
        "x-doc": {
            "zh-summary": "Messages 接口",
            "zh-description": "使用 Anthropic Messages 兼容接口创建模型响应。",
        }
    },
)
async def v1_messages(
    http_request: Request,
    request: anthropic_api.AnthropicMessagesRequest,
    priority=Depends(api_guard),
):
    """anthropic messages endpoint"""
    return await serve_inference_request(
        http_request,
        request,
        priority,
        prepare_request=anthropic_api.prepare_messages,
    )


@app.post(
    "/v1/complete",
    tags=["Anthropic-Compatible API"],
    summary="Completions (Legacy)",
    description="Creates a legacy Anthropic-style text completion response.",
    openapi_extra={
        "x-doc": {
            "zh-summary": "Completions 接口（旧版）",
            "zh-description": "创建旧版 Anthropic 风格的文本补全响应。",
        }
    },
)
async def v1_complete(
    http_request: Request,
    request: anthropic_api.AnthropicCompletionRequest,
    priority=Depends(api_guard),
):
    """anthropic complete endpoint"""
    return await serve_inference_request(
        http_request,
        request,
        priority,
        prepare_request=anthropic_api.prepare_completion,
    )


@app.post(
    "/v1/responses",
    tags=["OpenAI-Compatible API"],
    summary="Responses",
    description=(
        "Minimal subset of the OpenAI Responses API for text generation, "
        "streaming, function calling, and tool-result round-trips."
    ),
    openapi_extra={
        "x-doc": {
            "zh-summary": "Responses 接口",
            "zh-description": (
                "OpenAI Responses API 的最小可用子集，用于文本生成、流式返回、"
                "函数调用和工具结果回传。"
            ),
        }
    },
)
async def v1_responses(
    http_request: Request,
    request: responses_api.ResponsesCreateRequest,
    priority=Depends(api_guard),
):
    """openai responses endpoint"""
    return await serve_inference_request(
        http_request,
        request,
        priority,
        prepare_request=responses_api.prepare_responses,
    )


@app.post(
    "/flush_cache",
    tags=["Lifecycle, Status, and Cache APIs"],
    summary="Flush Cache",
    description="Flushes the prefix cache on the local worker or all routed workers.",
    openapi_extra={
        "x-doc": {
            "zh-summary": "清空缓存",
            "zh-description": "清空本地 worker 或所有路由 worker 的 prefix cache。",
        }
    },
)
async def flush_cache(priority=Depends(api_guard)):
    if _is_router_process():
        router = get_request_router()
        if not hasattr(router, "broadcast_flush_cache"):
            raise HTTPException(
                status_code=501, detail="router does not support flush_cache"
            )
        result = await router.broadcast_flush_cache()
        sent_to = result.get("sent_to", [])
        n_flushed_workers = len(sent_to)
        n_total_workers = n_flushed_workers + len(result.get("errors", []))

        status = "success" if not result.get("errors") else "partial"
        return {
            "status": status,
            "num_flushed_workers": n_flushed_workers,
            "num_total_workers": n_total_workers,
            "workers_flushed": n_flushed_workers,
            "total_http_workers": n_total_workers,
            "detail": result,
        }

    try:
        from chitu.chitu_main import flush_local_prefix_cache

        result = flush_local_prefix_cache()
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {
        "status": "success",
        "workers_flushed": 1,
        "total_http_workers": 1,
        "detail": result,
    }


@app.post(
    "/init",
    tags=["Lifecycle, Status, and Cache APIs"],
    summary="Initialize Service",
    description="Initializes the Chitu service.",
    openapi_extra={
        "x-doc": {
            "zh-summary": "初始化服务",
            "zh-description": "初始化赤兔服务。",
        }
    },
)
async def init_chitu_service():
    if get_server_status():
        return {"message": "Service has been started."}
    args = get_global_args()
    from chitu.chitu_main import chitu_init

    args = chitu_init(args)
    set_server_status(initialized=True)
    return {"message": "Service initial done."}


class TerminateRequest(BaseModel):
    confirm: bool = DocField(
        False,
        en="Must be true to confirm engine termination.",
        zh="必须设置为 true 才会确认终止引擎。",
    )
    drain_timeout_s: Optional[float] = DocField(
        None,
        en="Seconds to wait for in-flight requests to finish. Omit to wait indefinitely; use 0 to terminate them immediately.",
        zh="等待在途请求完成的秒数。省略表示不设限；设置为 0 表示立即终止在途请求。",
    )


async def _terminate_engine_background(drain_timeout_s: Optional[float]) -> None:
    try:
        if _is_router_process():
            router = get_request_router()
            token_router = get_token_router(check_exist=False)
            drained = await router.wait_for_requests_drained(drain_timeout_s)
            if not drained:
                logger.warning(
                    "[terminate_engine] request drain incomplete; proceeding with "
                    "termination"
                )
                await router.terminate_all_inflight("service shutting down")

            if token_router is not None:
                await token_router.begin_termination()

            await router.terminate_instances()
            await router.wait_for_instances_terminated()

            if token_router is not None:
                await token_router.shutdown()
            await router.shutdown()
        else:
            from chitu.backend import Backend, BackendState

            Backend.state = BackendState.Terminating
    except Exception:
        logger.exception("[terminate_engine] background termination failed")
    finally:
        request_server_shutdown()


@app.post(
    "/terminate_engine",
    status_code=202,
    tags=["Lifecycle, Status, and Cache APIs"],
    summary="Terminate Engine",
    description="Starts graceful engine termination in the background and immediately returns HTTP 202.",
    openapi_extra={
        "x-doc": {
            "zh-summary": "终止引擎",
            "zh-description": "在后台启动引擎优雅终止流程，并立即返回 HTTP 202。",
        }
    },
)
async def terminate_engine(request: TerminateRequest):
    global _termination_task

    if not get_server_status():
        return JSONResponse(
            status_code=400,
            content={"message": "Service has not been initialized."},
        )
    if not request.confirm:
        return JSONResponse(
            status_code=400,
            content={
                "message": 'Termination not confirmed. Send {"confirm": true} to proceed.'
            },
        )
    if request.drain_timeout_s is not None and request.drain_timeout_s < 0:
        return JSONResponse(
            status_code=400,
            content={"message": "drain_timeout_s must be non-negative."},
        )
    if _termination_task is not None and not _termination_task.done():
        return JSONResponse(
            status_code=202,
            content={
                "message": "Termination already in progress. Engine is draining in the background."
            },
        )

    logger.info(
        "[terminate_engine] Termination requested, starting background shutdown "
        "(drain_timeout_s=%s)",
        request.drain_timeout_s,
    )
    set_shutting_down()

    _termination_task = asyncio.create_task(
        _terminate_engine_background(request.drain_timeout_s)
    )

    return JSONResponse(
        status_code=202,
        content={
            "message": "Termination started. Engine is draining in the background."
        },
    )


@app.post(
    "/status",
    deprecated=True,
    tags=["Lifecycle, Status, and Cache APIs"],
    summary="Server Status (Deprecated)",
    description="Deprecated. Use GET /server_status instead.",
    openapi_extra={
        "x-doc": {
            "zh-summary": "服务状态（已弃用）",
            "zh-description": "已弃用。请改用 GET /server_status。",
        }
    },
)
async def get_chitu_status():
    logger.warning("/status endpoint is deprecated. Please use /server_status instead.")
    return {"message": f"{get_server_status().initialized}"}


@app.get(
    "/server_status",
    tags=["Lifecycle, Status, and Cache APIs"],
    summary="Server Status",
    description="Returns whether the service is initialized and whether graceful termination is in progress.",
    openapi_extra={
        "x-doc": {
            "zh-summary": "服务状态",
            "zh-description": "返回服务是否已初始化，以及是否正在优雅终止。",
        }
    },
)
async def get_server_status_endpoint():
    from chitu.serve.crash import is_shutting_down

    return {
        **asdict(get_server_status()),
        "shutting_down": is_shutting_down(),
    }


@app.post(
    "/load_status",
    tags=["Lifecycle, Status, and Cache APIs"],
    summary="Load Status",
    description="Returns current queue and load information.",
    openapi_extra={
        "x-doc": {
            "zh-summary": "负载状态",
            "zh-description": "返回当前队列和负载信息。",
        }
    },
)
async def get_chitu_load_status():
    args = get_global_args()
    load_score = sum(task.prefix_tokens_len for task in TaskPool.pool.values())
    handle_reqs = len(TaskPool.pool) + len(TaskPool.pending_queue)
    return {
        "load_score": f"{load_score}",
        "handle_reqs": f"{handle_reqs}",
        "max_batch_size": f"{args.infer.max_batch_size}",
        "max_concurrent_requests": f"{getattr(args.infer, 'max_concurrent_requests', '')}",
    }


@app.post(
    "/ping",
    tags=["Lifecycle, Status, and Cache APIs"],
    summary="Ping",
    description="Checks HTTP connectivity.",
    openapi_extra={
        "x-doc": {
            "zh-summary": "连通性检查",
            "zh-description": "检查 HTTP 连通性。",
        }
    },
)
async def get_chitu_ping():
    return {"message": "Connection succeeded"}


def _is_router_process() -> bool:
    """Detect whether this process is the multi-instance Router."""
    args = get_global_args()
    router_cfg = getattr(getattr(args, "multi_inst", None), "router", None)
    return bool(getattr(router_cfg, "is_router", False))


def _validate_pd_profile_request(request: "ProfileRequest") -> None:
    if request.pd_stage not in (None, "prefill", "decode", "all"):
        raise HTTPException(
            status_code=400,
            detail='pd_stage must be omitted or set to "prefill", "decode", or "all".',
        )


def _build_profile_start_payload(request: "ProfileRequest") -> tuple[dict, str]:
    """Build a {"action": "start", ...} payload identical in shape to what
    queue_profile_start enqueues. Returned together with the resolved
    output_dir for HTTP response feedback.
    """
    output_dir = resolve_profile_output_dir(request.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    activities = _resolve_activities(request.activities, request.profile_memory)
    payload: dict = {
        "action": "start",
        "output_dir": output_dir,
        "pd_stage": request.pd_stage or "prefill",
        "start_step": _resolve_profile_start_step(request),
        "num_steps": max(request.num_steps, 1),
        "with_stack": bool(request.with_stack),
        "profile_by_stage": bool(request.profile_by_stage),
        "activities": activities,
        "memory_max_entries": max(request.memory_max_entries, 1),
    }
    return payload, output_dir


@app.post(
    "/profile/start",
    tags=["Profiling APIs"],
    summary="Start Profiler",
    description="Queues a Torch Profiler start request for the running service.",
    openapi_extra={
        "x-doc": {
            "zh-summary": "启动性能分析",
            "zh-description": "为运行中的服务提交 Torch Profiler 启动请求。",
        }
    },
)
async def start_profile(request: ProfileRequest):
    try:
        if _is_router_process():
            if not is_classic_pd_disagg() and not is_independent_multi_inst():
                raise NotImplementedError(
                    "Mixing prefill_and_decode with prefill/decode roles is not supported"
                )
            _validate_pd_profile_request(request)
            payload, output_dir = _build_profile_start_payload(request)
            payload["profile_by_stage"] = True
            response_start_step = payload["start_step"]
            router = get_request_router()
            broadcast_result = await router.broadcast_profile(payload)
        else:
            response_start_step = request.start_step
            output_dir = queue_profile_start(
                output_dir=request.output_dir,
                activities=request.activities,
                start_step=request.start_step,
                num_steps=request.num_steps,
                with_stack=request.with_stack,
                profile_by_stage=request.profile_by_stage,
                profile_memory=request.profile_memory,
                memory_max_entries=request.memory_max_entries,
            )
            broadcast_result = None
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to queue profiler start request")
        raise HTTPException(status_code=500, detail=f"Failed to start profiler: {e}")

    response = {
        "message": "Profiler start queued",
        "output_dir": output_dir,
        "requested_output_dir": request.output_dir,
        "resolved_output_dir": output_dir,
        "runtime_cwd": os.getcwd(),
        "output_root": get_profile_output_root(),
        "activities": request.activities,
        "start_step": response_start_step,
        "num_steps": request.num_steps,
        "with_stack": request.with_stack,
        "profile_by_stage": request.profile_by_stage,
        "memory_max_entries": request.memory_max_entries,
        "pd_stage": request.pd_stage,
    }
    if broadcast_result is not None:
        response["pd_broadcast"] = broadcast_result
    return response


@app.post(
    "/profile/stop",
    tags=["Profiling APIs"],
    summary="Stop Profiler",
    description="Queues a Torch Profiler stop request for the running service.",
    openapi_extra={
        "x-doc": {
            "zh-summary": "停止性能分析",
            "zh-description": "为运行中的服务提交 Torch Profiler 停止请求。",
        }
    },
)
async def stop_profile():
    try:
        if _is_router_process():
            payload = {"action": "stop"}
            router = get_request_router()
            broadcast_result = await router.broadcast_profile(payload)
        else:
            queue_profile_stop()
            broadcast_result = None
    except Exception as e:
        logger.exception("Failed to queue profiler stop request")
        raise HTTPException(status_code=500, detail=f"Failed to stop profiler: {e}")

    response = {
        "message": "Profiler stop queued",
        "runtime_cwd": os.getcwd(),
    }
    if broadcast_result is not None:
        response["pd_broadcast"] = broadcast_result
    return response


@app.post(
    "/profile/dump_memory",
    tags=["Profiling APIs"],
    summary="Dump Memory Snapshot",
    description=(
        "Queues a CUDA memory snapshot dump request. Memory tracking must be "
        "enabled with CHITU_MEM_TRACK=1 or by including MEM in an active profile."
    ),
    openapi_extra={
        "x-doc": {
            "zh-summary": "导出显存快照",
            "zh-description": (
                "提交 CUDA 显存 snapshot 导出请求。需要通过 CHITU_MEM_TRACK=1 "
                "启用显存跟踪，或在运行中的 profile 中包含 MEM。"
            ),
        }
    },
)
async def dump_memory():
    """Queue a dump_memory command for all ranks."""
    if _is_router_process():
        try:
            payload = {"action": "dump_memory"}
            router = get_request_router()
            broadcast_result = await router.broadcast_profile(payload)
        except Exception as e:
            logger.exception("Failed to broadcast dump_memory")
            raise HTTPException(
                status_code=500, detail=f"Failed to broadcast dump_memory: {e}"
            )
        return {
            "message": "dump_memory command broadcast to PD prefill peers",
            "pd_broadcast": broadcast_result,
        }

    rec = MemoryRecorder.get()
    if not rec.enabled and not rec.recording:
        raise HTTPException(
            status_code=400,
            detail="Memory recording is not active "
            "(set CHITU_MEM_TRACK=1 or start a MEM profile)",
        )

    queue_mem_dump()

    return {
        "message": "dump_memory command queued (rank 0 applies immediately, "
        "others receive via ZMQ during next inference step)",
    }


@app.post(
    "/tokenize",
    tags=["Tokenization APIs"],
    summary="Tokenize",
    description="Converts text or chat messages to token IDs.",
    openapi_extra={
        "x-doc": {
            "zh-summary": "字符串转词元串",
            "zh-description": "将文本或对话消息转换为 token ID。",
        }
    },
)
async def tokenize(request: TokenizeRequest):
    data = request.model_dump()

    if Backend.tokenizer is None:
        raise HTTPException(
            status_code=503, detail="Tokenizer not available on this endpoint"
        )

    if request.messages is not None:
        if Backend.formatter is None:
            raise HTTPException(
                status_code=503, detail="Chat formatter not available on this endpoint"
            )
        tools = []
        tool_choice = "auto"
        enable_thinking = request.enable_thinking  # TokenizeRequest fallback
        reasoning_effort = None
        with suppress(ValidationError):
            chat_request = openai_api.ChatRequest.model_validate(data)
            enable_thinking = chat_request.extra_body.get(
                "enable_thinking",
                chat_request.chat_template_kwargs.get(
                    "enable_thinking", chat_request.enable_thinking
                ),
            )
            reasoning_effort = chat_request.extra_body.get(
                "reasoning_effort",
                chat_request.chat_template_kwargs.get(
                    "reasoning_effort", chat_request.reasoning_effort
                ),
            )
            tools = chat_request.tools
            tool_choice = chat_request.tool_choice
        chat_template_kwargs = build_chat_template_kwargs(
            enable_thinking, reasoning_effort
        )
        if tools and tool_choice != "none":
            chat_template_kwargs["tools"] = tools
        message = [message.model_dump() for message in request.messages]
        try:
            message = adjust_message_for_tool_calls(message)
        except InvalidToolCallArgumentsError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        message = pin_assistant_reasoning_content(message)
        tokens = Backend.formatter.encode_dialog_prompt(
            message,
            chat_template_kwargs=chat_template_kwargs,
        )
        if isinstance(tokens, tuple):
            tokens = tokens[0]
    else:
        tokens = Backend.tokenizer.encode(request.prompt, bos=False, eos=False)

    return {"tokens": tokens}


@app.post(
    "/detokenize",
    tags=["Tokenization APIs"],
    summary="Detokenize",
    description="Converts token IDs back to text.",
    openapi_extra={
        "x-doc": {
            "zh-summary": "词元串转字符串",
            "zh-description": "将 token ID 转换回文本。",
        }
    },
)
async def detokenize(request: DetokenizeRequest):
    if Backend.tokenizer is None:
        raise HTTPException(
            status_code=503, detail="Tokenizer not available on this endpoint"
        )

    prompt = Backend.tokenizer.model.decode(request.tokens, skip_special_tokens=True)

    return {"prompt": prompt}


@app.get("/dp/config")
async def get_dp_config():
    """Get current DP configuration information"""
    try:
        try:
            args = get_global_args()
        except Exception:
            logger.warning(
                "global_args not available, returning default DP config info"
            )
            return {
                "dp_enabled": True,
                "dp_size": 1,
                "mode": "Router",
                "process_type": "Router Process",
                "note": "Router process, global_args not set",
                "config": {
                    "inter_dp_size": 1,
                    "scheduler_addresses": ["tcp://localhost:29610"],
                },
            }

        request_router = get_request_router()
        config = {
            "dp_enabled": args.multi_inst.n_insts > 1,
            "server_status": get_server_status(),
            "mode": "full",
            "scheduler_count": len(getattr(request_router, "scheduler_addresses", [])),
            "load_balance_method": getattr(
                request_router,
                "routing_algorithm",
                "power_of_two_choices",
            ),
            "scheduler_addresses": getattr(request_router, "scheduler_addresses", []),
        }
        return config

    except Exception as e:
        logger.error(f"Failed to get DP config: {e}")
        return {"dp_enabled": True, "error": f"Failed to get config: {str(e)}"}


def _route_policy(request_router):
    """Routing policy of a (non-PD) request router, if it exposes one.

    The instance load lives on the policy (``RequestRouter.policy``, a
    ``LoadBalancer`` / ``PrefixCacheAwarePolicy``), not on the router itself:
    reading ``request_router.load_balancer`` reports "no load" forever, because
    no router has that attribute. ``load_balancer`` is still honoured as a
    fallback for callers that expose the policy under the older name.
    """
    policy = getattr(request_router, "policy", None)
    if policy is None:
        policy = getattr(request_router, "load_balancer", None)
    return policy


def _instance_load_snapshot(scheduler_stats) -> dict:
    """Load of every instance, as the instance itself reported it.

    Instances publish their own ``TaskPool`` counts over the stats channel
    (``running_requests`` / ``waiting_requests``) plus the KV transfers they have
    on the wire (``kv_send_inflight``, see ``chitu.metrics.task_stats``), so this
    is the Router-side view of what the engines are working on. PD
    disaggregation keeps separate Prefill and Decode instance id spaces, hence
    one snapshot per role.
    """
    snapshot = {}
    for instance_id, stats in (scheduler_stats or {}).items():
        snapshot[str(instance_id)] = {
            "running_requests": stats.running_requests,
            "waiting_requests": stats.waiting_requests,
            "kv_send_inflight": getattr(stats, "kv_send_inflight", 0),
            "is_alive": bool(stats.is_alive),
            "last_update_time": stats.last_update_time,
        }
    return snapshot


@app.get("/dp/debug")
async def get_dp_debug_info():
    """Debug endpoint: get DP system detailed status"""

    try:
        try:
            args = get_global_args()
            dp_enabled = args.multi_inst.n_insts > 1
            multi_inst = args.multi_inst
            args_status = "Available"
        except Exception:
            logger.warning("global_args not available, using default status check")
            dp_enabled = True
            multi_inst = {"n_insts": 2}
            args_status = "None (Router process)"

        debug_info = {
            "dp_enabled": dp_enabled,
            "server_status": get_server_status(),
            "dp_config": multi_inst if dp_enabled else None,
            "global_args_status": args_status,
        }

        if dp_enabled and get_server_status():
            try:
                token_router = get_token_router()
                request_router = get_request_router()

                request_router_info = {
                    "total_requests": getattr(request_router, "total_requests", 0),
                    "pending_requests": (
                        len(request_router.pending_requests)
                        if hasattr(request_router, "pending_requests")
                        else 0
                    ),
                }
                if getattr(request_router, "pending_pd_requests", None) is None:
                    policy = _route_policy(request_router)
                    request_router_info["scheduler_stats"] = _instance_load_snapshot(
                        getattr(policy, "scheduler_stats", {})
                    )
                else:
                    # PD disaggregation: a request is bound to one Prefill/Decode
                    # pair, and each role has its own instance id space.
                    request_router_info["pending_pd_requests"] = len(
                        request_router.pending_pd_requests
                    )
                    request_router_info["prefill_instances"] = _instance_load_snapshot(
                        getattr(request_router.prefill_policy, "scheduler_stats", {})
                    )
                    request_router_info["decode_instances"] = _instance_load_snapshot(
                        getattr(request_router.decode_policy, "scheduler_stats", {})
                    )

                debug_info.update(
                    {
                        "token_router": {
                            "active_requests": (
                                len(token_router.active_requests)
                                if hasattr(token_router, "active_requests")
                                else 0
                            ),
                            "total_tokens_received": getattr(
                                token_router, "total_tokens_received", 0
                            ),
                        },
                        "request_router": request_router_info,
                    }
                )
            except Exception as router_error:
                debug_info["router_error"] = str(router_error)

        return debug_info

    except Exception as e:
        return {"error": str(e), "traceback": traceback.format_exc()}


@app.get("/dp/test")
async def test_dp_system():
    """Test DP system connections and basic functionality"""
    try:
        test_result = {
            "timestamp": time.time(),
            "router_status": "unknown",
            "scheduler_status": "unknown",
            "connection_test": "unknown",
        }

        if get_server_status():
            test_result["router_status"] = "running"

            try:
                token_router = get_token_router()
                request_router = get_request_router()

                active_requests = (
                    len(token_router.active_requests)
                    if hasattr(token_router, "active_requests")
                    else 0
                )
                pending_requests = (
                    len(request_router.pending_requests)
                    if hasattr(request_router, "pending_requests")
                    else 0
                )
                scheduler_count = len(
                    getattr(request_router, "scheduler_addresses", [])
                )

                test_result.update(
                    {
                        "router_active_requests": active_requests,
                        "router_pending_requests": pending_requests,
                        "connected_schedulers": scheduler_count,
                        "load_balancer_stats": dict(
                            getattr(
                                _route_policy(request_router), "scheduler_stats", {}
                            )
                        ),
                    }
                )

                if scheduler_count > 0:
                    test_result["connection_test"] = "success"
                    test_result["scheduler_status"] = "connected"
                else:
                    test_result["connection_test"] = "no_schedulers"
                    test_result["scheduler_status"] = "disconnected"

            except Exception as router_error:
                test_result["router_error"] = str(router_error)
                test_result["connection_test"] = "router_error"
        else:
            test_result["router_status"] = "not_started"
            test_result["connection_test"] = "service_not_ready"

        return test_result

    except Exception as e:
        return {
            "error": str(e),
            "traceback": __import__("traceback").format_exc(),
            "connection_test": "error",
        }


@app.get("/dp/status")
async def get_dp_status():
    """Get DP service status"""
    status = {
        "dp_enabled": get_global_args().multi_inst.n_insts > 1,
        "server_status": get_server_status(),
    }
    return status
