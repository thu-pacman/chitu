# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""
KV cache manager for PD disaggregation.

Decode allocates destination blocks, sends block ID lists (DecodeAllocated)
to Prefill.  Prefill builds a StaticTransferPlan at init time, then per
request generates addresses via cartesian product + sorts/merges, executes
RDMA transfers, and signals RankTransferDone.
"""

from enum import Enum
from typing import Optional
import logging

import torch
from chitu.backend import Backend
from chitu.global_vars import (
    get_global_args,
    get_multi_inst_ids_by_role,
    set_cuda_device,
)
from chitu.boot.tcp_ip import get_local_ip
from chitu.distributed.parallel_state import (
    get_pcp_group,
    get_dp_group,
    get_pp_group,
    get_tp_group,
    get_world_group,
)
from chitu.distributed.infiniband import detect_ib_devices
from chitu.log_categories import LogCategory, get_category_logger
from chitu.distributed.coordinator import set_value, get_value
from chitu.kv_cache.kv_cache import PagedKVCache
from chitu.kv_cache.manager_names import NON_TRANSFERABLE_CACHE_NAMES
from .cache_info import CacheInfo, RankCacheInfos, InstanceCacheInfos
from .cache_info import (
    collect_rank_cache_infos,
    exchange_instance_cache_infos,
)
from .mooncake.transfer_engine import MooncakeTransferEngine
from .task_info import TaskInfo
from .protocol import ProtocolSerializer

logger = logging.getLogger(__name__)
pd_trace_logger = get_category_logger(LogCategory.PD_TRACE)


class DisaggregationMode(Enum):
    """PD disaggregation mode"""

    NULL = "null"
    PREFILL = "prefill"
    DECODE = "decode"


class KVManagerBase:
    """
    Chitu KV Cache Manager for PD disaggregation
    Manages KV cache transfer between Prefill and Decode instances
    """

    def __init__(
        self,
        disaggregation_mode: DisaggregationMode,
    ):
        self.disaggregation_mode = disaggregation_mode
        self.is_decode = disaggregation_mode == DisaggregationMode.DECODE

        # instance_id identifies each Prefill/Decode instance (Bootstrap engine_rank).
        args = get_global_args()
        self.instance_id = int(args.multi_inst.inst_id)
        self.is_restart_instance = args.boot.restart_instance_id is not None

        # Unified per-request transfer state.
        self._task_infos: dict[str, TaskInfo] = {}
        self._peer_cache_generations: dict[int, int] = {}

        # Both roles read their stall-retire grace straight from this config
        # object. `kv_transfer.transfer_timeout` is how long the RDMA engine may
        # spend on one transfer, and a transfer past that point is already dead
        # by the engine's own reckoning, so waiting longer would only hold
        # blocks.
        #
        # Nothing narrows the value afterwards: `_info(create=True)` copies it
        # into TaskInfo at creation time on both roles, and the Prefill subclass
        # only checks (`assert`) that the configured value is below its Decode
        # wait timeout.
        self._kv_cfg = args.multi_inst.pd_disaggregation.kv_transfer
        # How long the release of a request's KV blocks is postponed after its
        # teardown trigger. Both roles need it: Prefill postpones while its KV
        # send is still in flight, Decode postpones while PrefillDone has not
        # arrived. An RDMA write cannot be cancelled, so a release that runs
        # right at the trigger can free memory the wire is still writing or
        # reading. The same value applies to both roles, so it lives here rather
        # than in one subclass. This is `transfer_grace_timeout`, a different key
        # from `transfer_timeout`: the former is the extra wait after the
        # teardown trigger, the latter is the transfer budget itself.
        self._release_defer_s = float(self._kv_cfg.transfer_grace_timeout or 60.0)

        # transfer engine
        ib_device = detect_ib_devices()
        self.transfer_engine = MooncakeTransferEngine(
            hostname=get_local_ip(),
            ib_device=ib_device,
        )
        self.session_id = self.transfer_engine.get_session_id()

        self._prefill_inst_ids = get_multi_inst_ids_by_role("prefill")
        """ prefill scheduler id -> instance id """

        self._decode_inst_ids = get_multi_inst_ids_by_role("decode")
        """ decode scheduler id -> instance id """

        self.rank = get_world_group().global_rank
        self.dp_rank = get_dp_group().rank_in_group
        self.tp_rank = get_tp_group().rank_in_group
        self.pp_rank = get_pp_group().rank_in_group
        self.cp_rank = get_pcp_group().rank_in_group
        self.world_size = get_world_group().group_size
        self.dp_way_size = get_world_group().group_size // get_dp_group().group_size

    def register_cache(self):
        """Register all KV cache tensors with Mooncake for RDMA.

        Collects per-rank cache info, exchanges it with remote instances
        via the coordinator, then RDMA-registers all tensors once.
        Subclasses may override or extend (e.g. Prefill builds a
        ``StaticTransferPlan`` after exchange).
        """
        session_id = self.transfer_engine.get_session_id()
        per_rank = collect_rank_cache_infos(session_id)
        remote_inst_ids = (
            self._prefill_inst_ids if self.is_decode else self._decode_inst_ids
        )
        local_all, self.remote_cache_dists = exchange_instance_cache_infos(
            per_rank,
            rank=self.rank,
            instance_id=self.instance_id,
            remote_inst_ids=remote_inst_ids,
            allow_override=self.is_restart_instance,
        )
        self._local_cache_dists = per_rank
        self._register_rdma_buffers()

    def refresh_remote_cache_dist(self, inst_id: int, generation: int) -> bool:
        """Refresh one peer's cache geometry after that instance restarts."""
        if self._peer_cache_generations.get(inst_id) == generation:
            return False
        raw = get_value(f"inst{inst_id}:all_rank_cache_dists")
        remote = ProtocolSerializer.unpack(raw, InstanceCacheInfos)
        self.remote_cache_dists[inst_id] = remote
        self._peer_cache_generations[inst_id] = generation
        logger.info("refreshed KV cache metadata from instance %s", inst_id)
        return True

    def _register_rdma_buffers(self) -> None:
        """RDMA-register every KV cache tensor once."""
        if torch.cuda.is_available():
            set_cuda_device()

        for name, cache in Backend.cache_dict.items():
            if name in NON_TRANSFERABLE_CACHE_NAMES:
                continue
            if not isinstance(cache, PagedKVCache) or cache.paged_kv_cache is None:
                continue
            for _, tensor, _ in cache.iter_transfer_tensors():
                ptr = tensor.data_ptr()
                nbytes = tensor.numel() * tensor.element_size()
                self.transfer_engine.register(ptr, nbytes)

    def _info(self, req_id: str, create=False) -> TaskInfo:
        """Get or create the TaskInfo for *request*."""
        info = self._task_infos.get(req_id)
        if info is None and create:
            info = TaskInfo(
                req_id=req_id,
                transfer_grace_s=float(self._kv_cfg.transfer_timeout),
            )
            self._task_infos[req_id] = info
        return info

    def _remove_info(self, req_id: str):
        self._task_infos.pop(req_id, None)

    def _trace(
        self,
        event: str,
        req_id: Optional[str] = None,
        **fields,
    ) -> None:
        """Per-request trace logging for PP + PD debugging.

        Enable it by setting ``chitu.categories.pd_trace`` to DEBUG in
        ``logging.loggers``, or by setting ``logging.level=DEBUG`` to enable
        DEBUG output for every ``chitu`` logger. The record keeps its normal
        DEBUG level.
        """
        if not pd_trace_logger.isEnabledFor(logging.DEBUG):
            return

        role = (
            "prefill"
            if self.disaggregation_mode == DisaggregationMode.PREFILL
            else "decode"
        )

        fields = {k: v for k, v in fields.items() if v is not None}

        fields[req_id] = req_id

        fields.setdefault("req_id", req_id)

        items = dict(
            role=role,
            event=event,
            req_id=req_id,
            pp=self.pp_rank,
            tp=self.tp_rank,
            cp=self.cp_rank,
            inst=self.instance_id,
        )

        for k, v in fields.items():
            if v is None:
                continue
            if isinstance(v, (list, tuple)) and len(v) > 16:
                v = f"[len={len(v)}]"
            items[k] = v

        parts = ["[PD_TRACE]"] + [f"{k}={v}" for k, v in items.items()]
        pd_trace_logger.debug(" ".join(parts), stacklevel=2)

    def remove_request(self, request_id: str):
        self._remove_info(request_id)

    def remove_request_all_rank(self, request_id: str):
        self.remove_request(request_id)
