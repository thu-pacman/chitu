# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""KV cache managers.

Most managers here are scheduler-side allocators for ``KVCacheBase`` instances.
``MMPagedKVCacheManager`` is instance-local: it is owned by ``MMPagedKVCache``
and manages multimodal embedding pages without entering the scheduler.
"""

from dataclasses import dataclass
from typing import Iterable, Optional, TYPE_CHECKING
from logging import getLogger
from collections import deque, OrderedDict
import time

from chitu.global_vars import get_global_args, is_independent_multi_inst
from chitu.kv_cache.manager_names import MAIN_CACHE_NAME, MTP_CACHE_NAME
from chitu.task_type import TaskType
from chitu.utils import ceil_div, max_alloc_seq_len
from chitu.kv_cache.prefix_caching import (
    TokenBlock,
    BlockIdentityChainBuilder,
    BlockRuntime,
)
from collections import defaultdict

if TYPE_CHECKING:
    from chitu.task import Task

logger = getLogger(__name__)


class KVCacheManagerBase:
    """Base class for KV cache managers — the scheduler-side counterpart of KVCacheBase.

    While ``KVCacheBase`` owns the GPU tensor storage, ``KVCacheManagerBase``
    owns the allocation metadata: which blocks are assigned to which task,
    which blocks are free, and (with prefix caching) which blocks are shared.
    The scheduler uses the manager for admission control and to populate the
    block metadata that the executor later consumes in ``prepare_cache_*``.
    """

    defer_batch_publish = False
    _deferred_prefix_publish: dict[str, int]

    def publish_deferred_prefix(self, task: "Task") -> None:
        length = self._deferred_prefix_publish.pop(task.task_id, None)
        if length is not None:
            self.publish_prefix_cache_blocks(task, length)

    def publish_prefix_cache_blocks(self, *args, **kwargs) -> None:
        pass


class PagedKVCacheManager(KVCacheManagerBase):
    """Block allocator for paged KV caches with optional prefix caching.

    Maintains:
    - ``task_to_cache_ids``: maps each task to its allocated block IDs. With
      DCP, an ID reserves one physical page on every rank.
    - Free block pool (reclaimed when tasks finish or blocks are evicted).
    - Optional prefix-cache metadata: tracks block hashes and reference counts
      to enable block sharing across requests with shared prefixes.
    """

    def __init__(
        self,
        num_blocks: int,
        *,
        num_hot_req,
        max_seq_len,
        dp_rank: int,
        mtp_size: int = 1,
        enable_prefix_caching=False,
        block_size: int = 512,  # must be a multiple of 256 for FlashAttention
        manager_name: str = MAIN_CACHE_NAME,
        dcp_size: int = 1,
    ):
        self.dcp_size = int(dcp_size)
        if self.dcp_size < 1:
            raise ValueError("dcp_size must be positive")
        self.block_size = int(block_size)
        # 单个请求可能写入 kv cache 的最大长度：decode 最后一步可能比 max_seq_len 多出推测段
        self.max_blocks_per_req = ceil_div(
            max_alloc_seq_len(max_seq_len), self.block_size * self.dcp_size
        )

        # Page-table capacity, not the physical block pool size (see PagedKVCache).
        self.max_num_blocks = self.max_blocks_per_req * num_hot_req

        if enable_prefix_caching:
            self.allocatable_max_num_blocks = 1 << 60
        else:
            self.allocatable_max_num_blocks = self.max_num_blocks

        self.num_blocks = num_blocks
        self.num_hot_req = num_hot_req
        self.dp_rank = dp_rank
        self.manager_name = manager_name

        self.task_to_cache_ids: defaultdict[str, set[int]] = defaultdict(
            set
        )  # {task_id: {block_idx,...}}
        self.task_to_token_blocks: dict[str, list[TokenBlock]] = defaultdict(list)
        self.mtp_size = mtp_size
        self.free_cache_ids: deque[int] = deque(
            range(self.num_blocks)
        )  # list of cache_idx, 保存所有未分配给TokenBlock的cache索引

        # 保存活跃度大于0的运行时块状态, 数据含义: {cache_idx: BlockRuntime}
        # 元素生命周期: TokenBlock在prepare_metadata_before_prefill/decode中，初次分配cache_idx或active_cnt从0变为1时，进入，
        #             在finalize_metadata_all_decode中active_cnt为0时移除
        self.active_blocks: dict[int, BlockRuntime] = {}

        # 保存活跃度为0，但分配了cache_idx的运行时块状态, 数据含义: {cache_idx: BlockRuntime}
        # 元素生命周期: 在调用finalize_metadata_all_decode时，若元素的active_cnt为0，则被放入self.cached_idle_blocks链表最右边
        #             在调用get_free_cache_idx时，若self.free_cache_ids为空，self.cached_idle_blocks链表最左边元素被最先移除
        self.cached_idle_blocks: OrderedDict[int, BlockRuntime] = OrderedDict()

        # prefix_caching related
        self.enable_prefix_caching: bool = enable_prefix_caching
        self.identity_builder = BlockIdentityChainBuilder.acquire(
            self.manager_name,
            self.block_size * self.dcp_size,
        )
        # 保存块身份到运行时状态的映射, 数据含义: {blk_hash: BlockRuntime}
        self.identity_runtime_pool: dict[str, BlockRuntime] = {}

        # prefix cache aware routing policy related
        # 保存cache_idx到blk_hash的映射
        self.cache_idx_to_hash: dict[int, str] = {}
        # Incremental evicted block hashes, consumed by scheduler stats reporter.
        self.evicted_blk_hashes: deque[str] = deque()

        # Delay visibility until the prefill batch is closed, or until
        # the first decode step for pages arriving via PD transfer.
        self._deferred_prefix_publish = {}

        # 请求的 KV 传输还在途时不能释放它的块：RDMA 还在读写这些内存，提前释放后
        # 下一个请求会覆盖它们。所以第一次尝试释放时记下时刻，延后期内先不释放
        # （见 finalize_metadata_all_decode）。数据含义: {task_id: 第一次尝试释放的时刻}。
        # 元素生命周期: 第一次尝试释放时写入，释放成功、或传输已经不在途时删除，
        # 所以字典里只留得住"正在推迟"的请求。
        self._release_defer_since: dict[str, float] = {}

    def has_active_blocks(self):
        if len(self.active_blocks) > 0:
            return True
        assert (
            not self.task_to_cache_ids
        ), f"something wrong here, task_to_cache_ids should be empty, found: {self.task_to_cache_ids}"
        return False

    def clear_prefix_cache(self):
        """Drop idle prefix-cache metadata"""
        assert (
            not self.has_active_blocks()
        ), f"cache_manager is busy, can't clear prefix cache metadata."
        self.free_cache_ids = deque(range(self.num_blocks))

        self.active_blocks.clear()
        self.cached_idle_blocks.clear()
        self.evicted_blk_hashes.clear()
        self.task_to_cache_ids.clear()
        self.task_to_token_blocks.clear()
        self.identity_runtime_pool.clear()
        self.cache_idx_to_hash.clear()
        self._deferred_prefix_publish.clear()
        self._release_defer_since.clear()
        self.identity_builder.hashed_block_pool.clear()
        self.identity_builder.tid_to_identities.clear()

    def get_allocatable_max_num_blocks(self) -> int:
        return int(getattr(self, "allocatable_max_num_blocks", self.max_num_blocks))

    def num_token_mapped_blocks_for_seq_len(self, seq_len: int) -> int:
        """``seq_len`` 个 token 所占的、与 token 位置存在映射的块数。

        如：
        PagedKVCacheManager: group_index = p // (block_size * dcp_size),
            owner = (p // block_size) % dcp_size, offset = p % block_size
        D-V4 sliding: block_id = 0, block_offset = p % block_size
        singleton 的 ckpt 块: p // C, block_offset = 0
        """
        return ceil_div(int(seq_len), self.block_size * self.dcp_size)

    def num_fixed_blocks_per_req(self) -> int:
        """每个请求固定预留的块数：与 token 长度无关。"""
        return 0

    def num_blocks_for_seq_len(self, seq_len: int) -> int:
        """请求在 ``seq_len`` 长度下的总占用：固定预留 + token位置映射块。"""
        if int(seq_len) <= 0:
            return 0
        return (
            self.num_fixed_blocks_per_req()
            + self.num_token_mapped_blocks_for_seq_len(seq_len)
        )

    def _num_owned_token_mapped_blocks(self, task: "Task") -> int:
        """任务当前实际持有的、与 token 位置存在映射的块数。"""
        return len(self.task_to_cache_ids.get(task.task_id, set()))

    def _num_owned_fixed_blocks(self, task: "Task") -> int:
        """任务当前实际持有的固定预留块数。"""
        return 0

    def num_owned_blocks(self, task: "Task") -> int:
        """任务当前实际持有的总块数。"""
        return self._num_owned_token_mapped_blocks(task) + self._num_owned_fixed_blocks(
            task
        )

    def _prefill_blocks(self, task: "Task", cached_len: int) -> int:
        # A private ring cannot inherit pages when another manager hits.
        if not self.enable_prefix_caching:
            return self._num_owned_token_mapped_blocks(task)
        return self.num_token_mapped_blocks_for_seq_len(cached_len)

    def num_blocks_to_reserve(
        self, task: "Task", *, cached_len: int, target_len: int
    ) -> int:
        """从 ``cached_len`` 推进到 ``target_len``，还需从可用容量里新拿的块数。

        = 推进后的总占用 - (已落袋的固定预留 + 该长度的位置映射块）

        * 固定预留：只有已落袋才计入（未落袋时它还没进``num_active_blocks``）；
        * 位置映射块: 按``cached_len`` 推导而非按实际持有（命中缓存、尚未拿到块的请求
          也要算进来，这些块同时被 ``num_cached_idle_blocks`` 从可用容量里扣掉）。
          否则固定部分会在相减时抵消，请求还没拿到它的固定块就被判定为容量充足。
        """
        accounted = self._num_owned_fixed_blocks(task) + self._prefill_blocks(
            task, cached_len
        )
        return self.num_blocks_for_seq_len(target_len) - accounted

    def _make_task_identities(
        self,
        task: "Task",
        *,
        required_identity_blocks: Optional[int] = None,
    ):
        """Build logical KV block identities for a task.

        The default manager derives identities from ``task.prefix_tokens``. Some
        logical managers, such as DeepSeek-V4 sliding/compressed caches, may need
        placeholder identities even when the task token list is shorter than the
        number of metadata blocks being prepared; those managers honor
        ``required_identity_blocks`` in their override.
        """
        # Equal placeholder token IDs can represent unrelated images. Keep a
        # visual request private when its media identity is not shareable.
        identities = self.identity_builder.make_identity_chain(
            task,
            canonical_prefix_hashes=(
                self.enable_prefix_caching
                and getattr(task, "prefix_cache_shareable", True)
            ),
        )
        if (
            required_identity_blocks is not None
            and len(identities) < required_identity_blocks
        ):
            # Prefill reserves an MTP-draft lookahead page beyond the prompt;
            # pad the tail with placeholder identities (no canonical hash yet).
            placeholder = self.identity_builder.placeholder_identity()
            identities = identities + [
                placeholder for _ in range(required_identity_blocks - len(identities))
            ]
        return identities

    @property
    def num_active_blocks(self):
        return len(self.active_blocks)

    def realloc(self, num_blocks):
        requested_num_blocks = int(num_blocks)
        allocatable_cap = self.get_allocatable_max_num_blocks()

        logger.info(
            f"Requested realloc to {requested_num_blocks} KV blocks. "
            f"max_num_blocks={self.max_num_blocks}, "
            f"allocatable_max_num_blocks={allocatable_cap}, "
            f"infer.max_batch_size={get_global_args().infer.max_batch_size}, "
            f"infer.max_seq_len={get_global_args().infer.max_seq_len}, "
            f"prefix_caching={self.enable_prefix_caching}"
        )

        if requested_num_blocks < 0:
            raise ValueError(f"num_blocks must be >= 0, got {requested_num_blocks}")

        self.num_blocks = min(requested_num_blocks, allocatable_cap)

        logger.info(
            f"Reallocating KV cache manager to {self.num_blocks} blocks, "
            f"each of size {self.block_size}"
        )

        self.free_cache_ids = deque(range(self.num_blocks))
        self.active_blocks.clear()
        self.cached_idle_blocks.clear()

        # after warmup, clear status
        self.task_to_cache_ids.clear()
        self.task_to_token_blocks.clear()
        self.identity_runtime_pool.clear()
        self.cache_idx_to_hash.clear()

    def _num_computed_blocks(self, task: "Task") -> int:
        """Prefill only: fully-written block count (excludes a partial last block).

        Decode callers should use ``len(task_to_cache_ids[...])`` directly; that
        count may include a non-full trailing block and must not go through here.
        """
        n = len(self.task_to_cache_ids.get(task.task_id, set()))
        return min(n, task.cached_seq_len // (self.block_size * self.dcp_size))

    def num_cached_blocks(self, task: "Task") -> int:
        """Number of contiguous cached blocks hit from prompt start."""
        if not self.enable_prefix_caching or task.task_type == TaskType.Decode:
            return len(self.task_to_cache_ids.get(task.task_id, set()))
        if not getattr(task, "prefix_cache_shareable", True):
            # The block identity omits some multimodal input, so sharing these
            # blocks across requests could reuse KV computed for another image.
            return self._num_computed_blocks(task)

        # Prefill: start binary search from fully-computed blocks only.
        left = self._num_computed_blocks(task)

        # 二分查找第一个cache_idx为None的block序号（LRU逐出策略确保cached blocks连续）
        num_needed_blocks = self.num_token_mapped_blocks_for_seq_len(
            task.prefix_tokens_len
        )
        task_identities = self._make_task_identities(
            task, required_identity_blocks=num_needed_blocks
        )
        right = min(num_needed_blocks, len(task_identities))
        while left < right:
            mid = (left + right) // 2
            if task_identities[mid].blk_hash not in self.identity_runtime_pool:
                right = mid
            else:
                left = mid + 1
        return left

    def num_cached_idle_blocks(
        self, task: "Task", *, max_cached_token_len: Optional[int] = None
    ) -> int:
        """Number of idle cached blocks inside the contiguous cached prefix."""
        if not self.enable_prefix_caching:
            return 0
        if max_cached_token_len is None:
            max_cached_token_len = task.prefix_tokens_len
        if max_cached_token_len <= 0:
            return 0

        if task.task_type == TaskType.Decode:
            num_computed_blocks = len(self.task_to_cache_ids.get(task.task_id, set()))
        else:
            num_computed_blocks = self._num_computed_blocks(task)
        num_cached_blocks = min(
            self.num_token_mapped_blocks_for_seq_len(max_cached_token_len),
            self.num_cached_blocks(task),
        )

        if num_computed_blocks >= num_cached_blocks:
            return 0

        # 二分查找第一个idle block序号（同一任务前缀中的active/idle块连续）
        task_identities = self._make_task_identities(
            task, required_identity_blocks=num_cached_blocks
        )

        left = num_computed_blocks
        right = num_cached_blocks
        while left < right:
            mid = (left + right) // 2
            blk_hash = task_identities[mid].blk_hash
            if (
                blk_hash in self.identity_runtime_pool
                and self.identity_runtime_pool[blk_hash].cache_idx
                in self.cached_idle_blocks
            ):
                right = mid
            else:
                left = mid + 1
        return num_cached_blocks - left

    def upload_to_identity_runtime_pool(self, block: TokenBlock) -> None:
        """将TokenBlock中的[identity,runtime]信息不覆盖的同步到self.identity_runtime_pool"""
        blk_hash = block.blk_hash
        if (
            self.enable_prefix_caching
            and blk_hash is not None
            and len(block.tokens) == block.blk_size
            and blk_hash not in self.identity_runtime_pool
            and block.cache_idx is not None
        ):
            # 不覆盖同步[identity,runtime]到self.identity_runtime_pool
            self.identity_runtime_pool[blk_hash] = block.runtime
            self.cache_idx_to_hash[block.cache_idx] = blk_hash

    def get_free_cache_idx(self):
        if self.free_cache_ids:
            return self.free_cache_ids.popleft()
        if not self.cached_idle_blocks:
            raise Exception(
                f"No more free KVCache blocks: KVCache has total {self.num_blocks} blocks, {len(self.active_blocks)} blocks has been used."
            )
        cache_idx, runtime_evicted = self.cached_idle_blocks.popitem(last=False)
        runtime_evicted.cache_idx = None
        blk_hash = self.cache_idx_to_hash.pop(cache_idx, None)
        self.identity_runtime_pool.pop(blk_hash, None)
        self.identity_builder.forget_hash(blk_hash)
        multi_inst = get_global_args().multi_inst
        role = multi_inst.role
        # Update evicted_blk_hashes for routers to sync shadow cache in cache-aware routing policy.
        # Independent multi-inst uses a shared policy namespace; classic PD has separate
        # prefill/decode policy instances, so both roles must report their own evictions.
        if (
            blk_hash is not None
            and multi_inst.n_insts > 1
            and (is_independent_multi_inst() or role in ("prefill", "decode"))
        ):
            # Only record where a consumer pops: enhanced-scheduler stats loop
            # (independent multi-inst) or PD get_pd_stats.
            self.evicted_blk_hashes.append(blk_hash)
        if (
            blk_hash is not None
            and self.identity_runtime_pool.get(blk_hash) is runtime_evicted
        ):
            self.identity_runtime_pool.pop(blk_hash, None)
        return cache_idx

    def pop_evicted_blk_hashes(self, max_items: int = 512) -> list[str]:
        # Bounded pop to avoid oversized stats payload.
        if max_items <= 0 or not self.evicted_blk_hashes:
            return []
        out = []
        while self.evicted_blk_hashes and len(out) < max_items:
            out.append(self.evicted_blk_hashes.popleft())
        return out

    def prepare_metadata_before_prefill(
        self, task: "Task", *, eager_prefix_cache_insert: bool = True
    ) -> list[int]:
        """Prepare cache-manager metadata for one prefill step.

        Preconditions (set by the scheduler before calling):
            - ``task.consumed_req_tokens`` is the scheduler watermark for how many
              prefix tokens are already covered by prefix hits and/or prior Prefill
              steps (after any full-prompt clamp).

        Returns:
            New cache indices allocated or reactivated for this step.
        """
        new_cache_ids: list[int] = []
        task_num_cached_blocks = self._prefill_blocks(task, task.consumed_req_tokens)
        target_seq_len = task.alloc_seq_len
        num_target_blocks = self.num_token_mapped_blocks_for_seq_len(target_seq_len)
        num_identity_blocks = max(task_num_cached_blocks, num_target_blocks)
        task_identities = self._make_task_identities(
            task, required_identity_blocks=num_identity_blocks
        )
        assert num_identity_blocks <= len(task_identities), (
            f"{num_identity_blocks} vs {len(task_identities)}, "
            f"task_id={task.task_id}"
        )

        owned_ids = self.task_to_cache_ids[task.task_id]
        # An empty deferred allocation has no block list to retire.
        token_blocks = (
            self.task_to_token_blocks[task.task_id] if num_identity_blocks else []
        )
        if self.enable_prefix_caching:
            # 被prefix caching击中block不占chunk prefill size的容量，也不增加额外的kv cache block需求
            for idx in range(len(owned_ids), task_num_cached_blocks):
                identity = task_identities[idx]
                assert (
                    identity.blk_hash in self.identity_runtime_pool
                ), f"identity should be in cache_manager.identity_runtime_pool in scheduler's view"

                # 从identity_runtime_pool获取runtime，并更新runtime信息
                runtime = self.identity_runtime_pool[identity.blk_hash]
                cache_idx = runtime.cache_idx
                runtime.active_cnt += 1
                assert cache_idx is not None and runtime.active_cnt > 0
                self.cached_idle_blocks.pop(cache_idx, None)
                self.active_blocks[cache_idx] = runtime

                # 更新任务状态
                new_cache_ids.append(cache_idx)
                owned_ids.add(cache_idx)
                token_blocks.append(TokenBlock(identity, runtime))

        assert len(owned_ids) == task_num_cached_blocks, (
            f"task_id={task.task_id} manager={getattr(self,'manager_name',type(self).__name__)} "
            f"block_size={self.block_size} type={task.task_type} consumed={task.consumed_req_tokens} "
            f"prefix_len={task.prefix_tokens_len} target_seq_len={target_seq_len} "
            f"n_owned={len(owned_ids)} "
            f"n_cached={task_num_cached_blocks} n_target={num_target_blocks}"
        )

        for idx in range(len(owned_ids), num_target_blocks):
            identity = task_identities[idx]
            cache_idx = self.get_free_cache_idx()
            assert cache_idx not in owned_ids, f"{cache_idx} is already in {owned_ids}"
            new_cache_ids.append(cache_idx)
            block = TokenBlock(identity, runtime=BlockRuntime(cache_idx, active_cnt=1))
            self.active_blocks[cache_idx] = block.runtime
            owned_ids.add(cache_idx)
            token_blocks.append(block)

        if eager_prefix_cache_insert and not self.defer_batch_publish:
            self.publish_prefix_cache_blocks(task, target_seq_len)
        else:
            self._deferred_prefix_publish[task.task_id] = min(
                target_seq_len, task.prefix_tokens_len
            )
        return new_cache_ids

    def publish_prefix_cache_blocks(self, task: "Task", target_seq_len: int) -> None:
        if not getattr(task, "prefix_cache_shareable", True):
            return
        for idx, block in enumerate(self.task_to_token_blocks[task.task_id]):
            if (idx + 1) * self.block_size * self.dcp_size <= target_seq_len:
                self.upload_to_identity_runtime_pool(block)

    def prepare_metadata_before_decode(self, task: "Task") -> list[int]:
        """prepare and update metadata before the task begin a decode step"""
        # PD分离Decode-Only：任务被调度进入首个decode step时，其KV传输与reorder
        # (在同一step稍后的before_decode_step->recv_kv_cache_and_insert中执行)
        # 即将在本step完成，且其它请求最早只能在下一个step的调度阶段
        # (_do_pd_scheduler)观察到这些block，故在此发布prefix block可复用是安全的。
        self.publish_deferred_prefix(task)

        new_cache_ids: list[int] = []

        target_seq_len = task.alloc_seq_len
        num_target_blocks = self.num_token_mapped_blocks_for_seq_len(target_seq_len)

        token_blocks = self.task_to_token_blocks.get(task.task_id, [])
        assert len(token_blocks) == len(
            self.task_to_cache_ids[task.task_id]
        ), f"{len(token_blocks)} vs {len(self.task_to_cache_ids[task.task_id])}"

        # Prefix-caching 满块 identity / 与池同步在任务结束时于 finalize_metadata_all_decode 统一做，
        # 避免 decode 过程中把与其它请求可能碰撞的 blk_hash 过早挂进全局 pool
        for idx in range(
            len(self.task_to_cache_ids[task.task_id]), num_target_blocks, 1
        ):
            cache_idx = self.get_free_cache_idx()
            new_cache_ids.append(cache_idx)
            # New generated TokenBlock in next decode step
            block = TokenBlock(
                identity=self.identity_builder.make_identity(
                    [], canonical_prefix_hashes=False
                ),  # 仅占位，在任务结束时再维护identity_runtime_pool
                runtime=BlockRuntime(cache_idx, active_cnt=1),
            )
            self.active_blocks[block.cache_idx] = block.runtime
            self.task_to_cache_ids[task.task_id].add(cache_idx)
            self.task_to_token_blocks[task.task_id].append(block)
        return new_cache_ids

    def _read_release_defer_s(self) -> float:
        """KV 传输在途时，释放最多能推迟多少秒。

        这个数字由 KV manager 从 `transfer_grace_timeout` 读出来（见
        KVManagerBase.__init__），P 和 D 用同一个值；cache manager 再算一遍就变成
        两份真相了。不跑 PD 时 Backend.kv_manager 是 None，这里返回 0，也就是照
        常释放。
        """
        # 局部 import：chitu.backend 在模块加载期会反向 import 本模块，把这一行
        # 提到模块顶部就成环了。
        from chitu.backend import Backend

        kv_manager = getattr(Backend, "kv_manager", None)
        return float(getattr(kv_manager, "_release_defer_s", 0.0) or 0.0)

    def _should_postpone_release(self, task_id: str) -> bool:
        """这次释放要不要先缓一缓：KV 还在 RDMA 上，且还没过延后期。

        "KV 还在不在 RDMA 上"问的是 kv_manager，因为只有它同时看得到 P 侧的
        在途标记和 D 侧的 PrefillDone 到没到；cache manager 只管延后时钟。
        判据只用进程内已有状态，不引入跨进程查询。
        """
        defer_s = self._read_release_defer_s()
        if defer_s <= 0.0:
            return False
        # 局部 import：chitu.backend 在模块加载期会反向 import 本模块，把这一行
        # 提到模块顶部就成环了。
        from chitu.backend import Backend

        kv_manager = getattr(Backend, "kv_manager", None)
        if kv_manager is None:
            # 不跑 PD 时没有 KV 传输，照常释放。
            return False
        still_on_the_wire = kv_manager.should_postpone_release(task_id)
        # 只留"还该延后"的请求的时刻。别的请求的传输早就结束了的话，这一刻起照常
        # 释放；顺手清掉它们的时钟，字典就不会越攒越大。
        for req_id in list(self._release_defer_since):
            if req_id == task_id:
                continue
            if not kv_manager.should_postpone_release(req_id):
                self._release_defer_since.pop(req_id, None)
        if not still_on_the_wire:
            self._release_defer_since.pop(task_id, None)
            return False
        now = time.monotonic()
        since = self._release_defer_since.get(task_id)
        if since is None:
            # 第一次尝试：这次也不释放，只把时钟立起来，让调用方下一轮再来。
            self._release_defer_since[task_id] = now
        elif now - since >= defer_s:
            # 延后期过了就照常释放——传输要么其实已经停了，要么在途记录本身就是
            # 陈的，再等下去只会一直占着块。
            return False
        # 下面只用这一轮已经拿到的 `still_on_the_wire`，不再回头去问
        # kv_manager：传输 worker 线程随时会清掉在途标记，出口处再查一次会把
        # "正常完成"读成"没有在途传输"，然后断言炸掉整个实例。
        # 时钟只在第一次推迟时写一次，之后不再重置，所以它到 now 的跨度就是"已经
        # 推迟了多久"。超过窗口的请求走上面的 return False，走不到这里。
        started_at = self._release_defer_since[task_id]
        assert (
            now - started_at <= defer_s + 1e-6
        ), f"{task_id} postponed for {now - started_at:.3f}s, defer={defer_s}s"
        return True

    def _publishable_seq_len(self, task: "Task") -> int:
        return task.cached_seq_len

    def finalize_metadata_all_decode(self, task: "Task") -> bool:
        """释放 `task` 的 KV 块和 prefix 元数据。

        返回 False 表示这一轮先不释放（该请求的 KV 还在 RDMA 上），调用方下一轮
        重试；返回 True 表示已经释放完（或者本来就没有东西可释放）。
        """
        if task.task_id not in self.task_to_token_blocks:
            # 没有块可释放：这时连延后时钟都不该留，否则字典里会攒下永远不释放的
            # 请求（任务在别处被删掉了，这里再也等不到下一次调用）。
            self._release_defer_since.pop(task.task_id, None)
            return True

        if self._should_postpone_release(task.task_id):
            return False

        # 任务结束时用已同步的 prefix 一次性补全满块 identity，
        # 便于后续请求的 prefix cache 命中 identity_builder.hashed_block_pool / identity_runtime_pool。

        # 由于decode阶段未维护哈希链，因此需要重建
        cached_blocks = self.task_to_token_blocks[task.task_id]
        num_cached_blocks = len(cached_blocks)
        identities = self._make_task_identities(task)
        publishable_blocks = (
            min(
                len(identities),
                self._publishable_seq_len(task) // (self.block_size * self.dcp_size),
            )
            if task.task_id not in self._deferred_prefix_publish
            else 0
        )

        # 更新blockruntime、self.active_blocks、self.cached_idle_blocks以及self.identity_runtime_pool
        for i in range(num_cached_blocks - 1, -1, -1):
            # 倒序遍历cached_blocks，确保lru逐出顺序为: 先逐出后缀、再逐出前缀
            # decode 按 mtp 可能多预分配块，超出 prefix identity 链的块不入 prefix pool
            runtime = cached_blocks[i].runtime
            cache_idx = runtime.cache_idx

            runtime.active_cnt -= 1
            assert (
                runtime.active_cnt >= 0
            ), f"TokenBlock.activte_cnt ({runtime.active_cnt}) shouldn't smaller than 0."

            if runtime.active_cnt == 0 and cache_idx is not None:
                self.active_blocks.pop(cache_idx)
                self.cached_idle_blocks[cache_idx] = runtime
                self.cached_idle_blocks.move_to_end(cache_idx, last=True)

            if i < publishable_blocks:
                blk_hash = identities[i].blk_hash
                if blk_hash is None:
                    continue
                blk_visible_runtime = self.identity_runtime_pool.get(blk_hash)
                if blk_visible_runtime is None and self.enable_prefix_caching:
                    self.identity_runtime_pool[blk_hash] = runtime
                    self.cache_idx_to_hash[cache_idx] = blk_hash
                elif (
                    blk_visible_runtime is not None
                    and blk_visible_runtime is not runtime
                ):
                    # task侧的runtime与identity_runtime_pool侧不一致时，task侧的runtime永远不会被引用到，因此移至左侧最先被逐出
                    self.cached_idle_blocks.move_to_end(cache_idx, last=False)
                    if blk_visible_runtime.cache_idx in self.cached_idle_blocks:
                        self.cached_idle_blocks.move_to_end(
                            blk_visible_runtime.cache_idx, last=True
                        )
                    else:
                        assert blk_visible_runtime.cache_idx in self.active_blocks

        self._deferred_prefix_publish.pop(task.task_id, None)
        self.task_to_cache_ids.pop(task.task_id)
        self.task_to_token_blocks.pop(task.task_id)
        self.identity_builder.forget_task(task)
        # 释放成功，延后时钟一并删掉：下次同名请求从头计时。
        self._release_defer_since.pop(task.task_id, None)
        assert task.task_id not in self._release_defer_since
        return True


class _DeepSeekV4LogicalBlockMetadataMixin:
    def _make_task_identities(
        self,
        task: "Task",
        *,
        required_identity_blocks: Optional[int] = None,
    ):
        if self.enable_prefix_caching:
            return super()._make_task_identities(
                task, required_identity_blocks=required_identity_blocks
            )
        if required_identity_blocks is None:
            required_identity_blocks = self.num_token_mapped_blocks_for_seq_len(
                task.prefix_tokens_len
            )
        placeholder = self.identity_builder.make_identity(
            [], canonical_prefix_hashes=False
        )
        return [placeholder for _ in range(max(0, int(required_identity_blocks)))]


class DeepSeekV4SlidingKVCacheManager(
    _DeepSeekV4LogicalBlockMetadataMixin, PagedKVCacheManager
):
    """Scheduler-side allocator for DeepSeek-V4 sliding-window KV pages.

    V4 sliding-window cache uses one physical page per active request. The page
    size is the paged-cache block size, and model code writes tokens into that
    page as a ring buffer with ``position % window_size`` offsets. The model's
    logical visible SWA window may be smaller than this physical page.
    """

    def __init__(
        self,
        num_blocks: int,
        *,
        window_size: int,
        **kwargs,
    ):
        self.window_size = int(window_size)
        if int(kwargs["block_size"]) != self.window_size:
            raise ValueError(
                "DeepSeek-V4 sliding-window manager requires "
                f"block_size == window_size, got block_size={kwargs['block_size']}, "
                f"window_size={self.window_size}"
            )
        fixed_num_blocks = int(kwargs["num_hot_req"])
        if int(num_blocks) != fixed_num_blocks:
            logger.info(
                "DeepSeek-V4 sliding-window manager uses one page per hot "
                "request; ignoring num_blocks=%s and using num_hot_req=%s",
                int(num_blocks),
                fixed_num_blocks,
            )
        super().__init__(num_blocks, **kwargs)
        self.max_blocks_per_req = 1
        self.max_num_blocks = self.max_blocks_per_req * int(kwargs["num_hot_req"])
        self.num_blocks = fixed_num_blocks
        self.free_cache_ids = deque(range(self.num_blocks))
        self.fixed_num_blocks = True
        if not self.enable_prefix_caching:
            self.allocatable_max_num_blocks = self.max_num_blocks

    def num_token_mapped_blocks_for_seq_len(self, seq_len: int) -> int:
        """整条序列都写在同一个环形页里：``seq_len > 0`` 即 1 块。

        位置 p 的 token 映射到第 0 页的 ``p % window_size`` 偏移处，映射非空但退化
        （页数不随长度增长），所以它是 token 位置映射的块，而不是固定预留。
        """
        seq_len = max(0, int(seq_len))
        if seq_len == 0:
            return 0
        return 1

    def realloc(self, num_blocks):
        if int(num_blocks) != self.max_num_blocks:
            logger.info(
                "DeepSeek-V4 sliding-window manager keeps one page per hot "
                "request; requested num_blocks=%s, using %s",
                int(num_blocks),
                self.max_num_blocks,
            )
        super().realloc(self.max_num_blocks)


class DeepSeekV4CompressedKVCacheManager(
    _DeepSeekV4LogicalBlockMetadataMixin, PagedKVCacheManager
):
    """Scheduler-side allocator for one DeepSeek-V4 compressed KV stream."""

    def __init__(
        self,
        num_blocks: int,
        *,
        compress_ratio: int,
        **kwargs,
    ):
        self.compress_ratio = int(compress_ratio)
        super().__init__(num_blocks, **kwargs)
        # 压缩流按 position // compress_ratio 寻址，槽位数 = ceil_div(可寻址上界, ratio)，
        # 故按该槽位数取整块数（与 num_blocks_for_seq_len 的语义保持一致，
        # 见 chitu/utils.max_alloc_seq_len）
        self.max_blocks_per_req = max(
            1,
            ceil_div(
                ceil_div(
                    max_alloc_seq_len(int(kwargs["max_seq_len"])), self.compress_ratio
                ),
                self.block_size * self.dcp_size,
            ),
        )
        self.max_num_blocks = self.max_blocks_per_req * int(kwargs["num_hot_req"])
        if not self.enable_prefix_caching:
            self.allocatable_max_num_blocks = self.max_num_blocks

    def num_token_mapped_blocks_for_seq_len(self, seq_len: int) -> int:
        """压缩流：位置 p 的 token 落在第 ``(p // compress_ratio) // block_size`` 块。"""
        seq_len = max(0, int(seq_len))
        # 只按「已写满的压缩组」计块（尾组不占块）；存储长度按 ceil_div 多留的
        # 那 1 个槽位与尾组同属最后一块，不会越出 max_blocks_per_req
        compressed_len = seq_len // self.compress_ratio
        if compressed_len == 0:
            return 0
        return ceil_div(compressed_len, self.block_size * self.dcp_size)


class SingletonPagedKVCacheManager(PagedKVCacheManager):
    """Block manager for ``SingletonPagedKVCache`` (linear-attention / MTP state).

    Every request owns ``mtp_size`` exclusive *in-place* state blocks (the
    ``spec_*`` ids at the head of ``new_cache_ids``): they are allocated once in
    the request's first ``prepare_metadata_before_prefill`` and released when the
    request finishes, and each decode step reuses the same ids. When
    ``checkpoint_interval`` is not None the request additionally owns
    prefix-shareable *checkpoint* blocks (a recurrent-state checkpoint every C
    tokens, i.e. one block per C tokens), allocated incrementally by the base
    class.

    ``new_cache_ids`` per batch item follows the layout documented in
    ``SingletonPagedKVCache``::

        [spec_0 .. spec_{K-1} | ckpt_0(cached) ... ckpt_k(fresh)]   # checkpoint_interval is not None
        [spec_0 .. spec_{K-1}]                                       # checkpoint_interval is None

    Later steps carry checkpoint ids only (an empty list when
    ``checkpoint_interval`` is None, since then nothing is ever added).

    The pool holds at most ``mtp_size`` in-place blocks per in-flight request;
    with ``checkpoint_interval`` set, ``num_blocks`` must additionally cover
    ``ceil_div(max_seq_len, C)`` checkpoint blocks per request.

    Note that a manager with ``checkpoint_interval`` set can only serve caches
    configured with the same interval
    """

    def __init__(
        self,
        num_blocks: int,
        *,
        num_hot_req: int,
        max_seq_len: int,
        mtp_size: int,
        checkpoint_interval: Optional[int] = None,
        enable_prefix_caching: bool = False,
        block_size: Optional[int] = None,
        manager_name: str = MTP_CACHE_NAME,
        dp_rank: int = 0,
    ):
        if checkpoint_interval is None:
            # 请求不持有 ckpt block，也就没有 token 位置映射的块，block_size 仅在基类中占位
            block_size = 1 if block_size is None else int(block_size)
        else:
            checkpoint_interval = int(checkpoint_interval)
            if block_size is not None and int(block_size) != checkpoint_interval:
                raise ValueError(
                    "SingletonPagedKVCacheManager: block_size must equal "
                    f"checkpoint_interval, got block_size={block_size}, "
                    f"checkpoint_interval={checkpoint_interval}"
                )
            # 一个 ckpt block 对应 C 个 token 的 recurring state
            block_size = checkpoint_interval
        # 没有 ckpt block 就没有可复用的前缀块（spec block 是每请求独占的原地状态）
        enable_prefix_caching = (
            bool(enable_prefix_caching) and checkpoint_interval is not None
        )

        super().__init__(
            num_blocks,
            num_hot_req=num_hot_req,
            max_seq_len=max_seq_len,
            dp_rank=dp_rank,
            mtp_size=mtp_size,
            enable_prefix_caching=enable_prefix_caching,
            block_size=block_size,
            manager_name=manager_name,
        )
        self.checkpoint_interval: Optional[int] = checkpoint_interval

        # 与 SingletonPagedKVCache.__init__ 中每请求的 block 预算保持一致：
        # mtp_size 个常驻 spec block + 最坏情况下 ceil_div(max_alloc_seq_len(max_seq_len), C)
        # 个 ckpt block（可寻址上界与 main cache 统一取 max_alloc_seq_len）
        self.max_blocks_per_req = self.mtp_size + (
            self.num_token_mapped_blocks_for_seq_len(max_alloc_seq_len(max_seq_len))
        )
        self.max_num_blocks = self.max_blocks_per_req * int(num_hot_req)
        if not self.enable_prefix_caching:
            self.allocatable_max_num_blocks = self.max_num_blocks

        # 每请求独占的 in-place spec block ids。spec block 永远不进基类的
        # task_to_cache_ids（那里只放与 token 位置存在映射、可被 prefix cache 复用的
        # ckpt block：它的长度被当作 ckpt 序号用，成员也被当成可共享前缀块），所以它单独
        # 存放，并作为"固定预留"通过 num_fixed_blocks_per_req 参与容量记账（已落袋的部分由
        # _num_owned_fixed_blocks 计入；否则调度器会以为每个请求还需要重新分配这些 block）
        self.task_to_spec_cache_ids: defaultdict[str, list[int]] = defaultdict(list)

    def num_token_mapped_blocks_for_seq_len(self, seq_len: int) -> int:
        """只有 ckpt block 与 token 位置存在映射：第 ``p // C`` 号，即每 C 个 token 一个
        （C=None 时没有）。"""
        if self.checkpoint_interval is None:
            return 0
        return ceil_div(max(0, int(seq_len)), self.checkpoint_interval)

    def num_fixed_blocks_per_req(self) -> int:
        """每请求 mtp_size 个常驻 in-place 状态块，与 token 长度无关。"""
        return self.mtp_size

    def _num_owned_fixed_blocks(self, task: "Task") -> int:
        return self.mtp_size if self.task_to_spec_cache_ids.get(task.task_id) else 0

    def _ensure_spec_blocks(self, task: "Task") -> list[int]:
        """Allocate the ``mtp_size`` exclusive in-place blocks of a task, once."""
        tid = task.task_id
        if self.task_to_spec_cache_ids.get(tid):
            return []
        spec_ids = [self.get_free_cache_idx() for _ in range(self.mtp_size)]
        for cache_idx in spec_ids:
            # in-place block 在整个请求生命周期内保持活跃，请求结束时释放
            self.active_blocks[cache_idx] = BlockRuntime(cache_idx, active_cnt=1)
        self.task_to_spec_cache_ids[tid] = spec_ids
        return spec_ids

    def _release_spec_blocks(self, task: "Task") -> None:
        tid = task.task_id
        spec_ids = self.task_to_spec_cache_ids.pop(tid, None)
        if spec_ids is None:
            return
        for cache_idx in spec_ids:
            self.active_blocks.pop(cache_idx, None)
            self.free_cache_ids.append(cache_idx)

    def prepare_metadata_before_prefill(
        self, task: "Task", *, eager_prefix_cache_insert: bool = True
    ) -> list[int]:
        spec_ids = self._ensure_spec_blocks(task)
        if self.checkpoint_interval is None:
            return spec_ids
        checkpoint_ids = super().prepare_metadata_before_prefill(
            task, eager_prefix_cache_insert=eager_prefix_cache_insert
        )
        return spec_ids + checkpoint_ids

    def prepare_metadata_before_decode(self, task: "Task") -> list[int]:
        if self.checkpoint_interval is None:
            # decode 复用 prefill 时分配的 in-place block，不再新增
            if not self.task_to_spec_cache_ids.get(task.task_id):
                raise RuntimeError(
                    f"SingletonPagedKVCacheManager '{self.manager_name}': "
                    f"task '{task.task_id}' reached decode without in-place blocks"
                )
            return []
        return super().prepare_metadata_before_decode(task)

    def finalize_metadata_all_decode(self, task: "Task") -> bool:
        # in-place/spec 块和基类的块是一起用的：基类说"这一轮先不释放"，这里也
        # 不能先把 spec 块放掉，否则请求还占着主 cache 的块却没有状态块了。
        if not super().finalize_metadata_all_decode(task):
            return False
        self._release_spec_blocks(task)
        return True

    def clear_prefix_cache(self):
        super().clear_prefix_cache()
        self.task_to_spec_cache_ids.clear()

    def realloc(self, num_blocks: int):
        super().realloc(num_blocks)
        self.task_to_spec_cache_ids.clear()


@dataclass
class MMImageRuntime:
    """One image's physical pages in the multimodal embedding cache.

    The runtime is shared by every request that uses the same image identity.
    ``ready`` becomes true only after the vision tower output has been written
    into these pages, so a later request can safely read them.
    """

    mm_hash: str
    page_ids: list[int]
    num_tokens: int
    has_deepstack: bool
    active_cnt: int = 0
    ready: bool = False
    is_private: bool = False


class MMPagedKVCacheManager:
    """Instance-local cache manager for ``MMPagedKVCache``.

    It manages physical pages for post-vision multimodal embeddings. Each cached
    input has its own identity (``mm_hash``) and is never split across requests
    at a token boundary, so every input starts on a fresh page. A separate
    identity lets identical inputs remain shareable even when they are combined
    with different text or other inputs.

    Pages are retained after a request finishes and reused by an identical
    input. They are released only when the LRU needs room for a new input.
    Unlike scheduler-side ``KVCacheManagerBase`` instances, this manager is
    owned by the cache and only manages its local storage. Per-request input
    ownership, multimodal read cursors and chunk consumption are managed by
    ``MMPagedKVCache`` itself, not here.
    """

    def __init__(self, *, num_blocks: int, block_size: int):
        if int(num_blocks) <= 0:
            raise ValueError("num_blocks must be positive")
        if int(block_size) <= 0:
            raise ValueError("block_size must be positive")
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)

        self.free_page_ids: deque[int] = deque(range(self.num_blocks))
        self.image_runtime_pool: dict[str, MMImageRuntime] = {}
        self.idle_images: OrderedDict[str, MMImageRuntime] = OrderedDict()
        self._private_sequence = 0

        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def num_pages_for_tokens(self, num_tokens: int) -> int:
        return ceil_div(int(num_tokens), self.block_size)

    def _allocate_pages(self, num_tokens: int) -> list[int]:
        num_pages = self.num_pages_for_tokens(num_tokens)
        # Make room before taking any page, so a failed allocation cannot leave
        # a partially allocated group that no runtime owns.
        while len(self.free_page_ids) < num_pages:
            if not self._evict_one_idle_image():
                raise RuntimeError(
                    "No free multimodal cache pages: "
                    f"all {self.num_blocks} pages are referenced by active images"
                )
        return [self.free_page_ids.popleft() for _ in range(num_pages)]

    def _evict_one_idle_image(self) -> bool:
        while self.idle_images:
            mm_hash, runtime = self.idle_images.popitem(last=False)
            if runtime.active_cnt != 0 or not runtime.ready:
                continue
            if self.image_runtime_pool.get(mm_hash) is not runtime:
                continue
            del self.image_runtime_pool[mm_hash]
            self.free_page_ids.extend(runtime.page_ids)
            self.evictions += 1
            return True
        return False

    def _discard_image(self, mm_hash: str, runtime: MMImageRuntime) -> None:
        if self.image_runtime_pool.get(mm_hash) is runtime:
            del self.image_runtime_pool[mm_hash]
        self.idle_images.pop(mm_hash, None)
        self.free_page_ids.extend(runtime.page_ids)

    def _new_image(
        self, mm_hash: str, num_tokens: int, has_deepstack: bool
    ) -> MMImageRuntime:
        runtime = MMImageRuntime(
            mm_hash=mm_hash,
            page_ids=self._allocate_pages(num_tokens),
            num_tokens=int(num_tokens),
            has_deepstack=bool(has_deepstack),
        )
        self.image_runtime_pool[mm_hash] = runtime
        self.misses += 1
        return runtime

    def acquire_shared_image(
        self, mm_hash: str, num_tokens: int, has_deepstack: bool
    ) -> tuple[MMImageRuntime, bool]:
        """Acquire an image runtime and return ``(runtime, needs_encode)``.

        ``needs_encode`` is true only for the first request that allocates the
        image. Another request in the same batch that finds a not-yet-written
        runtime attaches to the same pages without launching the vision tower
        a second time.
        """
        num_tokens = int(num_tokens)
        if num_tokens <= 0:
            raise ValueError(f"image token count must be positive, got {num_tokens}")

        runtime = self.image_runtime_pool.get(mm_hash)
        if runtime is not None and (
            runtime.num_tokens != num_tokens
            or runtime.has_deepstack != bool(has_deepstack)
        ):
            if runtime.active_cnt != 0:
                raise ValueError(
                    "multimodal cache identity changed for an active image: "
                    f"{mm_hash} cached_tokens={runtime.num_tokens} "
                    f"expected_tokens={num_tokens} "
                    f"cached_deepstack={runtime.has_deepstack} "
                    f"expected_deepstack={has_deepstack}"
                )
            self._discard_image(mm_hash, runtime)
            runtime = None

        needs_encode = runtime is None
        if runtime is None:
            runtime = self._new_image(mm_hash, num_tokens, has_deepstack)
        else:
            self.hits += 1

        runtime.active_cnt += 1
        self.idle_images.pop(mm_hash, None)
        return runtime, needs_encode

    def acquire_private_image(
        self, num_tokens: int, has_deepstack: bool
    ) -> MMImageRuntime:
        """Allocate request-owned pages for callers without a per-image identity."""
        self._private_sequence += 1
        mm_hash = f"__private__:{self._private_sequence}"
        runtime = self._new_image(mm_hash, num_tokens, has_deepstack)
        runtime.active_cnt = 1
        runtime.is_private = True
        return runtime

    def mark_image_ready(self, runtime: MMImageRuntime) -> None:
        runtime.ready = True
        if runtime.active_cnt == 0 and not runtime.is_private:
            self.idle_images[runtime.mm_hash] = runtime
            self.idle_images.move_to_end(runtime.mm_hash)

    def release_image(self, runtime: MMImageRuntime) -> None:
        if runtime.active_cnt <= 0:
            raise RuntimeError(
                f"multimodal image {runtime.mm_hash} released too many times"
            )
        runtime.active_cnt -= 1
        if runtime.active_cnt != 0:
            return
        if runtime.is_private or not runtime.ready:
            # Private images have no reusable identity. Either way, there is
            # nothing useful left in these pages once the last request ends.
            self._discard_image(runtime.mm_hash, runtime)
        else:
            self.idle_images[runtime.mm_hash] = runtime
            self.idle_images.move_to_end(runtime.mm_hash)

    def release_images(self, runtimes: Iterable[MMImageRuntime]) -> None:
        for runtime in runtimes:
            self.release_image(runtime)

    def realloc(self, num_blocks: int) -> None:
        if any(runtime.active_cnt > 0 for runtime in self.image_runtime_pool.values()):
            raise RuntimeError(
                "cannot realloc multimodal cache while images are active"
            )
        self.num_blocks = int(num_blocks)
        self.free_page_ids = deque(range(self.num_blocks))
        self.image_runtime_pool.clear()
        self.idle_images.clear()

    def stats(self) -> dict[str, int]:
        return {
            "images": len(self.image_runtime_pool),
            "idle_images": len(self.idle_images),
            "free_pages": len(self.free_page_ids),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }
