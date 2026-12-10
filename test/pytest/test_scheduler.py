import time
from omegaconf import OmegaConf

from chitu.task import Task, TaskPool, TaskStatus, UserRequest
from chitu.kv_cache import PagedKVCacheManager, SingletonPagedKVCacheManager
from chitu.scheduler import Scheduler, SkewScheduler
from chitu.global_vars import set_global_args, set_slot_handle, get_global_args
from chitu.backend import Backend
import pytest
from chitu.task_type import TaskType


class MockExecutor:
    def __init__(self):
        pass

    def step(self, tasks):
        pass

    def end_task_step(self, task_ids):
        pass


class MockTokenizer:
    def __init__(self):
        self.stop_tokens = [2]


def test_prefix_cache_probe_does_not_fill_single_slot_scheduler():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 2048,
                    "op_impl": "torch",
                    "cache_type": "paged",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()
    cache_manager = PagedKVCacheManager(
        num_blocks=100,
        num_hot_req=1,
        max_seq_len=2048,
        dp_rank=0,
        block_size=512,
        enable_prefix_caching=True,
    )
    Backend.cache_managers = [{"main": cache_manager}]
    Backend.executor = MockExecutor()

    req = UserRequest.create_mock(
        input_len=600, request_id="req_prefix_probe", enable_thinking=False
    )
    task = Task(req.request_id, req)
    TaskPool.add(task)

    assert cache_manager.num_cached_blocks(task) == 0
    assert task.task_id not in cache_manager.task_to_cache_ids

    scheduler = Scheduler(
        max_running_tasks=1,
        prefill_num_tasks=1,
        decode_num_tasks=1,
        scheduler_type="prefill_first",
        cache_manager_dict=Backend.cache_managers[0],
        num_scheduler_groups=1,
        prefill_chunk_size=None,
    )

    scheduler.prepare_for_schedule()
    assert scheduler.schedule() == [task.task_id]
    TaskPool.reset()


def test_chunked_prefill():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 32768,
                    "op_impl": "torch",
                    "cache_type": "paged",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()
    Backend.cache_managers = [
        {
            "main": PagedKVCacheManager(
                num_blocks=10000,
                num_hot_req=10,
                max_seq_len=32768,
                dp_rank=0,
                block_size=5120,
            )
        }
    ]

    Backend.executor = MockExecutor()

    for i in range(4):
        req = UserRequest.create_mock(
            input_len=1000 * (i + 1), request_id=f"req_{i}", enable_thinking=False
        )
        task = Task(f"{req.request_id}", req)
        TaskPool.add(task)

    scheduler = Scheduler(
        max_running_tasks=100,
        prefill_num_tasks=4,
        decode_num_tasks=4,
        scheduler_type="prefill_first",
        cache_manager_dict=Backend.cache_managers[0],
        num_scheduler_groups=1,
        prefill_chunk_size=4096,
    )

    # Prefill:

    # Remaining: [1000, 2000, 3000, 4000]

    scheduler.prepare_for_schedule()
    batch1_ids = scheduler.schedule()
    assert sorted(batch1_ids) == sorted(["req_0", "req_1", "req_2"])
    for task_id in batch1_ids:
        TaskPool.pool[task_id].consume_req_tokens()

    scheduler.update(batch1_ids)
    # Remaining: [0, 0, 1904, 4000]

    scheduler.prepare_for_schedule()
    batch2_ids = scheduler.schedule()
    assert sorted(batch2_ids) == sorted(["req_2", "req_3"])
    for task_id in batch2_ids:
        TaskPool.pool[task_id].consume_req_tokens()

    scheduler.update(batch2_ids)
    # Remaining: [0, 0, 0, 1808]

    scheduler.prepare_for_schedule()
    batch3_ids = scheduler.schedule()
    assert sorted(batch3_ids) == sorted(["req_3"])
    for task_id in batch3_ids:
        TaskPool.pool[task_id].consume_req_tokens()

    scheduler.update(batch3_ids)
    # Remaining: [0, 0, 0, 0]

    # Decode:

    scheduler.prepare_for_schedule()
    batch4_ids = scheduler.schedule()
    assert sorted(batch4_ids) == sorted(["req_0", "req_1", "req_2", "req_3"])


def test_chunked_prefill_skew():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 32768,
                    "max_batch_size": 256,
                    "op_impl": "torch",
                    "cache_type": "skew",
                    "pp_size": 2,
                    "dp_size": 1,
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )

    infer_args = get_global_args().infer
    set_slot_handle(
        infer_args.max_batch_size,
        infer_args.pp_size,
    )

    TaskPool.reset()
    Backend.cache_managers = None

    for i in range(4):
        req = UserRequest.create_mock(
            input_len=1000 * (i + 1), request_id=f"req_{i}", enable_thinking=False
        )
        task = Task(f"{req.request_id}", req)
        TaskPool.add(task)

    scheduler = SkewScheduler(
        max_batch_size=infer_args.max_batch_size,
        cache_manager_dict=None,
        scheduler_type="prefill_first",
        prefill_chunk_size=4096,
    )

    # Prefill:

    # Slot groups: [[],[]], sgroup head at: 0
    # Task length remaining: [1000, 2000, 3000, 4000]
    scheduler.prepare_for_schedule()
    batch1_ids = scheduler.schedule()
    assert sorted(batch1_ids) == sorted(["req_0", "req_1", "req_2"])
    for task_id in batch1_ids:
        TaskPool.pool[task_id].consume_req_tokens()
    scheduler.update(batch1_ids)

    # Slot groups: [[], ["req_0", "req_1", "req_2", 'req_3']], sgroup head at: 1
    # Task length remaining:: [0, 0, 1904, 4000]
    scheduler.prepare_for_schedule()
    empty_ids = scheduler.schedule()
    assert empty_ids == []  # skewScheduler doesn't change task's slot group
    scheduler.update([])

    # Slot groups: [[], ["req_0", "req_1", "req_2", 'req_3'],[]], sgroup head at: 0
    # Task length remaining: [0, 0, 1904, 4000]
    scheduler.prepare_for_schedule()
    batch2_ids = scheduler.schedule()
    assert sorted(batch2_ids) == sorted(["req_2", "req_3"])
    for task_id in batch2_ids:
        TaskPool.pool[task_id].consume_req_tokens()
    scheduler.update(batch2_ids)

    # Slot groups: [[], ["req_0", "req_1", "req_2", 'req_3']], sgroup head at: 1
    # Task length remaining: [0, 0, 0, 1808]
    scheduler.prepare_for_schedule()
    empty_ids = scheduler.schedule()
    assert empty_ids == []
    scheduler.update([])

    # Slot groups: [[], ["req_0", "req_1", "req_2", 'req_3']], sgroup head at: 0
    # Task length remaining: [0, 0, 0, 1808]
    scheduler.prepare_for_schedule()
    batch3_ids = scheduler.schedule()
    assert sorted(batch3_ids) == sorted(["req_3"])
    for task_id in batch3_ids:
        TaskPool.pool[task_id].consume_req_tokens()
    scheduler.update(batch3_ids)

    # Slot groups: [["req_0", "req_1", "req_2", 'req_3'],[]], sgroup head at: 1
    # Remaining: [0, 0, 0, 0]
    scheduler.prepare_for_schedule()
    empty_ids = scheduler.schedule()
    assert empty_ids == []
    scheduler.update([])

    # Decode:
    # Slot groups: [[], ["req_0", "req_1", "req_2", 'req_3']], sgroup head at: 0
    # Remaining: [0, 0, 0, 0]
    scheduler.prepare_for_schedule()
    batch4_ids = scheduler.schedule()
    assert sorted(batch4_ids) == sorted(["req_0", "req_1", "req_2", "req_3"])


def test_priority_prefill_first():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 1024,
                    "op_impl": "torch",
                    "cache_type": "paged",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()
    Backend.cache_managers = [
        {
            "main": PagedKVCacheManager(
                num_blocks=10,
                num_hot_req=100,
                max_seq_len=1024,
                dp_rank=0,
                block_size=512,
            )
        }
    ]

    scheduler = Scheduler(
        max_running_tasks=100,
        prefill_num_tasks=4,
        decode_num_tasks=2,
        cache_manager_dict=Backend.cache_managers[0],
        scheduler_type="prefill_first",
        num_scheduler_groups=1,
    )

    main_manager: PagedKVCacheManager = Backend.cache_managers[0]["main"]

    tasks = []
    for i in range(9):
        req = UserRequest.create_mock(
            input_len=10, request_id=f"req_{i}", enable_thinking=False
        )
        task = Task(f"{req.request_id}", req)
        tasks.append(task)

    # 让task_2, task_5, task_6为decode状态
    for task in [tasks[2], tasks[5], tasks[6]]:
        task.dp_rank = 0
        assert main_manager.num_cached_blocks(task) == 0
        task.set_prefill_chunk_size_for_one_step(task.prefix_tokens_len)
        scheduler._prepare_prefill_metadata(task, cached_len=0)
        task.consume_req_tokens()

    TaskPool.add(tasks[7])
    TaskPool.add(tasks[2])
    TaskPool.add(tasks[1])
    TaskPool.add(tasks[5])
    TaskPool.add(tasks[3])
    TaskPool.add(tasks[8])
    TaskPool.add(tasks[0])
    TaskPool.add(tasks[4])
    TaskPool.add(tasks[6])

    scheduler.prepare_for_schedule()
    batch1_ids = scheduler.schedule()
    assert sorted(batch1_ids) == sorted(["req_7", "req_1", "req_3", "req_8"])
    for task_id in batch1_ids:
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch1_ids)

    scheduler.prepare_for_schedule()
    batch2_ids = scheduler.schedule()
    assert sorted(batch2_ids) == sorted(["req_0", "req_4"])
    for task_id in batch2_ids:
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch2_ids)

    scheduler.prepare_for_schedule()
    batch3_ids = scheduler.schedule()
    assert sorted(batch3_ids) == sorted(["req_2", "req_5"])
    for task_id in batch3_ids:
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch3_ids)

    scheduler.prepare_for_schedule()
    batch4_ids = scheduler.schedule()
    assert sorted(batch4_ids) == sorted(["req_6"])
    for task_id in batch4_ids:
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch4_ids)

    scheduler.prepare_for_schedule()
    batch5_ids = scheduler.schedule()
    assert len(batch5_ids) == 0


def test_priority_prefill_first_skew():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 1024,
                    "max_batch_size": 4,
                    "op_impl": "torch",
                    "cache_type": "skew",
                    "pp_size": 1,
                    "dp_size": 1,
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )

    infer_args = get_global_args().infer
    set_slot_handle(
        infer_args.max_batch_size,
        infer_args.pp_size,
    )

    TaskPool.reset()
    Backend.cache_managers = None
    Backend.tokenizer = MockTokenizer()

    tasks = []
    for i in range(9):
        req = UserRequest.create_mock(
            input_len=10, request_id=f"req_{i}", enable_thinking=False
        )
        task = Task(f"{req.request_id}", req)
        tasks.append(task)
    tasks[2].consume_req_tokens()
    tasks[5].consume_req_tokens()
    tasks[6].consume_req_tokens()

    TaskPool.add(tasks[7])
    TaskPool.add(tasks[2])
    TaskPool.add(tasks[1])
    TaskPool.add(tasks[5])
    TaskPool.add(tasks[3])
    TaskPool.add(tasks[8])
    TaskPool.add(tasks[0])
    TaskPool.add(tasks[4])
    TaskPool.add(tasks[6])

    scheduler = SkewScheduler(
        infer_args.max_batch_size,
        cache_manager_dict=None,
        scheduler_type="prefill_first",
        prefill_chunk_size=None,
    )

    # slot_groups: [[]], free_sgroups: [0]
    # TaskPool: ['req_7', 'req_2', 'req_1', 'req_5', 'req_3', 'req_8', 'req_0', 'req_4', 'req_6']
    scheduler.prepare_for_schedule()
    batch1_ids = scheduler.schedule()
    assert sorted(batch1_ids) == sorted(["req_7", "req_1", "req_3", "req_8"])
    for task_id in batch1_ids:
        TaskPool.pool[task_id].num_new_tokens = 1025
        TaskPool.pool[task_id].next_tokens = [2]
        TaskPool.pool[task_id].task_type = TaskType.Decode
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch1_ids)

    # slot_groups: [[]], free_sgroup: deque([0])
    # TaskPool: ['req_2', 'req_5', 'req_0', 'req_4', 'req_6']
    scheduler.prepare_for_schedule()
    batch2_ids = scheduler.schedule()
    assert sorted(batch2_ids) == sorted(["req_0", "req_4"])
    for task_id in batch2_ids:
        TaskPool.pool[task_id].num_new_tokens = 1025
        TaskPool.pool[task_id].next_tokens = [2]
        TaskPool.pool[task_id].task_type = TaskType.Decode
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch2_ids)

    # slot_group: [[]], free_sgroups: deque([0])
    # TaskPool: ['req_2', 'req_5', 'req_6']
    scheduler.prepare_for_schedule()
    batch3_ids = scheduler.schedule()
    assert sorted(batch3_ids) == sorted(
        ["req_2", "req_5", "req_6"]
    )  # skewScheduler's decode_mbs == prefill_mbs == 4
    for task_id in batch3_ids:
        TaskPool.pool[task_id].num_new_tokens = 1025
        TaskPool.pool[task_id].next_tokens = [2]
        TaskPool.pool[task_id].task_type = TaskType.Decode
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch3_ids)

    # slot_group: [[]], free_sgroups: deque([0])
    # TaskPool: []
    scheduler.prepare_for_schedule()
    batch4_ids = scheduler.schedule()
    assert len(batch4_ids) == 0


def test_priority_fcfs():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 1024,
                    "op_impl": "torch",
                    "cache_type": "paged",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()

    Backend.cache_managers = [
        {
            "main": PagedKVCacheManager(
                num_blocks=10,
                num_hot_req=100,
                max_seq_len=1024,
                dp_rank=0,
                block_size=512,
            )
        }
    ]

    main_manager: PagedKVCacheManager = Backend.cache_managers[0]["main"]

    scheduler = Scheduler(
        max_running_tasks=100,
        prefill_num_tasks=4,
        decode_num_tasks=4,
        scheduler_type="fcfs",
        cache_manager_dict=Backend.cache_managers[0],
        num_scheduler_groups=1,
        dp_rank=0,
    )

    tasks = []
    for i in range(9):
        req = UserRequest.create_mock(
            input_len=10, request_id=f"req_{i}", enable_thinking=False
        )
        task = Task(f"{req.request_id}", req)
        tasks.append(task)

    # 让task_6, task_7, task_8为decode状态
    for task in [tasks[6], tasks[7], tasks[8]]:
        task.dp_rank = 0
        main_manager.num_cached_blocks(task) == 0
        task.set_prefill_chunk_size_for_one_step(task.prefix_tokens_len)
        scheduler._prepare_prefill_metadata(task, cached_len=0)
        task.consume_req_tokens()

    TaskPool.add(tasks[7])
    TaskPool.add(tasks[2])
    TaskPool.add(tasks[1])
    TaskPool.add(tasks[5])
    TaskPool.add(tasks[3])
    TaskPool.add(tasks[8])
    TaskPool.add(tasks[0])
    TaskPool.add(tasks[4])
    TaskPool.add(tasks[6])

    scheduler.prepare_for_schedule()
    batch1_ids = scheduler.schedule()
    assert sorted(batch1_ids) == sorted(["req_0", "req_1", "req_2", "req_3"])
    for task_id in batch1_ids:
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch1_ids)

    scheduler.prepare_for_schedule()
    batch2_ids = scheduler.schedule()
    assert sorted(batch2_ids) == sorted(["req_4", "req_5"])
    for task_id in batch2_ids:
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch2_ids)

    scheduler.prepare_for_schedule()
    batch3_ids = scheduler.schedule()
    assert sorted(batch3_ids) == sorted(["req_6", "req_7", "req_8"])
    for task_id in batch3_ids:
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch3_ids)

    scheduler.prepare_for_schedule()
    batch4_ids = scheduler.schedule()
    assert len(batch4_ids) == 0


def test_priority_fcfs_skew():

    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 1024,
                    "max_batch_size": 4,
                    "op_impl": "torch",
                    "cache_type": "skew",
                    "pp_size": 1,
                    "dp_size": 1,
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    infer_args = get_global_args().infer
    set_slot_handle(
        infer_args.max_batch_size,
        infer_args.pp_size,
    )

    TaskPool.reset()
    Backend.cache_managers = None
    tasks = []
    for i in range(9):
        req = UserRequest.create_mock(
            input_len=10, request_id=f"req_{i}", enable_thinking=False
        )
        task = Task(f"{req.request_id}", req)
        tasks.append(task)
    tasks[6].consume_req_tokens()
    tasks[7].consume_req_tokens()
    tasks[8].consume_req_tokens()

    TaskPool.add(tasks[7])
    TaskPool.add(tasks[2])
    TaskPool.add(tasks[1])
    TaskPool.add(tasks[5])
    TaskPool.add(tasks[3])
    TaskPool.add(tasks[8])
    TaskPool.add(tasks[0])
    TaskPool.add(tasks[4])
    TaskPool.add(tasks[6])

    scheduler = SkewScheduler(
        infer_args.max_batch_size,
        cache_manager_dict=None,
        scheduler_type="fcfs",
        prefill_chunk_size=None,
    )

    # slot_group: [[]], free_sgroup: deque([0]), slot_capacity: 4
    # TaskPool: ['req_7', 'req_2', 'req_1', 'req_5', 'req_3', 'req_8', 'req_0', 'req_4', 'req_6']
    scheduler.prepare_for_schedule()
    batch1_ids = scheduler.schedule()
    assert sorted(batch1_ids) == sorted(["req_0", "req_1", "req_2", "req_3"])
    for task_id in batch1_ids:
        # Make task need_move
        TaskPool.pool[task_id].num_new_tokens = 1025
        TaskPool.pool[task_id].next_tokens = [2]
        TaskPool.pool[task_id].task_type = TaskType.Decode
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch1_ids)

    # slot_group: [[]], free_sgroup: deque([0])
    # TaskPool: ['req_7', 'req_5', 'req_8', 'req_4', 'req_6']
    scheduler.prepare_for_schedule()
    batch2_ids = scheduler.schedule()
    assert sorted(batch2_ids) == sorted(["req_4", "req_5"])
    for task_id in batch2_ids:
        # Make task need_move
        TaskPool.pool[task_id].num_new_tokens = 1025
        TaskPool.pool[task_id].next_tokens = [2]
        TaskPool.pool[task_id].task_type = TaskType.Decode
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch2_ids)

    # slot_group: [[]], free_sgroup: deque([0])
    # TaskPool: ['req_7', 'req_8', 'req_6']
    scheduler.prepare_for_schedule()
    batch3_ids = scheduler.schedule()
    assert sorted(batch3_ids) == sorted(["req_6", "req_7", "req_8"])

    for task_id in batch3_ids:
        # Make task need_move
        TaskPool.pool[task_id].num_new_tokens = 1025
        TaskPool.pool[task_id].next_tokens = [2]
        TaskPool.pool[task_id].task_type = TaskType.Decode
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch3_ids)

    # slot_group: [[]], free_sgroup: deque([0])
    # TaskPool: []
    scheduler.prepare_for_schedule()
    batch4_ids = scheduler.schedule()
    assert len(batch4_ids) == 0


def test_priority_request_preset_over_prefill_first():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 1024,
                    "op_impl": "torch",
                    "cache_type": "paged",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()
    Backend.cache_managers = [
        {
            "main": PagedKVCacheManager(
                num_blocks=10,
                num_hot_req=10,
                max_seq_len=1024,
                dp_rank=0,
                block_size=512,
            )
        }
    ]

    main_manager = Backend.cache_managers[0]["main"]

    scheduler = Scheduler(
        100,
        4,
        2,
        "request_preset,prefill_first",
        cache_manager_dict=Backend.cache_managers[0],
        num_scheduler_groups=1,
    )

    tasks = []
    for i in range(9):
        req = UserRequest.create_mock(
            input_len=10, request_id=f"req_{i}", enable_thinking=False
        )
        task = Task(f"{req.request_id}", req, priority=2 if i in [0, 3, 4, 6] else 1)
        tasks.append(task)

    # 让task_2, task_5, task_6为decode状态
    for task in [tasks[2], tasks[5], tasks[6]]:
        task.dp_rank = 0
        main_manager.num_cached_blocks(task) == 0
        task.set_prefill_chunk_size_for_one_step(task.prefix_tokens_len)
        scheduler._prepare_prefill_metadata(task, cached_len=0)
        task.consume_req_tokens()

    TaskPool.add(tasks[7])
    TaskPool.add(tasks[2])
    TaskPool.add(tasks[1])
    TaskPool.add(tasks[5])
    TaskPool.add(tasks[3])
    TaskPool.add(tasks[8])
    TaskPool.add(tasks[0])
    TaskPool.add(tasks[4])
    TaskPool.add(tasks[6])

    # ['req_7', 'req_2':Decode, 'req_1', 'req_5':Decode, 'req_3', 'req_8', 'req_0', 'req_4', 'req_6':Decode]
    scheduler.prepare_for_schedule()
    batch1_ids = scheduler.schedule()
    assert sorted(batch1_ids) == sorted(["req_7", "req_3", "req_0", "req_4"])
    for task_id in batch1_ids:
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch1_ids)

    # TaskPool: ['req_2':Decode, 'req_1', 'req_5':Decode, 'req_8', 'req_6':Decode]
    scheduler.prepare_for_schedule()
    batch2_ids = scheduler.schedule()
    assert sorted(batch2_ids) == sorted(["req_2", "req_6"])
    for task_id in batch2_ids:
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch2_ids)

    # TaskPool: ['req_1', 'req_5':Decode, 'req_8']
    scheduler.prepare_for_schedule()
    batch3_ids = scheduler.schedule()
    assert sorted(batch3_ids) == sorted(["req_1", "req_8"])
    for task_id in batch3_ids:
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch3_ids)

    # TaskPool: ['req_5':Decode]
    scheduler.prepare_for_schedule()
    batch4_ids = scheduler.schedule()
    assert sorted(batch4_ids) == sorted(["req_5"])
    for task_id in batch4_ids:
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch4_ids)

    scheduler.prepare_for_schedule()
    batch5_ids = scheduler.schedule()
    assert len(batch5_ids) == 0


def test_priority_request_preset_over_prefill_first_skew():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 1024,
                    "max_batch_size": 4,
                    "op_impl": "torch",
                    "cache_type": "skew",
                    "pp_size": 1,
                    "dp_size": 1,
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    infer_args = get_global_args().infer
    set_slot_handle(
        infer_args.max_batch_size,
        infer_args.pp_size,
    )

    TaskPool.reset()
    Backend.cache_managers = None

    tasks = []
    for i in range(9):
        req = UserRequest.create_mock(
            input_len=10, request_id=f"req_{i}", enable_thinking=False
        )
        task = Task(f"{req.request_id}", req, priority=2 if i in [0, 3, 4, 6] else 1)
        tasks.append(task)
    tasks[2].consume_req_tokens()  # Decode task
    tasks[5].consume_req_tokens()
    tasks[6].consume_req_tokens()

    TaskPool.add(tasks[7])
    TaskPool.add(tasks[2])
    TaskPool.add(tasks[1])
    TaskPool.add(tasks[5])
    TaskPool.add(tasks[3])
    TaskPool.add(tasks[8])
    TaskPool.add(tasks[0])
    TaskPool.add(tasks[4])
    TaskPool.add(tasks[6])

    # skewScheduler's prefill_mbs == decode_mbs == 4
    scheduler = SkewScheduler(
        infer_args.max_batch_size,
        cache_manager_dict=None,
        scheduler_type="request_preset,prefill_first",
        prefill_chunk_size=None,
    )

    # TaskPool: ['req_7', 'req_2', 'req_1', 'req_5', 'req_3', 'req_8', 'req_0', 'req_4', 'req_6']
    # slot_group: [[]], free_sgroup: deque([0])
    scheduler.prepare_for_schedule()
    batch1_ids = scheduler.schedule()
    assert sorted(batch1_ids) == sorted(["req_7", "req_3", "req_0", "req_4"])
    for task_id in batch1_ids:
        # Make task need_move
        TaskPool.pool[task_id].num_new_tokens = 1025
        TaskPool.pool[task_id].next_tokens = [2]
        TaskPool.pool[task_id].task_type = TaskType.Decode
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch1_ids)

    # TaskPool: ['req_2', 'req_1', 'req_5', 'req_8', 'req_6']
    # slot_group: [[]], free_sgroup: deque([0])
    scheduler.prepare_for_schedule()
    batch2_ids = scheduler.schedule()
    assert sorted(batch2_ids) == sorted(["req_2", "req_6", "req_5"])
    for task_id in batch2_ids:
        # Make task need_move
        TaskPool.pool[task_id].num_new_tokens = 1025
        TaskPool.pool[task_id].next_tokens = [2]
        TaskPool.pool[task_id].task_type = TaskType.Decode
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch2_ids)

    # TaskPool: ['req_1', 'req_8']
    # slot_group: [[]], free_sgroup: deque([0])
    scheduler.prepare_for_schedule()
    batch3_ids = scheduler.schedule()
    assert sorted(batch3_ids) == sorted(["req_1", "req_8"])
    for task_id in batch3_ids:
        # Make task need_move
        TaskPool.pool[task_id].num_new_tokens = 1025
        TaskPool.pool[task_id].next_tokens = [2]
        TaskPool.pool[task_id].task_type = TaskType.Decode
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch3_ids)

    # TaskPool: []
    # slot_group: [[]], free_sgroup: deque([0])
    scheduler.prepare_for_schedule()
    batch4_ids = scheduler.schedule()
    assert len(batch4_ids) == 0


def test_max_running_tasks():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 1024,
                    "op_impl": "torch",
                    "cache_type": "paged",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()
    Backend.cache_managers = [
        {
            "main": PagedKVCacheManager(
                num_blocks=10,
                num_hot_req=10,
                max_seq_len=1024,
                dp_rank=0,
                block_size=512,
            )
        }
    ]

    tasks = []
    for i in range(9):
        req = UserRequest.create_mock(
            input_len=10, request_id=f"req_{i}", enable_thinking=False
        )
        task = Task(f"{req.request_id}", req)
        tasks.append(task)

    TaskPool.add(tasks[0])
    TaskPool.add(tasks[1])
    TaskPool.add(tasks[2])
    TaskPool.add(tasks[3])
    TaskPool.add(tasks[4])
    TaskPool.add(tasks[5])
    TaskPool.add(tasks[6])
    TaskPool.add(tasks[7])
    TaskPool.add(tasks[8])

    scheduler = Scheduler(
        4,
        4,
        4,
        "prefill_first",
        cache_manager_dict=Backend.cache_managers[0],
        num_scheduler_groups=1,
    )

    scheduler.prepare_for_schedule()
    batch1_ids = scheduler.schedule()
    assert sorted(batch1_ids) == sorted(["req_0", "req_1", "req_2", "req_3"])

    # Now req_[0-3] are decoding
    tasks[0].consume_req_tokens()
    tasks[1].consume_req_tokens()
    tasks[2].consume_req_tokens()
    tasks[3].consume_req_tokens()
    scheduler.update(batch1_ids)

    # No to schedule req_[4-8] although they are prefill (higher priority),
    # because reaching max_running_tasks=4
    scheduler.prepare_for_schedule()
    batch3_ids = scheduler.schedule()
    assert sorted(batch3_ids) == sorted(["req_0", "req_1", "req_2", "req_3"])
    scheduler.update(batch3_ids)


def test_single_prompt_seq_bigger_than_scheduler_capacity():
    """test when single prompt length is bigger than scheduler capacity, which equals NUM_BLOCKS*BLOCK_SIZE"""
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 2048,
                    "op_impl": "torch",
                    "cache_type": "paged",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()

    NUM_BLOCKS = 2
    BLOCK_SIZE = 512
    Backend.cache_managers = [
        {
            "main": PagedKVCacheManager(
                num_blocks=NUM_BLOCKS,
                num_hot_req=2,
                max_seq_len=2048,
                dp_rank=0,
                block_size=BLOCK_SIZE,
            )
        }
    ]  # kv_cache capacity = 1024

    req = UserRequest.create_mock(
        input_len=NUM_BLOCKS * BLOCK_SIZE + 1,
        request_id=f"req_0",
        enable_thinking=False,
    )
    task = Task(f"{req.request_id}", req)
    TaskPool.add(task)

    scheduler = Scheduler(
        100,
        4,
        2,
        "request_preset,prefill_first",
        cache_manager_dict=Backend.cache_managers[0],
        num_scheduler_groups=1,
    )
    scheduler.prepare_for_schedule()
    task_ids = scheduler.schedule()
    # The task should be terminated, so it should be removed from TaskPool
    assert task.task_id not in TaskPool.pool
    assert task_ids == []
    scheduler.cache_manager_dict["main"].finalize_metadata_all_decode(task)


def test_single_decode_prompt_seq_bigger_than_kvcache_capacity():
    """test when single task's prefix length(prompt length + decoded tokens length)
    is bigger than scheduler capacity(NUM_BLOCKS*BLOCK_SIZE).
    """
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 1024000,  # Larger than kv_cache capacity
                    "op_impl": "torch",
                    "cache_type": "paged",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()

    NUM_BLOCKS = 2
    BLOCK_SIZE = 512
    DIFF = 5  # decode steps that fit before exceeding the 2-block capacity

    Backend.cache_managers = [
        {
            "main": PagedKVCacheManager(
                num_blocks=NUM_BLOCKS,
                num_hot_req=2,
                max_seq_len=1024000,
                dp_rank=0,
                block_size=512,
            )
        }
    ]  # kv_cache capacity = 1024

    Backend.executor = MockExecutor()

    req = UserRequest.create_mock(
        input_len=NUM_BLOCKS * BLOCK_SIZE
        - DIFF,  # decode prop = cached_seq_len + mtp_size (= synced, mtp_size=1)
        request_id=f"req_0",
        enable_thinking=False,
    )
    task = Task(f"{req.request_id}", req)
    TaskPool.add(task)

    scheduler = Scheduler(
        100,
        4,
        2,
        "prefill_first",
        cache_manager_dict=Backend.cache_managers[0],
        num_scheduler_groups=1,
    )
    scheduler.prepare_for_schedule()
    task_ids = scheduler.schedule()
    task.consume_req_tokens()
    task.prefix_tokens.append(1)
    scheduler.update(task_ids)

    for step in range(DIFF):
        scheduler.prepare_for_schedule()
        task_ids = scheduler.schedule()
        assert task_ids == ["req_0"]
        task.prefix_tokens.append(1)
        scheduler.update(task_ids)

    scheduler.prepare_for_schedule()
    task_ids = scheduler.schedule()
    # The task should be terminated when it exceeds capacity
    assert task.task_id not in TaskPool.pool
    assert task_ids == []
    scheduler.cache_manager_dict["main"].finalize_metadata_all_decode(task)


def test_evict_task():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 5123,
                    "cache_type": "paged",
                    "op_impl": "torch",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()

    NUM_BLOCKS = 4
    BLOCK_SIZE = 512
    DECODE_NUM_TASKS = 4

    Backend.executor = MockExecutor()

    Backend.cache_managers = [
        {
            "main": PagedKVCacheManager(
                num_blocks=NUM_BLOCKS,
                num_hot_req=4,
                max_seq_len=5123,
                dp_rank=0,
                block_size=BLOCK_SIZE,
            )
        }
    ]  # kv_cache capacity = 5120

    main_manager = Backend.cache_managers[0]["main"]
    scheduler = Scheduler(
        100,
        4,
        DECODE_NUM_TASKS,
        "prefill_first,fcfs",
        cache_manager_dict=Backend.cache_managers[0],
        num_scheduler_groups=1,
    )

    Backend.tokenizer = MockTokenizer()
    tasks = []
    task_ids = []
    assert len(TaskPool.pool) == 0

    # add 4 decoding tasks into TaskPool, allocate kv_cache for them according to their prefix length
    for i in range(NUM_BLOCKS):
        req = UserRequest.create_mock(
            input_len=(
                BLOCK_SIZE if i != 3 else BLOCK_SIZE * 2
            ),  # prompt_lens: [BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, 2*BLOCK_SIZE]
            request_id=f"req_{i}",
            enable_thinking=False,
        )
        task = Task(f"{req.request_id}", req)
        tasks.append(task)
        task_ids.append(task.task_id)
        TaskPool.add(task)  # pool: ['req_0', 'req_1', 'req_2', 'req_3']

        task.dp_rank = 0
        main_manager.num_cached_blocks(task) == 0
        task.set_prefill_chunk_size_for_one_step(BLOCK_SIZE)
        scheduler._prepare_prefill_metadata(task, cached_len=0)
        task.consume_req_tokens()
        if i != 3:
            task.prefix_tokens.append(1)

    # TaskPool: ['req_0':Decode, 'req_1':Decode, 'req_2':Decode, 'req_3':Prefill]
    # num_free_blocks: 0
    # evict low priority tasks('req_2':Decode, 'req_3':Prefill) when cache manager has no more blocks for decoding
    req_2_prefix_tokens = tasks[-2].prefix_tokens
    req_3_prefix_tokens = tasks[-1].prefix_tokens

    assert (
        scheduler.kvcache_block_threshold
        == Backend.cache_managers[0]["main"].num_blocks
    )
    scheduler.prepare_for_schedule()
    task_ids = scheduler.schedule()
    scheduler.update(task_ids)
    assert (
        scheduler.kvcache_block_threshold
        == (Backend.cache_managers[0]["main"].num_blocks // 2) // 2
    )
    assert tasks[-1].task_type == TaskType.Prefill
    assert tasks[-2].task_type == TaskType.Prefill

    # TaskPool: ['req_0', 'req_1', 'req_2':Prefill, 'req_3':Prefill]
    # num_free_blocks: 0
    # evicted tasks will not be rescheduled in the short term due to the congestion control
    scheduler.prepare_for_schedule()
    task_ids = scheduler.schedule()
    assert task_ids == [
        "req_0",
        "req_1",
    ]  # req_2 or req_3 will not be rescheduled before other decoding tasks release kv cache blocks

    # two tasks finishes decoding
    for i in range(2):
        task = TaskPool.pool[f"req_{i}"]
        task.next_tokens = [2]
        task.num_new_tokens = 1
        task.set_stopped()
    task_ids = [task.task_id for task in tasks]
    removed_task_ids = scheduler.update(task_ids)
    assert len(removed_task_ids) == 2
    assert len(TaskPool.pool) == 2
    assert (
        scheduler.kvcache_block_threshold
        == Backend.cache_managers[0]["main"].num_blocks
    )

    # TaskPool: ['req_2':Prefill, 'req_3':Prefill]
    # num_free_blocks: 4
    scheduler.prepare_for_schedule()
    task_ids = scheduler.schedule()
    assert len(task_ids) == 2
    assert TaskPool.pool[task_ids[-2]].prefix_tokens == req_2_prefix_tokens
    assert TaskPool.pool[task_ids[-1]].prefix_tokens == req_3_prefix_tokens


def test_scheduler_group():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 1024,
                    "op_impl": "torch",
                    "cache_type": "paged",
                    "pp_size": 2,
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()

    Backend.cache_managers = [
        {
            "main": PagedKVCacheManager(
                num_blocks=100,
                num_hot_req=100,
                max_seq_len=1024,
                dp_rank=0,
                block_size=512,
            )
        }
    ]
    Backend.tokenizer = MockTokenizer()

    scheduler = Scheduler(
        100,
        4,
        4,
        "prefill_first",
        cache_manager_dict=Backend.cache_managers[0],
        num_scheduler_groups=2,
    )

    tasks = []
    for i in range(9):
        req = UserRequest.create_mock(
            input_len=10, request_id=f"req_{i}", enable_thinking=False
        )
        task = Task(f"{req.request_id}", req)
        tasks.append(task)

    # 让task_2, task_5为decode状态
    for task in [tasks[2], tasks[5]]:
        task.dp_rank = 0
        scheduler.cache_manager_dict["main"].num_cached_blocks(task) == 0
        task.set_prefill_chunk_size_for_one_step(task.prefix_tokens_len)
        scheduler._prepare_prefill_metadata(task, cached_len=0)
        task.consume_req_tokens()

    # Add 4 tasks
    TaskPool.add(tasks[7])
    TaskPool.add(tasks[2])
    TaskPool.add(tasks[1])
    TaskPool.add(tasks[5])

    # TaskPool: ['req_7', 'req_2', 'req_1', 'req_5']
    # sgroup head at: 0, empty sgroup: [0, 1]
    scheduler.prepare_for_schedule()
    batch1_ids = scheduler.schedule()
    assert batch1_ids == [
        "req_7",
        "req_1",
    ]  # scheduler prefill tasks, num_tasks <= prefill_mbs == 4

    # 在下一次调度前，executor.step中会更新task.consumed_req_tokens, 此处需模拟executor中的更新, cache_managers和scheduler依赖此值
    for task_id in batch1_ids:
        TaskPool.pool[task_id].consume_req_tokens()

    # TaskPool: {'req_7':waiting, 'req_2', 'req_1':waiting, 'req_5'}
    # sgroup head at: 1, empty sgroup: [0]
    scheduler.prepare_for_schedule()
    batch2_ids = scheduler.schedule()
    assert batch2_ids == [
        "req_2",
        "req_5",
    ]  # scheduler decode tasks, num_tasks <=decode_mbs == 4

    # 在下一次调度前，executor.step中会更新task.consumed_req_tokens, 此处需模拟executor中的更新,  cache_managers和scheduler依赖此值
    for task_id in batch2_ids:
        TaskPool.pool[task_id].consume_req_tokens()

    # Add another 5 decode tasks
    for i in [3, 8, 0, 4, 6]:
        TaskPool.add(tasks[i])
        tasks[i].dp_rank = 0
        assert scheduler.cache_manager_dict["main"].num_cached_blocks(tasks[i]) == 0
        tasks[i].set_prefill_chunk_size_for_one_step(tasks[i].prefix_tokens_len)
        scheduler._prepare_prefill_metadata(tasks[i], cached_len=0)
        tasks[i].consume_req_tokens()
        assert tasks[i].task_type == TaskType.Decode

    # sgroup head at: 0, empty sgroup: []
    scheduler.update(batch1_ids)
    assert len(scheduler.sgroup_list._sgroup_list[1]) == 0

    # TaskPool: ['req_7', 'req_2':waiting, 'req_1', 'req_5':waiting, 'req_3', 'req_8', 'req_0', 'req_4', 'req_6']
    # sgroup head at: 0, empty sgroup: [1]
    scheduler.prepare_for_schedule()
    batch3_ids = scheduler.schedule()
    assert batch3_ids == ["req_7", "req_1", "req_3", "req_8"]

    # Set all tasks in scheduler_group_1 are unwait, release scheduler_group_1
    for task_id in batch2_ids:
        TaskPool.pool[task_id].num_new_tokens = 1025
        TaskPool.pool[task_id].next_tokens = [2]
        TaskPool.pool[task_id].task_type = TaskType.Decode
        TaskPool.pool[task_id].set_stopped()
    # sgroup head at: 1, empty sgroup: []
    scheduler.update(batch2_ids)

    # TaskPool: TaskPool: ['req_0', 'req_4', 'req_6']
    # sgroup head at: 1, empty sgroup: [0]
    # sgroup_0 release earlier than sgroup_1, so it will be scheduled earlier than sgroup_1
    scheduler.prepare_for_schedule()
    batch4_ids = scheduler.schedule()
    assert batch4_ids == ["req_0", "req_4", "req_6"]
    # remove tasks in scheduler_group_0, release scheduler_group_0
    for task_id in batch3_ids:
        TaskPool.pool[task_id].num_new_tokens = 1025
        TaskPool.pool[task_id].next_tokens = [2]
        TaskPool.pool[task_id].task_type = TaskType.Decode
        TaskPool.pool[task_id].set_stopped()
    # sgroup head at: 0, empty sgroup: []
    scheduler.update(batch3_ids)

    for task_id in batch4_ids:
        TaskPool.pool[task_id].num_new_tokens = 1025
        TaskPool.pool[task_id].next_tokens = [2]
        TaskPool.pool[task_id].task_type = TaskType.Decode
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch4_ids)

    # TaskPool: []
    scheduler.prepare_for_schedule()
    empty_ids = scheduler.schedule()
    assert len(empty_ids) == 0


def test_slot_group_skew():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 1024,
                    "max_batch_size": 8,
                    "op_impl": "torch",
                    "cache_type": "skew",
                    "pp_size": 2,
                    "dp_size": 1,
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    infer_args = get_global_args().infer
    set_slot_handle(
        infer_args.max_batch_size,
        infer_args.pp_size,
    )

    TaskPool.reset()
    Backend.cache_managers = None
    Backend.tokenizer = MockTokenizer()

    tasks = []
    for i in range(9):
        req = UserRequest.create_mock(
            input_len=10, request_id=f"req_{i}", enable_thinking=False
        )
        task = Task(f"{req.request_id}", req)
        tasks.append(task)

    # Set 3 decode tasks: 2,5,6
    tasks[2].consume_req_tokens()  # Decode
    tasks[5].consume_req_tokens()
    tasks[6].consume_req_tokens()

    # Add 4 tasks
    TaskPool.add(tasks[7])
    TaskPool.add(tasks[2])
    TaskPool.add(tasks[1])
    TaskPool.add(tasks[5])

    # skewScheduler's prefill_mbs == decode_mbs == 4
    scheduler = SkewScheduler(
        infer_args.max_batch_size,
        cache_manager_dict=None,
        scheduler_type="request_preset,prefill_first",
        prefill_chunk_size=None,
    )

    # TaskPool: ['req_7', 'req_2', 'req_1', 'req_5']
    # slot_group: [[], []], sgroup head at: 0
    scheduler.prepare_for_schedule()
    batch1_ids = scheduler.schedule()
    assert batch1_ids == [
        "req_7",
        "req_1",
    ]  # scheduler prefill tasks, num_tasks <= prefill_mbs == 4

    # TaskPool: {'req_7':waiting, 'req_2', 'req_1':waiting, 'req_5'}
    # slot_group: [[], ['req_7', 'req_1']], sgroup head at: 1
    scheduler.prepare_for_schedule()
    batch2_ids = scheduler.schedule()
    assert batch2_ids == [
        "req_2",
        "req_5",
    ]  # scheduler decode tasks, num_tasks <=decode_mbs == 4

    # Add another 5 tasks
    TaskPool.add(tasks[3])
    TaskPool.add(tasks[8])
    TaskPool.add(tasks[0])
    TaskPool.add(tasks[4])
    TaskPool.add(tasks[6])

    # Set all tasks in scheduler_group_0 are unwait, release scheduler_group_0
    # slot_group: [['req_2', 'req_5'], ['req_7', 'req_1']], sgroup head at: 0
    scheduler.update(batch1_ids)

    # TaskPool: ['req_7', 'req_2':waiting, 'req_1', 'req_5':waiting, 'req_3', 'req_8', 'req_0', 'req_4', 'req_6']
    # slot_group: [['req_2', 'req_5'], []], sgroup head at: 0
    scheduler.prepare_for_schedule()
    batch3_ids = scheduler.schedule()
    assert batch3_ids == ["req_7", "req_1", "req_3", "req_8"]

    # Set all tasks in scheduler_group_1 are unwait, release scheduler_group_1
    for task_id in batch2_ids:
        TaskPool.pool[task_id].num_new_tokens = 1025
        TaskPool.pool[task_id].next_tokens = [2]
        TaskPool.pool[task_id].task_type = TaskType.Decode
        TaskPool.pool[task_id].set_stopped()
    # slot_group: [['req_2', 'req_5'], ['req_7', 'req_1', 'req_3', 'req_8']], sgroup head at: 1
    scheduler.update(batch2_ids)

    # TaskPool: TaskPool: ['req_0', 'req_4', 'req_6']
    # slot_group: [[], ['req_7', 'req_1', 'req_3', 'req_8']], sgroup head at: 1
    # sgroup_0 release earlier than sgroup_1, so it will be scheduled earlier than sgroup_1
    scheduler.prepare_for_schedule()
    batch4_ids = scheduler.schedule()
    assert batch4_ids == ["req_0", "req_4"]

    # remove tasks in scheduler_group_0, release scheduler_group_0
    for task_id in batch3_ids:
        TaskPool.pool[task_id].num_new_tokens = 1025
        TaskPool.pool[task_id].next_tokens = [2]
        TaskPool.pool[task_id].task_type = TaskType.Decode
        TaskPool.pool[task_id].set_stopped()
    # slot_group: [['req_0', 'req_4'], ['req_7', 'req_1', 'req_3', 'req_8']], sgroup head at: 0
    scheduler.update(batch3_ids)

    # TaskPool: ['req_0':waiting, 'req_4':waiting, 'req_6']
    # slot_group: [['req_0', 'req_4'], []], sgroup head at: 0
    scheduler.prepare_for_schedule()
    batch5_ids = scheduler.schedule()
    assert batch5_ids == ["req_6"]

    for task_id in batch4_ids + batch5_ids:
        TaskPool.pool[task_id].num_new_tokens = 1025
        TaskPool.pool[task_id].next_tokens = [2]
        TaskPool.pool[task_id].task_type = TaskType.Decode
        TaskPool.pool[task_id].set_stopped()
    scheduler.update(batch4_ids)
    scheduler.update(batch5_ids)

    # TaskPool: []
    scheduler.prepare_for_schedule()
    empty_ids = scheduler.schedule()
    assert len(empty_ids) == 0


def test_skew_full_slot_group_of_decode_keeps_scheduling():
    """A slot group that is full of Decode tasks must keep scheduling.

    Regression for the CI `test_tool_call` hang: `schedule()` used to pick the
    batch by slicing the slot group at the first Prefill, which assumes the
    group always keeps a "Decodes first, Prefills last" order.  A group full of
    Decode tasks therefore produced an empty slice when the highest-priority
    request was a Prefill, `schedule()` returned [] on every step, the group
    never drained and every request stalled forever (0 tokens/s, KV cache fully
    occupied, no evictions, no error).
    """
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 4096,
                    "max_batch_size": 4,
                    "op_impl": "torch",
                    "cache_type": "skew",
                    "pp_size": 1,
                    "dp_size": 1,
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    infer_args = get_global_args().infer
    set_slot_handle(
        infer_args.max_batch_size,
        infer_args.pp_size,
    )

    TaskPool.reset()
    Backend.cache_managers = None
    Backend.tokenizer = MockTokenizer()

    decode_task_ids = []
    for i in range(infer_args.max_batch_size):
        req = UserRequest.create_mock(
            input_len=1000, request_id=f"dec_{i}", enable_thinking=False
        )
        task = Task(f"{req.request_id}", req)
        task.consume_req_tokens()  # prefill done -> Decode
        assert task.task_type == TaskType.Decode
        TaskPool.add(task)
        decode_task_ids.append(task.task_id)

    scheduler = SkewScheduler(
        infer_args.max_batch_size,
        cache_manager_dict=None,
        scheduler_type="request_preset,prefill_first,fcfs",
        prefill_chunk_size=4096,
    )

    scheduler.prepare_for_schedule()
    batch_ids = scheduler.schedule()
    assert sorted(batch_ids) == sorted(decode_task_ids)
    scheduler.update(batch_ids)

    # A new request arrives while the slot group is full of Decode tasks.
    req = UserRequest.create_mock(
        input_len=1000, request_id="pf_new", enable_thinking=False
    )
    prefill_task = Task(f"{req.request_id}", req)
    assert prefill_task.task_type == TaskType.Prefill
    TaskPool.add(prefill_task)

    # The slot group cannot admit the new Prefill yet, but it must keep serving
    # its Decode members instead of idling forever.
    for _ in range(5):
        scheduler.prepare_for_schedule()
        batch_ids = scheduler.schedule()
        assert sorted(batch_ids) == sorted(decode_task_ids)

    # Once a Decode member finishes, its slot frees up and the waiting Prefill
    # is admitted.
    TaskPool.pool[decode_task_ids[0]].set_stopped()
    scheduler.update(list(TaskPool.id_list))

    scheduler.prepare_for_schedule()
    batch_ids = scheduler.schedule()
    assert batch_ids == [prefill_task.task_id]


def _is_contiguous_run(group: list[str], batch: list[str]) -> bool:
    """batch 是否为 group 中从某个位置开始的连续一段。"""
    if not batch:
        return True
    try:
        start = group.index(batch[0])
    except ValueError:
        return False
    return group[start : start + len(batch)] == batch


def test_skew_interleaved_slot_group_keeps_batch_contiguous():
    """Slot groups can interleave types, so the batch must be a contiguous run.

    Dense (skew) KV cache addresses rows by the position inside the batch
    (`DenseKVCache._prepare_cache` takes `[start_pos, start_pos + len(batch))`,
    with `start_pos` = the slot group's first slot for Decode and
    `req2slot[batch[0]]` for Prefill), so a type-selected batch with a hole
    would silently read/write the wrong rows.  A removal swaps the last member
    into the freed position, which can put a Prefill in front of Decode
    members -- that is the state built here.
    """
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 4096,
                    "max_batch_size": 4,
                    "op_impl": "torch",
                    "cache_type": "skew",
                    "pp_size": 1,
                    "dp_size": 1,
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    infer_args = get_global_args().infer
    set_slot_handle(
        infer_args.max_batch_size,
        infer_args.pp_size,
    )

    TaskPool.reset()
    Backend.cache_managers = None
    Backend.tokenizer = MockTokenizer()

    def add_task(name: str, prefill_done: bool) -> Task:
        req = UserRequest.create_mock(
            input_len=1000, request_id=name, enable_thinking=False
        )
        task = Task(f"{req.request_id}", req)
        if prefill_done:
            task.consume_req_tokens()
            assert task.task_type == TaskType.Decode
        else:
            assert task.task_type == TaskType.Prefill
        TaskPool.add(task)
        return task

    scheduler = SkewScheduler(
        infer_args.max_batch_size,
        cache_manager_dict=None,
        scheduler_type="request_preset,prefill_first,fcfs",
        prefill_chunk_size=4096,
    )

    # No Prefill waiting: the slot group is filled with Decode members only.
    dec_a = add_task("dec_a", prefill_done=True)
    dec_b = add_task("dec_b", prefill_done=True)
    scheduler.prepare_for_schedule()
    batch_ids = scheduler.schedule()
    assert sorted(batch_ids) == sorted([dec_a.task_id, dec_b.task_id])
    scheduler.update(batch_ids)

    # Two requests arrive: they join the group's free capacity at the tail.
    pf_c = add_task("pf_c", prefill_done=False)
    pf_d = add_task("pf_d", prefill_done=False)
    scheduler.prepare_for_schedule()
    batch_ids = scheduler.schedule()
    assert sorted(batch_ids) == sorted([pf_c.task_id, pf_d.task_id])
    scheduler.update(batch_ids)

    group = scheduler.sgroup_list.get_current_sgroup_all_tasks()
    assert sorted(group) == sorted(
        [dec_a.task_id, dec_b.task_id, pf_c.task_id, pf_d.task_id]
    )

    # dec_a finishes: the removal swaps the group's last member (a Prefill) into
    # its place, so the group is no longer "Decodes first, Prefills last".
    dec_a.set_stopped()
    scheduler.update(list(TaskPool.id_list))
    group = scheduler.sgroup_list.get_current_sgroup_all_tasks()
    assert sorted(group) == sorted([dec_b.task_id, pf_c.task_id, pf_d.task_id])
    assert TaskPool.pool[group[0]].task_type == TaskType.Prefill

    # Both types allowed (the `dp_size == 1` path): the Prefill run stops at the
    # first Decode member instead of selecting a hole-riddled batch.
    for _ in range(3):
        scheduler.prepare_for_schedule()
        batch_ids = scheduler.schedule()
        assert batch_ids, "schedule() must keep making progress"
        assert _is_contiguous_run(
            scheduler.sgroup_list.get_current_sgroup_all_tasks(), batch_ids
        ), (group, batch_ids)

    # A single-type pass (the multi-DP schedule loop) never steals the other
    # type: it returns [] here and the sibling pass runs the group instead.
    scheduler.prepare_for_schedule()
    assert scheduler.schedule(strict_allowed_task_type={TaskType.Decode}) == []
    scheduler.prepare_for_schedule()
    assert scheduler.schedule(strict_allowed_task_type={TaskType.Prefill}) == [group[0]]


def test_pp_chunked_prefill():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 1024,
                    "op_impl": "torch",
                    "cache_type": "paged",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()
    Backend.cache_managers = [
        {
            "main": PagedKVCacheManager(
                num_blocks=10000,
                num_hot_req=10000,
                max_seq_len=1024,
                dp_rank=0,
                block_size=5120,
            )
        }
    ]

    Backend.executor = MockExecutor()

    for i in range(5):
        req = UserRequest.create_mock(
            input_len=192, request_id=f"req_{i}", enable_thinking=False
        )
        task = Task(f"{req.request_id}", req)
        TaskPool.add(task)

    for i in range(5):
        req = UserRequest.create_mock(
            input_len=96, request_id=f"req_{i + 5}", enable_thinking=False
        )
        task = Task(f"{req.request_id}", req)
        TaskPool.add(task)

    pp_size = 3
    scheduler = Scheduler(
        100,
        12,
        12,
        "prefill_first,fifo",
        cache_manager_dict=Backend.cache_managers[0],
        num_scheduler_groups=pp_size,
        prefill_chunk_size=200,
    )

    expected_batch_ids_list = [
        # req_0: 0->192 (done). req_1: 0->8.
        ["req_0", "req_1"],  # Group A
        # We don't have to wait before req_1 finishes all stages before scheduling
        # req_1 again, because the only dependency among prefill chunks of a single
        # request is the KV cache, which lives on local stages.
        #
        # req_1: 8->192 (done). req_2: 0->16.
        ["req_1", "req_2"],  # Group B
        # req_2: 16->192 (done). req_3: 0->24.
        ["req_2", "req_3"],  # Group C
        # req_3: 24->192 (done). req_4: 0->32.
        ["req_3", "req_4"],  # Group A
        # req_4: 32->192 (done). req_5: 0->40.
        ["req_4", "req_5"],  # Group B
        # req_5: 40->96 (done). req_6: 0->96 (done). req_7: 0->48.
        ["req_5", "req_6", "req_7"],  # Group C
        # req_7: 48->96 (done). req_8: 0->96 (done). req_9: 0->56.
        ["req_7", "req_8", "req_9"],  # Group A
        # req_9: 56->96 (done)
        ["req_9"],  # Group B
    ]

    batch_ids_list = []
    for i in range(len(expected_batch_ids_list)):
        scheduler.prepare_for_schedule()
        batch_ids = scheduler.schedule()
        assert batch_ids == expected_batch_ids_list[i]
        batch_ids_list.append(batch_ids)

        # `consume_req_tokens` is called after the local PP stage's computation
        # completes
        for task_id in batch_ids:
            TaskPool.pool[task_id].consume_req_tokens()

        # `scheduler.update` is called after all PP stages' computation completes
        if i - pp_size + 1 >= 0:
            scheduler.update(batch_ids_list[i - pp_size + 1])
    for i in range(
        len(expected_batch_ids_list) - pp_size + 1, len(expected_batch_ids_list)
    ):
        scheduler.update(batch_ids_list[i])


def test_auto_current_group_decode_limit_distributes_requests_across_pp_groups():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 1024,
                    "op_impl": "torch",
                    "cache_type": "paged",
                    "pp_size": 4,
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()
    Backend.cache_managers = [
        {
            "main": PagedKVCacheManager(
                num_blocks=100,
                num_hot_req=100,
                max_seq_len=1024,
                dp_rank=0,
                block_size=512,
            )
        }
    ]
    scheduler = Scheduler(
        max_running_tasks=100,
        prefill_num_tasks=3,
        decode_num_tasks=3,
        scheduler_type="prefill_first",
        cache_manager_dict=Backend.cache_managers[0],
        num_scheduler_groups=4,
        auto_decode_num_tasks=True,
    )

    candidate_task_ids = set()
    for i in range(10):
        req = UserRequest.create_mock(
            input_len=10, request_id=f"req_{i}", enable_thinking=False
        )
        task = Task(req.request_id, req)
        task.task_type = TaskType.Decode
        task.dp_rank = 0
        TaskPool.add(task)
        candidate_task_ids.add(task.task_id)

    for sgroup_id, expected in enumerate([3, 3, 2, 2]):
        scheduler.sgroup_list.current_sgroup_id = sgroup_id
        assert (
            scheduler._get_current_group_decode_limit(len(candidate_task_ids))
            == expected
        )

    other_dp_req = UserRequest.create_mock(
        input_len=10, request_id="other_dp", enable_thinking=False
    )
    other_dp_task = Task(other_dp_req.request_id, other_dp_req)
    other_dp_task.task_type = TaskType.Decode
    other_dp_task.status = TaskStatus.Waiting
    other_dp_task.dp_rank = 1
    TaskPool.add(other_dp_task)
    scheduler.sgroup_list.current_sgroup_id = 0
    assert scheduler._get_current_group_decode_limit(len(candidate_task_ids)) == 3
    scheduler.sgroup_list.current_sgroup_id = 3
    assert scheduler._get_current_group_decode_limit(1) == 1


def test_prepare_prefill_metadata_multi_cache_managers():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 2048,
                    "cache_type": "paged",
                    "op_impl": "torch",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )

    main = PagedKVCacheManager(
        num_hot_req=8,
        max_seq_len=2048,
        dp_rank=0,
        block_size=128,
        num_blocks=16,
        enable_prefix_caching=True,
    )
    indexer = PagedKVCacheManager(
        num_hot_req=8,
        max_seq_len=2048,
        dp_rank=0,
        block_size=64,
        num_blocks=32,
        enable_prefix_caching=True,
    )
    scheduler = Scheduler(
        100,
        12,
        12,
        "prefill_first",
        cache_manager_dict={"main": main, "indexer": indexer},
        num_scheduler_groups=1,
        prefill_chunk_size=20000,
    )

    task0 = Task("req_prefill_0", UserRequest.create_mock(512, "req_prefill_0"))

    for manager in (main, indexer):
        assert manager.num_cached_blocks(task0) == 0
    task0.set_prefill_chunk_size_for_one_step(128)

    scheduler._prepare_prefill_metadata(task0, cached_len=0)
    task0.consume_req_tokens()

    assert len(task0.new_cache_ids["main"]) == 1
    assert len(task0.new_cache_ids["indexer"]) == 2
    assert task0.inc_hit_tokens == 0
    assert task0.consumed_req_tokens == 128
    assert task0.cached_seq_len == 128

    # 测试task1的prompt被main和indexer manager全部击中
    task1 = Task("req_prefill_1", UserRequest.create_mock(128, "req_prefill_1"))
    assert main.num_cached_blocks(task1) == 1
    assert indexer.num_cached_blocks(task1) == 2

    num_cached_tokens = scheduler._num_prefill_cached_tokens(task1)
    assert num_cached_tokens == task1.prefix_tokens_len
    task1.set_prefill_chunk_size_for_one_step(1)
    scheduler._prepare_prefill_metadata(task1, cached_len=num_cached_tokens)

    assert len(task1.new_cache_ids["main"]) == 1
    assert len(task1.new_cache_ids["indexer"]) == 2
    assert task1.inc_hit_tokens == 127
    assert task1.req.num_hit_tokens == 127
    assert task1.consumed_req_tokens == 127
    assert task1.prefill_chunk_size == 1

    # 测试test1的prepare_decode_metadata过程
    task1.consume_req_tokens()
    task1.prefix_tokens.append(1)
    assert task1.task_type == TaskType.Decode
    assert task1.prefix_tokens_len == 129
    assert task1.cached_seq_len == 128

    assert main.task_to_cache_ids[task1.task_id] == {0}
    assert indexer.task_to_cache_ids[task1.task_id] == {0, 1}
    scheduler._prepare_decode_metadata(task1)
    assert len(task1.new_cache_ids["main"]) == 1
    assert len(task1.new_cache_ids["indexer"]) == 1


def test_check_prefill_capacity_requires_all_cache_managers():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 2048,
                    "cache_type": "paged",
                    "op_impl": "torch",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    task = Task("req_capacity", UserRequest.create_mock(1024, "req_capacity"))
    task.set_prefill_chunk_size_for_one_step(256)

    # main manager has enough blocks, indexer manager does not.
    main = PagedKVCacheManager(
        num_hot_req=4,
        max_seq_len=2048,
        dp_rank=0,
        block_size=256,
        num_blocks=8,
        enable_prefix_caching=False,
    )
    indexer = PagedKVCacheManager(
        num_hot_req=4,
        max_seq_len=2048,
        dp_rank=0,
        block_size=128,
        num_blocks=10,
        enable_prefix_caching=False,
    )
    main.active_blocks = {i: object() for i in range(6)}
    indexer.active_blocks = {i: object() for i in range(9)}
    scheduler = Scheduler(
        100,
        12,
        12,
        "prefill_first",
        cache_manager_dict={"main": main, "indexer": indexer},
        num_scheduler_groups=1,
        prefill_chunk_size=20000,
    )
    scheduler.kvcache_block_threshold = 8
    from chitu.scheduler import KVCacheCapacityStatus

    assert (
        scheduler._check_prefill_capacity(task, cached_len=512)
        is KVCacheCapacityStatus.CONGESTED
    )


def test_check_prefill_capacity_exceeds_physical_blocks():
    from chitu.scheduler import KVCacheCapacityStatus

    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 2048,
                    "cache_type": "paged",
                    "op_impl": "torch",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    task = Task("req_exceeds", UserRequest.create_mock(4096, "req_exceeds"))
    task.set_prefill_chunk_size_for_one_step(4096)
    main = PagedKVCacheManager(
        num_hot_req=4,
        max_seq_len=2048,
        dp_rank=0,
        block_size=256,
        num_blocks=4,
        enable_prefix_caching=False,
    )
    scheduler = Scheduler(
        100,
        12,
        12,
        "prefill_first",
        cache_manager_dict={"main": main},
        num_scheduler_groups=1,
        prefill_chunk_size=20000,
    )
    scheduler.kvcache_block_threshold = 4
    assert (
        scheduler._check_prefill_capacity(task, cached_len=0)
        is KVCacheCapacityStatus.EXCEEDS_CAPACITY
    )


def test_check_decode_capacity_requires_all_cache_managers():
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 2048,
                    "cache_type": "paged",
                    "op_impl": "torch",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    task = Task(
        "req_decode_capacity", UserRequest.create_mock(400, "req_decode_capacity")
    )
    task.task_type = TaskType.Decode

    main = PagedKVCacheManager(
        num_blocks=10,
        num_hot_req=8,
        max_seq_len=2048,
        dp_rank=0,
        block_size=100,
        enable_prefix_caching=False,
    )
    main.active_blocks = {i: object() for i in range(5)}
    main.task_to_cache_ids[task.task_id] = {0, 1}
    indexer = PagedKVCacheManager(
        num_blocks=8,
        num_hot_req=8,
        max_seq_len=2048,
        dp_rank=0,
        block_size=128,
        enable_prefix_caching=False,
    )
    indexer.active_blocks = {i: object() for i in range(7)}
    indexer.task_to_cache_ids[task.task_id] = {0, 1}
    scheduler = Scheduler(
        100,
        12,
        12,
        "prefill_first",
        cache_manager_dict={"main": main, "indexer": indexer},
        num_scheduler_groups=1,
        prefill_chunk_size=20000,
    )

    from chitu.scheduler import KVCacheCapacityStatus

    assert scheduler._check_decode_capacity(task) is KVCacheCapacityStatus.CONGESTED


def _make_partial_prefill_task(
    scheduler: Scheduler,
    *,
    request_id: str,
    prompt_len: int,
    consumed: int,
) -> Task:
    """构造正在prefill的任务: 已consumed了部分prompt(consumed_req_tokens=consumed)、持有KV块、
    状态为AvailableForSchedule的Prefill任务。
    """
    req = UserRequest.create_mock(
        input_len=prompt_len,
        request_id=request_id,
    )
    task = Task(request_id, req)
    TaskPool.add(task)
    task.dp_rank = 0
    # Drive a single prefill chunk to allocate KV blocks for `consumed` tokens.
    task.set_prefill_chunk_size_for_one_step(consumed)
    scheduler._prepare_prefill_metadata(task, cached_len=0)
    task.consume_req_tokens()  # consumed_req_tokens = consumed, prefill_chunk_size=None
    assert task.task_type == TaskType.Prefill
    assert task.consumed_req_tokens == consumed
    return task


def test_schedule_prefill_tasks_eviction_breaks_deadlock():
    """模拟死锁场景：
    cache_manager容量=2*block，chunk=1*block，两个长为2-block的prompt各完成1个block长度处于
    在途返回状态，互相占块导致谁都长不到 prompt 末尾。
    期望:
    调度器逐出低优先级在途任务，高优先级任务在本轮就被调度出去，且阈值未被折半（让位式逐出不施加
    拥塞控制，避免临时拥塞变永久死锁）。
    """
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 4096,
                    "cache_type": "paged",
                    "op_impl": "torch",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()

    NUM_BLOCKS = 2
    BLOCK_SIZE = 1024
    Backend.executor = MockExecutor()
    Backend.tokenizer = MockTokenizer()
    Backend.cache_managers = [
        {
            "main": PagedKVCacheManager(
                num_blocks=NUM_BLOCKS,
                num_hot_req=4,
                max_seq_len=4096,
                dp_rank=0,
                block_size=BLOCK_SIZE,
                enable_prefix_caching=False,
            )
        }
    ]
    main = Backend.cache_managers[0]["main"]

    scheduler = Scheduler(
        max_running_tasks=4,
        prefill_num_tasks=4,
        decode_num_tasks=4,
        scheduler_type="prefill_first,fcfs",
        cache_manager_dict=Backend.cache_managers[0],
        num_scheduler_groups=1,
        prefill_chunk_size=BLOCK_SIZE,
    )
    initial_threshold = scheduler.kvcache_block_threshold

    # task1 arrives first, task2 after, both are 2-block prompts.
    # Both have already prefilled 1 block.
    task1 = _make_partial_prefill_task(
        scheduler, request_id="req_high", prompt_len=2 * BLOCK_SIZE, consumed=BLOCK_SIZE
    )
    task2 = _make_partial_prefill_task(
        scheduler, request_id="req_low", prompt_len=2 * BLOCK_SIZE, consumed=BLOCK_SIZE
    )
    # Both tasks now hold 1 KV block each; manager is full.
    assert len(main.task_to_cache_ids[task1.task_id]) == 1
    assert len(main.task_to_cache_ids[task2.task_id]) == 1
    assert main.num_active_blocks == NUM_BLOCKS

    scheduler.prepare_for_schedule()
    sched_ids = scheduler.schedule()

    # The high-priority task should be scheduled this very round (no empty schedule).
    assert sched_ids == [task1.task_id]
    # The low-priority in-flight task was evicted: rolled back to fresh prefill state,
    # its KV block freed.
    assert task2.task_id in TaskPool.pool  # not removed, just evicted
    assert task2.task_type == TaskType.Prefill
    assert task2.consumed_req_tokens == 0
    assert task2.task_id not in main.task_to_cache_ids
    # kvcache_block_threshold must not be halved — otherwise the freed capacity would be re-blocked and the task we
    # tried to unblock would still be congested next round.
    assert scheduler.kvcache_block_threshold == initial_threshold

    TaskPool.reset()


def test_prefill_capacity_reserves_for_inflight_prefill():
    """准入预留：当存在持有块的在途prefill任务时，新prefill任务的容量检查需为它们
    完成所需的容量预留，否则会被准入并触发互相占块的死锁。
    """
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 4096,
                    "cache_type": "paged",
                    "op_impl": "torch",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()

    NUM_BLOCKS = 2
    BLOCK_SIZE = 1024
    Backend.executor = MockExecutor()
    Backend.tokenizer = MockTokenizer()
    Backend.cache_managers = [
        {
            "main": PagedKVCacheManager(
                num_blocks=NUM_BLOCKS,
                num_hot_req=4,
                max_seq_len=4096,
                dp_rank=0,
                block_size=BLOCK_SIZE,
                enable_prefix_caching=False,
            )
        }
    ]
    main = Backend.cache_managers[0]["main"]

    scheduler = Scheduler(
        max_running_tasks=4,
        prefill_num_tasks=4,
        decode_num_tasks=4,
        scheduler_type="prefill_first,fcfs",
        cache_manager_dict=Backend.cache_managers[0],
        num_scheduler_groups=1,
        prefill_chunk_size=BLOCK_SIZE,
    )

    # An in-flight prefill holding 1 block, still needing 1 more block to finish.
    inflight = _make_partial_prefill_task(
        scheduler,
        request_id="req_inflight",
        prompt_len=2 * BLOCK_SIZE,
        consumed=BLOCK_SIZE,
    )

    # A new prefill candidate; manager has 1 free block, which would naively look
    # like enough room for 1 chunk — but reserving for the in-flight task should make
    # the new task be marked CONGESTED.
    new_task = Task("req_new", UserRequest.create_mock(2 * BLOCK_SIZE, "req_new"))
    new_task.set_prefill_chunk_size_for_one_step(BLOCK_SIZE)

    from chitu.scheduler import KVCacheCapacityStatus

    # need_reserve_capacity为True时，表示新prefill任务，需要考虑为正在prefill的任务预留容量，防止进入自锁状态
    assert (
        scheduler._check_prefill_capacity(
            new_task, cached_len=0, need_reserve_capacity=True
        )
        is KVCacheCapacityStatus.CONGESTED
    )

    # need_reserve_capacity为False时，表示非新prefill任务，容量足够（不扣除为正在prefill任务预留的容量）
    assert (
        scheduler._check_prefill_capacity(
            new_task, cached_len=0, need_reserve_capacity=False
        )
        is KVCacheCapacityStatus.OK
    )
    assert (
        scheduler._check_prefill_capacity(
            inflight, cached_len=BLOCK_SIZE, need_reserve_capacity=False
        )
        is KVCacheCapacityStatus.OK
    )

    TaskPool.reset()


def test_scheduler_rejects_ttft_expired_prefill_candidates(monkeypatch):
    now = [2000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 2048,
                    "op_impl": "torch",
                    "cache_type": "paged",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()
    Backend.cache_managers = [
        {
            "main": PagedKVCacheManager(
                num_blocks=100,
                num_hot_req=10,
                max_seq_len=2048,
                dp_rank=0,
                block_size=512,
            )
        }
    ]
    Backend.executor = MockExecutor()

    queued_reqs = []
    for i in range(8):
        req = UserRequest.create_mock(
            input_len=32, request_id=f"req_expired_{i}", enable_thinking=False
        )
        req.ttft_deadline_ts = now[0] + 0.01
        queued_reqs.append(req)
        TaskPool.add(Task(req.request_id, req))

    scheduler = Scheduler(
        max_running_tasks=100,
        prefill_num_tasks=8,
        decode_num_tasks=8,
        scheduler_type="prefill_first",
        cache_manager_dict=Backend.cache_managers[0],
        num_scheduler_groups=1,
    )

    now[0] += 1.0

    try:
        scheduler.prepare_for_schedule()
        assert scheduler.schedule() == []
        assert TaskPool.is_empty()
        for req in queued_reqs:
            assert req.finish_reason == "error"
            assert req.async_stream.error_message == "TTFT timeout"
    finally:
        TaskPool.reset()


# linear prefix caching（checkpoint_interval=C）对 prefill chunk 起点的约束
_LINEAR_C = 64
_MAIN_BLOCK_SIZE = 128
_CHUNK = 100  # prefill_chunk_size（故意不是 C 的倍数）
_PROMPT = 256  # 4 * C


def _build_linear_prefix_cache_scheduler():
    """main + 带 checkpoint 的 linear manager 的调度器（C = _LINEAR_C）。"""
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "max_top_k_samples": 50,
                    "max_seq_len": 2048,
                    "op_impl": "torch",
                    "cache_type": "paged",
                    "schedule_overlap": True,
                    "mtp_size": 1,
                    "prefill_chunk_size": _CHUNK,
                    "dp_size": 1,
                    "enable_prefix_caching": True,
                },
                "multi_inst": {
                    "n_insts": 1,
                    "inst_id": 0,
                    "role": "prefill_and_decode",
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    TaskPool.reset()
    main = PagedKVCacheManager(
        num_blocks=1000,
        num_hot_req=100,
        max_seq_len=2048,
        dp_rank=0,
        block_size=_MAIN_BLOCK_SIZE,
        enable_prefix_caching=True,
        manager_name="main",
    )
    linear = SingletonPagedKVCacheManager(
        num_blocks=1000,
        num_hot_req=100,
        max_seq_len=2048,
        dp_rank=0,
        mtp_size=1,
        enable_prefix_caching=True,
        block_size=_LINEAR_C,
        manager_name="linear",
        checkpoint_interval=_LINEAR_C,
    )
    managers = {"main": main, "linear": linear}
    Backend.cache_managers = [managers]
    Backend.executor = MockExecutor()

    scheduler = Scheduler(
        max_running_tasks=100,
        prefill_num_tasks=8,
        decode_num_tasks=8,
        scheduler_type="prefill_first",
        cache_manager_dict=managers,
        num_scheduler_groups=1,
        prefill_chunk_size=_CHUNK,
    )
    # 只有这个分支（warmup / mtp>1 / PD-prefill-only）会为「全命中」的任务真跑一步
    # prefill，从而走回退逻辑；warmup 是最好构造的一个
    scheduler.is_warmup_stage = True
    return scheduler


def _add_mock_task(name, prompt_len):
    req = UserRequest.create_mock(
        input_len=prompt_len, request_id=name, enable_thinking=False
    )
    task = Task(name, req)
    TaskPool.add(task)
    return task


def _step(scheduler, consume=True):
    """跑一轮 schedule；consume 表示把这些任务当作已执行完本 chunk。"""
    scheduler.prepare_for_schedule()
    task_ids = scheduler.schedule()
    if consume:
        for tid in task_ids:
            TaskPool.pool[tid].consume_req_tokens()
        scheduler.update(task_ids)
    return task_ids


def test_linear_full_hit_rollback_keeps_prefill_chunk_on_grid():
    """全命中任务回退出来的 chunk 不能比本轮剩下的 budget 还长。

    开了 linear prefix caching（checkpoint_interval=C）时每个 prefill chunk 要么是 k·C，
    要么是收尾的 < C 尾巴：算子把 state 写到哪一块 ckpt page 上是按「从 chunk 起点每 C 个
    token 数一个」算的，而 cache 是按 seq 绝对位置判定的，只有起点落在 C 网格上两者才对得
    上（否则 SingletonPagedKVCache._upd_ckpt_write_pages 直接 assert）。

    全命中的任务为了真跑一步 prefill 会退回上一个 checkpoint，把不足 C 的尾巴重算一遍。
    这条尾巴可能比本轮剩下的 budget 还长：这里 filler 先吃掉本轮 budget，只剩 _CHUNK - C
    = 36 < C，而回退尾巴是 C = 64。照旧往下走只会执行一个「起点在网格上、长度却不是 C 的
    整数倍、也不是收尾尾巴」的 chunk，于是下一次 chunk 的起点就落到网格外了。
    """
    scheduler = _build_linear_prefix_cache_scheduler()

    # 先把 prompt 算完并发布，让后面同 prompt 的任务能全命中
    task_a = _add_mock_task("A", _PROMPT)
    for _ in range(10):
        _step(scheduler)
        if task_a.task_type == TaskType.Decode:
            break
    assert task_a.consumed_req_tokens == _PROMPT

    # filler 先占满本轮 chunk budget，再插入与 A 同 prompt、必然全命中的 B
    filler = _add_mock_task("F", _CHUNK)
    task_b = _add_mock_task("B", _PROMPT)
    assert scheduler._num_prefill_cached_tokens(task_b) == _PROMPT

    scheduled = _step(scheduler)
    assert filler.task_id in scheduled
    # 回退尾巴（64）放不进本轮剩下的 budget（36），这一步就不该调度 B
    assert task_b.task_id not in scheduled
    assert task_b.consumed_req_tokens == 0
    assert filler.consumed_req_tokens % _LINEAR_C == 0

    # 下一轮 budget 重新给满，B 拿到正好一个 C 的 chunk，起点仍在网格上
    scheduled = _step(scheduler)
    assert task_b.task_id in scheduled
    assert task_b.consumed_req_tokens == _PROMPT
    assert task_b.consumed_req_tokens % _LINEAR_C == 0


def test_linear_prefill_chunks_always_land_on_checkpoint_grid():
    """一轮一轮跑下来，每个任务的 prefill 消费量都必须落在 C 的网格上。"""
    scheduler = _build_linear_prefix_cache_scheduler()

    tasks = [_add_mock_task(f"req_{i}", _PROMPT) for i in range(3)]
    for _step_index in range(12):
        scheduled = _step(scheduler)
        for task in tasks:
            assert task.consumed_req_tokens % _LINEAR_C == 0, (
                f"{task.task_id}: consumed={task.consumed_req_tokens} "
                f"is not a multiple of C={_LINEAR_C}"
            )
        if not scheduled:
            break

    for task in tasks:
        assert task.consumed_req_tokens == _PROMPT
