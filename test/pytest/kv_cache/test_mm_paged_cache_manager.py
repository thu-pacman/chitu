# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from chitu.kv_cache import (
    GlobalLocalMap,
    MMPagedKVCacheManager,
    MMRequestState,
    MMPagedKVCache,
)
from chitu.kv_cache.builders import _inject_multimodal_cache
from chitu.kv_cache.manager_names import (
    MAIN_CACHE_NAME,
    MULTIMODAL_CACHE_NAME,
    NON_TRANSFERABLE_CACHE_NAMES,
    TRANSFERABLE_CACHE_NAMES,
)
from chitu.models.model_glm5_next import TransformerGLM5Next
from chitu.models.model_kimi_k3 import TransformerKimiK3
from chitu.models.mm_cache_mixin_qwen_vl import QwenVLMmCacheCoreMixin


def test_identical_image_reuses_pages_and_refcount_keeps_them_alive():
    manager = MMPagedKVCacheManager(num_blocks=4, block_size=4)

    first, first_needs_encode = manager.acquire_shared_image("image-a", 6, False)
    manager.mark_image_ready(first)
    assert first_needs_encode is True
    assert len(first.page_ids) == 2

    second, second_needs_encode = manager.acquire_shared_image("image-a", 6, False)
    assert second_needs_encode is False
    assert second is first
    assert first.active_cnt == 2

    manager.release_image(first)
    assert first.active_cnt == 1
    assert not manager.idle_images

    manager.release_image(second)
    assert first.active_cnt == 0
    assert manager.idle_images["image-a"] is first
    assert manager.stats()["free_pages"] == 2


def test_idle_image_is_evicted_only_when_pages_are_needed():
    manager = MMPagedKVCacheManager(num_blocks=2, block_size=4)

    image_a, _ = manager.acquire_shared_image("image-a", 4, False)
    manager.mark_image_ready(image_a)
    manager.release_image(image_a)
    assert "image-a" in manager.image_runtime_pool

    image_b, _ = manager.acquire_shared_image("image-b", 8, False)

    assert "image-a" not in manager.image_runtime_pool
    assert manager.stats()["evictions"] == 1
    assert sorted(image_b.page_ids) == [0, 1]


def test_active_image_is_never_evicted():
    manager = MMPagedKVCacheManager(num_blocks=1, block_size=4)

    image_a, _ = manager.acquire_shared_image("image-a", 4, False)
    manager.mark_image_ready(image_a)

    with pytest.raises(RuntimeError, match="all 1 pages are referenced"):
        manager.acquire_shared_image("image-b", 4, False)


def test_private_image_uses_request_owned_pages():
    manager = MMPagedKVCacheManager(num_blocks=4, block_size=4)

    private = manager.acquire_private_image(5, False)
    manager.mark_image_ready(private)
    manager.release_image(private)

    assert private.active_cnt == 0
    assert private.mm_hash.startswith("__private__:")
    assert private.is_private
    assert private.mm_hash not in manager.image_runtime_pool
    assert private.mm_hash not in manager.idle_images
    assert len(manager.free_page_ids) == manager.num_blocks


def test_request_physical_mapping_handles_page_padding():
    cache = object.__new__(MMPagedKVCache)
    cache.block_size = 4
    cache.request_states = {}
    cache.mm_cache_manager = MMPagedKVCacheManager(num_blocks=4, block_size=4)

    runtime, _ = cache.mm_cache_manager.acquire_shared_image("image-a", 6, False)
    cache._attach_image_pages("req", runtime)

    assert cache.request_states["req"].flat_indices == [0, 1, 2, 3, 4, 5]

    other, _ = cache.mm_cache_manager.acquire_shared_image("image-b", 6, False)
    assert other.page_ids == [2, 3]
    cache._attach_image_pages("req", other)

    assert cache.request_states["req"].flat_indices == [
        0,
        1,
        2,
        3,
        4,
        5,
        8,
        9,
        10,
        11,
        12,
        13,
    ]


def test_prefix_cursor_inside_image_maps_to_the_correct_physical_slots():
    cache = object.__new__(MMPagedKVCache)
    cache.device = torch.device("cpu")
    cache.request_states = {
        "req": MMRequestState(
            flat_indices=[8, 9, 10, 11, 12, 13],
            tensor_totals={"vision_embeds": 6},
        )
    }

    cache.seed_mm_consumption_cursor("req", 3)
    cache.prepare_multimodal_cache_prefill(["req"], [2])

    assert cache.request_states["req"].consumed_tokens == 5
    assert cache._current_flat_indices.tolist() == [11, 12]


class _FakeSharedMMCache:
    def __init__(self):
        self.manager = MMPagedKVCacheManager(num_blocks=8, block_size=4)
        self.request_states: dict[str, MMRequestState] = {}
        self.registered_totals = {}

    def request_state(self, tid: str) -> MMRequestState:
        return self.request_states.setdefault(tid, MMRequestState())

    def get_request_metadata(self, tid: str, default=None):
        state = self.request_states.get(tid)
        return default if state is None else state.metadata

    def request_ids(self) -> set[str]:
        return set(self.request_states)

    def acquire_shared_image(self, *, tid, mm_hash, num_tokens, has_deepstack):
        runtime, needs_encode = self.manager.acquire_shared_image(
            mm_hash, num_tokens, has_deepstack
        )
        self.request_state(tid).images.append(runtime)
        return runtime, needs_encode

    def acquire_private_image(self, *, tid, num_tokens, has_deepstack):
        runtime = self.manager.acquire_private_image(num_tokens, has_deepstack)
        self.request_state(tid).images.append(runtime)
        return runtime

    def register_tensor_for_consumption(self, *, tid, tensor_key, total_tokens):
        self.registered_totals[(tid, tensor_key)] = total_tokens
        self.request_state(tid).tensor_totals[tensor_key] = int(total_tokens)

    def write_image_features(self, runtime, vision_embeds, deepstack_embeds):
        assert vision_embeds.shape[0] == runtime.num_tokens
        self.manager.mark_image_ready(runtime)


class _FakeSharedModel(QwenVLMmCacheCoreMixin):
    def __init__(self, mm_hashes):
        self.cache_dict = {
            "main": SimpleNamespace(
                curr_mm_hashes=[list(mm_hashes)],
                curr_tids=["req"],
                curr_mm_token_spans=[[(1, 5)]],
            )
        }
        self.mm_cache = _FakeSharedMMCache()
        self.visual = SimpleNamespace(
            spatial_merge_size=2,
            deepstack_visual_indexes=[],
        )
        self.get_image_feature_calls = 0

    def get_image_features(self, pixel_values, grid_thw=None):
        self.get_image_feature_calls += 1
        token_counts = [
            int(value) // (self.visual.spatial_merge_size**2)
            for value in grid_thw.prod(dim=1).tolist()
        ]
        vision = torch.arange(sum(token_counts) * 4, dtype=torch.float32).reshape(
            sum(token_counts), 4
        )
        return list(torch.split(vision, token_counts, dim=0)), []


def _prepare_shared(model, pixels, grid, req_ids):
    return model._prepare_shared_images_from_current_batch(
        pixel_values=pixels,
        grid_thw=grid,
        req_ids=req_ids,
        req_indices=[0],
        kind="image",
        encode_images=lambda p, g: model.get_image_features(p, grid_thw=g),
    )


def test_shared_image_hit_skips_the_vision_tower_for_other_requests():
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int64)
    pixels = torch.zeros(16, 4, dtype=torch.float32)
    model = _FakeSharedModel(mm_hashes=["image-a"])

    assert _prepare_shared(model, pixels, grid, ["req"])
    assert model.get_image_feature_calls == 1

    model.cache_dict["main"].curr_tids = ["req-2"]
    model.cache_dict["main"].curr_mm_hashes = [["image-a"]]
    assert _prepare_shared(model, pixels, grid, ["req-2"])
    assert model.get_image_feature_calls == 1
    assert model.mm_cache.registered_totals[("req-2", "vision_embeds")] == 4


def test_shared_image_with_different_hash_runs_the_vision_tower():
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int64)
    pixels = torch.zeros(16, 4, dtype=torch.float32)
    model = _FakeSharedModel(mm_hashes=["image-a"])

    assert _prepare_shared(model, pixels, grid, ["req"])

    model.cache_dict["main"].curr_tids = ["req-2"]
    model.cache_dict["main"].curr_mm_hashes = [["image-b"]]
    assert _prepare_shared(model, pixels, grid, ["req-2"])

    assert model.get_image_feature_calls == 2


def test_image_token_counts_follow_request_spans():
    model = object.__new__(QwenVLMmCacheCoreMixin)
    model.cache_dict = {
        "main": SimpleNamespace(
            curr_tids=["req-a", "req-b"],
            curr_mm_token_spans=[[(1, 5), (6, 8)], [(9, 13)]],
        )
    }

    assert model._current_image_token_counts(3) == [4, 2, 4]
    assert model._current_image_token_counts(2) is None


def test_image_hashes_map_to_requests_in_prompt_order():
    mapping = QwenVLMmCacheCoreMixin._map_image_inputs_to_requests_from_hashes(
        [["image-a", "image-b"], [], ["image-c"]], 3
    )

    assert mapping == [0, 0, 2]
    assert (
        QwenVLMmCacheCoreMixin._map_image_inputs_to_requests_from_hashes(
            [["image-a"], ["image-b"]], 3
        )
        is None
    )


@pytest.mark.parametrize("model_class", [TransformerGLM5Next, TransformerKimiK3])
def test_model_shared_image_path_reuses_pages_across_requests(model_class):
    model = object.__new__(model_class)
    model.cache_dict = {
        "main": SimpleNamespace(
            curr_tids=["req-a"],
            curr_mm_hashes=[["image-a"]],
            curr_mm_token_spans=[[(1, 5)]],
        )
    }
    model.mm_cache = _FakeSharedMMCache()
    model.visual = SimpleNamespace(spatial_merge_size=2)
    encoded_inputs: list[torch.Tensor] = []

    def encode_images(pixel_values, grid_thw):
        encoded_inputs.append(pixel_values.clone())
        return [torch.zeros(4, 4, dtype=torch.float32)]

    model.get_image_features = encode_images

    def prepare(pixels, grid, req_ids, req_indices):
        model._prepare_vision_cache(
            pixel_values=pixels,
            grid_thw=grid,
            req_ids=req_ids,
            req_indices=req_indices,
            kind="image",
            encode_images=lambda miss_pixels, miss_grid: (
                list(model.get_image_features(miss_pixels, miss_grid)),
                None,
            ),
        )
        return True

    pixels = torch.zeros(16, 4, dtype=torch.float32)
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int64)

    prepare(pixels, grid, ["req-a"], [0])
    assert len(encoded_inputs) == 1

    model.cache_dict["main"].curr_tids = ["req-b"]
    model.cache_dict["main"].curr_mm_hashes = [["image-a"]]
    model.cache_dict["main"].curr_mm_token_spans = [[(1, 5)]]

    prepare(pixels, grid, ["req-b"], [0])
    assert len(encoded_inputs) == 1
    assert model.mm_cache.registered_totals[("req-b", "vision_embeds")] == 4


@pytest.mark.parametrize("model_class", [TransformerGLM5Next, TransformerKimiK3])
def test_model_private_fallback_stages_request_local_images(model_class):
    model = object.__new__(model_class)
    model.cache_dict = {
        "main": SimpleNamespace(
            curr_tids=["req-a"],
            curr_mm_hashes=[],
            curr_mm_token_spans=[],
        )
    }
    model.mm_cache = _FakeSharedMMCache()
    model.visual = SimpleNamespace(spatial_merge_size=2)
    model.get_image_features = lambda pixel_values, grid_thw: [torch.zeros(4, 4)]

    model._prepare_vision_cache(
        pixel_values=torch.zeros(16, 4, dtype=torch.float32),
        grid_thw=torch.tensor([[1, 4, 4]], dtype=torch.int64),
        req_ids=["req-a"],
        req_indices=[0],
        kind="image",
        encode_images=lambda miss_pixels, miss_grid: (
            list(model.get_image_features(miss_pixels, miss_grid)),
            None,
        ),
    )

    runtimes = model.mm_cache.request_states["req-a"].images
    assert len(runtimes) == 1
    assert runtimes[0].is_private
    assert model.mm_cache.registered_totals[("req-a", "vision_embeds")] == 4


def test_model_private_fallback_uses_explicit_owner_mapping():
    model = object.__new__(QwenVLMmCacheCoreMixin)
    model.cache_dict = {
        "main": SimpleNamespace(
            curr_tids=["req-a", "req-b"],
            curr_mm_hashes=[],
            curr_mm_token_spans=[],
        )
    }
    model.mm_cache = _FakeSharedMMCache()
    model.visual = SimpleNamespace()
    model.get_image_features = lambda pixel_values, grid_thw: [
        torch.zeros(4, 4),
        torch.zeros(8, 4),
    ]

    model._prepare_vision_cache(
        pixel_values=torch.zeros(24, 4, dtype=torch.float32),
        grid_thw=torch.tensor([[1, 2, 4], [1, 4, 4]], dtype=torch.int64),
        req_ids=["req-a", "req-b"],
        req_indices=[0, 1],
        image_to_req=[1, 0],
        kind="image",
        encode_images=lambda miss_pixels, miss_grid: (
            list(model.get_image_features(miss_pixels, miss_grid)),
            None,
        ),
    )

    assert model.mm_cache.registered_totals[("req-b", "vision_embeds")] == 4
    assert model.mm_cache.registered_totals[("req-a", "vision_embeds")] == 8


def test_real_mm_cache_round_trips_shared_pages(monkeypatch):
    args = SimpleNamespace(
        infer=SimpleNamespace(
            prefill_chunk_size=16,
            dp_size=1,
            mtp_size=1,
            enable_prefix_caching=True,
            max_seq_len=32,
        )
    )
    monkeypatch.setattr("chitu.kv_cache.kv_cache.get_global_args", lambda: args)
    monkeypatch.setattr("chitu.utils.get_global_args", lambda: args)

    cache = MMPagedKVCache(
        GlobalLocalMap.from_range(0, 1),
        num_hot_req=1,
        max_seq_len=16,
        num_blocks=4,
        block_size=4,
        shape_per_token_dict={
            "vision_embeds": (4,),
            "deepstack_embeds": (2, 4),
        },
        dtype_dict={
            "vision_embeds": torch.float32,
            "deepstack_embeds": torch.float32,
        },
        device="cpu",
    )
    vision = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    deepstack = torch.arange(48, dtype=torch.float32).reshape(6, 2, 4)

    runtime, needs_encode = cache.acquire_shared_image("req", "image-a", 6, True)
    assert needs_encode is True
    cache.register_tensor_for_consumption("req", "vision_embeds", 6)
    cache.register_tensor_for_consumption("req", "deepstack_embeds", 6)
    cache.write_image_features(runtime, vision, deepstack)
    cache.prepare_multimodal_cache_prefill(["req"], [6])

    results = cache.batched_consume_next_chunk(
        ["req"], ["vision_embeds", "deepstack_embeds"]
    )
    assert torch.equal(results[0][0], vision)
    assert torch.equal(results[1][0], deepstack)

    cache.finalize_cache_all_decode(SimpleNamespace(task_ids=["req"]))
    assert "image-a" in cache.mm_cache_manager.idle_images
    assert len(cache.mm_cache_manager.free_page_ids) == 2


class _CleanupMMCache:
    def __init__(self):
        self.manager = MMPagedKVCacheManager(num_blocks=4, block_size=4)
        self.request_states: dict[str, MMRequestState] = {}

    def request_state(self, tid: str) -> MMRequestState:
        return self.request_states.setdefault(tid, MMRequestState())

    def request_ids(self) -> set[str]:
        return set(self.request_states)

    def finalize_cache_all_decode(self, tasks):
        for tid in tasks.task_ids:
            state = self.request_states.pop(tid, None)
            if state is not None:
                self.manager.release_images(state.images)


class _CleanupModel(QwenVLMmCacheCoreMixin):
    def __init__(self, mm_cache, active_tids):
        self.cache_dict = {
            "main": SimpleNamespace(tid_to_cached_len={tid: 1 for tid in active_tids})
        }
        self.mm_cache = mm_cache


def test_cleanup_releases_images_attached_before_cursor_exists():
    mm_cache = _CleanupMMCache()
    runtime, _ = mm_cache.manager.acquire_shared_image("image-a", 6, False)
    mm_cache.manager.mark_image_ready(runtime)
    state = mm_cache.request_state("abandoned")
    state.images.append(runtime)
    state.flat_indices = [0, 1, 2, 3, 4, 5]

    _CleanupModel(mm_cache, active_tids=set())._mm_cache_cleanup()

    assert "abandoned" not in mm_cache.request_states
    assert runtime.active_cnt == 0
    assert mm_cache.manager.idle_images["image-a"] is runtime


def test_cleanup_prunes_request_metadata_without_a_cursor():
    mm_cache = _CleanupMMCache()
    state = mm_cache.request_state("abandoned")
    state.metadata["mm_shared_image_ready"] = True

    _CleanupModel(mm_cache, active_tids={"still-running"})._mm_cache_cleanup()

    assert "abandoned" not in mm_cache.request_states


def test_cleanup_without_mm_cache_only_prunes_request_state():
    _CleanupModel(None, active_tids={"still-running"})._mm_cache_cleanup()


def test_record_and_restore_mm_rope_delta_round_trip():
    from chitu.task import TaskPool

    rid = "mm-rope-delta"
    req = SimpleNamespace()
    TaskPool.pool[rid] = SimpleNamespace(req=req)
    model = object.__new__(QwenVLMmCacheCoreMixin)
    model._rope_delta_by_req = {}

    try:
        model._record_mm_rope_delta(rid, torch.tensor(7))
        assert req.mm_rope_delta == 7

        # Simulate the Decode side receiving the offset through PrefillDone.
        del model._rope_delta_by_req[rid]
        model._restore_mm_rope_delta([rid])
        assert int(model._rope_delta_by_req[rid]) == 7
    finally:
        TaskPool.pool.pop(rid, None)


def test_decode_instance_does_not_build_the_multimodal_cache():
    args = SimpleNamespace(multi_inst=SimpleNamespace(role="decode"))
    bundle = SimpleNamespace(cache_dict={}, cache_type="paged")
    _inject_multimodal_cache(args, bundle)
    assert MULTIMODAL_CACHE_NAME not in bundle.cache_dict


def test_multimodal_cache_is_local_only_for_pd():
    assert MULTIMODAL_CACHE_NAME not in TRANSFERABLE_CACHE_NAMES
    assert MULTIMODAL_CACHE_NAME in NON_TRANSFERABLE_CACHE_NAMES
    assert MAIN_CACHE_NAME in TRANSFERABLE_CACHE_NAMES
    assert MAIN_CACHE_NAME not in NON_TRANSFERABLE_CACHE_NAMES


def test_cleanup_keeps_state_of_active_requests():
    mm_cache = _CleanupMMCache()
    runtime, _ = mm_cache.manager.acquire_shared_image("image-a", 4, False)
    mm_cache.manager.mark_image_ready(runtime)
    mm_cache.request_state("active").images.append(runtime)

    _CleanupModel(mm_cache, active_tids={"active"})._mm_cache_cleanup()

    assert mm_cache.request_states["active"].images == [runtime]
    assert runtime.active_cnt == 1


def test_failed_allocation_does_not_consume_a_partial_page_group():
    manager = MMPagedKVCacheManager(num_blocks=3, block_size=4)
    for mm_hash in ("image-a", "image-b"):
        runtime, _ = manager.acquire_shared_image(mm_hash, 4, False)
        manager.mark_image_ready(runtime)

    assert len(manager.free_page_ids) == 1
    with pytest.raises(RuntimeError, match="all 3 pages are referenced"):
        manager.acquire_shared_image("image-c", 8, False)

    assert len(manager.free_page_ids) == 1
    assert "image-c" not in manager.image_runtime_pool


def test_write_rejects_missing_deepstack_for_a_deepstack_image():
    runtime = SimpleNamespace(
        mm_hash="image-a", num_tokens=4, has_deepstack=True, page_ids=[0]
    )
    cache = object.__new__(MMPagedKVCache)

    with pytest.raises(ValueError, match="allocated with DeepStack embeds"):
        cache.write_image_features(runtime, torch.zeros(4, 4), None)
