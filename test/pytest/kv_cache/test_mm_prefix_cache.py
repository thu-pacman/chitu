# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import torch

from chitu.kv_cache import MMPagedKVCache
from chitu.mm_identity import (
    _find_mm_token_spans,
    _split_pixel_values_by_grid,
    build_mm_cache_identity,
)
from chitu.models.mm_cache_mixin_qwen_vl import QwenVLMmCacheCoreMixin
from chitu.models.registry import ModelType


def _mock_multimodal_args(
    monkeypatch, image_token_id: int = 99, video_token_id: int | None = 98
):
    models = SimpleNamespace(
        name="test-vl",
        type=ModelType.HF_QWEN3_VL,
        vision_config=SimpleNamespace(
            image_token_id=image_token_id, video_token_id=video_token_id
        ),
    )
    monkeypatch.setattr(
        "chitu.mm_identity.get_global_args", lambda: SimpleNamespace(models=models)
    )


def test_find_mm_token_spans_keeps_images_separated_by_text():
    tokens = [1, 99, 99, 2, 99, 99, 99, 3]
    assert _find_mm_token_spans(tokens, (99,)) == ((1, 3), (4, 7))


def test_mm_identity_is_stable_for_same_image_with_different_text(monkeypatch):
    _mock_multimodal_args(monkeypatch)
    pixels = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    grid = torch.tensor([[1, 2, 2]], dtype=torch.int32)

    first = build_mm_cache_identity([1, 99, 99, 2], pixels, grid)
    second = build_mm_cache_identity([1, 99, 99, 3], pixels, grid)
    different_image = build_mm_cache_identity([1, 99, 99, 2], pixels + 1, grid)

    assert first[4] is True
    assert first[0] == second[0]
    assert first[0] != different_image[0]
    assert len(first[1]) == 1
    assert first[1] == second[1]
    assert first[1] != different_image[1]
    assert first[2] == ((1, 3),)


def test_mm_identity_has_one_hash_per_image(monkeypatch):
    _mock_multimodal_args(monkeypatch)
    pixels = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4)
    grid = torch.tensor([[1, 2, 2], [1, 2, 2]], dtype=torch.int32)

    fingerprint, mm_hashes, spans, _, prefix_cache_shareable = build_mm_cache_identity(
        [1, 99, 99, 2, 99, 99, 99, 3], pixels, grid
    )

    assert fingerprint is not None
    assert len(mm_hashes) == 2
    assert mm_hashes[0] != mm_hashes[1]
    assert spans == ((1, 3), (4, 7))
    assert prefix_cache_shareable is True


def test_mm_identity_rejects_ambiguous_adjacent_images(monkeypatch):
    _mock_multimodal_args(monkeypatch)
    pixels = torch.zeros(8, 4)
    grid = torch.tensor([[1, 2, 2], [1, 2, 2]], dtype=torch.int32)

    fingerprint, mm_hashes, spans, _, prefix_cache_shareable = build_mm_cache_identity(
        [1, 99, 99, 99, 99], pixels, grid
    )

    assert spans == ((1, 5),)
    assert fingerprint is None
    assert mm_hashes == ()
    assert prefix_cache_shareable is False


def test_mm_identity_rejects_truncated_prompt(monkeypatch):
    _mock_multimodal_args(monkeypatch)
    pixels = torch.zeros(4, 4)
    grid = torch.tensor([[1, 2, 2]], dtype=torch.int32)

    fingerprint, mm_hashes, _, _, prefix_cache_shareable = build_mm_cache_identity(
        [1, 99, 99], pixels, grid, truncated=True
    )

    assert fingerprint is None
    assert mm_hashes == ()
    assert prefix_cache_shareable is False


def test_mm_identity_rejects_video_placeholder(monkeypatch):
    _mock_multimodal_args(monkeypatch)
    pixels = torch.zeros(4, 4)
    grid = torch.tensor([[1, 2, 2]], dtype=torch.int32)

    fingerprint, mm_hashes, _, _, prefix_cache_shareable = build_mm_cache_identity(
        [1, 99, 99, 98, 2], pixels, grid
    )

    assert fingerprint is None
    assert mm_hashes == ()
    assert prefix_cache_shareable is False


def test_mm_identity_rejects_multi_frame_grid(monkeypatch):
    _mock_multimodal_args(monkeypatch)
    pixels = torch.zeros(8, 4)
    grid = torch.tensor([[2, 2, 2]], dtype=torch.int32)

    fingerprint, mm_hashes, _, _, prefix_cache_shareable = build_mm_cache_identity(
        [1, 99, 99], pixels, grid
    )

    assert fingerprint is None
    assert mm_hashes == ()
    assert prefix_cache_shareable is False


def test_mm_cache_prefix_consumption_counts_partial_images():
    spans = ((2, 6), (8, 10))
    consumed = QwenVLMmCacheCoreMixin._consumed_multimodal_tokens

    assert consumed(0, spans) == 0
    assert consumed(5, spans) == 3
    assert consumed(6, spans) == 4
    assert consumed(9, spans) == 5
    assert consumed(12, spans) == 6


def test_mm_cache_seed_consumption_cursor_does_not_rewind_existing_cursor():
    cache = object.__new__(MMPagedKVCache)
    cache.request_states = {}

    cache.seed_mm_consumption_cursor("req", 3)
    cache.seed_mm_consumption_cursor("req", 1)

    assert cache.request_states["req"].consumed_tokens == 3


def test_mm_identity_distinguishes_image_order(monkeypatch):
    _mock_multimodal_args(monkeypatch)
    pixels = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4)
    grid = torch.tensor([[1, 2, 2], [1, 2, 2]], dtype=torch.int32)

    first = build_mm_cache_identity([1, 99, 99, 2, 99, 99, 99, 3], pixels, grid)
    swapped_pixels = torch.cat([pixels[4:], pixels[:4]], dim=0)
    swapped = build_mm_cache_identity(
        [1, 99, 99, 2, 99, 99, 99, 3], swapped_pixels, grid
    )

    assert first[4] is True and swapped[4] is True
    assert first[0] != swapped[0]
    assert first[1] == tuple(reversed(swapped[1]))


def test_mm_identity_ignores_grid_owner_and_start_columns(monkeypatch):
    _mock_multimodal_args(monkeypatch)
    pixels = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    grid = torch.tensor([[1, 2, 2]], dtype=torch.int32)
    owner_grid = torch.tensor([[1, 2, 2, 3]], dtype=torch.int32)
    glm_grid = torch.tensor([[1, 2, 2, 5, 3]], dtype=torch.int32)

    first = build_mm_cache_identity([1, 99, 99, 2], pixels, grid)
    with_owner = build_mm_cache_identity([1, 99, 99, 2], pixels, owner_grid)
    with_start_owner = build_mm_cache_identity([1, 99, 99, 2], pixels, glm_grid)

    assert first[0] == with_owner[0] == with_start_owner[0]
    assert first[1] == with_owner[1] == with_start_owner[1]
    assert with_owner[4] is True
    assert with_start_owner[4] is True


def test_split_pixel_values_by_grid_drops_routing_columns():
    pixels = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    grid = torch.tensor([[1, 1, 2, 5, 3], [1, 1, 2, 7, 0]], dtype=torch.int64)

    items = _split_pixel_values_by_grid(pixels, grid)

    assert items is not None
    assert [item[0].shape[0] for item in items] == [2, 2]
    assert [item[1].tolist() for item in items] == [[[1, 1, 2]], [[1, 1, 2]]]
