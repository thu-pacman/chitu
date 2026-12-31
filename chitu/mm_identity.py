# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import pickle
from hashlib import sha256
from typing import Any, Optional

import torch

from chitu.global_vars import get_global_args


def _mm_placeholder_token_ids() -> tuple[int, ...]:
    """Image placeholder token ids for the configured multimodal model.

    Video placeholder ids are intentionally omitted. A request carrying video is
    marked non-shareable for prefix caching instead of trying to share video KV
    blocks.
    """
    from chitu.models.registry import ModelType

    args = get_global_args()
    models = getattr(args, "models", None)
    model_type = getattr(models, "type", None)
    vision_config = getattr(models, "vision_config", None)
    if vision_config is None:
        return ()

    if model_type in {
        ModelType.HF_QWEN3_VL,
        ModelType.HF_QWEN3_VL_MOE,
        ModelType.HF_QWEN3_5,
        ModelType.GLM_5_NEXT,
    }:
        token_id = getattr(vision_config, "image_token_id", None)
    elif model_type == ModelType.KIMI_K3:
        token_id = getattr(vision_config, "media_placeholder_token_id", None)
    else:
        return ()
    return () if token_id is None else (int(token_id),)


def _mm_video_token_ids() -> tuple[int, ...]:
    """Video placeholder token ids that can coexist with image placeholders.

    GLM and Kimi share one placeholder id between images and videos, so their
    ``grid_thw`` temporal dimension is checked instead. Returning the shared id
    as a video id would reject every image request for those models.
    """
    from chitu.models.registry import ModelType

    args = get_global_args()
    models = getattr(args, "models", None)
    model_type = getattr(models, "type", None)
    vision_config = getattr(models, "vision_config", None)
    if vision_config is None:
        return ()

    if model_type in {
        ModelType.HF_QWEN3_VL,
        ModelType.HF_QWEN3_VL_MOE,
        ModelType.HF_QWEN3_5,
    }:
        token_id = getattr(vision_config, "video_token_id", None)
    else:
        return ()
    return () if token_id is None else (int(token_id),)


def _find_mm_token_spans(
    prompt_tokens: list[int], token_ids: tuple[int, ...]
) -> tuple[tuple[int, int], ...]:
    """Find contiguous runs of image placeholder tokens.

    Each run is treated as one image. Callers validate the run count against
    ``grid_thw`` so adjacent images without any separator are rejected rather
    than mapped to a single MRoPE state.
    """
    if not token_ids:
        return ()
    token_id_set = set(token_ids)
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(prompt_tokens):
        if prompt_tokens[start] not in token_id_set:
            start += 1
            continue
        end = start + 1
        while end < len(prompt_tokens) and prompt_tokens[end] in token_id_set:
            end += 1
        spans.append((start, end))
        start = end
    return tuple(spans)


def _update_hash_with_array(hasher, tag: bytes, value: Any) -> None:
    hasher.update(tag)
    if torch.is_tensor(value):
        tensor = value.detach().to("cpu").contiguous()
        hasher.update(str(tensor.dtype).encode())
        hasher.update(str(tuple(tensor.shape)).encode())
        # Hash raw bytes so the identity works for dtypes such as bfloat16 and
        # float8 that NumPy cannot represent directly.
        hasher.update(tensor.view(torch.uint8).numpy().tobytes())
        return
    hasher.update(type(value).__name__.encode())
    hasher.update(pickle.dumps(value))


def _mm_image_hash(pixel_values: Any, grid_thw: Any) -> str:
    """Hash the tensor inputs that actually reach the vision tower.

    Hashing processed tensors keeps identical placeholder token sequences with
    different images apart, while remaining independent of the original URL or
    image encoding format.
    """
    args = get_global_args()
    models = getattr(args, "models", None)
    hasher = sha256()
    hasher.update(f"{getattr(models, 'name', '')}".encode())
    hasher.update(f"{getattr(models, 'type', '')}".encode())
    _update_hash_with_array(hasher, b"pixel_values", pixel_values)
    _update_hash_with_array(hasher, b"grid_thw", grid_thw)
    return hasher.hexdigest()


def _split_pixel_values_by_grid(
    pixel_values: Any, grid_thw: Any
) -> Optional[list[tuple[Any, Any]]]:
    """Split packed vision inputs into per-image ``(pixel_values, grid)`` pairs."""
    if not torch.is_tensor(pixel_values) or not torch.is_tensor(grid_thw):
        return None
    if grid_thw.dim() != 2 or int(grid_thw.shape[1]) < 3:
        return None
    # Start offsets and request owners are batch-routing metadata, not part of
    # the vision encoder input or the image identity.
    grid = grid_thw[:, :3].contiguous()
    try:
        patch_counts = [int(value) for value in grid.prod(dim=1).tolist()]
    except (RuntimeError, TypeError, ValueError):
        return None
    if len(patch_counts) != int(grid_thw.shape[0]):
        return None
    if int(pixel_values.shape[0]) != sum(patch_counts):
        return None
    return [
        (pixel_slice, grid[index : index + 1])
        for index, pixel_slice in enumerate(
            torch.split(pixel_values, patch_counts, dim=0)
        )
    ]


def _mm_image_hashes(pixel_values: Any, grid_thw: Any) -> tuple[str, ...]:
    """Hash each image's encoder inputs independently.

    The per-image hashes key the cross-request vision-embedding cache. They are
    independent of text tokens and of other images in the same request.
    """
    items = _split_pixel_values_by_grid(pixel_values, grid_thw)
    if items is None:
        return ()
    return tuple(_mm_image_hash(image_pixels, grid) for image_pixels, grid in items)


def _mm_request_fingerprint_from_image_hashes(mm_hashes: tuple[str, ...]) -> str:
    """Derive the request-level image identity from the per-image hashes.

    The per-image hashes already cover the model, pixels, and grid, so chaining
    them avoids hashing the same pixel bytes twice while still distinguishing
    different images, image orders, and image counts.
    """
    hasher = sha256()
    hasher.update(b"image_hash_chain")
    for mm_hash in mm_hashes:
        hasher.update(mm_hash.encode())
    return hasher.hexdigest()


def _grids_are_single_frame_images(grid_thw: Any) -> bool:
    """Whether every grid row describes a still image rather than a video."""
    grid = grid_thw.detach().to("cpu") if torch.is_tensor(grid_thw) else grid_thw
    try:
        rows = list(grid)
    except TypeError:
        return False
    for row in rows:
        try:
            if len(row) < 3 or int(row[0]) != 1:
                return False
        except (IndexError, TypeError, ValueError):
            return False
    return True


def build_mm_cache_identity(
    prompt_tokens: list[int],
    pixel_values: Any,
    grid_thw: Any,
    *,
    truncated: bool = False,
) -> tuple[
    Optional[str],
    tuple[str, ...],
    tuple[tuple[int, int], ...],
    tuple[int, ...],
    bool,
]:
    """Build the image identity used by block hashing and MRoPE fast-forward.

    Returns ``(mm_fingerprint, mm_hashes, mm_token_spans, placeholder_token_ids,
    prefix_cache_shareable)``. ``mm_hashes`` is the per-image identity used by
    the vision embedding cache; it is empty when the inputs cannot be split
    unambiguously. ``prefix_cache_shareable=False`` means the request must not
    use cross-request block hashes, because the image identity cannot be
    recovered reliably from its inputs.
    """
    placeholder_ids = _mm_placeholder_token_ids()
    video_token_ids = _mm_video_token_ids()
    has_media = pixel_values is not None or grid_thw is not None
    spans = _find_mm_token_spans(prompt_tokens, placeholder_ids)
    video_token_id_set = set(video_token_ids)
    has_video_tokens = any(token in video_token_id_set for token in prompt_tokens)
    if not has_media:
        # A placeholder without its tensors cannot be resolved to an identity.
        prefix_cache_shareable = not spans and not has_video_tokens
        return None, (), spans, placeholder_ids, prefix_cache_shareable

    if (
        truncated
        or not placeholder_ids
        or pixel_values is None
        or grid_thw is None
        or not spans
        or has_video_tokens
    ):
        return None, (), spans, placeholder_ids, False

    try:
        num_grids = int(grid_thw.shape[0])
    except (AttributeError, TypeError, ValueError):
        try:
            num_grids = len(grid_thw)
        except TypeError:
            num_grids = -1
    if num_grids != len(spans) or not _grids_are_single_frame_images(grid_thw):
        return None, (), spans, placeholder_ids, False

    mm_hashes = _mm_image_hashes(pixel_values, grid_thw)
    if not mm_hashes:
        return None, (), spans, placeholder_ids, False
    return (
        _mm_request_fingerprint_from_image_hashes(mm_hashes),
        mm_hashes,
        spans,
        placeholder_ids,
        True,
    )
