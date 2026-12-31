# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING, Any, Callable, Optional

import logging

import torch
from typing_extensions import override

from chitu.kv_cache import MMImageRuntime, MMPagedKVCache
from chitu.mm_identity import _split_pixel_values_by_grid

if TYPE_CHECKING:
    from chitu.task import PackedTasksBase

logger = logging.getLogger(__name__)


class QwenVLMmCacheCoreMixin:
    """Shared multimodal cache helpers for models with request-local image pages."""

    cache_dict: dict[str, Any]
    mm_cache: Optional[MMPagedKVCache]
    _rope_delta_by_req: dict[str, torch.Tensor]
    visual: Any
    get_image_features: Callable[..., Any]

    def _current_mm_hashes_by_request(self) -> Optional[list[list[str]]]:
        main_cache = self.cache_dict["main"]
        hashes_by_task = getattr(main_cache, "curr_mm_hashes", None)
        curr_tids = getattr(main_cache, "curr_tids", None)
        if (
            not hashes_by_task
            or curr_tids is None
            or len(hashes_by_task) != len(curr_tids)
        ):
            return None
        return [list(task_hashes) for task_hashes in hashes_by_task]

    def _current_image_token_counts(self, image_count: int) -> Optional[list[int]]:
        """Return per-image placeholder counts in prompt order.

        The token spans come from the request itself, so this avoids deriving a
        model-specific merge formula in the shared cache path.
        """
        main_cache = self.cache_dict["main"]
        spans_by_task = getattr(main_cache, "curr_mm_token_spans", None)
        curr_tids = getattr(main_cache, "curr_tids", None)
        if (
            spans_by_task is None
            or curr_tids is None
            or len(spans_by_task) != len(curr_tids)
        ):
            return None
        counts = [
            int(end) - int(start)
            for task_spans in spans_by_task
            for start, end in task_spans
        ]
        if len(counts) != image_count or any(count <= 0 for count in counts):
            return None
        return counts

    def _encode_images_for_shared_cache(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> tuple[list[torch.Tensor], Optional[list[torch.Tensor]]]:
        """Encode Qwen-style images that return per-image splits and DeepStack."""
        splits, deepstack = self.get_image_features(pixel_values, grid_thw=grid_thw)
        return list(splits), deepstack

    @staticmethod
    def _map_image_inputs_to_requests_from_hashes(
        hashes_by_task: list[list[str]], image_count: int
    ) -> Optional[list[int]]:
        """Map packed images to requests using the per-request hash groups."""
        counts = [len(task_hashes) for task_hashes in hashes_by_task]
        if sum(counts) != image_count:
            return None
        return [
            req_index for req_index, count in enumerate(counts) for _ in range(count)
        ]

    def _prepare_shared_images(
        self,
        *,
        image_inputs: list[tuple[torch.Tensor, torch.Tensor]],
        image_token_counts: list[int],
        hashes_by_task: list[list[str]],
        req_ids: list[str],
        req_indices: list[int],
        kind: str,
        encode_images: Callable[
            [torch.Tensor, torch.Tensor],
            tuple[list[torch.Tensor], Optional[list[torch.Tensor]]],
        ],
    ) -> bool:
        """Attach shared image pages and encode only images with no ready pages.

        ``image_inputs`` and ``image_token_counts`` are in prompt order.
        ``hashes_by_task`` identifies the images of each request in the same
        order. ``encode_images`` receives only the cache-miss images and must
        return their per-image features in the same order. Returns false when
        the caller should use the request-private fallback path instead.
        """
        mm_hashes = [
            mm_hash for task_hashes in hashes_by_task for mm_hash in task_hashes
        ]
        mapping = self._map_image_inputs_to_requests_from_hashes(
            hashes_by_task, len(image_inputs)
        )
        if (
            len(image_inputs) != len(image_token_counts)
            or len(image_inputs) != len(mm_hashes)
            or mapping is None
        ):
            return False
        if any(count <= 0 for count in image_token_counts):
            return False

        mm_cache = self._require_mm_cache()
        has_deepstack = bool(
            getattr(getattr(self, "visual", None), "deepstack_visual_indexes", ())
        )
        candidate_req_indices = {int(req_index) for req_index in req_indices}
        ready_key = "mm_shared_image_ready"
        requests_to_prepare = {
            req_ids[int(req_index)]
            for req_index in mapping
            if int(req_index) in candidate_req_indices
            and not self._mm_state_get(req_ids[int(req_index)], {}).get(
                ready_key, False
            )
        }
        if not requests_to_prepare:
            return True

        images_by_request: dict[str, list[int]] = {}
        for image_index, req_index in enumerate(mapping):
            req_index = int(req_index)
            if req_index not in candidate_req_indices:
                continue
            rid = req_ids[req_index]
            if rid in requests_to_prepare:
                images_by_request.setdefault(rid, []).append(image_index)
        if set(images_by_request) != requests_to_prepare:
            return False

        tokens_by_request: dict[str, int] = {}
        misses: dict[str, tuple[MMImageRuntime, int]] = {}
        miss_pixel_values: list[torch.Tensor] = []
        miss_grid_thw: list[torch.Tensor] = []
        for rid, image_indices in images_by_request.items():
            total_tokens = 0
            for image_index in image_indices:
                image_pixels, image_grid = image_inputs[image_index]
                expected_tokens = image_token_counts[image_index]
                total_tokens += expected_tokens
                runtime, needs_encode = mm_cache.acquire_shared_image(
                    tid=rid,
                    mm_hash=mm_hashes[image_index],
                    num_tokens=expected_tokens,
                    has_deepstack=has_deepstack,
                )
                if needs_encode and mm_hashes[image_index] not in misses:
                    misses[mm_hashes[image_index]] = (runtime, expected_tokens)
                    miss_pixel_values.append(image_pixels)
                    miss_grid_thw.append(image_grid)
            tokens_by_request[rid] = total_tokens
            mm_cache.register_tensor_for_consumption(
                tid=rid,
                tensor_key="vision_embeds",
                total_tokens=total_tokens,
            )
            if has_deepstack:
                mm_cache.register_tensor_for_consumption(
                    tid=rid,
                    tensor_key="deepstack_embeds",
                    total_tokens=total_tokens,
                )

        if misses:
            miss_items = list(misses.values())
            miss_vision_splits, miss_deepstack_layers = encode_images(
                torch.cat(miss_pixel_values, dim=0),
                torch.cat(miss_grid_thw, dim=0),
            )
            if len(miss_vision_splits) != len(miss_items):
                raise RuntimeError(
                    "vision tower returned a different number of images than requested: "
                    f"{len(miss_vision_splits)} vs {len(miss_items)}"
                )
            if has_deepstack and not miss_deepstack_layers:
                raise RuntimeError("vision tower did not return DeepStack embeddings")

            token_offset = 0
            for local_index, (runtime, num_tokens) in enumerate(miss_items):
                vision = miss_vision_splits[local_index]
                if int(vision.shape[0]) != num_tokens:
                    raise RuntimeError(
                        "vision tower token count mismatch: "
                        f"got {int(vision.shape[0])}, expected {num_tokens}"
                    )
                deepstack = None
                if has_deepstack:
                    stacked = torch.stack(
                        [
                            layer[token_offset : token_offset + num_tokens]
                            for layer in miss_deepstack_layers
                        ],
                        dim=0,
                    )
                    deepstack = stacked.transpose(0, 1).contiguous()
                mm_cache.write_image_features(runtime, vision, deepstack)
                token_offset += num_tokens

        for rid in images_by_request:
            state = self._mm_state_for_req(rid)
            state[ready_key] = True
            state[self._mm_write_done_key(kind)] = True
        return True

    def _prepare_shared_images_from_current_batch(
        self,
        *,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        req_ids: list[str],
        req_indices: list[int],
        kind: str,
        encode_images: Callable[
            [torch.Tensor, torch.Tensor],
            tuple[list[torch.Tensor], Optional[list[torch.Tensor]]],
        ],
    ) -> bool:
        """Prepare shared images for the current packed batch.

        The image identity and per-image placeholder counts come from the main
        cache metadata. Returns false for inputs that cannot be split into
        independently identified still images, so callers can retain their
        request-private fallback.
        """
        hashes_by_task = self._current_mm_hashes_by_request()
        if hashes_by_task is None:
            return False
        mm_hashes = [
            mm_hash for task_hashes in hashes_by_task for mm_hash in task_hashes
        ]
        if not mm_hashes:
            return False

        image_inputs = _split_pixel_values_by_grid(pixel_values, grid_thw)
        if image_inputs is None or len(image_inputs) != len(mm_hashes):
            return False
        if any(
            int(image_grid.reshape(-1)[0].item()) != 1 for _, image_grid in image_inputs
        ):
            return False

        image_token_counts = self._current_image_token_counts(len(image_inputs))
        if image_token_counts is None:
            return False

        return self._prepare_shared_images(
            image_inputs=image_inputs,
            image_token_counts=image_token_counts,
            hashes_by_task=hashes_by_task,
            req_ids=req_ids,
            req_indices=req_indices,
            kind=kind,
            encode_images=encode_images,
        )

    def _prepare_private_vision_cache(
        self,
        *,
        kind: str,
        req_ids: list[str],
        req_indices: list[int],
        splits: list[torch.Tensor],
        deepstack_full: Optional[list[torch.Tensor]],
        image_to_req: Optional[list[int]] = None,
    ) -> None:
        """Map per-input features to requests and stage them request-locally.

        This is the fallback for inputs whose image identity cannot be
        recovered independently (for example, videos) or when the shared image
        metadata is unavailable.
        """
        if not splits:
            return
        # Single-request: allow multiple visual inputs (all splits belong to that request).
        if image_to_req is not None:
            if len(image_to_req) != len(splits):
                raise ValueError(
                    f"Expected {len(splits)} visual inputs, got image mapping "
                    f"for {len(image_to_req)} inputs"
                )
            mapping = [int(req_idx) for req_idx in image_to_req]
        elif len(req_ids) == 1:
            mapping = [0] * len(splits)
        elif len(splits) == len(req_indices) and len(req_indices) > 0:
            mapping = list(req_indices)
        elif len(splits) == len(req_ids):
            mapping = list(range(len(req_ids)))
        else:
            raise ValueError(
                f"Chunked multimodal prefill needs an unambiguous mapping from vision inputs to requests. "
                f"Got batch_size={len(req_ids)}, {kind}_inputs={len(splits)}, req_indices={len(req_indices)}. "
                f"Supported: (1) single-request with N {kind}s, or (2) map {kind}_inputs to the requests that "
                f"actually need them in this chunk (or already have cache), or (3) batch where each request has exactly 1 {kind}."
            )

        # DeepStack: split per visual input using the same split sizes as main features.
        ds_splits_per_input: Optional[list[list[torch.Tensor]]] = None
        if deepstack_full is not None:
            split_sizes = [int(x.shape[0]) for x in splits]
            ds_by_layer = [
                list(torch.split(ds, split_sizes, dim=0)) for ds in deepstack_full
            ]
            ds_splits_per_input = [
                [ds_by_layer[li][j] for li in range(len(ds_by_layer))]
                for j in range(len(splits))
            ]

        # Aggregate per request (concat multiple inputs if single-request multi-image).
        per_req_feats: dict[str, list[torch.Tensor]] = {}
        per_req_ds: dict[str, list[list[torch.Tensor]]] = {}
        for j, req_i in enumerate(mapping):
            rid = req_ids[int(req_i)]
            per_req_feats.setdefault(rid, []).append(splits[j])
            if ds_splits_per_input is not None:
                per_req_ds.setdefault(rid, []).append(ds_splits_per_input[j])

        per_req_feats_to_write = {
            rid: parts
            for rid, parts in per_req_feats.items()
            if not bool(
                self._mm_state_get(rid, {}).get(self._mm_write_done_key(kind), False)
            )
        }
        per_req_ds_to_write = {
            rid: per_req_ds[rid] for rid in per_req_feats_to_write if rid in per_req_ds
        }
        self._write_vision_to_mm_cache(
            kind=kind,
            per_req_feats=per_req_feats_to_write,
            per_req_ds=per_req_ds_to_write,
        )

    def _prepare_vision_cache(
        self,
        *,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        req_ids: list[str],
        req_indices: list[int],
        kind: str,
        encode_images: Callable[
            [torch.Tensor, torch.Tensor],
            tuple[list[torch.Tensor], Optional[list[torch.Tensor]]],
        ],
        image_to_req: Optional[list[int]] = None,
    ) -> None:
        """Prefer shared image pages, falling back to request-local staging."""
        if self._prepare_shared_images_from_current_batch(
            pixel_values=pixel_values,
            grid_thw=grid_thw,
            req_ids=req_ids,
            req_indices=req_indices,
            kind=kind,
            encode_images=encode_images,
        ):
            return
        splits, deepstack_full = encode_images(pixel_values, grid_thw)
        self._prepare_private_vision_cache(
            kind=kind,
            req_ids=req_ids,
            req_indices=req_indices,
            splits=list(splits),
            deepstack_full=deepstack_full,
            image_to_req=image_to_req,
        )

    def _require_mm_cache(self) -> MMPagedKVCache:
        mm_cache = getattr(self, "mm_cache", None)
        if mm_cache is None:
            raise ValueError(
                "multimodal cache is required for multimodal prefill, but cache_dict['multimodal'] is missing."
            )
        return mm_cache

    def _prune_inactive_request_state(self, active_req_ids: set[str]) -> None:
        """Drop per-request multimodal state of requests outside ``active_req_ids``.

        Called by ``_mm_cache_cleanup`` with the request ids still active in the
        main KV cache; state of requests that finished or were evicted must go.
        The base implementation is a no-op — models that keep per-request
        multimodal state override this (the Qwen family's MRoPE cursor and
        rope deltas do so via ``get_qwen_vl_mm_cache_class``).
        """

    def _mm_cache_cleanup(self) -> None:
        """Drop multimodal caches for requests that are no longer active in KV cache."""
        try:
            active = set(
                getattr(self.cache_dict["main"], "tid_to_cached_len", {}).keys()
            )
        except Exception:
            # Best-effort cleanup: a broken main cache should not take
            # down the loop, but must be diagnosable.
            logger.exception("_mm_cache_cleanup: failed to read main cache")
            return

        # Model-specific per-request state (e.g. the Qwen family's MRoPE
        # cursor). An empty active set prunes every request's state.
        self._prune_inactive_request_state(active)

        mm_cache = getattr(self, "mm_cache", None)
        if mm_cache is None:
            # Decode-only PD instances do not build the multimodal cache. Their
            # per-request MRoPE state still needs the pruning above, but there is
            # no image staging state to release.
            return

        # Imported lazily: chitu.task imports chitu.backend, which imports the
        # model registry and would cycle back to this mixin at module level.
        from chitu.task import PackedTasksBase

        # All per-request multimodal state (attached images, flat indices,
        # consumption cursors and metadata) lives in one MMRequestState entry.
        mm_active = set(mm_cache.request_ids())
        task_ids = list(mm_active - active)
        tasks = PackedTasksBase(num_tasks=len(task_ids), task_ids=task_ids)
        mm_cache.finalize_cache_all_decode(tasks)

    def _record_mm_rope_delta(self, rid: str, delta: torch.Tensor) -> None:
        """Persist the MRoPE decode offset for PD transfer and local decode."""
        delta = delta.to(torch.int32).reshape(())
        self._rope_delta_by_req[rid] = delta

        # The PD prefill transfer runs outside the model and needs a plain integer.
        # A missing Task is normal on TP follower ranks, which run the model but
        # do not own the scheduler task.
        from chitu.task import TaskPool

        task = TaskPool.pool.get(rid)
        if task is not None:
            value = int(delta.item())
            task.mm_rope_delta = value
            req = getattr(task, "req", None)
            if req is not None:
                req.mm_rope_delta = value

    def _restore_mm_rope_delta(self, req_ids: list[str]) -> None:
        """Restore MRoPE offsets delivered by the prefill PD instance."""
        from chitu.task import TaskPool

        for rid in req_ids:
            if rid in self._rope_delta_by_req:
                continue
            task = TaskPool.pool.get(rid)
            req = None if task is None else getattr(task, "req", None)
            delta = None if req is None else getattr(req, "mm_rope_delta", None)
            if delta is None and task is not None:
                # DP/TP worker ranks create Task metadata without a full
                # UserRequest, so the offset may only live on the Task.
                delta = getattr(task, "mm_rope_delta", None)
            if delta is not None:
                self._rope_delta_by_req[rid] = torch.tensor(
                    int(delta), dtype=torch.int32
                )

    def _mm_state_for_req(self, rid: str) -> dict[str, Any]:
        return self._require_mm_cache().request_state(rid).metadata

    def _mm_state_get(self, rid: str, default: Any = None) -> Any:
        return self._require_mm_cache().get_request_metadata(rid, default)

    def _mm_write_done_key(self, kind: str) -> str:
        return f"mm_written_{kind}"

    @staticmethod
    def _consumed_multimodal_tokens(
        prefix_len: int, token_spans: tuple[tuple[int, int], ...] | list
    ) -> int:
        """Number of image placeholder tokens covered by the cached prefix."""
        covered = 0
        for start, end in token_spans:
            start = int(start)
            end = int(end)
            covered += min(max(0, prefix_len - start), end - start)
        return covered

    def _prefix_consumed_multimodal_tokens(self, req_ids: list[str]) -> list[int]:
        main_cache = self.cache_dict["main"]
        old_lens = getattr(main_cache.seq_len_delta.old, "lens_list", None)
        spans_list = getattr(main_cache, "curr_mm_token_spans", None)
        consumed: list[int] = []
        for req_idx in range(len(req_ids)):
            old_len = (
                old_lens[req_idx]
                if old_lens is not None and req_idx < len(old_lens)
                else 0
            )
            token_spans = (
                spans_list[req_idx]
                if spans_list is not None and req_idx < len(spans_list)
                else ()
            )
            consumed.append(
                self._consumed_multimodal_tokens(int(old_len or 0), token_spans)
            )
        return consumed

    def _write_vision_to_mm_cache(
        self,
        *,
        kind: str,
        per_req_feats: dict[str, list[torch.Tensor]],
        per_req_ds: dict[str, list[list[torch.Tensor]]],
    ) -> None:
        mm_cache = self._require_mm_cache()
        for rid, parts in per_req_feats.items():
            entry = self._mm_state_for_req(rid)
            write_done_key = self._mm_write_done_key(kind)
            if bool(entry.get(write_done_key, False)):
                continue

            vision_embeds = torch.cat(parts, dim=0).contiguous()
            num_vision_tokens = int(vision_embeds.shape[0])
            ds_cat: Optional[torch.Tensor] = None
            if rid in per_req_ds:
                ds_inputs = per_req_ds[rid]
                n_layers = len(ds_inputs[0]) if ds_inputs else 0
                if n_layers > 0:
                    ds_embeds = [
                        torch.stack(
                            [ds_inputs[inp_idx][li] for li in range(n_layers)], dim=1
                        )
                        for inp_idx in range(len(ds_inputs))
                    ]
                    ds_cat = torch.cat(ds_embeds, dim=0).contiguous()

            runtime = mm_cache.acquire_private_image(
                tid=rid,
                num_tokens=num_vision_tokens,
                has_deepstack=ds_cat is not None,
            )
            mm_cache.register_tensor_for_consumption(
                tid=rid,
                tensor_key="vision_embeds",
                total_tokens=num_vision_tokens,
            )
            if ds_cat is not None:
                mm_cache.register_tensor_for_consumption(
                    tid=rid,
                    tensor_key="deepstack_embeds",
                    total_tokens=int(ds_cat.shape[0]),
                )
            mm_cache.write_image_features(runtime, vision_embeds, ds_cat)

            entry[write_done_key] = True

    def _read_vision_from_mm_cache(
        self,
        *,
        kind: str,
        token_id: int,
        req_ids: list[str],
        seq_ids: torch.Tensor,
        input_ids_flat: torch.Tensor,
        tensor_keys: Optional[list[str]] = ["vision_embeds", "deepstack_embeds"],
        prefix_consumed_tokens: Optional[list[int]] = None,
    ) -> tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        del kind
        mm_cache = self._require_mm_cache()

        vision_key = "vision_embeds"
        deepstack_key = "deepstack_embeds"
        if tensor_keys is None:
            tensor_keys = [vision_key, deepstack_key]
        if vision_key not in tensor_keys:
            raise ValueError(
                f"tensor_keys must include '{vision_key}', got {tensor_keys}"
            )

        if prefix_consumed_tokens is not None:
            for tid, consumed in zip(req_ids, prefix_consumed_tokens):
                mm_cache.seed_mm_consumption_cursor(tid, consumed)

        n_reqs = len(req_ids)

        is_vision = input_ids_flat == int(token_id)
        all_vis_pos = torch.nonzero(is_vision, as_tuple=False).view(-1)
        if all_vis_pos.numel() > 0:
            vis_seq_ids = seq_ids[all_vis_pos]
            counts = torch.bincount(vis_seq_ids.int(), minlength=n_reqs)
            chunk_sizes = counts.tolist()
        else:
            chunk_sizes = [0] * n_reqs

        mm_cache.prepare_multimodal_cache_prefill(
            task_ids=req_ids,
            delta_seq_len=chunk_sizes,
        )

        results = mm_cache.batched_consume_next_chunk(
            task_ids=req_ids,
            tensor_keys=tensor_keys,
        )
        chunks_by_key = {k: results[i] for i, k in enumerate(tensor_keys)}
        target_chunks = chunks_by_key.get(vision_key, [])

        has_target = any(v is not None for v in target_chunks)
        if not has_target:
            return None, None, None

        vision_chunks = chunks_by_key.get(vision_key)
        ds_chunks = chunks_by_key.get(deepstack_key)
        all_vision_cat = (
            torch.cat(vision_chunks, dim=0)
            if vision_chunks is not None and vision_chunks
            else None
        )
        all_ds_cat = (
            torch.cat(ds_chunks, dim=0) if ds_chunks is not None and ds_chunks else None
        )

        return all_vis_pos, all_vision_cat, all_ds_cat


def get_qwen_vl_mm_cache_class(base_class: type):
    """Compose the Qwen-VL multimodal behavior onto a transformer base class.

    The result carries the shared multimodal-cache core (staging image
    features and consuming them across prefill chunks) plus the Qwen-family
    per-request MRoPE state eviction: models built with this factory keep
    ``_mm_req_cache`` (the chunked-MRoPE cursor) and ``_rope_delta_by_req``
    (the decode-time rope offset), created in their ``__init__``.
    """

    class QwenVLMmCacheImpl(QwenVLMmCacheCoreMixin, base_class):
        _mm_req_cache: dict[str, dict[str, Any]]
        _rope_delta_by_req: dict[str, torch.Tensor]

        @override
        def _prune_inactive_request_state(self, active_req_ids: set[str]) -> None:
            for table in (self._mm_req_cache, self._rope_delta_by_req):
                for rid in list(table):
                    if rid not in active_req_ids:
                        del table[rid]

    return QwenVLMmCacheImpl
