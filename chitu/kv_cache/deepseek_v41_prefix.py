# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""Immutable DeepSeek-V4.1 prefix pages and private sliding windows."""

import torch

from chitu.kv_cache.cache_manager import PagedKVCacheManager
from chitu.kv_cache.kv_cache import (
    DeepSeekV4PagedKVCache,
    DeepSeekV4SlidingWindowPagedKVCache,
)


class DeepSeekV41PrefixManager(PagedKVCacheManager):
    # A second request in the same batch cannot read a window still being built.
    defer_batch_publish = True

    def __init__(self, *args, min_prefill_tokens: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_prefill_tokens = min_prefill_tokens

    def num_cached_blocks(self, task):
        # Once a chunk owns a partial page, continue in that private page.
        if self.task_to_cache_ids.get(task.task_id):
            return self._num_computed_blocks(task)
        # Prefill needs logits from a real token following a checkpoint.
        # A PD decode worker receives that token and can reuse a full prompt.
        limit = max(0, task.prefix_tokens_len - self.min_prefill_tokens)
        return min(super().num_cached_blocks(task), limit // self.block_size)

    def _publishable_seq_len(self, task):
        # Only prefill writes window checkpoints. Speculative and generated
        # rows must never extend the reusable part of a prompt.
        return min(task.cached_seq_len, task.prompt_seq_len)


class DeepSeekV41PrefixCache(DeepSeekV4PagedKVCache):
    """The ratio-1 stream owns local checkpoints under the same page IDs.

    Only the last logical window of each prefix page survives. The live ring
    remains private and is the only window sent to a PD decode worker.
    """

    def init_windows(self, caches, model):
        self.window_size = model.window_size
        self.rings = {}
        self.layers = {}
        for ring in caches.values():
            if not isinstance(ring, DeepSeekV4SlidingWindowPagedKVCache):
                continue
            start = len(self.layers)
            self.rings[ring] = slice(start, start + ring.num_layers)
            for i in range(ring.num_layers):
                self.layers[ring.layer_id_map.to_global(i)] = start + i
        self.main = caches["main"]
        self.recording = False
        self.history_size = model.engram_max_ngram_size - 1 if 0 in self.layers else 0
        self.draft_layers = (
            range(model.n_layers, model.n_layers + model.dspark_n_layers)
            if self.mtp_size > 1 and model.n_layers - 1 in self.layers
            else ()
        )
        self.head_dim = model.head_dim
        self._allocate_windows()

    def _allocate_windows(self):
        packed = self.main.paged_kv_cache["sliding_window"]
        self.windows = packed.new_empty(
            (len(self.layers), self.num_blocks, self.window_size, packed.size(-1))
        )
        self.drafts = {
            layer: packed.new_empty(
                (self.num_blocks, self.window_size, self.head_dim), dtype=torch.bfloat16
            )
            for layer in self.draft_layers
        }
        self.history = packed.new_empty(
            (self.num_blocks, self.history_size), dtype=torch.long
        )

    def realloc(self, num_blocks):
        del self.windows, self.history, self.drafts
        super().realloc(num_blocks)
        self._allocate_windows()

    def estimate_bytes_per_block(self):
        states = (self.windows, self.history, *self.drafts.values())
        return (
            super().estimate_bytes_per_block()
            + sum(t.nbytes for t in states) // self.num_blocks
        )

    def _restore(self, hits):
        lengths = self.seq_len_delta.old.lens_tensor_device[hits]
        pages = self.gpu_block_table.get()[hits, lengths // self.block_size - 1].long()
        slots = self.main.gpu_block_table.get()[hits, 0].long()
        # FlashMLA stores all token payloads before the scale plane. Page
        # boundaries are multiples of the ring size, so restore into its tail.
        w = self.window_size
        for ring, layers in self.rings.items():
            src = self.windows[layers, pages].flatten(2)
            dst = ring.paged_kv_cache["sliding_window"].flatten(2)
            data_end = ring.block_size * 576
            dst[:, slots, data_end - w * 576 : data_end] = src[:, :, : w * 576]
            dst[:, slots, -w * 8 :] = src[:, :, w * 576 :]
        states = self.main.slot_states
        if self.drafts:
            # DSpark's live ring includes the verify margin. Its wrap point
            # moves relative to the start of each saved window.
            pos = (lengths[:, None] - w + torch.arange(w, device=self.device)) % (
                w + self.mtp_size
            )
            for layer, saved in self.drafts.items():
                live = states[f"dspark.{layer}"][0][0]
                live[slots[:, None], pos] = saved[pages]
        if self.history_size:
            history = states["engram_history"][0][0]
            column = (lengths - 1) % history.size(1)
            history[slots, column] = self.history[pages]

    def prepare_cache_prefill(self, tasks):
        super().prepare_cache_prefill(tasks)
        delta = self.seq_len_delta
        hits = [i for i, n in enumerate(tasks.inc_hit_tokens_list or ()) if n]
        if hits:
            self._restore(hits)

        # Build one gather plan for all layers, including chunks that straddle
        # a window or contain more than one complete page.
        rows, ends, pages = [], [], []
        base = 0
        for tid, start, stop in zip(
            tasks.task_ids, delta.old.lens_list, delta.new.lens_list
        ):
            offset = base - start
            first = (start // self.block_size + 1) * self.block_size
            for end in range(first, stop + self.window_size, self.block_size):
                lo = max(start, end - self.window_size)
                rows.extend(range(offset + lo, offset + min(stop, end)))
                if end <= stop:
                    ends.append(offset + end - 1)
                    pages.append(self.block_table[tid][end // self.block_size - 1])
            base += stop - start
        self.ends = ends
        self.pages = pages
        self.recording = bool(rows)
        if not self.recording:
            return
        self.rows = torch.tensor(rows, device=self.device, dtype=torch.long)
        pos = delta.delta_position_ids_tensor_device[self.rows]
        self.positions = (
            pos // self.block_size * self.window_size + pos % self.window_size
        )
        self.seq = delta.delta_seq_ids_tensor_device[self.rows]
        if self.drafts:
            self.draft_indices = (
                self.gpu_block_table.get()[self.seq, pos // self.block_size],
                pos % self.window_size,
            )

    def save_history(self, history):
        if self.ends:
            self.history[self.pages] = history[self.ends]

    def save_draft(self, layer, kv):
        self.drafts[layer][self.draft_indices] = kv.index_select(0, self.rows)

    def save_window(self, layer, kv):
        from chitu.attn_backend.flash_mla_backend import (
            _append_deepseek_v4_flashmla_paged_cache,
        )

        _append_deepseek_v4_flashmla_paged_cache(
            self.windows[self.layers[layer]],
            self.gpu_block_table.get(),
            kv.index_select(0, self.rows),
            self.positions,
            self.seq,
        )
