# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1 Engram. Hash bucket order and normalization are checkpoint data."""

from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from chitu.distributed.comm_group import CommGroup
from chitu.distributed.parallel_state import (
    get_dp_group,
    get_dp_size,
    get_tp_group,
    get_tp_size,
)
from chitu.hybrid_device import CPUParameter
from chitu.tensor_parallel import ColumnParallelLinear
from chitu.utils import ceil_div


def compressed_token_map(tokenizer) -> list[int]:
    from tokenizers import Regex, normalizers

    # Preserve a standalone space across Strip. A partial UTF-8 sequence must
    # retain its raw byte token instead of colliding with every replacement char.
    sentinel = "\ue000"
    normalize = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex("^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    vocab: dict[str, int] = {}
    mapping = []
    for i in range(len(tokenizer)):
        raw = backend.decode([i], skip_special_tokens=False)
        key = (
            backend.id_to_token(i)
            if "\ufffd" in raw
            else normalize.normalize_str(raw) or raw
        )
        mapping.append(vocab.setdefault(key, len(vocab)))
    return mapping


class HistoryIndices:
    """Index per-request state by the accepted prefix, including after a partial verify."""

    def __init__(self, slots, delta, width):
        self.slots = slots
        self.columns = (delta.old.lens_tensor_device - 1) % width if width > 1 else 0
        self.verify = delta.is_decode_stage and width > 1
        if self.verify:
            self.write = (
                slots[delta.delta_seq_ids_tensor_device],
                delta.delta_position_ids_tensor_device % width,
            )
        else:
            self.ends = delta.delta_prefix_lens_tensor_device[1:] - 1
            self.write = (
                slots,
                (delta.new.lens_tensor_device - 1) % width if width > 1 else 0,
            )

    def read(self, state):
        return state[self.slots, self.columns]

    def save(self, state, rows):
        state[self.write] = rows if self.verify else rows[self.ends]


class NgramHash:
    """Keep only the previous n-1 compressed IDs per sliding-window slot."""

    def __init__(self, args, tokenizer, num_slots: int, device, width: int = 1):
        from sympy import nextprime

        mapping = compressed_token_map(tokenizer)
        size = max(mapping) + 1
        if size != args.engram_compressed_vocab_size:
            raise ValueError(
                f"Engram compressed vocabulary size mismatch: {size} != {args.engram_compressed_vocab_size}"
            )
        self.token_map = torch.tensor(mapping, device=device)
        self.pad = mapping[args.engram_pad_id]
        n = args.engram_max_ngram_size
        self.history = torch.zeros(
            (num_slots, width, n - 1), device=device, dtype=torch.long
        )
        self.shifts = torch.arange(n, device=device)

        # Each (layer, n-gram order, head) gets the next unused prime.
        prime = args.engram_vocab_size - 1
        buckets, multipliers = [], []
        for layer, rows in zip(
            args.engram_layer_ids, args.engram_num_embeddings, strict=True
        ):
            sizes = []
            for _ in range((n - 1) * args.engram_n_heads):
                prime = nextprime(prime)
                assert isinstance(prime, int)
                sizes.append(prime)
            if sum(sizes) != rows:
                raise ValueError(f"Engram bucket sizes do not cover layer {layer}")
            buckets.append(sizes)
            rng = np.random.default_rng(10007 * layer)
            bound = np.iinfo(np.int64).max // size // 2
            multipliers.append(rng.integers(bound, size=n, dtype=np.int64) * 2 + 1)
        self.multipliers = torch.tensor(np.array(multipliers), device=device)
        self.primes = torch.tensor(buckets, device=device).view(len(buckets), n - 1, -1)
        self.offsets = self.primes.flatten(1).cumsum(-1) - self.primes.flatten(1)

    def __call__(self, ids, indices: HistoryIndices, delta, prefix=None):
        seq = delta.delta_seq_ids_tensor_device
        pos = delta.delta_position_ids_tensor_device
        ids = self.token_map[ids.flatten()]
        # History is newest first. Negative chunk offsets read the previous
        # chunk, while negative absolute positions always read padding.
        history = indices.read(self.history)
        offsets = pos - delta.old.lens_tensor_device[seq]
        local = offsets[:, None] - self.shifts
        current = torch.arange(ids.numel(), device=ids.device)[:, None] - self.shifts
        tokens = torch.where(
            local >= 0,
            ids[current.clamp_min(0)],
            history[seq[:, None], (-1 - local).clamp_min(0)],
        )
        tokens = torch.where(pos[:, None] >= self.shifts, tokens, self.pad)
        indices.save(self.history, tokens[:, :-1])
        if prefix is not None:
            prefix.save_history(tokens[:, :-1])

        products = tokens[:, None, :] * self.multipliers
        rolling = products[..., 0]
        hashes = []
        for term in products[..., 1:].unbind(-1):
            rolling = rolling ^ term
            hashes.append(rolling)
        return (torch.stack(hashes, dim=-1).unsqueeze(-1) % self.primes).flatten(
            2
        ) + self.offsets


def engram_dp_group() -> CommGroup | None:
    """Shard tables across DP only when TP does not already split them."""
    return get_dp_group() if get_tp_size() == 1 and get_dp_size() > 1 else None


def engram_table_slice(rows: int) -> slice:
    """Use the same row interval for allocation, checkpoint loading and lookup."""
    group = engram_dp_group() or get_tp_group()
    width = ceil_div(rows, group.group_size)
    start = min(group.rank_in_group * width, rows)
    return slice(start, min(start + width, rows))


class EngramHashes(NamedTuple):
    """Hash IDs for all layers, with rank lengths only for unpadded uneven batches."""

    ids: torch.Tensor
    split_sizes: list[int] | None = None


class Engram(nn.Module):
    """Look up sharded n-gram embeddings and gate them into local hidden states."""

    def __init__(self, layer_id, args):
        super().__init__()
        self.index = args.engram_layer_ids.index(layer_id)
        self.eps = args.norm_eps
        self.dp_group = engram_dp_group()
        shard = engram_table_slice(args.engram_num_embeddings[self.index])
        self.start, self.end = shard.start, shard.stop
        dim = args.engram_head_dim

        def table_param(width, dtype):
            shape = (self.end - self.start, width)
            if getattr(args, "engram_offload", False):
                data = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
                return CPUParameter(data, requires_grad=False)
            return nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)

        self.table = nn.ParameterDict(
            {
                "weight": table_param(dim, torch.float8_e4m3fn),
                "scale": table_param(dim // 32, torch.uint8),
            }
        )
        self.wkv = ColumnParallelLinear(
            (args.engram_max_ngram_size - 1) * args.engram_n_heads * dim,
            args.dim * (args.hc_mult + 1),
            has_bias=False,
            gather_output=True,
            checkpoint_prefix=f"layers.{layer_id}.engram.wkv",
        )
        self.q_weight = nn.Parameter(torch.empty(args.hc_mult, args.dim))
        self.k_weight = nn.Parameter(torch.empty(args.hc_mult, args.dim))

    def _lookup_local(self, ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        weight, scale = self.table["weight"], self.table["scale"]
        if self.start == self.end:
            return ids.new_zeros((*ids.shape, weight.size(1)), dtype=dtype)
        if isinstance(weight, CPUParameter):
            from chitu.ops.triton_ops.deepseek_v41 import engram_lookup

            return engram_lookup(ids, weight, scale, self.start, dtype)
        owned = (ids >= self.start) & (ids < self.end)
        local = torch.where(owned, ids - self.start, 0)
        # Gather bytes before decoding. The two full tables occupy ~189 GiB.
        rows = weight.view(torch.uint8)[local].view(torch.float8_e4m3fn)
        scale = torch.exp2(scale[local].float() - 127)
        rows = rows.float()
        rows.unflatten(-1, (-1, 32)).mul_(scale[..., None])
        return rows.masked_fill_(~owned[..., None], 0).to(dtype)

    def lookup(self, hashes: EngramHashes, x: torch.Tensor) -> torch.Tensor:
        """Return only this rank's embeddings, in its original token order."""
        rows = self._lookup_local(hashes.ids[:, self.index], x.dtype).flatten(1)
        if self.dp_group is None:
            return get_tp_group().all_reduce(rows)
        if len(rows) == 0:
            return rows
        if hashes.split_sizes is not None:
            # Ranks with no local tokens still contribute their table rows.
            local = rows.new_empty((len(x), rows.size(1)))
            torch.distributed.reduce_scatter(
                local,
                list(rows.split(hashes.split_sizes)),
                group=self.dp_group.gpu_group,
            )
            return local
        local = rows.new_empty((len(rows) // self.dp_group.group_size, rows.size(1)))
        self.dp_group.reduce_scatter_tensor(local, rows)
        return local[: len(x)]

    def forward(self, x, hashes):
        from chitu.ops.triton_ops.deepseek_v41 import engram_gate

        kv = self.wkv(self.lookup(hashes, x))
        return engram_gate(x, kv, self.q_weight, self.k_weight, self.eps)
