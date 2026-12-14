# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""Contracts for sorted Hygon indexer TopK output."""

import pytest
import torch

from chitu.ops.topk import topk_indices
from chitu.optdep import chitu_backend

K = 2048
HAS_SORTED_TOPK = bool(chitu_backend) and bool(
    getattr(chitu_backend, "hygon_indexer_topk_supports_sorted", False)
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not HAS_SORTED_TOPK,
    reason="requires a Hygon build with sorted TopK output support",
)


def _assert_sorted_exact(scores, output, lengths, starts=None):
    for row in range(scores.shape[0]):
        start = 0 if starts is None else int(starts[row])
        length = int(lengths[row])
        if length <= K:
            expected = torch.arange(K, dtype=torch.int32, device="cuda")
            assert torch.equal(output[row], expected)
            continue

        indices = output[row]
        assert bool((indices[1:] > indices[:-1]).all())
        unique = torch.sort(indices).values
        assert not bool((unique[1:] == unique[:-1]).any())

        selected = scores[row, start : start + length].gather(0, indices.long())
        reference = torch.topk(scores[row, start : start + length], K).values
        assert torch.equal(selected.sort().values, reference.sort().values)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [4097, 65536, 131072, 131073])
@pytest.mark.parametrize("distribution", ["normal", "constant", "narrow", "infinities"])
def test_sorted_topk(dtype, width, distribution):
    torch.manual_seed(419)
    scores = torch.randn((4, width), dtype=dtype, device="cuda")
    if distribution == "constant":
        scores.fill_(130)
    elif distribution == "narrow":
        scores.mul_(0.01).add_(130)
    elif distribution == "infinities":
        scores[:, ::17] = float("inf")
        scores[:, 1::19] = float("-inf")

    lengths = torch.tensor(
        [width, max(K + 1, width // 2), min(width, 4097), min(width, K)],
        dtype=torch.int32,
        device="cuda",
    )
    output = torch.empty((4, K), dtype=torch.int32, device="cuda")
    chitu_backend.hygon_indexer_topk(scores, output, lengths, None, indices_sorted=True)
    _assert_sorted_exact(scores, output, lengths)


def test_sorted_topk_ragged_rows():
    width = 131073
    scores = torch.randn((4, width), dtype=torch.bfloat16, device="cuda")
    starts = torch.tensor([0, 1, 3, 7], dtype=torch.int32, device="cuda")
    lengths = torch.tensor(
        [width - 7, 41000, 2049, 511], dtype=torch.int32, device="cuda"
    )
    output = torch.empty((4, K), dtype=torch.int32, device="cuda")
    chitu_backend.hygon_indexer_topk(
        scores, output, lengths, starts, indices_sorted=True
    )
    _assert_sorted_exact(scores, output, lengths, starts)


def test_hygon_indexer_dispatch_uses_sorted_path():
    rows = 256
    width = 4097
    scores = torch.randn((rows, width), dtype=torch.bfloat16, device="cuda")
    lengths = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    output = topk_indices(
        scores,
        K,
        lengths=lengths,
        out_dtype=torch.int32,
        impl="hygon_indexer",
    )
    _assert_sorted_exact(scores, output, lengths)


@pytest.mark.parametrize("width", [65536, 131073])
def test_workspace_sorted_topk(width):
    if not all(
        callable(getattr(chitu_backend, name, None))
        for name in (
            "hygon_indexer_topk_with_workspace",
            "hygon_indexer_topk_plan_parts",
            "hygon_indexer_topk_workspace_candidate_elements_for_shape",
        )
    ):
        pytest.skip("requires the Hygon workspace TopK ABI")

    rows = 8
    scores = torch.randn((rows, width), dtype=torch.float32, device="cuda")
    lengths = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    output = torch.empty((rows, K), dtype=torch.int32, device="cuda")
    capacity = int(
        chitu_backend.hygon_indexer_topk_workspace_candidate_elements_for_shape(
            rows, width
        )
    )
    candidates = torch.empty(capacity, dtype=torch.int64, device="cuda")
    completion = torch.zeros(rows, dtype=torch.int32, device="cuda")
    plan = int(
        chitu_backend.hygon_indexer_topk_plan_parts(
            [width - 1] * rows, [width] * rows, width
        )
    )
    plan_tensor = torch.full((1,), plan, dtype=torch.int32, device="cuda")
    chitu_backend.hygon_indexer_topk_with_workspace(
        scores,
        output,
        candidates,
        completion,
        plan_tensor,
        lengths,
        None,
        indices_sorted=True,
    )
    _assert_sorted_exact(scores, output, lengths)
