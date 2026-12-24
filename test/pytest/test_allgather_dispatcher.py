# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from chitu.distributed.comm_group import CommGroup
from chitu.lazy import LazyTensor
from chitu.moe.impl import MoEImplDPETP, MoEImplEP, MoEImplNoEP
from chitu.moe.token_dispatchers import MoEAllGatherTokenDispatcher


@pytest.fixture
def dispatcher():
    group = CommGroup.__new__(CommGroup)
    group.group_size = 2
    group.gpu_group = None
    group._enable_custom_allreduce = False
    group.custom_ar_manager = None
    singleton = SimpleNamespace(group_size=1, rank_in_group=0)
    return MoEAllGatherTokenDispatcher(
        num_experts=2,
        tp_group=singleton,
        dp_group=singleton,
        etp_group=singleton,
        ep_group=SimpleNamespace(cartesian_product=lambda _: group),
    )


@pytest.mark.parametrize(
    "options", [{}, {"maybe_inplace": False}, {"maybe_inplace": True}]
)
@pytest.mark.parametrize("impl_cls", [MoEImplEP, MoEImplNoEP, MoEImplDPETP])
def test_exit_all_reduce(dispatcher, monkeypatch, options, impl_cls):
    impl = impl_cls.__new__(impl_cls)
    impl.etp_group = dispatcher.ep_etp_group
    impl.etp_size = 2
    impl.cp_etp_dispatcher = impl.dp_etp_dispatcher = None
    if impl_cls is MoEImplEP:
        monkeypatch.setattr(impl, "_get_current_token_dispatcher", lambda: dispatcher)

    original = torch.arange(6).reshape(3, 2)
    local = original.clone()
    allow = options.get("maybe_inplace", True)

    def reduce(tensor, group):
        assert (tensor is local) == allow
        tensor.add_(10)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    result = impl.exit_moe_after_local_sum(local, **options)
    torch.testing.assert_close(result, original + 10)
    torch.testing.assert_close(local, original + 10 if allow else original)


@pytest.mark.parametrize("split", [0, 1, 3])
def test_read_only_slice_without_reduction(dispatcher, split):
    dispatcher.ep_etp_group.group_size = 1
    dispatcher.dp_group = SimpleNamespace(group_size=2, rank_in_group=1)
    dispatcher.cum_num_tokens = [0, split, 3]
    original = torch.arange(6).reshape(3, 2)
    local = original.clone()
    result = dispatcher.exit_moe_after_local_sum(local, maybe_inplace=False)
    torch.testing.assert_close(result, original[split:])
    torch.testing.assert_close(local, original)
    assert result.untyped_storage().data_ptr() == local.untyped_storage().data_ptr()


def test_single_rank_keeps_lazy_input(dispatcher):
    dispatcher.ep_etp_group.group_size = 1
    lazy = LazyTensor(lambda x: x, (torch.ones(3, 2),), {})
    assert dispatcher.exit_moe_after_local_sum(lazy, maybe_inplace=False) is lazy
    assert not lazy.is_evaluated()


@pytest.mark.parametrize(
    "allow, fallback", [(True, False), (False, False), (False, True)]
)
def test_custom_reduce_with_lazy_input(dispatcher, monkeypatch, allow, fallback):
    group = dispatcher.ep_etp_group
    group._enable_custom_allreduce = True
    custom = Mock(return_value=torch.full((3, 2), 2.0))
    if fallback:
        custom.side_effect = RuntimeError("custom reduction unavailable")
    group.custom_ar_manager = SimpleNamespace(disabled=False, custom_all_reduce=custom)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda tensor, group: tensor.mul_(2)
    )
    local = torch.ones(3, 2)
    lazy = LazyTensor(lambda x: x, (local,), {})
    result = dispatcher.exit_moe_after_local_sum(lazy, maybe_inplace=allow)
    custom.assert_called_once()
    assert custom.call_args.kwargs == {"maybe_inplace": allow}
    assert group._enable_custom_allreduce == (not fallback)
    torch.testing.assert_close(local, torch.ones_like(local))
    torch.testing.assert_close(result, torch.full_like(local, 2))
