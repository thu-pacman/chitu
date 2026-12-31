import torch
import pytest

from chitu.lazy import eval_lazy
from chitu.ops import blockfp8_act_quant, hadamard_transform
from chitu.optdep import scipy, fast_hadamard_transform
from chitu.testing import assert_close


@pytest.mark.parametrize(
    "impl",
    [
        "torch",
        pytest.param(
            "scipy", marks=pytest.mark.skipif(not scipy, reason="SciPy unavailable")
        ),
    ],
)
def test_hadamard_transform_defers_computation(impl):
    """The lazy node retains the input shape even when the transform needs padding."""
    x = torch.tensor([[1.0, 2.0, 3.0]])
    node = hadamard_transform(x, scale=0.5, impl=impl)
    assert isinstance(node, hadamard_transform.lazy_tensor_type())
    assert not node.is_evaluated()
    assert node.shape == x.shape and node.dtype == x.dtype and node.device == x.device

    # Pad to four elements, apply the Sylvester matrix, then drop the last column.
    torch.testing.assert_close(eval_lazy(node), torch.tensor([[3.0, 1.0, 0.0]]))
    assert node.is_evaluated()


def test_torch_quant_evaluates_hadamard():
    """The Torch quantizer evaluates the transform before computing FP8 scales."""
    x = torch.ones(1, 4, dtype=torch.float32)
    node = hadamard_transform(x, scale=0.5, impl="torch")
    y, scale = blockfp8_act_quant(node, scale_block_size=4, impl="torch")
    assert node.is_evaluated()
    torch.testing.assert_close(y.float() * scale, x.new_tensor([[2, 0, 0, 0]]))


@pytest.mark.parametrize("bs", [0, 8])
@pytest.mark.parametrize("dim", [192])
@pytest.mark.skipif(
    not scipy or not fast_hadamard_transform,
    reason="scipy or fast_hadamard_transform is not available",
)
def test_hadamard_transform(bs, dim):
    x = torch.randn(bs, dim, dtype=torch.bfloat16, device="cuda")
    scale = dim**-0.5
    y = eval_lazy(hadamard_transform(x, scale, impl="fast_hadamard_transform"))
    y_ref = eval_lazy(hadamard_transform(x, scale, impl="scipy"))
    assert_close(y, y_ref, rtol=1e-2, atol=1e-2)
