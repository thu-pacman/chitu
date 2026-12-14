import torch
import pytest

from chitu.ops.fused_g import fused_g

from chitu.testing import assert_close

from chitu.optdep import triton


@pytest.mark.parametrize(
    "default_dtype", [torch.float32, torch.float16, torch.bfloat16]
)
@pytest.mark.parametrize("dim", [4, 8, 16, 32, 128, 1024])
@pytest.mark.parametrize("bs", [0, 64, 256, 1024])
@pytest.mark.parametrize("impl", ["triton", "torch"])
@torch.inference_mode()
def test_fused_g(default_dtype, dim, bs, impl, record_benchmark):
    if impl == "triton" and not triton:
        pytest.skip("triton is missing")

    a = torch.randn(bs, dim, dtype=default_dtype).cuda()
    A_log = torch.randn(dim, dtype=default_dtype).cuda()
    dt_bias = torch.randn(dim, dtype=default_dtype).cuda()

    y = record_benchmark.run(
        lambda: fused_g(a, A_log, dt_bias, impl=impl),
        dim=dim,
        impl=impl,
    )

    y_ref = fused_g(a, A_log, dt_bias, impl="torch")

    assert_close(y, y_ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("impl", ["triton", "auto"])
@pytest.mark.parametrize("d_inner", [8, 32])
@torch.inference_mode()
def test_fused_g_non_contiguous_inputs(impl, d_inner):
    if not triton:
        pytest.skip("triton is missing")

    torch.manual_seed(0)
    batch_size = 4
    mixed_ba = torch.randn((batch_size, 2 * d_inner), device="cuda")
    _, a = torch.split(mixed_ba, [d_inner, d_inner], dim=-1)
    assert a.stride() == (2 * d_inner, 1)

    A_log = torch.randn(2 * d_inner, device="cuda")[::2]
    dt_bias = torch.randn(2 * d_inner, device="cuda")[::2]
    assert A_log.stride() == (2,) and dt_bias.stride() == (2,)

    y = fused_g(a, A_log, dt_bias, impl=impl)
    y_ref = fused_g(a, A_log, dt_bias, impl="torch")

    assert_close(y, y_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("impl", ["triton", "auto"])
@pytest.mark.parametrize("d_inner", [8, 32])
@torch.inference_mode()
def test_fused_g_non_contiguous_last_dim(impl, d_inner):
    if not triton:
        pytest.skip("triton is missing")

    torch.manual_seed(0)
    batch_size = 4
    a = torch.randn((batch_size, 2 * d_inner), device="cuda")[:, ::2]
    assert a.stride() == (2 * d_inner, 2)

    A_log = torch.randn(d_inner, device="cuda")
    dt_bias = torch.randn(d_inner, device="cuda")

    y = fused_g(a, A_log, dt_bias, impl=impl)
    y_ref = fused_g(a, A_log, dt_bias, impl="torch")

    assert_close(y, y_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("impl", ["triton", "auto"])
@pytest.mark.parametrize("d_inner", [8, 32])
@torch.inference_mode()
def test_fused_g_expanded_input(impl, d_inner):
    if not triton:
        pytest.skip("triton is missing")

    torch.manual_seed(0)
    batch_size = 4
    a = torch.randn((1, d_inner), device="cuda").expand(batch_size, d_inner)
    assert a.stride() == (0, 1)

    A_log = torch.randn(d_inner, device="cuda")
    dt_bias = torch.randn(d_inner, device="cuda")

    y = fused_g(a, A_log, dt_bias, impl=impl)
    y_ref = fused_g(a, A_log, dt_bias, impl="torch")

    assert_close(y, y_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("impl", ["triton", "auto"])
@torch.inference_mode()
def test_fused_g_large_input(impl):
    if not triton:
        pytest.skip("triton is missing")

    d_inner = 8
    a = torch.full((2, d_inner), 100.0, device="cuda")
    A_log = torch.zeros(d_inner, device="cuda")
    dt_bias = torch.zeros(d_inner, device="cuda")

    y = fused_g(a, A_log, dt_bias, impl=impl)
    y_ref = fused_g(a, A_log, dt_bias, impl="torch")

    assert torch.isfinite(y).all()
    assert_close(y, y_ref, rtol=1e-5, atol=1e-5)
