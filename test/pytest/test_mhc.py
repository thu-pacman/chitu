import torch
import pytest

from chitu.testing import assert_close
from chitu.ops.mhc import mhc_pre, mhc_post

from chitu.optdep import triton, tilelang

# The largest case (n=74900, H=7168) peaks at ~16 GiB; leave headroom for the CUDA
# context and allocator.
_I32_OVERFLOW_MIN_FREE_MEM = 20 * 1024**3  # 20 GiB


def _has_enough_free_mem(need_bytes):
    if not torch.cuda.is_available():
        return False
    try:
        free, _total = torch.cuda.mem_get_info()
    except Exception:
        return False
    return free >= need_bytes


_i32_overflow_skip = pytest.mark.skipif(
    not _has_enough_free_mem(_I32_OVERFLOW_MIN_FREE_MEM),
    reason=">=20 GiB free device memory required",
)


def _iter_chunks(n: int, chunk: int = 4096):
    for start in range(0, n, chunk):
        yield start, min(start + chunk, n)


# For HC=4 and H=7168, `pid * (HC * H)` stays within int32 through pid 74898
# (n=74899 tokens) and overflows at pid 74899 (n=74900 tokens).
_i32_overflow_cases = [
    pytest.param(74899, 7168, id="int32_max_ok", marks=_i32_overflow_skip),
    pytest.param(74900, 7168, id="int32_overflow", marks=_i32_overflow_skip),
]


def generate_test_data_pre(
    n: int,
    hc_mult: int,
    hidden_size: int,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 1.0,
    sinkhorn_repeat: int = 10,
    device: str = "cuda",
) -> dict[str, torch.Tensor | float]:
    """Generate test data for mhc_pre."""

    hc_mult2 = hc_mult * hc_mult
    hc_mult3 = hc_mult * 2 + hc_mult2

    residual = (
        torch.randn((n, hc_mult, hidden_size), dtype=torch.float, device=device)
        .mul(1 + torch.arange(hc_mult, device=device).mul(0.01).view(1, -1, 1))
        .bfloat16()
    )

    fn = (
        torch.randn((hc_mult3, hc_mult, hidden_size), dtype=torch.float, device=device)
        * 1e-4
        * (1 + torch.arange(hc_mult, device=device).mul(0.01).view(1, -1, 1))
    ).flatten(1, 2)

    hc_scale = torch.randn((3,), dtype=torch.float, device=device) * 0.1
    hc_base = torch.randn((hc_mult3,), dtype=torch.float, device=device) * 0.1

    return {
        "residual": residual,
        "fn": fn,
        "hc_scale": hc_scale,
        "hc_base": hc_base,
        "rms_eps": rms_eps,
        "hc_pre_eps": hc_pre_eps,
        "hc_sinkhorn_eps": hc_sinkhorn_eps,
        "hc_post_mult_value": hc_post_mult_value,
        "sinkhorn_repeat": sinkhorn_repeat,
    }


def generate_test_data_post(
    n: int,
    h: int,
    hc_mult: int,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    """Generate test data for mhc_post."""

    x = torch.randn((n, h), dtype=torch.bfloat16, device=device)
    residual = torch.randn((n, hc_mult, h), dtype=torch.bfloat16, device=device)
    post_layer_mix = torch.randn((n, hc_mult, 1), dtype=torch.float32, device=device)
    comb_res_mix = torch.randn(
        (n, hc_mult, hc_mult), dtype=torch.float32, device=device
    )

    return {
        "x": x,
        "residual": residual,
        "post_layer_mix": post_layer_mix,
        "comb_res_mix": comb_res_mix,
    }


@pytest.mark.parametrize("n", [4096])
@pytest.mark.parametrize("h", [1280, 2560, 7168])
@pytest.mark.parametrize("hc_mult", [4])
@pytest.mark.parametrize("impl", ["triton", "tilelang"])
def test_mhc_post(n, h, hc_mult, record_benchmark, impl):
    if impl == "triton" and not triton:
        pytest.skip("triton is missing")
    if impl == "tilelang" and not tilelang:
        pytest.skip("tilelang is missing")
    test_data = generate_test_data_post(n=n, h=h, hc_mult=hc_mult)
    test_data["impl"] = "torch"
    expected = mhc_post(**test_data)

    test_data["impl"] = impl
    out = record_benchmark.run(
        lambda: mhc_post(**test_data),
        impl=f"mhc_post_{impl}",
    )

    assert_close(out, expected, cos_sim_tol=1e-5)


@pytest.mark.parametrize("n", [512, 1024, 2048, 8192])
@pytest.mark.parametrize("hidden_size", [1280, 2560, 4096])
@pytest.mark.parametrize("hc_mult", [4])
@pytest.mark.parametrize("impl", ["triton", "tilelang"])
def test_mhc_pre_matches_torch(n, hidden_size, hc_mult, record_benchmark, impl) -> None:
    if impl == "triton" and not triton:
        pytest.skip("triton is missing")
    if impl == "tilelang" and not tilelang:
        pytest.skip("tilelang is missing")
    test_data = generate_test_data_pre(n=n, hc_mult=hc_mult, hidden_size=hidden_size)
    test_data["impl"] = "torch"
    post_mix_ref, comb_mix_ref, layer_input_ref = mhc_pre(**test_data)
    test_data["impl"] = impl
    post_mix_out, comb_mix_out, layer_input_out = record_benchmark.run(
        lambda: mhc_pre(**test_data),
        impl=f"mhc_pre_{impl}",
    )

    assert_close(post_mix_ref, post_mix_out, cos_sim_tol=1e-5)
    assert_close(comb_mix_ref, comb_mix_out, cos_sim_tol=1e-5)
    assert_close(layer_input_ref, layer_input_out, cos_sim_tol=1e-5)


# Regression for signed int32 overflow in pointer offsets of the mHC Triton kernels.
@pytest.mark.parametrize("n, hidden_size", _i32_overflow_cases)
@pytest.mark.parametrize("hc_mult", [4])
def test_mhc_post_int32_offset_boundary(n, hidden_size, hc_mult):
    if not triton:
        pytest.skip("triton is missing")
    test_data = generate_test_data_post(n=n, h=hidden_size, hc_mult=hc_mult)
    out = mhc_post(**test_data, impl="triton")

    for start, end in _iter_chunks(n):
        expected = mhc_post(
            x=test_data["x"][start:end],
            residual=test_data["residual"][start:end],
            post_layer_mix=test_data["post_layer_mix"][start:end],
            comb_res_mix=test_data["comb_res_mix"][start:end],
            impl="torch",
        )
        assert_close(out[start:end], expected, rtol=2e-2, atol=2e-2)
    del expected, out, test_data
    torch.cuda.empty_cache()


@pytest.mark.parametrize("n, hidden_size", _i32_overflow_cases)
@pytest.mark.parametrize("hc_mult", [4])
def test_mhc_pre_int32_offset_boundary(n, hidden_size, hc_mult):
    if not triton:
        pytest.skip("triton is missing")
    test_data = generate_test_data_pre(n=n, hc_mult=hc_mult, hidden_size=hidden_size)
    post_mix, comb_mix, layer_input = mhc_pre(**test_data, impl="triton")

    for start, end in _iter_chunks(n):
        ref_post_mix, ref_comb_mix, ref_layer_input = mhc_pre(
            residual=test_data["residual"][start:end],
            fn=test_data["fn"],
            hc_scale=test_data["hc_scale"],
            hc_base=test_data["hc_base"],
            rms_eps=test_data["rms_eps"],
            hc_pre_eps=test_data["hc_pre_eps"],
            hc_sinkhorn_eps=test_data["hc_sinkhorn_eps"],
            hc_post_mult_value=test_data["hc_post_mult_value"],
            sinkhorn_repeat=test_data["sinkhorn_repeat"],
            impl="torch",
        )
        assert_close(post_mix[start:end], ref_post_mix, cos_sim_tol=1e-5)
        assert_close(comb_mix[start:end], ref_comb_mix, cos_sim_tol=1e-5)
        assert_close(layer_input[start:end], ref_layer_input, cos_sim_tol=1e-5)
    del (
        ref_post_mix,
        ref_comb_mix,
        ref_layer_input,
        post_mix,
        comb_mix,
        layer_input,
        test_data,
    )
    torch.cuda.empty_cache()
