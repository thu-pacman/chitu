import torch
import pytest
from omegaconf import OmegaConf

from chitu.ops import (
    silu_and_mul,
    blockfp8_act_quant,
    silu_and_mul_and_blockfp8_act_quant,
    blockfp8_gemm,
    blockfp8_weight_dequant,
    weight_only_blockfp8_gemm,
    blockfp8_index_score_dense_dsv32,
    blockfp8_index_score_ragged_q_dense_k_dsv32,
    blockfp8_index_score_ragged_q_paged_k_dsv32,
)
from chitu.device_type import has_native_fp8
from chitu.lazy import eval_lazy
from chitu.batched_seq_len import BatchedSeqLenDelta
from chitu.utils import ceil_div
from chitu.global_vars import set_global_args
from chitu.testing import assert_close, AssertOpCalled

from chitu.optdep import triton, deep_gemm


def init_b_and_b_s(dim, block_size):
    assert dim % block_size == 0
    b = torch.randn(
        dim // block_size,
        block_size,
        dim // block_size,
        block_size,
        dtype=torch.float32,
        device="cuda",
    )
    b_s = torch.abs(b).amax(dim=1, keepdim=True).amax(dim=3, keepdim=True)
    b_s.clamp_(min=1e-5).div_(448.0)
    b /= b_s
    return b.view(dim, dim).to(torch.float8_e4m3fn), b_s.view(
        dim // block_size, dim // block_size
    )


@pytest.mark.parametrize("bs,dim", [[0, 256], [1, 256], [256, 256]])
@pytest.mark.parametrize("block_size", [128])
@pytest.mark.parametrize("round_scale_to_pow2", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("impl", ["triton"])
@pytest.mark.skipif(
    not has_native_fp8(),
    reason="This test requires the GPU to have native FP8 support",
)
def test_blockfp8_act_quant(
    bs, dim, block_size, round_scale_to_pow2, dtype: torch.dtype, impl, record_benchmark
):
    torch.set_default_dtype(dtype)
    assert dim % block_size == 0, "dim must be divisible by block_size"
    a = torch.randn(bs, dim, dtype=dtype, device="cuda")

    a_fp8, a_s = record_benchmark.run(
        lambda: blockfp8_act_quant(
            a,
            scale_block_size=block_size,
            round_scale_to_pow2=round_scale_to_pow2,
            impl=impl,
        ),
        bs=bs,
        dim=dim,
        impl=impl,
    )
    a_fp8_ref, a_s_ref = record_benchmark.run(
        lambda: blockfp8_act_quant(
            a,
            scale_block_size=block_size,
            round_scale_to_pow2=round_scale_to_pow2,
            impl="torch",
        ),
        bs=bs,
        dim=dim,
        impl="torch",
    )

    assert a_s.dtype == torch.float32
    assert a_s_ref.dtype == torch.float32
    if round_scale_to_pow2:
        assert torch.all((a_s.view(dtype=torch.int32) & 0x007FFFFF) == 0)
        assert torch.all((a_s_ref.view(dtype=torch.int32) & 0x007FFFFF) == 0)
    assert_close(a_fp8.float(), a_fp8_ref.float(), atol=0.15, rtol=0.15)
    assert_close(a_s, a_s_ref, atol=0.15, rtol=0.15)


@pytest.mark.parametrize("bs,dim", [[0, 256], [1, 256], [256, 256], [409472, 6144]])
@pytest.mark.parametrize("block_size", [128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("swiglu_limit", [None, 10.0])
@pytest.mark.parametrize("impl", ["torch", "triton"])
@pytest.mark.skipif(
    not has_native_fp8(),
    reason="This test requires the GPU to have native FP8 support",
)
def test_silu_and_mul_and_blockfp8_act_quant(
    bs, dim, block_size, dtype: torch.dtype, swiglu_limit, impl, record_benchmark
):
    if (
        torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        < bs * dim * dtype.itemsize * 20
    ):
        pytest.skip("No enough device memory on this platform")
    if impl == "triton" and not triton:
        pytest.skip("Triton is not available")

    set_global_args(
        OmegaConf.create({"infer": {"op_impl": "torch"}}),
        need_ensure=False,
        need_preprocess=False,
    )
    torch.set_default_dtype(dtype)
    assert dim % block_size == 0, "dim must be divisible by block_size"
    a = torch.randn(bs, dim * 2, dtype=dtype, device="cuda")

    # Tested: maybe fused op via lazy
    def testee():
        with AssertOpCalled(
            "silu_and_mul_and_blockfp8_act_quant",
            expected_call_cnt=1 if impl == "triton" else 0,
        ):
            return blockfp8_act_quant(
                silu_and_mul(a, swiglu_limit=swiglu_limit, impl=impl),
                scale_block_size=block_size,
                impl=impl,
            )

    a_fp8, a_s = record_benchmark.run(testee, bs=bs, dim=dim, impl=impl)

    # Reference: explicitly non-fused op
    a_fp8_ref, a_s_ref = blockfp8_act_quant(
        eval_lazy(silu_and_mul(a, swiglu_limit=swiglu_limit, impl="torch")),
        scale_block_size=block_size,
        impl="torch",
    )

    assert_close(a_fp8.float(), a_fp8_ref.float(), atol=0.15, rtol=0.15)
    assert_close(a_s.float(), a_s_ref.float(), atol=0.15, rtol=0.15)


@pytest.mark.parametrize("bs,dim", [[256, 6144], [409472, 6144]])
@pytest.mark.parametrize("block_size", [128])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.skipif(
    not has_native_fp8(),
    reason="This test requires the GPU to have native FP8 support",
)
def test_silu_and_mul_oai_and_blockfp8_act_quant_lazy_fusion(
    bs, dim, block_size, dtype: torch.dtype, record_benchmark
):
    if (
        torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        < bs * dim * dtype.itemsize * 20
    ):
        pytest.skip("No enough device memory on this platform")
    if not triton:
        pytest.skip("Triton is not available")

    swiglu_alpha = 1.702
    swiglu_beta = 1.0
    swiglu_limit = 7.0

    set_global_args(
        OmegaConf.create({"infer": {"op_impl": "torch"}}),
        need_ensure=False,
        need_preprocess=False,
    )
    torch.set_default_dtype(dtype)
    assert dim % block_size == 0, "dim must be divisible by block_size"
    a = torch.randn(bs, dim * 2, dtype=dtype, device="cuda")

    def testee():
        with AssertOpCalled(
            "silu_and_mul_and_blockfp8_act_quant",
            expected_call_cnt=1,
        ):
            return blockfp8_act_quant(
                silu_and_mul(
                    a,
                    swiglu_limit=swiglu_limit,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_beta=swiglu_beta,
                    impl="triton",
                ),
                scale_block_size=block_size,
                impl="triton",
            )

    a_fp8, a_s = record_benchmark.run(testee, bs=bs, dim=dim, impl="triton")

    a_fp8_ref, a_s_ref = blockfp8_act_quant(
        eval_lazy(
            silu_and_mul(
                a,
                swiglu_limit=swiglu_limit,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                impl="torch",
            )
        ),
        scale_block_size=block_size,
        impl="torch",
    )

    assert_close(a_fp8.float(), a_fp8_ref.float(), atol=0.15, rtol=0.15)
    assert_close(a_s.float(), a_s_ref.float(), atol=0.15, rtol=0.15)


@pytest.mark.parametrize("E", [128])
@pytest.mark.parametrize("M", [32])
@pytest.mark.parametrize("N", [1024])
@pytest.mark.parametrize("block_size", [128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("swiglu_limit", [None, 10.0])
@pytest.mark.skipif(
    not has_native_fp8(),
    reason="This test requires the GPU to have native FP8 support",
)
def test_silu_and_mul_and_blockfp8_act_quant_with_expert_mask(
    E, M, N, block_size, dtype: torch.dtype, swiglu_limit, record_benchmark
):
    set_global_args(
        OmegaConf.create({"infer": {"op_impl": "torch"}}),
        need_ensure=False,
        need_preprocess=False,
    )
    torch.set_default_dtype(dtype)
    assert N % (2 * block_size) == 0
    a = torch.rand(E, M, N, device="cuda", dtype=torch.bfloat16)
    expert_n_tokens = torch.randint(
        low=0, high=M, size=(E,), device="cuda", dtype=torch.int32
    )

    a_fp8, a_s = record_benchmark.run(
        lambda: silu_and_mul_and_blockfp8_act_quant(
            a,
            expert_n_tokens=expert_n_tokens,
            scale_block_size=block_size,
            swiglu_limit=swiglu_limit,
        ),
        N=N,
        impl="fused",
    )
    a_fp8_ref, a_s_ref = blockfp8_act_quant(
        eval_lazy(
            silu_and_mul(a, expert_n_tokens=expert_n_tokens, swiglu_limit=swiglu_limit)
        ),
        scale_block_size=block_size,
    )

    # fp8 does not support masked_fill, so cast them to bf16 to check
    a_out = a_fp8.to(torch.bfloat16)
    a_out_ref = a_fp8_ref.to(torch.bfloat16)

    # Zero out non-data elements
    mask = torch.arange(M, device="cuda", dtype=torch.int32).repeat(
        E, 1
    ) < expert_n_tokens.view(E, 1)
    a_out[~mask] = 0
    a_out_ref[~mask] = 0
    a_s[~mask] = 0
    a_s_ref[~mask] = 0

    assert_close(a_out.float(), a_out_ref.float(), atol=0.15, rtol=0.15)
    assert_close(a_s.float(), a_s_ref.float(), atol=0.15, rtol=0.15)


@pytest.mark.parametrize("bs", [0, 1, 256])
@pytest.mark.parametrize("dim", [256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skipif(
    not has_native_fp8(),
    reason="This test requires the GPU to have native FP8 support",
)
def test_dequanted_gemm_is_close_to_fp8_gemm(
    bs, dim, dtype: torch.dtype, record_benchmark
):
    torch.set_default_dtype(dtype)
    torch.manual_seed(42)
    block_size = 128
    assert dim % block_size == 0, "dim must be divisible by block_size"
    a = torch.randn(bs, dim, dtype=dtype, device="cuda")
    b, b_s = init_b_and_b_s(dim, block_size)

    a_fp8, a_s = blockfp8_act_quant(a, scale_block_size=block_size)

    std_y = record_benchmark.run(
        lambda: blockfp8_gemm(a_fp8, a_s, b, b_s),
        bs=bs,
        dim=dim,
        impl="fp8_gemm",
    )

    # Dequant from `a_fp8` and `a_s` instead of directly using `a` in dequanted implementation,
    # so the numerical difference is controlled inside the kernels
    dequant_a = (
        (
            a_fp8.to(a_s.dtype).view(bs, dim // block_size, block_size)
            * a_s.view(bs, dim // block_size, 1)
        )
        .to(dtype)
        .view(bs, dim)
    )

    dequant_b = blockfp8_weight_dequant(b, b_s)
    y = torch.nn.functional.linear(dequant_a, dequant_b)

    assert_close(std_y, y, atol=0.15, rtol=0.15)


@pytest.mark.parametrize("impl", ["triton_emulated", "torch_emulated"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skipif(
    not has_native_fp8(),
    reason="This test requires the GPU to have native FP8 support",
)
def test_emulated_dequant_is_close_to_dequant(
    dtype: torch.dtype, impl: str, record_benchmark
):
    torch.set_default_dtype(dtype)
    dim = 256
    block_size = 128
    b, b_s = init_b_and_b_s(dim, block_size)

    emulated_dequant_b = record_benchmark.run(
        lambda: blockfp8_weight_dequant(b, b_s, impl=impl),
        dim=dim,
        impl=impl,
    )
    dequant_b = blockfp8_weight_dequant(b, b_s, impl="triton")

    assert_close(dequant_b, emulated_dequant_b, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not has_native_fp8(),
    reason="This test requires the GPU to have native FP8 support",
)
@pytest.mark.skipif(not triton, reason="triton is not available")
def test_blockfp8_weight_dequant_auto_selects_impl_by_raise_lower_bit_float_to():
    torch.set_default_dtype(torch.bfloat16)
    dim = 256
    block_size = 128
    b, b_s = init_b_and_b_s(dim, block_size)

    # `raise_lower_bit_float_to` larger than one byte declares that the platform
    # cannot run FP8 instructions, so the FP8 bits are decoded by software
    # emulation.
    set_global_args(
        OmegaConf.create({"infer": {"raise_lower_bit_float_to": "bfloat16"}}),
        need_ensure=False,
        need_preprocess=False,
    )
    with AssertOpCalled("blockfp8_weight_dequant", "triton_emulated"):
        emulated_dequant_b = blockfp8_weight_dequant(b, b_s)
    assert_close(
        emulated_dequant_b,
        blockfp8_weight_dequant(b, b_s, impl="triton_emulated"),
        rtol=0,
        atol=0,
    )

    set_global_args(
        OmegaConf.create({"infer": {"raise_lower_bit_float_to": "float8_e4m3fn"}}),
        need_ensure=False,
        need_preprocess=False,
    )
    with AssertOpCalled("blockfp8_weight_dequant", "triton"):
        dequant_b = blockfp8_weight_dequant(b, b_s)
    assert_close(
        dequant_b,
        blockfp8_weight_dequant(b, b_s, impl="triton"),
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(
    not has_native_fp8(),
    reason="This test requires the GPU to have native FP8 support",
)
@pytest.mark.skipif(not triton, reason="triton is not available")
def test_weight_dequant_accepts_both_payload_storages():
    # The payload storage (float8 dtype or raw uint8) is a platform compatibility
    # concern, not a dispatch input: every implementation decodes either form.
    dim = 256
    block_size = 128
    b, b_s = init_b_and_b_s(dim, block_size)
    b_uint8 = b.view(torch.uint8)

    for impl in ("triton", "triton_emulated", "torch_emulated"):
        dequant_b = blockfp8_weight_dequant(b, b_s, impl=impl)
        dequant_b_uint8 = blockfp8_weight_dequant(b_uint8, b_s, impl=impl)
        assert_close(dequant_b, dequant_b_uint8, rtol=0, atol=0)


@pytest.mark.parametrize("bs", [0, 1, 256])
@pytest.mark.parametrize("dim", [256])
@pytest.mark.parametrize("block_size", [128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skipif(
    not has_native_fp8(),
    reason="This test requires the GPU to have native FP8 support",
)
def test_weight_only_gemm_is_close_to_dequanted_gemm(
    bs, dim, block_size, dtype: torch.dtype, record_benchmark
):
    torch.set_default_dtype(dtype)
    a = torch.randn(bs, dim, dtype=dtype, device="cuda")
    b, b_s = init_b_and_b_s(dim, block_size)

    dequant_b = blockfp8_weight_dequant(b, b_s)
    std_y = torch.nn.functional.linear(a, dequant_b)

    y = record_benchmark.run(
        lambda: weight_only_blockfp8_gemm(a, b, b_s),
        bs=bs,
        dim=dim,
        impl="weight_only_gemm",
    )

    assert_close(std_y, y, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("b", [0, 1, 2])
@pytest.mark.parametrize("m", [1, 4000])
@pytest.mark.parametrize("n", [1, 5000])
@pytest.mark.parametrize("h", [64])
@pytest.mark.parametrize("d", [128])
@pytest.mark.parametrize("block_size", [128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("impl", ["triton"])
@pytest.mark.skipif(
    not has_native_fp8(),
    reason="This test requires the GPU to have native FP8 support",
)
def test_blockfp8_index_score_dense_dsv32(
    b, m, n, h, d, block_size, causal, impl, record_benchmark
):
    q_bf16 = torch.randn(b, m, h, d, dtype=torch.bfloat16, device="cuda")
    q_fp8, q_s = blockfp8_act_quant(q_bf16, scale_block_size=block_size)

    k_bf16 = torch.randn(b, n, d, dtype=torch.bfloat16, device="cuda")
    k_fp8, k_s = blockfp8_act_quant(k_bf16, scale_block_size=block_size)

    output = record_benchmark.run(
        lambda: blockfp8_index_score_dense_dsv32(
            q_fp8, q_s, k_fp8, k_s, causal=causal, impl=impl
        ),
        m=m,
        impl=impl,
    )
    output_ref = blockfp8_index_score_dense_dsv32(
        q_fp8, q_s, k_fp8, k_s, causal=causal, impl="torch"
    )

    assert_close(output, output_ref, atol=0.15, rtol=0.15)


@pytest.mark.parametrize("b", [0, 1, 2])
@pytest.mark.parametrize("h", [64])
@pytest.mark.parametrize("d", [128])
@pytest.mark.parametrize("block_size", [128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("softfp8", [False, True])
@pytest.mark.parametrize("impl", ["triton"])
@pytest.mark.skipif(
    not has_native_fp8(),
    reason="This test requires the GPU to have native FP8 support",
)
def test_blockfp8_index_score_ragged_q_dense_k_dsv32(
    b, h, d, block_size, causal, softfp8, impl, record_benchmark
):
    old_seq_len_list = [torch.randint(1, 2047, (1,)).item() for _ in range(b)]
    new_seq_len_list = [torch.randint(2048, 4096, (1,)).item() for _ in range(b)]
    seq_len_delta = BatchedSeqLenDelta(
        old_seq_len_list,
        new_seq_len_list,
        device="cuda",
        use_prefix_lens_static_tensor=False,
        use_position_ids_static_tensor=False,
        use_seq_ids_static_tensor=False,
        use_delta_position_ids_static_tensor=False,
        use_delta_seq_ids_static_tensor=False,
    )

    q_bf16 = torch.randn(
        seq_len_delta.delta_total_len, h, d, dtype=torch.bfloat16, device="cuda"
    )
    q_fp8, q_s = blockfp8_act_quant(q_bf16, scale_block_size=block_size)

    k_bf16 = torch.randn(
        b, seq_len_delta.new.max_len, d, dtype=torch.bfloat16, device="cuda"
    )
    k_fp8, k_s = blockfp8_act_quant(k_bf16, scale_block_size=block_size)

    output = record_benchmark.run(
        lambda: blockfp8_index_score_ragged_q_dense_k_dsv32(
            q_fp8,
            q_s,
            k_fp8,
            k_s,
            seq_len_delta,
            causal=causal,
            softfp8=softfp8,
            impl=impl,
        ),
        b=b,
        impl=impl,
    )
    output_ref = blockfp8_index_score_ragged_q_dense_k_dsv32(
        q_fp8, q_s, k_fp8, k_s, seq_len_delta, causal=causal, impl="torch"
    )

    assert_close(output, output_ref, atol=0.15, rtol=0.15)


@pytest.mark.parametrize("b", [0, 1, 2])
@pytest.mark.parametrize("h", [64])
@pytest.mark.parametrize("d", [128])
@pytest.mark.parametrize("block_size", [128])
@pytest.mark.parametrize("page_size", [64])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("softfp8", [False, True])
@pytest.mark.parametrize("impl", ["triton"])
@pytest.mark.skipif(
    not has_native_fp8(),
    reason="This test requires the GPU to have native FP8 support",
)
def test_blockfp8_index_score_ragged_q_paged_k_dsv32(
    b, h, d, block_size, page_size, causal, softfp8, impl, record_benchmark
):
    old_seq_len_list = [torch.randint(1, 2047, (1,)).item() for _ in range(b)]
    new_seq_len_list = [torch.randint(2048, 4096, (1,)).item() for _ in range(b)]
    seq_len_delta = BatchedSeqLenDelta(
        old_seq_len_list,
        new_seq_len_list,
        device="cuda",
        use_prefix_lens_static_tensor=False,
        use_position_ids_static_tensor=False,
        use_seq_ids_static_tensor=False,
        use_delta_position_ids_static_tensor=False,
        use_delta_seq_ids_static_tensor=False,
    )

    page_cnt_per_sample = ceil_div(seq_len_delta.new.max_len, page_size)
    n_pages = page_cnt_per_sample * b

    q_bf16 = torch.randn(
        seq_len_delta.delta_total_len, h, d, dtype=torch.bfloat16, device="cuda"
    )
    q_fp8, q_s = blockfp8_act_quant(q_bf16, scale_block_size=block_size)

    k_bf16 = torch.randn(n_pages, page_size, d, dtype=torch.bfloat16, device="cuda")
    k_fp8, k_s = blockfp8_act_quant(k_bf16, scale_block_size=block_size)

    page_table = torch.randperm(n_pages, device="cuda", dtype=torch.int32).view(
        b, page_cnt_per_sample
    )

    output = record_benchmark.run(
        lambda: blockfp8_index_score_ragged_q_paged_k_dsv32(
            q_fp8,
            q_s,
            k_fp8,
            k_s,
            seq_len_delta,
            page_table,
            static_max_n=4096,
            causal=causal,
            softfp8=softfp8,
            impl=impl,
        ),
        b=b,
        impl=impl,
    )
    output_ref = blockfp8_index_score_ragged_q_paged_k_dsv32(
        q_fp8,
        q_s,
        k_fp8,
        k_s,
        seq_len_delta,
        page_table,
        static_max_n=4096,
        causal=causal,
        impl="torch",
    )

    assert_close(output, output_ref, atol=0.15, rtol=0.15)


@pytest.mark.parametrize("shape", [(3, 640), (2, 7, 640)])
def test_blockfp8_packed_scales(shape):
    from chitu.device_type import is_nvidia

    if not is_nvidia() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Packed scales require SM100")
    deep_gemm = pytest.importorskip("deep_gemm")
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    groups = shape[0] if len(shape) == 3 else None
    for quantize in (blockfp8_act_quant, silu_and_mul_and_blockfp8_act_quant):
        inputs, kwargs = x, {}
        if quantize is silu_and_mul_and_blockfp8_act_quant:
            inputs = torch.cat((x, x), dim=-1)
            if groups is not None:
                kwargs["expert_n_tokens"] = torch.full(
                    (groups,), shape[-2], device="cuda", dtype=torch.int32
                )
        ref, scale = quantize(inputs, round_scale_to_pow2=True, **kwargs)
        actual, packed = quantize(
            inputs, round_scale_to_pow2=True, packed_ue8m0=True, **kwargs
        )
        expected_scale = deep_gemm.transform_sf_into_required_layout(
            scale,
            shape[-2],
            shape[-1],
            recipe=(1, 128, 128),
            num_groups=groups,
            is_sfa=True,
            disable_ue8m0_cast=False,
        )
        assert torch.equal(actual.view(torch.uint8), ref.view(torch.uint8))
        assert torch.equal(packed, expected_scale)
        assert packed.stride() == expected_scale.stride()


@pytest.mark.parametrize("round_scale_to_pow2", [False, True])
def test_blockfp8_weight_quant_rounding(round_scale_to_pow2):
    from chitu.ops.quant import blockfp8_weight_quant

    w = torch.linspace(-2, 2, 256 * 256, dtype=torch.float32).reshape(256, 256)
    w[:128, :128] = 0
    q, scale = blockfp8_weight_quant(
        w, round_scale_to_pow2=round_scale_to_pow2, rows_per_chunk=128
    )
    blocks = w.view(2, 128, 2, 128)
    amax = blocks.abs().amax(dim=(1, 3))
    expected_scale = amax / 448 if round_scale_to_pow2 else amax
    if round_scale_to_pow2:
        expected_scale = expected_scale.log2().ceil().exp2()
    expected_scale = torch.where(amax > 0, expected_scale, 1.0)
    expected_q = (
        (blocks / expected_scale[:, None, :, None])
        .to(torch.float8_e4m3fn)
        .reshape_as(w)
    )
    torch.testing.assert_close(scale, expected_scale, rtol=0, atol=0)
    assert torch.equal(q.view(torch.uint8), expected_q.view(torch.uint8))


@pytest.mark.parametrize("round_scale_to_pow2", [False, True])
def test_emulated_weight_quant_matches_torch_impl(round_scale_to_pow2):
    # The uint8-storage quantization is a drop-in replacement for the float8-dtype
    # implementation: the payload bytes must match bit for bit. The crafted block
    # pins the scale (amax = 1.0) so its values hit exact rounding ties, subnormals
    # and negative zero after the division; the other blocks add broad value
    # coverage, including a zero block. Runs on CPU, so platforms without FP8
    # hardware execute it too.
    from chitu.ops.quant import blockfp8_weight_quant

    torch.manual_seed(0)
    crafted = torch.zeros(128, 128)
    crafted[0, 0] = 1.0  # Block amax -> scale 1.0 with round_scale_to_pow2=False
    crafted[0, 1] = 0.78125  # 1.5625 * 2^-1: mantissa rounding tie -> nearest even
    crafted[0, 2] = -0.78125
    crafted[0, 3] = 0.0087890625  # 4.5 * 2^-9: subnormal tie -> nearest even
    crafted[0, 4] = 0.01  # 5.12 * 2^-9: subnormal
    crafted[0, 5] = -0.0  # Negative zero
    w = torch.zeros(512, 128)
    w[:128] = crafted
    w[128:256] = torch.randn(128, 128) * 0.05
    w[256:384] = torch.randn(128, 128) * 1e-6
    # w[384:512] stays zero: a zero block uses scale 1.

    torch_q, torch_scale = blockfp8_weight_quant(
        w, round_scale_to_pow2=round_scale_to_pow2, impl="torch"
    )
    uint8_q, uint8_scale = blockfp8_weight_quant(
        w, round_scale_to_pow2=round_scale_to_pow2, impl="torch_emulated"
    )

    assert uint8_q.dtype == torch.uint8
    assert torch.equal(uint8_q, torch_q.view(torch.uint8))
    assert torch.equal(uint8_scale, torch_scale)


def test_blockfp8_weight_quant_auto_selects_impl_by_raise_lower_bit_float_to():
    # `raise_lower_bit_float_to` larger than one byte declares that the platform
    # cannot run FP8 compute, so the payload is produced as raw uint8 bytes (soft
    # FP8) - mirroring `blockfp8_weight_dequant`'s auto selection. Runs on CPU, so
    # platforms without FP8 hardware execute it too.
    from chitu.ops.quant import blockfp8_weight_quant

    w = torch.randn(128, 256, dtype=torch.bfloat16) * 0.02

    set_global_args(
        OmegaConf.create({"infer": {"raise_lower_bit_float_to": "bfloat16"}}),
        need_ensure=False,
        need_preprocess=False,
    )
    with AssertOpCalled("blockfp8_weight_quant", "torch_emulated"):
        uint8_q, _ = blockfp8_weight_quant(w)
    assert uint8_q.dtype == torch.uint8

    set_global_args(
        OmegaConf.create({"infer": {"raise_lower_bit_float_to": "float8_e4m3fn"}}),
        need_ensure=False,
        need_preprocess=False,
    )
    with AssertOpCalled("blockfp8_weight_quant", "torch"):
        torch_q, _ = blockfp8_weight_quant(w)
    assert torch_q.dtype == torch.float8_e4m3fn


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skipif(not deep_gemm, reason="deep_gemm is not available")
@pytest.mark.skipif(not triton, reason="triton is not available")
def test_blockfp8_moe_auto_selects_impl_by_deepgemm_requirements(monkeypatch):
    # The DeepGEMM fused-experts implementations require a bf16 default dtype
    # and UE8M0 (power-of-2) scales on both the weights and the activations on
    # sm_10x. The auto selection must resolve an input violating a requirement
    # to Triton - or refuse, for the DeepGEMM-only per-expert-dense shape -
    # instead of selecting DeepGEMM and failing its runtime check.
    from chitu.quantization.blockfp8 import (
        fused_experts_no_sum_blockfp8_indexed,
        fused_experts_no_sum_blockfp8_per_expert_dense,
    )

    set_global_args(
        OmegaConf.create({"infer": {"raise_lower_bit_float_to": "float8_e4m3fn"}}),
        need_ensure=False,
        need_preprocess=False,
    )
    # The DeepGEMM requirement checks read the default dtype; pin it instead of
    # depending on whatever the preceding tests left.
    monkeypatch.setattr(torch, "get_default_dtype", lambda: torch.bfloat16)

    def resolve(weight_round, act_round):
        return fused_experts_no_sum_blockfp8_indexed.resolve_impl(
            block_shape=[128, 128],
            weight_round_scale_to_pow2=weight_round,
            act_round_scale_to_pow2=act_round,
        )

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 0))

    # Pow2 scales on both sides keep DeepGEMM eligible on sm_10x.
    assert resolve(True, True) == "deepgemm"
    # A non-pow2 scale on either side resolves to Triton.
    assert resolve(False, True) == "triton"
    assert resolve(True, False) == "triton"
    assert resolve(False, False) == "triton"

    # A non-bf16 default dtype resolves to Triton as well.
    with monkeypatch.context() as m:
        m.setattr(torch, "get_default_dtype", lambda: torch.float32)
        assert resolve(True, True) == "triton"

    # On sm_9x DeepGEMM runs FP32 scales: the round flags are irrelevant.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (9, 0))
    assert resolve(False, False) == "deepgemm"

    # The per-expert-dense shape has no Triton implementation, so an input
    # DeepGEMM cannot run is refused; the caller falls back to the per-expert
    # path.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 0))
    with pytest.raises(NotImplementedError):
        fused_experts_no_sum_blockfp8_per_expert_dense.resolve_impl(
            block_shape=[128, 128],
            weight_round_scale_to_pow2=False,
            act_round_scale_to_pow2=True,
        )
