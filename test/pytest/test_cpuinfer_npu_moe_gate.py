import torch
import pytest


from chitu.ops.moe_gate import moe_gate
from chitu.testing import assert_close

from chitu.optdep import triton, cpuinfer


def cpuinfer_moe_gate(qlen, scores, correction_bias, CPUInfer, cpu_moe_gate, topk):
    indices = torch.zeros((qlen, topk), dtype=torch.int64).contiguous()
    weights = torch.zeros((qlen, topk), dtype=torch.bfloat16).contiguous()

    CPUInfer.submit(
        cpu_moe_gate.forward(
            qlen,
            scores.data_ptr(),
            correction_bias.data_ptr() if correction_bias is not None else 0,
            indices.data_ptr(),
            weights.data_ptr(),
        )
    )
    CPUInfer.sync()

    return indices, weights


@pytest.mark.skipif(not cpuinfer, reason="cpuinfer module not available")
@pytest.mark.parametrize("num_experts", [8, 16])
@pytest.mark.parametrize("num_expert_groups", [1, 2])
@pytest.mark.parametrize("topk_group", [1])
@pytest.mark.parametrize("topk", [1, 2])
@pytest.mark.parametrize("qlen", [4, 8])
@pytest.mark.parametrize("score_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize(
    "topk_as_topk_group_criteria,use_correction_bias", [(2, True), (1, False)]
)
def test_moe_gate(
    num_experts,
    num_expert_groups,
    topk_group,
    topk_as_topk_group_criteria,
    topk,
    qlen,
    score_func,
    use_correction_bias,
    record_benchmark,
):
    if num_experts % num_expert_groups != 0:
        pytest.skip("num_experts must be divisible by num_expert_groups")

    group_max_len = 1024
    hidden_type = 30

    CPUInfer = cpuinfer.CPUInfer("physical_core")

    config = cpuinfer.moe_gate.MoEGateConfig(
        num_experts,
        num_expert_groups,
        topk,
        topk_group,
        group_max_len,
        score_func,
        use_correction_bias,
        hidden_type,
    )
    cpu_moe_gate = cpuinfer.moe_gate.MoEGate(config)

    torch.manual_seed(42)
    scores = torch.randn((qlen, num_experts), dtype=torch.bfloat16).contiguous()

    correction_bias = None
    if use_correction_bias:
        correction_bias = torch.randn((num_experts,), dtype=torch.bfloat16).contiguous()

    cpuinfer_indices, cpuinfer_weights = record_benchmark.run(
        lambda: cpuinfer_moe_gate(
            qlen, scores, correction_bias, CPUInfer, cpu_moe_gate, topk
        ),
        num_experts=num_experts,
        impl="cpuinfer",
    )

    # cpuinfer keeps the selection scores in fp32 (like the CUDA kernel), while the
    # torch reference rounds them to the input dtype, so a near tie can select
    # different (equally good) experts. Run the reference on fp32 upcasts of the
    # same values, so both sides select in fp32 and the expert comparison below is
    # like-for-like. bf16 -> fp32 is value-exact, so the upcast does not change the
    # input values, only the reference's internal precision.
    torch_indices, torch_weights = moe_gate(
        scores.to(torch.float32),
        topk,
        num_expert_group=num_expert_groups,
        topk_group=topk_group,
        topk_as_topk_group_criteria=topk_as_topk_group_criteria,
        e_score_correction_bias=(
            correction_bias.to(torch.float32) if correction_bias is not None else None
        ),
        score_func=score_func,
        impl="torch",
    )

    assert torch.all(
        torch.sort(cpuinfer_indices, dim=1).values
        == torch.sort(torch_indices, dim=1).values
    ), "CPU and PyTorch implementations selected different experts"

    assert_close(
        cpuinfer_weights.to(torch.float32),
        torch_weights.to(torch.float32),
        rtol=1e-2,
        atol=1e-2,
    )
