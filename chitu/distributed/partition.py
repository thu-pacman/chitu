# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from itertools import accumulate
from typing import Optional

from chitu.moe.impl import MoEImplBase, MoEImplEP
from chitu.moe.load_balancer import get_moe_load_planner
from chitu.global_vars import get_global_args


def compute_local_batch_size_dist_in_dp(
    global_batch_size: int, dp_size: int
) -> list[int]:
    return [
        global_batch_size // dp_size + int(i < global_batch_size % dp_size)
        for i in range(dp_size)
    ]


def compute_prefill_chunk_size_dist_in_dp(
    global_chunk_size: int, dp_size: int
) -> list[int]:
    """Per-DP-rank prefill token budget of one scheduling step.

    `infer.prefill_chunk_size` is the GLOBAL (total) prefill chunk size across all DP
    ranks. Each DP rank's scheduler packs its share of the global budget per step;
    the remainder of an uneven split goes to the low ranks, so rank 0 always has the
    largest budget.
    """
    return [
        global_chunk_size // dp_size + int(i < global_chunk_size % dp_size)
        for i in range(dp_size)
    ]


def compute_layer_dist_in_pp(pp_size: int):
    args = get_global_args()
    assert args is not None
    num_layers = args.models.n_layers + int(args.infer.mtp_size > 1)
    if pp_size > 1 and getattr(args.models, "type", None) == "deepseek-v4.1":
        # This boundary keeps Engram on the first stage and starts a new
        # shared KV and index group on the stage that also owns DSpark.
        split = args.models.candidate_source_layer
        partition = [split, num_layers - split]
        if pp_size != 2 or args.infer.pp_layer_partition not in (None, partition):
            raise ValueError(
                f"DeepSeek-V4.1 requires PP2 with pp_layer_partition={partition}"
            )
        return partition
    if args.infer.pp_layer_partition is not None:
        assert (
            len(args.infer.pp_layer_partition) == pp_size
            and sum(args.infer.pp_layer_partition) == num_layers
        ), (
            f"pp_layer_partition must be a list of length {pp_size} and sum up to "
            f"{num_layers} (models.n_layers={args.models.n_layers}), got "
            f"{list(args.infer.pp_layer_partition)}"
            + (
                f"; infer.mtp_size={args.infer.mtp_size} > 1 adds one synthetic "
                "MTP layer, so add 1 to the last stage"
                if args.infer.mtp_size > 1
                else ""
            )
        )
        # Copy the list so we never mutate the Hydra/OmegaConf input in place.
        num_layers_of_each_rank = list(args.infer.pp_layer_partition)
    else:
        num_layers_of_each_rank = [
            num_layers // pp_size + (1 if i < num_layers % pp_size else 0)
            for i in range(pp_size)
        ]
        # If non-divisible, make the fisrst and the last rank to have fewer layers, because they have pre-layers and post-layers
        if pp_size > 2 and num_layers_of_each_rank[0] > num_layers_of_each_rank[-2]:
            num_layers_of_each_rank[0] -= 1
            num_layers_of_each_rank[-2] += 1
    if pp_size > 1 and getattr(args.models, "type", None) == "glm-5-4":
        # Both passes use the same weights, residuals and sparse index groups.
        # Move automatic cuts to a loop boundary so no activation has to travel
        # backwards through the pipeline.
        start = args.models.loop_prelude_layers
        end = start + args.models.loop_layers
        cuts = [0, *accumulate(num_layers_of_each_rank)]
        for i in range(1, pp_size):
            if start < cuts[i] < end:
                if args.infer.pp_layer_partition is not None:
                    raise ValueError(
                        f"GLM-5.4 PP cannot split loop layers [{start}, {end})"
                    )
                cuts[i] = min(
                    (start, end), key=lambda boundary: abs(cuts[i] - boundary)
                )
        num_layers_of_each_rank = [b - a for a, b in zip(cuts, cuts[1:])]
        if min(num_layers_of_each_rank) <= 0:
            raise ValueError(
                f"Set infer.pp_layer_partition to keep GLM-5.4 layers [{start}, {end}) on one stage"
            )
    return num_layers_of_each_rank


def compute_expert_dist_in_ep(
    num_moe_layers: int, moe_impl: Optional[MoEImplBase]
) -> list[list[list[int]]]:
    """
    Return local experts IDs

    Args:
        num_moe_layers: Number of MoE layers. Dense layers are NOT included.
        moe_impl: The MoEImplBase object.

    Returns:
        [[[Expert IDs] for each MoE layer] for each EP rank]. IDs include routed experts and
            fused shared experts. Fused experts are numbered after routed experts. Non-fused
            shared experts are not included.
    """

    if isinstance(moe_impl, MoEImplEP):
        enable_dynamic_load_balance = get_global_args().infer.moe_lb_trigger > 0
        if enable_dynamic_load_balance:
            planner = get_moe_load_planner()
            return [
                [
                    planner.get_current_mapping(layer_id)[ep_rank]
                    for layer_id in moe_impl.moe_layer_id_list
                ]
                for ep_rank in range(moe_impl.ep_size)
            ]
        else:
            return [
                [
                    moe_impl.load_balancer[layer_id].get_local_experts(ep_rank)
                    for layer_id in moe_impl.moe_layer_id_list
                ]
                for ep_rank in range(moe_impl.ep_size)
            ]
    else:
        return [[list(range(moe_impl.n_experts))] * num_moe_layers] * moe_impl.ep_size
