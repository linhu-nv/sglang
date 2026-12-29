"""Route MoE rows on their source rank and gather them sparsely (SGLANG_OPT_SM120_MOE_SPARSE_DISPATCH).

Under attention DP with a TP/EP MoE every rank otherwise gathers all ranks' rows and routes all
of them. Here each rank routes only its own rows, and the sparse dispatch ships every row with its
ids and weights only to the ranks owning one of its experts; those receive local expert ids and
skip the router, and the rows they own none of arrive as zeros. Under the ring EP touch balance
a row goes to the homes and replica holders of its experts, every rank receives every real
row's global ids, and the layer's own balance (the dense path's) picks the running ranks.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    get_dp_pad_row_bounds,
    world_dp_gather_enabled,
)
from sglang.srt.layers.moe import moe_l2_stage
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
from sglang.srt.layers.moe.topk import (
    PremappedTopKOutput,
    TopK,
    TopKOutput,
    TopKOutputChecker,
    TopKOutputFormat,
    is_expert_remapping_enabled,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import is_hip

_is_hip = is_hip()
# id(moe) -> why the layer's routing or runner keeps it dense (None: it fits); load-time facts.
_LAYER_REJECT: dict[int, Optional[str]] = {}


def sparse_dispatch_handle(
    moe,
    local_rows: torch.Tensor,
    global_rows: int,
    forward_batch,
    *,
    shared_runs_locally: bool,
):
    """``(handle, None)`` when this MoE input gather takes the sparse path, else ``(None, reason)``
    with the first predicate that kept it dense (``reason`` None: the path is not built).

    Rank-uniform: every input here is identical on all TP ranks, so all ranks take the same path.
    The caller must hand the returned routing to the MoE (``forward_normal(source_topk=...)``):
    rows this rank owns no expert of are zero in the gathered buffer.
    """
    if not envs.SGLANG_OPT_SM120_MOE_SPARSE_DISPATCH.get() or _is_hip:
        return None, None
    handle = get_parallel().tp_group.sparse_row_dispatch_handle()
    if handle is None:
        return None, None
    if id(moe) not in _LAYER_REJECT:
        _LAYER_REJECT[id(moe)] = layer_reject_reason(moe, handle)
    reason = _LAYER_REJECT[id(moe)] or _pass_reject_reason(
        moe,
        handle,
        local_rows,
        global_rows,
        forward_batch,
        shared_runs_locally=shared_runs_locally,
    )
    return (None, reason) if reason is not None else (handle, None)


def layer_reject_reason(moe, handle) -> Optional[str]:
    """The first load-time fact that keeps this MoE layer off the sparse path, or None when
    its routing is one ``route_source_rows`` reproduces and its forward reaches forward_normal."""
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.layers.moe.flashinfer_moe_ep import fi_moe_ep_overlay_enabled
    from sglang.srt.layers.moe.gluon_backend import should_use_gluon_moe
    from sglang.srt.layers.moe.utils import get_moe_runner_backend
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    if moe.is_hash:
        return "hash"
    if moe.is_nextn:
        return "nextn"
    topk = moe.topk
    if (
        not isinstance(topk, TopK)
        or topk.topk_config.output_format != TopKOutputFormat.STANDARD
    ):
        return "topk"
    if topk.enable_waterfill or topk.waterfill_balancer is not None:
        return "waterfill"
    if moe.num_fused_shared_experts != 0:
        return "fused_shared"
    if moe._enable_a2a_moe or not get_moe_a2a_backend().is_none():
        return "a2a"
    if (
        get_moe_runner_backend().is_flashinfer_trtllm()
        or fi_moe_ep_overlay_enabled()
        or should_use_gluon_moe(moe)
    ):
        return "runner"
    dispatcher = moe.experts.dispatcher
    if (
        not isinstance(dispatcher, StandardDispatcher)
        or dispatcher.use_aiter_moe_runner
        or dispatcher.skip_local_expert_mapping
        or dispatcher.num_local_shared_experts != 0
    ):
        return "dispatcher"
    ring = dispatcher.ring_layout
    # The handle's kernels deliver either local ids (plain layout) or global ids (ring).
    if (ring is not None) != handle.ring:
        return "ring"
    # Ring layers hold 7 replicas behind their primaries; routes name logical experts.
    num_logical = ring.num_logical if ring is not None else dispatcher.num_experts
    num_primary = (
        ring.num_local_primary
        if ring is not None
        else dispatcher.num_local_routed_experts
    )
    if (
        num_logical != handle.num_experts
        or num_primary != handle.experts_per_rank
        or dispatcher.moe_ep_size != handle.world_size
        or dispatcher.moe_ep_rank != handle.rank
        or moe.top_k != handle.top_k
    ):
        return "experts"
    moe_exec = get_exec().moe
    # The ring's redundant experts are its replicas, placed by the ring map (ring_layout_or_none
    # refuses EPLB and dispatch algorithms), so routes stay logical as the ring balance needs.
    remapped = (
        moe_exec.enable_eplb or moe_exec.ep_dispatch_algorithm is not None
        if ring is not None
        else is_expert_remapping_enabled()
        or moe_exec.ep_dispatch_algorithm in ("fake", "lp")
    )
    if remapped:
        return "remap"
    # Both read routing as every rank's gathered rows, here only the own rows exist.
    if (
        topk.topk_config.allow_routed_experts_capture
        and get_global_experts_capturer() is not None
    ):
        return "capture"
    if get_exec().moe.expert_distribution_recorder_mode is not None:
        return "recorder"
    return None


def _pass_reject_reason(
    moe,
    handle,
    local_rows: torch.Tensor,
    global_rows: int,
    forward_batch,
    *,
    shared_runs_locally: bool,
) -> Optional[str]:
    parallel = get_parallel()
    padding = forward_batch.dp_padding_mode
    # A shared expert on the gathered buffer would read the stale rows.
    if not (shared_runs_locally or moe.shared_experts is None):
        return "shared"
    if (
        not local_rows.is_cuda
        or local_rows.dtype != torch.bfloat16
        or local_rows.dim() != 2
        or local_rows.shape[1] != handle.row_elems
    ):
        return "input"
    if padding is None or not padding.is_max_len():
        return "padding"
    if global_rows != handle.world_size * local_rows.shape[0]:
        return "gather"
    if (
        parallel.attn_tp_size != 1
        or parallel.attn_cp_size != 1
        or world_dp_gather_enabled()
        or is_in_tc_piecewise_cuda_graph()
    ):
        return "parallel"
    if not handle.admits(local_rows.shape[0]):
        return "rows"
    return None


def route_and_dispatch(
    moe,
    handle,
    global_rows: torch.Tensor,
    local_rows: torch.Tensor,
    input_ids: Optional[torch.Tensor],
    *,
    l2_stage_row: Optional[int] = None,
) -> PremappedTopKOutput:
    """Route ``local_rows`` (token ids ``input_ids``) here, then gather the rows this rank owns
    an expert of into ``global_rows`` [8m, hidden]; returns their local top-k for ``forward_normal``.
    ``l2_stage_row``: the layer's MoE L2 stage row, whose exact own-row slots are staged into L2
    on a side stream while the push and receive run (outputs unchanged)."""
    local_rows = local_rows.contiguous()
    topk_output = route_source_rows(moe, local_rows, input_ids)
    weights_dtype = topk_output.topk_weights.dtype
    ids = topk_output.topk_ids.to(torch.int32).contiguous()
    weights = topk_output.topk_weights.to(torch.float32).contiguous()
    # Pad rows are dropped at their source: the receiver never infers them.
    bounds = get_dp_pad_row_bounds(global_rows.shape[0])
    real_rows_ptr = bounds[0].data_ptr() if bounds is not None else 0
    if l2_stage_row is not None and handle.ring:
        # The push and receive are PCIe-bound and leave DRAM idle.
        moe_l2_stage.stage_dispatch(
            l2_stage_row,
            ids,
            bounds[0] if bounds is not None else None,
            handle.rank,
        )
    out_ids, out_weights = handle.dispatch(
        global_rows, local_rows, ids, weights, real_rows_ptr
    )
    if handle.ring:
        # Every rank received the same global ids of every real row, so the dense path's ring
        # balance picks the same running rank for each route on all ranks.
        out_ids = moe.experts.dispatcher.local_topk_ids(out_ids)
    return PremappedTopKOutput(
        topk_weights=out_weights.to(weights_dtype),
        topk_ids=out_ids,
        router_logits=None,
    )


def route_source_rows(
    moe, rows: torch.Tensor, input_ids: Optional[torch.Tensor]
) -> TopKOutput:
    """The dense path's router on this rank's own rows: its gate and its selector, which on
    DSV4.1 vision layers biases image-token rows (vision_topk reads each row's token id)."""
    topk_output = moe.route_rows(
        rows,
        gemm_output_zero_allocator=None,
        row_input_ids=ids_for_rows(input_ids, rows.shape[0]),
        use_vision_topk=moe.routes_with_vision_bias,
    )
    if not TopKOutputChecker.format_is_standard(topk_output):
        raise RuntimeError("MoE sparse dispatch needs standard top-k output")
    return topk_output


def ids_for_rows(
    input_ids: Optional[torch.Tensor], num_rows: int
) -> Optional[torch.Tensor]:
    """``input_ids`` cut or zero-padded to ``num_rows``: eager MAX_LEN batches pad the hidden
    rows but not always the ids, and pad rows are dropped at their source, so any id serves them."""
    if input_ids is None or input_ids.shape[0] == num_rows:
        return input_ids
    if input_ids.shape[0] > num_rows:
        return input_ids[:num_rows]
    padded = input_ids.new_zeros((num_rows,))
    padded[: input_ids.shape[0]].copy_(input_ids)
    return padded


def note_dense_dispatch(reject: Optional[str]) -> None:
    """Count a dense MoE input gather for the decode log, when the sparse path is built, under
    the predicate that kept it dense ("caller": its caller does not take source routing)."""
    if get_parallel().tp_group.sparse_row_dispatch_handle() is not None:
        from sglang.srt.distributed.device_communicators.sparse_row_dispatch import (
            note_graph_dispatch,
        )

        note_graph_dispatch(reject=reject or "caller")


def note_sparse_dispatch() -> None:
    from sglang.srt.distributed.device_communicators.sparse_row_dispatch import (
        note_graph_dispatch,
    )

    note_graph_dispatch(reject=None)
