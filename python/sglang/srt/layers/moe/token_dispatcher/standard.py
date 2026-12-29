from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional, Tuple

import torch

from sglang.kernels.ops.moe import ep_touch_balance_local_ids, map_local_topk_ids
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.layers.dp_attention import (
    get_dp_global_num_tokens,
    get_dp_pad_row_bounds,
    get_local_dp_buffer,
    is_allocation_symmetric,
)
from sglang.srt.layers.moe import ep_touch_balance
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.base import (
    BaseDispatcher,
    CombineInput,
    CombineInputFormat,
    DispatchOutput,
    DispatchOutputFormat,
)
from sglang.srt.layers.moe.topk import (
    PremappedTopKOutput,
    StandardTopKOutput,
    TopKOutput,
    TopKOutputChecker,
)
from sglang.srt.layers.moe.utils import (
    get_moe_runner_backend,
    should_use_flashinfer_cutlass_moe_fp4_allgather,
)
from sglang.srt.runtime_context import get_lora, get_parallel
from sglang.srt.utils.common import get_bool_env_var
from sglang.srt.utils.device import get_device, is_cuda, is_hip

_is_cuda = is_cuda()
_is_hip = is_hip()
_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip

from sglang.srt.environ import envs as _envs

_MASK_DP_PAD_MOE = _envs.SGLANG_OPT_MASK_DP_PAD_MOE.get()

if TYPE_CHECKING:
    from sglang.srt.layers.moe.topk import TopKOutput
    from sglang.srt.layers.moe.utils import MoeRunnerBackendLike


try:
    from flashinfer import (
        nvfp4_block_scale_interleave as nvfp4_block_scale_interleave_flashinfer,
    )

    from sglang.srt.layers.quantization.fp4_utils import (
        fp4_quantize as fp4_quantize_flashinfer,
    )
except ImportError:
    fp4_quantize_flashinfer = None
    nvfp4_block_scale_interleave_flashinfer = None


class StandardDispatchOutput(NamedTuple):
    """Standard dispatch output."""

    hidden_states: torch.Tensor
    hidden_states_scale: Optional[torch.Tensor]
    topk_output: TopKOutput
    # Pre-quantized activation for ``hidden_states``, which itself stays bf16:
    # either a (q, scale) pair (per-token-group-128 fp8, q rows padded to a
    # multiple of 4) or an ``Mxfp8RoutedInputPreQuant``.
    hidden_states_pre_quant: Optional[Tuple] = None

    @property
    def format(self) -> DispatchOutputFormat:
        return DispatchOutputFormat.STANDARD


assert isinstance(StandardDispatchOutput, DispatchOutput)


class StandardCombineInput(NamedTuple):
    """Standard combine input."""

    hidden_states: torch.Tensor

    @property
    def format(self) -> CombineInputFormat:
        return CombineInputFormat.STANDARD


assert isinstance(StandardCombineInput, CombineInput)


def _map_topk_ids_to_local_experts(
    topk_ids: torch.Tensor, local_expert_mapping: torch.Tensor
) -> torch.Tensor:
    """Map global expert ids while preserving the ``-1`` drop sentinel."""
    return torch.where(
        topk_ids < 0,
        -1,
        local_expert_mapping[topk_ids.clamp_min(0)],
    )


def _keeps_global_expert_ids(backend: Optional[MoeRunnerBackendLike]) -> bool:
    return backend is not None and (
        backend.is_flashinfer_cutlass()
        or backend.is_flashinfer_cutedsl()
        or backend.is_flashinfer_trtllm()
        or backend.is_flashinfer_trtllm_routed()
        or backend.is_hpc_ops()
        or backend.is_flashinfer_megamoe()
        or backend.is_flashinfer_mxfp4()
    )


class StandardDispatcher(BaseDispatcher):
    def __init__(self, moe_runner_config: MoeRunnerConfig):
        super().__init__()
        self.moe_ep_size = get_parallel().moe_ep_size
        backend = moe_runner_config.runner_backend
        self.runner_backend = backend
        self.enable_flashinfer_cutlass_moe = (
            backend is not None and backend.is_flashinfer_cutlass()
        )
        self.enable_flashinfer_mxfp4_moe = (
            backend is not None and backend.is_flashinfer_mxfp4()
        )
        self.enable_flashinfer_trtllm_routed_moe = (
            backend is not None and backend.is_flashinfer_trtllm_routed()
        )
        self.use_aiter_moe_runner = backend is not None and backend.is_aiter()
        self.skip_local_expert_mapping = _keeps_global_expert_ids(backend)
        if (
            self.moe_ep_size > 1
            and (
                _keeps_global_expert_ids(get_moe_runner_backend())
                != self.skip_local_expert_mapping
            )
            and (get_lora().enable_lora or get_lora().lora_paths)
        ):
            raise ValueError(
                "LoRA with expert parallelism requires the layer's MoE runner "
                "to use the requested runner's expert-ID convention."
            )
        self.num_experts = moe_runner_config.num_experts
        self.num_local_experts = moe_runner_config.num_local_experts
        self.num_local_shared_experts = moe_runner_config.num_fused_shared_experts
        self.num_local_routed_experts = (
            self.num_local_experts - self.num_local_shared_experts
        )
        self.moe_ep_rank = get_parallel().moe_ep_rank
        self.local_expert_mapping = None
        self.expert_mask_gpu = None
        self.ring_layout = ep_touch_balance.layout_for_layer(
            self.num_experts, self.moe_ep_size
        )
        if self.ring_layout is not None and not (
            _is_cuda
            and not self.skip_local_expert_mapping
            and not self.use_aiter_moe_runner
            and self.num_local_shared_experts == 0
        ):
            # The ring placement is already loaded; the stock map would treat
            # logical ids as physical slots and run the wrong experts.
            raise ValueError(
                "SGLANG_OPT_MOE_EP_TOUCH_BALANCE needs CUDA, a runner on local expert "
                "ids (not aiter) and no fused shared experts"
            )
        # Per-layer histogram scratch of the touch-balance kernel; built here,
        # never lazily: a buffer first zeroed inside a graph capture is garbage until
        # that graph replays, and ranks would then disagree on owners.
        self.touch_balance_scratch = None
        self._build_touch_balance_scratch()

    @property
    def prebuild_pending(self) -> bool:
        # Not for aiter, whose expert_mask_gpu follows the mapping;
        # the lazy build skips both for non-standard top-k, known only at dispatch.
        return (
            self.moe_ep_size > 1
            and not self.skip_local_expert_mapping
            and not self.use_aiter_moe_runner
            and self.local_expert_mapping is None
        )

    def prebuild(self) -> None:
        if self.prebuild_pending:
            self.local_expert_mapping = self._build_local_expert_mapping()

    def _build_touch_balance_scratch(self) -> None:
        if self.ring_layout is None or self.touch_balance_scratch is not None:
            return
        # Zeroed once; each kernel call leaves its histogram zero again.
        self.touch_balance_scratch = torch.zeros(
            self.ring_layout.scratch_numel, dtype=torch.int32, device=get_device()
        )
        ep_touch_balance.stats_acc(self.touch_balance_scratch.device)

    def _build_local_expert_mapping(self) -> torch.Tensor:
        # Global expert id -> local slot, -1 for experts held elsewhere;
        # fused shared experts take the last ids, behind the routed slots.
        device = get_device()
        routed = self.num_local_routed_experts
        mapping = torch.full((self.num_experts,), -1, dtype=torch.int32, device=device)
        mapping[self.moe_ep_rank * routed : (self.moe_ep_rank + 1) * routed] = (
            torch.arange(0, routed, dtype=torch.int32, device=device)
        )
        if self.num_local_shared_experts > 0:
            mapping[-self.num_local_shared_experts :] = torch.arange(
                routed,
                routed + self.num_local_shared_experts,
                dtype=torch.int32,
                device="cpu",
            )
        return mapping

    def local_topk_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """This EP rank's local slots of global ``topk_ids`` [rows, top_k] (-1: runs elsewhere),
        with DP pad rows dropped; under the ring layout every rank must pass identical ids."""
        return self._local_topk_ids(topk_ids)

    def _local_topk_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        if self.ring_layout is not None:
            return self._touch_balance_local_topk_ids(topk_ids)
        if not (_MASK_DP_PAD_MOE and _is_cuda):
            return _map_topk_ids_to_local_experts(topk_ids, self.local_expert_mapping)
        # DP-attention MAX_LEN pad rows carry stale tokens whose routes pull extra
        # experts into the grouped GEMM; -1 drops them (zero routed output).
        bounds = get_dp_pad_row_bounds(topk_ids.shape[0])
        dp_real_rows, dp_slot_rows = bounds if bounds is not None else (None, 0)
        return map_local_topk_ids(
            topk_ids.contiguous(),
            self.local_expert_mapping,
            dp_real_rows=dp_real_rows,
            dp_slot_rows=dp_slot_rows,
        )

    def _touch_balance_local_topk_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        # topk_ids are logical (no EPLB dispatch); every EP rank sees the same rows,
        # so all ranks agree on which one runs each route.
        bounds = get_dp_pad_row_bounds(topk_ids.shape[0]) if _MASK_DP_PAD_MOE else None
        dp_real_rows, dp_slot_rows = bounds if bounds is not None else (None, 0)
        return ep_touch_balance_local_ids(
            topk_ids.contiguous(),
            ep_rank=self.moe_ep_rank,
            ep_size=self.moe_ep_size,
            num_local_primary=self.ring_layout.num_local_primary,
            scratch=self.touch_balance_scratch,
            stats=ep_touch_balance.stats_acc(self.touch_balance_scratch.device),
            dp_real_rows=dp_real_rows,
            dp_slot_rows=dp_slot_rows,
        )

    def dispatch(
        self, hidden_states: torch.Tensor, topk_output: TopKOutput
    ) -> StandardDispatchOutput:

        needs_dp_allgather = should_use_flashinfer_cutlass_moe_fp4_allgather()
        use_fp4_payload = (
            needs_dp_allgather
            and self.enable_flashinfer_cutlass_moe
            and self.quant_config.get("input_global_scale") is not None
        )
        if needs_dp_allgather and not use_fp4_payload:
            if TopKOutputChecker.format_is_bypassed(topk_output):
                topk_output = topk_output.to_standard()
            topk_weights, topk_ids, hidden_states = get_parallel().tp_group.all_gatherv(
                [topk_output.topk_weights, topk_output.topk_ids, hidden_states],
                sizes=get_dp_global_num_tokens(),
            )
            topk_output = StandardTopKOutput(
                topk_weights, topk_ids, topk_output.router_logits
            )
            hidden_states_scale = None
        elif needs_dp_allgather:
            # all-gather fp4 hidden states
            if (
                fp4_quantize_flashinfer is None
                or nvfp4_block_scale_interleave_flashinfer is None
            ):
                raise RuntimeError(
                    "FlashInfer fp4_quantize and nvfp4_block_scale_interleave "
                    "are required for the flashinfer_cutlass FP4 all-gather "
                    "path."
                )
            global_scale = self.quant_config.get("input_global_scale", None)
            assert global_scale is not None, "input_global_scale is not set"
            topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids

            # Quantize before comm, swizzle after.
            with use_symmetric_memory(
                get_parallel().tp_group, disabled=not is_allocation_symmetric()
            ):
                if hidden_states.shape[0] > 0:
                    x, x_sf = fp4_quantize_flashinfer(
                        hidden_states, global_scale, is_sf_swizzled_layout=False
                    )
                else:
                    x_col = hidden_states.shape[1]
                    x = torch.zeros(
                        0, x_col // 2, dtype=torch.uint8, device=hidden_states.device
                    )
                    x_sf = torch.zeros(
                        0, x_col // 16, dtype=torch.uint8, device=hidden_states.device
                    )
            topk_weights, topk_ids, x, x_sf = get_parallel().tp_group.all_gatherv(
                [topk_weights, topk_ids, x, x_sf], sizes=get_dp_global_num_tokens()
            )
            # TODO: fuse into cutlass moe
            x_sf = nvfp4_block_scale_interleave_flashinfer(x_sf)

            hidden_states = x
            hidden_states_scale = x_sf
            topk_output = StandardTopKOutput(
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                router_logits=topk_output.router_logits,  # never tested
            )
        else:
            hidden_states = hidden_states
            hidden_states_scale = None

        if (
            self.moe_ep_size > 1
            and not self.skip_local_expert_mapping
            and TopKOutputChecker.format_is_standard(topk_output)
            and self.local_expert_mapping is None
        ):
            self.local_expert_mapping = self._build_local_expert_mapping()

        if self.local_expert_mapping is not None and not self.skip_local_expert_mapping:
            if self.use_aiter_moe_runner and self.expert_mask_gpu is None:
                self.expert_mask_gpu = (
                    (
                        (self.local_expert_mapping >= 0)
                        & (self.local_expert_mapping < self.num_local_experts)
                    )
                    .to(torch.int32)
                    .to(device="cuda")
                )
            elif not self.use_aiter_moe_runner:
                # Premapped ids arrive local with pad rows dropped (route-at-source dispatch).
                if isinstance(topk_output, PremappedTopKOutput):
                    pass
                elif TopKOutputChecker.format_is_standard(topk_output):
                    topk_output = topk_output._replace(
                        topk_ids=self._local_topk_ids(topk_output.topk_ids)
                    )

        return StandardDispatchOutput(
            hidden_states=hidden_states,
            hidden_states_scale=hidden_states_scale,
            topk_output=topk_output,
        )

    def combine(self, combine_input: StandardCombineInput) -> torch.Tensor:
        (hidden_states,) = combine_input
        if should_use_flashinfer_cutlass_moe_fp4_allgather():
            hidden_states, global_hidden_states = (
                get_local_dp_buffer(get_parallel().tp_group),
                hidden_states,
            )
            get_parallel().tp_group.reduce_scatterv(
                global_hidden_states,
                output=hidden_states,
                sizes=get_dp_global_num_tokens(),
            )
        return hidden_states
