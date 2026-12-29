# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""How a DeepSeek MoE block partitions its shared expert over the TP ranks."""

import itertools
from typing import Optional

from sglang.srt.environ import envs
from sglang.srt.layers.linear import (
    LinearParallelGroup,
    WeightSlice,
    resolve_linear_parallel_group,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.log_utils import print_info_once, print_warning_once

# The SM12x b12x MXFP8 dense GEMM needs K % 128 == 0; any other K takes the
# CUTLASS kernel (fp8_utils._b12x_or_cutlass_mxfp8_linear).
SHARED_EXPERT_SLICE_BLOCK = 128


def shared_expert_parallel_group(
    intermediate_size: int, *, replicated: bool
) -> LinearParallelGroup:
    """Replicated, the even TP split, or (SGLANG_OPT_SHARED_EXPERT_BLOCK_SHARD)
    a block-aligned uneven TP split. Both splits leave a partial output that
    the MoE output's TP sum completes."""
    if not envs.SGLANG_OPT_SHARED_EXPERT_BLOCK_SHARD.get():
        return "replicated" if replicated else "tp"
    if replicated:
        print_warning_once(
            "SGLANG_OPT_SHARED_EXPERT_BLOCK_SHARD has no effect: the shared expert "
            "is replicated (SGLANG_SHARED_EXPERT_TP1 or an A2A MoE backend)."
        )
        return "replicated"
    if get_parallel().attn_dp_size != 1:
        return "tp"
    tp_rank, tp_size = resolve_linear_parallel_group("tp")
    widths = block_aligned_widths(
        intermediate_size, num_parts=tp_size, block=SHARED_EXPERT_SLICE_BLOCK
    )
    if widths is None:
        return "tp"
    start = sum(widths[:tp_rank])
    print_info_once(
        f"Shared expert block shard: {intermediate_size} split {widths} over "
        f"TP{tp_size}; TP rank {tp_rank} owns [{start}, {start + widths[tp_rank]})."
    )
    return WeightSlice(
        index=start // widths[tp_rank],
        num_slices=intermediate_size // widths[tp_rank],
    )


def block_aligned_widths(
    total: int, *, num_parts: int, block: int
) -> Optional[list[int]]:
    """Widths of ``num_parts`` contiguous slices of ``total``, each a multiple
    of ``block``, wider slices first. Every width divides its slice's offset
    and ``total``, so each slice is one of equal slices of ``total``. None when
    the even split is already block-aligned or no such split exists."""
    if num_parts == 1 or (total % num_parts == 0 and total // num_parts % block == 0):
        return None
    num_blocks, remainder = divmod(total, block)
    if remainder or num_blocks < num_parts:
        return None
    base, extra = divmod(num_blocks, num_parts)
    widths = [(base + (part < extra)) * block for part in range(num_parts)]
    offsets = itertools.accumulate(widths[:-1], initial=0)
    if any(offset % width or total % width for offset, width in zip(offsets, widths)):
        return None
    return widths
