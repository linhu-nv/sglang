"""SM120 b12x.gemm.wo_projection (fused inv_rope + MXFP8 wo_a + wo_b) helper for DeepSeek-V4."""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.runtime_context import get_parallel, get_platform

logger = logging.getLogger(__name__)

_B12X_WO_MAX_TOKENS = 384
# Rows up to which a second plan, sized for them, serves the projection; 0 means off.
_B12X_WO_DECODE_MAX_TOKENS = min(
    envs.SGLANG_OPT_SM120_B12X_WO_DECODE_MAX_TOKENS.get(), _B12X_WO_MAX_TOKENS
)
_B12X_WO_PLAN_CACHE: dict = {}
# First row count the decode plan served, logged once per process.
_B12X_WO_DECODE_PLAN_USED: list = []
_B12X_WO_COS_SIN_CACHE: dict = {}
_DIRECT_WEIGHT_UPDATE_ERROR = (
    "Online weight updates are not supported while SGLANG_OPT_SM120_B12X_WO_PROJ "
    "is enabled: raw wo_a weights are packed and released at load time."
)


def b12x_wo_proj_enabled(
    quant_config: Optional[QuantizationConfig],
    config=None,
) -> bool:
    if not envs.SGLANG_OPT_SM120_B12X_WO_PROJ.get():
        return False
    if not get_platform().is_sm120:
        return False
    if (
        not isinstance(quant_config, Fp8Config)
        or quant_config.weight_block_size != [32, 32]
    ):
        return False
    if get_parallel().attn_tp_size != 1:
        return False
    if config is None:
        return False
    return (
        getattr(config, "o_groups", None) == 8
        and getattr(config, "o_lora_rank", None) == 1024
        and getattr(config, "head_dim", None) == 512
        and getattr(config, "hidden_size", None) == 5120
    )


def _get_b12x_wo_plan_and_scratch(
    device: torch.device,
    groups: int,
    group_width: int,
    rank: int,
    hidden: int,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
    max_tokens: int = _B12X_WO_MAX_TOKENS,
):
    key = (
        device.index,
        max_tokens,
        groups,
        group_width,
        rank,
        hidden,
        heads_per_group,
        nope_dim,
        rope_dim,
    )
    cached = _B12X_WO_PLAN_CACHE.get(key)
    if cached is not None:
        return cached

    import b12x
    from b12x.preparation import PreparedCall, prepare_default

    wo = b12x.gemm.wo_projection
    caps = wo.Caps(
        device=device,
        max_tokens=max_tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        dtype=torch.bfloat16,
    )
    plan = wo.plan(
        caps,
        invocation={
            "operation": "inv_rope",
            "dynamic_tokens": True,
            "heads_per_group": heads_per_group,
            "nope_dim": nope_dim,
            "rope_dim": rope_dim,
            "positions_dtype": "int64",
            "cos_sin_dtype": "float32",
            "wo_a_tiled": False,
            "wo_b_tiled": False,
        },
    )
    prepare_default(
        plan.request(
            name=f"sgl_b12x_wo_g{groups}_r{rank}_h{hidden}_m{max_tokens}",
            prepare_call=lambda _: PreparedCall(run=lambda: None),
        )
    )
    reqs = plan.memory_requirements().scratch
    if len(reqs) == 1:
        scratch = torch.empty(reqs[0].nbytes, dtype=torch.uint8, device=device)
    else:
        scratch = {
            r.name: torch.empty(r.nbytes, dtype=torch.uint8, device=device)
            for r in reqs
        }
    _B12X_WO_PLAN_CACHE[key] = (wo, plan, scratch)
    return wo, plan, scratch


def _b12x_wo_plan_capacities() -> tuple:
    if _B12X_WO_DECODE_MAX_TOKENS > 0:
        return (_B12X_WO_MAX_TOKENS, _B12X_WO_DECODE_MAX_TOKENS)
    return (_B12X_WO_MAX_TOKENS,)


def _b12x_wo_plan_capacity(m: int) -> int:
    if 0 < m <= _B12X_WO_DECODE_MAX_TOKENS:
        if not _B12X_WO_DECODE_PLAN_USED:
            _B12X_WO_DECODE_PLAN_USED.append(m)
            logger.info(
                "b12x-wo: decode plan max_tokens=%d serves m=%d",
                _B12X_WO_DECODE_MAX_TOKENS,
                m,
            )
        return _B12X_WO_DECODE_MAX_TOKENS
    return _B12X_WO_MAX_TOKENS


def _get_b12x_cos_sin(freqs_cis: torch.Tensor, device: torch.device) -> torch.Tensor:
    key = (id(freqs_cis), device.index)
    cached = _B12X_WO_COS_SIN_CACHE.get(key)
    if cached is not None:
        return cached
    fc = freqs_cis.to(device=device)
    cs = torch.cat([fc.real.float(), fc.imag.float()], dim=-1).contiguous()
    _B12X_WO_COS_SIN_CACHE[key] = cs
    return cs


def setup_b12x_wo_projection(mqa_layer) -> None:
    """Pack wo_a + wo_b FP8 weights for b12x.gemm.wo_projection and release raw wo_a weights."""
    if not mqa_layer.use_b12x_wo_proj or mqa_layer._b12x_wo_weights is not None:
        return
    import b12x

    wo = b12x.gemm.wo_projection
    groups = mqa_layer.n_local_groups
    rank = mqa_layer.o_lora_rank
    heads_per_group = mqa_layer.n_local_heads // groups
    group_width = mqa_layer.wo_a.weight.shape[1]
    hidden = mqa_layer.hidden_size
    assert group_width == mqa_layer.head_dim * heads_per_group, (
        f"unexpected wo_a width {group_width} != {mqa_layer.head_dim * heads_per_group}"
    )

    wa_w = mqa_layer.wo_a.weight.data
    wa_s = mqa_layer.wo_a.weight_scale_inv.data
    wb_w = mqa_layer.wo_b.weight.data
    wb_s = mqa_layer.wo_b.weight_scale_inv.data
    assert wa_s.shape == (groups * rank // 32, group_width // 32), (
        f"unexpected wo_a scale shape {wa_s.shape}"
    )
    assert wb_s.shape == (hidden // 32, groups * rank // 32), (
        f"unexpected wo_b scale shape {wb_s.shape}"
    )

    mqa_layer._b12x_wo_weights = wo.pack_weights(
        wa_w,
        wa_s,
        wb_w,
        wb_s,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        block_size=(32, 32),
    )
    for max_tokens in _b12x_wo_plan_capacities():
        _get_b12x_wo_plan_and_scratch(
            wa_w.device,
            groups,
            group_width,
            rank,
            hidden,
            heads_per_group,
            mqa_layer.qk_nope_head_dim,
            mqa_layer.qk_rope_head_dim,
            max_tokens=max_tokens,
        )
    # Free raw wo_a weights and skip FP8 post-processing on the now-empty parameter.
    mqa_layer.wo_a.weight = nn.Parameter(
        torch.empty(0, dtype=wa_w.dtype, device=wa_w.device), requires_grad=False
    )
    mqa_layer.wo_a.weight_scale_inv = nn.Parameter(
        torch.empty(0, dtype=wa_s.dtype, device=wa_s.device), requires_grad=False
    )
    mqa_layer.wo_a.quant_method = None
    mqa_layer._direct_weight_update_error = _DIRECT_WEIGHT_UPDATE_ERROR


def forward_b12x_wo_projection(
    mqa_layer, o: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    if not o.is_contiguous():
        o = o.contiguous()
    pos = positions if positions.dtype == torch.int64 else positions.to(torch.int64)
    groups = mqa_layer.n_local_groups
    heads_per_group = mqa_layer.n_local_heads // groups
    m = o.shape[0]
    if m == 0:
        return o.new_empty((0, mqa_layer.hidden_size))
    wo, plan, scratch = _get_b12x_wo_plan_and_scratch(
        o.device,
        groups,
        mqa_layer.head_dim * heads_per_group,
        mqa_layer.o_lora_rank,
        mqa_layer.hidden_size,
        heads_per_group,
        mqa_layer.qk_nope_head_dim,
        mqa_layer.qk_rope_head_dim,
        max_tokens=_b12x_wo_plan_capacity(m),
    )
    cs = _get_b12x_cos_sin(mqa_layer.freqs_cis, o.device)

    def _run(o_chunk: torch.Tensor, pos_chunk: torch.Tensor) -> torch.Tensor:
        bd = wo.bind_inv_rope(
            plan,
            o=o_chunk,
            weights=mqa_layer._b12x_wo_weights,
            cos_sin_cache=cs,
            positions=pos_chunk,
            heads_per_group=heads_per_group,
            nope_dim=mqa_layer.qk_nope_head_dim,
            rope_dim=mqa_layer.qk_rope_head_dim,
            scratch=scratch,
        )
        return wo.run_inv_rope(plan=plan, binding=bd)

    if m <= _B12X_WO_MAX_TOKENS:
        return _run(o, pos)
    return torch.cat(
        [
            _run(
                o[start : start + _B12X_WO_MAX_TOKENS].contiguous(),
                pos[start : start + _B12X_WO_MAX_TOKENS].contiguous(),
            ).clone()
            for start in range(0, m, _B12X_WO_MAX_TOKENS)
        ],
        dim=0,
    )
