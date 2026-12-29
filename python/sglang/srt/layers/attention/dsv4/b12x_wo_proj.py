"""SM120 b12x.gemm.wo_projection (fused inv_rope + MXFP8 wo_a + wo_b) helper for DeepSeek-V4."""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch
import torch.nn as nn

from sglang.srt.environ import envs
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.sm120_decode_nvfp4_proj import (
    CHECK_MAX_REL_L2,
    apply_nvfp4_proj,
    build_nvfp4_proj,
    decode_nvfp4_proj_max_rows,
    log_served,
    rel_l2,
    tune_nvfp4_proj,
)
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
_NVFP4_WO_B_LOGGED: list = []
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


def nvfp4_wo_b_input_bound(mqa_layer) -> float:
    """Bound on |wo_a output|, the wo_b input: ||o_group||_2 times wo_a's largest row norm.

    Each head's output is a convex combination of KV latents (the sink only removes weight),
    and every latent leaves an RMSNorm of width head_dim (kv_norm or a compressor norm) and
    then the FP8 cache (<= 1/16 rounding); inverse RoPE preserves the norm. Doubled for margin.
    Must run before setup_b12x_wo_projection releases the raw wo_a weight.
    """
    from sglang.srt.layers.quantization.sm120_decode_nvfp4_proj import (
        dequantize_block_fp8,
    )

    latent_norm_weight = max(
        module.weight.detach().float().abs().max().item()
        for module in mqa_layer.modules()
        if isinstance(module, RMSNorm) and module.weight.numel() == mqa_layer.head_dim
    )
    heads_per_group = mqa_layer.n_local_heads // mqa_layer.n_local_groups
    group_norm = (
        math.sqrt(heads_per_group * mqa_layer.head_dim) * latent_norm_weight * 1.0625
    )
    wo_a = dequantize_block_fp8(
        mqa_layer.wo_a.weight.data, mqa_layer.wo_a.weight_scale_inv.data
    )
    return 2.0 * group_norm * wo_a.float().norm(dim=1).max().item()


def setup_b12x_wo_projection(
    mqa_layer, nvfp4_wo_b_bound: Optional[float] = None
) -> None:
    """Pack wo_a + wo_b FP8 weights for b12x.gemm.wo_projection and release raw wo_a weights.

    With nvfp4_wo_b_bound, also build the NVFP4 wo_b that decode row counts run after
    b12x's wo_a (forward_b12x_wo_projection), kept only if it passes a self-check."""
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
    if nvfp4_wo_b_bound is not None:
        _setup_nvfp4_wo_b(mqa_layer, nvfp4_wo_b_bound)


def _setup_nvfp4_wo_b(mqa_layer, act_amax_bound: float) -> None:
    max_rows = min(decode_nvfp4_proj_max_rows("wo_b"), _B12X_WO_MAX_TOKENS)
    if max_rows <= 0:
        return
    proj = build_nvfp4_proj(
        name="wo_b",
        weight=mqa_layer.wo_b.weight.data,
        weight_scale_inv=mqa_layer.wo_b.weight_scale_inv.data,
        act_amax_bound=act_amax_bound,
    )
    tune_nvfp4_proj(proj, max_rows)
    worst = _check_nvfp4_wo_b(mqa_layer, proj, max_rows)
    if worst is None:
        return
    mqa_layer._nvfp4_wo_b = proj
    mqa_layer._nvfp4_wo_b_max_rows = max_rows
    if not _NVFP4_WO_B_LOGGED:
        _NVFP4_WO_B_LOGGED.append(True)
        logger.info(
            "nvfp4-proj: wo_b installed after b12x wo_a (N=%d K=%d, rows <= %d, "
            "act bound %.4g, self-check rel-L2 vs b12x <= %.4f)",
            proj.out_features,
            proj.in_features,
            max_rows,
            act_amax_bound,
            worst,
        )


def _check_nvfp4_wo_b(mqa_layer, proj, max_rows: int) -> Optional[float]:
    """Worst rel-L2 of b12x wo_a + NVFP4 wo_b against the fused b12x projection on inputs
    shaped like attention outputs, or None past CHECK_MAX_REL_L2 (a layout bug lands near 1)."""
    device = mqa_layer.wo_b.weight.device
    heads, dim = mqa_layer.n_local_heads, mqa_layer.head_dim
    latent_norm_weight = mqa_layer.kv_norm.weight.detach().float().abs().max().item()
    worst = 0.0
    for rows in (1, 7, 42, 132):
        if rows > max_rows:
            continue
        o = torch.randn(rows, heads, dim, device=device, dtype=torch.float32)
        o = o / o.norm(dim=-1, keepdim=True) * (0.5 * math.sqrt(dim) * latent_norm_weight)
        o = o.to(torch.bfloat16)
        pos = torch.randint(0, 4096, (rows,), device=device, dtype=torch.int64)
        ref = _forward_b12x_fused(mqa_layer, o, pos).clone()
        out = _forward_b12x_nvfp4_wo_b(mqa_layer, proj, o, pos)
        err = rel_l2(out, ref)
        worst = max(worst, err)
        if not math.isfinite(err) or err > CHECK_MAX_REL_L2:
            logger.warning(
                "nvfp4-proj: wo_b self-check failed at rows=%d: rel-L2 %.4f > %.2f",
                rows,
                err,
                CHECK_MAX_REL_L2,
            )
            return None
    return worst


def forward_b12x_wo_projection(
    mqa_layer, o: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    if not o.is_contiguous():
        o = o.contiguous()
    pos = positions if positions.dtype == torch.int64 else positions.to(torch.int64)
    m = o.shape[0]
    if m == 0:
        return o.new_empty((0, mqa_layer.hidden_size))
    if mqa_layer._nvfp4_wo_b is not None and m <= mqa_layer._nvfp4_wo_b_max_rows:
        log_served(mqa_layer._nvfp4_wo_b, m)
        return _forward_b12x_nvfp4_wo_b(mqa_layer, mqa_layer._nvfp4_wo_b, o, pos)
    return _forward_b12x_fused(mqa_layer, o, pos)


def _b12x_wo_plan_for(mqa_layer, o: torch.Tensor):
    heads_per_group = mqa_layer.n_local_heads // mqa_layer.n_local_groups
    return _get_b12x_wo_plan_and_scratch(
        o.device,
        mqa_layer.n_local_groups,
        mqa_layer.head_dim * heads_per_group,
        mqa_layer.o_lora_rank,
        mqa_layer.hidden_size,
        heads_per_group,
        mqa_layer.qk_nope_head_dim,
        mqa_layer.qk_rope_head_dim,
        max_tokens=_b12x_wo_plan_capacity(o.shape[0]),
    )


def _forward_b12x_nvfp4_wo_b(
    mqa_layer, proj, o: torch.Tensor, pos: torch.Tensor
) -> torch.Tensor:
    """b12x's inverse-RoPE MXFP8 quant + wo_a (its run_inv_rope up to the wo_a GEMM), then
    NVFP4 wo_b on the wo_a output."""
    from b12x.preparation.types import require_prepared

    m = o.shape[0]
    heads_per_group = mqa_layer.n_local_heads // mqa_layer.n_local_groups
    wo, plan, scratch = _b12x_wo_plan_for(mqa_layer, o)
    state = require_prepared(plan, "gemm.wo_projection", o.device)
    bd = wo.bind_inv_rope(
        plan,
        o=o,
        weights=mqa_layer._b12x_wo_weights,
        cos_sin_cache=_get_b12x_cos_sin(mqa_layer.freqs_cis, o.device),
        positions=pos,
        heads_per_group=heads_per_group,
        nope_dim=mqa_layer.qk_nope_head_dim,
        rope_dim=mqa_layer.qk_rope_head_dim,
        scratch=scratch,
    )
    state.quantizers.quantize_a_inv_rope(
        bd.o,
        bd.positions,
        bd.cos_sin_cache,
        bd.x_q,
        groups=bd.weights.groups,
        heads_per_group=bd.heads_per_group,
        nope_dim=bd.nope_dim,
        rope_dim=bd.rope_dim,
    )
    a_values = bd.weights.wo_a.values
    if a_values.ndim == 2:
        a_values = a_values.unsqueeze(-1)
    state.ordinary_a.run(
        (
            bd.x_q.values.view(m, state.query.group_width, state.query.groups),
            bd.x_q.scale_mma,
        ),
        (a_values, bd.weights.wo_a.scale_mma),
        out=bd.tmp,
        alpha=None,
        stream=None,
        rhs_values_tiled=(
            bd.weights.wo_a.values_tiled
            if state.ordinary_a.lowering.b_tile_major
            else None
        ),
    )
    # bd.tmp is [tokens, rank, groups] over group-major scratch; wo_b's K runs (group, rank).
    x = bd.tmp.permute(0, 2, 1).reshape(m, -1).contiguous()
    return apply_nvfp4_proj(proj, x)


def _forward_b12x_fused(mqa_layer, o: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    groups = mqa_layer.n_local_groups
    heads_per_group = mqa_layer.n_local_heads // groups
    m = o.shape[0]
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
