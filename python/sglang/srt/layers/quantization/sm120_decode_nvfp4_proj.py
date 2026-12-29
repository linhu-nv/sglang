"""SM120 NVFP4 (W4A4) serving of the DeepSeek-V4 target's wq_b and wo_b at decode row counts.

At load the FP8 block-scaled weight is dequantized and requantized to NVFP4 (e2m1 values, e4m3
scale per 16 along K, per-tensor global scale). A bf16 input of at most
SGLANG_OPT_SM120_DECODE_NVFP4_PROJ_MAX_ROWS rows is quantized with a static global scale taken
from a bound on that input's magnitude, then multiplied with FlashInfer's b12x mm_fp4; larger or
pre-quantized inputs keep the FP8 path.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

# e2m1 max (6) times e4m3 max (448): the global scale maps a bound on |x| onto this.
_FP4_SCALE_RANGE = 6.0 * 448.0
_FP4_BLOCK = 16
# Fastest FlashInfer mm_fp4 backend at 6-192 rows for both shapes (Step-0 bench, RTX 6000D).
_GEMM_BACKEND = "b12x"
# Rows the mm_fp4 tactic is tuned at, one per FlashInfer M bucket; 144 is the cc=240 phase-B batch.
_TUNE_ROWS = (6, 12, 24, 48, 96, 144, 288)
_CHECK_ROWS = (1, 7, 42, 132, 156)
# W4A4 NVFP4 measures rel-L2 ~0.13 against the bf16 product on real weights; a layout or
# scale bug lands near 1.
CHECK_MAX_REL_L2 = 0.25
_TUNED_SHAPES: set = set()
_SERVED_LOGGED: set = set()


def decode_nvfp4_proj_max_rows(target: str) -> int:
    """Largest row count the NVFP4 path serves for target (wq_b or wo_b); 0 when off."""
    if not envs.SGLANG_OPT_SM120_DECODE_NVFP4_PROJ.get() or not get_platform().is_sm120:
        return 0
    if target not in envs.SGLANG_OPT_SM120_DECODE_NVFP4_PROJ_TARGETS.get():
        return 0
    return max(0, envs.SGLANG_OPT_SM120_DECODE_NVFP4_PROJ_MAX_ROWS.get())


class Nvfp4Proj:
    """NVFP4 copy of one projection plus its static activation scale."""

    def __init__(
        self,
        *,
        name: str,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        act_global_scale: torch.Tensor,
        alpha: torch.Tensor,
        act_amax_bound: float,
    ):
        self.name = name
        # [N, K // 2] uint8, two e2m1 values per byte.
        self.weight = weight
        # [round_up(N, 128), K // 16] e4m3, 128x4-swizzled.
        self.weight_scale = weight_scale
        # [1] fp32 on device: 2688 / act_amax_bound.
        self.act_global_scale = act_global_scale
        # [1] fp32 on device: 1 / (activation global scale * weight global scale).
        self.alpha = alpha
        self.act_amax_bound = act_amax_bound
        self.out_features = weight.shape[0]
        self.in_features = weight.shape[1] * 2


def dequantize_block_fp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    n, k = weight.shape
    block_n, block_k = n // scale.shape[0], k // scale.shape[1]
    s = scale.float().repeat_interleave(block_n, 0).repeat_interleave(block_k, 1)
    return (weight.float() * s).to(torch.bfloat16)


def build_nvfp4_proj(
    *,
    name: str,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    act_amax_bound: float,
) -> Nvfp4Proj:
    from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

    w = dequantize_block_fp8(weight, weight_scale_inv)
    w_global = (_FP4_SCALE_RANGE / w.float().abs().amax().clamp_min(1e-12)).reshape(1)
    w_fp4, w_sf = fp4_quantize(
        w,
        global_scale=w_global,
        sf_vec_size=_FP4_BLOCK,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=True,
    )
    act_global = torch.full(
        (1,), _FP4_SCALE_RANGE / act_amax_bound, dtype=torch.float32, device=w.device
    )
    alpha = (1.0 / (act_global * w_global.float())).to(torch.float32)
    return Nvfp4Proj(
        name=name,
        weight=w_fp4,
        weight_scale=w_sf.view(torch.float8_e4m3fn),
        act_global_scale=act_global,
        alpha=alpha,
        act_amax_bound=act_amax_bound,
    )


def apply_nvfp4_proj(proj: Nvfp4Proj, x: torch.Tensor) -> torch.Tensor:
    """[M, K] bf16 -> [M, N] bf16."""
    from flashinfer import mm_fp4

    from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

    if not x.is_contiguous():
        x = x.contiguous()
    x_fp4, x_sf = fp4_quantize(
        x,
        global_scale=proj.act_global_scale,
        sf_vec_size=_FP4_BLOCK,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=True,
    )
    return mm_fp4(
        x_fp4,
        proj.weight.t(),
        x_sf,
        proj.weight_scale.t(),
        proj.alpha,
        torch.bfloat16,
        backend=_GEMM_BACKEND,
    )


def log_served(proj: Nvfp4Proj, rows: int) -> None:
    key = (proj.name, 1 << max(rows - 1, 0).bit_length())
    if key not in _SERVED_LOGGED:
        _SERVED_LOGGED.add(key)
        logger.info(
            "nvfp4-proj: %s serves rows=%d bucket=%d", proj.name, rows, key[1]
        )


def tune_nvfp4_proj(proj: Nvfp4Proj, max_rows: int) -> None:
    """Profile the mm_fp4 tactics for this (N, K) once per shape at decode row counts."""
    key = (proj.weight.device, proj.out_features, proj.in_features)
    if key in _TUNED_SHAPES:
        return
    _TUNED_SHAPES.add(key)
    from flashinfer.autotuner import autotune

    rows_list = [r for r in _TUNE_ROWS if r <= max_rows]
    try:
        for rows in rows_list:
            x = torch.randn(
                rows, proj.in_features, dtype=torch.bfloat16, device=proj.weight.device
            )
            with autotune(True):
                apply_nvfp4_proj(proj, x)
        torch.cuda.synchronize(proj.weight.device)
    except Exception as e:  # the default tactic stays in use
        logger.warning(
            "nvfp4-proj: tactic tuning failed for N=%d K=%d: %s",
            proj.out_features,
            proj.in_features,
            e,
        )
        return
    logger.info(
        "nvfp4-proj: tuned mm_fp4 (%s) for N=%d K=%d at rows %s",
        _GEMM_BACKEND,
        proj.out_features,
        proj.in_features,
        ",".join(str(r) for r in rows_list),
    )


def rel_l2(out: torch.Tensor, ref: torch.Tensor) -> float:
    ref = ref.float()
    return ((out.float() - ref).norm() / ref.norm().clamp_min(1e-30)).item()


def check_nvfp4_proj(
    proj: Nvfp4Proj, w_ref: torch.Tensor, make_input, max_rows: int
) -> Optional[float]:
    """Worst rel-L2 of the NVFP4 product against the bf16 product over the checked rows,
    or None if any row count exceeds CHECK_MAX_REL_L2."""
    worst = 0.0
    for rows in _CHECK_ROWS:
        if rows > max_rows:
            continue
        x = make_input(rows)
        err = rel_l2(apply_nvfp4_proj(proj, x), x.float() @ w_ref.float().t())
        worst = max(worst, err)
        if not math.isfinite(err) or err > CHECK_MAX_REL_L2:
            logger.warning(
                "nvfp4-proj: %s self-check failed at rows=%d: rel-L2 %.4f > %.2f",
                proj.name,
                rows,
                err,
                CHECK_MAX_REL_L2,
            )
            return None
    return worst


class Nvfp4DecodeLinearMethod:
    """Runs a bf16 input of 1..max_rows rows through the NVFP4 copy; every other input
    (larger batches, pre-quantized pairs, a bias) keeps the layer's FP8 method."""

    def __init__(self, *, fp8_method, proj: Nvfp4Proj, max_rows: int):
        self.fp8_method = fp8_method
        self.proj = proj
        self.max_rows = max_rows

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            bias is None
            and isinstance(x, torch.Tensor)
            and x.dtype == torch.bfloat16
            and x.shape[-1] == self.proj.in_features
        ):
            rows = x.numel() // x.shape[-1]
            if 0 < rows <= self.max_rows:
                log_served(self.proj, rows)
                out = apply_nvfp4_proj(self.proj, x.reshape(rows, x.shape[-1]))
                return out.view(*x.shape[:-1], self.proj.out_features)
        return self.fp8_method.apply(layer, x, bias)

    def __getattr__(self, name):
        # Everything but apply (backend flags, weight processing) is the FP8 method's.
        if name == "fp8_method":
            raise AttributeError(name)
        return getattr(self.fp8_method, name)


def setup_nvfp4_linear(
    linear: torch.nn.Module,
    *,
    name: str,
    act_amax_bound: float,
    make_input,
    max_rows: int,
) -> bool:
    """Install the NVFP4 path on an FP8 block-scaled linear after a numerical self-check
    against its bf16 weight; returns whether it was installed."""
    weight, scale = linear.weight.data, linear.weight_scale_inv.data
    if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2:
        return False
    proj = build_nvfp4_proj(
        name=name, weight=weight, weight_scale_inv=scale, act_amax_bound=act_amax_bound
    )
    tune_nvfp4_proj(proj, max_rows)
    worst = check_nvfp4_proj(
        proj, dequantize_block_fp8(weight, scale), make_input, max_rows
    )
    if worst is None:
        return False
    linear.quant_method = Nvfp4DecodeLinearMethod(
        fp8_method=linear.quant_method, proj=proj, max_rows=max_rows
    )
    key = ("installed", name.split(".")[-1])
    if key not in _SERVED_LOGGED:
        _SERVED_LOGGED.add(key)
        logger.info(
            "nvfp4-proj: %s installed (N=%d K=%d, rows <= %d, act bound %.4g, "
            "self-check rel-L2 <= %.4f)",
            name,
            proj.out_features,
            proj.in_features,
            max_rows,
            act_amax_bound,
            worst,
        )
    return True
