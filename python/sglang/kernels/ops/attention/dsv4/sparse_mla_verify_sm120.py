"""SM120 CUDA sparse-MLA decode/verify over DeepSeek-V4 paged fp8 pools.

Same contract and math as ``sparse_mla_prefill_paged_fp8_native`` (triton_sparse_mla.py)
at its decode settings (``qk_scaled=False``, ``pv_rowmax=True``, unsplit), for the
padded 64-head query; see ``deepseek_v4/sparse_mla_verify_sm120.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.dsv4.utils import make_name

if TYPE_CHECKING:
    from tvm_ffi.module import Module

NUM_HEADS = 64
_D_NOPE = 448
_D_ROPE = 64
_BYTES_PER_TOKEN = _D_NOPE + 2 * _D_ROPE + 8


# Split-K workspace, one set per device, sized once so capture never allocates.
_SPLIT_WS: dict = {}
_MAX_SPLIT_TOKENS = 256


def _split_workspace(device: torch.device):
    ws = _SPLIT_WS.get(device)
    if ws is None:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        ws = (
            torch.empty(sms, NUM_HEADS, _D_NOPE + _D_ROPE, dtype=torch.float32, device=device),
            torch.empty(sms, NUM_HEADS, 2, dtype=torch.float32, device=device),
            torch.empty(_MAX_SPLIT_TOKENS, 2, dtype=torch.int32, device=device),
        )
        _SPLIT_WS[device] = ws
    return ws


@cache_once
def _jit_sparse_mla_verify_sm120_module() -> Module:
    return load_jit(
        make_name("sparse_mla_verify_sm120"),
        cuda_files=["deepseek_v4/sparse_mla_verify_sm120.cuh"],
        cuda_wrappers=[("run", "SparseMlaVerifySm120::run")],
    )


def _pool_bytes(cache: torch.Tensor, page_size: int) -> tuple[torch.Tensor, int]:
    """A flat uint8 view spanning every page of ``cache`` and its page stride in bytes.

    ``cache`` is ``[pages, page_size, 1, 584]`` sliced out of a wider parent, so pages
    sit ``stride(0)`` bytes apart; only the last dimension is dense.
    """
    u8 = cache.view(torch.uint8)
    page_bytes = u8.stride(0)
    span = (u8.shape[0] - 1) * page_bytes + page_size * _BYTES_PER_TOKEN
    return torch.as_strided(u8, (span,), (1,)), page_bytes


def supports(
    q: torch.Tensor,
    cache: torch.Tensor,
    page_size: int,
    extra_cache: Optional[torch.Tensor],
    extra_page_size: Optional[int],
) -> bool:
    def pow2(n):
        return n is None or (n > 0 and n & (n - 1) == 0)

    def pool_ok(c):
        # Rows are copied with 16-byte cp.async, so pages must start 16-byte aligned.
        if c is None:
            return True
        u8 = c.view(torch.uint8)
        return u8.stride(-1) == 1 and u8.stride(0) % 16 == 0 and u8.data_ptr() % 16 == 0

    # Rows of q are read with 16-byte loads: dense heads, 16-byte aligned token rows.
    return (
        q.dim() == 3
        and q.shape[1] == NUM_HEADS
        and q.shape[2] == _D_NOPE + _D_ROPE
        and q.dtype == torch.bfloat16
        and q.stride(2) == 1
        and q.stride(1) == _D_NOPE + _D_ROPE
        and q.stride(0) % 8 == 0
        and q.data_ptr() % 16 == 0
        and pow2(page_size)
        and pow2(extra_page_size)
        and pool_ok(cache)
        and pool_ok(extra_cache)
    )


def sparse_mla_verify_sm120(
    q: torch.Tensor,
    quant_k_cache: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    page_size: int,
    *,
    extra_cache: Optional[torch.Tensor] = None,
    extra_indices: Optional[torch.Tensor] = None,
    extra_page_size: Optional[int] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    max_splits: int = 1,
) -> torch.Tensor:
    """``q [T, 64, 512]`` bf16 against pool A (``indices [T, topk]``, ``topk_length [T]``)
    and optionally pool B, in one softmax with an optional ``[64]`` fp32 sink.
    Returns ``[T, 64, 512]`` bf16.

    ``max_splits > 1`` lets the kernel split the longest candidate lists into up to that
    many pieces (planned on device from the lengths) plus a merge; for batches whose
    list lengths are uneven, e.g. DSv4's c128 layers."""
    if indices.dim() == 3:
        indices = indices.squeeze(1)
    if extra_indices is not None and extra_indices.dim() == 3:
        extra_indices = extra_indices.squeeze(1)
    T = q.shape[0]
    if topk_length is None:
        topk_length = torch.full(
            (T,), indices.shape[-1], dtype=torch.int32, device=q.device
        )
    pool_a, page_bytes_a = _pool_bytes(quant_k_cache, page_size)
    has_b = extra_cache is not None
    if has_b:
        pool_b, page_bytes_b = _pool_bytes(extra_cache, extra_page_size)
        extra_indices = extra_indices.to(torch.int32).contiguous()
        if extra_topk_length is None:
            extra_topk_length = torch.full(
                (T,), extra_indices.shape[-1], dtype=torch.int32, device=q.device
            )
    else:
        pool_b, page_bytes_b = pool_a, page_bytes_a
        extra_indices, extra_topk_length = indices, topk_length
        extra_page_size = page_size
    sink = attn_sink if attn_sink is not None else topk_length
    if attn_sink is not None and attn_sink.dtype != torch.float32:
        sink = attn_sink.float()
    if out is None:
        out = torch.empty(T, NUM_HEADS, _D_NOPE + _D_ROPE, dtype=torch.bfloat16, device=q.device)
    if max_splits > 1 and T <= _MAX_SPLIT_TOKENS:
        part_acc, part_ml, split_info = _split_workspace(q.device)
    else:
        max_splits = 1
        part_acc = part_ml = split_info = out
    _jit_sparse_mla_verify_sm120_module().run(
        q,
        pool_a,
        indices.to(torch.int32).contiguous(),
        topk_length.to(torch.int32),
        pool_b,
        extra_indices,
        extra_topk_length.to(torch.int32),
        sink.contiguous(),
        out,
        part_acc,
        part_ml,
        split_info,
        max_splits,
        page_bytes_a,
        page_bytes_b,
        page_size.bit_length() - 1,
        extra_page_size.bit_length() - 1,
        int(has_b),
        int(attn_sink is not None),
        float(sm_scale),
    )
    return out
