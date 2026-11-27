# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Kimi-K3 routing in one launch (``kernels/kimik3_route_sort.py``): router logits -> AITER's biased top-16 and the
block_m-32 opus MoE sort, bit for bit what ``biased_grouped_topk`` + ``fused_moe.moe_sorting(block_size=32)`` write.

``alloc_route_sort_outputs(M, device)`` gives the outputs at moe_sorting's sizes; ``kimik3_route_sort`` fills them.
Supports 896 experts, top-16, one expert group, block_m 32, 1 <= M <= 256, gfx950 (wave64), bf16 or fp32 logits.
It computes the exact top-16: where ``biased_grouped_topk`` would answer with HERD's routes instead
(``AITER_FLYDSL_USE_HERD=1`` and AITER_FLYDSL_HERD_MIN_M <= M <= the HERD row bound, 64-128 rows in Kimi-K3's serving
env), a caller that must match it keeps the two-step path; ``route_sort_serves`` says which calls it takes.
``route_sort_presort(out, num_valid_rows)`` is the ``register_presorted_moe`` registration (``layout="opus"``) that
lets the next ``fused_moe`` on those routes skip its own ``moe_sorting``.
"""

import functools

import torch

from .kernels.kimik3_route_sort import (
    BM,
    MAX_M,
    TOPK,
    WORKSPACE_WORDS,
    E,
    build_kimik3_route_sort,
)
from .kernels.tensor_shim import _run_compiled, current_stream_arg

MOE_BUF_COLS = 3584  # Kimi-K3's latent width: the [M, 3584] bf16 buffer the atomic stage 2 accumulates into

_WORKSPACES: dict = {}


def sort_capacity(m: int) -> int:
    """sorted_token_ids rows at moe_sorting's size: every route plus BM - 1 pads an expert, whole blocks."""
    rows = m * TOPK + E * BM - TOPK
    return (rows + BM - 1) // BM * BM


def alloc_route_sort_outputs(m: int, device, moe_buf_cols: int = MOE_BUF_COLS):
    cap = sort_capacity(m)
    return {
        "topk_weights": torch.empty(m, TOPK, dtype=torch.float32, device=device),
        "topk_ids": torch.empty(m, TOPK, dtype=torch.int32, device=device),
        "sorted_ids": torch.empty(cap, dtype=torch.int32, device=device),
        "sorted_weights": torch.empty(cap, dtype=torch.float32, device=device),
        "sorted_expert_ids": torch.empty(cap // BM, dtype=torch.int32, device=device),
        "num_valid_ids": torch.empty(2, dtype=torch.int32, device=device),
        "moe_buf": torch.empty(m, moe_buf_cols, dtype=torch.bfloat16, device=device),
    }


def _workspace(device: torch.device, stream: int, m: int) -> torch.Tensor:
    """The ids the token waves exchange, tagged with the call's parity, and one epoch word a token, for one (device,
    stream, M): zero once, never reset (each call advances every epoch by one; a call writes the ids of all M tokens,
    so the words it finds are the previous same-M call's)."""
    key = (device.index, stream, m)
    ws = _WORKSPACES.get(key)
    if ws is None:
        ws = _WORKSPACES[key] = torch.zeros(
            WORKSPACE_WORDS, dtype=torch.int32, device=device
        )
    return ws


def route_sort_serves(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    """Whether ``kimik3_route_sort`` gives what this call of
    ``biased_grouped_topk(logits, bias, topk_weights, topk_ids, 1, 1, True, s,
    num_valid_rows)`` + ``moe_sorting(block_size=32, num_local_tokens=
    num_valid_rows)`` would: Kimi-K3's shape (896 experts, top-16, 1 <= M <=
    256, bf16 / fp32 contiguous logits, fp32 bias) on gfx950, and a row count
    ``biased_grouped_topk`` answers with the exact top-16, not HERD's routes.
    ``topk_weights`` / ``topk_ids`` are the outputs that call would write (the
    HERD predicate reads their shapes)."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    from ..topk import _use_flydsl_herd

    m = logits.shape[0] if logits.ndim == 2 else 0
    return (
        logits.ndim == 2
        and logits.shape[1] == E
        and 1 <= m <= MAX_M
        and logits.dtype in (torch.bfloat16, torch.float32)
        and logits.is_contiguous()
        and bias is not None
        and bias.dtype == torch.float32
        and tuple(bias.shape) == (E,)
        and bias.is_contiguous()
        and tuple(topk_ids.shape) == (m, TOPK)
        and get_gfx_runtime() == "gfx950"
        and not _use_flydsl_herd(topk_weights, topk_ids, logits, bias, "sigmoid", True)
    )


def route_sort_presort(out: dict, num_valid_rows: torch.Tensor | None = None) -> dict:
    """``register_presorted_moe``'s registration (``layout="opus"``) of the sort
    ``kimik3_route_sort`` wrote into ``out``, for the fused_moe call that takes
    ``out["topk_ids"]`` / ``out["topk_weights"]`` and ``num_local_tokens=
    num_valid_rows``. Its moe_buf, if it has one, was zeroed by the launch."""
    ids, buf = out["topk_ids"], out["moe_buf"]
    return {
        "layout": "opus",
        "sorted_token_ids": out["sorted_ids"],
        "sorted_weights": out["sorted_weights"],
        "sorted_expert_ids": out["sorted_expert_ids"],
        "num_valid_ids": out["num_valid_ids"],
        "topk_ids_ptr": ids.data_ptr(),
        "topk_weights_ptr": out["topk_weights"].data_ptr(),
        "M": ids.shape[0],
        "block_m": BM,
        "num_experts": E,
        "topk": TOPK,
        "num_local_tokens_ptr": (
            0 if num_valid_rows is None else num_valid_rows.data_ptr()
        ),
        "moe_buf": buf if buf.numel() else None,
        "moe_buf_zeroed": buf.numel() > 0,
        "moe_buf_ptr": buf.data_ptr() if buf.numel() else 0,
    }


@functools.cache
def _launcher(bf16: bool, has_nv: bool):
    return build_kimik3_route_sort(bf16, has_nv)


def _bits(v: float) -> int:
    return int(torch.tensor([v], dtype=torch.float32).view(torch.int32).item())


def kimik3_route_sort(
    logits: torch.Tensor,
    bias: torch.Tensor,
    out: dict,
    routed_scaling_factor: float = 1.0,
    num_valid_rows: torch.Tensor | None = None,
) -> dict:
    """Fill ``out`` (``alloc_route_sort_outputs``) from ``logits`` [M, 896] (bf16 or fp32, contiguous) and the fp32
    ``e_score_correction_bias`` [896]. One call at a time per stream (the workspace); CUDA-graph safe.
    """
    m = logits.shape[0]
    assert logits.ndim == 2 and logits.shape[1] == E and logits.is_contiguous()
    assert logits.dtype in (torch.bfloat16, torch.float32), logits.dtype
    assert bias.dtype == torch.float32 and bias.shape == (E,) and bias.is_contiguous()
    assert 1 <= m <= MAX_M, m
    w, ids = out["topk_weights"], out["topk_ids"]
    assert (
        w.shape == ids.shape == (m, TOPK)
        and w.stride() == ids.stride()
        and w.stride(1) == 1
    )
    cap = sort_capacity(m)
    assert out["sorted_ids"].numel() >= cap and out["sorted_weights"].numel() >= cap
    assert (
        out["sorted_expert_ids"].numel() >= cap // BM
        and out["num_valid_ids"].numel() >= 2
    )
    buf = out["moe_buf"]
    assert (
        buf.dtype == torch.bfloat16
        and buf.is_contiguous()
        and buf.numel() * 2 % 16 == 0
    )
    stream = torch.cuda.current_stream(logits.device)
    ws = _workspace(logits.device, stream.cuda_stream, m)
    has_nv = num_valid_rows is not None
    exe = _launcher(logits.dtype == torch.bfloat16, has_nv)
    _run_compiled(
        exe,
        logits.data_ptr(),
        bias.data_ptr(),
        w.data_ptr(),
        ids.data_ptr(),
        num_valid_rows.data_ptr() if has_nv else 0,
        ws.data_ptr(),
        out["sorted_ids"].data_ptr(),
        out["sorted_weights"].data_ptr(),
        out["sorted_expert_ids"].data_ptr(),
        out["num_valid_ids"].data_ptr(),
        buf.data_ptr(),
        m,
        w.stride(0),
        _bits(routed_scaling_factor),
        cap,
        buf.numel() * 2 // 16,
        current_stream_arg(),
    )
    return out
