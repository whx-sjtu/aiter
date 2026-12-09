# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Launch contract of the BF16 weight-stream split-K decode GEMM (kernels/gemm_a16w16_ws_gfx950.py)."""

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_gfx
from aiter.utility.graph_alloc import capture_scoped_cache, persistent_alloc

from .kernels.gemm_a16w16_ws_gfx950 import build_ws, ws_geometry
from .kernels.tensor_shim import _run_compiled, ptr_arg

WS_MAX_M = 256


@capture_scoped_cache
def _ws_buffers(stream, device, n, split_k):
    # fp32 partials for up to 256 rows, and one semaphore per band. A semaphore only advances by split_k a
    # launch (ticket % split_k picks the last arrival), so it is never reset; the key keeps split_k fixed.
    with persistent_alloc(torch.device(device)):
        # rows x (n + padding of the last bands): both partial layouts (row, fragment) fit
        ws = torch.empty((split_k * WS_MAX_M * (n + 4096) + 8192,), dtype=torch.float32, device=device)
        sem = torch.zeros((512,), dtype=torch.int64, device=device)  # end tickets [0, 256), start tickets [256, 512)
    return ws, sem


def ws_name_supported(params):
    """Tuned-name fields of a ws row: t256x<bands>x<bk>x<stages>_ks<split_k>_w<m_waves>x<a_dist>x<local + 1>
    [_stg<kst>], BF16 in and out, no bias, gm0, gfx950; a ws row always runs A through LDS (a_lds) with
    fragment-layout partials and the spread reduction (plt 1, red 1). M, N, K are checked at launch."""
    return (
        params["dtype"] == params["out_dtype"] == "bf16"
        and params["target_gfx"] == "gfx950"
        and not params["has_bias"]
        and params["block_m"] == 256
        and params["block_k"] in (64, 128)
        and 1 <= params["n_waves"] <= 3
        and 1 <= params["k_waves"] <= 3
        and 1 <= params["m_waves"] <= 16
        and params["split_k"] >= 1
        and params["stages"] >= 2
        and params["group_m"] == 0
        and not params["b_non_temporal"]
    )


def ws_name_kwargs(params):
    """gemm_a16w16_ws keyword arguments a ws tuned name stands for (see ws_name_supported)."""
    return {"split_k": params["split_k"], "m_waves": params["m_waves"], "stages": params["stages"],
            "bands": params["block_n"], "bk": params["block_k"], "a_dist": params["n_waves"],
            "local": params["k_waves"] - 1, "kst": params["k_stagger"], "a_lds": 1, "plt": 1, "red": 1}


def gemm_a16w16_ws(a, b, out=None, *, split_k=4, m_waves=4, stages=3, bands=0, c_aux=0, xmap=1, dbg=0, red=0,
                   a_aux=1, b_aux=3, plt=0, a_lds=0, bk=128, a_dist=1, kst=0, local=0):
    """out[M, N] = a[M, K] @ b[N, K]^T, BF16 in and out, fp32 accumulation, one rounding."""
    if get_gfx() != "gfx950" or torch.cuda.get_device_properties(a.device).multi_processor_count != 256:
        raise ValueError("ws GEMM requires gfx950 with 256 CUs")
    if (a.dtype != torch.bfloat16 or b.dtype != a.dtype or a.ndim != 2 or b.ndim != 2
            or not a.is_contiguous() or not b.is_contiguous() or b.shape[1] != a.shape[1]):
        raise ValueError("ws GEMM requires contiguous BF16 a[M, K] and b[N, K]")
    m, k = a.shape
    n = b.shape[0]
    ws_geometry(m, n, k, split_k, m_waves, bands or None, bk)  # raises on an unsupported shape
    if out is None:
        out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    if out.shape != (m, n) or out.dtype != a.dtype or not out.is_contiguous():
        raise ValueError("ws GEMM out must be a contiguous BF16 [M, N]")
    stream = torch.cuda.current_stream(a.device)
    ws, sem = _ws_buffers(stream, a.device, n, split_k) if split_k > 1 else (out, out)
    # one build per 16-row bucket (the tuned lookup's granularity), M is a launch argument
    exe = build_ws(-(-m // 16) * 16, n, k, split_k, m_waves, stages, bands, c_aux, xmap, dbg, red, a_aux, b_aux, plt,
                   a_lds, bk, a_dist, kst, local)
    _run_compiled(exe, ptr_arg(out, fx.BFloat16), ptr_arg(a, fx.BFloat16), ptr_arg(b, fx.BFloat16),
                  ptr_arg(ws, fx.Float32), ptr_arg(sem, fx.Int64), m, fx.Stream(stream))
    return out
