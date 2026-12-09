# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""BF16 weight-stream split-K decode GEMM (aiter/ops/flydsl/gemm_a16w16_ws.py): the static schedule and band
map (CPU), and the result vs an fp32 reference on gfx950 (one rounding: split-K partials are summed in fp32)."""

import os

import pytest
import torch

from aiter.ops.flydsl.kernels.gemm_a16w16_ws_gfx950 import ws_geometry, ws_schedule


@pytest.mark.parametrize("kl", [1, 2, 3, 6, 7, 14, 28])
@pytest.mark.parametrize("stages", [2, 3, 4])
def test_schedule_waits_are_exact(kl, stages):
    stages = max(2, min(stages, kl + 1))
    na, nb = 16, 6
    first, blocks = ws_schedule(kl, stages, 1, na, nb)
    log = [("B", x) for x in range(min(stages - 1, kl)) for _ in range(nb)] + [("A", 0)] * na
    need = {("A", 0), ("B", 0)}
    assert need <= set(log[: len(log) - first])
    for it, (a, b, w) in enumerate(blocks):
        log += [("A", a)] * (na if a is not None else 0) + [("B", b)] * (nb if b is not None else 0)
        if it + 1 < kl:
            need = {("A", it + 1), ("B", it + 1)}
            assert need <= set(log[: len(log) - w])  # landed after the wait
            assert w == 0 or log[len(log) - w - 1] in need  # and the wait is no stricter than that


@pytest.mark.parametrize("n,k,s", [(6016, 7168, 4), (6284, 7168, 4), (7168, 3584, 4), (7168, 768, 3), (18432, 1536, 1)])
def test_bands_cover_n_once(n, k, s):
    g = ws_geometry(240, n, k, s, 4)
    nb, nblk = g["bands"], g["nblk"]
    cols = [0] * n
    for b in range(nb):
        b0, b1 = b * nblk // nb, (b + 1) * nblk // nb
        assert b1 - b0 <= g["bn_steps"]
        for c in range(b0 * 16, min(b1 * 16, n)):
            cols[c] += 1
    assert set(cols) == {1}


@pytest.mark.skipif(not os.path.exists("/opt/rocm/llvm/bin/llvm-objdump"), reason="needs llvm-objdump")
@pytest.mark.parametrize("m,n,k,s,wm,local,wspec,own,wb,apf", [(144, 6016, 7168, 4, 3, 1, 0, 0, 0, 0),
                                                                (176, 6284, 7168, 4, 4, 1, 1, 0, 0, 0),
                                                                (128, 3808, 7168, 4, 4, 0, 0, 0, 0, 1),
                                                                (128, 7168, 3584, 4, 4, 1, 1, 0, 0, 1),
                                                                (144, 6016, 7168, 4, 3, 1, 0, 1, 0, 1),
                                                                (240, 6016, 7168, 4, 4, 1, 1, 1, 1, 1)])
def test_main_loop_registers_waited(m, n, k, s, wm, local, wspec, own, wb, apf, monkeypatch):
    """The loads are inline asm: no instruction may touch a register before a vmcnt wait covers its load."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.gemm_a16w16_ws_gfx950 import build_ws
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
    from aiter.ops.flydsl.kernels.ws_isa_check import check_text, disassemble

    monkeypatch.setenv("COMPILE_ONLY", "1")
    monkeypatch.setenv("ARCH", "gfx950")
    exe = build_ws(m, n, k, s, wm, 4, 0, 64, 2, local, 1, wspec, own, wb, apf)
    p = [flyc.from_c_void_p(t, 0) for t in (fx.BFloat16, fx.BFloat16, fx.BFloat16, fx.Float32, fx.Int64)]
    _run_compiled(exe, *p, m, 0)
    assert check_text(disassemble(exe)) == []


def _gpu_ok():
    if not torch.cuda.is_available():
        return False
    from aiter.jit.utils.chip_info import get_gfx

    return get_gfx() == "gfx950" and torch.cuda.get_device_properties(0).multi_processor_count == 256


@pytest.mark.skipif(not _gpu_ok(), reason="gfx950 with 256 CUs")
@pytest.mark.parametrize("m,m_waves", [(144, 3), (240, 4), (37, 1), (176, 4)])
@pytest.mark.parametrize("n,k,s", [(6016, 7168, 4), (7168, 3584, 2), (7168, 768, 1), (6284, 7168, 4), (3808, 7168, 4)])
@pytest.mark.parametrize("local,sync,wspec", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 0, 1)])
def test_ws_matches_fp32(m, m_waves, n, k, s, local, sync, wspec):
    from aiter.ops.flydsl.gemm_a16w16_ws import gemm_a16w16_ws

    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(n, k, device="cuda") / k**0.5).to(torch.bfloat16)
    ref = x.float() @ w.float().t()
    try:
        outs = [gemm_a16w16_ws(x, w, split_k=s, m_waves=m_waves, local=local, sync=sync, wspec=wspec) for _ in range(3)]
    except (AssertionError, ValueError) as e:  # geometry or LDS ring not supported for this case
        pytest.skip(str(e))
    torch.cuda.synchronize()
    one = (ref.bfloat16().float() - ref).norm() / ref.norm()
    err = (outs[0].float() - ref).norm() / ref.norm()
    assert err <= 1.05 * one, (err.item(), one.item())  # fp32 partials, one rounding
    assert all(torch.equal(o, outs[0]) for o in outs)  # fixed-order reduction: deterministic


@pytest.mark.skipif(not _gpu_ok(), reason="gfx950 with 256 CUs")
@pytest.mark.parametrize("m,m_waves", [(144, 3), (240, 4), (37, 1)])
@pytest.mark.parametrize("n,k,s", [(6016, 7168, 4), (3808, 7168, 4)])
@pytest.mark.parametrize("local,sync,wspec", [(1, 0, 0), (1, 1, 0), (1, 1, 1)])
@pytest.mark.parametrize("own,wb,apf", [(1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 1, 1)])
@pytest.mark.parametrize("xskew", [0, 1])
def test_ws_variants_bit_identical(m, m_waves, n, k, s, local, sync, wspec, own, wb, apf, xskew):
    """own (registers stand in for the chunk's own partial), wb (write-back partials, write-through fallback) and apf
    (A fragments prefetched) keep every sum and its order: bit-identical output. xskew 1 makes every band look split
    across XCCs, so the memory read-back and wb's write-through fallback run."""
    from aiter.ops.flydsl.gemm_a16w16_ws import gemm_a16w16_ws

    torch.manual_seed(1)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(n, k, device="cuda") / k**0.5).to(torch.bfloat16)
    kw = dict(split_k=s, m_waves=m_waves, local=local, sync=sync, wspec=wspec)
    try:
        ref = gemm_a16w16_ws(x, w, **kw)
        got = [gemm_a16w16_ws(x, w, own=own, wb=wb, apf=apf, xskew=xskew, **kw) for _ in range(2)]
    except (AssertionError, ValueError) as e:  # wb needs local=1 and sync=1
        pytest.skip(str(e))
    torch.cuda.synchronize()
    assert all(torch.equal(g, ref) for g in got)


def test_ws_fit_waves():
    """A tuned row serves smaller M too (the lookup's nextPow2 step); every wave must keep rows."""
    from aiter.ops.flydsl.gemm_a16w16_ws import ws_fit_waves
    from aiter.ops.flydsl.kernels.gemm_a16w16_ws_gfx950 import ws_geometry

    assert ws_fit_waves(240, 4) == 4 and ws_fit_waves(144, 3) == 3 and ws_fit_waves(240, 8) == 8
    for m in range(1, 257):
        for w in (1, 3, 4, 5, 8, 9):
            f = ws_fit_waves(m, w)
            assert 1 <= f <= w
            ws_geometry(m, 6016, 7168, 4, f, bk=64)  # raises if a wave got no rows
            if f < w:  # one more wave would leave one empty
                with pytest.raises(ValueError):
                    ws_geometry(m, 6016, 7168, 4, f + 1, bk=64)


def _optin_rows():
    import csv

    import aiter

    path = os.path.join(os.path.dirname(aiter.__file__), "configs", "model_configs", "optin",
                        "kimik3_decgemm_bf16_tuned_gemm.csv")
    with open(path) as f:
        return [(int(r["M"]), int(r["N"]), int(r["K"]), r["kernelName"]) for r in csv.DictReader(f)]


@pytest.mark.skipif(not _gpu_ok(), reason="gfx950 with 256 CUs")
@pytest.mark.parametrize("row", _optin_rows(), ids=lambda r: f"M{r[0]}-N{r[1]}-K{r[2]}")
def test_optin_rows_through_dispatch(row):
    """Every shipped opt-in row through the tuned dispatch (flydsl_hgemm policy ws, ws_fit_waves) at the Ms its lookup
    gives it: its own M, M - 2 (a partial fragment: decode M = 6 B, e.g. 174) and, for a 128 row, the nextPow2 step
    (M 66 / 78; sb-dg 12-09 failed there). One rounding and deterministic, as the bench rows were picked."""
    from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm, get_flydsl_hgemm_kernel_params

    m_row, n, k, name = row
    p = get_flydsl_hgemm_kernel_params(name)
    assert p is not None and p["policy"] == "ws", name
    kw = {f: p[f] for f in ("block_m", "block_n", "block_k", "stages", "split_k", "m_waves", "n_waves", "k_waves",
                            "group_m", "k_stagger", "b_non_temporal", "policy")}
    torch.manual_seed(2)
    w = (torch.randn(n, k, device="cuda") / k**0.5).to(torch.bfloat16)
    for m in [m_row, m_row - 2] + ([66, 78] if m_row == 128 else []):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        ref = x.float() @ w.float().t()
        outs = [flydsl_hgemm(x, w, **kw) for _ in range(2)]
        torch.cuda.synchronize()
        one = (ref.bfloat16().float() - ref).norm() / ref.norm()
        err = (outs[0].float() - ref).norm() / ref.norm()
        assert err <= 1.05 * one, (m, err.item(), one.item())
        assert torch.equal(outs[0], outs[1]), m


def test_ws_name_fields():
    """A ws tuned name's fields map onto the kernel's arguments."""
    from aiter.ops.flydsl.gemm_a16w16_ws import ws_name_kwargs, ws_name_supported

    p = {"dtype": "bf16", "out_dtype": "bf16", "target_gfx": "gfx950", "has_bias": False, "block_m": 256, "block_n": 0,
         "block_k": 64, "stages": 4, "split_k": 4, "m_waves": 3, "n_waves": 2, "k_waves": 2, "group_m": 0,
         "k_stagger": 0, "b_non_temporal": False}
    assert ws_name_supported(p)
    assert ws_name_kwargs(p) == {"split_k": 4, "m_waves": 3, "stages": 4, "bands": 0, "bk": 64, "a_dist": 2, "local": 1,
                                 "sync": 0, "wspec": 0, "own": 0, "wb": 0, "apf": 0}
    assert ws_name_kwargs(dict(p, group_m=3))["sync"] == 1 and ws_name_kwargs(dict(p, group_m=3))["wspec"] == 1
    assert ws_name_kwargs(dict(p, group_m=5)) == dict(ws_name_kwargs(p), sync=1, own=1)
    assert ws_name_kwargs(dict(p, group_m=15)) == dict(ws_name_kwargs(p), sync=1, wspec=1, own=1, wb=1)
    assert ws_name_supported(dict(p, group_m=9)) and not ws_name_supported(dict(p, group_m=8))
    assert ws_name_kwargs(dict(p, group_m=20)) == dict(ws_name_kwargs(p), own=1, apf=1)
    assert not ws_name_supported(dict(p, group_m=9, k_waves=1))
    assert not ws_name_supported(dict(p, block_k=96)) and not ws_name_supported(dict(p, has_bias=True))
    assert not ws_name_supported(dict(p, k_stagger=3)) and not ws_name_supported(dict(p, group_m=32))
