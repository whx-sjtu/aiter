# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""kimik3_route_sort (one launch: Kimi-K3's biased top-16 + the block_m-32 MoE sort) against the two-step path it
replaces, ``biased_grouped_topk`` then ``fused_moe.moe_sorting(block_size=32)``, bit for bit: topk ids (slot order) and
weight bits, num_valid_ids, sorted_token_ids and sorted_weights over the valid rows (pad rows: the token word only),
sorted_expert_ids over the valid blocks, a zeroed moe_buf. Also two calls of one shape back to back and inside a
replayed CUDA graph (the per-call parity of the workspace), and padding rows past ``num_valid_rows``.

  python3 op_tests/test_flydsl_moe_route_sort.py   (summary table)    |    pytest -q op_tests/test_flydsl_moe_route_sort.py
"""

import os

import pytest
import torch

# The reference is the exact top-16: with AITER_FLYDSL_USE_HERD=1, biased_grouped_topk answers 64-128-row calls (the
# default HERD window) with HERD's routes instead, which kimik3_route_sort does not compute. Read by aiter.ops.topk at
# import, so set before any aiter import of this process.
os.environ["AITER_FLYDSL_USE_HERD"] = "0"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires an AMD GPU"
)

E, K, BM, LAT = 896, 16, 32, 3584
TOKENS = (1, 16, 126, 132, 180, 252, 256)


def _inputs(m, dtype, seed, ties=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(m, E, device="cuda", generator=g) * 2
    if ties:  # exact ties at the top: the tie rank decides (the kernel's slow path)
        logits[:, :40] = 3.0
    bias = (torch.randn(E, device="cuda", generator=g) * 0.02).float().contiguous()
    return logits.to(dtype).contiguous(), bias


def _reference(logits, bias, num_valid_rows=None):
    import aiter.ops.topk as aiter_topk
    from aiter import biased_grouped_topk
    from aiter.fused_moe import moe_sorting

    assert (
        not aiter_topk._FLYDSL_USE_HERD
    ), "the reference must be the exact top-16 (HERD off)"
    m = logits.shape[0]
    w = torch.empty(m, K, dtype=torch.float32, device="cuda")
    ids = torch.empty(m, K, dtype=torch.int32, device="cuda")
    biased_grouped_topk(logits, bias, w, ids, 1, 1, True, 1.0, num_valid_rows)
    srt = moe_sorting(
        ids,
        w,
        E,
        LAT,
        torch.bfloat16,
        BM,
        num_local_tokens=num_valid_rows if num_valid_rows is not None else None,
    )
    return w, ids, srt


def _compare(out, ref, m):
    w, ids, (r_ids, r_w, r_e, r_nv, _) = ref
    torch.cuda.synchronize()
    bad = []
    if not torch.equal(out["topk_ids"], ids):
        bad.append("topk_ids")
    if not torch.equal(out["topk_weights"].view(torch.int32), w.view(torch.int32)):
        bad.append("topk_weights bits")
    if not torch.equal(out["num_valid_ids"][:1].cpu(), r_nv[:1].cpu()):
        bad.append(
            f"num_valid {out['num_valid_ids'][:2].tolist()} vs {r_nv[:2].tolist()}"
        )
        return bad
    nv = int(r_nv[0])
    if not torch.equal(out["sorted_ids"][:nv], r_ids[:nv]):
        bad.append(
            f"sorted_ids ({int((out['sorted_ids'][:nv] != r_ids[:nv]).sum())} of {nv})"
        )
    real = (r_ids[:nv] & 0xFFFFFF) < m
    if not torch.equal(
        out["sorted_weights"][:nv][real].view(torch.int32),
        r_w[:nv][real].view(torch.int32),
    ):
        bad.append("sorted_weights bits")
    if not torch.equal(out["sorted_expert_ids"][: nv // BM], r_e[: nv // BM]):
        bad.append("sorted_expert_ids")
    if bool(out["moe_buf"].any()):
        bad.append("moe_buf not zero")
    return bad


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("m", TOKENS)
@pytest.mark.parametrize("ties", [False, True])
def test_matches_topk_then_sort(m, dtype, ties):
    from aiter.ops.flydsl.moe_route_sort import (
        alloc_route_sort_outputs,
        kimik3_route_sort,
    )

    logits, bias = _inputs(m, dtype, 7 + m, ties)
    out = alloc_route_sort_outputs(m, "cuda")
    out["moe_buf"].fill_(1.0)
    for call in range(2):  # the second call: the other parity
        kimik3_route_sort(logits, bias, out)
        assert not _compare(out, _reference(logits, bias), m), (
            call,
            _compare(out, _reference(logits, bias), m),
        )


def test_graph_replay_follows_new_inputs():
    from aiter.ops.flydsl.moe_route_sort import (
        alloc_route_sort_outputs,
        kimik3_route_sort,
    )

    m = 180
    logits, bias = _inputs(m, torch.bfloat16, 11)
    out = alloc_route_sort_outputs(m, "cuda")
    kimik3_route_sort(logits, bias, out)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        kimik3_route_sort(logits, bias, out)
    for seed in (21, 22, 23):
        new, _ = _inputs(m, torch.bfloat16, seed)
        logits.copy_(new)
        g.replay()
        assert not _compare(out, _reference(logits, bias), m), seed


@pytest.mark.parametrize("valid", [1, 100, 131])
def test_padding_rows(valid):
    from aiter.ops.flydsl.moe_route_sort import (
        alloc_route_sort_outputs,
        kimik3_route_sort,
    )

    m = 132
    logits, bias = _inputs(m, torch.bfloat16, 31)
    nv = torch.tensor([valid], dtype=torch.int32, device="cuda")
    out = alloc_route_sort_outputs(m, "cuda")
    kimik3_route_sort(logits, bias, out, num_valid_rows=nv)
    w, ids, _ = _reference(logits, bias, nv)
    torch.cuda.synchronize()
    assert torch.equal(out["topk_ids"], ids) and torch.equal(
        out["topk_weights"].view(torch.int32), w.view(torch.int32)
    )
    # the sort over the real rows only (a sort of the first `valid` rows' routes)
    srt = _reference(logits[:valid].contiguous(), bias)[2]
    nvr = int(srt[3][0])
    assert int(out["num_valid_ids"][0]) == nvr
    assert torch.equal(
        out["sorted_ids"][:nvr] & 0xFFFFFF,
        torch.where(
            (srt[0][:nvr] & 0xFFFFFF) < valid,
            srt[0][:nvr] & 0xFFFFFF,
            torch.full_like(srt[0][:nvr], m),
        ),
    )


def _sort_with_rows(ids, w, nv):
    from aiter.fused_moe import moe_sorting

    return moe_sorting(ids, w, E, LAT, torch.bfloat16, BM, num_local_tokens=nv)


@pytest.mark.parametrize("valid", [1, 100, 131, 132])
def test_padding_rows_match_moe_sorting_with_the_row_count(valid):
    """What fused_moe sorts in a padded decode graph: moe_sorting(...,
    num_local_tokens=num_valid_rows) of biased_grouped_topk(..., num_valid_rows),
    every field bit for bit (pad rows: the token word), as test_padding_rows
    checks only the token words against a sort of the real rows."""
    from aiter.ops.flydsl.moe_route_sort import (
        alloc_route_sort_outputs,
        kimik3_route_sort,
    )

    m = 132
    logits, bias = _inputs(m, torch.bfloat16, 41 + valid)
    nv = torch.tensor([valid], dtype=torch.int32, device="cuda")
    out = alloc_route_sort_outputs(m, "cuda")
    out["moe_buf"].fill_(1.0)
    for _ in range(2):
        kimik3_route_sort(logits, bias, out, num_valid_rows=nv)
        w, ids, _ = _reference(logits, bias, nv)
        ref = (w, ids, _sort_with_rows(ids, w, nv))
        assert not _compare(out, ref, m), _compare(out, ref, m)


@pytest.mark.parametrize("scale", [1.0, 2.5])
def test_routed_scaling_factor(scale):
    from aiter import biased_grouped_topk
    from aiter.ops.flydsl.moe_route_sort import (
        alloc_route_sort_outputs,
        kimik3_route_sort,
    )

    m = 180
    logits, bias = _inputs(m, torch.float32, 51)
    out = alloc_route_sort_outputs(m, "cuda")
    kimik3_route_sort(logits, bias, out, routed_scaling_factor=scale)
    w = torch.empty(m, K, dtype=torch.float32, device="cuda")
    ids = torch.empty(m, K, dtype=torch.int32, device="cuda")
    biased_grouped_topk(logits, bias, w, ids, 1, 1, True, scale)
    torch.cuda.synchronize()
    assert torch.equal(out["topk_ids"], ids)
    assert torch.equal(out["topk_weights"].view(torch.int32), w.view(torch.int32))


def test_serves_declines_what_it_does_not_compute():
    from aiter.ops.flydsl.moe_route_sort import (
        alloc_route_sort_outputs,
        route_sort_serves,
    )

    logits, bias = _inputs(180, torch.bfloat16, 61)
    out = alloc_route_sort_outputs(180, "cuda")
    w, ids = out["topk_weights"], out["topk_ids"]
    assert route_sort_serves(logits, bias, w, ids)
    assert not route_sort_serves(logits, None, w, ids)
    assert not route_sort_serves(logits, bias.to(torch.bfloat16), w, ids)
    assert not route_sort_serves(
        logits[:, :448].contiguous(), bias, w[:, :8], ids[:, :8]
    )
    big = torch.zeros(257, E, dtype=torch.bfloat16, device="cuda")
    assert not route_sort_serves(big, bias, w, ids)
    # HERD's window (the env this module sets keeps HERD off): monkeypatched on.
    import aiter.ops.topk as aiter_topk

    old = (
        aiter_topk._FLYDSL_USE_HERD,
        aiter_topk._FLYDSL_HERD_MIN_M,
        aiter_topk._FLYDSL_HERD_MAX_M,
    )
    try:
        (
            aiter_topk._FLYDSL_USE_HERD,
            aiter_topk._FLYDSL_HERD_MIN_M,
            aiter_topk._FLYDSL_HERD_MAX_M,
        ) = (True, 64, 1024)
        small, b2 = _inputs(100, torch.bfloat16, 62)
        o2 = alloc_route_sort_outputs(100, "cuda")
        assert not route_sort_serves(small, b2, o2["topk_weights"], o2["topk_ids"])
    finally:
        (
            aiter_topk._FLYDSL_USE_HERD,
            aiter_topk._FLYDSL_HERD_MIN_M,
            aiter_topk._FLYDSL_HERD_MAX_M,
        ) = old


@pytest.mark.parametrize("m, valid", [(132, None), (252, None), (132, 100)])
def test_fused_moe_takes_the_route_sort(m, valid):
    """fused_moe with the launch's sort registered (route_sort_presort) against
    fused_moe with its own moe_sorting of biased_grouped_topk's routing: the
    Kimi-K3 A4W4 TP=8 MoE of test_moe_2stage's presort hook (weights / routing
    random). The registered call must not run a plain moe_sorting, and its
    output must match the own-sort call within atomic-accumulation noise (the
    sort tensors themselves are equal bit for bit: the tests above). Skipped
    when the pipeline fused_moe picks for M takes no plain sort (an aux or
    fused sort + quant pipeline: the registration does not apply there)."""
    import aiter
    from aiter import biased_grouped_topk, dtypes
    from aiter.ops.flydsl.moe_route_sort import (
        alloc_route_sort_outputs,
        kimik3_route_sort,
        route_sort_presort,
    )
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility import fp4_utils

    fm = aiter.fused_moe
    inter = 384
    torch_quant = aiter.get_torch_quant(aiter.QuantType.per_1x32)

    def prep(wt):
        q, scale = torch_quant(wt, quant_dtype=dtypes.fp4x2)
        q = q.view(*wt.shape[:-1], wt.shape[-1] // 2)
        scale = scale.view(*wt.shape[:-1], wt.shape[-1] // 32)
        n_rows = scale.shape[0] * scale.shape[1]
        return (
            shuffle_weight(q.view(dtypes.fp4x2), (16, 16)),
            fp4_utils.e8m0_shuffle(scale.view(n_rows, -1)).view(*scale.shape[:2], -1),
        )

    g = torch.Generator(device="cuda").manual_seed(3)
    w1, w1s = prep(
        torch.randn(
            (E, inter * 2, LAT), device="cuda", generator=g, dtype=torch.bfloat16
        )
        / 10
    )
    w2, w2s = prep(
        torch.randn((E, LAT, inter), device="cuda", generator=g, dtype=torch.bfloat16)
        / 10
    )
    kw = {
        "w1_scale": w1s,
        "w2_scale": w2s,
        "quant_type": aiter.QuantType.per_1x32,
        "activation": aiter.ActivationType.Situv2,
        "quant_dtype_a": dtypes.fp4x2,
    }
    hidden = (torch.randn((m, LAT), device="cuda", generator=g) / 10).to(torch.bfloat16)
    logits, bias = _inputs(m, torch.bfloat16, 71 + m)
    nv = (
        None
        if valid is None
        else torch.tensor([valid], dtype=torch.int32, device="cuda")
    )

    calls = []
    real_sorting = fm.moe_sorting

    def counting(*a, **k):
        calls.append(bool(k.get("output_aux")))
        return real_sorting(*a, **k)

    w = torch.empty(m, K, dtype=torch.float32, device="cuda")
    ids = torch.empty(m, K, dtype=torch.int32, device="cuda")
    biased_grouped_topk(logits, bias, w, ids, 1, 1, True, 1.0, nv)
    fm.moe_sorting = counting
    try:
        own = fm.fused_moe(hidden, w1, w2, w, ids, num_local_tokens=nv, **kw)
        plain = calls.count(False)
        if not plain:
            pytest.skip(f"M={m}: fused_moe's pipeline runs no plain moe_sorting")
        calls.clear()
        out = alloc_route_sort_outputs(m, "cuda")
        kimik3_route_sort(logits, bias, out, num_valid_rows=nv)
        fm.register_presorted_moe(route_sort_presort(out, nv))
        got = fm.fused_moe(
            hidden,
            w1,
            w2,
            out["topk_weights"],
            out["topk_ids"],
            num_local_tokens=nv,
            **kw,
        )
    finally:
        fm.moe_sorting = real_sorting
        fm.register_presorted_moe(None)
    torch.cuda.synchronize()
    assert calls.count(False) == 0, "the registered sort was not used"
    rows = m if valid is None else valid
    a, b = own[:rows].double(), got[:rows].double()
    diff = float(1 - 2 * (a * b).sum() / (a * a + b * b).sum())
    assert diff < 1e-4, diff
    assert torch.allclose(own[:rows].float(), got[:rows].float(), rtol=1e-2, atol=1e-2)


def main():
    import time

    from aiter.ops.flydsl.moe_route_sort import (
        alloc_route_sort_outputs,
        kimik3_route_sort,
    )

    rows = []
    for m in TOKENS:
        logits, bias = _inputs(m, torch.bfloat16, 7 + m)
        out = alloc_route_sort_outputs(m, "cuda")
        kimik3_route_sort(logits, bias, out)
        bad = _compare(out, _reference(logits, bias), m)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(100):
            kimik3_route_sort(logits, bias, out)
        torch.cuda.synchronize()
        rows.append(
            (m, "equal" if not bad else ", ".join(bad), (time.perf_counter() - t) * 1e4)
        )
    print("| M | vs topk + sort | eager us a call (incl. host) |\n|---:|---|---:|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]:.1f} |")


if __name__ == "__main__":
    main()
