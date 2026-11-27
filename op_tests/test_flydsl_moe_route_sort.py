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

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an AMD GPU")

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

    assert not aiter_topk._FLYDSL_USE_HERD, "the reference must be the exact top-16 (HERD off)"
    m = logits.shape[0]
    w = torch.empty(m, K, dtype=torch.float32, device="cuda")
    ids = torch.empty(m, K, dtype=torch.int32, device="cuda")
    biased_grouped_topk(logits, bias, w, ids, 1, 1, True, 1.0, num_valid_rows)
    srt = moe_sorting(ids, w, E, LAT, torch.bfloat16, BM,
                      num_local_tokens=num_valid_rows if num_valid_rows is not None else None)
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
        bad.append(f"num_valid {out['num_valid_ids'][:2].tolist()} vs {r_nv[:2].tolist()}")
        return bad
    nv = int(r_nv[0])
    if not torch.equal(out["sorted_ids"][:nv], r_ids[:nv]):
        bad.append(f"sorted_ids ({int((out['sorted_ids'][:nv] != r_ids[:nv]).sum())} of {nv})")
    real = (r_ids[:nv] & 0xFFFFFF) < m
    if not torch.equal(out["sorted_weights"][:nv][real].view(torch.int32), r_w[:nv][real].view(torch.int32)):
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
    from aiter.ops.flydsl.moe_route_sort import alloc_route_sort_outputs, kimik3_route_sort

    logits, bias = _inputs(m, dtype, 7 + m, ties)
    out = alloc_route_sort_outputs(m, "cuda")
    out["moe_buf"].fill_(1.0)
    for call in range(2):  # the second call: the other parity
        kimik3_route_sort(logits, bias, out)
        assert not _compare(out, _reference(logits, bias), m), (call, _compare(out, _reference(logits, bias), m))


def test_graph_replay_follows_new_inputs():
    from aiter.ops.flydsl.moe_route_sort import alloc_route_sort_outputs, kimik3_route_sort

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
    from aiter.ops.flydsl.moe_route_sort import alloc_route_sort_outputs, kimik3_route_sort

    m = 132
    logits, bias = _inputs(m, torch.bfloat16, 31)
    nv = torch.tensor([valid], dtype=torch.int32, device="cuda")
    out = alloc_route_sort_outputs(m, "cuda")
    kimik3_route_sort(logits, bias, out, num_valid_rows=nv)
    w, ids, _ = _reference(logits, bias, nv)
    torch.cuda.synchronize()
    assert torch.equal(out["topk_ids"], ids) and torch.equal(out["topk_weights"].view(torch.int32), w.view(torch.int32))
    # the sort over the real rows only (a sort of the first `valid` rows' routes)
    srt = _reference(logits[:valid].contiguous(), bias)[2]
    nvr = int(srt[3][0])
    assert int(out["num_valid_ids"][0]) == nvr
    assert torch.equal(out["sorted_ids"][:nvr] & 0xFFFFFF, torch.where((srt[0][:nvr] & 0xFFFFFF) < valid,
                                                                        srt[0][:nvr] & 0xFFFFFF, torch.full_like(srt[0][:nvr], m)))


def main():
    import time

    from aiter.ops.flydsl.moe_route_sort import alloc_route_sort_outputs, kimik3_route_sort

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
        rows.append((m, "equal" if not bad else ", ".join(bad), (time.perf_counter() - t) * 1e4))
    print("| M | vs topk + sort | eager us a call (incl. host) |\n|---:|---|---:|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]:.1f} |")


if __name__ == "__main__":
    main()
