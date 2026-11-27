# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# The top-16 selection (`_q_keys` .. `_finish`) and the mask-based sort (`_lds_or`, `_counts`, `_pair_row`) are adapted
# from Inferact/amd-kernels 9c6140cb, amd_kernels/moe/router_sigmoid_bias_top16_e896_h7168/{topk,aux}.py
# (SPDX-License-Identifier: Apache-2.0, Copyright contributors to the amd-kernels project). Changes: the logits are read
# as bf16 (or fp32) rows instead of split-K slabs; padding rows past a device row count; the sort is written in AITER's
# opus moe_sorting layout at block_m 32 (pad rows topk << 24 | M) instead of the BM=16 aux layout; one launch from
# logits to the sort, no GEMM.
"""Kimi-K3 routing in one launch: router logits [M, 896] -> AITER's biased top-16 and the block_m-32 MoE sort.

One single-wave workgroup a token (gfx950, M <= 256). The outputs are, bit for bit, what
``aiter.biased_grouped_topk`` (one group: ``topk_reg_kernel``, sigmoid + correction bias, renormalised, times the
scale) followed by ``fused_moe.moe_sorting(..., block_size=32)`` (opus) writes:

* ``topk_weights`` fp32 [M, 16], ``topk_ids`` int32 [M, 16]: the top 16 of (biased score descending, AITER's tie rank
  ascending) in that slot order, weights sigmoid * (scale / sum) with the sum taken in slot order;
* ``sorted_token_ids``: experts ascending, an expert's rows in ascending token order, ``slot << 24 | token``, each
  expert padded to a multiple of 32 rows with ``16 << 24 | M``; ``sorted_weights`` the route's weight (0 on pad
  rows); ``sorted_expert_ids`` one expert id a 32-row block; ``num_valid_ids`` = (padded rows, M);
* ``moe_buf`` [M, 3584] bf16 zeroed (the atomic stage 2 accumulates into it).

Rows at or past ``num_valid_rows[0]`` (when given) are padding, as in ``biased_grouped_topk``: ids -1, weights 0, and
no sorted row.

How the sort is made in the same launch (amd-kernels' aux scheme): every workgroup first writes its share of the pad rows
and of the zeroed buffer (write-through), waits for them, then publishes its token's 16 expert ids into a workspace,
each tagged with the call's parity (bit 31; the parity flips each call through a per-token epoch word, so a word from
the previous call never passes). Each wave loads every token's ids until all carry this call's parity, ORs the (token)
bits into one 256-bit mask per expert in LDS, counts and pads every expert from the masks (the same numbers in every
wave), and writes its token's 16 rows: an expert's first row plus the number of lower tokens in the expert's mask.
Token 0's wave also writes ``sorted_expert_ids`` and ``num_valid_ids``. All M workgroups must be resident at once (they
wait for each other): M <= 256 single-wave workgroups.
"""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import buffer_ops

E, TOPK, NQ, KPL = 896, 16, 4, 16  # experts, routes, 256-expert groups, keys a lane
MAX_M = 256
BM = 32
MASK_WORDS = 8  # 32-bit words of an expert's token mask (M <= 256)
EPL = 14  # experts a lane counts in the sort (64 x 14 = 896)
RANK_UNROLL = 32
MAXC = 64
SENTINELS = RANK_UNROLL
DUMMY0 = MAXC + SENTINELS
ENT_SLOTS = DUMMY0 + 64
ENT_WORDS = ENT_SLOTS * 4
MASK_BYTES = E * MASK_WORDS * 4
SORT_WORDS = E * MASK_WORDS + 1024 + 64  # masks, the experts' first rows, a spare slot a lane for idle ORs
IDS_WORDS = MAX_M * TOPK
EPOCH_BASE = IDS_WORDS
WORKSPACE_WORDS = IDS_WORDS + MAX_M
IDS_VECS = IDS_WORDS // 256  # 4-id vectors a lane loads
PAD_ID = 1023  # a padding token's published id: no expert
SC1 = 0x10  # agent-scope (cross-XCD) stores and loads
POLL_SLEEP = 1
DPP_TREE = (0xB1, 0x4E, 0x141, 0x140, 0x142, 0x143)
NEG_LOG2E = -1.44269504088896340736


def _ir(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _dpp(v, ctrl, row_mask=0xF):
    return fx.Uint32(_rocdl_ops.update_dpp(T.i32, _ir(fx.Int32(0)), _ir(v), ctrl, row_mask, 0xF, True))


def _scan(x):
    for ctrl in (0x111, 0x112, 0x114, 0x118):
        x = x + fx.Int32(_dpp(x, ctrl))
    x = x + fx.Int32(_dpp(x, 0x142, 0xA))
    return x + fx.Int32(_dpp(x, 0x143, 0xC))


def _batcher_pairs(n):
    pairs, p = [], 1
    while p < n:
        k = p
        while k >= 1:
            for j in range(k % p, n - k, 2 * k):
                for i in range(min(k, n - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        pairs.append((i + j, i + j + k))
            k //= 2
        p *= 2
    return pairs


SORT_PAIRS = _batcher_pairs(KPL)


def _ballot(pred):
    return fx.Int64(fx.rocdl.ballot(T.i64, pred))


def _popcount(mask):
    return fx.Int32(fx.math.ctpop(mask).to(fx.Int32))


def _lane_rank(lane):
    """AITER's legacy wave64 DPP tie priority of a lane (lower wins)."""
    low2 = (lane & 3) ^ (((lane >> 2) & 1) * 3)
    bit2 = (((lane >> 2) ^ (lane >> 3)) & 1) << 2
    return ((~lane) & 0x38) | bit2 | low2


def _lds_ptr(byte_addr):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _ir(fx.Int64(byte_addr)))


def _lds_or(byte_addr, value):
    """Workgroup-scope ``atomicrmw or`` on an LDS int32 (``ds_or_b32``)."""
    llvm.AtomicRMWOp(llvm.AtomicBinOp._or, _lds_ptr(byte_addr), _ir(fx.Int32(value)), llvm.AtomicOrdering.monotonic,
                     syncscope="workgroup", alignment=4)


def _row_logits(lr, lane, tok, q, bf16):
    """Group ``q`` of token ``tok``'s logits (experts 256 q + 4 lane + j), widened to fp32 (exact from bf16)."""
    valid = (lane < 32) if q == NQ - 1 else None
    off = tok * E + 256 * q + 4 * lane
    if not bf16:
        v = Vec(buffer_ops.buffer_load(lr, off, vec_width=4, dtype=fx.Float32, mask=valid))
        return [fx.Float32(v[j]) for j in range_constexpr(4)], valid
    w = Vec(buffer_ops.buffer_load(lr, off >> 1, vec_width=2, dtype=fx.Int32, mask=valid))  # 4 bf16 = 2 words
    out = []
    for j in range_constexpr(4):
        word = fx.Int32(w[j // 2])
        bits = (word << 16) if j % 2 == 0 else (word & fx.Int32(-65536))
        out.append(bits.bitcast(fx.Float32))
    return out, valid


def _q_keys(vals, br, lane, q, valid):
    """AITER's sigmoid (rcp(1 + exp2(-log2(e) x)), the product in double), the biased score and its order key."""
    bv = Vec(buffer_ops.buffer_load(br, 256 * q + 4 * lane, vec_width=4, dtype=fx.Float32, mask=valid))
    out = []
    for j in range_constexpr(4):
        y = (vals[j].to(fx.Float64) * fx.Float64(NEG_LOG2E)).to(fx.Float32)
        y = (y > -126.0).select(y, fx.Float32(-126.0))
        e = fx.Float32(_rocdl_ops.exp2(T.f32, _ir(y)))
        sg = fx.Float32(fx.rocdl.rcp(T.f32, fx.Float32(1.0) + e))
        u = (sg + fx.Float32(bv[j])).bitcast(fx.Int32)
        k = fx.Uint32(u ^ ((u >> 31) | fx.Int32(-(2**31))))
        out.append((sg, k if valid is None else valid.select(k, fx.Uint32(0))))
    return out


def _pivot(st, lane):
    key = st.key
    head = key[0]
    for i in range_constexpr(1, KPL):
        head = (key[i] > head).select(key[i], head)
    above = fx.Int32(0)
    for k in range_constexpr(1, 16):
        above = above + (_dpp(head, 0x120 + k) > head).select(fx.Int32(1), fx.Int32(0))
    inv = (above <= 3).select(~head, fx.Uint32(0))
    for ctrl in DPP_TREE:
        r = _dpp(inv, ctrl)
        inv = (r > inv).select(r, inv)
    pivot = ~fx.Uint32(fx.rocdl.readlane(T.i32, inv, fx.Int32(63)))
    cand = [key[i] >= pivot for i in range_constexpr(KPL)]
    ncl = cand[0].select(fx.Int32(1), fx.Int32(0))
    for i in range_constexpr(1, KPL):
        ncl = ncl + cand[i].select(fx.Int32(1), fx.Int32(0))
    incl = _scan(ncl)
    st.cand = cand
    st.excl = incl - ncl
    st.nc = fx.Int32(fx.rocdl.readlane(T.i32, incl, fx.Int32(63)))


def _ent_addr(ent_base, slot):
    return ent_base + slot * 16


def _entry(st_key, tie_rank, sig, expert):
    return Vec.from_elements([fx.Int32(0xFFFF) - tie_rank, fx.Int32(st_key), sig.bitcast(fx.Int32), expert], fx.Int32)


def _fast_write(st, ent_base, lane):
    run = st.excl
    for i in range_constexpr(KPL):
        slot = st.cand[i].select(run, fx.Int32(DUMMY0) + lane)
        ent = _entry(st.key[i], (st.rl << 5) | i, st.sig[i], 256 * (i // 4) + 4 * lane + (i % 4))
        llvm.store(_ir(ent), _lds_ptr(_ent_addr(ent_base, slot)), alignment=16)
        run = run + st.cand[i].select(fx.Int32(1), fx.Int32(0))
    zero = fx.Int32(0)
    llvm.store(_ir(Vec.from_elements([zero, zero, zero, zero], fx.Int32)),
               _lds_ptr(_ent_addr(ent_base, (lane < SENTINELS).select(st.nc + lane, fx.Int32(DUMMY0) + lane))),
               alignment=16)
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    fx.rocdl.sched_barrier(0)


def _rank_start(st, ent_base, lane):
    own = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(_ent_addr(ent_base, lane)), alignment=16))
    st.mykey = fx.Uint64(llvm.bitcast(T.i64, _ir(Vec.from_elements([own[0], own[1]], fx.Int32))))
    st.mysig = fx.Int32(own[2])
    st.myid = fx.Int32(own[3])


def _rank_step(rank, e, st, ent_base):
    others = [fx.Uint64(llvm.load(T.i64, _lds_ptr(_ent_addr(ent_base, e + u)), alignment=8))
              for u in range_constexpr(RANK_UNROLL)]
    for u in range_constexpr(RANK_UNROLL):
        rank = rank + (others[u] > st.mykey).select(fx.Int32(1), fx.Int32(0))
    return rank


def _slow_select(st):
    key = st.key
    srt = list(key)
    for i, j in SORT_PAIRS:
        lt = srt[i] < srt[j]
        srt[i], srt[j] = lt.select(srt[i], srt[j]), lt.select(srt[j], srt[i])
    consumed = fx.Int32(0)
    cand = fx.Uint32(0)
    before = fx.Int32(0)
    found = fx.Int32(0)
    prev = fx.Uint32(0)
    start = fx.Int32(0)
    for _ in range_constexpr(TOPK):
        head = srt[KPL - 1]
        m = head
        for ctrl in DPP_TREE:
            r = _dpp(m, ctrl)
            m = (r > m).select(r, m)
        gmax = fx.Uint32(fx.rocdl.readlane(T.i32, m, fx.Int32(63)))
        at = head == gmax
        n = _popcount(_ballot(at))
        for t in range_constexpr(KPL - 1, 0, -1):
            srt[t] = at.select(srt[t - 1], srt[t])
        srt[0] = at.select(fx.Uint32(0), srt[0])
        start = (gmax != prev).select(consumed, start)
        prev = gmax
        hit = (found == 0) & (consumed + n >= TOPK)
        cand = hit.select(gmax, cand)
        before = hit.select(start, before)
        found = hit.select(fx.Int32(1), found)
        consumed = consumed + n
    need = fx.Int32(TOPK) - before
    strict = [key[i] > cand for i in range_constexpr(KPL)]
    tie = [key[i] == cand for i in range_constexpr(KPL)]
    nties = tie[0].select(fx.Int32(1), fx.Int32(0))
    for i in range_constexpr(1, KPL):
        nties = nties + tie[i].select(fx.Int32(1), fx.Int32(0))
    total_ties = fx.Int32(fx.rocdl.readlane(T.i32, _scan(nties), fx.Int32(63)))
    return SimpleNamespace(sig=st.sig, key=key, rl=st.rl, need=need, tie=tie, strict=strict, nties=nties,
                           total_ties=total_ties)


def _tie_masks(st, smem, lane):
    smem.tie.ptr[st.rl] = st.nties
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    fx.rocdl.sched_barrier(0)
    at_rank = fx.Int32(smem.tie.ptr[lane])
    smem.tex.ptr[lane] = _scan(at_rank) - at_rank
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    fx.rocdl.sched_barrier(0)
    run = fx.Int32(smem.tex.ptr[st.rl])
    bits = fx.Int32(0)
    for i in range_constexpr(KPL):
        take = st.tie[i] & (run < st.need)
        bits = bits | take.select(fx.Int32(1 << i), fx.Int32(0))
        run = run + st.tie[i].select(fx.Int32(1), fx.Int32(0))
    smem.tmask.ptr[lane] = bits


def _slow_out(st, smem, ent_base, lane):
    sig, key, strict, tie, need, total_ties, rl = st.sig, st.key, st.strict, st.tie, st.need, st.total_ties, st.rl
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    fx.rocdl.sched_barrier(0)
    slow_bits = fx.Int32(smem.tmask.ptr[lane])
    exact = total_ties == need
    sel = [strict[i] | (exact.select(tie[i], ((slow_bits >> i) & 1) != 0)) for i in range_constexpr(KPL)]
    nsel = sel[0].select(fx.Int32(1), fx.Int32(0))
    for i in range_constexpr(1, KPL):
        nsel = nsel + sel[i].select(fx.Int32(1), fx.Int32(0))
    run = _scan(nsel) - nsel
    for i in range_constexpr(KPL):
        slot_i = sel[i].select(run, fx.Int32(DUMMY0) + lane)
        ent = _entry(key[i], (rl << 5) | i, sig[i], 256 * (i // 4) + 4 * lane + (i % 4))
        llvm.store(_ir(ent), _lds_ptr(_ent_addr(ent_base, slot_i)), alignment=16)
        run = run + sel[i].select(fx.Int32(1), fx.Int32(0))
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    fx.rocdl.sched_barrier(0)
    own = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(_ent_addr(ent_base, lane % TOPK)), alignment=16))
    mykey = fx.Uint64(llvm.bitcast(T.i64, _ir(Vec.from_elements([own[0], own[1]], fx.Int32))))
    rank = fx.Int32(0)
    for e in range_constexpr(TOPK):
        other = fx.Uint64(llvm.load(T.i64, _lds_ptr(_ent_addr(ent_base, e)), alignment=8))
        rank = rank + (other > mykey).select(fx.Int32(1), fx.Int32(0))
    return rank, fx.Int32(own[2]), fx.Int32(own[3])


def _finish(rank, valid, mysig, myid, lane, smem, wr, idr, tok, i32_os, i32_scale):
    """Slot ``rank`` of the selected: lanes 0-15 write their slot's id and sigmoid * (scale / slot-order sum)."""
    slot = ((rank < TOPK) & valid).select(rank, fx.Int32(TOPK))
    smem.osig.ptr[slot] = mysig.bitcast(fx.Float32)
    smem.oid.ptr[slot] = myid
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    fx.rocdl.sched_barrier(0)
    out_sig = fx.Float32(smem.osig.ptr[lane % TOPK])
    out_id = fx.Int32(smem.oid.ptr[lane % TOPK])
    bits = out_sig.bitcast(fx.Int32)
    total = fx.Int32(fx.rocdl.readlane(T.i32, bits, fx.Int32(0))).bitcast(fx.Float32)
    for r in range_constexpr(1, TOPK):
        total = total + fx.Int32(fx.rocdl.readlane(T.i32, bits, fx.Int32(r))).bitcast(fx.Float32)
    factor = i32_scale.bitcast(fx.Float32) / total
    w = (total > 0.0).select(out_sig * factor, fx.Float32(0.0))
    keep = lane < TOPK
    buffer_ops.buffer_store(w, wr, tok * i32_os + lane, mask=keep)
    buffer_ops.buffer_store(out_id, idr, tok * i32_os + lane, mask=keep)
    return out_id, w


def _counts(lds_base, lane):
    """Experts 14 lane .. 14 lane + 13: padded counts (block_m 32) and first rows; ``total`` the padded rows."""
    mw = MASK_WORDS
    words = [Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(lds_base + EPL * lane * mw * 4 + 16 * i), alignment=16))
             for i in range_constexpr(EPL * mw // 4)]
    pad = []
    for e in range_constexpr(EPL):
        c = fx.Int32(fx.math.ctpop(fx.Int32(words[e * (mw // 4)][0])))
        for j in range_constexpr(1, mw):
            c = c + fx.Int32(fx.math.ctpop(fx.Int32(words[e * (mw // 4) + j // 4][j % 4])))
        pad.append((c + (BM - 1)) & fx.Int32(-BM))
    lane_rows = pad[0]
    for e in range_constexpr(1, EPL):
        lane_rows = lane_rows + pad[e]
    incl = _scan(lane_rows)
    run = incl - lane_rows
    cum = []
    for e in range_constexpr(EPL):
        cum.append(run)
        run = run + pad[e]
    return SimpleNamespace(pad=pad, cum=cum, total=fx.Int32(fx.rocdl.readlane(T.i32, incl, fx.Int32(63))))


def _publish_cum(st, lds_base, lane):
    for e in range_constexpr(EPL):
        llvm.store(_ir(st.cum[e]), _lds_ptr(lds_base + MASK_BYTES + (EPL * lane + e) * 4), alignment=4)
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    fx.rocdl.sched_barrier(0)


def _pair_row(lds_base, expert, tok):
    """Token ``tok``'s route to ``expert``: the expert's first row plus the number of lower tokens in its mask."""
    first = fx.Int32(llvm.load(T.i32, _lds_ptr(lds_base + MASK_BYTES + expert * 4), alignment=4))
    w0 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(lds_base + expert * (MASK_WORDS * 4)), alignment=16))
    w1 = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(lds_base + expert * (MASK_WORDS * 4) + 16), alignment=16))
    tw = tok >> 5
    low = (fx.Int32(1) << (tok & 31)) - fx.Int32(1)
    rank = fx.Int32(0)
    for w in range_constexpr(MASK_WORDS):
        word = fx.Int32((w0 if w < 4 else w1)[w % 4])
        below = (tw > w).select(word, (tw == w).select(word & low, fx.Int32(0)))
        rank = rank + fx.Int32(fx.math.ctpop(below))
    return first + rank


def _max_blocks(st):
    top = st.pad[0] >> 5
    for e in range_constexpr(1, EPL):
        top = (st.pad[e] >> 5 > top).select(st.pad[e] >> 5, top)
    for ctrl in DPP_TREE:
        r = fx.Int32(_dpp(top, ctrl))
        top = (r > top).select(r, top)
    return fx.Int32(fx.rocdl.readlane(T.i32, top, fx.Int32(63)))


def build_kimik3_route_sort(bf16_logits: bool, has_num_valid_rows: bool):
    """The launcher: ``bf16_logits`` (else fp32), ``has_num_valid_rows`` (else every row is real)."""
    name = f"kimik3_route_sort_e896_top16_bm32_{'bf16' if bf16_logits else 'f32'}" + ("_nv" if has_num_valid_rows else "")

    @fx.struct
    class Shared:
        ent: fx.Array[fx.Int32, ENT_WORDS, 16]
        osig: fx.Array[fx.Float32, TOPK + 1, 16]
        oid: fx.Array[fx.Int32, TOPK + 1, 16]
        tie: fx.Array[fx.Int32, 64, 16]
        tex: fx.Array[fx.Int32, 64, 16]
        tmask: fx.Array[fx.Int32, 64, 16]
        buf: fx.Array[fx.Int32, SORT_WORDS, 16]

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(arg_logits: fx.Int64, arg_bias: fx.Int64, arg_w: fx.Int64, arg_ids: fx.Int64, arg_nvrows: fx.Int64,
               arg_ws: fx.Int64, arg_sti: fx.Int64, arg_sw: fx.Int64, arg_sei: fx.Int64, arg_nv: fx.Int64,
               arg_buf: fx.Int64, i32_m: fx.Int32, i32_os: fx.Int32, i32_scale: fx.Int32, i32_cap: fx.Int32,
               i32_zvecs: fx.Int32):
        lane, tok = fx.thread_idx.x, fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        ent_base = fx.Int32(fx.ptrtoint(smem.ent.ptr))
        lds_base = fx.Int32(fx.ptrtoint(smem.buf.ptr))
        cap_bytes = fx.Int64(i32_cap) * 4
        sti_r = buffer_ops.create_buffer_resource_from_addr(arg_sti, num_records_bytes=cap_bytes)
        sw_r = buffer_ops.create_buffer_resource_from_addr(arg_sw, num_records_bytes=cap_bytes)
        mb_r = buffer_ops.create_buffer_resource_from_addr(arg_buf, num_records_bytes=fx.Int64(i32_zvecs) * 16)
        ws_r = buffer_ops.create_buffer_resource_from_addr(arg_ws, num_records_bytes=WORKSPACE_WORDS * 4)

        # 1. this workgroup's share of the pad rows and of the zeroed buffer, write-through, acknowledged before the
        #    token's ids are published: a wave that sees every token's ids writes its valid rows after every pad
        nthreads = i32_m * 64
        pad_word = fx.Int32(TOPK << 24) | i32_m
        zero = fx.Int32(0)
        zeros = Vec.from_elements([zero, zero, zero, zero], fx.Int32)
        gt = tok * 64 + lane
        idx = gt
        while idx < i32_cap:
            buffer_ops.buffer_store(pad_word, sti_r, idx, cache_modifier=SC1)
            buffer_ops.buffer_store(zero, sw_r, idx, cache_modifier=SC1)
            idx = idx + nthreads
        v = gt
        while v < i32_zvecs:
            buffer_ops.buffer_store(zeros, mb_r, v * 4)
            v = v + nthreads
        fx.rocdl.s_waitcnt(vmcnt=0)

        # 2. the call's parity (this token's epoch word, advanced every call)
        ep = fx.Int32(buffer_ops.buffer_load(ws_r, EPOCH_BASE + tok, vec_width=1, dtype=fx.Int32,
                                             cache_modifier=SC1 | 1)) + 1
        par = ep & 1

        # 3. the top-16 (or a padding row)
        out_bytes = fx.Int64(i32_m) * fx.Int64(i32_os) * 4
        wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=out_bytes)
        idr = buffer_ops.create_buffer_resource_from_addr(arg_ids, num_records_bytes=out_bytes)
        real = tok < i32_m
        if const_expr(has_num_valid_rows):
            nvr = buffer_ops.create_buffer_resource_from_addr(arg_nvrows, num_records_bytes=4)
            real = tok < fx.Int32(buffer_ops.buffer_load(nvr, 0, vec_width=1, dtype=fx.Int32))
        out_id = fx.Int32(PAD_ID)
        out_w = fx.Float32(0.0)
        if real:
            lr = buffer_ops.create_buffer_resource_from_addr(
                arg_logits, num_records_bytes=fx.Int64(i32_m) * (E * (2 if bf16_logits else 4)))
            br = buffer_ops.create_buffer_resource_from_addr(arg_bias, num_records_bytes=E * 4)
            st = SimpleNamespace(sig=[], key=[], rl=_lane_rank(lane))
            for q in range_constexpr(NQ):
                vals, valid = _row_logits(lr, lane, tok, q, bf16_logits)
                for sg, k in _q_keys(vals, br, lane, q, valid):
                    st.sig.append(sg)
                    st.key.append(k)
            _pivot(st, lane)
            oid = fx.Int32(PAD_ID)
            ow = fx.Float32(0.0)
            if st.nc <= MAXC:
                _fast_write(st, ent_base, lane)
                _rank_start(st, ent_base, lane)
                rank = fx.Int32(0)
                e = fx.Int32(0)
                while e < st.nc:
                    rank = _rank_step(rank, e, st, ent_base)
                    e = e + RANK_UNROLL
                oid, ow = _finish(rank, lane < st.nc, st.mysig, st.myid, lane, smem, wr, idr, tok, i32_os, i32_scale)
            else:
                ss = _slow_select(st)
                if ss.total_ties != ss.need:
                    _tie_masks(ss, smem, lane)
                rank, mysig, myid = _slow_out(ss, smem, ent_base, lane)
                oid, ow = _finish(rank, lane < TOPK, mysig, myid, lane, smem, wr, idr, tok, i32_os, i32_scale)
            out_id = oid
            out_w = ow
        else:
            keep = lane < TOPK
            buffer_ops.buffer_store(fx.Int32(-1), idr, tok * i32_os + lane, mask=keep)
            buffer_ops.buffer_store(fx.Float32(0.0), wr, tok * i32_os + lane, mask=keep)

        # 4. publish the epoch and the token's 16 ids, tagged with the parity
        buffer_ops.buffer_store(ep, ws_r, EPOCH_BASE + tok, mask=lane == 0, cache_modifier=SC1)
        buffer_ops.buffer_store(out_id | (par << 31), ws_r, tok * TOPK + lane, mask=lane < TOPK, cache_modifier=SC1)

        # 5. every token's ids, polled until all carry the parity; their token bits ORed into the expert masks
        for i in range_constexpr(E * MASK_WORDS * 4 // 1024):
            llvm.store(_ir(zeros), _lds_ptr(lds_base + i * 1024 + lane * 16), alignment=16)
        nwords = i32_m * TOPK
        idw = [Vec.filled(4, 0, fx.Int32) for _ in range_constexpr(IDS_VECS)]
        stale = fx.Int32(1)
        while stale != 0:
            bad = fx.Int32(0)
            loaded = []
            for it in range_constexpr(IDS_VECS):
                wi = (it * 64 + lane) * 4
                inside = wi < nwords
                vv = Vec(buffer_ops.buffer_load(ws_r, wi, vec_width=4, dtype=fx.Int32, mask=inside,
                                                cache_modifier=SC1 | 1))
                for ee in range_constexpr(4):
                    bad = bad | inside.select(((fx.Int32(vv[ee]) >> 31) & 1) ^ par, fx.Int32(0))
                loaded.append(vv)
            idw = loaded
            stale = _popcount(_ballot(bad != 0))
            fx.rocdl.s_sleep(POLL_SLEEP)
        for it in range_constexpr(IDS_VECS):
            for ee in range_constexpr(4):
                wi = (it * 64 + lane) * 4 + ee
                ex = fx.Int32(idw[it][ee]) & 1023
                use = (wi < nwords) & (ex < E)
                t_ = wi >> 4
                _lds_or(use.select(lds_base + (ex * MASK_WORDS + (t_ >> 5)) * 4,
                                   lds_base + MASK_BYTES + 4096 + lane * 4),
                        use.select(fx.Int32(1) << (t_ & 31), fx.Int32(0)))
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.rocdl.sched_barrier(0)

        # 6. counts, first rows, this token's 16 rows
        ac = _counts(lds_base, lane)
        _publish_cum(ac, lds_base, lane)
        keep = (lane < TOPK) & (out_id < E)
        row = _pair_row(lds_base, keep.select(out_id, fx.Int32(0)), tok)
        buffer_ops.buffer_store(tok | (lane << 24), sti_r, row, mask=keep, cache_modifier=SC1)
        buffer_ops.buffer_store(out_w, sw_r, row, mask=keep, cache_modifier=SC1)

        # 7. token 0: num_valid_ids and the expert of every 32-row block
        if tok == 0:
            nv_r = buffer_ops.create_buffer_resource_from_addr(arg_nv, num_records_bytes=8)
            buffer_ops.buffer_store(ac.total, nv_r, 0, mask=lane == 0, cache_modifier=SC1)
            buffer_ops.buffer_store(i32_m, nv_r, 1, mask=lane == 0, cache_modifier=SC1)
            sei_r = buffer_ops.create_buffer_resource_from_addr(arg_sei, num_records_bytes=cap_bytes)
            maxb = _max_blocks(ac)
            blk = fx.Int32(0)
            while blk < maxb:
                for e in range_constexpr(EPL):
                    buffer_ops.buffer_store(EPL * lane + e, sei_r, (ac.cum[e] >> 5) + blk,
                                            mask=blk < (ac.pad[e] >> 5), cache_modifier=SC1)
                blk = blk + 1

    @flyc.jit
    def launch(arg_logits: fx.Int64, arg_bias: fx.Int64, arg_w: fx.Int64, arg_ids: fx.Int64, arg_nvrows: fx.Int64,
               arg_ws: fx.Int64, arg_sti: fx.Int64, arg_sw: fx.Int64, arg_sei: fx.Int64, arg_nv: fx.Int64,
               arg_buf: fx.Int64, i32_m: fx.Int32, i32_os: fx.Int32, i32_scale: fx.Int32, i32_cap: fx.Int32,
               i32_zvecs: fx.Int32, stream: fx.Stream):
        kernel(arg_logits, arg_bias, arg_w, arg_ids, arg_nvrows, arg_ws, arg_sti, arg_sw, arg_sei, arg_nv, arg_buf,
               i32_m, i32_os, i32_scale, i32_cap, i32_zvecs).launch(grid=(i32_m, 1, 1), block=(64, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch
