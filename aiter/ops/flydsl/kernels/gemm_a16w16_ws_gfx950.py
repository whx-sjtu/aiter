# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""BF16 weight-stream split-K GEMM for decode widths (M <= 256) on gfx950.

C[M, N] = A[M, K] @ B[N, K]^T. Every workgroup owns one N band (a run of
16-column blocks, the bands split N as evenly as possible) and one of S equal
K chunks, so each weight byte is read once and the grid is one wave of
workgroups. All M rows stay in the workgroup: wave w owns rows
[w * WMS * 16, (w + 1) * WMS * 16) and DMAs them into its own LDS ring a_dist
blocks ahead; B streams through a shared LDS ring (non-temporal) STAGES - 1
blocks ahead. The main loop's loads are inline-asm LDS DMAs with vmcnt waits
counted from a static issue schedule (ws_schedule).

S > 1: every K chunk stores its fp32 partial tile (16x16 fragments, 1 KB
contiguous a store) to a workspace, takes a ticket on its band's monotonic
semaphore, waits for the band's S partials and sums 1/S of the fragment lanes
in chunk order: deterministic, one rounding to BF16 (as an unsplit GEMM).
local=1 puts a band's chunks on workgroups 8 apart (one XCC while the
dispatcher round-robins); each chunk publishes its XCC id and reads the
partials from L2 when all S writers shared its XCC, otherwise from memory.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

from .gemm_a16w16_band_gfx950 import _as_i32, _bstore, _gep, _lds_ptr3, _rsrc, _swizzle_xor16
from .gemm_a16w16_gfx950_utils import _global_sync_ptr
from .tensor_shim import AITER_FLYDSL_KERNARG_PRELOAD

WARP = 64
BK = 128  # default K elements a pipeline block
DMA_BYTES = 16
VEC = 8  # bf16 a 16-byte vector
AUX_SYS = 17  # sc0 sc1 (gfx940+ cache policy): the split-K partials, written through for any XCC to read


def ws_schedule(kl, stages, a_dist, a_loads, b_loads):
    """Static issue schedule of the K loop: one (issue A block or None, issue B block or None, vmcnt) a
    block, plus the vmcnt before block 0. Prologue: B(0..stages-2), A(0..a_dist-1). Block `it` issues
    A(it + a_dist) and B(it + stages - 1) (when they exist), computes, then waits until A(it + 1) and
    B(it + 1) landed: vmcnt counts loads in issue order, so the wait is the number issued after them."""
    log = [("B", x, b_loads) for x in range(min(stages - 1, kl))] + [("A", x, a_loads) for x in range(min(a_dist, kl))]
    pos = {}

    def after(x):  # loads issued after A(x) and B(x)
        i = max(pos[("A", x)], pos[("B", x)])
        return sum(c for _, _, c in log[i + 1:])

    def index():
        for i, (t, x, _) in enumerate(log):
            pos[(t, x)] = i

    index()
    first = after(0)
    blocks = []
    for it in range(kl):
        a = it + a_dist if it + a_dist < kl else None
        b = it + stages - 1 if it + stages - 1 < kl else None
        log += ([("A", a, a_loads)] if a is not None else []) + ([("B", b, b_loads)] if b is not None else [])
        index()
        blocks.append((a, b, after(it + 1) if it + 1 < kl else 0))
    return first, blocks


def ws_geometry(m, n, k, split_k, m_waves, bands=None, bk=BK):
    """Static geometry, or a ValueError naming the unsupported part."""
    if not 0 < m <= 256 or n % 4 or k % bk or bk not in (64, 128):
        raise ValueError("ws GEMM needs 0 < M <= 256, N % 4 == 0, K % bk == 0, bk 64 or 128")
    kb = k // bk
    if split_k < 1 or kb % split_k:
        raise ValueError(f"split_k {split_k} must divide K / 128 = {kb}")
    mblk = (m + 15) // 16
    wms = (mblk + m_waves - 1) // m_waves
    if m_waves < 1 or (m_waves - 1) * wms >= mblk:
        raise ValueError(f"m_waves {m_waves} leaves a wave without rows at M {m}")
    nblk = (n + 15) // 16
    nb = bands or max(1, 256 // split_k)
    nb = min(nb, nblk)
    bn_steps = (nblk + nb - 1) // nb
    return {"kb": kb, "kl": kb // split_k, "wms": wms, "nblk": nblk, "bands": nb, "bn_steps": bn_steps,
            "grid": nb * split_k}


def chain_schedule(kl, dist, loads):
    """One stream of loads (blocks dist ahead, `loads` vm ops a block): the vmcnt before block 0, then a block's
    (block issued or None, vmcnt that leaves block it + 1 landed)."""
    first = (min(dist, kl) - 1) * loads
    return first, [(it + dist if it + dist < kl else None, max(0, min(it + dist, kl - 1) - (it + 1)) * loads)
                   for it in range(kl)]


@functools.lru_cache(maxsize=256)
def build_ws(m, n, k, split_k, m_waves, stages, bands=0, bk=BK, a_dist=1, local=0, sync=0, wspec=0, own=0, wb=0, apf=0, xskew=0):
    """m: the 16-row bucket (a multiple of 16); the launch passes the actual M <= m as an argument.
    sync 1: the band's ticket is taken at the start (its latency hides under the main loop) and each chunk
    publishes (launch, XCC) after its partial; one spin on those S slots both waits for the band and tells
    whether it shares an XCC (sync 0: ticket after the partial, spin on the count, then read the XCC ids).
    wspec 1: one extra wave issues every B DMA; the m_waves compute waves issue only their A DMAs, so their
    vmcnt no longer waits behind B's HBM loads (loads return in order a wave) and both streams run their own
    distance (A a_dist blocks, B stages - 1).
    own 1: chunk ks sums each compute wave's fragments g with g % S == ks and keeps them in its registers: it
    stores and reads (S - 1) / S of the partials; the same sum in the same order, bit for bit.
    wb 1 (local=1, sync=1): the partials are stored write-back (sc0) and read from L2 when the band's S chunks
    share an XCC (sync's slots tell); otherwise each chunk writes the same partials through from its registers and
    the band syncs once more before reading them from memory. Saves writing the partials through to memory.
    apf 1: a wave reads its A fragments of the next 32-K step with the next B fragments, before the MFMAs of this
    one (apf 0 reads them two at a time between the MFMAs, each LDS latency exposed: ISA, 12-09). Same MFMA order.
    xskew 1 (tests only): each chunk reports XCC + ks, so no band looks co-located (the memory read-back paths)."""
    assert m % 16 == 0, "build_ws takes the 16-row bucket"
    g = ws_geometry(m, n, k, split_k, m_waves, bands or None, bk)
    BK = bk  # noqa: N806 (the build's K block)
    S, KL, WMS, NBLK, NB, BNS = split_k, g["kl"], g["wms"], g["nblk"], g["bands"], g["bn_steps"]
    STAGES = max(2, min(stages, KL + 1))
    if wspec:  # separate waves, separate vmcnt streams: no ordering between A and B
        D = max(1, a_dist)
    else:
        D = max(1, min(a_dist, STAGES - 2)) if STAGES >= 3 else 1  # A(x) must go out after B(x)
    NC = m_waves  # compute waves; wspec adds the B loader wave NC
    THREADS = (NC + (1 if wspec else 0)) * WARP
    BN = BNS * 16
    ROWS_PER_LOAD = (WARP if wspec else THREADS) // (BK // VEC)  # BK / 8 threads cover a row
    B_LOADS = (BN + ROWS_PER_LOAD - 1) // ROWS_PER_LOAD
    B_ROWS = B_LOADS * ROWS_PER_LOAD  # staged rows (rows past the band read zero)
    B_STAGE = B_ROWS * BK
    A_RING = (D + 1) * m_waves * WMS * 16 * BK  # each wave's rows, D + 1 blocks
    LDS_ELEMS = STAGES * B_STAGE + A_RING
    assert LDS_ELEMS * 2 <= 160 * 1024, "B ring does not fit LDS"
    FR = m_waves * WMS * BNS  # 16x16 fragments a workgroup
    LOCAL = bool(local) and S > 1 and NB % 8 == 0
    WB = bool(wb) and S > 1
    assert not WB or (LOCAL and sync), "wb needs local=1 (bands % 8 == 0) and sync=1"
    XCD_MAP = not LOCAL and (NB * S) % 8 == 0 and 8 % S == 0
    K_BLOCKS16 = BK * 2 // 16
    A_ROWS_PER_DMA = WARP // (BK // VEC)  # rows one wave's 1 KB DMA covers
    A_LOADS = WMS * 16 // A_ROWS_PER_DMA
    if wspec:
        FIRST_A, SCH_A = chain_schedule(KL, D, A_LOADS)
        FIRST_B, SCH_B = chain_schedule(KL, STAGES - 1, B_LOADS)
        SCHED = [(a, b, (wa, wb)) for (a, wa), (b, wb) in zip(SCH_A, SCH_B)]
    else:
        FIRST_WAIT, SCHED = ws_schedule(KL, STAGES, D, A_LOADS, B_LOADS)
    # the scf.for body is the longest run of identical (issues A, issues B, wait) blocks; the rest unroll
    kinds = [(a is not None, b is not None, w) for a, b, w in SCHED]
    L0, L1 = 0, 0
    i = 0
    while i < KL:
        j = i
        while j + 1 < KL and kinds[j + 1] == kinds[i]:
            j += 1
        if j + 1 - i > L1 - L0:
            L0, L1 = i, j + 1
        i = j + 1
    if L1 - L0 < 2:
        L0 = L1 = KL  # all unrolled
    LdsArr = fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_ws(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, WS: fx.Pointer, SEM: fx.Pointer, M: fx.Int32):
        acc0 = arith.constant_vector(0.0, T.vec(4, T.f32))
        bf16x8 = fx.Vector.make_type(VEC, fx.BFloat16)
        Mr = fx.Int32(M)  # actual rows (<= the bucket m the code is built for)
        a_rsrc = _rsrc(A, Mr * (k * 2))
        b_rsrc = _rsrc(B, n * k * 2)
        c_rsrc = _rsrc(C, Mr * (n * 2))
        lds = fx.SharedAllocator().allocate(LdsArr).peek().ptr
        lds_i64 = fx.Int64(fx.ptrtoint(lds))

        tid = fx.thread_idx.x
        wid = tid // WARP
        lane = fx.Int32(tid % WARP)
        pid = fx.Int32(fx.block_idx.x)
        if const_expr(LOCAL):  # a band's S chunks 8 apart: one XCD (pid % 8) holds all of them
            ks = pid // 8 % S
            band = pid // (8 * S) * 8 + pid % 8
        elif const_expr(XCD_MAP):  # XCD x = pid % 8 keeps one K chunk: its share of A stays in its L2
            xcd = pid % 8
            ks = xcd % S
            band = pid // 8 * (8 // S) + xcd // S
        else:
            ks = pid % S
            band = pid // S
        blk0 = band * NBLK // NB
        blk1 = (band + 1) * NBLK // NB
        row0 = blk0 * 16
        nrows = (blk1 * 16 < n).select(blk1 * 16, fx.Int32(n)) - row0  # columns of C this band owns
        k_begin = ks * (KL * BK)
        if const_expr(LOCAL or (sync and S > 1)):
            my_xcc = fx.Int32(llvm.InlineAsmOp(T.i32, [], "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID)", "=s",
                                               has_side_effects=True).result)
            if const_expr(xskew):
                my_xcc = (my_xcc + ks) % 8
        if const_expr(sync and S > 1):
            launch_tag = fx.Int64(0)  # 1 + this launch's index for the band (its semaphore moves by S a launch)
            if tid == 0:
                tk0 = fx.atomic_add(_global_sync_ptr(SEM, band, fx.Int64), fx.Int64(1), syncscope="agent")
                launch_tag = tk0 // S + 1

        def kbyte(kblk):  # byte offset of block kblk inside the chunk (the buffer ops' scalar offset)
            return fx.arith.unwrap(fx.Int32(kblk * (BK * 2)))
        wid_u = rocdl.readfirstlane(T.i32, _as_i32(wid))
        m_base = fx.Int32(wid_u) * (WMS * 16)
        frag_row = lane % 16
        frag_k = lane // 16 * VEC

        # The main loop's loads are inline-asm LDS DMAs with counted waits (band-stream's scheme): the backend's
        # async LDS DMA waits do not order against other loads, and compiler-visible VGPR loads beside the DMA
        # got waits that drained the B ring every block (ISA, 12-09).
        def vm_wait(n):
            llvm.InlineAsmOp(None, [], f"s_waitcnt vmcnt({n})", "", has_side_effects=True)
            rocdl.sched_barrier(0)

        # ---------------------------------------------------------- A: each wave's rows, its own LDS ring
        A_W = WMS * 16 * BK  # one wave's A block in LDS (elements)
        a_base_i64 = lds_i64 + fx.Int64((STAGES * B_STAGE) * 2)
        a_dvoff = []  # this lane's source byte offset per DMA of the wave's rows (block 0 of the chunk)
        for q in range_constexpr(A_LOADS):
            r = q * A_ROWS_PER_DMA + lane // (BK // VEC)
            col = _swizzle_xor16(r, lane % (BK // VEC) * DMA_BYTES, fx.Int32(K_BLOCKS16))
            row = m_base + r
            off = (row * k + k_begin) * 2 + col
            a_dvoff.append(_as_i32((row < Mr).select(off, fx.Int32(0x7FFFFFF0))))  # rows >= M read zero

        def dma_a(kblk):
            """This wave's rows of A block kblk into its LDS ring slot (no barrier: wave-private)."""
            # wave-uniform (readfirstlane'd wave id): the LDS DMA base goes to m0
            slot = fx.Int64((fx.Int32(kblk) % (D + 1) * m_waves + fx.Int32(wid_u)) * (A_W * 2))
            ptr = _lds_ptr3(a_base_i64, slot)
            soff = kbyte(kblk)
            for q in range_constexpr(A_LOADS):
                llvm.InlineAsmOp(None, [ptr, fx.arith.unwrap(a_dvoff[q]), a_rsrc, soff],
                                 "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen sc0 lds",
                                 "s,v,s,s", has_side_effects=True)
                if const_expr(q + 1 < A_LOADS):
                    ptr = _gep(ptr, WARP * DMA_BYTES)

        def a_lds_frag(kblk, i, kk):
            row = i * 16 + frag_row
            col = _swizzle_xor16(row, (kk * 32 + frag_k) * 2, fx.Int32(K_BLOCKS16))
            off = (fx.Int64(fx.Index(kblk) % (D + 1) * m_waves + fx.Index(wid)) * A_W + fx.Int64(row) * BK
                   + fx.Int64(col // 2) + STAGES * B_STAGE)
            return fx.ptr_load(lds + off, result_type=bf16x8)

        # ---------------------------------------------------------- B: LDS DMA ring
        if const_expr(wspec):  # the loader wave issues the whole stage: its lanes, no wave offset
            warp_off = fx.Int64(0)
            b_tid, b_threads = lane, WARP
        else:
            warp_off = rocdl.readfirstlane(T.i64, arith.index_cast(
                T.i64, fx.Index(wid) * arith.constant(WARP * DMA_BYTES, index=True)))
            b_tid, b_threads = tid, THREADS
        b_voff = []
        for ii in range_constexpr(B_LOADS):
            gt = b_threads * ii + b_tid
            r = fx.Int32(gt // (BK // VEC))
            col = _swizzle_xor16(r, fx.Int32(gt % (BK // VEC) * DMA_BYTES), fx.Int32(K_BLOCKS16))
            off = (row0 + r) * (k * 2) + k_begin * 2 + col
            b_voff.append(_as_i32((r < nrows).select(off, fx.Int32(0x7FFFFFF0))))  # rows past the band read zero

        def dma_b(kblk, stage):
            st_off = arith.index_cast(T.i64, fx.Index(stage) * (B_STAGE * 2))
            ptr = _lds_ptr3(lds_i64, fx.Int64(st_off))
            if const_expr(not wspec):
                ptr = _gep(ptr, warp_off)
            soff = kbyte(kblk)
            for ii in range_constexpr(B_LOADS):
                llvm.InlineAsmOp(None, [ptr, fx.arith.unwrap(b_voff[ii]), b_rsrc, soff],
                                 "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen sc0 nt lds",
                                 "s,v,s,s", has_side_effects=True)
                if const_expr(ii + 1 < B_LOADS):
                    ptr = _gep(ptr, b_threads * DMA_BYTES)

        def load_b_frag(stage, n_step, kk):
            row = n_step * 16 + frag_row
            col = _swizzle_xor16(fx.Int32(row), fx.Int32((kk * 32 + frag_k) * 2), fx.Int32(K_BLOCKS16))
            off = fx.Int64(stage) * B_STAGE + fx.Int64(row) * BK + fx.Int64(col // 2)
            return fx.ptr_load(lds + off, result_type=bf16x8)

        def mfma(a, b, c):
            return rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [b, a, c, 0, 0, 0])

        def compute(stage, ablk, c, issue_a, issue_b):
            """MFMAs of BK block ablk from B ring stage `stage` and the wave's A slot. The A DMA a_dist blocks
            ahead goes out first, then the B DMA (ws_schedule's issue order)."""
            s = fx.Index(stage)
            rocdl.sched_barrier(0)
            if const_expr(issue_a is not None):
                issue_a()
            if const_expr(issue_b is not None):
                issue_b()
            rocdl.sched_barrier(0)
            c = list(c)
            bf = [load_b_frag(s, jj, 0) for jj in range_constexpr(BNS)]
            af = None
            if const_expr(apf):  # this step's A before the next step's B and A: the first MFMA waits for less
                af = [a_lds_frag(ablk, i, 0) for i in range_constexpr(WMS)]
                rocdl.sched_barrier(0)
            for kk in range_constexpr(BK // 32):
                nxt, anxt = None, None
                if const_expr(kk + 1 < BK // 32):
                    nxt = [load_b_frag(s, jj, kk + 1) for jj in range_constexpr(BNS)]
                    if const_expr(apf):
                        anxt = [a_lds_frag(ablk, i, kk + 1) for i in range_constexpr(WMS)]
                rocdl.sched_barrier(0)
                for i in range_constexpr(WMS):
                    a_i = af[i] if apf else a_lds_frag(ablk, i, kk)
                    for jj in range_constexpr(BNS):
                        c[i * BNS + jj] = mfma(a_i, bf[jj], c[i * BNS + jj])
                rocdl.sched_barrier(0)
                bf, af = nxt, anxt
            return c

        # ---------------------------------------------------------- pipeline (ws_schedule)
        is_loader = fx.Int32(wid_u) == NC  # wspec: the B loader wave (uniform a wave)

        def block_load(it, stage):
            """wspec loader wave: B DMA STAGES - 1 blocks ahead, then wait until block it + 1 landed."""
            _, b, (_, wb) = SCHED[it] if isinstance(it, int) else SCHED[L0]
            rocdl.s_barrier()  # every wave is done with the stage block it-1 used
            if const_expr(b is not None):
                rocdl.sched_barrier(0)
                dma_b(it + STAGES - 1, (stage + STAGES - 1) % STAGES)
            vm_wait(wb)

        def block(it, stage, c):
            if const_expr(wspec):  # a compute wave: A a_dist blocks ahead; the loader waited for B
                a, _, (wa, _) = SCHED[it] if isinstance(it, int) else SCHED[L0]
                rocdl.s_barrier()  # block `it` is in LDS; the stage block it-1 used is free
                c = compute(stage, it, c, (lambda: dma_a(it + D)) if a is not None else None, None)
                vm_wait(wa)
                return c
            a, b, wait = SCHED[it] if isinstance(it, int) else SCHED[L0]
            issue_a = (lambda: dma_a(it + D)) if a is not None else None
            issue_b = None
            if b is not None:
                wstage = (stage + STAGES - 1) % STAGES
                issue_b = lambda: dma_b(it + STAGES - 1, wstage)  # noqa: E731
            rocdl.s_barrier()  # block `it` is in LDS in every wave; the stage block it-1 used is free
            c = compute(stage, it, c, issue_a, issue_b)
            vm_wait(wait)
            return c

        def k_loop(c):
            """Blocks [0, L0) and [L1, KL) unrolled, [L0, L1) an scf.for; c None for the loader wave."""
            step = block_load if c is None else block
            for it in range_constexpr(L0):
                c = step(it, it % STAGES) if c is None else step(it, it % STAGES, c)
            if const_expr(L1 > L0):
                init = [arith.constant(L0 % STAGES, index=True)] + (c or [])
                for it, st in range(L0, L1, 1, init=init):
                    stage = fx.Index(st[0])
                    cc = None if c is None else block(it, stage, st[1:])
                    if const_expr(c is None):
                        block_load(it, stage)
                    res = yield [(stage + 1) % STAGES] + (cc or [])
                if const_expr(c is not None):
                    c = list(res[1:])
            for it in range_constexpr(L1, KL):
                c = step(it, it % STAGES) if c is None else step(it, it % STAGES, c)
            return c

        c = [acc0] * (WMS * BNS)
        if const_expr(wspec):
            # separate loops for the loader and the compute waves (the same blocks, one barrier each): with the
            # role branch inside the loop the compiler copied every accumulator each block (ISA, 12-09)
            if is_loader:
                for s in range_constexpr(min(STAGES - 1, KL)):
                    dma_b(s, s)
                vm_wait(FIRST_B)
                k_loop(None)
            else:
                for x in range_constexpr(min(D, KL)):
                    dma_a(x)
                vm_wait(FIRST_A)
                c = k_loop(c)
        else:
            for s in range_constexpr(min(STAGES - 1, KL)):
                dma_b(s, s)
            for x in range_constexpr(min(D, KL)):
                dma_a(x)
            vm_wait(FIRST_WAIT)
            c = k_loop(c)

        # ---------------------------------------------------------- epilogue
        # lane holds C[m = m_base + i*16 + lane%16][n = row0 + jj*16 + lane//16*4 + (0..3)]
        c_m = m_base + frag_row
        c_n = lane // 16 * 4

        def out_off(i, jj):
            mm = c_m + i * 16
            nn = jj * 16 + c_n
            ok = (mm < Mr) & (nn < nrows)
            return ok.select(mm * n + row0 + nn, fx.Int32(0x3FFFFFF0 // 4))

        def frag_off(j, i, jj):  # element offset of this lane's 4 floats of fragment (wave, i, jj), chunk j
            f = (fx.Int32(wid_u) * WMS + i) * BNS + jj
            return ((band + j * NB) * FR + f) * 256 + lane * 4

        if const_expr(S == 1):
            for i in range_constexpr(WMS):
                for jj in range_constexpr(BNS):
                    _bstore(Vector(c[i * BNS + jj]).to(fx.BFloat16), c_rsrc, out_off(i, jj), 0)
        else:
            ws_rsrc = _rsrc(WS, S * NB * FR * 1024)
            G = WMS * BNS  # fragments a compute wave

            def store_partial(aux):
                for i in range_constexpr(WMS):
                    for jj in range_constexpr(BNS):
                        off = frag_off(ks, i, jj)
                        if const_expr(own):  # this chunk sums fragment g itself: an out-of-range store is dropped
                            off = (ks == (i * BNS + jj) % S).select(fx.Int32(0x3FFFFFF0 // 4), off)
                        _bstore(c[i * BNS + jj], ws_rsrc, off, aux)

            def store_all(aux):
                if const_expr(wspec):
                    if fx.Int32(wid_u) < NC:  # the loader wave has no tile
                        store_partial(aux)
                else:
                    store_partial(aux)

            store_all(1 if WB else AUX_SYS)
            if const_expr(LOCAL and not sync):
                xs_rsrc = _rsrc(WS + S * NB * FR * 256, S * NB * 8)  # after the partials (the launcher's padding)
                if tid == 0:
                    _bstore(fx.Vector.from_elements([my_xcc, my_xcc], fx.Int32), xs_rsrc, (band * S + ks) * 2, AUX_SYS)
            rocdl.s_waitcnt(vmcnt=0)
            rocdl.s_barrier()
            if const_expr(sync):
                # publish (XCC, launch) once the partial is out; wait for the band's S slots of this launch
                ncolo = fx.Int32(0)
                if tid == 0:
                    fx.generic_store(_global_sync_ptr(WS + S * NB * FR * 256, band * S + ks, fx.Int64),
                                     fx.Int64(my_xcc) * (1 << 32) + launch_tag, memory_order=fx.AtomicOrdering.Monotonic,
                                     syncscope="agent")
                    # all S slots in one round trip; a slot not yet of this launch is re-read until it is (atomic
                    # loads: re-read every turn). The S one-by-one spins cost S serial round trips (ISA, 12-09).
                    xs = [fx.generic_load(_global_sync_ptr(WS + S * NB * FR * 256, band * S + j, fx.Int64),
                                          memory_order=fx.AtomicOrdering.Monotonic, syncscope="agent")
                          for j in range_constexpr(S)]
                    for j in range_constexpr(S):
                        xv = xs[j]
                        while xv % (1 << 32) != launch_tag:
                            xv = fx.generic_load(_global_sync_ptr(WS + S * NB * FR * 256, band * S + j, fx.Int64),
                                                 memory_order=fx.AtomicOrdering.Monotonic, syncscope="agent")
                        ncolo = ncolo + (fx.Int32(xv // (1 << 32)) == my_xcc).select(fx.Int32(1), fx.Int32(0))
                    fx.ptr_store(fx.Vector.from_elements([fx.Float32(ncolo).to(fx.BFloat16)] * 2, fx.BFloat16), lds)
                rocdl.s_waitcnt(lgkmcnt=0)  # gfx950 s_barrier does not wait for the LDS write (back-off barrier)
                rocdl.s_barrier()
                n_colo = Vector(fx.ptr_load(lds, result_type=fx.Vector.make_type(2, fx.BFloat16)))[0]
            else:
                if tid == 0:  # the band's S partials are out once its semaphore has advanced by S this launch
                    tk = fx.atomic_add(_global_sync_ptr(SEM, band, fx.Int64), fx.Int64(1), syncscope="agent")
                    target = tk - tk % S + S
                    cur = tk + 1
                    while cur < target:  # spin, as the FT split-K protocol does: all S chunks are resident
                        cur = fx.generic_load(_global_sync_ptr(SEM, band, fx.Int64),
                                              memory_order=fx.AtomicOrdering.Monotonic, syncscope="agent")
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
            US = (FR * WARP + S - 1) // S  # this chunk sums fragment lanes [ks * US, (ks + 1) * US)
            u_hi = (ks * US + US < FR * WARP).select(ks * US + US, fx.Int32(FR * WARP))

            def reduce_lanes(aux):
                # every load first, then the sums and stores: one memory latency, not one per lane group
                # (the stores to C may alias the loads for the compiler, which then serialised them; dg-sweep 12-09)
                QN = (US + THREADS - 1) // THREADS
                lanes, vals = [], []
                for q in range_constexpr(QN):
                    u = ks * US + q * THREADS + fx.Int32(tid)
                    f, ul = u // WARP, u % WARP
                    lanes.append((u, f, ul))
                    for j in range_constexpr(S):
                        off = (u < u_hi).select((((j * NB + band) * FR + f) * 256 + ul * 4) * 4, fx.Int32(0x7FFFFFF0))
                        vals.append(rocdl_d.RawPtrBufferLoadOp(T.vec(4, T.f32), ws_rsrc, fx.arith.unwrap(off),
                                                               fx.arith.unwrap(fx.Int32(0)), aux=ir.IntegerAttr.get(T.i32, aux)).result)
                rocdl.sched_barrier(0)
                for q in range_constexpr(QN):
                    u, f, ul = lanes[q]
                    mm = f // (WMS * BNS) * (WMS * 16) + f // BNS % WMS * 16 + ul % 16
                    nn = f % BNS * 16 + ul // 16 * 4
                    ok = (u < u_hi) & (mm < Mr) & (nn < nrows)
                    fsum = vals[q * S]
                    for j in range_constexpr(1, S):  # chunk order: deterministic
                        fsum = std_arith.AddFOp(fsum, vals[q * S + j]).result
                    _bstore(Vector(fsum).to(fx.BFloat16), c_rsrc, ok.select(mm * n + row0 + nn, fx.Int32(0x3FFFFFF0 // 4)), 0)

            def reduce_own(aux):
                # fragments g = ks + r * S of this wave: the other chunks' partials (chunk ks's own load is out of
                # range and reads nothing; its registers stand in), summed in chunk order as reduce_lanes does
                R = (G + S - 1) // S
                vals, mine = [], []
                for r in range_constexpr(R):
                    g = ks + r * S
                    for j in range_constexpr(S):
                        f = ((band + j * NB) * FR + fx.Int32(wid_u) * G + g) * 256 + lane * 4
                        off = ((g < G) & (ks != j)).select(f * 4, fx.Int32(0x7FFFFFF0))
                        vals.append(rocdl_d.RawPtrBufferLoadOp(T.vec(4, T.f32), ws_rsrc, fx.arith.unwrap(off),
                                                               fx.arith.unwrap(fx.Int32(0)), aux=ir.IntegerAttr.get(T.i32, aux)).result)
                    v = c[r * S]
                    for t in range_constexpr(1, S):
                        if const_expr(r * S + t < G):
                            v = std_arith.SelectOp(fx.arith.unwrap(ks == t), c[r * S + t], v).result
                    mine.append(v)
                rocdl.sched_barrier(0)
                for r in range_constexpr(R):
                    g = ks + r * S
                    fsum = None
                    for j in range_constexpr(S):
                        v = std_arith.SelectOp(fx.arith.unwrap(ks == j), mine[r], vals[r * S + j]).result
                        fsum = v if j == 0 else std_arith.AddFOp(fsum, v).result
                    off = (g < G).select(out_off(g // BNS, g % BNS), fx.Int32(0x3FFFFFF0 // 4))
                    _bstore(Vector(fsum).to(fx.BFloat16), c_rsrc, off, 0)

            def reduce(aux):
                if const_expr(not own):
                    reduce_lanes(aux)
                elif const_expr(wspec):
                    if fx.Int32(wid_u) < NC:  # the loader wave has no fragments
                        reduce_own(aux)
                else:
                    reduce_own(aux)

            if const_expr(LOCAL and sync):
                if n_colo > fx.BFloat16(S - 0.5):  # every writer on this XCC: its partial is in this L2
                    reduce(1)
                else:
                    if const_expr(WB):  # write-back partials are only in their writers' L2s: write them through
                        store_all(AUX_SYS)
                        rocdl.s_waitcnt(vmcnt=0)
                        rocdl.s_barrier()
                        if tid == 0:  # second (XCC, launch) slots, after the first S * NB
                            fx.generic_store(_global_sync_ptr(WS + S * NB * FR * 256, S * NB + band * S + ks, fx.Int64),
                                             fx.Int64(my_xcc) * (1 << 32) + launch_tag,
                                             memory_order=fx.AtomicOrdering.Monotonic, syncscope="agent")
                            xs2 = [fx.generic_load(_global_sync_ptr(WS + S * NB * FR * 256, S * NB + band * S + j,
                                                                    fx.Int64),
                                                   memory_order=fx.AtomicOrdering.Monotonic, syncscope="agent")
                                   for j in range_constexpr(S)]
                            for j in range_constexpr(S):
                                xw = xs2[j]
                                while xw % (1 << 32) != launch_tag:
                                    xw = fx.generic_load(_global_sync_ptr(WS + S * NB * FR * 256, S * NB + band * S + j,
                                                                          fx.Int64),
                                                         memory_order=fx.AtomicOrdering.Monotonic, syncscope="agent")
                        rocdl.sched_barrier(0)
                        rocdl.s_barrier()
                    reduce(AUX_SYS)
            elif const_expr(LOCAL):
                n_here = fx.Int32(0)
                for j in range_constexpr(S):
                    xv = rocdl_d.RawPtrBufferLoadOp(T.i32, xs_rsrc, fx.arith.unwrap(fx.Int32((band * S + j) * 8)),
                                                    fx.arith.unwrap(fx.Int32(0)), aux=ir.IntegerAttr.get(T.i32, AUX_SYS)).result
                    n_here = n_here + (fx.Int32(xv) == my_xcc).select(fx.Int32(1), fx.Int32(0))
                n_u = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(n_here)))
                if n_u == S:  # every writer on this XCC: its write-through left the lines in this L2
                    reduce(1)
                else:
                    reduce(AUX_SYS)
            else:
                reduce(AUX_SYS)

    @flyc.jit
    def launch(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, WS: fx.Pointer, SEM: fx.Pointer, M: fx.Int32,
               stream: fx.Stream):
        gemm_ws(C, A, B, WS, SEM, M).launch(grid=(NB * S, 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": 10,
        }
    }
    return launch
