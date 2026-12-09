# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""BF16 weight-stream split-K GEMM for decode widths (M <= 256) on gfx950.

C[M, N] = A[M, K] @ B[N, K]^T. Every workgroup owns one N band (a run of
16-column blocks, the bands split N as evenly as possible) and one of S equal
K chunks, so each weight byte is read once and the grid is one wave of
workgroups. All M rows stay in the workgroup: wave w owns rows
[w * WMS * 16, (w + 1) * WMS * 16) and loads them straight into VGPRs (A is
private to its wave, so it needs no LDS), one BK block ahead. B streams
through an LDS ring with async LDS DMA (non-temporal), STAGES - 1 blocks ahead.

S > 1: every K chunk writes its fp32 partial tile to a workspace, takes a
ticket on its band's monotonic semaphore, and the last of the S arrivals sums
the S partials in chunk order (deterministic) and rounds once to BF16: one
rounding, the same as an unsplit GEMM.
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
BK = 128  # K elements a pipeline block
DMA_BYTES = 16
VEC = 8  # bf16 a 16-byte vector
# buffer cache policy bits (gfx940+): sc0 = 1, nt = 2, sc1 = 16
AUX_A = 1  # sc0: A is read once by its wave
AUX_B = 3  # sc0 nt: B is streamed once


def _cpol(bits):
    """Cache-policy modifiers of an inline-asm buffer op (gfx940+ bits: sc0 1, nt 2, sc1 16)."""
    return "".join(f" {name}" for bit, name in ((1, "sc0"), (16, "sc1"), (2, "nt")) if bits & bit)
AUX_SYS = 17  # sc0 sc1: partials cross XCDs (the split-K protocol's stores)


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


@functools.lru_cache(maxsize=256)
def build_ws(m, n, k, split_k, m_waves, stages, bands=0, c_aux=0, xmap=1, dbg=0, red=0, a_aux=AUX_A, b_aux=AUX_B,
             plt=0, a_lds=0, bk=BK, a_dist=1, kst=0, local=0):
    """m: the 16-row bucket (a multiple of 16); the launch passes the actual M <= m as an argument.
    dbg (timing probes, wrong results): bit 1 no epilogue, 2 no MFMA, 4 no A loads, 8 no B DMA,
    16 (with 1) the XCC id of each workgroup as int32 at WS[pid] instead of the sum.
    kst: the workgroups that share a K chunk start their K loop kst blocks apart (wrapping), so they do not all
    read the same A lines at once; each output keeps one fixed (rotated) summation order.
    local (with plt 1, red 1): all S chunks of a band go to workgroups pid % 8 apart by 8 (one XCD when the
    dispatcher keeps xcc = pid % 8); every chunk publishes its XCC id with its (write-through) partial, and a
    chunk whose band's S writers all ran on its own XCC reads the partials from L2, otherwise from memory."""
    assert m % 16 == 0, "build_ws takes the 16-row bucket"
    g = ws_geometry(m, n, k, split_k, m_waves, bands or None, bk)
    BK = bk  # noqa: N806 (the build's K block)
    S, KL, WMS, NBLK, NB, BNS = split_k, g["kl"], g["wms"], g["nblk"], g["bands"], g["bn_steps"]
    STAGES = max(2, min(stages, KL + 1))
    # A one block ahead in VGPRs: two ahead would leave A loads in flight across the loop back edge, where the
    # compiler copies loop-carried registers it believes loaded (ws_isa_check flags it, 12-09). In LDS (a_lds)
    # nothing is loop-carried, so A may run a_dist blocks ahead (B(x) must still go out before A(x)).
    D = max(1, min(a_dist, STAGES - 2)) if a_lds and STAGES >= 3 else 1
    THREADS = m_waves * WARP
    BN = BNS * 16
    ROWS_PER_LOAD = THREADS // (BK // VEC)  # BK / 8 threads cover a row
    B_LOADS = (BN + ROWS_PER_LOAD - 1) // ROWS_PER_LOAD
    B_ROWS = B_LOADS * ROWS_PER_LOAD  # staged rows (rows past the band read zero)
    B_STAGE = B_ROWS * BK
    A_RING = (D + 1) * m_waves * WMS * 16 * BK if a_lds else 0  # a_lds: each wave's rows, D + 1 blocks
    LDS_ELEMS = STAGES * B_STAGE + A_RING  # the last-arrival flag reuses the B ring after the loop
    assert LDS_ELEMS * 2 <= 160 * 1024, "B ring does not fit LDS"
    FR = m_waves * WMS * BNS  # 16x16 fragments a workgroup
    LOCAL = bool(local) and S > 1 and NB % 8 == 0 and plt == 1 and red == 1
    LOCAL2 = LOCAL and local == 2  # also keep the partials in L2 (write-back) when the band is co-located
    XCD_MAP = bool(xmap) and not LOCAL and (NB * S) % 8 == 0 and 8 % S == 0
    K_BLOCKS16 = BK * 2 // 16
    A_ROWS_PER_DMA = WARP // (BK // VEC)  # a_lds: rows one wave's 1 KB DMA covers
    A_LOADS = WMS * 16 // A_ROWS_PER_DMA if a_lds else WMS * (BK // 32)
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
        if const_expr(LOCAL):
            my_xcc = fx.Int32(llvm.InlineAsmOp(T.i32, [], "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID)", "=s",
                                               has_side_effects=True).result)
        if const_expr(LOCAL2):
            # start ticket (SEM[256 + band], + S a launch): this launch's epoch, published with the XCC id so
            # every chunk can tell, before it writes its partial, whether the whole band shares its L2
            epoch = fx.Int64(0)
            if tid == 0:
                tk0 = fx.atomic_add(_global_sync_ptr(SEM, band + 256, fx.Int64), fx.Int64(1), syncscope="agent")
                epoch = tk0 // S + 1
                fx.generic_store(_global_sync_ptr(WS + S * NB * FR * 256, band * S + ks, fx.Int64),
                                 fx.Int64(my_xcc) * (1 << 32) + epoch, memory_order=fx.AtomicOrdering.Monotonic,
                                 syncscope="agent")
        if const_expr(kst):
            rot = ((pid // (8 * S) if LOCAL else pid // 8 if XCD_MAP else pid // S) * kst) % KL

        def kbyte(kblk):  # byte offset of (logical) block kblk inside the chunk: the stagger rotates it
            if const_expr(kst):
                return fx.arith.unwrap(fx.Int32((fx.Int32(kblk) + rot) % KL * (BK * 2)))
            return fx.arith.unwrap(fx.Int32(kblk * (BK * 2)))
        wid_u = rocdl.readfirstlane(T.i32, _as_i32(wid))
        m_base = fx.Int32(wid_u) * (WMS * 16)
        frag_row = lane % 16
        frag_k = lane // 16 * VEC

        # The main loop's loads are inline asm with counted waits (band-stream's scheme): vmcnt counts the
        # A loads and the B DMA in issue order, and the backend's own waits for compiler-visible A loads
        # do not count async LDS DMAs, so they would drain the B ring every block (ISA, 12-09).
        def vm_wait(n):
            llvm.InlineAsmOp(None, [], f"s_waitcnt vmcnt({n})", "", has_side_effects=True)
            rocdl.sched_barrier(0)

        # ---------------------------------------------------------- A: global -> VGPR, own rows
        a_voff = []  # per (m step, k32 step): byte offset of this lane's 16 bytes, K block 0 of the chunk
        for i in range_constexpr(WMS):
            row = m_base + i * 16 + frag_row
            for j in range_constexpr(BK // 32):
                off = (row * k + k_begin + j * 32 + frag_k) * 2
                a_voff.append(_as_i32((row < Mr).select(off, fx.Int32(0x7FFFFFF0))))  # rows >= M read zero

        A_W = WMS * 16 * BK  # a_lds: one wave's A block in LDS (elements)
        a_base_i64 = lds_i64 + fx.Int64((STAGES * B_STAGE) * 2)
        a_dvoff = []  # a_lds: this lane's source byte offset per DMA of the wave's rows (block 0 of the chunk)
        if const_expr(a_lds):
            for q in range_constexpr(A_LOADS):
                r = q * A_ROWS_PER_DMA + lane // (BK // VEC)
                col = _swizzle_xor16(r, lane % (BK // VEC) * DMA_BYTES, fx.Int32(K_BLOCKS16))
                row = m_base + r
                off = (row * k + k_begin) * 2 + col
                a_dvoff.append(_as_i32((row < Mr).select(off, fx.Int32(0x7FFFFFF0))))

        def dma_a(kblk):
            """a_lds: this wave's rows of A block kblk into its LDS ring slot (no barrier: wave-private)."""
            # wave-uniform (readfirstlane'd wave id): the LDS DMA base goes to m0
            slot = fx.Int64((fx.Int32(kblk) % (D + 1) * m_waves + fx.Int32(wid_u)) * (A_W * 2))
            ptr = _lds_ptr3(a_base_i64, slot)
            soff = kbyte(kblk)
            for q in range_constexpr(A_LOADS):
                llvm.InlineAsmOp(None, [ptr, fx.arith.unwrap(a_dvoff[q]), a_rsrc, soff],
                                 "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen" + _cpol(a_aux) + " lds",
                                 "s,v,s,s", has_side_effects=True)
                if const_expr(q + 1 < A_LOADS):
                    ptr = _gep(ptr, WARP * DMA_BYTES)

        def a_lds_frag(kblk, i, kk):
            row = i * 16 + frag_row
            col = _swizzle_xor16(row, (kk * 32 + frag_k) * 2, fx.Int32(K_BLOCKS16))
            off = (fx.Int64(fx.Index(kblk) % (D + 1) * m_waves + fx.Index(wid)) * A_W + fx.Int64(row) * BK
                   + fx.Int64(col // 2) + STAGES * B_STAGE)
            return fx.ptr_load(lds + off, result_type=bf16x8)

        def load_a(kblk):
            """A fragments of BK block kblk: [m step][k32 step] -> bf16x8 (a_lds: the DMA, no values)."""
            if const_expr(a_lds):
                dma_a(kblk)
                return None
            if const_expr(dbg & 4):  # dbg bit 4: no A loads (zeros)
                z = arith.constant_vector(0.0, T.vec(VEC, T.bf16))
                return [[z] * (BK // 32) for _ in range(WMS)]
            soff = kbyte(kblk)
            out = []
            for i in range_constexpr(WMS):
                r = []
                for j in range_constexpr(BK // 32):
                    v = llvm.InlineAsmOp(T.vec(4, T.i32), [fx.arith.unwrap(a_voff[i * (BK // 32) + j]), a_rsrc, soff],
                                         "buffer_load_dwordx4 $0, $1, $2, $3 offen" + _cpol(a_aux), "=v,v,s,s",
                                         has_side_effects=True).result
                    r.append(llvm.BitcastOp(T.vec(VEC, T.bf16), v).result)
                out.append(r)
            return out

        # ---------------------------------------------------------- B: LDS DMA ring
        warp_off = rocdl.readfirstlane(T.i64, arith.index_cast(
            T.i64, fx.Index(wid) * arith.constant(WARP * DMA_BYTES, index=True)))
        b_voff = []
        for ii in range_constexpr(B_LOADS):
            gt = THREADS * ii + tid
            r = fx.Int32(gt // (BK // VEC))
            col = _swizzle_xor16(r, fx.Int32(gt % (BK // VEC) * DMA_BYTES), fx.Int32(K_BLOCKS16))
            off = (row0 + r) * (k * 2) + k_begin * 2 + col
            b_voff.append(_as_i32((r < nrows).select(off, fx.Int32(0x7FFFFFF0))))  # rows past the band read zero

        def dma_b(kblk, stage):
            if const_expr(dbg & 8):  # dbg bit 8: no B DMA
                return
            st_off = arith.index_cast(T.i64, fx.Index(stage) * (B_STAGE * 2))
            ptr = _gep(_lds_ptr3(lds_i64, fx.Int64(st_off)), warp_off)
            soff = kbyte(kblk)
            for ii in range_constexpr(B_LOADS):
                llvm.InlineAsmOp(None, [ptr, fx.arith.unwrap(b_voff[ii]), b_rsrc, soff],
                                 "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen" + _cpol(b_aux) + " lds",
                                 "s,v,s,s", has_side_effects=True)
                if const_expr(ii + 1 < B_LOADS):
                    ptr = _gep(ptr, THREADS * DMA_BYTES)

        def load_b_frag(stage, n_step, kk):
            row = n_step * 16 + frag_row
            col = _swizzle_xor16(fx.Int32(row), fx.Int32((kk * 32 + frag_k) * 2), fx.Int32(K_BLOCKS16))
            off = fx.Int64(stage) * B_STAGE + fx.Int64(row) * BK + fx.Int64(col // 2)
            return fx.ptr_load(lds + off, result_type=bf16x8)

        def mfma(a, b, c):
            return rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [b, a, c, 0, 0, 0])

        def compute(stage, a_cur, c, issue_a, issue_b, ablk=None):
            """MFMAs of one BK block from LDS stage `stage` and A registers a_cur. The next block's A loads
            go out first, then the B DMA: waiting for those A loads next block leaves this DMA in flight."""
            s = fx.Index(stage)
            rocdl.sched_barrier(0)
            a_next = issue_a() if issue_a is not None else None
            if const_expr(issue_b is not None):
                issue_b()
            rocdl.sched_barrier(0)
            c = list(c)
            bf = [load_b_frag(s, jj, 0) for jj in range_constexpr(BNS)]
            for kk in range_constexpr(BK // 32):
                nxt = None
                if const_expr(kk + 1 < BK // 32):
                    nxt = [load_b_frag(s, jj, kk + 1) for jj in range_constexpr(BNS)]
                rocdl.sched_barrier(0)
                for i in range_constexpr(0 if dbg & 2 else WMS):  # dbg bit 2: no MFMA (data movement alone)
                    af = a_cur[i][kk] if not a_lds else a_lds_frag(ablk, i, kk)
                    for jj in range_constexpr(BNS):
                        c[i * BNS + jj] = mfma(af, bf[jj], c[i * BNS + jj])
                rocdl.sched_barrier(0)
                bf = nxt
            return c, a_next

        def flat(a):
            return [v for r in a for v in r]

        def unflat(v):
            return [list(v[i * (BK // 32):(i + 1) * (BK // 32)]) for i in range_constexpr(WMS)]

        # ---------------------------------------------------------- pipeline (ws_schedule)
        def block(it, stage, a_regs, c):
            """One BK block: a_regs = [A(it), .., A(it + D - 1)]; returns (c, [A(it + 1), .., A(it + D)])."""
            a, b, wait = SCHED[it] if isinstance(it, int) else SCHED[L0]
            issue_a = (lambda: load_a(it + D)) if a is not None else None
            issue_b = None
            if b is not None:
                wstage = (stage + STAGES - 1) % STAGES
                issue_b = lambda: dma_b(it + STAGES - 1, wstage)  # noqa: E731
            rocdl.s_barrier()  # block `it` is in LDS in every wave; the stage block it-1 used is free
            c, a_new = compute(stage, a_regs[0] if a_regs else None, c, issue_a, issue_b, ablk=it)
            vm_wait(wait)
            if const_expr(a_lds):  # A lives in LDS: nothing loop-carried
                return c, []
            return c, a_regs[1:] + ([a_new] if a_new is not None else [])

        for s in range_constexpr(min(STAGES - 1, KL)):
            dma_b(s, s)
        a_regs = [load_a(x) for x in range_constexpr(min(D, KL))]
        if const_expr(a_lds):
            a_regs = []
        vm_wait(FIRST_WAIT)
        c = [acc0] * (WMS * BNS)
        for it in range_constexpr(L0):
            c, a_regs = block(it, it % STAGES, a_regs, c)
        if const_expr(L1 > L0):
            NA = len(a_regs)
            init = [arith.constant(L0 % STAGES, index=True)] + c + [v for a in a_regs for v in flat(a)]
            for it, st in range(L0, L1, 1, init=init):
                stage = fx.Index(st[0])
                c = st[1:1 + WMS * BNS]
                regs = st[1 + WMS * BNS:]
                a_regs = [unflat(regs[q * A_LOADS:(q + 1) * A_LOADS]) for q in range_constexpr(NA)]
                c, a_regs = block(it, stage, a_regs, c)
                res = yield [(stage + 1) % STAGES] + c + [v for a in a_regs for v in flat(a)]
            c = res[1:1 + WMS * BNS]
            regs = res[1 + WMS * BNS:]
            a_regs = [unflat(regs[q * A_LOADS:(q + 1) * A_LOADS]) for q in range_constexpr(NA)]
        for it in range_constexpr(L1, KL):
            c, a_regs = block(it, it % STAGES, a_regs, c)

        # ---------------------------------------------------------- epilogue
        # lane holds C[m = m_base + i*16 + lane%16][n = row0 + jj*16 + lane//16*4 + (0..3)]
        c_m = m_base + frag_row
        c_n = lane // 16 * 4

        def out_off(i, jj, row_stride, elem_base):
            mm = c_m + i * 16
            nn = jj * 16 + c_n
            ok = (mm < Mr) & (nn < nrows)
            return ok.select(elem_base + mm * row_stride + row0 + nn, fx.Int32(0x3FFFFFF0 // 4))

        def frag_off(j, i, jj):  # plt 1: element offset of this lane's 4 floats of fragment (wave, i, jj), chunk j
            f = (fx.Int32(wid_u) * WMS + i) * BNS + jj
            return ((band + j * NB) * FR + f) * 256 + lane * 4

        def store_c(vals):
            for i in range_constexpr(WMS):
                for jj in range_constexpr(BNS):
                    v = Vector(vals[i * BNS + jj]).to(fx.BFloat16)
                    _bstore(v, c_rsrc, out_off(i, jj, n, fx.Int32(0)), c_aux)

        if const_expr(dbg & 1):  # dbg bit 1: main loop alone: one fp32x4 a lane keeps the MFMAs live, no C
            dsum = c[0]
            for q in range_constexpr(1, WMS * BNS):
                dsum = std_arith.AddFOp(dsum, c[q]).result
            if const_expr(dbg & 16):  # where each workgroup ran (the band / chunk map assumes xcc = pid % 8)
                xcc = llvm.InlineAsmOp(T.i32, [], "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID)", "=s",
                                       has_side_effects=True).result
                if tid == 0:
                    v = fx.Vector.from_elements([fx.Int32(xcc) * 1000 + pid % 8, pid], fx.Int32)
                    _bstore(v, _rsrc(WS, 4096), pid * 2, 0)
            else:
                _bstore(dsum, _rsrc(WS, 256 * THREADS * 16), pid * (THREADS * 4) + fx.Int32(tid) * 4, 0)
        elif const_expr(S == 1):
            store_c(c)
        else:
            if const_expr(plt == 0):
                ws_rsrc = _rsrc(WS, Mr * (S * n * 4))
            else:
                ws_rsrc = _rsrc(WS, S * NB * FR * 1024)
            def store_partials(aux):
                for i in range_constexpr(WMS):
                    for jj in range_constexpr(BNS):
                        if const_expr(plt == 0):
                            _bstore(c[i * BNS + jj], ws_rsrc, out_off(i, jj, n, ks * Mr * n), aux)
                        else:
                            _bstore(c[i * BNS + jj], ws_rsrc, frag_off(ks, i, jj), aux)

            if const_expr(LOCAL):
                xs_rsrc = _rsrc(WS + S * NB * FR * 256, S * NB * 8)  # after the partials (the launcher's padding)
            if const_expr(LOCAL2):
                # wait (tid 0) until the band's S chunks have published this epoch; co-located = all on my XCC
                ncolo = fx.Int32(0)
                if tid == 0:
                    for j in range_constexpr(S):
                        xv = fx.Int64(-1)
                        while xv % (1 << 32) != epoch:  # an atomic load: re-read every turn
                            xv = fx.generic_load(_global_sync_ptr(WS + S * NB * FR * 256, band * S + j, fx.Int64),
                                                 memory_order=fx.AtomicOrdering.Monotonic, syncscope="agent")
                        ncolo = ncolo + (fx.Int32(xv // (1 << 32)) == my_xcc).select(fx.Int32(1), fx.Int32(0))
                    fx.ptr_store(fx.Vector.from_elements([(ncolo == S).select(fx.Float32(1.0), fx.Float32(0.0)).to(fx.BFloat16)] * 2,
                                                         fx.BFloat16), lds)
                rocdl.s_waitcnt(lgkmcnt=0)
                rocdl.s_barrier()
                colo = Vector(fx.ptr_load(lds, result_type=fx.Vector.make_type(2, fx.BFloat16)))[0] > fx.BFloat16(0.5)
                if colo:
                    store_partials(0)  # write-back into the XCC's L2: only this XCC reads them
                else:
                    store_partials(AUX_SYS)
            else:
                store_partials(AUX_SYS)
            if const_expr(LOCAL and not LOCAL2):
                if tid == 0:
                    _bstore(fx.Vector.from_elements([my_xcc, my_xcc], fx.Int32), xs_rsrc, (band * S + ks) * 2, AUX_SYS)
            rocdl.s_waitcnt(vmcnt=0)
            rocdl.s_barrier()
            flag = lds  # B ring stage 0: no wave reads the ring after the barrier above
        if const_expr(S > 1 and red == 1 and not dbg & 1 and plt == 1):
            if tid == 0:  # as red 1 below; then 1/S of the band's fragment lanes
                tk = fx.atomic_add(_global_sync_ptr(SEM, band, fx.Int64), fx.Int64(1), syncscope="agent")
                target = tk - tk % S + S
                cur = tk + 1
                while cur < target:
                    cur = fx.generic_load(_global_sync_ptr(SEM, band, fx.Int64),
                                          memory_order=fx.AtomicOrdering.Monotonic, syncscope="agent")
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            US = (FR * WARP + S - 1) // S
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
                    for j in range_constexpr(1, S):
                        fsum = std_arith.AddFOp(fsum, vals[q * S + j]).result
                    _bstore(Vector(fsum).to(fx.BFloat16), c_rsrc, ok.select(mm * n + row0 + nn, fx.Int32(0x3FFFFFF0 // 4)),
                            c_aux)

            if const_expr(LOCAL2):
                if colo:
                    reduce_lanes(1)
                else:
                    reduce_lanes(AUX_SYS)
            elif const_expr(LOCAL):
                n_here = fx.Int32(0)
                for j in range_constexpr(S):
                    xv = rocdl_d.RawPtrBufferLoadOp(T.i32, xs_rsrc, fx.arith.unwrap(fx.Int32((band * S + j) * 8)),
                                                    fx.arith.unwrap(fx.Int32(0)), aux=ir.IntegerAttr.get(T.i32, AUX_SYS)).result
                    n_here = n_here + (fx.Int32(xv) == my_xcc).select(fx.Int32(1), fx.Int32(0))
                n_u = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(n_here)))
                if n_u == S:  # every writer on this XCC: its write-through left the lines in this L2
                    reduce_lanes(1)
                else:
                    reduce_lanes(AUX_SYS)
            else:
                reduce_lanes(AUX_SYS)
        elif const_expr(S > 1 and red == 1 and not dbg & 1):
            # red 1: every K chunk waits for the band's S partials (spin on the monotonic semaphore, as the FT
            # split-K protocol does) and sums its 1/S of the rows: the S-1 tile reads spread over S CUs
            if tid == 0:
                tk = fx.atomic_add(_global_sync_ptr(SEM, band, fx.Int64), fx.Int64(1), syncscope="agent")
                target = tk - tk % S + S
                cur = tk + 1
                while cur < target:
                    cur = fx.generic_load(_global_sync_ptr(SEM, band, fx.Int64),
                                          memory_order=fx.AtomicOrdering.Monotonic, syncscope="agent")
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            RS = (Mr + (S - 1)) // S
            C4 = BN // 4
            r_lo = ks * RS
            for q in range_constexpr(((m + S - 1) // S * C4 + THREADS - 1) // THREADS):
                e = fx.Int32(q * THREADS + tid)
                rr = r_lo + e // C4
                cc = e % C4 * 4
                ok = (e < RS * C4) & (rr < Mr) & (rr < r_lo + RS) & (cc < nrows)
                rsum = None
                for j in range_constexpr(S):
                    off = ok.select((Mr * (j * n) + rr * n + row0 + cc) * 4, fx.Int32(0x3FFFFFF0))
                    rv = rocdl_d.RawPtrBufferLoadOp(T.vec(4, T.f32), ws_rsrc, fx.arith.unwrap(off), fx.arith.unwrap(fx.Int32(0)),
                                                    aux=ir.IntegerAttr.get(T.i32, AUX_SYS)).result
                    rsum = rv if rsum is None else std_arith.AddFOp(rsum, rv).result
                _bstore(Vector(rsum).to(fx.BFloat16), c_rsrc, ok.select(rr * n + row0 + cc, fx.Int32(0x3FFFFFF0 // 4)), c_aux)
        elif const_expr(S > 1 and not dbg & 1):
            if tid == 0:
                ticket = fx.atomic_add(_global_sync_ptr(SEM, band, fx.Int64), fx.Int64(1), syncscope="agent")
                last = (ticket % S == S - 1).select(fx.Float32(1.0), fx.Float32(0.0))
                fx.ptr_store(fx.Vector.from_elements([last.to(fx.BFloat16)] * 2, fx.BFloat16), flag)
            rocdl.s_waitcnt(lgkmcnt=0)  # gfx950 s_barrier does not wait for the LDS write (back-off barrier)
            rocdl.s_barrier()
            is_last = fx.ptr_load(flag, result_type=fx.Vector.make_type(2, fx.BFloat16))
            if Vector(is_last)[0] > fx.BFloat16(0.5):
                out = []
                for i in range_constexpr(WMS):
                    for jj in range_constexpr(BNS):
                        acc = None
                        for j in range_constexpr(S):
                            lo = out_off(i, jj, n, Mr * (j * n)) if plt == 0 else frag_off(j, i, jj)
                            v = rocdl_d.RawPtrBufferLoadOp(
                                T.vec(4, T.f32), ws_rsrc,
                                fx.arith.unwrap(lo * 4),
                                fx.arith.unwrap(fx.Int32(0)), aux=ir.IntegerAttr.get(T.i32, AUX_SYS)).result
                            v = (ks == j).select(c[i * BNS + jj], v)  # own partial from registers
                            acc = v if acc is None else std_arith.AddFOp(acc, v).result
                        out.append(acc)
                store_c(out)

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
