# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Small-M schedule of the fused TP MegaMoE kernel (sm, up to DYN_MAX global tokens).

The dynamic schedule's units are (row chunk x inter piece) GEMM1 -> GEMM2 on one CTA: GEMM2
then reads 1 / P of every w2 row (1 KB strided pieces at P = 6), sums P partial regions per
route, and the unit sizes rarely spread evenly over the CTAs (a hot / shared expert's row
chunks pile up). Here the two GEMMs are split apart, both weight streams contiguous and the
bytes per CTA even:

  G1  the row chunks' inter blocks (I / 128 per chunk; q = blocks // CTAs): from q >= QC on
      q contiguous blocks per CTA and the r remaining ones (the last chunks) one each on
      the last r CTAs, else rounds of C blocks (block u -> CTA u % C). GEMM1 -> the MXFP4
      intermediate exported (xg, by route) -> the chunk's block count bumped (CTRL_SMC,
      banked by the launch epoch parity; every launch zeroes the next one's bank:
      schedule.sm_zero_next). The chunks of the first q * C blocks are "early".
  G2  output column shares of the row chunks (one RS chunk of CW columns each, the full
      inter dim: contiguous w2 rows), in two contiguous runs (chunk order) per CTA: the
      CTAs without an extra block take up to D shares (one block's bytes) of the early
      chunks, then every CTA an even part of the rest. Per chunk of a run: wait for its
      blocks (the w2 prologue already in flight), import its intermediate, one GEMM2 over
      the run's columns -> the route rows (one region: the push sums topk rows only).
      G2D (g2d > 0): the last g2d / 16 of the rest is a pool instead, claimed at run time
      in column groups (one device counter per launch, banked by the epoch parity like
      CTRL_SMC) once a CTA's static runs are done: the CTAs that end G1 / their runs late
      (HBM / XCD variance, ~10 % of the G1 time) take less of it, so the last G2 ends
      sooner. A helper wave claims (guided: remaining / 2 CTAs, at least G2DK groups) one
      claim ahead of the compute waves (LDS C_SMQ*), the device atomic off their path.
      G2C (g2c > 0, launches without split-K): the rest in two column phases -- every row
      chunk's first G2C RS column chunks (phase A), then the others (phase B), each phase
      split evenly over the CTAs (a CTA's two ranges cover about the same row chunks: one
      more import / GEMM2 prologue per chunk). A CTA flags C_SMPA after its phase-A shares;
      its push waves whose items are phase-A columns wake on it (not C_CDONE), so the
      phase-A push / reduce-scatter / second shot run under phase B's GEMM2 and only
      phase B's are left after the last G2 (the G2D pool then comes out of phase B).
"""

from __future__ import annotations

import math
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr

from .common import (
    ACQ,
    AUX_SYS,
    REL,
    V4F,
    bld,
    bst,
    g_add_agent,
    i32,
    lds_ld_i32,
    lds_st,
    lds_st_rel,
    make_trace,
    rsrc,
    spin0,
    spin_lds_ge,
)
from .mega_moe_tp_config import (
    C_DYNP,
    C_NCH,
    C_PLAN,
    C_SMPA,
    C_UL,
    C_UNIT,
    C_UROWS,
    C_USEQ,
    CTRL_SMC,
    CTRL_SMD,
    CTRL_SMF,
    G1C_STRIDE,
    KCS,
    NCHLB_MAX,
    NCTA_MAX,
    NW,
    SM_MT_MAX,
    UL_MAX,
    KernelCtx,
    _nsk2_for,
)

const_expr = fx.const_expr
# split-K partial sums of a block's last piece: PB slots x JG accumulators per step
PB, JG = 4, 4
# G1 layout: contiguous runs from this many blocks per CTA on, else rounds
QC = 3
# LDS ctl slots (unused by the dynamic schedule): the row chunk whose intermediate L_INTER
# holds; this CTA's G2 runs (first share, end share) x 2
C_SMK, C_SM2 = 66, 70
# this CTA's split-K unit was its block's last piece
C_SMLAST = 67
# 1: sm_g2_runs stored this CTA's G2 runs
C_SM2R = 74
# the chunk-table rotation: the plan's chunk j is the table's (j + C_JSH) % chunks (_rot)
C_JSH = 69
# (G2D; the LB schedule's GEMM2 ring slots, unused by small-M) the claim the helper wave
# published last: its first / end group (run 1 units), the claims published, the claims
# the compute waves asked for; the pool's first / end group
C_SMQS, C_SMQT, C_SMQH, C_SMQW = 76, 77, 78, 79
C_SMPB, C_SMPE = 81, 82
# (G2C; LB-only slots too) 1: the column phases run (else the rest as one range); the
# second phase's range; the phases' first-segment offsets (groups) and first segment
C_SMPH, C_SMB0, C_SMB1, C_SMOA, C_SMOB, C_SMGS = 83, 84, 85, 86, 87, 88
# (G2D) the smallest claim (column groups) and the last static GEMM2 call from which on
# (at most this many groups) the first claim is asked for before it, not after
G2DK, G2DW = 2, 4


def build_smallm(kc: KernelCtx) -> dict:
    """The small-M schedule device functions of one instance (added to kc)."""
    GPC, I, KS2, L_CTL, L_DCH = kc.get("GPC I KS2 L_CTL L_DCH")
    (TOPK,) = kc.get("TOPK")
    NCK, cbar, ctrl_at = kc.get("NCK cbar ctrl_at")
    gather_routes_chunk, gemm1, gemm2 = kc.get("gather_routes_chunk gemm1 gemm2")
    lb_import, spin_sys_ge, unit_fields = kc.get("lb_import spin_sys_ge unit_fields")
    xq_export, _xcd_rank = kc.get("xq_export _xcd_rank")
    RAW, raw_flags = kc.get("RAW raw_flags")

    KS1, MT, TMAX, _g1_out, nsk = kc.get("KS1 MT TMAX _g1_out nsk")
    # (the split-K partial slots after xg's export area: SM_PART_BYTES)
    assert MT <= SM_MT_MAX, f"small-M: row tile {MT} > {SM_MT_MAX}"
    (HB,) = kc.get("HB")
    # half blocks after a full round while r <= C / HBF
    HBF = 3
    # split-K pieces (ascending): the K steps of a piece a multiple of the B interleave
    IL1 = nsk * KCS // math.gcd(nsk, KCS)
    SKS = [s for s in (2, 3, 4, 6, 12) if KS1 % s == 0 and (KS1 // s) % IL1 == 0]
    # (a16: no half blocks, the LDS) one round of more than C / 2 blocks: the first C - r
    # blocks in 2 K pieces on the first 2 (C - r) CTAs instead of halves (split-K partials)
    KP = kc.a16 and not HB and 2 in SKS
    # split-K launches: G2 inter pieces per share (kernel_config SMQF)
    (QF,) = kc.get("SMQF")
    # the partial slots after the export area of xg (MegaMoeTPEngine.xg)
    XIB, SIB = kc.get("XIB SIB")
    XG_PART = TMAX * TOPK * (XIB + SIB + 8)

    # a G2 share: GPC groups (of NW * 64 columns), a whole number of GEMM2 iterations
    nsk2 = _nsk2_for(KS2, GPC, nsk)
    assert GPC % (nsk2 * KS2 // math.gcd(nsk2, KS2) // KS2) == 0
    # the early-share cap per CTA without an extra block: G1 block bytes / G2 share bytes
    # (2 * 128 * H vs H / NCK * I weights)
    D = max(1, round(256 * NCK / I))
    # the rest run in single groups (GPC per share)
    RGU = GPC
    # (G2D) sixteenths of the rest claimed at run time (0: all static)
    (G2D,) = kc.get("G2D")
    assert 0 <= G2D < 16
    # (G2C) phase A: the first G2C column chunks of a row chunk (GA run-1 groups), B the rest
    (G2C,) = kc.get("G2C")
    NUR = NCK * RGU  # run-1 groups per segment
    GA = G2C * RGU
    GB = NUR - GA

    # (debug) the phase trace's small-M slots (common.make_trace)
    tr = make_trace()

    def _rot(L, j):
        """the plan's chunk order starts at the last expert's chunks when it has several
        (the shared expert: every token's): its GEMM1 blocks in the first round, all CTAs
        in step, so the reads of one weight block by its row chunks meet in L2"""
        nun = fx.max(lds_ld_i32(L, L_CTL + C_NCH * 4), i32(1))
        return (j + lds_ld_i32(L, L_CTL + C_JSH * 4)) % nun

    def smc(a, j, bank):
        return ctrl_at(a, i32(CTRL_SMC) + (bank * i32(NCHLB_MAX) + j) * i32(G1C_STRIDE))

    def smf(a, b, bank):
        return ctrl_at(a, i32(CTRL_SMF) + (bank * i32(NCTA_MAX) + b) * i32(G1C_STRIDE))

    def smd(a, bank):
        """(G2D) the pool's claim counter (groups claimed) of this launch's bank"""
        return ctrl_at(a, i32(CTRL_SMD) + bank * i32(G1C_STRIDE))

    def _plan_scalars(nun):
        """the G1 layout scalars of this CTA (sm_units / sm_g2_runs)"""
        C = i32(gpu.grid_dim.x)
        x = _xcd_rank(C)
        nb = nun * i32(KS2)
        # split-K: few blocks (hot experts) run in sk K pieces each, one unit per CTA
        # (from 4 pieces on: below, the partial sums cost more than the spread gains)
        sk = i32(1)
        for s_ in SKS:
            sk = ((nb * i32(s_) <= C) & (nb * i32(4) <= C)).select(i32(s_), sk)
        nu = nb * sk
        q = nu // C
        r = nu - q * C
        # half blocks (HB): the last round's r blocks as 2 r 64-column halves (the K
        # halves on the two wave pairs) on the last 2 r CTAs: the round ends after half
        # a block (else these CTAs bound the G1 phase at a whole extra block); after a
        # full round only while at least half the CTAs stay free for the early shares
        hb = fx.Boolean(False)
        if const_expr(HB):
            hb = (
                (sk == i32(1))
                & (r > i32(0))
                & (r * i32(2) <= C)
                & ((q == i32(0)) | ((q < i32(QC)) & (r * i32(HBF) <= C)))
            )
        # partial halves (HB, one round of more than C / 2 blocks): the first
        # C - r blocks as halves on the first 2 (C - r) CTAs, every CTA one unit; the
        # chunks of the halved blocks are done after half a block ("early")
        hp = fx.Boolean(False)
        if const_expr(HB or KP):
            hp = (sk == i32(1)) & (q == i32(0)) & (r * i32(2) > C) & (r < C)
        sh2 = (C - r) * i32(2)
        rr = hp.select(C - sh2, hb.select(r * i32(2), r))
        # G1 layout: q >= QC: q contiguous blocks per CTA (few unit boundaries), the r
        # remaining blocks (the last chunks) one each on the last r CTAs; else rounds
        # (block u -> CTA u % C, the last round on the first r CTAs). Either way the
        # chunks of the first q * C blocks are done after q blocks ("early").
        cont = (q >= i32(QC)) & (sk == i32(1))
        hi = (cont | hb | hp).select(x >= C - rr, x < r)
        n1 = hp.select(i32(1), q + hi.select(i32(1), i32(0)))
        b0 = x * q
        j0 = b0 // i32(KS2)
        nc = (q > i32(0)).select((b0 + q + i32(KS2 - 1)) // i32(KS2) - j0, i32(0))
        n = cont.select(nc + hi.select(i32(1), i32(0)), n1)
        return types.SimpleNamespace(**locals())

    @flyc.jit
    def sm_units(L, tid, a):
        """(after the chunk table, wave 0) this CTA's G1 inter blocks as unit records (chunk
        entry, i0, icnt, chunk), lane k record k (each depends on k only: the records in
        parallel, not one lane's serial loop); its G2 runs come later (sm_g2_runs, off the
        G1 start)
        """
        if tid < i32(64):
            nun = lds_ld_i32(L, L_CTL + C_NCH * 4)
            last = lds_ld_i32(L, L_DCH + fx.max(nun - i32(1), i32(0)) * i32(4))
            ce_l = last.shrui(i32(16)) & i32(0xFF)
            jsh = ((nun > i32(0)) & (ce_l > i32(1))).select(nun - ce_l, i32(0))
            lds_st(L, L_CTL + C_JSH * 4, jsh)
            g = _plan_scalars(nun)
            C, x, sk, q, r, hb, hp = g.C, g.x, g.sk, g.q, g.r, g.hb, g.hp
            sh2, rr, cont, hi, b0, j0, nc, n = (
                g.sh2,
                g.rr,
                g.cont,
                g.hi,
                g.b0,
                g.j0,
                g.nc,
                g.n,
            )
            k = i32(tid)
            if k < fx.min(n, i32(UL_MAX)):
                xtra = k >= nc  # (cont) the remainder block
                u = cont.select(q * C + x - (C - r), x + k * C)
                # (hb) this CTA's half block (its last unit): half p % 2 of block
                # q * C + p // 2
                ph = (hb & hi & (k == n - i32(1))) | (hp & (hi == fx.Boolean(False)))
                p = hp.select(x, x - (C - rr))
                u = ph.select(q * C + p // i32(2), u)
                u = (hp & hi).select((C - r) + (x - sh2), u)
                bu = u // sk
                piece = u - bu * sk
                jr = bu // i32(KS2)
                bk = bu - jr * i32(KS2)
                jc = j0 + k
                lo_b = fx.max(b0, jc * i32(KS2))
                hi_b = fx.min(b0 + q, (jc + i32(1)) * i32(KS2))
                one = (cont == fx.Boolean(False)) | xtra
                j = one.select(jr, jc) + jsh
                j = (j >= nun).select(j - nun, j)  # (_rot)
                ul = L_CTL + (i32(C_UL) + k * i32(4)) * i32(4)
                lds_st(L, ul, lds_ld_i32(L, L_DCH + j * i32(4)))
                # (KP: the "half" units are K pieces of 2 of whole blocks)
                hoff = ph.select((p % i32(2)) * i32(64), i32(0))
                hcnt = ph.select(i32(64), one.select(i32(1), hi_b - lo_b) * i32(128))
                pc = one.select(piece, i32(0))
                skf = sk
                if const_expr(KP):
                    hoff = i32(0)
                    hcnt = one.select(i32(1), hi_b - lo_b) * i32(128)
                    pc = ph.select(p % i32(2), pc)
                    skf = ph.select(i32(2), sk)
                lds_st(
                    L,
                    ul + i32(4),
                    one.select(bk, lo_b - jc * i32(KS2)) * i32(128) + hoff,
                )
                lds_st(L, ul + i32(8), hcnt)
                # (the A loader reads the K piece from here too)
                lds_st(L, ul + i32(12), j | (pc << i32(16)) | (skf << i32(24)))
            # (after every lane's records: the wave's LDS stores land in order)
            if tid == i32(0):
                lds_st(L, L_CTL + C_UNIT * 4, i32(0))
                lds_st(L, L_CTL + (C_UNIT + 1) * 4, fx.min(n, i32(UL_MAX)))
                lds_st(L, L_CTL + C_SMK * 4, i32(-1))
                lds_st_rel(L, L_CTL + C_PLAN * 4, i32(1))

    @flyc.jit
    def sm_g2_runs(L, tid, a):
        """(a helper wave, after the plan) this CTA's G2 runs: early shares (the chunks done
        after q blocks of every CTA) on the CTAs without an extra block, up to D each; the
        rest even over all CTAs (split-K: the G2 shares split the inter dim too, QF pieces
        each)"""
        if (tid % i32(64)) == i32(0):
            spin_lds_ge(L, L_CTL + C_PLAN * 4, i32(1))
            nun = lds_ld_i32(L, L_CTL + C_NCH * 4)
            g = _plan_scalars(nun)
            C, x, sk, q, r, hb, hp = g.C, g.x, g.sk, g.q, g.r, g.hb, g.hp
            rr, cont, hi = g.rr, g.cont, g.hi
            qg = (sk == i32(1)).select(i32(1), i32(QF))
            ng2 = nun * i32(NCK) * qg
            early = (sk == i32(1)).select((q * C) // i32(KS2) * i32(NCK), i32(0))
            early = hp.select((C - r) // i32(KS2) * i32(NCK), early)
            nlo = C - rr
            cap = nlo * i32(D)
            e1 = fx.min(early, cap)
            lo = hi == fx.Boolean(False)
            xl = (cont | hb | hp).select(x, fx.max(x - r, i32(0)))
            b1 = e1 // fx.max(nlo, i32(1))
            x1 = e1 - b1 * nlo
            s1 = xl * b1 + fx.min(xl, x1)
            t1 = s1 + b1 + (xl < x1).select(i32(1), i32(0))
            # (hb) the half-block CTAs end G1 half a block later than the others start
            # their early shares: the shares after the early ones (the last round's
            # chunks) on them first, up to b1 - D / 2 each (their load then ~ the others')
            hcap = hb.select(fx.max(b1 - i32(D // 2), i32(1)) * rr, i32(0))
            eh = fx.min(ng2 - e1, hcap)
            xh = x - (C - rr)
            bh = eh // fx.max(rr, i32(1))
            xr = eh - bh * rr
            sh = e1 + xh * bh + fx.min(xh, xr)
            th = sh + bh + (xh < xr).select(i32(1), i32(0))
            # (G2G: the rest in groups, GPC per share: the last ones' finer spread)
            rest = (ng2 - e1 - eh) * i32(RGU)
            R0 = (e1 + eh) * i32(RGU)
            pb = R0 + rest
            if const_expr(G2D):
                # (the pool: the rest's last groups, claimed at run time; sm_g2_claims)
                pool = rest * i32(G2D) // i32(16)
                rest = rest - pool
                pb = R0 + rest
            b2 = rest // C
            x2 = rest - b2 * C
            # (the remainder shares first to the CTAs without the early remainder)
            xo = hb.select((x - x1 + C) % C, x)
            s2 = R0 + xo * b2 + fx.min(xo, x2)
            t2 = s2 + b2 + (xo < x2).select(i32(1), i32(0))
            pe = ng2 * i32(RGU)
            if const_expr(G2C):
                # (two column phases, no split-K: run-1 group R0.. as phase indices; phase
                # A index i -> segment gs + (i + oa) // GA, column group (i + oa) % GA;
                # phase B -> GA + (i + ob) % GB; R0 may fall inside its first segment)
                ph = qg == i32(1)
                gs = R0 // i32(NUR)
                rc = R0 - gs * i32(NUR)
                nseg = pe // i32(NUR) - gs
                oa = fx.min(rc, i32(GA))
                ob = fx.max(rc - i32(GA), i32(0))
                nA = nseg * i32(GA) - oa
                nB = nseg * i32(GB) - ob
                nBs = nB - nB * i32(G2D) // i32(16)

                def even(n):
                    b_ = n // C
                    r_ = n - b_ * C
                    s_ = xo * b_ + fx.min(xo, r_)
                    return s_, s_ + b_ + (xo < r_).select(i32(1), i32(0))

                sA, tA = even(nA)
                sB, tB = even(nBs)
                s2, t2 = ph.select(sA, s2), ph.select(tA, t2)
                pb, pe = ph.select(nBs, pb), ph.select(nB, pe)
                lds_st(L, L_CTL + C_SMPH * 4, ph.select(i32(1), i32(0)))
                lds_st(L, L_CTL + C_SMB0 * 4, ph.select(sB, i32(0)))
                lds_st(L, L_CTL + C_SMB1 * 4, ph.select(tB, i32(0)))
                lds_st(L, L_CTL + C_SMOA * 4, oa)
                lds_st(L, L_CTL + C_SMOB * 4, ob)
                lds_st(L, L_CTL + C_SMGS * 4, gs)
            if const_expr(G2D):
                lds_st(L, L_CTL + C_SMPB * 4, pb)
                lds_st(L, L_CTL + C_SMPE * 4, pe)
            r0s = lo.select(s1, hb.select(sh, i32(0)))
            r0t = lo.select(t1, hb.select(th, i32(0)))
            lds_st(L, L_CTL + C_SM2 * 4, r0s)
            lds_st(L, L_CTL + (C_SM2 + 1) * 4, r0t)
            lds_st(L, L_CTL + (C_SM2 + 2) * 4, s2)
            lds_st(L, L_CTL + (C_SM2 + 3) * 4, t2)
            lds_st(L, L_CTL + C_DYNP * 4, qg)
            lds_st_rel(L, L_CTL + C_SM2R * 4, i32(1))

    @flyc.jit
    def sm_g2_claims(L, tid, a):
        """(G2D; the helper wave of sm_g2_runs, after it) this CTA's claims of the G2 pool,
        one ahead of the compute waves: claim h once they asked for it (C_SMQW > h), its
        groups [C_SMQS, C_SMQT) then published (C_SMQH = h + 1); an empty claim ends it.
        Guided sizes: the groups not yet claimed (as of this CTA's last claim) / 2 CTAs,
        at least G2DK, at most one row chunk's."""
        if (tid % i32(64)) == i32(0):
            pb = lds_ld_i32(L, L_CTL + C_SMPB * 4)
            pe = lds_ld_i32(L, L_CTL + C_SMPE * 4)
            C = i32(gpu.grid_dim.x)
            ctr = smd(a, a["epoch"] & i32(1))
            n = pe - pb
            h = i32(0)
            est = i32(0)
            go = i32(1)
            while go != i32(0):
                # (a long nap: the compute waves' SIMD issue / LDS through G1)
                spin_lds_ge(L, L_CTL + C_SMQW * 4, h + i32(1), 4)
                k = fx.min(fx.max((n - est) // (C * i32(2)), i32(G2DK)), i32(NCK * RGU))
                p = g_add_agent(ctr, k)
                s = fx.min(pb + p, pe)
                t = fx.min(pb + p + k, pe)
                lds_st(L, L_CTL + C_SMQS * 4, s)
                lds_st(L, L_CTL + C_SMQT * 4, t)
                lds_st_rel(L, L_CTL + C_SMQH * 4, h + i32(1))
                go = (s < t).select(i32(1), i32(0))
                est = p + k
                h = h + i32(1)

    def _phase_map(L, p):
        """the run-1 index map (_sm_run nv, off, cb, gs) of column phase p (G2C, when the
        phases run: A p 0, B p 1), else of the whole rest"""
        whole = (i32(NUR), i32(0), i32(0), i32(0))
        if not G2C:
            return whole
        ph = lds_ld_i32(L, L_CTL + C_SMPH * 4) == i32(1)
        nv = i32(GB if p else GA)
        off = lds_ld_i32(L, L_CTL + (C_SMOB if p else C_SMOA) * 4)
        cb = i32(GA if p else 0)
        gs = lds_ld_i32(L, L_CTL + C_SMGS * 4)
        return tuple(ph.select(v, w) for v, w in zip((nv, off, cb, gs), whole))

    @flyc.jit
    def _sm_pool(L, tid, a, bank):
        """(G2D, compute waves, after the static runs) the claims of sm_g2_claims, each
        run as run-1 groups; the next one asked for as soon as this one is read"""
        if tid == i32(0):
            lds_st_rel(L, L_CTL + C_SMQW * 4, i32(1))
        h = i32(0)
        go = i32(1)
        while go != i32(0):
            spin0(L, tid % i32(64), L_CTL + C_SMQH * 4, h + i32(1))
            s = lds_ld_i32(L, L_CTL + C_SMQS * 4)
            t = lds_ld_i32(L, L_CTL + C_SMQT * 4)
            # (every compute wave read the claim before the helper may overwrite it)
            cbar(L, tid)
            live = s < t
            if (tid == i32(0)) & live:
                lds_st_rel(L, L_CTL + C_SMQW * 4, h + i32(2))
            _sm_run(L, tid, a, s, t, bank, 1, False, *_phase_map(L, 1))
            go = live.select(i32(1), i32(0))
            h = h + i32(1)

    def _chunk(ent):
        return ent & i32(0xFFFF), ent.shrui(i32(24)), ent.shrui(i32(16)) & i32(0xFF)

    def _part_rs(a):
        return rsrc(fx.Int64(a["xg"]) + fx.Int64(XG_PART))

    def _part_off(slot, w, j, lane):
        return ((slot * i32(NW) + w) * i32(4 * MT) + i32(j)) * i32(1024) + lane * i32(
            16
        )

    def _part_store(u, sk):
        """GEMM1 epilogue of a unit: sk > 1: this K piece's fp32 accumulators to partial
        slot u; else act + MXFP4 to L_INTER"""

        @flyc.jit
        def out(L, lane, w, a, res, grp, P, MTE, i0):
            if sk > i32(1):
                rp = _part_rs(a)
                for j in range_constexpr(len(res)):
                    bst(res[j], rp, _part_off(u, w, j, lane), 0, AUX_SYS)
            else:
                _g1_out(L, lane, w, a, res, grp, P, MTE, i0)

        return out

    @flyc.jit
    def _part_finish(L, tid, a, u0, sk, i0):
        """(the last K piece of a block) the sum of its sk partial slots u0.. -> act + MXFP4
        to L_INTER"""
        lane = tid % i32(64)
        w = tid // i32(64)
        rp = _part_rs(a)
        zero = fx.full(4, 0.0, fx.Float32)
        res = []
        # JG accumulators at a time over PB slots per step: their loads in flight together
        # (each a cross-XCD miss) within the register budget
        for jg in range_constexpr(0, 4 * MT, JG):
            js = list(range(jg, min(jg + JG, 4 * MT)))
            for p_, st in range(i32(0), sk, i32(PB), init=[zero] * len(js)):
                acc = list(st)
                lds_ = []
                for pb in range_constexpr(PB):
                    p = i32(p_) + i32(pb)
                    slot = u0 + fx.min(p, sk - i32(1))
                    lds_.append(
                        (
                            p < sk,
                            [
                                bld(rp, _part_off(slot, w, j, lane), 0, V4F, AUX_SYS)
                                for j in js
                            ],
                        )
                    )
                for live, vs in lds_:
                    for i in range_constexpr(len(js)):
                        acc[i] = fx.Vector(acc[i]) + fx.Vector(live.select(vs[i], zero))
                part = yield acc
            res += list(part)
        _g1_out(L, lane, w, a, res, i32(0), 1, MT, i0)

    @flyc.jit
    def _sm_g1(L, tid, a, u, bank):
        ent, i0, icnt, kf = unit_fields(L, u)
        j = kf & i32(0xFFFF)
        piece = kf.shrui(i32(16)) & i32(0xFF)
        sk = fx.max(kf.shrui(i32(24)) & i32(0xFF), i32(1))
        e, cc, ce = _chunk(ent)
        R = gather_routes_chunk(L, tid, a, e, cc, ce, det=sk > i32(1))
        tr(tid, 22)
        if tid == i32(0):
            lds_st(L, L_CTL + C_UROWS * 4, R)
            lds_st_rel(L, L_CTL + C_USEQ * 4, u + i32(1))
        # this unit's partial slot (block * sk + piece; one piece per CTA)
        uid = _xcd_rank(i32(gpu.grid_dim.x)) + u * i32(gpu.grid_dim.x)
        nk = i32(KS1) // sk
        if sk > i32(1):
            gemm1(
                L,
                tid,
                a,
                e,
                i0,
                icnt // i32(128),
                kr=(piece * nk, nk),
                out=_part_store(uid, sk),
            )
        else:  # (the static K loop of the whole K dim)
            gemm1(
                L,
                tid,
                a,
                e,
                i0,
                icnt // i32(128),
                rows=R,
                half=icnt == i32(64),
                dup=ce > i32(1),
            )
        tr(tid, 23)
        if sk > i32(1):
            blk = uid // sk
            if tid == i32(0):
                # (the pieces' partial stores visible to the block's last piece, on any
                # XCD: release before the count, acquire after it)
                fx.memory_fence(syncscope="agent", ordering=REL)
                old = g_add_agent(smf(a, blk, bank), 1)
                last = old == sk - i32(1)
                if last:
                    fx.memory_fence(syncscope="agent", ordering=ACQ)
                lds_st(L, L_CTL + C_SMLAST * 4, last.select(i32(1), i32(0)))
            cbar(L, tid)
            tr(tid, 24)
            if lds_ld_i32(L, L_CTL + C_SMLAST * 4) == i32(1):
                _part_finish(L, tid, a, blk * sk, sk, i0)
                cbar(L, tid)
                tr(tid, 25)
                xq_export(L, tid, a, i0, icnt, i32(0), R)
                cbar(L, tid)
                tr(tid, 26)
                if tid == i32(0):
                    g_add_agent(smc(a, j, bank), 2)
        else:
            xq_export(L, tid, a, i0, icnt, i32(0), R)
            cbar(L, tid)
            if tid == i32(0):
                g_add_agent(smc(a, j, bank), icnt // i32(64))

    @flyc.jit
    def _sm_import(L, tid, a, j, R, bank):
        if lds_ld_i32(L, L_CTL + C_SMK * 4) != j:
            tr(tid, 19)
            if tid == i32(0):
                spin_sys_ge(smc(a, j, bank), i32(2 * KS2), a)
            cbar(L, tid)
            tr(tid, 20)
            lb_import(L, tid, a, R)
            if tid == i32(0):
                lds_st(L, L_CTL + C_SMK * 4, j)

    @flyc.jit
    def _sm_g2(L, tid, a, j, c0, c1, bank, piece, qg):
        """GEMM2 of row chunk j over its column groups [c0, c1): the whole inter dim
        (qg 1), else its inter piece of KS2 / QF k-steps (partial route region piece)"""
        e, cc, ce = _chunk(lds_ld_i32(L, L_DCH + j * i32(4)))

        # (the gather inside the GEMM2 prologue: after the w2 ring prefetch is issued)
        def pre():
            _sm_import(L, tid, a, j, gather_routes_chunk(L, tid, a, e, cc, ce), bank)

        if qg == i32(1):
            gemm2(
                L,
                tid,
                a,
                e,
                i32(0),
                i32(0),
                None,
                fx.Boolean(False),
                KS2,
                i32(0),
                c0,
                c1,
                pre=pre,
                sdd=True,
                odd=RGU > 1,
                dup=ce > i32(1),
            )
        else:
            gemm2(
                L,
                tid,
                a,
                e,
                piece * i32(KS2 // QF),
                i32(0),
                None,
                fx.Boolean(False),
                KS2 // QF,
                piece,
                c0,
                c1,
                pre=pre,
                aoff=piece * i32(KS2 // QF),
                odd=RGU > 1,
                dup=ce > i32(1),
            )
        cbar(L, tid)
        if const_expr(RAW):
            raw_flags(L, tid, a, (qg == i32(1)).select(i32(0), piece), c0, c1)

    @flyc.jit
    def _sm_run(L, tid, a, s0, s1, bank, run, ask, nv, off, cb, gs):
        """the G2 shares [s0, s1) (share s: segment s // NCK = (row chunk, inter piece of
        qg), its RS column chunk s % NCK; run 1 in units of 1 / RGU share): one GEMM2 per
        segment. ask (G2D, the static run 1): the pool's first claim asked for before the
        last GEMM2 call when it is short (at most G2DW groups). (G2C, run 1) a column phase:
        index s -> segment gs + (s + off) // nv, column group cb + (s + off) % nv (the whole
        range: nv = NCK * U, off = cb = gs = 0)"""
        U = RGU if run == 1 else 1
        qg = lds_ld_i32(L, L_CTL + C_DYNP * 4)
        v0 = s0 + off
        v1 = s1 + off
        k0 = v0 // nv
        ng = (s1 > s0).select((v1 + nv - i32(1)) // nv - k0, i32(0))
        for k_ in range(i32(0), ng, i32(1)):
            kk = k0 + i32(k_)
            g = gs + kk
            c0 = (fx.max(v0, kk * nv) - kk * nv) * i32(GPC // U) + cb
            c1 = (fx.min(v1, (kk + i32(1)) * nv) - kk * nv) * i32(GPC // U) + cb
            jp = g // qg
            if const_expr(ask):  # noqa: SIM102
                if (
                    (tid == i32(0))
                    & (i32(k_) == ng - i32(1))
                    & (c1 - c0 <= i32(G2DW * GPC // U))
                ):
                    lds_st_rel(L, L_CTL + C_SMQW * 4, i32(1))
            _sm_g2(L, tid, a, _rot(L, jp), c0, c1, bank, g - jp * qg, qg)

    @flyc.jit
    def sm_compute(L, tid, a):
        """(compute waves, after the plan) the G1 blocks, then the G2 runs"""
        bank = a["epoch"] & i32(1)  # (sm_zero_next: zeroed by the previous launch)
        ue = lds_ld_i32(L, L_CTL + (C_UNIT + 1) * 4)
        tr(tid, 16)
        for u_ in range(i32(0), ue, i32(1)):
            _sm_g1(L, tid, a, i32(u_), bank)
        tr(tid, 17)
        spin0(L, tid % i32(64), L_CTL + C_SM2R * 4, i32(1))
        tr(tid, 18)
        for run in range_constexpr(2):
            _sm_run(
                L,
                tid,
                a,
                lds_ld_i32(L, L_CTL + (C_SM2 + 2 * run) * 4),
                lds_ld_i32(L, L_CTL + (C_SM2 + 2 * run + 1) * 4),
                bank,
                run,
                bool(G2D) and not G2C and run == 1,
                *((i32(NCK), i32(0), i32(0), i32(0)) if run == 0 else _phase_map(L, 0)),
            )
        if const_expr(G2C):
            # (phase A done: this CTA's first-phase push waves wake; then phase B)
            if tid == i32(0):
                lds_st_rel(L, L_CTL + C_SMPA * 4, i32(1))
            _sm_run(
                L,
                tid,
                a,
                lds_ld_i32(L, L_CTL + C_SMB0 * 4),
                lds_ld_i32(L, L_CTL + C_SMB1 * 4),
                bank,
                1,
                bool(G2D),
                *_phase_map(L, 1),
            )
        if const_expr(G2D):
            _sm_pool(L, tid, a, bank)
        tr(tid, 21)

    return locals()
