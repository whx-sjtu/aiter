# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""BF16 reduce-scatter over a TP group on MORI SDMA engines (no CU moves the data).

For a caller that runs a persistent, whole-GPU kernel (MegaMoeTP's big-M kernel) and has
another partial to reduce-scatter in the same step (Kimi-K3's shared-expert partial):
``start`` posts the puts and returns (one 64-thread workgroup posts SDMA commands and exits),
the copy engines move the rows while the persistent kernel runs, ``finish`` waits for every
peer's rows and sums them in fp32 (one rounding to bf16, in rank order: deterministic).

Layout on every rank (a same-layout hipIpc arena, ``SdmaComm``):
  send [tp * c, N] bf16   the caller's full partial (rows padded to tp * c); rows j * c .. are
                          destined to rank j (``send_rows``)
  recv [2][tp][c, N]      bank b, slot s: rank s's rows for this rank (own slot: a local copy)
Banks alternate per call: a peer's next puts land in the other bank, and the call after that
can only start after this rank's next collective (the caller's persistent kernel) -- which a
peer cannot pass before finishing this call's ``finish``: safe for callers that place one
collective between calls (MegaMoeTP's launch per MoE layer).

Contract: a collective sequence -- every rank calls start / finish the same number of times
with the same row count, eagerly (not graph-capturable: the expected signal counts are host
state). Wire format bf16 (lossless collectives).
"""

# (no `from __future__ import annotations`: FlyDSL reads the @kernel parameters' annotations
# as types; as strings naming a function-local `fx` they do not resolve and the parameters are
# not passed as DSL values -- the first version faulted on its pointer arguments)
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl.compiler.extern_link import link_extern
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.extern import ffi

from ....communication import SdmaComm, sdma_bitcode
from ..tensor_shim import _run_compiled
from .common import alive, before, g_ld_sys, g_st_sys, i32, now

# puts per peer per call (each a contiguous run of the peer's rows)
NPUT = 8
# MORI SDMA queues of this communicator (one used)
NQ = 2
QUEUE = 1


@functools.cache
def _compile_puts(tp: int):
    put_ptr = link_extern(
        ffi(
            "cco_sdma_put_ptr_rsig__thread",
            ["uint64", "int32", "uint64", "uint64", "uint64", "int32"],
            "int32",
        ),
        bitcode_path=sdma_bitcode(),
    )

    @flyc.kernel(name=f"sdma_rs_puts_tp{tp}", known_block_size=[64, 1, 1])
    def kernel(
        dc: fx.Int64,
        p0: fx.Int64,
        p1: fx.Int64,
        p2: fx.Int64,
        p3: fx.Int64,
        p4: fx.Int64,
        p5: fx.Int64,
        p6: fx.Int64,
        p7: fx.Int64,
        src: fx.Int64,
        dst_off: fx.Int64,
        peer_bytes: fx.Int64,
        piece: fx.Int64,
        rank: fx.Int32,
    ):
        # lane p posts this rank's rows for peer p: send[p * c ..] -> peer p's recv[bank][rank]
        lane = fx.Int32(gpu.thread_id("x"))
        peers = [p0, p1, p2, p3, p4, p5, p6, p7]
        pb = peers[0]
        for j in range_constexpr(1, 8):
            pb = (lane == i32(j)).select(peers[j], pb)
        if lane < i32(tp):  # noqa: SIM102 - preserve FlyDSL branches
            if lane != rank:
                s0 = src + fx.Int64(lane) * peer_bytes
                d0 = fx.Int64(pb) + dst_off + fx.Int64(rank) * peer_bytes
                for i in range_constexpr(NPUT):
                    off = piece * fx.Int64(i)
                    if off < peer_bytes:
                        n = peer_bytes - off
                        n = (n < piece).select(n, piece)
                        put_ptr(dc, lane, d0 + off, s0 + off, n, i32(QUEUE))

    # (the launcher's annotations type the host values: an unannotated Python int is lowered
    # as Int32 -- the 64-bit addresses would be truncated; communication.compile_signal_read
    # annotates its launcher the same way)
    @flyc.jit
    def launch(
        dc: fx.Int64,
        p0: fx.Int64,
        p1: fx.Int64,
        p2: fx.Int64,
        p3: fx.Int64,
        p4: fx.Int64,
        p5: fx.Int64,
        p6: fx.Int64,
        p7: fx.Int64,
        src: fx.Int64,
        dst_off: fx.Int64,
        peer_bytes: fx.Int64,
        piece: fx.Int64,
        rank: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            dc, p0, p1, p2, p3, p4, p5, p6, p7, src, dst_off, peer_bytes, piece, rank
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


@functools.cache
def _compile_wait(tp: int):
    sig_slot = link_extern(
        ffi("cco_sdma_signal_slot", ["uint64", "int32", "int32"], "uint64"),
        bitcode_path=sdma_bitcode(),
    )

    @flyc.kernel(name=f"sdma_rs_wait_tp{tp}", known_block_size=[64, 1, 1])
    def kernel(dc: fx.Int64, target: fx.Int32, rank: fx.Int32, err: fx.Int64):
        # lane p: until peer p's puts on QUEUE reach the cumulative target (wrap-safe)
        lane = fx.Int32(gpu.thread_id("x"))
        if lane < i32(tp):  # noqa: SIM102 - preserve FlyDSL branches
            if lane != rank:
                slot = fx.Int64(sig_slot(dc, lane, i32(QUEUE)))
                cur = g_ld_sys(slot)
                t0 = now()
                while before(cur, target) & alive(t0):
                    rocdl.s_sleep(2)
                    cur = g_ld_sys(slot)
                if before(cur, target):  # gave up on a peer: the result is invalid
                    g_st_sys(err, i32(1))

    @flyc.jit
    def launch(
        dc: fx.Int64, target: fx.Int32, rank: fx.Int32, err: fx.Int64, stream: fx.Stream
    ):
        kernel(dc, target, rank, err).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream
        )

    return launch


class SdmaReduceScatter:
    """See the module docstring. max_rows: the largest row count of one call; cols: N."""

    def __init__(self, *, max_rows: int, cols: int, group=None, device=None):
        self.tp = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.cols = int(cols)
        self.cmax = -(-int(max_rows) // self.tp)
        row = self.cols * 2
        self.sd = SdmaComm(group=group, num_queues=NQ, device=device)
        self.sd.reserve("send", self.tp * self.cmax * row)
        self.sd.reserve("recv", 2 * self.tp * self.cmax * row)
        self.sd.commit()
        self.device = self.sd.device
        self.err = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.sent = (
            0  # puts each peer has posted to this rank so far (same on every rank)
        )
        self.bank = 0
        self._pending = None

    def _c(self, rows: int) -> int:
        c = -(-int(rows) // self.tp)
        if not 0 < c <= self.cmax:
            raise ValueError(
                f"SdmaReduceScatter: {rows} rows (at most {self.cmax * self.tp})"
            )
        return c

    def send_rows(self, rows: int) -> torch.Tensor:
        """The send buffer [tp * c, cols] bf16 of a call of `rows` rows: write the partial
        into its first `rows` rows (the pad rows go to the last ranks' pad rows)."""
        c = self._c(rows)
        return self.sd.view("send", (self.tp * c, self.cols), torch.bfloat16)

    def _recv(self, bank: int, c: int) -> torch.Tensor:
        n = self.tp * c * self.cols
        full = self.sd.view(
            "recv", (2 * self.tp * self.cmax * self.cols,), torch.bfloat16
        )
        base = bank * self.tp * self.cmax * self.cols
        return full[base : base + n].view(self.tp, c, self.cols)

    def start(self, rows: int) -> None:
        """Post this rank's rows for every peer (the send buffer is written, on the current
        stream). Returns at once; the SDMA engines move the rows."""
        if self._pending is not None:
            raise RuntimeError("SdmaReduceScatter: start twice without finish")
        c = self._c(rows)
        peer_bytes = c * self.cols * 2
        piece = -(-peer_bytes // NPUT)
        piece = -(-piece // 256) * 256
        nput = -(-peer_bytes // piece)
        bank_off = self.bank * self.tp * self.cmax * self.cols * 2
        peers = [int(b) for b in self.sd.arena.base_ptrs] + [0] * (8 - self.tp)
        _run_compiled(
            _compile_puts(self.tp),
            self.sd.dev_comm.ptr,
            *peers,
            self.sd.base + self.sd.offset("send"),
            self.sd.offset("recv") + bank_off,
            peer_bytes,
            piece,
            self.rank,
            torch.cuda.current_stream(),
        )
        self.sent += nput
        self._pending = (rows, c, self.bank)
        self.bank ^= 1

    def finish(self, out: torch.Tensor | None = None) -> torch.Tensor:
        """This rank's rows [c, cols] bf16 of the reduced partial: waits (on the device) for
        every peer's rows of the last start, then sums the tp slots in fp32 in rank order.
        """
        if self._pending is None:
            raise RuntimeError("SdmaReduceScatter: finish without start")
        rows, c, bank = self._pending
        self._pending = None
        recv = self._recv(bank, c)
        send = self.send_rows(rows)
        recv[self.rank].copy_(send[self.rank * c : (self.rank + 1) * c])
        _run_compiled(
            _compile_wait(self.tp),
            self.sd.dev_comm.ptr,
            ((self.sent + 2**31) % 2**32) - 2**31,
            self.rank,
            self.err.data_ptr(),
            torch.cuda.current_stream(),
        )
        red = torch.sum(recv, dim=0, dtype=torch.float32)
        if out is None:
            return red.to(torch.bfloat16)
        return out.copy_(red)

    def poll_errors(self) -> int:
        return int(self.err.item())

    def close(self) -> None:
        """Collective: free the MORI communicator and the arena."""
        self.sd.close()
