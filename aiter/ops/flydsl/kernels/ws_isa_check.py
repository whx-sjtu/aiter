# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check a disassembled kernel (llvm-objdump --no-leading-addr) for reads/writes of VGPRs whose buffer load has
not been waited for (vmcnt counts VMEM ops in issue order on gfx9). The ws kernel's main-loop A loads are inline
asm, so the compiler does not guard their registers: this checks that it did not touch them early either.
Walks the code linearly, runs the (single) backward branch's loop body twice, falls through forward branches.
  python -m aiter.ops.flydsl.kernels.ws_isa_check <file.s>   exit 1 and a listing on a violation
check_text(disassembly) -> list of violations (empty = clean)."""
import re
import sys

REG = re.compile(r"\b([va])(?:\[(\d+):(\d+)\]|(\d+)\b)")
VMEM = re.compile(r"^(buffer_|global_|flat_|scratch_)")


def regs(text):
    out = set()
    for kind, lo, hi, one in REG.findall(text):
        if one:
            out.add(f"{kind}{one}")
        else:
            out.update(f"{kind}{i}" for i in range(int(lo), int(hi) + 1))
    return out


def parse(lines):
    ins = []
    for line in lines:
        if not line.startswith("\t"):
            continue
        code, _, cmt = line.strip().partition("//")
        addr = re.match(r"\s*([0-9A-F]+):", cmt)
        ins.append((code.strip(), int(addr.group(1), 16) if addr else None))
    return ins


def disassemble(launcher, objdump="/opt/rocm/llvm/bin/llvm-objdump"):
    """Disassembly of a compiled FlyDSL launcher's (first) binary: its MLIR-escaped gpu.binary."""
    import subprocess
    import tempfile

    text = next(iter(launcher._mem_cache.values()))._ir_text
    i = re.search(r'bin\s*=\s*"', text).end()
    out = bytearray()
    while text[i] != '"':
        if text[i] != "\\":
            out.append(ord(text[i]))
            i += 1
        elif text[i + 1] in '\\"':
            out.append(ord(text[i + 1]))
            i += 2
        else:
            out.append(int(text[i + 1 : i + 3], 16))
            i += 3
    with tempfile.NamedTemporaryFile(suffix=".co") as f:
        f.write(bytes(out))
        f.flush()
        return subprocess.run([objdump, "-d", "--no-show-raw-insn", "--no-leading-addr", "--mcpu=gfx950", f.name],
                              capture_output=True, text=True, check=True).stdout


def check_text(text):
    return _check(parse(text.splitlines(keepends=True)))


def main(path):
    bad = _check(parse(open(path)))
    for b in bad[:20]:
        print("UNWAITED", *b)
    print(f"{path}: {len(bad)} unwaited register uses")
    return 1 if bad else 0


def _check(ins):
    base = ins[0][1]
    at = {a: i for i, (_, a) in enumerate(ins)}
    pending = []  # outstanding VMEM ops in issue order: set of dest regs (empty for stores / LDS DMA)
    bad = []
    i, looped = 0, set()
    while i < len(ins):
        code, addr = ins[i]
        op = code.split()[0] if code else ""
        m = re.match(r"s_waitcnt vmcnt\((\d+)\)", code)
        if m:
            n = int(m.group(1))
            pending = pending[len(pending) - n:] if n else []
        elif op == "s_waitcnt" and "vmcnt" not in code:
            pass
        else:
            ops = code[len(op):]
            used = regs(ops)
            is_load = op.startswith(("buffer_load", "global_load", "flat_load")) and " lds" not in code
            if is_load:  # a load into registers another load still fills: VMEM returns in order, the later wins
                used -= regs(ops.strip().split(",")[0])
            inflight = set().union(*pending) if pending else set()
            hit = used & inflight
            if hit:
                bad.append((hex(addr or 0), code, sorted(hit)[:4]))
            if VMEM.match(op):
                dest = set()
                if is_load:
                    first = ops.strip().split(",")[0]
                    dest = regs(first)
                elif "atomic" in op and " sc0" in code:  # returning atomic
                    dest = regs(ops.strip().split(",")[0])
                pending.append(dest)
        t = re.search(r"<\w+\+0x([0-9a-f]+)>", code)
        if op.startswith("s_cbranch") or op == "s_branch":
            tgt = at.get(base + int(t.group(1), 16)) if t else None
            if tgt is not None and tgt <= i and i not in looped:  # back edge: run the body once more
                looped.add(i)
                i = tgt
                continue
            if op == "s_branch" and tgt is not None and tgt > i:
                i = tgt
                continue
        i += 1
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
