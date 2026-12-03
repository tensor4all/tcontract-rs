#!/usr/bin/env python3
"""ISA gate (tcontract-rs#224): the AVX2-tier kernels must not contain AVX-512
instructions.

The tensor4all runtime-dispatch rule (shared `rules/rust/performance.md`, "SIMD
Dispatch") says a published binary picks its SIMD path at run time. A whole-
binary grep for `zmm` cannot check that: the AVX-512 tier is *supposed* to be
in the binary, entered only after a run time `avx512f` detection. The property
is about the symbols an `avx2`-and-not-`avx512f` detection can reach, so only
those are inspected. Shape follows colmat-rs#321's `scripts/isa_gate.py`.

Usage: isa_gate.py BINARY   (a non-stripped executable built at the baseline
target with an optimized profile; at opt-level 0 LLVM emits no EVEX even for a
widened target-cpu, so an unoptimized binary proves nothing)

AVX2-tier symbols (the module path carries the tier, no guessing by address):
  tcontract_kernel::kernels::x86::avx2::*          (the tensorcontract AVX2
      menus, their trampolines and config builders, f64 and f32)
  tcontract_kernel::kernels::x86::avx2_complex::*  (the native interleaved
      complex tiles)

Fails on, inside those symbols: any %zmm register, %xmm/%ymm16..31, any %k0-7
mask register, or an EVEX-encoded instruction (first opcode byte 0x62, always
EVEX in 64-bit mode). At the baseline target none of these can appear; they
appear when a build flag (-C target-cpu / -C target-feature, leaked RUSTFLAGS)
widens the whole crate, which is exactly the build this gate exists to reject.

Tripwires so the check cannot pass vacuously: the AVX2 tier must match >= MIN
symbols, and the AVX-512 kernel bodies (avx512_f64 / avx512_f32, minus the
scalar `tramp_*` wrappers) must contain zmm/EVEX in >= MIN_WIDE symbols —
proof that the scan does see AVX-512 when it is there.
"""
import re
import subprocess
import sys

AVX2_TIER = re.compile(r"tcontract_kernel::kernels::x86::avx2")
AVX512_TIER = re.compile(r"tcontract_kernel::kernels::x86::avx512::avx512_f")
TRAMP = re.compile(r"::tramp_")
MIN_AVX2_SYMBOLS = 40  # 78 on the reference build (rustc 1.9x, release, thin LTO)
MIN_WIDE_AVX512 = 20  # 39 kernel bodies on the reference build
WIDE = re.compile(r"%zmm|%[xy]mm(1[6-9]|2[0-9]|3[01])\b|%k[0-7]\b")
HDR = re.compile(r"^[0-9a-f]+ <(.*)>:$")
INS = re.compile(r"^\s*[0-9a-f]+:\s+((?:[0-9a-f]{2} )+)\s*(.*)$")


def main(path):
    out = subprocess.run(
        ["objdump", "-d", "-C", "-w", path], capture_output=True, text=True, check=True
    ).stdout
    sym = None
    avx2_syms = set()
    bad = {}  # symbol -> list of offending lines
    a512_syms = set()
    a512_wide = set()
    for line in out.splitlines():
        m = HDR.match(line)
        if m:
            # The address keeps same-named instances apart.
            sym = line.split(" ", 1)[0] + " " + m.group(1)
            name = m.group(1)
            if AVX2_TIER.search(name):
                avx2_syms.add(sym)
            if AVX512_TIER.search(name):
                a512_syms.add(sym)
            continue
        m = INS.match(line)
        if not m or sym is None:
            continue
        raw, text = m.group(1).split(), m.group(2)
        wide = raw[0] == "62" or bool(WIDE.search(text))
        if not wide:
            continue
        if AVX2_TIER.search(sym):
            bad.setdefault(sym, []).append(("EVEX " if raw[0] == "62" else "") + text.strip())
        if AVX512_TIER.search(sym):
            a512_wide.add(sym)

    print("ISA gate: AVX2-tier symbols inspected")
    ok = True
    print(f"  avx2 tier    {len(avx2_syms):5d} symbols (min {MIN_AVX2_SYMBOLS})")
    if len(avx2_syms) < MIN_AVX2_SYMBOLS:
        print("  FAIL: the AVX2 tier matched too few symbols; the gate would be vacuous")
        ok = False
    bodies_wide = {s for s in a512_wide if not TRAMP.search(s)}
    print(
        f"  avx512 tier  {len(a512_syms):5d} symbols, {len(bodies_wide)} kernel bodies"
        f" with zmm/EVEX (min {MIN_WIDE_AVX512})"
    )
    if len(bodies_wide) < MIN_WIDE_AVX512:
        print("  FAIL: no AVX-512 kernel body with zmm found; the scan is not seeing AVX-512")
        ok = False
    if bad:
        ok = False
        print(f"FAIL: {len(bad)} AVX2-tier symbols contain AVX-512 instructions:")
        for s, lines in sorted(bad.items())[:20]:
            print(f"  {s[:110]}  ({len(lines)} insns, e.g. {lines[0]})")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
