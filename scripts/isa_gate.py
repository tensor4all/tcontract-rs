#!/usr/bin/env python3
"""ISA gate (tcontract-rs#224): AVX2-tier symbols must not contain AVX-512
instructions.

The tensor4all runtime-dispatch rule (shared `rules/rust/performance.md`, "SIMD
Dispatch") says a published binary picks its SIMD path at run time. A whole-
binary grep for `zmm` cannot check that: the AVX-512 tiers are *supposed* to be
in the binary, entered only after a run time `avx512f`/`v4` detection. The
property is about the symbols an `avx2`-and-not-`avx512f` detection can reach,
so only those are inspected. Shape follows colmat-rs#321's `scripts/isa_gate.py`.

Usage:
  isa_gate.py BINARY PROFILE   scan BINARY (non-stripped, optimized, built at
                               the baseline target) against PROFILE
  isa_gate.py --selftest       run the parser over embedded fixtures and check
                               that EVEX inside EVERY family below is
                               classified as an AVX2-tier violation

PROFILE `kernel` — crates/tcontract-kernel/examples/isa_gate_probe:
  avx2-menus  tcontract_kernel::kernels::x86::avx2*   the tensorcontract AVX2
      menus, trampolines, edge variants, config builders and the native
      interleaved-complex tiles (avx2_complex); 98 observed
  pack-avx2   pack_fmt_avx2        the AVX2-compiled packing variants; 20
  emit-avx2-gather   emit_fmt_avx2<.., true>   the AVX2-compiled gather
      write-back loop, bound through `Tuning::writeback_gather`; 20 observed.
      A family of its own (not one emit-avx2 minimum) so a probe that loses
      the gather binding fails presence: 20 non-gather + 0 gather symbols
      still met a combined minimum of 20.
  emit-avx2-nongather   emit_fmt_avx2<.., false>   the AVX2-compiled
      format-specialized write-back loop; 20 observed
  tripwire: the AVX-512 kernel bodies (avx512_f64/f32, minus the scalar
      `tramp_*` wrappers) must contain zmm/EVEX — proof the scan sees AVX-512;
      39 observed.

PROFILE `small-gemm` — crates/tcontract/examples/isa_gate_probe_small_gemm:
  v3-small-gemm  both pulp::x86::v3::V3 and tcontract::strategy::small_gemm
      in the same symbol: the small-GEMM `Impl<RealBatch/ComplexBatch>`
      instantiations inlined into the V3 dispatch bodies. This is the
      small-GEMM guard — the broad pulp-v3 family below also matches colmat's
      V3 bodies, so it alone cannot prove the small-GEMM tier is present;
      8 observed.
  pulp-v3        pulp::x86::v3::V3   every V3 (AVX2+FMA) dispatch body:
      the small-GEMM instantiations above, colmat's matvec/rank-update
      bodies and the detection helpers; 15 code symbols (nm also lists a
      16th, the `__static_available::AVAILABLE` data static, which objdump
      does not disassemble).
  small-gemm-ops ^tcontract::strategy::small_gemm   the standalone fixed-size
      kernel bodies (the `matmul` closures); 2 observed. Anchored, and
      excluding any `pulp::x86::v4` mention, so the *V4* instantiations of the
      same ops — intentional AVX-512, part of the tripwire tier — are not
      misclassified as AVX2-tier. Minimum 1: presence backstop only, the
      v3-small-gemm family above is the vectorized-body guard.
  tripwire: pulp::x86::v4 (the AVX-512 tier `Arch::dispatch` instantiates)
      must contain zmm/EVEX; 14 of 15 observed wide.

Fails on, inside a family symbol: any %zmm register, %xmm/%ymm16..31, any %k0-7
mask register, or an EVEX-encoded instruction (first opcode byte 0x62, always
EVEX in 64-bit mode). At the baseline target none of these can appear; they
appear when a build flag (-C target-cpu / -C target-feature, leaked RUSTFLAGS /
CARGO_BUILD_RUSTFLAGS) widens the whole crate — exactly the build this gate
exists to reject. Every family also has a minimum symbol count (roughly half
the observed counts above) so the check cannot pass vacuously.
"""
import re
import subprocess
import sys

WIDE = re.compile(r"%zmm|%[xy]mm(1[6-9]|2[0-9]|3[01])\b|%k[0-7]\b")
HDR = re.compile(r"^[0-9a-f]+ <(.*)>:$")
INS = re.compile(r"^\s*[0-9a-f]+:\s+((?:[0-9a-f]{2} )+)\s*(.*)$")

# Families: name -> (include regex, exclude regex or None, minimum symbols).
# Tripwire: (tier regex, exclusion regex or None, minimum WIDE symbols).
PROFILES = {
    "kernel": {
        "families": {
            "avx2-menus": (re.compile(r"tcontract_kernel::kernels::x86::avx2"), None, 40),
            "pack-avx2": (re.compile(r"pack_fmt_avx2"), None, 10),
            # Split on the trailing const generic (G: bool in
            # pack/writeback.rs): each half is pinned independently, so losing
            # the gather binding cannot hide behind the non-gather symbols.
            "emit-avx2-gather": (re.compile(r"emit_fmt_avx2.*,\s*true>"), None, 10),
            "emit-avx2-nongather": (
                re.compile(r"emit_fmt_avx2.*,\s*false>"),
                None,
                10,
            ),
        },
        "tripwire": (
            re.compile(r"tcontract_kernel::kernels::x86::avx512::avx512_f"),
            re.compile(r"::tramp_"),
            20,
        ),
    },
    "small-gemm": {
        "families": {
            "v3-small-gemm": (
                re.compile(
                    r"(?=.*pulp::x86::v3::V3)(?=.*tcontract::strategy::small_gemm)"
                ),
                None,
                4,
            ),
            "pulp-v3": (re.compile(r"pulp::x86::v3::V3"), None, 8),
            "small-gemm-ops": (
                re.compile(r"^tcontract::strategy::small_gemm"),
                re.compile(r"pulp::x86::v4"),
                1,
            ),
        },
        "tripwire": (re.compile(r"^<?pulp::x86::v4"), None, 5),
    },
}


def scan(text, profile):
    """Scan objdump -d -C -w output. Returns (ok, report, bad) where bad maps
    symbol -> offending instruction lines."""
    fam = PROFILES[profile]["families"]
    tier_re, excl_re, trip_min = PROFILES[profile]["tripwire"]
    sym = None
    sym_fams = ()
    seen = {k: set() for k in fam}
    bad = {}
    trip_syms = set()
    trip_wide = set()
    for line in text.splitlines():
        m = HDR.match(line)
        if m:
            # The address keeps same-named instances apart; family and tier
            # membership are decided here, on the bare name (selectors may be
            # anchored).
            sym = line.split(" ", 1)[0] + " " + m.group(1)
            name = m.group(1)
            sym_fams = tuple(
                k
                for k, (inc, exc, _) in fam.items()
                if inc.search(name) and not (exc and exc.search(name))
            )
            for k in sym_fams:
                seen[k].add(sym)
            if tier_re.search(name) and not (excl_re and excl_re.search(name)):
                trip_syms.add(sym)
            continue
        m = INS.match(line)
        if not m or sym is None:
            continue
        raw, body = m.group(1).split(), m.group(2)
        wide = raw[0] == "62" or bool(WIDE.search(body))
        if not wide:
            continue
        for k in sym_fams:
            bad.setdefault(sym, []).append(("EVEX " if raw[0] == "62" else "") + body.strip())
        if sym in trip_syms:
            trip_wide.add(sym)

    report = [f"ISA gate ({profile}): AVX2-tier symbols inspected"]
    ok = True
    for k, (_, _, mn) in fam.items():
        report.append(f"  {k:16s} {len(seen[k]):5d} symbols (min {mn})")
        if len(seen[k]) < mn:
            report.append(f"  FAIL: family {k} matched too few symbols; the gate would be vacuous")
            ok = False
    report.append(
        f"  tripwire         {len(trip_syms):5d} tier symbols,"
        f" {len(trip_wide)} with zmm/EVEX (min {trip_min})"
    )
    if len(trip_wide) < trip_min:
        report.append("  FAIL: the AVX-512 tier shows no zmm; the scan is not seeing AVX-512")
        ok = False
    if bad:
        ok = False
        report.append(f"FAIL: {len(bad)} AVX2-tier symbols contain AVX-512 instructions:")
        for s, lines in sorted(bad.items())[:20]:
            report.append(f"  {s[:110]}  ({len(lines)} insns, e.g. {lines[0]})")
    report.append("PASS" if ok else "FAIL")
    return ok, report, bad


def selftest():
    """Feed the parser fixtures: one clean VEX line per family symbol plus one
    EVEX line in each family in turn, so every family must be flagged; a fully
    clean fixture must pass (including a V4-led symbol that *mentions* a
    family type in its generic arguments — the false positive the small-gemm
    selector's anchor exists to prevent); a fixture missing a family must fail
    its presence check."""
    vex = "   0: c5 fd 57 c0          vxorpd %ymm0,%ymm0,%ymm0"
    evex = "   4: 62 f1 7d 48 58 c1    vaddpd %zmm1,%zmm0,%zmm0"
    zmm = "   8: 62 f1 7d 48 58 c1    vaddpd %zmm1,%zmm0,%zmm0"
    # One symbol-name stem per family, matching that family's selector and no
    # other family's; None keys the tripwire stems.
    stems = {
        ("kernel", "avx2-menus"): "tcontract_kernel::kernels::x86::avx2::avx2_f64::real",
        ("kernel", "pack-avx2"): "tcontract_kernel::pack::pack::pack_fmt_avx2",
        ("kernel", "emit-avx2-gather"): (
            "tcontract_kernel::pack::writeback::emit_fmt_avx2"
            "::<num_complex::Complex<f64>, 0, true>"
        ),
        ("kernel", "emit-avx2-nongather"): (
            "tcontract_kernel::pack::writeback::emit_fmt_avx2"
            "::<num_complex::Complex<f64>, 0, false>"
        ),
        ("small-gemm", "v3-small-gemm"): (
            "<pulp::x86::v3::V3>::vectorize::imp::<<pulp::x86::v3::V3 as pulp::Simd>"
            "::vectorize::Impl<tcontract::strategy::small_gemm::RealBatch"
        ),
        ("small-gemm", "pulp-v3"): "pulp::x86::v3::V3::vectorize",
        ("small-gemm", "small-gemm-ops"): "tcontract::strategy::small_gemm::matmul",
        ("kernel", None): "tcontract_kernel::kernels::x86::avx512::avx512_f64::real",
        ("small-gemm", None): "pulp::x86::v4::V4::vectorize",
    }
    # An intentional-AVX-512 symbol whose generic arguments mention a family
    # type; it must land in the tripwire tier, never in the family.
    V4_IMP = (
        "<pulp::x86::v4::V4>::vectorize::imp::<<pulp::x86::v4::V4 as pulp::Simd>"
        "::vectorize::Impl<tcontract::strategy::small_gemm::RealBatch<2>>>"
    )

    def fixture(profile, evex_family=None, drop_family=None):
        lines = []
        n = 0

        def sym(name, insns):
            nonlocal n
            n += 1
            lines.append(f"{n:08x} <{name}>:")
            lines.extend(insns)

        for k, (_, _, mn) in PROFILES[profile]["families"].items():
            if k == drop_family:
                continue
            for i in range(mn + 2):
                insns = [vex] + ([evex] if k == evex_family and i == 0 else [])
                sym(f"{stems[(profile, k)]}::{i}", insns)
        _, _, trip_min = PROFILES[profile]["tripwire"]
        for i in range(trip_min):
            sym(f"{stems[(profile, None)]}{i}", [zmm])
        if profile == "small-gemm":
            sym(V4_IMP, [zmm])
        return "\n".join(lines)

    failures = []
    for profile in PROFILES:
        ok, rep, _ = scan(fixture(profile), profile)
        if not ok:
            failures.append(f"{profile}: clean fixture did not pass: {rep[-2:]}")
        for k in PROFILES[profile]["families"]:
            ok, _, bad = scan(fixture(profile, evex_family=k), profile)
            stem = stems[(profile, k)]
            if ok or not any(stem in s for s in bad):
                failures.append(f"{profile}: EVEX in family {k} was not classified as a violation")
        for k in PROFILES[profile]["families"]:
            ok, rep, _ = scan(fixture(profile, drop_family=k), profile)
            if ok or not any("too few symbols" in line for line in rep):
                failures.append(f"{profile}: missing family {k} was not reported as vacuous")
    if failures:
        for f in failures:
            print(f"SELFTEST FAIL: {f}")
        return 1
    print("SELFTEST PASS: every family flags EVEX; clean fixtures pass; missing families fail")
    return 0


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        return selftest()
    if len(sys.argv) != 3 or sys.argv[2] not in PROFILES:
        print(__doc__)
        return 2
    out = subprocess.run(
        ["objdump", "-d", "-C", "-w", sys.argv[1]], capture_output=True, text=True, check=True
    ).stdout
    ok, report, _ = scan(out, sys.argv[2])
    print("\n".join(report))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
