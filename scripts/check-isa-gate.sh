#!/usr/bin/env bash
# ISA gate (tcontract-rs#224): build the probes at the BASELINE target —
# RUSTFLAGS and friends unset, the property under test is exactly that no build
# flag widens the crate — then fail if an AVX2-tier symbol contains AVX-512.
# Symbol choice and rationale: scripts/isa_gate.py.
#
# Two probes: tcontract-kernel's (menus, native complex tiles, AVX2 pack and
# write-back variants) and tcontract's (the pulp-V3 small-GEMM bodies). With
# two arguments, checks those binaries instead of building (the CI negative
# control passes a widened build this way).
#
# The probes are built with the `release` profile: it is the shipping
# configuration, and at opt-level 0 LLVM emits no EVEX even for a widened
# target-cpu, so an unoptimized build would pass vacuously. `--target` keeps
# RUSTFLAGS off build scripts, which would SIGILL on a host narrower than the
# flags before the gate ever runs. CARGO_BUILD_RUSTFLAGS is unset for the same
# reason as RUSTFLAGS (the strided-rs check does the same).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -I scripts/isa_gate.py --selftest
if [ $# -ge 2 ]; then kernel_bin=$1; small_bin=$2; else
  target=$(rustc -vV | sed -n 's/^host: //p')
  env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS -u CARGO_BUILD_RUSTFLAGS \
    -u CARGO_BUILD_TARGET \
    CARGO_PROFILE_RELEASE_STRIP=none \
    cargo build --profile release \
    -p tcontract-kernel --example isa_gate_probe \
    -p tcontract --example isa_gate_probe_small_gemm \
    --target "$target"
  kernel_bin=${CARGO_TARGET_DIR:-target}/"$target"/release/examples/isa_gate_probe
  small_bin=${CARGO_TARGET_DIR:-target}/"$target"/release/examples/isa_gate_probe_small_gemm
fi
python3 -I scripts/isa_gate.py "$kernel_bin" kernel
python3 -I scripts/isa_gate.py "$small_bin" small-gemm
