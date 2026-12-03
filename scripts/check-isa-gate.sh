#!/usr/bin/env bash
# ISA gate (tcontract-rs#224): build the probe at the BASELINE target — RUSTFLAGS
# unset, the property under test is exactly that no build flag widens the crate —
# then fail if an AVX2-tier symbol contains AVX-512. Symbol choice and rationale:
# scripts/isa_gate.py. With an argument, checks that binary instead of building
# (used to demonstrate the gate failing on a widened build).
#
# The probe is built with the `release` profile: it is the shipping
# configuration, and at opt-level 0 LLVM emits no EVEX even for a widened
# target-cpu, so an unoptimized build would pass vacuously. `--target` keeps
# RUSTFLAGS off build scripts, which would SIGILL on a host narrower than the
# flags before the gate ever runs.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ $# -ge 1 ]; then bin=$1; else
  target=$(rustc -vV | sed -n 's/^host: //p')
  env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS -u CARGO_BUILD_TARGET \
    CARGO_PROFILE_RELEASE_STRIP=none \
    cargo build --profile release -p tcontract-kernel --example isa_gate_probe \
    --target "$target"
  bin=${CARGO_TARGET_DIR:-target}/"$target"/release/examples/isa_gate_probe
fi
exec python3 -I scripts/isa_gate.py "$bin"
