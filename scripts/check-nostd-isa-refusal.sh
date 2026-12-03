#!/usr/bin/env bash
# tcontract-rs#224: a no-std x86_64 build above the baseline must be REFUSED
# (compile_error! in crates/tcontract-kernel/src/kernels/x86/mod.rs), and the
# `assume-target-is-the-build-host` opt-in feature must silence the refusal.
# Asserts both; a guard that is not exercised is a comment. Shape follows
# colmat-rs#321's scripts/check-nostd-isa-refusal.sh.
set -uo pipefail
cd "$(dirname "$0")/.."
# --target keeps RUSTFLAGS off build scripts (num-traits): on a runner without
# AVX-512 they SIGILL before the guard is evaluated, which reads as "the guard
# did not fire". The target crate still sees the flags, so the x86_64 ISA guard
# is exercised as intended.
target=$(rustc -vV | sed -n 's/^host: //p')
build() {
  env -u CARGO_ENCODED_RUSTFLAGS RUSTFLAGS="$1" cargo build --profile ci \
    -p tcontract-kernel --no-default-features --target "$target" \
    ${2:+--features "$2"} 2>&1
}
OPT=assume-target-is-the-build-host
for flags in "-C target-feature=+avx2,+fma" "-C target-feature=+avx512f" "-C target-cpu=x86-64-v3"; do
  echo "== [$flags] without std, without opt-in: must FAIL with the message"
  out=$(build "$flags"); rc=$?
  if [ $rc -eq 0 ]; then echo "$out" | tail -5; echo "FAIL: build succeeded, the guard did not fire"; exit 1; fi
  echo "$out" | grep -q "$OPT" || { echo "$out" | tail -20; echo "FAIL: error does not name the opt-in feature"; exit 1; }
  echo "$out" | grep -m1 "^error: tcontract-kernel without"
  echo "== [$flags] with --features $OPT: must SUCCEED"
  out=$(build "$flags" "$OPT"); rc=$?
  [ $rc -eq 0 ] || { echo "$out" | tail -20; echo "FAIL: opt-in did not silence the guard"; exit 1; }
done
echo "== baseline (no flags), no opt-in: must SUCCEED"
build "" >/dev/null || { echo "FAIL: baseline no-std build broke"; exit 1; }
echo "PASS"
