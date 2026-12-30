# serial_one_item

Rows for `Plan::serial_one_item` (`SerialOneItem::execute_into`), added with
tensor4all/tcontract-rs#297: one-item serial execution of a compact column-major
faer `Plan` on slices, compared against the direct-replay route of tenferro-cpu's
`src/contraction/l1.rs` (`DirectReplay`, `classify_direct`, `run_direct_faer`,
`run_direct_small` at tenferro-rs `6fe6ba0`, Apache-2.0) — the copy this public
entry exists to replace.

What is measured:

- Rows: `N = 2, 3, ..., 16`, `f64` and `c64` (30 rows), square `N x N` GEMMs on
  compact column-major slices, `beta == 0` overwrite, `alpha = 1.0`.
- Two arms in one binary:
  - `copy`: the reference translation of tenferro's warm L1 direct hit (route
    cached once before timing via `classify_direct`, per-hit `match` on
    `DirectReplay` and calls to the small kernel loop or `matmul_with_conj` with
    `Par::Seq`, runtime `conj` flags and `black_box` `alpha`).
  - `tcontract`: the handle returned by `plan.serial_one_item(&exec)` on
    `Exec::serial()`, called once per iteration through `SerialOneItem::execute_into`.
- Context column `plan_slices_ns`: `Plan::execute_into` with `StridedView`/
  `StridedViewMut` on `Exec::serial()` (the general plan envelope the direct
  replay skips); not part of the ratio gate.
- Allocation columns: counted by a `#[global_allocator]` counter over 4,096 warm
  calls per arm after priming.

Before any timing the binary checks a known 2x2 integer product exactly and checks
that `copy` and `tcontract` are both bitwise equal to `plan.execute_into` on
`Exec::serial()` for every `N = 2..=16`, both dtypes, and `alpha` in `{1.0, 0.75}`.

Protocol (see `PERFORMANCE_TIPS.md` and the `tcontract-benchmark` skill):

```sh
# Clean native release build (target/bench-native keeps native artifacts separate).
CARGO_TARGET_DIR=target/bench-native CARGO_BUILD_JOBS=16 \
  RUSTFLAGS="-C target-cpu=native" cargo build --release -p tcontract-bench --bin serial_one_item

# Pick idle CPUs in one L3 domain, pin any observer/agent work off that set, then:
CPUS=$(python3 benchmarks/scripts/idle_cpus.py pick 1 --seconds 3) # or 4 for a 4-CPU set, first used at 1T
# Note: pinned.sh discards its temp stdout and exits early if the command exits non-zero,
# so run without --gate under pinned.sh and apply the ratio <= 1.03 check to the CSV,
# or pass --gate for a standalone run (no pinned.sh wrapper) to get exit code 1 on failure.
benchmarks/scripts/pinned.sh "$CPUS" -- ./target/bench-native/release/serial_one_item
benchmarks/scripts/pinned.sh "$CPUS" -- ./target/bench-native/release/serial_one_item --aa
```

Each arm is primed by wall time (`--prime-ms`, default 1500 ms) and measured in 9
interleaved alternating-order windows (`--reps`) of ~20 ms of calls each. `--gate`
exits 1 unless every row's median ratio `tcontract / copy` is at most 1.03 (at most
3% slower than the copy) and `tcontract` allocates nothing. `--aa` times `copy`
against `copy` with the same protocol to measure the A/A noise floor.

Thread count: this entry is explicitly serial per item on the calling thread
(`Par::Seq` / scalar kernel), so timing runs at 1T; multi-budget and multi-policy
classification (including 4-thread `Exec` tokens and teams) is covered by
`crates/tcontract/tests/serial_one_item.rs`.

Measurement summaries recorded from runs of this benchmark live in the linked
work log (`docs/worklogs/2026-12-30-serial-one-item.md`) and the PR's
`## Verification`, not in campaign result tables; campaign results belong to
[tcontract-benchmark](https://github.com/tensor4all/tcontract-benchmark).
