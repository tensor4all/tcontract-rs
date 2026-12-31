# One-item serial GEMM public entry (#297)

## Context and design

Issue [#297](https://github.com/tensor4all/tcontract-rs/issues/297): tenferro-cpu's
`src/contraction/l1.rs` (at tenferro-rs `6fe6ba0`, lines 86–96 and 304–454) carries a
copy of tcontract's `strategy::small_gemm::matmul` (private in tcontract) plus a
mirrored scheduling decision (`classify_direct`) and a direct faer `Par::Seq` call.
A drift in tcontract's kernel would silently diverge from tenferro's copy. tenferro
wants a cheap public entry that runs the plan for one item on compact column-major
operands serially in today's operation order (no FMA, optional trailing alpha), or
says the plan is of another kind, with no allocation and no new dispatch per call,
and benchmark rows for `N = 2..=16` for `f64` and `c64` at most 3 % slower than the copy.

Choices and reasons:

- Two-piece API on `Plan<T>`: `Plan::serial_one_item(&self, exec: &Exec<'_>) -> Option<SerialOneItem<T>>`
  classifies on an `Exec` once (where tenferro's `fill` already has `exec`), and the
  small `Copy` handle's `execute_into(&self, alpha, a, b, d) -> bool` needs no `Exec`
  on warm hits. Classification delegates to `FaerPlan`'s own `decision` on the
  `batch_budget`-narrowed budget and checks `decision.lanes == 1` and (for
  `SmallGemm::General`) `!carries_team || decision.item_threads == 1`, so the direct
  route runs exactly the branch `FaerPlan::run` runs on `exec` for that item instead
  of mirroring it in another crate. Fixed-size `SmallGemm::Kernel` is serial on the
  calling thread for one item regardless of budget/policy.
- Eligibility checks the validated `Problem` layouts are rank-2 compact column-major
  at offset zero with positive extents matching the faer plan's fused strides, and
  declines `op_D = Conjugate` (`conj_d`) plans (`None` -> general entry). This keeps
  `execute_into` free of any output-conjugation branch and exact for tenferro's
  `dot_general` requests.
- `SerialOneItem<T>` stores a typed safe `fn(&[T], &[T], &mut [T], T)` kernel pointer
  selected once at classification from `N` and `(conj_a, conj_b)` const-generic
  monomorphized `#[inline(never)]` wrappers, or `None` for the general faer route
  (whose call goes straight to `matmul_with_conj` via `Sealed::matmul`). A function
  pointer dispatch avoids inlining four unrolled N² kernel bodies plus a faer call
  into one large `match` function (which measured 10–65 % slower than the copy from
  register pressure, runtime-conj masks and SLP cross-output over-stitching), and
  const `conj` avoids per-element `if conj` merges while keeping the exact IEEE
  expression tree (`s = am[0][i]*bm[j][0]; s = s + ...; if alpha != 1 { s = alpha*s }`).
- The fixed-size body lives in `strategy::small_gemm::matmul_compact` (slice-indexed
  compact column-major form of `matmul`, same arithmetic expression tree) and is
  shared by both `small_gemm::matmul`'s compact-stride branch and the new entry, so
  the plan's small-GEMM path and the public entry use one implementation. Existing
  bit-identity unit tests (`batch` SIMD vs scalar across all levels) pass unchanged;
  `Sealed::matmul` in `api/scalar.rs` gained `#[inline]` on the four concrete dtypes
  so the general faer arm inlines to one `matmul_with_conj` call like `run_direct_faer`.
- `execute_into` passes `alpha` straight to the kernels and returns `false` without
  writing only when `a`, `b` or `d` is shorter than `m*k`, `k*n`, `m*n`. Unlike
  `Plan::execute_into`, `alpha == 0` still evaluates `alpha * s` (documented in rustdoc;
  tenferro's L1 direct path already guards `alpha != 0` itself). This removes an extra
  branch per call that `run_direct_small` / `run_direct_faer` do not execute.
- Downstream landing order (outside this repo): `cpueinsum::BinaryPlan` wraps
  `tcontract::Plan` privately without `Deref` or an accessor, so `cpueinsum` will
  need a small forwarding method (after a tcontract release, which is approved
  separately) before tenferro can delete its copy. Not done here.

## Predeclared performance protocol

Recorded before any formal benchmark run of the candidate (the commit that
introduces this section is the candidate commit; resolved via
`git log -1 --format=%H -- docs/worklogs/2026-12-30-serial-one-item.md` and recorded
in the run manifest produced by command, never typed from memory):

- Candidate tcontract base commit: `880567eea82b7b2af40bde8857eade195a085a14`
  (worktree branch base). Candidate commit: the commit introducing this section
  (clean worktree at benchmark build time). Reference `copy` source: tenferro-rs
  `6fe6ba0` `crates/tenferro-cpu/src/contraction/l1.rs` (lines 86–96, 304–454) as
  adapted into `benchmarks/benchmarks/tcontract/serial_one_item/serial_one_item.rs`.
- Benchmark source: `serial_one_item` in `tcontract-bench`, both arms in one binary.
- Build profile and flags: `cargo build --release -p tcontract-bench --bin serial_one_item`
  with `CARGO_TARGET_DIR=target/bench-native` (fresh native release build directory),
  `CARGO_BUILD_JOBS=16` and `RUSTFLAGS="-C target-cpu=native"` applied identically to
  every crate and both arms (native binary measured only on the build host).
- Hardware and affinity: local host `helium` (AMD EPYC 9575F 64-Core Processor, 128
  logical CPUs, 8 physical cores per L3 domain), which is **not** the issue's `evo2`.
  Measured CPU set chosen by `benchmarks/scripts/idle_cpus.py` inside one L3 domain
  (1 logical CPU per physical core, 1T serial measurement pinned to 1 physical CPU);
  agent process and other tool work pinned to a different L3 domain (observer cores)
  before the runs. Every measurement goes through `benchmarks/scripts/pinned.sh <CPU>
  -- <binary>`, which pins with `taskset` and requires pre/post 3 s idle gates at
  busy fraction <= 0.05 on the CPU and its SMT siblings (up to 3 attempts, exit 75 if
  no valid window; a gate failure from the binary is exit 1, never retried by
  `pinned.sh`). No build, test, edit or commit happens in any measured repository
  while a benchmark is in flight. Local Slurm `srun` was probed and refused plain
  jobs (`Requested node configuration is not available`), so `pinned.sh` is used directly.
- Thread and provider settings: 1 thread (`Exec::serial()`, budget 1, faer `Par::Seq`
  or scalar small kernel); binary asserts `RAYON_NUM_THREADS`, `OMP_NUM_THREADS` and
  `OPENBLAS_NUM_THREADS` are unset or `1` and prints its effective `Cpus_allowed_list`.
  `evo2` (AMD Ryzen AI MAX+ 395) has no SSH configuration or DNS resolution from
  `helium`: rows on `evo2` are **not measured** here and must be measured on `evo2`
  with the exact command below if `evo2` rows are required for merge.
- Complete case list: `N` = every integer `2..=16` (15 sizes) x dtypes `{f64, c64}`
  = 30 rows, `N x N * N x N` compact column-major, `alpha = 1.0`, `beta = 0` overwrite,
  non-conjugated `(false, false)` runtime `conj` flags (`black_box` so LLVM cannot
  fold them away on only one arm), route classification precomputed once per case
  outside the timed loop for both arms (as in tenferro's cached `Entry`).
- Priming and repetition policy: wall-time priming of **1500 ms per arm per case**
  (identical on both arms), followed by **9** interleaved paired sample windows per
  arm (alternating arm order each window index), each window sized by a pre-timing
  calibration to ~20 ms of wall time (at least 20,000 calls). Allocation counts are
  taken after timing over 4,096 warm calls per arm with the counting allocator.
- Comparison statistic and acceptance threshold:
  - Primary statistic per row: `ratio_med` = median(ns/call of `tcontract`) divided by
    median(ns/call of `copy`) over the 9 windows. `ratio_min` (ratio of best windows)
    and `plan_slices_ns` are reported beside it.
  - Primary gate (issue's `<= 3 %`): `ratio_med <= 1.03` for **all 30 rows**, with zero
    allocations (`tcontract_allocs == 0`) on all 30 rows and preflight correctness
    (exact known 2x2 value, bitwise equality of both arms with `plan.execute_into`
    on `Exec::serial()` for `alpha` in `{1.0, 0.75}` across all 30 rows, `max_abs_diff
    == 0`). Run via `--gate` which exits non-zero if any row fails.
  - Host-noise validity gate: an `--aa` run (`copy` vs `copy` through the identical
    harness and warm-up on the same pinned core) must have median of the 30
    `ratio_med` values within `[0.98, 1.02]` and maximum row `ratio_med` <= 1.05.
    If `--aa` or `pinned.sh` fails its validity gate, classify the paired run
    **INCONCLUSIVE** and rerun the complete `--aa` and `pair` suite under the same
    protocol — never selectively retry or omit individual cases. Report all measured
    rows, both complete `pair` runs and the `--aa` run, and the run-1 vs run-2 spread
    of `copy_ns` and `tcontract_ns`.

Reproduction commands on a target host (run from repo root; on `evo2` use
`evo2-zen5-16c`'s 1T core `1` with observer on `8-15,24-31` per its profile YAML):

```bash
python3 benchmarks/scripts/idle_cpus.py pick 1 --seconds 3
# Pin agent/observer processes off the measured core and its SMT sibling first.
CARGO_TARGET_DIR=target/bench-native CARGO_BUILD_JOBS=16 RUSTFLAGS="-C target-cpu=native" \
  cargo build --release -p tcontract-bench --bin serial_one_item
benchmarks/scripts/pinned.sh <CPU> -- ./target/bench-native/release/serial_one_item --gate
benchmarks/scripts/pinned.sh <CPU> -- ./target/bench-native/release/serial_one_item --aa
benchmarks/scripts/pinned.sh <CPU> -- ./target/bench-native/release/serial_one_item --gate
```

## Results and verification conclusions

Recorded after the runs (protocol section above left unchanged).

### Harness iterations before the accepted runs

The library code was identical across all candidate commits below (`git diff d3e9ade..a733144
-- crates/` is empty); only the benchmark harness and its flush were fixed:

1. `d3e9adeb02c428c9a0f65158c22b34e9d4e5a086` (introduced the predeclared protocol above):
   first `--gate` run via `pinned.sh` exited 1, and `pinned.sh` discarded its temp stdout
   file because the binary exited non-zero (`std::process::exit(1)` had also skipped Rust's
   buffered `stdout` flush). No rows were recoverable from that attempt; it is recorded here
   and never counted as evidence.
2. `39c694369d69dd3f166da9478ca2bfa7ee587822` (added `stdout().flush()` before `exit(1)`):
   re-ran complete `pair` (1500 ms priming, pinned on CPU 8, `pinned.sh` idle before/after
   attempt 1) and `--aa`. The `pair` failed the primary 1.03 gate (max `ratio_med` 1.1675 on
   f64-8) and the `--aa` (`copy` vs `copy` through two separate destination `Vec`s and
   separate closure call sites) failed the predeclared A/A validity gate: max row
   `ratio_med` **1.0767** on f64-13 (> predeclared 1.05) and f64-6 A/A 1.0408. By the
   predeclared protocol this pair is classified **INCONCLUSIVE** and retained as discarded
   evidence (`pair1.csv`/`aa1.csv` from 2026-12-30 15:22-15:33). Cause: the two arms wrote
   different destination `Vec` allocations (different 4KB page-offset / L1-set aliasing
   against shared `a`/`b`) and ran through separate closure call sites.
3. `c18598f088e0b59717b572b15e1a634a78697d95` plus fixup
   `a7331446c5a353e6e266e813a3e3d963a3259c47` (candidate commit for accepted runs):
   harness-only change so both arms write ONE shared destination slice and run through
   ONE `time_window` monomorphization / closure body with an `arm` selector, while bitwise
   preflight still compares separate buffers. `pinned.sh` was invoked without `--gate`
   (so `pinned.sh` keeps and prints stdout on exit 0) and the exact predeclared gate
   predicate (`ratio_med <= 1.03` on all 30 rows, `tcontract_allocs == 0`) was evaluated on
   the emitted CSVs by a Python script.

### Accepted runs on `helium` (NOT `evo2`)

- Timed candidate commit: `a7331446c5a353e6e266e813a3e3d963a3259c47` (clean worktree
  at build; the exact commit whose source was built and timed, identified by the
  binary SHA-256 below). Base commit `880567eea82b7b2af40bde8857eade195a085a14`;
  benchmark source `benchmarks/benchmarks/tcontract/serial_one_item/serial_one_item.rs`
  at that commit. The binary was not rebuilt at later commits and was not rerun for
  this worklog correction.
- Source delta from `a733144` through review head
  `a5ff26eab2e31f07f90c7a5f1657bc5b17477b25` (the head is not byte-identical to the
  timed commit): `git diff
  a7331446c5a353e6e266e813a3e3d963a3259c47..a5ff26eab2e31f07f90c7a5f1657bc5b17477b25
  -- crates/` is non-empty and contains:
  - `982db42` (comment-only): doc-comment changes in
    `crates/tcontract/src/plan/serial.rs`, `crates/tcontract/src/strategy/faer.rs` and
    a test comment in `crates/tcontract/tests/serial_one_item.rs` (`git diff
    a733144..982db42 -- crates/` is limited to those comments).
  - `20c463e` (test-only): pool-worker warm-up added in
    `crates/tcontract/tests/serial_one_item_alloc.rs` before the allocation-counting
    windows; no library or benchmark source change.
  - `a5ff26e` (classifier logic, tests and docs): in `Plan::serial_one_item`
    (`crates/tcontract/src/plan/serial.rs`) the fused-stride comparisons on `g.as_`,
    `g.bs`, `g.ds` are guarded per axis by `g.m > 1`, `g.k > 1` and `g.n > 1` (extent-1
    axes only index element 0, so compact extent-1 layouts are now accepted), while
    the `Layout::matches` compact column-major stride and offset-zero checks are
    unchanged. It also updates allocation and safety wording in `serial.rs`
    comments, extends `crates/tcontract/tests/serial_one_item.rs`, and updates the
    changelog, `docs/architecture.md` and `benchmarks/README.md`. Outside `crates/`,
    the benchmark source `serial_one_item.rs` changes only in `e5930b3` (angle
    brackets around a doc-comment URL; no benchmark logic or shape change).
- Why the `a733144` benchmark evidence remains applicable to `a5ff26e`: every
  measured row is square `N = 2..=16` (`m = n = k = N` in `{2, ..., 16}` for `f64` and
  `c64`), so all three extents are greater than one. On every measured row all three
  `extent > 1` guards in the new predicate are true, so it reduces to the old
  `g.as_ == (1, ms) && g.bs == (1, ks) && g.ds == (1, ms)` condition: the old and new
  fused-stride predicates are logically equivalent on every measured shape and
  classify all 30 rows identically. The newly accepted extent-1 shapes have no
  benchmark rows, and the executable bodies of `execute_into` and its kernels are
  unchanged between `a733144` and `a5ff26e`. Earlier, `git diff d3e9ade..a733144
  -- crates/` is empty.
- Binary SHA-256: `476503fa85bd14e0e763bd98484083c7f0569d14bf879e7e316cd7eaf237ea42`
  (built in fresh `target/bench-297-r4` with `RUSTFLAGS="-C target-cpu=native"`, `cargo build
  --release -p tcontract-bench --bin serial_one_item`, `CARGO_BUILD_JOBS=16`, rustc 1.99.1).
- Host and placement: `helium`, AMD EPYC 9575F 64-Core Processor, `schedutil` governor;
  measured physical CPU `8` (`Cpus_allowed_list` = `8`, SMT sibling `72`); L3 domain
  `8-15,72-79`; observer/agent processes pinned to `16-23,80-87` (a different L3 domain).
  Thread budget 1 (`Exec::serial()`, faer `Par::Seq`); run order `pair1` (15:31:21 +08:00),
  `--aa` (~15:33), `pair2` (~15:35), separated by complete runs on the same cores. All three
  runs passed `pinned.sh` 3 s pre/post idle gates (CPU 8 and sibling 72 `busy=0.000` before
  and after) on attempt 1 (no discarded/retried `pinned.sh` windows). Priming 1500 ms per arm
  per case, 9 windows per arm. Every preflight check passed (known 2x2 exact value; bitwise
  equality of both arms with `plan.execute_into` on `Exec::serial()` for `alpha` in
  `{1.0, 0.75}` on all N; `max_abs_diff(copy,new) = 0.000e0`).

Primary results (every case, no omissions):

- `pair1`: 30 rows, max `ratio_med` **1.0200** (row `c64,6`, +2.00 %; <= 1.03 gate),
  max `ratio_min` 1.0207, geomean of `ratio_med` **0.9375**, max `tcontract_allocs` 0.
- `pair2`: 30 rows, max `ratio_med` **1.0094** (row `f64,5`, +0.94 %; <= 1.03 gate),
  max `ratio_min` 1.0121, geomean of `ratio_med` **0.9368**, max `tcontract_allocs` 0.
- `aa` (`copy` vs `copy`): median of 30 `ratio_med` = **1.0000** (in `[0.98, 1.02]`),
  max row `ratio_med` = **1.0378** (`c64,2`, <= 1.05), min/max of `ratio_min`
  `[0.9972, 1.0039]` -> predeclared A/A validity gate **PASS**.
- Run-1 vs run-2 spread of `copy_ns`: median relative difference **0.67 %**; one outlier
  on `f64,11` where `copy` measured 86.22 ns in `pair2` vs 74.19 ns in `pair1` (`pair2`
  `ratio_med` 0.8229 there; `pair1` `ratio_med` 1.0041). Retained as measured, not excluded.

Complete 30-row table (generated by script from the run CSVs; every `tcontract` and `copy` allocation count is 0.0000 in all three runs):

| dtype | N | kind | pair1 copy ns | pair1 tc ns | pair1 ratio | pair2 copy ns | pair2 tc ns | pair2 ratio |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| f64 | 2 | small-2 | 2.56 | 1.82 | 0.7098 | 2.55 | 1.80 | 0.7038 |
| c64 | 2 | small-2 | 4.50 | 3.22 | 0.7163 | 4.60 | 3.24 | 0.7048 |
| f64 | 3 | small-3 | 3.53 | 2.86 | 0.8092 | 3.53 | 2.83 | 0.8008 |
| c64 | 3 | small-3 | 15.17 | 10.55 | 0.6954 | 15.15 | 10.55 | 0.6963 |
| f64 | 4 | small-4 | 5.28 | 4.90 | 0.9279 | 5.32 | 4.90 | 0.9222 |
| c64 | 4 | general | 28.34 | 27.40 | 0.9666 | 29.39 | 27.32 | 0.9294 |
| f64 | 5 | small-5 | 21.96 | 19.44 | 0.8852 | 19.12 | 19.30 | 1.0094 |
| c64 | 5 | general | 52.82 | 52.64 | 0.9968 | 53.88 | 51.17 | 0.9498 |
| f64 | 6 | general | 31.08 | 27.28 | 0.8778 | 28.56 | 27.20 | 0.9523 |
| c64 | 6 | general | 63.23 | 64.50 | 1.0200 | 64.22 | 62.09 | 0.9668 |
| f64 | 7 | general | 31.41 | 28.38 | 0.9035 | 29.61 | 28.14 | 0.9502 |
| c64 | 7 | general | 92.98 | 91.49 | 0.9840 | 93.06 | 91.72 | 0.9856 |
| f64 | 8 | general | 34.41 | 31.67 | 0.9206 | 32.58 | 31.35 | 0.9625 |
| c64 | 8 | general | 110.94 | 108.52 | 0.9781 | 110.53 | 108.75 | 0.9840 |
| f64 | 9 | general | 57.24 | 57.37 | 1.0024 | 56.77 | 55.84 | 0.9836 |
| c64 | 9 | general | 177.08 | 175.39 | 0.9904 | 176.01 | 175.36 | 0.9963 |
| f64 | 10 | general | 63.83 | 64.60 | 1.0120 | 62.84 | 61.22 | 0.9743 |
| c64 | 10 | general | 209.32 | 207.50 | 0.9913 | 209.67 | 207.67 | 0.9904 |
| f64 | 11 | general | 74.19 | 74.49 | 1.0041 | 86.22 | 70.96 | 0.8229 |
| c64 | 11 | general | 288.84 | 287.13 | 0.9941 | 289.67 | 287.39 | 0.9921 |
| f64 | 12 | general | 80.16 | 78.54 | 0.9798 | 79.21 | 78.38 | 0.9895 |
| c64 | 12 | general | 331.39 | 329.80 | 0.9952 | 331.80 | 329.38 | 0.9927 |
| f64 | 13 | general | 107.92 | 105.21 | 0.9749 | 107.21 | 107.51 | 1.0027 |
| c64 | 13 | general | 479.99 | 478.91 | 0.9977 | 480.61 | 479.39 | 0.9975 |
| f64 | 14 | general | 118.36 | 116.66 | 0.9856 | 117.73 | 118.60 | 1.0074 |
| c64 | 14 | general | 544.13 | 543.36 | 0.9986 | 544.55 | 542.86 | 0.9969 |
| f64 | 15 | general | 129.62 | 127.02 | 0.9799 | 128.37 | 128.90 | 1.0041 |
| c64 | 15 | general | 699.47 | 696.96 | 0.9964 | 698.97 | 697.54 | 0.9980 |
| f64 | 16 | general | 141.25 | 139.04 | 0.9844 | 140.29 | 139.93 | 0.9974 |
| c64 | 16 | general | 779.22 | 777.12 | 0.9973 | 778.31 | 776.91 | 0.9982 |

### Limitations and remaining constraints

- `evo2` was not measured: `helium` is an AMD EPYC 9575F and `evo2` has no SSH or DNS route
  from here. Whether these numbers hold within 3 % on `evo2` (AMD Ryzen AI MAX+ 395) is
  unverified and must be checked on `evo2` before tenferro deletes its copy. Run commands
  above on `evo2` (1T core 1, observer on `8-15,24-31` per `evo2-zen5-16c`).
- Primary rows use `alpha = 1.0` (the optional trailing-alpha multiply skipped); non-unit
  `alpha` is verified bitwise on every N in preflight, not timed in the 30-row table.
- Existing `tcontract` paths are unchanged in behavior and bit-identical (all `small_gemm`
  bit-identity tests pass); `small_gemm::matmul`'s compact-stride branch now delegates to
  `matmul_compact` with identical IEEE arithmetic and `Sealed::matmul` gained `#[inline]` on
  the four concrete dtypes. `overhead_smoke` and workspace/release gates run on the PR head.
