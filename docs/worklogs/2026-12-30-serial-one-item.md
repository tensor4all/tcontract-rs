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

To be appended after the predeclared runs complete (no selective edits to the
protocol above).
