# Changelog

All notable changes to the tcontract crates are recorded here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Each crate is versioned on its own line; a section names the crates that were
released together and one tag (`vX.Y.Z`) marks the commit it was published
from. Releases before 0.13.0 are recorded in their annotated tags
(`git tag -l -n1 'v0.*'`) and release commits.

## [Unreleased]

## [0.24.0] - 2027-01-01

Released together (publish order: `t4a-cost` 0.1.1 and `tcontract-kernel` 0.18.2 first, then `tcontract-exec` 0.18.1, then `tcontract` 0.24.0). `t4a-desc` (0.1.1, doc comment only since release) and unpublished `tcontract-capi` (0.1.1), `tcontract-testkit` and `tcontract-dtype-gate` are not re-released.

- `tcontract` 0.24.0 adds a public one-item serial GEMM entry for compact column-major plans (#297, #298): `Plan::serial_one_item(&self, exec: &Exec<'_>) -> Option<SerialOneItem<T>>` classifies a single-item faer plan on `exec` (the fixed-size small-GEMM kernel on its shared compact scalar path, or a general faer GEMM that resolves to one `Par::Seq` call), returning `None` for plans of another kind or parallel single-item routes. `SerialOneItem::execute_into(&self, alpha, a, b, d) -> bool` overwrites `d[..m*n]` with `alpha * op_A(A) * op_B(B)` on compact column-major slices with no `Exec` token acquisition and no pool entry, or returns `false` without writing when a slice is too short. The fixed-size kernel path allocates nothing and calls the shared `strategy::small_gemm::matmul_compact` body (also used by `small_gemm::matmul` on compact strides) with the same IEEE operation order as before (no FMA, optional trailing `alpha * s` when `alpha != 1`). Warm general faer calls allocate nothing on x86_64 AVX2/AVX-512 native kernels, while other targets and scalars keep faer/`gemm-common`'s packing allocation residual. Unlike `Plan::execute_into`, `SerialOneItem::execute_into` still evaluates the product when `alpha == 0`, so non-finite inputs can give NaN where `Plan::execute_into` writes zeros.
- `tcontract` 0.24.0 (opt-in `xprec` feature, off by default) and `tcontract-kernel` 0.18.2: add `api::DoubleDouble` (`DType::F64x2`), a newtype over `xprec::Df64` that runs homogeneous general contractions on the portable packed CPU driver (`ref.f64x2.real.4x4`) with double-double storage, coefficients and accumulation throughout. Problems that would select the faer fusion or the batched inner product fall back to the packed route; all-batch (Hadamard) and rank-k problems, a custom kernel id or complex method, and the C ABI reject the dtype with typed errors before any write (#220, #269). `tcontract-kernel` 0.18.2 adds `ResolvedGemm::from_static_family` to bind a crate-owned static descriptor without unsealing the registry; it validates the descriptor's real/complex kind against the storage type with the same typed `SelectError` as the catalog path (`tcontract` 0.24.0 requires `tcontract-kernel` `^0.18.2`). The default dependency graph and default execution behavior are unchanged; the compatibility changes below apply to default builds.
  Compatibility: the `xprec` feature and dependency are additive, but the `Scalar` vocabulary change is not: `Scalar` drops its `Families` and `FaerGemm` supertraits (downstream `T: Scalar` generics that relied on those implied bounds must name them explicitly), the hidden public `api::FaerGemm` re-export is removed, and the feature-gated `DType::F64x2` variant breaks exhaustive downstream `DType` matches whenever feature unification enables `tcontract/xprec`.
- `tcontract-exec` 0.18.1 and `tcontract` 0.24.0: on a token minted by a persistent `threadteam::Team` (requires `threadteam` `^0.7.4`), the packed driver keeps worker buffers in the team's per-member workspace slots and packed `B` panels in per-L3-domain storage (`TeamExec::reserve`), avoiding `ArenaProvider` worker-slot checkout and warm allocations; `FusedGemmPlan` likewise runs workers on team per-member slots (#239, #277). `tcontract-exec` 0.18.1 adds `WorkspaceProvider::take_team_domains` (sealed trait), `TeamLease::{domain_of, domain_ordinals, domain_widths}`, `WorkspaceReq::member_layout`, `MemberLayout`, `ArenaProvider::worker_slots`, and `ExecError::Workspace` (`#[non_exhaustive]`), moves `ArenaProvider` to per-slot workspace locks and one-participant slot storage (#291, #293), and adds `host::bytes_per_ns` / `host::bytes_per_ns_of` (#276, #284). `tcontract` 0.24.0 requires `tcontract-exec` `^0.18.1`.
- `tcontract` 0.24.0: `Algorithm::InnerProduct` runs a fused batched-dot loop with its own `Exec`-driven thread split and streaming-rate width estimation under `BatchStrategy::Auto` (route selection is unchanged; results differ from the previous release's in summation order only, within `(k + 2) * eps * sum|a b|`) (#186, #278); adds `Plan::traffic_bytes` and `Plan::estimate_with_traffic` (#276, #284); skips unused fitted-row host detection (#290, #292); updates `strided-*` requirements to `0.19.3` (#288); and adds the `streamed_tiles` example (#289, #295).
- `tcontract` 0.24.0: the default `FaerLimit` is unbounded for every dtype (maintainer decision #304, #305): every contraction that fuses copy-free to one strided batched GEMM goes to colmat (`faer`), including `c64` products above `2^17`. Results of those `c64` products can change in the last bits because the summation order differs from the packed driver. `FaerLimit` and `PlanConfig::faer_limit` remain public and a caller-set bound still sends volumes above it to the packed driver with `Reason::AboveFaerLimit`. Known slower rows are listed in `docs/decision-log.md`: the eight evo2 8-thread `gemm_batched_n64` `c64` rows were a batch-schedule loss, fixed by #311, and the 1-thread Apple M5 Max `gemm_400x60x60` / `mps_env_chi48` rows are tracked in colmat-rs#529 (not a bound change) (#307). `batch_gemm_many_small` c64 at 1 thread is about 4 % slower per item than 0.23.0 (1058 -> 1098 ns per item on evo; 1.047 on the evo2 gate cell), a known row tracked in issue #317 for 0.24.1; the other 113 of 114 gate cells pass.
- `tcontract-exec` 0.18.1 (used by `tcontract` 0.24.0): the faer `Auto` batch schedule chooses between lanes and team by predicted time (#308, #311): when one item can use a team, it compares the lanes route (`ceil(items / lanes)` item times plus one dispatch) with the team route (`items` times one item at its team width plus a dispatch per item), using the same item-time model as the team width choice and the token's measured dispatch cost; ties keep the team route. No public API, bound or tolerance changes, and results are unchanged bitwise. The schedule changes for other dtypes and sizes too (for example `c64` 64^3 batches of 16, 32 and 64 at 8 threads take lanes while 12 items keep the team, and on `aarch64-apple` at 4 threads the 16, 32 and 64 batches take lanes); single-route cases keep their previous route. `tcontract` 0.23.0 also gets this schedule when it resolves `tcontract-exec` 0.18.1. The meaning of `BatchQuery::outer_only_when_item_serial` changes accordingly; its signature does not.
- `tcontract` 0.24.0: add four guarded internal fast paths in the `plan` execution path for memory-bandwidth-bound and shallow-`K` / rank-1 contractions (no public API or ABI change; explicit-packed, ISA-pinned, and `Plan::new_with_selector` plans bypass the GEMV/outer fast paths and NT slab write-back, keeping the five-loop packed driver and selected kernel) (#299, #310, #312): direct copy-free AVX-512F Tensor-GEMV for `m == 1` or `n == 1` shapes (`driver/gemv.rs`), unit-stride-`H` batch-inner GEMV in the faer strategy (`strategy/faer.rs`), non-temporal `k == 1` outer-product streaming (`driver/outer.rs`) plus `(1, p)` column-split orientation for tiny-row panels (`plan/orientation.rs`), and L1-staged 64-byte-aligned multi-column non-temporal slab write-back in the packed driver (`driver/tile.rs`). The AVX-512F f64/c64 fast paths (`driver/gemv.rs`, `strategy/faer.rs` `batch_inner_gemv`, `driver/outer.rs`, with masked AVX-512F AXPY tails) are bitwise deterministic across thread counts (4T == 1T) but match `PlanConfig::packed()` only within floating-point rounding tolerance; the NT slab write-back and `explicit_packed` / pinned-ISA plans keep bitwise parity.
- `tcontract` 0.24.0: the AVX-512F `k == 1` outer-product path (`driver/outer.rs`) computes `(a * b) * alpha`, as the packed driver does, instead of folding `alpha` into one operand first (#314). With finite inputs and a finite result the folded product could overflow to infinity or underflow to zero (`a = 2^-1022`, `b = 2^1023`, `alpha = 2` gave infinity instead of 4). For `c64` the vector body no longer uses FMA, so it does the same arithmetic as the scalar alignment prefix and tail. Bitwise equality with the packed driver is not promised.
- `tcontract` 0.24.0: the AVX-512F `k == 1` outer-product path now requires a contiguous inner axis of at least 32 elements (was 16) and uses non-temporal stores only when the output is at least 64 MiB and exceeds the L3 capacity of the active threads' cores (was any output >= 32 MiB regardless of thread count). Rank-1 outer products with a 16-element inner axis, including 1 MiB f64 and 2 MiB c64 outputs, stay on the packed driver, which is faster there; 32 MiB outputs that fit the active L3 (including `outer_nt` f64 at 8 threads) use regular stores. Results are unchanged (#315, #316).
- `tcontract` 0.24.0: the persistent-team packed route keeps the planner's `pm x pn` grid when a domain has more participants than whole `MR` row panels (#306): such calls stay on the team route and run the planner's grid there instead of taking the provider route, and the same underfill check covers a multi-domain call with opt-in `DynamicTiles`, which falls back to the static domain row-strip grid. No arithmetic changes.
- `t4a-cost` 0.1.1: adds `ItemFit::item_time_with_bounds` (#215, #276, #284) and reads x86_64 Linux `CpuClass` from CPUID and `/sys/devices/system/cpu/online` with `/proc/cpuinfo` fallback (#290, #292). `tcontract-exec` 0.18.1 and `tcontract` 0.24.0 require `t4a-cost` `^0.1.1`.

## [0.23.0] - 2026-12-20

Published from tag `v0.23.0` (`c773b3c06`).

- `tcontract-exec` 0.18.0 and `tcontract` 0.23.0 adopt the `threadteam` 0.7, `colmat` (`faer`) 0.37 and `strided-*` 0.19 release lines (#271, #272). `tcontract` requires `tcontract-exec` `^0.18.0`. The `Exec` and `Team` types from `threadteam` 0.6 and 0.7 are distinct; downstream callers must use 0.7 to pass these types across the API boundary.
- `t4a-desc` 0.1.1 (tag `v0.1.1`, `49e39d2c9`): add the checked, dependency-free `BlockSparseDesc` and `BlockSparseError` for cuTENSOR-style block-sparse layouts (#265, #267).
- `tcontract-kernel` 0.18.1 (tag `tcontract-kernel-v0.18.1`, `b2fcdb79b`): list only enabled dtypes in `Registry::select`'s error path (#254, #255, #260).

## [0.22.0] - 2026-12-12

- `tcontract-exec` 0.17.0: move `faer` (`package = "colmat"`) `0.35.0` -> `0.36.0` (minor bump: `colmat::Par` crosses `tcontract_exec::with_faer_par`, so downstream callers resolve one `colmat` identity). No source changes.
- `tcontract` 0.22.0: move `faer` (`package = "colmat"`) `0.35.0` -> `0.36.0` and require `tcontract-exec` `^0.17.0` (minor bump so downstream consumers resolve one `colmat` 0.36 stack). No source changes; `tcontract-kernel` (0.18.0), `t4a-cost` (0.1.0), `t4a-desc` (0.1.0), and unpublished `tcontract-capi` (0.1.1) are unchanged.

## [0.21.0] - 2026-12-11

Published from tag `v0.21.0` (`d756a213d`).

- `colmat` 0.35 train: `faer` (`package = "colmat"`) moves `0.34.0` -> `0.35.0` (`colmat-traits` `0.25.0` -> `0.26.0`). Released as `tcontract-exec` 0.16.0 and `tcontract` 0.21.0 (minor bumps: `colmat::Par` is public in `tcontract_exec::with_faer_par`, and `tcontract` requires `tcontract-exec` `^0.16`, so downstream consumers resolve one `colmat` release). No source changes; `tcontract-kernel` does not depend on `colmat` and is not re-released here.

## [0.20.0] - 2026-12-06

Published from tag `v0.20.0` (`886ccee6b`).

- `tcontract-kernel` 0.18.0 and `tcontract` 0.20.0 (publish #245: the `dtype-*` features now also gate `tcontract`'s elementwise strategy and the induced-complex dispatch in `tcontract-kernel`'s registry; default builds are unchanged). Minor bumps: `tcontract` requires `tcontract-kernel` `^0.18`, and kernel types are public in `tcontract`, so consumers must resolve one kernel release. `tcontract-exec` 0.15.0 is unchanged in `src/` and is not re-released.

## [0.19.0] - 2026-12-05

Published from tag `v0.19.0` (`0f6a63cb6`).

- strided-rs 0.18 train: `strided-basic`, `strided-view`, `strided-perm` and `strided-kernel` move `0.17` -> `0.18.0` (threadteam stays `0.6`). Released as `tcontract-kernel` 0.17.0, `tcontract-exec` 0.15.0 and `tcontract` 0.19.0 (minor bumps: `StridedView` is public in `tcontract`, so consumers must resolve one strided release; kernel and exec move in step so the whole stack is one train). No source changes.

## [0.18.0] - 2026-12-05

Published from tag `v0.18.0` (`bdc14dbcc`).

- `tcontract-kernel` 0.16.0 (publishes the `dtype-f64` / `dtype-f32` / `dtype-c64` / `dtype-c32` features from #242, which gate the kernel-selection table; `default` = all four, so default builds are unchanged). `tcontract` 0.18.0 (minor bump, not a patch: `tcontract-kernel` moves `^0.15` -> `^0.16`, and kernel types are public in `tcontract`, so consumers must resolve one kernel release) forwards the same four features and requires `tcontract-kernel` `^0.16`. `tcontract-exec` 0.14.0 does not depend on `tcontract-kernel` and is not re-released.
- Consequence of the dtype features, `tcontract` 0.18.0 / `tcontract-kernel` 0.16.0: a dependent that sets `default-features = false` on `tcontract` or `tcontract-kernel` now builds with no dtype kernel families (selecting a kernel for any dtype finds none) until it names the `dtype-*` features it needs (`dtype-c64` implies `dtype-f64`, `dtype-c32` implies `dtype-f32`). Before these releases that setting still included every family. A subset must set `default-features = false` everywhere the crate appears in its dependency graph. Builds that keep default features are unchanged.

## [0.17.0] - 2026-12-04

Published from tag `v0.17.0` (`0e3c8edfa`).

- `tcontract` 0.17.0 (version bump only; publishes #240, `PlanReport::small_gemm`, on top of 0.16.0). Other crates are unchanged.

## [0.16.0] - 2026-12-02

Published from tag `v0.16.0` (`5080ef313`).

- `tcontract` 0.16.0 (version bump only; publishes #233-#235 on top of 0.15.0). Other crates are unchanged.
- `tcontract-kernel` 0.15.0 (version bump only; publishes `writeback_masked` / `TileMask` from #233, which `tcontract` 0.16.0 needs). `tcontract-exec` 0.14.0 is byte-identical in `src/` and is not re-released.

## [0.15.0] - 2026-11-30

Released: `tcontract` 0.15.0 only. It also carries #225 (merged after the 0.14.0 tag, below). `t4a-desc` 0.1.0, `tcontract-kernel` 0.14.0 and
`tcontract-exec` 0.14.0 do not depend on strided-rs and are unchanged, so they are
not re-released; `tcontract` 0.15.0 keeps depending on them at `0.14.0`.

### Changed — `tcontract`: strided-rs 0.17.0 (#229)

- `strided-basic` and `strided-view` move from 0.15 / 0.8 to `0.17.0`
  (`strided-perm` and `strided-kernel` in the workspace table likewise). The
  strided-rs train is one version per crate, so a consumer shares one
  `StridedView` type; `tcontract` 0.14.0 pinned 0.15 and would have forced two
  trains next to tenferro. `strided 0.17.0` carries the stride-0 inner-loop fix
  (strided-rs#533): measured in tenferro-rs#2792, a rank-0 broadcast into
  `[1048576]` goes 1278.5 -> 86.6 us and a `select` with a stride-0 operand
  44.7 -> 12.1 us.
- No behavioural change in this repository: the full test suite (940 tests in the
  workspace, 389 in the `tcontract` release run) passes unchanged, no golden value moved, on
  strided 0.17. The version is a minor bump because strided types are in
  `tcontract`'s public API.

### Changed — `tcontract`: the tiny square kernels run across the batch (tenferro-rs#2745, #225)

- The fixed-size kernels now run several items of a batch per SIMD register
  for `f64` and `c64` (`2x2`, `3x3`), and for `f64` also `4x4` and `5x5`
  (previously the general route). Back-to-back matrices are read and written
  through register transposes; other layouts gather lane by lane. Dispatch is
  `pulp` at run time (256-bit level on x86-64, `Arch::new()` elsewhere), never
  the build target. The result is bit-identical to the scalar fixed-size
  kernel on every dispatch level: separate multiply and add (no FMA), the same
  operation order per item. No API change. Merged after the 0.14.0 tag; first released
  in 0.15.0.

## [0.14.0] - 2026-11-29

Released together: `t4a-desc` 0.1.0 (first release, published first), `tcontract-kernel` 0.14.0 (was 0.3.1; versions realigned with
the other crates), `tcontract-exec` 0.14.0 and `tcontract` 0.14.0. Not released
here: `t4a-cost` (no change since 0.1.0). This is **not a memory fix alone**: it
carries three independent changes merged since 0.13.0 (#222, #216, #223), listed
below. `tcontract` 0.14.0 depends on `t4a-desc` 0.1.0, so `t4a-desc` is published
before it. `tenferro` reaches all of it by moving its
`tcontract-exec = "0.13.0"` requirement to `"0.14.0"`.

### Added — `t4a-desc` 0.1.0 (new crate)

- Device-neutral kernel descriptors with no dependency: `ScalarKind` and the
  validated grouped-GEMM job list `gemm::GemmBatch` (`gemm::GemmJob`,
  `gemm::Trans`, `gemm::GemmOps`) in NVIDIA's grouped-GEMM model, with its cuBLAS
  groups and strided runs computed once (#209). `tcontract` consumes it through
  `FusedGemmPlan`.

### Changed — `tcontract`, `tcontract-kernel`: carry-delta `ScatterMap` (#222, tenferro-rs#2742)

- A plan used to keep one `i64` for every element of every scatter role, so a
  plan with large free groups retained 0.4-7 GiB; it now keeps a carry-delta
  `ScatterMap` instead, a table that no longer grows with the element count. The
  CPU plan cache that held 21.89 GiB at a 24 GiB bound in tenferro-rs#2742 held
  0.81 GiB at a 1 GiB bound.

### Added — `tcontract`, `tcontract-exec`: fused grouped-GEMM route (#216, #208)

- `FusedGemmPlan<T>` prepares a grouped-GEMM batch once and runs all its jobs in
  one barrier-free traversal, with `ExecutionRoute::FusedTiles` and
  `Error::Gemm` (both enums `#[non_exhaustive]`); `tcontract-exec` only gains a
  doc-comment note that this route refuses `item_threads > 1`.

### Changed — `tcontract`: fixed-size 2x2/3x3 batched products (#223, tenferro-rs#2745)

- A faer-route batch whose fused `m = n = k` is 2 or 3 now runs an allocation-free
  fixed-size kernel (c64, one core: 2x2 67.2 -> 11.3 ns, 3x3 76.6 -> 47.9 ns per
  product); the route report and API are unchanged.

## [0.13.0] - 2026-11-20

Released together: `t4a-cost` 0.1.0 (first release), `tcontract-exec` 0.13.0 and
`tcontract` 0.13.0. Not released here: `tcontract-kernel` 0.3.1 (unchanged since
its release; this cycle only moved its inline test modules out of `src`),
`t4a-desc` 0.1.0 (no dependent in the workspace yet), and `tcontract-capi` /
`tcontract-testkit` (not published).

### Breaking — dependency train: threadteam 0.6, strided 0.15, colmat 0.34

A `threadteam::Exec` token is a parameter of every fan-out entry here, and
`colmat`'s `Par` appears in `tcontract_exec::with_faer_par`, so moving either to
another 0.x minor breaks callers that carry a token across this boundary: this
is a 0.x minor bump of both crates, the rule that already made the 0.32 and 0.33
moves 0.11.0 and 0.12.0.

- `threadteam` 0.6, `strided-basic`/`-perm`/`-kernel` 0.15, `strided-view` 0.8.1.
- The faer strategy's dependency is now published as `colmat` 0.34 (same crate,
  new package name). No source change beyond the requirement.

### Added

- `t4a-cost` 0.1.0: `host::CpuClass` (the CPU class an offline-fitted row is
  keyed by, with `CpuClass::detect()`), `ItemTime` (a provider's time for one
  item at a width) and `ItemFit` (the generic fitted row behind it). It has no
  dependency and no scheduler, pool or scratch type (#205), so libraries can
  share a cost model without depending on each other.
- `tcontract-exec` re-exports `host::CpuClass` and `ItemTime` from `t4a-cost`,
  so its own API and doctests keep resolving.
- `tcontract` 0.13.0: `Plan::execution_width(&Exec, budget, alpha, OutputContract)`
  reports the participants the resolved plan occupies on a lane, answering from
  the same decisions execution takes (#176).
- `tcontract-exec` 0.13.0: a batch query may carry an `ItemTime`, so a provider
  whose parallel kernel does not scale by ideal division states its own time; a
  query without one decides exactly as before.

### Changed

- The faer strategy chooses the item width on a host class with a fitted row
  from the argmin of faer's time at a width, in rounds of the kernel's largest
  task, and keeps width one unless the predicted gain clears the row's own error
  margin. Other hosts keep the ideal-division rule, so a large single GEMM keeps
  its team speed-up where nothing was measured. The f64 row ships on the fitted
  classes in this release (#194, #203, #207).

### Fixed

- The faer item width is resolved on the budget execution actually leaves faer,
  so a plan with a non-default `WorkModel` no longer reports lanes that never
  run (#176).
