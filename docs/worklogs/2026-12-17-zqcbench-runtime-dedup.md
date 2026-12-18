# ZQCBench runtime structural dedup

Phase 2 of the ZQCBench slim work: remove the duplicated planning chain, the
`Box::leak`ed manifest strings and the runtime dead code of the manifest-driven
ZQCBench path, without changing any observable output or numeric path.

## What changed

- `benchmarks/scripts/zqcbench_seed_sync.py` emits one `name: "corpus/case"`
  field per row instead of separate `corpus` and `case` fields, and refuses a
  row whose parts are empty or contain `/`. `static_corpus.rs` was regenerated
  from the pinned corpus commit `3ef447c1591ba60eec887eed10c4929e03554a04`.
- `benchmarks/src/seed/manifest.rs` parses each row once at corpus
  construction: `Equation::split` and `parse_domains` return slices of the
  generated text, labels/domains are typed, and `Row::at(extent_of)` resolves
  any extents into a `SitePlan`. `Gemm::of`, `LabelRole::of` and `Numbers::of`
  are the one derivation of GEMM sides, roles and row numbers (the corpus's
  `derive.py` semantics, scalar and single-operand labels included).
  `SeedManifest::plan` keeps the plan-only error text verbatim.
- `Tensor.spec` is gone; `Tensor::scope_spec()` prepares a table on first use.
  A new `manifest::tests::every_tensor_scope_is_prepared` test still prepares
  all 121 tables without any environment variable.
- L1 builds `Case` values from the static slices (no `Box::leak`,
  `CallSpec`, `sized(plan, ...)`), derives sides through `Sized::gemm()`, and
  uses one `Selected`/`Selection` driver for `run` and `verify`.
  `L2::of` is `pub(super)` so verify scales a plan through `Row::at`; the
  scaled plan is asserted for both `registry` values in
  `a_scaled_plan_uses_the_l2_extents_in_verify_and_run`.
- Removed the dead `ACCEPTANCE` table, `Entry`, `selection`, `CallArgs`, the
  duplicate skip helpers, `Sized::extent_of`, `Stress::parse` and the
  `Box::leak`/`Equation::parse` helpers in `l1/call.rs`. The compile-only
  corpus shells stay, marked with one module `#![allow(dead_code)]` and an
  `// INVARIANT:` line.

## Decisions and alternatives

- The shared fixed-corpus engine shells in `zqcbench/corpus.rs` are kept:
  removing them would require splitting `tcbench/engines/{mod,run}.rs` and
  three binaries, costing more lines than it saves and leaving this phase's
  path.
- The generator still emits equation and domain strings; typed labels are
  derived once at construction instead of changing the emitted format, whose
  rustfmt layout could not be validated without running rustfmt on the corpus
  manifest.
- `Selected` carries the base seed (chosen once in `Selection::new`) so
  `verify::run_call` keeps the planned arguments. `Blocker`/`Selected` derive
  `Clone` for the same reason; the clone is metadata only.
- `verify --l2` uses a plan built by `Row::at` at the scaled extents, and a
  scaled-plan failure becomes `Blocker::NoPlan` instead of a panic.

## Verification

- The gate battery through `gate/verify_gate.sh` passed: sync (`g01`/`g02`),
  hygiene (`g03`/`g04`), clippy (`g05`), rustdoc (`g06`), the workspace
  package tests (`g07`), the zqcbench binary tests (`g08`), the reference
  vectors and release seed tests (`g09`/`g10`), the Rule 2A conformance
  (`g11`), seed-accept and capped verify at 1T/4T (`g13`–`g16`) and the run
  smoke (`g17`). `g12` (a missing fixture must fail) still expects the fixture
  indirection the rule2a phase introduces; the fixture was still vendored
  here, so `g12` is not a phase-2 gate.
- A release before/after parity capture of verify (capped, same arguments as
  g15), run (a plain and a realized row), seed-accept and seed-gen showed the
  verify CSV byte-identical, accept and gen outputs identical after removing
  timing/RSS lines, and run CSV equal on every non-timing column (including
  `base_case` and notes). The debug binary was not used for the parity
  capture: its verify spent many minutes on one realized row, so both sides
  use the release binary.
- Measured against `origin/main` after these edits: 67 files (the 66 baseline
  files plus this worklog), +30000/-1928 (baseline +29842/-1903), i.e. +158
  added lines rather than the plan's estimated -465; the typed replacement
  and the new tests are longer than the estimate, and no minification or data
  flattening was done to chase it.

## Remaining constraints

- `benchmarks/src/seed/scope.rs`, `benchmarks/benchmarks/zqcbench/seed/README.md`
  and `docs/provenance.md` are untouched (owned by other phases).
- Interfaces handed to later phases: `Tensor.table` + `Tensor::scope_spec()`,
  `Row.at`, `SitePlan.name/numbers`, `CallSpec`, `Selection`/`Selected`,
  `Realized.metadata: Vec<&'static str>`, `Realization::PlanOnly.reason:
  &'static str`, `Read.tensor/labels: &'static str` and
  `Expr::describe/Read::describe(metadata: &[&str])`.
