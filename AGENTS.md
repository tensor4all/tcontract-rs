# Project guidance

Before acting, read the shared tensor4all agent rules, starting from:

```bash
gh api repos/tensor4all/tensor4all-agent-rules/contents/rules/index.md -H 'Accept: application/vnd.github.raw'
```

If the command fails, stop and say so. Use the sibling checkout
`../tensor4all-agent-rules/rules/index.md` only for work without network access.
Load only the files relevant to the task and do not vendor them here. Then read
`REPOSITORY_RULES.md`. Read `PERFORMANCE_TIPS.md` in full before implementing
or reviewing kernels, planning, caches, execution/threading code or
benchmarks, and before creating a PR that touches them. Work inside
`benchmarks/` also follows that directory's own `AGENTS.md`; where it conflicts with this file, this file and
`PERFORMANCE_TIPS.md` win for cross-cutting execution and benchmark rules.

This is a research repository, not a production tensor-algebra library. Read `README.md`, `docs/research-map.md`, `docs/experiments.md`, and `docs/provenance.md` before adding an experiment.

- Keep BLIS-style GEMM, TBLIS-style contraction and executor/FFI choices provisional until comparable measurements support a decision.
- Before timing a numerical path, check known values and reconstruction or residuals. Record the provider version, build flags, CPU, layout, dtype, shape, batch size, thread count, and timed boundary with results.
- Cite the original paper and any implementation consulted in the source file when code is written. Clearly label a port or close translation, preserve upstream notices, and review imported tests file by file.
- Keep host-controlled threading explicit. Do not introduce an ambient global pool in a library experiment without identifying it as the behavior under test.
- Do not publish a package or present benchmark claims from unrecorded measurements.

## Layout

- `crates/`: `tcontract-exec`, `tcontract-kernel`, `tcontract`, `tcontract-testkit`
  and `tcontract-capi` (libtcontract_capi), plus the dependency-free shared
  leaves `t4a-cost` (cost model) and `t4a-desc` (kernel descriptors). Much of the kernel, driver and C ABI code is
  tensorprimitives-rs by Lukas Devos, moved here with history and authorship
  (`docs/provenance.md`); the old tree is archived in
  `docs/archive/tensorprimitives/`.
- `benchmarks/`: package `tcontract-bench` (started as an import of
  strided-rs-benchmark-suite). Every new operation adds rows here at 1T and 4T.
- `experiments/`: standalone measurement probes, excluded from the workspace.
- `.agents/skills/` (canonical, read by Codex and pi), mirrored byte for byte
  in `.claude/skills/`, with OpenCode commands in `.opencode/commands/`;
  `python3 scripts/check-agent-skills.py` checks the mirrors. Run benchmarks
  with the `tcontract-benchmark` skill.
- strided-rs is an external dependency from crates.io, one release train across
  its crates (`Cargo.toml` carries the requirement); consumers resolve the same
  release to share view types and the `threadteam::Exec` token. Only
  `threadteam` starts tasks on a thread pool (`deny.toml`, the `placement` CI
  job): parallelism here is split with `Exec::fork` / `for_ranges` on the
  token, never with a direct `rayon` dependency. faer gets `Par::Team` from a team-carrying
  token and `Par::Seq` otherwise; never build `Par::rayon`. strided changes and strided
  benchmarks go to tensor4all/strided-rs and
  tensor4all/strided-rs-benchmark-suite.

## Build

- The build job count depends on the host: set `CARGO_BUILD_JOBS` (16 on the
  shared 64-core EPYC workstation); scripts and CI do not hardcode `-j`.
- Local gate before a PR: `cargo fmt --all -- --check`,
  `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --workspace`, `cargo test -p tcontract --release`,
  `cargo deny check bans`, `scripts/check-no-public-rayon.sh`,
  `cargo check --workspace --all-targets --target aarch64-apple-darwin` and a
  build on the MSRV (`cargo +1.89.0 build --workspace --all-targets`). Build
  `cargo build -p tcontract-capi` before the workspace tests (the C ABI test links
  the built `libtcontract_capi.so`). CI uses stable clippy, which may be newer than a
  local toolchain. The `isa-gate` CI job (issue #224) also runs
  `bash scripts/check-nostd-isa-refusal.sh` and `bash scripts/check-isa-gate.sh`;
  run them locally when touching kernel dispatch, target features or the `std`
  feature of `tcontract-kernel`. Both scripts are x86-64 Linux-only (they pass
  `-C target-cpu`/`-C target-feature` flags and disassemble with `objdump`),
  matching the Ubuntu-only CI job; on macOS ARM there is no unchanged local
  equivalent — rely on CI for this gate.
- `cargo test --workspace` includes ZQCBench's Rule 2A conformance tests, which
  read `corpus/seed_generator/call_realizations.json` from the corpus repository
  at its pinned commit: set `ZQCBENCH_CALL_REALIZATIONS` to a checkout's copy
  (CI does); without it they fail, naming the commit and how to get it.
- Before a PR, also check README and `docs/` against the implementation
  (REPOSITORY_RULES.md, Public Surface Drift): diagrams and dependency tables
  against `cargo tree`, names, features, commands and status against the code.

## Local ZQCBench verification gate (scratch, unversioned)

The ZQCBench verification of this worktree runs through the scratch gate; do
not drive it with direct cargo, `gate/jobs.sh` or `slurm_seq.sh`:

    bash /home/smalloperator/work/ten4all_bench_job/.scratch_zqcbench_slim/gate/verify_gate.sh quick|affected|final [paths...]

`quick|affected|final` are the documented API; `bash verify_gate.sh <step>`
(g01–g26 or `--list`) stays available for one off steps.  Every selected step
is one Slurm job through `slurm_seq.sh` (the whole node, so serial), consistent
with the mandatory rule that all substantive work goes through local Slurm.
The scratch directory is not a git repository: the gate scripts are unversioned
working tools; this section and the harness are the versioned contract.  The
Build section's cargo list remains the general pre-PR content of `final`; the
gate wraps it, it does not replace it.

- `quick [paths...]` — small edits.  `g03` (git diff --check) always; `g04`
  (rustfmt) only when .rs changed; script changes get their dedicated
  lightweight unit tests (`g01`/`g02` sync, `g22` oracle unit tests) or `g23`
  (py_compile into scratch + `bash -n`) only where no dedicated test exists;
  seed Rust paths get `g25` (debug `--lib seed::`), zqcbench L1 paths `g08`,
  other library paths `g04`+`g07`.  A docs-only or CI-comment change runs no
  cargo, no TBLIS, no vectors, no verify/run.  An unmapped substantive path is
  refused (exit 64): run affected or final.
- `affected [paths...]` — at one semantic phase end.  `g04`/`g05`/`g06` for
  Rust paths, the affected suites (`g07`, `g08`), the seed/Rule 2A/planning
  checks (`g01`, `g11`, `g12`, `g20`, `g21`), `g24` (release seed tests on the
  cached vectors), the L1 runtime battery for zqcbench L1 paths (`g13`–`g17`:
  seed-accept 1T/4T, capped verify 1T/4T, the representative run), workspace
  tests (`g19`) for shared non-seed library paths, and `g26` (the campaign
  repository's checks) once at the end.  An unmapped substantive path falls
  back to the full gate (g01–g21 + g26), never to a silent gap.
- `final` — the existing complete g01–g21 in order, exactly once, plus `g26`
  once at the end; nothing added, nothing dropped (workspace `g19`, fresh
  vectors with byte comparison `g09`/`g10`, seed-accept 1T/4T, capped verify
  1T/4T, the representative run, Rule 2A negative, release-binary
  fixture-free).  Run final before a PR and before main commits the head.
  `final` ignores path arguments.

Changed-path mapping (first match wins; with no paths the modes infer
`git diff --name-only HEAD` plus untracked non-ignored files; unique steps in
g01→g26 order):

| Changed path | quick | affected |
| --- | --- | --- |
| `benchmarks/scripts/zqcbench_seed_sync.py`, `test_zqcbench_seed_sync.py` | g01, g02 | g01, g02 |
| `benchmarks/scripts/zqcbench_oracle_digests.py`, `test_zqcbench_oracle_digests.py` | g22 | g21 |
| `benchmarks/scripts/zqcbench_reference_vectors.py` | g23 | g09, g10 |
| other `benchmarks/scripts/*.py` or `*.sh` | g23 | g23 |
| `benchmarks/benchmarks/zqcbench/seed/*` (data, README pins) | g01, g25 | g01, g04–g07, g13, g14, g18, g26 |
| `benchmarks/src/seed/*` | g25 | g01, g04–g07, g11, g12, g20, g21, g24, g26 |
| other `benchmarks/src/*` | g04, g07 | g04–g07, g19, g26 |
| other `benchmarks/benchmarks/zqcbench/*` (L1) | g08 | g04–g08, g13–g17, g26 |
| `.github/*`, `*.md`, `docs/*`, `README*`, `CONTRIBUTING*`, `LICENSE*` | g03 | g03 |
| scratch `gate/*` or `slurm_seq.sh` | g23 | g23, selftest |
| anything else (`crates/**`, `Cargo.*`, root scripts, other `*.rs`) | refuses | full gate (g01–g21 + g26) |

Deduplication: `g21` suppresses `g22`, `g09`/`g10` suppress `g24`, `g07`
suppresses `g25`; final never runs g22–g25.

Reference-vector cache (affected only): `g24` reuses
`.scratch_zqcbench_slim/vectors/zqcbench-reference-vectors.json` read-only when
it validates (`check_vectors` against the compiled-in static corpus and the
golden fixture) and `.scratch_zqcbench_slim/vectors/.cache-state` (corpus
commit, manifest digest, record binding, generator-script digest) matches the
current tree; it rebuilds, logging the reason, when the file is missing or
invalid or the corpus/generator/binding changed.  A reuse leaves the file's
mtime and sha256 untouched, and the step asserts that.  final's `g09`/`g10`
regenerate fresh and byte-compare, exactly as before.  The Rule 2A fixture
(`ZQCBENCH_CALL_REALIZATIONS` naming the corpus checkout's
`corpus/seed_generator/call_realizations.json`) is reused read-only whenever
the compiled-in `momentum.record` binding is unchanged; the steps check its
digest before use and fail naming the commit and remedy when it moves.

The gate adds no CI lane: it is local-only.  `selftest` is the gate's internal
helper check; the hidden `selftest_nonzero` (synthetic failure, exit 23) exists
only to prove that `verify_gate.sh` propagates a step's non-zero exit and never
prints PASS for it — no mode selects it.
