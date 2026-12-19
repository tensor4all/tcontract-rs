# zqcbench: the seed generator and its first acceptance path

> Third step of the ZQCBench member, after the fixed-extent families
> (`2026-11-16-zqcbench.md`). The ZQCBench seed contract — manifest, golden
> fixture, anchor bundle — is ported to Rust and a `seed-*` path runs the
> manifest's rows through the same engines, on the operands the application
> recorded where there are any and on generated ones everywhere else. This is
> the first end-to-end harness milestone of the plan's target 2.2, not the
> target: what is left is listed under Follow-ups. The corpus package
> (`tcontract-qcbench`, commit `1b629338cff4…`) is read-only throughout and
> stated no license at the time; MIT was added on 2026-12-15 at commit
> `400a8d1` of the pull request's rebased history (`41d5a13f` before the
> rebase, `33e5717f` before the history cleanup), and
> `docs/provenance.md` records it.

## What landed

- `tcontract_bench::seed` (`benchmarks/src/seed/`): the generator (`philox`,
  `exp2`, `scope`, `generator`), a SHA-256 (`sha256`), the readers
  (`manifest`, `golden`, `bundle`) and the embedded copies (`vendored`), with
  46 tests.
- `benchmarks/benchmarks/zqcbench/seed/`: the manifest and the golden fixture,
  byte for byte as the corpus repository holds them, and a README that is the
  one record of the commit and of each file's SHA-256.
  `benchmarks/scripts/zqcbench_seed_sync.py` checks and refreshes them;
  `benchmarks/scripts/zqcbench_reference_vectors.py` makes reference vectors
  with the package's own generator. Both have CI lines.
- `benchmarks/benchmarks/zqcbench/l1/`: four commands beside `run` and
  `verify`, with 7 tests.
  - `seed-accept`: the generator against the golden fixture, the manifest's
    accepted counts and digests, the anchor bundle file by file.
  - `seed-verify`: all 70 rows listed with what was done with each; the
    selected calls run once per engine and their outputs compared.
  - `seed-gate`: each call of the available anchor rows timed on the recorded
    operands, on the seeded ones, and on the recorded ones again.
  - `seed-gen`: one tensor at caller extents — digest, throughput, peak
    resident size.
- **The shared engine modules are extended, not copied.** `problem_with`
  gives an input `Op::Conjugate`; `run_operands` measures a call on the
  caller's operands and returns each arm's output and distance from the
  first (`Distance`, `Inputs`, `Measured`); the TBLIS operand carries
  `conj`. `run_case` is now `run_operands` on the harness's uniform operands,
  so `tcbench` and `qcbench` measure what they did.
- **Three requests the 35 families never make**, each run by both engines:
  a same-tensor alias with a conjugate view
  (`pbc_r_ri_gdf_hf_corpus/exchange.matrix`, `rPiu,rPiv->uv`: one buffer for A
  and B), a scalar output (`pbc_r_ri_gdf_hf_corpus/energy.coulomb`,
  `ruv,rvu->`), and a float64 row end to end
  (`complex_ri_ghf_gks_corpus/coulomb.metric`).

### The generator

Philox4x64-10 keyed by the first 16 bytes of
SHA-256(`zqcbench-seed/1|<base>|<tensor id>`), the default base seed
20261128; a value is drawn through the inverse of the scope table's
piecewise-linear CDF over log2 quantiles, floored at 2^-511, with its phase
uniform on the unit disk, and the package's own `exp2` — no fused
multiply-add, no libm. It is translated operation for operation, with one
difference the bytes cannot see: the package's slabs are replaced by
contiguous segments of the output array, which is legitimate because an
element's value depends on its index alone.

Checked against the package three ways: the 13 tensors of the golden fixture,
byte for byte; the SHA-256 and Philox vectors FIPS 180-4 and Random123
publish; and, when `ZQCBENCH_REFERENCE_VECTORS` names the file
`zqcbench_reference_vectors.py` writes, three windows of each of the 124
tensors with reference extents and all 85 whole tensors of at most 128 MiB,
in both storages, as the package's own `generator.py` produced them.

### What the manifest is taken to be

70 rows (63 of tier 1, 7 of tier 2), 126 tensors, 73 call sites of which 59
plan and 14 are refused (12 of tier 1, 2 of tier 2: a tensor does not fit its
equation at the reference extents). Scope: 30 `measured_reference`, 40
`declared`. Anchors: 13 rows eligible, 12 in the bundle (46 files,
225,942,512 bytes); `complex_ri_ghf_gks_corpus/energy.trace` is eligible and
has no recording of operand A. The accepted counts and the three digests the
package publishes are asserted, and `seed-accept` prints them.

## Why these choices

- **Vendored verbatim, with the pins in a README.** A build-time fetch would
  put a network dependency and a moving target under every test; transcribing
  the values into Rust would put a hand between the package and the harness.
  As vendored, a change to the package is one new commit there and one
  mechanical refresh here (`zqcbench_seed_sync.py --update --commit`), and a
  copy that drifted from its pin is refused by `cargo test`, by CI and by
  `seed-accept`. The bundle is not vendored: 226 MB stay outside git.
- **SHA-256 is written here.** The workspace lock file holds no hash crate
  and the crate is `publish = false`, so the primitive is 176 lines from
  FIPS 180-4 rather than a new dependency; the standard's own vectors,
  including the million `a`, are its tests. `serde_json` gains
  `float_roundtrip` because the scope tables' doubles must parse to the same
  binary64 on every platform (the package's parser is correctly rounded), and
  the errors use `thiserror`, already a workspace dependency: no crate is
  added to `Cargo.lock`.
- **A rounding allowance, not a wider tolerance.** The engines' outputs of
  `coulomb.metric` (`PQ,Q->P`) are 1.5e-9 apart where 1e-10 was required.
  That contraction cancels by up to 1.055e10 (median 1.5e7 over its 470
  rows), so an exactly summed binary64 product is still 1.88e-10 from the
  exact one and no fixed relative bound fits it. Outputs further apart than
  1e-10 are now agreed when every element lies within
  `8 · γ(2k+2) · (|A||B|)_i`, the textbook bound for a dot product of the
  call's depth, evaluated over the operands' moduli by this library's own
  planner. The comparison is reported as held to the allowance, never as a
  plain agreement; nothing else in the manifest needed it (the next largest
  error is 3.1e-14).
- **The gate reads a ratio against its own null.** Each call is timed three
  times in a row, so the third measurement shows how far nothing moved the
  ratio on this node at this moment. A seeded/real ratio departs when its
  distance from 1 exceeds twice the null's and 5% at least; a smaller
  difference is not claimed either way.
- **No row is shrunk.** The 7 tier-2 rows (93.4 GiB to 100.2 TiB of A+B+C)
  are listed with their footprint and not run; the 14 refused rows are listed
  with their reason and not generated at other extents. `--l2 FACTOR` does
  exercise the L2 path's shapes (every extent scaled, B stored with its axes
  reversed) and checks the output against the same tensor row-major, but it
  is marked: seeded-against-real timing was measured at the reference extents
  only, and every scaled result carries `away_from_reference_extents:
  unverified`.
- **Exit status 3 means "selected, and not run here".** `seed-verify --rows
  all` must say so for tier 2, the refused rows and the calls above
  `--max-gib`; a consumer that treats non-zero as failure is told which it
  was, and so does a `seed-gate` that measured nothing: a gate that ran
  nothing has not held. `pinned.sh` prints nothing for a non-zero status, so
  such a command runs through a wrapper that reports the status (the README
  has it).

## Verification

On the tree of this commit; the editing host (rustc 1.99.0, 12 CPUs) for
what needs no large memory, the recording host (rustc 1.99.1, AMD EPYC 9575F,
128 CPUs) for the workspace tests and the measurements.

- `cargo build -p tcontract-capi`, `cargo test --workspace` (1008 passed,
  0 failed, 1 ignored), `cargo test -p tcontract-bench --features tblis`
  (110 passed), `cargo test -p tcontract --release`, and the seed tests in
  release with the reference vectors and the real bundle (46 passed).
- `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --
  -D warnings` (and `-p tcontract-bench --features tblis`),
  `RUSTDOCFLAGS=-D warnings cargo doc --workspace --no-deps` (and with
  `--features tblis`), `cargo deny check bans`,
  `scripts/check-no-public-rayon.sh`, `cargo +1.89.0 build --workspace
  --all-targets`, `cargo check --workspace --all-targets --target
  aarch64-apple-darwin`. The recording host's toolchain carries rustc, cargo
  and std only, so fmt and clippy ran on the editing host. The ISA-specific
  gates were not run: no dispatch or kernel path changed.
- `python3 benchmarks/scripts/test_zqcbench_seed_sync.py` (7),
  `zqcbench_seed_sync.py --check`, `test_idle_cpus.py` (7),
  `test_tblis_decision.py` (6).
- **Acceptance** (`seed-accept`, native release): 13 of 13 golden tensors
  byte for byte on 4 threads; the accepted counts and the three digests
  (`444e087d…`, `e2337e94…`, `fa321c39…`); the bundle's 46 files with every
  size and SHA-256 as the manifest indexes them.
- **Correctness through the engines** (`seed-verify --rows all`, 26 tier-1
  rows = 29 calls, `plan` and `tblis`, 1 and 4 threads, same result at
  both): 15 calls on the recorded operands, with the engines' outputs
  compared with the output the application recorded; 14 on generated
  operands. All agree. The largest errors are `coulomb.metric`'s — 4.5e-9
  against the recorded output, 1.5e-9 between the engines, 0.06–0.17% of the
  rounding allowance; every other comparison is at most 3.1e-14. Both
  engines take the conjugate view (5 calls), and its output matches the
  conjugate written out to 2.7e-14. 44 rows are listed and not run: the 7 of
  tier 2, 12 without a plan, and 25 above `--max-gib 2` (those 25 are the
  follow-up's, below). The acceptance set
  (`seed-verify` without `--rows`: one call of each kind, 8 calls) exits 0
  at both thread counts; its scaled call, `coulomb.aux_density` at half
  extents with B's axes reversed, equals the same tensor row-major to
  8.2e-16 and carries `away_from_reference_extents: unverified`.
- **Generator alone** (`seed-gen`, timing outside any contraction; peak RSS
  is the process's `VmHWM` before and after): 1 thread 12.0, 11.0 and 19.4
  M elements/s for `periodic:p_iu@k0` (1.05 M complex), `periodic:j_matrix`
  and the float64 `ghf:v_inv`, 11.8 M elements/s (180 MiB/s) for
  168×580×580 complex (862 MiB, away from the reference extents); 4 threads
  17.8, 11.0, 18.2 and 17.9 M elements/s. The digests are the same at 1 and
  4 threads. The peak resident size is the output array and little else:
  9 MiB before, 872 MiB after the large tensor.
- **The gate is not passed, and is not failed: it could not be resolved.**
  The `bench` partition is exclusive and was occupied (another user's jobs,
  estimated to run to 2027-01-02), so the gate ran in the shared `research`
  partition, pinned to four cores of one L3 domain, idle before and after
  each measurement (`pinned.sh`), with 68 of the node's 128 CPUs busy. Five
  runs were made, 15 calls × 2 engines at each thread count: the first
  before the lint fixes, the other four after them, three back to back.
  Read call by call, a ratio moves to either side of 1 from run to run —
  `exchange.matrix@k1` on `plan` at 1 thread reads 1.05, 0.88, 0.73, 0.83,
  0.92; `energy.coulomb` reads 0.93, 1.10, 1.00, 1.06, 1.08 — and no call
  departs in one direction in every run. The null moves as much (0.35–1.85
  in one run, 0.34–3.03 in another), and by the rule 4 to 9 of 30 trials at
  1 thread and 4 to 11 at 4 are flagged in a run. Over the 30 trials of a
  run the geometric mean of seeded/real is 0.96–1.02 at 1 thread and
  0.99–1.04 at 4, against 0.99–1.02 for the null: no bias of the seeded
  operands as a whole shows, and a difference of a few percent in one call
  is not resolvable here. No engine disagreed in any timed run (worst
  1.5e-9, `coulomb.metric`, within 0.6% of its allowance). The verdict has
  to come from the exclusive partition.
- Two faults were found by reading results rather than by a failing test.
  `sized` took its extents in C, A, B order and was given A, B, C, so a
  label took the extent of another's role — invisible in the outputs, wrong
  by 35% in a reported MAC count; `every_call_that_plans_has_the_manifest_s_
  sides_and_macs` now asserts all 59 planned calls against the manifest. The
  `seed-gen` CSV wrote bytes per second under `mib_per_s` (the report line
  was right); both rates now come from one expression.

## Follow-ups (not in this PR)

- **The gate on an exclusive node**, with the partition's fixed frequency:
  same commands, `--partition=bench`. Until then no statement about seeded
  operands standing in for recorded ones in a timing is supported. A repeat
  with the real and seeded measurements interleaved would also separate an
  order effect from drift.
- **Tier 2** (93.4 GiB to 100.2 TiB at the reference extents) needs a sliced
  execution and a host to match; the rows are listed (by name in the
  follow-up's account of the tier-1 rows, below) and untouched here.
- **The 14 rows without a plan**: their equations carry k-point axes that
  the declared tensors lack; the corpus side has to say what a call of them
  is. What a call of each is, and what the corpus side has to declare, is
  written in the follow-up section below.
- **Slicing and outer loops.** A row is run as the binary the application
  calls, whole. The pure-batch and channel-loop slicing into k-point pairs
  and channels, and the PBC outer loops around a row (k-point loops,
  momentum transfers), belong to the application and are not enumerated
  here.
- **Away from the reference extents**, timing is unverified by design; the
  L2 path is exercised for shape and layout only.
- **License.** At the time the corpus repository stated none; MIT was added
  on 2026-12-15 at commit `400a8d1` of the pull request's rebased history
  (`41d5a13f` before the rebase, `33e5717f` before the history cleanup; root
  `LICENSE`, copyright 2026 Ning-Yuan Chen), at first covering the seed
  generator, seed manifest, golden fixture, `call_realizations.json`
  and related seed data, and at `576d078` every file of the repository
  unless a file says otherwise.
- **Campaign wiring** as for the fixed-extent families (plan §7.2). Before
  the exclusive run, read the TBLIS prefix's `PROVENANCE` for its `config`
  (the prefix used here reports `skx`).
- CI's clippy and rustdoc jobs run without the `tblis` feature (CI has no
  TBLIS prefix), so the harness's `tblis`-gated code is linted only where a
  prefix exists; here that was against a local TBLIS 2.0 header.

## Follow-up on this branch: 25 more tier-1 rows, and a plan for the 14 without one

Correctness only. No timing was measured for it and none is concluded from it;
the gate's status is what the previous section left it.

### What changed

- **Where outputs are kept, one output buffer per arm.** `run_operands`, the
  shared engine runner, on the path that returns what each arm wrote (only
  `seed-verify` asks for that) held four output-sized buffers over the call
  — the reference copy, a kept copy for each arm, and the buffer the arms
  write in turn — beside the call's own operands. The reference is now the
  first arm's kept output and the last arm's buffer is returned as it is.
  That is what let the largest of the 25 rows run on the shared node (the
  numbers are below). The timed calls are not touched, the other callers
  (`tcbench`, `qcbench`, `seed-gate`) get the same report, and the only
  difference outside a timed call is that a last arm's buffer is moved into
  the reference where it was copied.
- **An output that names no tensor has the extents of its labels**
  (`SitePlan::extents`). A defect of the first commit, latent until a row
  above `--max-gib 2` was selected. 42 rows name no tensor for their output.
  Of those that plan, the two at most 2 GiB have scalar outputs, with no
  label, and passed by that; the other 21 are among the 25 rows here, and
  each was built as "D has 0 modes but N labels". (The other 19 are refused
  before a plan is made: the 12 without one and the 7 of tier 2.)
- **Peak resident size.** `seed-verify` reads the process's `VmHWM` after
  each call, prints it per call and at the end of the report, and writes it
  as the CSV's last column, `peak_rss_bytes`.
- Tests: `l1/verify/tests.rs` is new (3) — a kept output is what its arm
  writes when it runs alone; the first arm run is what the rest are compared
  with, in either engine order; every arm is compared with the recorded
  output. `l1/call/tests.rs` gains an unnamed output's extents (labelled and
  scalar), and its check of every planned call now has the engines' problem
  builder accept each of the 59. The package's tests with TBLIS go from 110
  to 114.

### The 25 larger tier-1 rows

The tier-1 rows of more than 2 GiB of A+B+C that have a plan (3.4 to 23.9 GiB
in fact; four rows without a plan are also above 2 GiB), all non-anchors and
so all on generated operands: 20 of `declared` scope and 5 of
`measured_reference`. Each is one call, run once per engine (`plan`, then
`tblis`), at 1 thread and at 4, one process per row so that a row's peak
resident size is its own.

**How** (Slurm job 339, 2026-12-10 21:49–22:51 CST, 1 h 02 min, exit 0).
The shared `research` partition of `ps` (AMD EPYC 9575F, 128 CPUs), as the
`bench` partition is exclusive and was occupied: 16 CPUs for the job, 80 GiB,
`pinned.sh` on cores 40 (1 thread) and 40–43 (4 threads) of one L3 domain,
idle before and after in all 54 runs of the job, no retry. Other users' jobs
held 76 CPUs and 136 GiB of the node when it started, and Slurm had about
98 GiB unallocated when it was submitted. `--max-gib 32` (the largest row is
23.9 GiB). The 80 GiB are for the verifier, not the row. On generated operands
a call with operands A and B and output C peaks at the larger of 2(A+B)+1.5C
and (A+B)+2.5C: while the rounding allowance is evaluated the operands are
held beside a copy of themselves (made in being taken over), their moduli,
the sums and the allowance; then the operands, two outputs and the allowance
stay while the engines run. So `i7.t1_oovv`, 23.9 GiB of A+B+C, wants
54.7 GiB. Two dry runs went first (jobs 337 and 338, three small
rows each); the first of them is what found the unnamed-output defect, in
`sigma1.wovvo`.

**Result: all 25 pass at 1 thread and at 4.** 25 calls, 100 engine arms, 50
comparisons of `tblis` with `plan`, every one held to `1e-10` relatively.
None needed the rounding allowance (it was evaluated for each comparison;
the largest share of it that a comparison used is 0.97%, `t2.ao_project_b`).
The errors are the same at both thread counts, to the digits printed, except
for the scalar `energy.tau_oovv`. No recorded output is available for any
of the 25: none is in the anchor bundle (each is above its 64 MiB limit) and
the manifest indexes no recorded operands for them. For the five of
`measured_reference` scope the site's evidence is a Dirac run that used the
same tensors. So the comparison is across the engines, and only that.

| Row (`corpus/case`) | A+B+C GiB | `tblis` against `plan`, 1 thread | 4 threads | Peak RSS GiB |
|---|---:|---:|---:|---:|
| `cd_x2camf_eom_ccsd_corpus/i7.t1_oovv` | 23.9 | 1.54e-29 | 1.54e-29 | 54.7 |
| `cd_x2camf_eom_ccsd_corpus/sigma1.i7` | 23.9 | 1.20e-14 | 1.20e-14 | 47.8 |
| `cd_x2camf_eom_ccsd_corpus/sigma2.i3` | 23.9 | 3.67e-16 | 3.67e-16 | 46.2 |
| `cd_x2camf_eom_ccsd_corpus/response.t2` | 20.5 | 6.03e-16 | 6.03e-16 | 41.1 |
| `cd_x2camf_ccsd_corpus/ao.ladder` | 20.0 | 7.64e-16 | 7.64e-16 | 39.4 |
| `cd_x2camf_ccsd_corpus/ao.eri_direct` | 18.4 | 1.70e-16 | 1.70e-16 | 44.1 |
| `complex_jk_response_corpus/response.coulomb.matrix` | 14.3 | 6.30e-16 | 6.30e-16 | 28.6 |
| `cd_x2camf_eom_ccsd_corpus/sigma2.wovvo` | 10.2 | 4.89e-16 | 4.89e-16 | 18.7 |
| `cd_x2camf_eom_ccsd_corpus/quartic.response_oovv` | 6.9 | 1.86e-15 | 1.86e-15 | 13.7 |
| `cd_x2camf_eom_ccsd_corpus/quartic.tau` | 6.9 | 4.79e-16 | 4.79e-16 | 12.1 |
| `cd_x2camf_eom_ccsd_corpus/response.t4` | 6.8 | 2.80e-15 | 2.80e-15 | 13.6 |
| `cd_x2camf_eom_ccsd_corpus/sigma2.fvv` | 6.8 | 3.26e-16 | 3.26e-16 | 11.9 |
| `cd_x2camf_eom_ccsd_corpus/sigma2.t2` | 6.8 | 3.37e-16 | 3.37e-16 | 11.9 |
| `cd_x2camf_ccsd_corpus/t2.foo` | 6.8 | 2.16e-28 | 2.16e-28 | 11.9 |
| `cd_x2camf_eom_ccsd_corpus/response.t3` | 6.8 | 8.01e-15 | 8.01e-15 | 13.6 |
| `cd_x2camf_eom_ccsd_corpus/sigma2.foo` | 6.8 | 1.94e-28 | 1.94e-28 | 11.9 |
| `cd_x2camf_ccsd_corpus/energy.tau_oovv` | 6.8 | 1.04e-13 | 1.31e-14 | 13.6 |
| `cd_x2camf_ccsd_corpus/ao.virtual_transform_e` | 5.5 | 3.08e-16 | 3.08e-16 | 9.9 |
| `cd_x2camf_ccsd_corpus/t2.ao_project_b` | 5.5 | 3.94e-16 | 3.94e-16 | 10.6 |
| `cd_x2camf_ccsd_corpus/wmbej.cd_outer_m` | 4.7 | 4.75e-16 | 4.75e-16 | 9.8 |
| `cd_x2camf_eom_ccsd_corpus/ao.t1_correction` | 4.0 | 1.29e-29 | 1.29e-29 | 9.1 |
| `cd_x2camf_eom_ccsd_corpus/sigma2.wovoo` | 4.0 | 4.73e-29 | 4.73e-29 | 9.1 |
| `cd_x2camf_ccsd_corpus/t1.cd_inner` | 3.8 | 5.45e-16 | 5.45e-16 | 7.5 |
| `cd_x2camf_ccsd_corpus/t2.ring_t1t1_outer` | 3.4 | 1.50e-29 | 1.50e-29 | 8.5 |
| `cd_x2camf_eom_ccsd_corpus/sigma1.wovvo` | 3.4 | 3.53e-15 | 3.53e-15 | 6.8 |

- Largest error, ordinary comparisons: 1.04e-13 (`energy.tau_oovv`, 1
  thread; 1.31e-14 at 4); next 1.20e-14 (`sigma1.i7`).
- Comparisons held only to the rounding allowance: none. `coulomb.metric`
  is not among the 25, and `response.coulomb.matrix` agrees to 6.3e-16.
- Peak RSS (`VmHWM`; GNU time reads the same to 3.8 MiB): largest 54.7 GiB
  (`i7.t1_oovv`), then 47.8, 46.2, 44.1, 41.1, 39.4, 28.6 GiB; the same at 1
  and 4 threads. The arithmetic above is 0.02 GiB under the measurement on 24
  rows and 0.43 GiB over it on `ao.eri_direct`.
- Before the first change, the same arithmetic with two more output buffers
  (the reference copy and the buffer that stayed allocated) gives 95.7 GiB
  for `i7.t1_oovv` and 79.5 GiB for `ao.eri_direct`, against 54.7 and 44.1
  now. Neither was attempted: these are the allocations, not measurements. A
  job could have had at most about 98 GiB on the node at that hour.
- No timing is taken from this run. The node was shared, the runs were made
  for agreement, and the per-row durations are not recorded here.

### The 63 tier-1 rows

- **51 run and agreeing** at 1 and 4 threads, 54 calls, on the engines'
  outputs compared with each other and, where a recording exists, with the
  recorded output:
  - 26 rows of at most 2 GiB (29 calls), on the first commit (job 330): 15
    calls on recorded operands, 14 on generated. Largest errors: 4.5e-9
    against the recorded output and 1.5e-9 between the engines, both
    `coulomb.metric`, within 0.2% of its rounding allowance; every other
    comparison at most 3.1e-14.
  - 25 rows of 3.4 to 23.9 GiB (25 calls), on generated operands (job 339,
    this commit's changes): largest error 1.04e-13, none to the allowance.
- **12 not run: no plan at the reference extents** — the 9 of
  `pbc_rccsd_corpus` and the 3 of `pbc_rccsd_t_corpus` planned below. Listed
  with the reason by every run, at both thread counts.
- **The 7 tier-2 rows: listed, not run — no host — not generated, not
  allocated, not shrunk.** `seed-verify` lists each as `NOT RUN: tier 2` at
  both thread counts. A call of each, in A+B+C: `pbc_rccsd_corpus/t2.vvvv`
  93.4 GiB, `pbc_rccsd_corpus/wvvvv.t1` 99.2 GiB,
  `cd_x2camf_ccsd_t_corpus/T.connected.cd_direct_inner` 3,052 GiB (3.0 TiB),
  `cd_x2camf_ccsd_t_corpus/T.connected.cd_direct_outer` 54,352 GiB,
  `cd_x2camf_ccsd_t_corpus/T.connected.occupied` 51,308 GiB,
  `cd_x2camf_ccsd_t_corpus/T.disconnected.t1_ovov` 51,307 GiB,
  `cd_x2camf_ccsd_t_corpus/T.energy.w_v` 102,608 GiB (100.2 TiB). The
  manifest's `peak_bytes` for the two of `pbc_rccsd_corpus` are 93.9 and
  191.6 GiB; by the allocation arithmetic that held on the 25 rows (an
  estimate, not a measurement) `seed-verify` would want 186.5 and 237.8 GiB
  for them.

`seed-accept` and the acceptance set were run again on this tree before the
25 (under Verification, below), and are what they were on the first commit.

### A plan for the 14 rows without a plan

A plan, not an implementation: the decision for this stage was not to build a
new corpus model. Nothing in `tcontract-qcbench`, in the vendored manifest or
in the selection was touched, and none of the 14 was run or generated.

**Status of the 14.** Currently executable: none. Planned, not yet
implemented: the 12 of tier 1 (`pbc_rccsd_corpus`: `tau.t1_outer`,
`t2.wvoov_exchange`, `energy.w`, `t1.svovv`, `t2.lvv`, `wvovo.t1_virtual`,
`t2.occupied`, `lac.vovv`, `t1.fov_theta`; `pbc_rccsd_t_corpus`:
`T.connected.virtual`, `T.connected.occupied`, `T.disconnected`). Tier 2, and
intentionally not run: `pbc_rccsd_corpus/t2.vvvv` (93.4 GiB a call) and
`pbc_rccsd_corpus/wvvvv.t1` (99.2 GiB a call). They are listed here so that
the plan covers all 14; neither is ever to be generated or allocated,
whatever is declared.

**What Rule 2A already decides** (`tcontract-qcbench/corpus/cases_csv_format.md`,
§3, read as it stands — no second k-index policy). A periodic corpus factors
its minimal conserved momentum channel out as call metadata, so that no
`kconserv` indirection enters an einsum. A direct momentum index then belongs
in the equation, with domain `nk`, when its GEMM role is contracted (K) or
operand-reusing free (M or N) and the route realizes its multi-k operand;
pure-batch momentum indices and the channel remain call metadata.

- `pbc_rccsd_corpus` (11 rows): its route has done this. The equations carry
  `r`, `s`, `t` (27 each) and that is all that belongs in the binaries. The
  channel that selects a call is the outer loop's and never enters it: `q`
  (`t2.wvoov_exchange`), `Q` (`t2.vvvv`), `kb` then `ka` (`wvvvv.t1`, two
  loops), `ka` (`t1.svovv`, `t2.lvv`), `ki` (`wvovo.t1_virtual`), `kb`
  (`t2.occupied`). The four rows without a channel are whole-mesh calls:
  `tau.t1_outer` once per iteration, the other three once.
- `pbc_rccsd_t_corpus` (3 rows): pure batch. No momentum index belongs in the
  binary. The sextuple (ki, kj, kk, ka, kb, kc) is call metadata; its calls are
  counted, not enumerated, as for every other row whose loop is not recorded
  (`SeedManifest::sites`): 90,661,356 for each connected term and 591,948 for
  `T.disconnected`, which the route calls only where kk = kc.

So a call of each of the 14 is a dense contraction of exactly the shape its
equation gives at the reference extents, and the manifest already carries each
row's per-call sizes and GEMM sides in that form. What refuses them is
declarative: `plan()` takes an operand's labels from the equation,
positionally, and refuses the call when the declared tensor's reference extents
differ. The registry declares for these operands the blocks the route recorded
before Rule 2A at `kccsd@diamond221` (diamond 2×2×1 STO-3G, 4 k-points, o = 6,
v = 4), pooled per role — `periodic:ccsd.w_voov` is one (ka, kk, ki) block,
`akic` [54, 4, 4, 54], where the equation's operand is `rsakic`.

**How the rules below were checked.** The fork's own route functions
(`pyscf/pbc/cc/paper_kccsd_rhf.py` and `paper_kccsd_t_rhf.py`, branch
`qcbench-pyscf-routes` at `04c3ef9ef`) were executed as committed, without
PySCF: their AST, with `numpy.einsum` as the backend, a recording stub for
`cc`, and, for (T), PySCF's own momentum rule on a cubic cell:
`get_kconserv3`, and `get_kconserv` by its general path,
`_get_kconserv_slow`. On random complex arrays, every operand the route
handed to these 14 binaries was compared with the rule written below, built
by plain loops with integer indexing. All are equal: the 173 calls of the
CCSD route on a mesh of 5 k-points (the multiplicities come out 4, Nk, Nk,
2·Nk, 1, Nk, Nk, Nk, Nk, 1, 1); 544 calls of the (T) route on a
two-k-point mesh, the 240, 240, 48 and 16 of the corpus's own validation
record (528 of them these three rows'); and 468,480 calls of it on a 2×2×2
mesh. The route's case tables are consistent in themselves (44 cases, each
equation the labels of its operands) and the corpus's `cases.csv` holds the
same 44 equations. The (T) route was also run once on the 3×3×3 mesh with
only a counter for a backend: 184,578,426 calls, 90,661,356 for each
connected term, 591,948 for `T.disconnected`, in 2,663,766 sectors — the
counts the selection rules and the manifest carry.

In the rules, K[a, b, c] = a − b + c on the mesh (PySCF's `kconserv`). A
gathered block keeps its own axis order; the labels left in the operand name
those axes in turn. Reference extents: Nk = 27, o = 4, v = 54. "Declared from"
names the recording the registry took the tensor's scope table from.

**1. `pbc_rccsd_corpus/tau.t1_outer`** — tier 1, for later correctness
execution. 4 calls (one per iteration), no channel.
- `ria,sjb->rsijab`: r is M and s is N (5,832 × 5,832 × 1).
- Absent from the declared operands: r on A, s on B. A and B are
  `periodic:ccsd.t1` `ia` [4, 54].
- Parent and rule: T1 over the mesh (declared from `t1`'s recorded blocks).
  A[r, i, a] = T1[ki = r], B[s, j, b] = T1[kj = s]: the whole array in each
  operand, under the other's momentum label. The one row of the 14 whose two
  operands are one tensor without a view.

**2. `pbc_rccsd_corpus/t2.wvoov_exchange`** — tier 1, for later execution.
27 calls, one per q.
- `rsakic,stkjbc->rtijab`: r is M, t is N, s is K (5,832³).
- Absent: r and s on A (`periodic:ccsd.w_voov` `akic` [54, 4, 4, 54]), s and
  t on B (`periodic:ccsd.t2` `ijab` [4, 4, 54, 54]).
- Parents: the route's W_voov intermediate (declared from 256 blocks of this
  row's A) and T2 (from 256 blocks of this row's B). Rule for the call of q:
  A[r, s] = W_voov[ka = r, kk = s, ki = r − q]; B[s, t] = T2[ki = s, kj = t,
  ka = t − q].

**3. `pbc_rccsd_corpus/t2.vvvv`** — **tier 2, intentionally not run.** 27
calls, one per Q; 93.4 GiB a call, of which A is 92.4 GiB.
- `rsabcd,tsijcd->trijab`: r is M, t is N, s is K (78,732 × 432 × 78,732).
- Absent: r and s on A (`periodic:ccsd.w_vvvv` `abcd` [54, 54, 54, 54]), t
  and s on B (`periodic:ccsd.tau` `ijab`).
- Parents: W_vvvv and tau. Rule for the call of Q: A[r, s] = W_vvvv[ka = r,
  kb = Q − r, kc = s]; B[t, s] = tau[ki = t, kj = Q − t, ka = s]. Shapes only:
  the plan states them so the row is covered, and says again that it is never
  to be generated.

**4. `pbc_rccsd_corpus/wvvvv.t1`** — **tier 2, intentionally not run.** 54
calls: `kb` = 0…26 under `rsakcd,kb->rsabcd`, then `ka` = 0…26 under the
declared alias `rsbkdc,ka->rsabcd`; 99.2 GiB a call.
- r and s are both M (114,791,256 × 54 × 4).
- Absent: r and s on A (`periodic:ccsd.eris_vovv` `akcd` [54, 4, 54, 54]).
  B, `periodic:ccsd.t1` `ia`, is complete.
- Rule: for kb, A[r, s] = vovv[ka = r, kk = kb, kc = s] and B[k, b] = T1[ki =
  kb]; for ka, A[r, s] = vovv[ka = r, kk = ka, kc = ka − s + r] and B[k, a] =
  T1[ki = ka]. Shapes only, as for row 3.

**5. `pbc_rccsd_corpus/energy.w`** — tier 1, for later execution. One call
over the whole mesh; a scalar output.
- `rstijab,rstijab->`: r, s and t are all K (k = 918,330,048).
- Absent: r, s, t on both. A is `periodic:ccsd.tau` `ijab`, B
  `periodic:ccsd.vertex` `ijcd` [4, 4, 54, 54].
- Parents and rule: A[r, s, t] = tau[ki = r, kj = s, ka = t], tau being T2
  with T1[r] ⊗ T1[s] added where ka = ki; B[r, s, t] = 2·(ij|ab)[r, s, t] −
  (ij|ba)[r, s, kb] with kb = r − t + s. The route builds this vertex from
  the ERIs; the registry's note on `vertex`, "(2 T2 − T2^T) vertex", is not
  what the route computes (row 10 says what else is pooled under that id).

**6. `pbc_rccsd_corpus/t1.svovv`** — tier 1, for later execution. 27 calls,
one per ka.
- `rsakcd,rsikcd->ia`: r and s are both K (54 × 4 × 8,503,056).
- Absent: r and s on both. A is `periodic:ccsd.s_vovv` `akcd`, B
  `periodic:ccsd.tau` `ijab`.
- Rule for the call of ka: A[r, s] = 2·vovv[ka, r, s] − vovv[ka, r, ka − s +
  r] with c and d exchanged; B[r, s] = tau[ki = ka, kj = r, ka = s]. The
  channel is ki here, and r and s run over (kj, ka).

**7. `pbc_rccsd_corpus/t2.lvv`** — tier 1, for later execution. 27 calls,
one per ka.
- `ac,rsijcb->rsijab`: r and s are both N (54 × 629,856 × 54).
- Absent: r and s on B (`periodic:ccsd.t2` `ijab`). A, `periodic:ccsd.l_vv`
  `ac` [54, 54], is one block and is complete.
- Rule for the call of ka: A[a, c] = L_vv[ka]; B[r, s] = T2[ki = r, kj = s,
  ka = ka], its `a` read as c.

**8. `pbc_rccsd_corpus/wvovo.t1_virtual`** — tier 1, for later execution.
27 calls, one per ki.
- `rsakcd,id->rsakci`: r and s are both M (8,503,056 × 4 × 54).
- Absent: r and s on A (`periodic:ccsd.eris_vovv` `akcd`). B,
  `periodic:ccsd.t1` `ia`, is complete.
- Rule for the call of ki: A[r, s] = vovv[ka = r, kk = s, kc = r − ki + s];
  B[i, d] = T1[ki].

**9. `pbc_rccsd_corpus/t2.occupied`** — tier 1, for later execution. 27
calls, one per kb.
- `rsakij,kb->rsijab`: r and s are both M (629,856 × 54 × 4).
- Absent: r and s on A (`periodic:ccsd.occupied` `akij` [54, 4, 4, 4]). B,
  `periodic:ccsd.t1` `ia`, is complete.
- Parent: the route's dressed `occupied` intermediate, three k-point axes and
  four orbital axes (declared from 64 blocks of this row's A). Rule for the
  call of kb: A[r, s] = occupied[ka = r, kk = s − r + kb, ka′ = s];
  B[k, b] = T1[ki = kb].

**10. `pbc_rccsd_corpus/lac.vovv`** — tier 1, for later execution. One call
over the whole mesh.
- `rsakcd,skd->rac`: r is M (with a and c), s is K (78,732 × 1 × 5,832).
- Absent: r and s on A, and s on B (`periodic:ccsd.t1` `ia`).
- Declared A is `periodic:ccsd.vertex` `ijcd` [4, 4, 54, 54], which is not
  this operand's class. The registry pooled two differently shaped operands of
  the pre-Rule-2A recording under one id — `energy.w`'s B, (o, o, v, v), 64
  blocks, and this row's A, (v, o, v, v), 16 blocks — and kept the first's
  labels and note. This row's A needs a tensor of its own class (`akcd`, that
  of `periodic:ccsd.s_vovv`).
- Rule: A[r, s] = 2·vovv[ka = r, kk = s, kc = r] − vovv[ka = r, kk = s,
  kc = s] with c and d exchanged; B[s, k, d] = T1[ki = s]. The output `rac` is
  L_vv[ka, c, a], 1.2 MiB.

**11. `pbc_rccsd_corpus/t1.fov_theta`** — tier 1, for later execution. One
call over the whole mesh.
- `rkc,srkica->sia`: r is K, s is N (1 × 5,832 × 5,832).
- Absent: r on A (`periodic:ccsd.f_ov` `kc` [4, 54]), s and r on B
  (`periodic:ccsd.tau_term` `ijab`).
- Parents: Fov over the mesh — `f_ov` plus the output of `fkc.t1`
  (`rsklcd,sld->rkc`), a case of the corpus the manifest does not select — and
  the singles residual's theta term. Rule: A[r, k, c] = Fov[ki = r]; B[s, r] = theta[s, r], where
  theta[s, r] = 2·T2[ki = r, kj = s, ka = r] − T2[ki = s, kj = r, ka = s] with
  i and j exchanged, plus T1[r] ⊗ T1[s] with a and b exchanged where s = r.

**12. `pbc_rccsd_t_corpus/T.connected.virtual`** — tier 1, for later
execution. 90,661,356 calls, metadata the sextuple; no momentum label in the
binary.
- `bdai,kcjd->ijkabc` (11,664 × 864 × 54). No momentum axis is absent and
  none is to be added: the sextuple only selects the block.
- Declared A is `periodic:cct.eris_vovv` `akcd` [54, 4, 54, 54] — the four
  axes of `bdai` in another order, and no view (`view` is null); B is
  `periodic:ccsd.t2` `ijab` for `kcjd`. The registry says the conjugation and
  the transpose are views outside the binary that do not change the table, and
  that this route has no recording to take a table from; the table is the
  integral class's.
- Rule for a sector (ki, kj, kk, ka, kb, kc), with km = ki − ka + kj and
  kf = kk − kc + kj: A[b, d, a, i] = conj(vovv[kf, ki, kb])[c, a, d, k];
  B[k, c, j, d] = T2[kk, kj, kc][i, a, j, b].

**13. `pbc_rccsd_t_corpus/T.connected.occupied`** — tier 1, for later
execution. 90,661,356 calls, metadata the sextuple.
- `ckjl,ialb->ijkabc` (864 × 11,664 × 4).
- Declared A is `periodic:cct.eris_ooov` `klic` [4, 4, 4, 54] for `ckjl`; B
  is `periodic:ccsd.t2` for `ialb`. As for row 12.
- Rule: A[c, k, j, l] = conj(ooov[kj, ki, km])[l, k, i, c];
  B[i, a, l, b] = T2[km, kk, kb][j, b, i, a].

**14. `pbc_rccsd_t_corpus/T.disconnected`** — tier 1, for later execution.
591,948 calls, metadata the sextuple; called only where kk = kc.
- `aibj,kc->ijkabc` (46,656 × 216 × 1).
- Declared A is `periodic:cct.eris_oovv` `klcd` [4, 4, 54, 54] for `aibj`; B
  is `periodic:ccsd.t1` `ia` for `kc`. As for row 12.
- Rule: A[a, i, b, j] = conj(oovv[ki, kj, ka])[k, l, c, d]; B[k, c] = T1[kk].

**What the corpus side has to declare** (in `tcontract-qcbench`, then
`zqcbench_seed_sync.py --update --commit <sha>` here; a patch to the vendored
manifest alone would be refused):

- The momentum axes. For every operand the rows mark absent: reference
  extents equal to its labels' at the reference extents, in the equation's
  order (`periodic:ccsd.w_voov` at [27, 27, 54, 4, 4, 54] for `rsakic`). The
  scope table stays the block's, carried over the momentum axes — the table
  describes magnitudes, each element is still drawn.
- The `(T)` operands' axes in the equations' order (`bdai`, `kcjd`, `ckjl`,
  `ialb`, `aibj`), or a permutation the manifest states. The conjugation
  changes no generated operand, the generator's phases being uniform; it
  matters when operands come from a recording.
- For `lac.vovv`, an operand A of its own class (row 10).
- Nothing else: no equation, GEMM role, call count, tier or selection.

**What the harness needs then.** Nothing new for a generated call: `plan()`
is satisfied by the declarations, the generator draws an operand at any
extents from its tensor's table, an unnamed output takes its labels' extents
(this follow-up), and both engines take each equation as a dense contraction.
`tau.t1_outer` is a same-tensor alias without a view and goes the way
`exchange.matrix` goes, minus the conjugate. The sector maps above are what a
comparison against a recording needs; on generated operands at the reference
extents only the shapes enter.

**Verification required before any of the 12 is executed.**

- **The route at a pinned commit.** Each corpus's `validation.json` exists and
  passes: 77 recorded contractions for `pbc_rccsd_corpus`, with the residual
  and energy compared at 1, 2 and 3 k-points, and 544 for
  `pbc_rccsd_t_corpus`, with direct W and V comparisons at every sextuple on a
  two-k-point mesh. Both records carry the fused route's call multiplicities,
  so they are the fused route's; neither names the fork commit it was made at.
  The corpus's pin has to name that commit, or the verification is rerun there,
  before a row is run against it.
- **The declarations against the route.** A recording by the Rule 2A route at
  small extents — the system the existing recording used is enough — with
  every recorded operand equal to what the declared tensor and the rule above
  assemble from its parents. The recording the registry declared from
  (`kccsd@diamond221`) is the pre-Rule-2A route's: its blocks carry one
  k-point axis fewer than the equations. Such a comparison is away from the
  reference extents and is marked so.
- **In the harness.** The new calls join
  `every_call_that_plans_has_the_manifest_s_sides_and_macs`; the manifest's
  counts and digests change with the declarations, so `seed-accept` is taken
  again against what the package then publishes.
- **The execution itself**: `seed-verify` on generated operands, `plan` and
  `tblis`, 1 and 4 threads, one process per row, as for the 25 rows above; one
  call for each `(T)` row, the sextuple not entering the binary. By the
  allocation arithmetic that held on the 25 rows, the largest of the 12 is
  `energy.w` at about 55 GiB, three more (`t1.svovv`, `wvovo.t1_virtual`,
  `lac.vovv`) at about 14 to 15 GiB and the others under 3 GiB: an 80 GiB
  job, as this one's, would hold them, if the shared node has that much
  unallocated when it is submitted (it had about 98 GiB for job 339).

### Verification of this follow-up

The Rust sources measured on the recording host are the ones this commit
holds. The stage log records `3f602fd` with the changes uncommitted and the
hash of the diff; the two clones print that diff with blob hashes abbreviated
to 7 and to 8 characters, so the recorded hash cannot be reproduced here as
it is. What is reproduced: the seven files hash the same on both hosts, one
by one and concatenated (`6c978cee…`), and so does the new
`l1/verify/tests.rs` (`7ff35357…`).

- **Recording host** (rustc 1.99.1, AMD EPYC 9575F; jobs 337–340, each
  `COMPLETED 0:0`, shared `research` partition, 16 CPUs, 2026-12-10):
  - 337 and 338, the dry runs (24G and 32G, 3 m 42 s and 4 m 03 s): three
    small rows each, the stage script, the cores, and the first sight of the
    unnamed-output defect.
  - 339 (80G, 1 h 02 min): the native release build; `seed-accept` on 4
    threads — 13 of 13 golden tensors byte for byte, the accepted counts and
    the three digests (`444e087d…`, `e2337e94…`, `fa321c39…`), the bundle's
    46 files as indexed; the acceptance set (8 calls, 22 arms) at 1 and at 4
    threads, exit 0 and identical in every column it had to the first
    commit's run; the 25 rows; the 19 rows named and not run, listed at both
    thread counts (exit 3, by design).
  - 340 (48G, 7 m 58 s, started when 339 ended): `cargo build -p
    tcontract-capi`; `cargo test --workspace` (1012 passed, 0 failed,
    1 ignored); `cargo test -p tcontract-bench --features tblis` (114
    passed); `cargo test -p tcontract --release` (397 passed, 0 failed,
    1 ignored); the seed tests in release with the reference vectors and the
    real bundle (46 passed); rustdoc for the workspace and with `tblis`.
- **Editing host** (rustc 1.99.0): `cargo fmt --all -- --check`; clippy for
  the workspace and with `tblis`, `-D warnings`; the package's tests with
  TBLIS (114 passed); rustdoc both ways; `cargo +1.89.0 build --workspace
  --all-targets`; `cargo check --workspace --all-targets --target
  aarch64-apple-darwin`. Because this change edits inside the `blas`-gated
  arm of `run_operands`, clippy was also run with `blas,tblis`, where it
  reports two `needless_borrow` (`&a,`, `&b,` in that arm). Both are in
  `3f602fd` already; they were left as they are, and CI, which has no BLAS,
  does not see them.
- Not rerun, because nothing they cover changed: the ISA-specific gates (no
  dispatch or kernel path), `cargo deny` and the no-public-rayon script (no
  dependency), the sync script's test and the seed package's check (no
  vendored file).
- **The figures of this section, and those of the first commit's
  Verification that a script can read, were recomputed before the commit was
  made**: from the manifest (the counts, sizes and GEMM sides), from the
  corpus's case tables and validation records and the fork's route files
  (the plan), and from the CSVs and logs of jobs 330, 339 and 340 as kept on
  the recording host (the errors, the shares of the allowance, the peaks,
  the test counts, the pinning verdicts). The scripts are not part of the
  repository; they are `figure-recheck/` of the task directory on that
  host, and each figure is one line of their output. What did not hold was
  corrected in the text.
  - Of the first commit: the range of the 7 tier-2 rows (3.0–100.2 TiB is
    the range of five of them; two are 93.4 and 99.2 GiB, and those five
    were not named); `coulomb.metric`'s share of its allowance (0.06–0.17%,
    where the text had 0.1–0.2%, the tool's one-digit print); the conjugate
    view's agreement with the written-out conjugate (2.7e-14, where the text
    had 1.0e-13; no recorded run shows more than 2.7e-14).
  - Of this section: the hash of the new test file; `t2.vvvv`'s A (92.4
    GiB at one decimal); GNU time's agreement with `VmHWM` (3.8 MiB); and
    two descriptions, of the 25 rows' size bound and of the rows whose
    output names no tensor.
- **The gate was not run and nothing here bears on it.** No duration of this
  run is a measurement: the node was shared, and the runs were made for
  agreement.

### What is left

- **The 12 tier-1 rows without a plan**, on the plan above — starting with
  the declarations on the corpus side, none of which is made here.
- **Against a recorded output, only the anchors.** 15 calls of 12 rows have
  their engines' outputs compared with what the application recorded. Every
  other row that runs, 39 calls, is checked across the two engines only: its
  operands are generated, and no recording of them is in the bundle.
- **The gate on an exclusive node**, as above: unresolved and deferred.
- **Tier 2**, 7 rows, untouched.
- **Memory, if a row needs it.** Two allocations in the verifier could be
  avoided — the operands are copied once in being taken over, and their
  moduli are held as complex values, twice the size they need — which would
  take an operand-dominated call from 2(A+B) towards (A+B). None of the 25
  needed it, so none of it was done.
