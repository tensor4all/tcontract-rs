# zqcbench: the twelve remaining tier-1 rows, and the gate's measurement

> Third step of the ZQCBench seed member on this branch, after
> `2026-12-10-zqcbench-seed.md`: the twelve tier-1 rows that had a plan and
> no call are realized under the plan's Rule 2A and run at the reference
> extents, tier-1 correctness coverage is 63 of 63 rows, and `seed-gate`
> measures from one pair of page-aligned buffers, with a recorded null. The
> corpus package is `tcontract-qcbench` at `a5fd359eeb…`, a commit of its own
> that is not pushed; `docs/provenance.md` records it. This is a harness
> milestone on the plan's target 2.2, not the target; what is left is under
> the last heading.

## What landed

- **Corpus, in its own commit** (`a5fd359eeb88b81a6099085bcac2bc6c04225e87`,
  `corpus: realize the 14 periodic CCSD and (T) rows under Rule 2A`; not
  pushed).
  - `registry.py` declares the parents a call reads — each quantity with
    every momentum axis the route indexes it by before its block axes — and,
    per row, its realization: the call's metadata, and per operand the
    parent, an index expression per momentum axis, the labels of the block
    axes, and whether the route conjugates the block. Twelve rows are
    realized; the two tier-2 rows state their call sites the same way and
    stay `plan_only`.
  - `verify_call_realizations.py` runs the fork's own routes
    (`qcbench-pyscf-routes`, `04c3ef9ef`) on five small systems with every
    binary call captured, and writes `call_realizations.json`: the checks, the
    reference mesh's `kconserv` checked against the k-points' coordinates, and
    a fixture. `build_manifest.py` builds only from a record that passed.
  - The manifest has 127 tensors (was 126): `periodic:ccsd.vertex` is pooled
    from the energy vertex alone, and the vovv vertex of `lac.vovv` has a
    tensor of its own. The generator, the golden fixture, the recordings and
    the anchor bundle's 46 files are unchanged; the bundle's index now names
    this manifest. Nothing of the package is edited in this repository: the
    harness vendors the manifest, the golden fixture and the record verbatim.
- **`tcontract_bench::seed`** (`benchmarks/src/seed/`):
  - `record` reads the record and refuses one that did not pass; the manifest
    names its digest.
  - `manifest`: the realization of a row (`Realized`, and per operand the
    `Read` from its parent), read from the vendored manifest and checked
    against it — every axis indexed exactly once, metadata and k-point table
    consistent, a non-realized row refused by `plan()`.
  - `realize` builds a call's operands from their parents, run by run of the
    parent's canonical index, without holding a parent: a parent is never an
    array at the reference extents (the largest is 14.7 GB, of which one call
    reads a slice).
  - `plan_realized_at` plans a realized row at any system's extents; it is
    how the tests plan at the small extents the record was made at.
- **`benchmarks/benchmarks/zqcbench/l1/`**: `--call name=k,…` runs one
  realized call of a row; the engines are compared with the route's own
  output in a test (`verify/tests.rs`); `gate.rs` and the new `gate/place.rs`
    hold the gate's measurement (below).
- **Scripts**: `zqcbench_gate_summary.py` reads several runs of the gate
    together (with 8 tests, on CI); `zqcbench_seed_sync.py` and its test
    cover the third vendored file.

## The twelve realizations

The plan's Rule 2A, as the corpus registry states it and the manifest carries
it. A parent carries every momentum axis the route indexes its quantity by
before its block axes; one call reads a block of it, at the k-points of the
call's metadata. `K(a, b, c)` is the k-point table's entry for `a − b + c`;
`†` marks an operand the route hands conjugated, which is built conjugated so
that an engine reads it plainly. Sizes are A, B and C at the reference
extents (nk = 27, 4 occupied, 54 virtual).

| row | calls of the route | A | B | metadata, coefficient |
|---|---:|---|---|---|
| `pbc_rccsd_corpus/tau.t1_outer` | 4 sites | `t1[r]`"ia" | `t1[s]`"jb" | none; both operands are one tensor, +1 |
| `pbc_rccsd_corpus/t2.wvoov_exchange` | 27 | `w_voov[r, s, K(r, q, 0)]`"akic" (0.51 GiB) | `t2[s, t, K(t, q, 0)]`"kjbc" (0.51) | `q`, −1 |
| `pbc_rccsd_corpus/energy.w` | 1 | `tau`"ijab", the whole mesh (13.7 GiB) | `vertex`"ijab", the whole mesh (13.7) | none, +1/Nk; a scalar, k = 918,330,048 |
| `pbc_rccsd_corpus/t1.svovv` | 27 | `s_vovv[ka, r, s]`"akcd" (6.8 GiB) | `tau[ka, r, s]`"ikcd" (0.51) | `ka`, +1 |
| `pbc_rccsd_corpus/t2.lvv` | 27 | `l_vv[ka]`"ac" | `t2[r, s, ka]`"ijcb" (0.51) | `ka`, +1 |
| `pbc_rccsd_corpus/wvovo.t1_virtual` | 27 | `eris_vovv[r, K(r, ki, s), s]`"akcd" (6.8 GiB) | `t1[ki]`"id" | `ki`, +1 |
| `pbc_rccsd_corpus/t2.occupied` | 27 | `occupied[r, K(s, r, kb), s]`"akij" (0.04) | `t1[kb]`"kb" | `kb`, −1 |
| `pbc_rccsd_corpus/lac.vovv` | 1 | `vertex_vovv[r, s]`"akcd" (6.8 GiB) | `t1[s]`"kd" | none, +1 |
| `pbc_rccsd_corpus/t1.fov_theta` | 1 | `f_ov[r]`"kc" | `tau_term[s, r]`"kica" (0.51) | none, +1 |
| `pbc_rccsd_t_corpus/T.connected.virtual` | 90,661,356 | `cct.eris_vovv[K(kk, kc, kj), ki, kb]`"diba"† | `t2[kk, kj, kc]`"kjcd" | six k-points, +1 |
| `pbc_rccsd_t_corpus/T.connected.occupied` | 90,661,356 | `cct.eris_ooov[kj, ki, K(ki, ka, kj)]`"jklc"† | `t2[K(ki, ka, kj), kk, kb]`"liba" | six, −1 |
| `pbc_rccsd_t_corpus/T.disconnected` | 591,948 | `cct.eris_oovv[ki, kj, ka]`"ijab"† | `t1[kk]`"kc" | six, +1/2 |

**One binary call of each is run, at the reference extents.** The counts in
the second column are the route's outer multiplicity — 27 calls per k-point,
four call sites over the whole mesh, the conserving sextuples of a (T) row,
which is the route's count and not Nk⁶ — printed beside the call and kept in
the CSV's `calls_of_row`. None is folded into a shape, and none is
enumerated.

What a realization keeps: the parent's generated values (the operand is a
function of the parent's canonical index, so the generated path and the
realized path give the same element at the same index); the coefficient, as
metadata; the conjugation, written into the operand; and for the (T) rows,
whose operand carries the block's axes in another order than the parent, a
permutation of each fibre. Pure-batch loops and the other outer momenta are
metadata of the call, never extents.

## Verification

### At small extents, against the application

The corpus's `verify_call_realizations.py` ran the fork's own routes on five
systems (`ccsd-nk2`, `ccsd-nk3`, `ccsd-222`, `he2-112`, `t-222`) with every
binary call captured: 469,479 calls of the routes, of which 461,414 are of the
realized rows; the 39 calls of the 9 stated sites agree with the routes to
4.55e-15; the operands rebuilt from the record's parents are the routes'
(0.0 apart); and the application's own t1/t2 update built on the routes'
operands differs from the native implementation by at most 5.2e-18, the (T)
energy by 7.9e-14.

Here, `cargo test` rebuilds the 545 captured calls of the record's fixture
from its parents through the manifest's realization, element for element
where the record holds the operands and by digest where it holds that, on one
thread and on four. The binary's tests then run both engines on the route's
stored operands of the 20 calls that have their output, and every engine must
find that output to `1e-10`: the worst relative error is `5.88e-16`, on the
editing host with the plan engine and the local TBLIS, and on the EPYC node
with both engines (job 354, below).

This is a route-level check at extents the routes support. At the reference
extents no recorded output exists for any of the twelve; there the engines
are compared with each other only, and the two kinds of agreement are not the
same claim.

### At the reference extents, through both engines

Job 355 on the recording host (AMD EPYC 9575F; shared `research` partition;
16 of the node's 128 CPUs and 96 GiB; load 85 when it started; cores 32–35 of
one L3 domain, idle before and after every one of the 126 pinned runs, no
retry; 1 h 13 min, 2026-12-11). The tree's native release build
(`-C target-cpu=native`, binary `c3434ecf…`); `seed-accept` on 4 threads (13
of 13 golden tensors byte for byte; 70 rows, 127 tensors; the bundle's 46
files as indexed); the acceptance set (8 calls, 22 arms) at 1 and at 4
threads, exit 0 and identical in every column it had to the run on
`3f602fd`; then the 63 tier-1 rows, one process each, at 1 thread and at 4.

- **Coverage.** All 63 tier-1 rows of the manifest, 66 calls: 15 calls of 12
  rows on recorded operands; 39 calls on generated operands that are plain
  tensors (0.001 to 23.9 GiB of A+B+C); and one call of each of the twelve
  realized rows (0.15 to 27.4 GiB). Every process exited 0.
- **Engines against each other.** 66 comparisons at each thread count: 65
  held to 1e-10 — the largest 1.04e-13 at 1 thread (`energy.tau_oovv`) and
  3.45e-13 at 4 (`energy.w`) — and one held to the contraction's rounding
  allowance, `coulomb.metric` (1.52e-09, 0.06% of its allowance), as on the
  first commit. Of the twelve realized rows the largest is `energy.w`, a
  scalar contracted over 918 million elements: 6.1e-14 at 1 thread and
  3.5e-13 at 4. `lac.vovv` and `t2.wvoov_exchange` are at 6.7e-16 and
  4.8e-16, `t1.svovv` at 9.9e-15, and the rest below 2.6e-15.
- **Against what was recorded.** Of the 60 comparisons on recorded operands
  (15 calls, two engines, two thread counts), 56 are within 1e-10 (largest
  3.1e-14). The four that are not are `coulomb.metric`, both engines at both
  thread counts: 3.7e-09 and 4.5e-09, 0.14% and 0.17% of the allowance. The
  conjugate view against the conjugate written out: 20 comparisons, the
  largest 2.7e-14. Both as on the first commit.
- **Peak resident size**, one process a row: 54.75 GiB for `energy.w` at
  both thread counts — twice A + B, A and B being 13.7 GiB each — beside
  `i7.t1_oovv` at 54.7 GiB, the largest of the 25 rows;
  `t1.svovv`, `wvovo.t1_virtual` and `lac.vovv` at 14.7, 14.5 and 13.7 GiB;
  the three (T) rows at 0.4 GiB. GNU time agrees with the binary's `VmHWM`
  to 4.2 MiB.
- **Named and not run**, at both thread counts (exit 3, by design): the 7
  rows of tier 2 — `t2.vvvv` (93.4 GiB) and `wvvvv.t1` (99.2 GiB) as "plan
  only (tier 2)", each with its stated call sites, and five of 3.0 to 100.2
  TiB.

The Rust sources that ran on the recording host are this commit's. The stage
logs record `636fc7a6` with the changes uncommitted; their hash of the diff is
of the diff as git 2.43 prints it, which abbreviates blob hashes differently
from the editing host's git, so files were compared instead: 19 of the 20 Rust
files hash the same on both hosts, and the twentieth, `l1/gate.rs`
(`13d271f8…` as it ran), differs in one sentence of its module documentation
— which of the four measurements is the null — corrected after the run. No
code differs.

### Checks run

- **Editing host** (rustc 1.99.0, Intel Core Ultra 7 255H under WSL2, the
  local TBLIS prefix of v2.0-beta2 for zen3), on the tree of this commit:
  `cargo fmt --all -- --check`; clippy for the workspace and with `tblis`,
  `-D warnings`; rustdoc both ways; the package's tests with TBLIS (138
  passed, in debug and in release); `cargo test -p tcontract --release`
  (397 passed, 1 ignored); the seed tests in release with the reference
  vectors of `a5fd359e` and the anchor bundle (54 passed); the binary's
  tests in release with TBLIS (42 passed); the engines on the route's own
  operands and output (20 calls, both engines, worst `5.88e-16`);
  `seed-accept` at 1 and at 4 threads (13 of 13 golden tensors byte for byte,
  the bundle's 46 files as indexed) and the acceptance set (8 calls, 22 arms)
  at both thread counts, exit 0; `cargo +1.89.0 build --workspace
  --all-targets`; `cargo check --workspace --all-targets --target
  aarch64-apple-darwin`; `cargo deny check bans` (exit 0, with the
  unused-dependency advisories it already reported);
  `scripts/check-no-public-rayon.sh`; the Python tests (the gate summary's 8,
  the sync script's 8, `idle_cpus`'s and `tblis_decision`'s) and
  `zqcbench_seed_sync.py --check`.
- **Recording host** (rustc 1.99.1, AMD EPYC 9575F; job 354, 48 GiB, 3 m 14 s,
  shared `research` partition, 16 CPUs, 2026-12-11): `cargo build -p
  tcontract-capi`; `cargo test --workspace` (1036 passed, 0 failed, 1
  ignored); `cargo test -p tcontract-bench --features tblis` (138 passed);
  `cargo test -p tcontract --release` (397 passed, 0 failed, 1 ignored); the
  seed tests in release with the reference vectors and the bundle of
  `a5fd359e` (54 passed); the binary's tests in release with TBLIS (42
  passed); the engines on the route's own operands and output (20 calls, both
  engines, worst `5.88e-16`); the sync check and its 8 tests; the gate
  summary's 8 tests; `idle_cpus`'s 7 and `tblis_decision`'s 6; rustdoc for
  the workspace and with `tblis`.
- Not rerun, because nothing they cover changed: the ISA-specific gates (no
  dispatch or kernel path is touched).

### The attempts that are not results

- Jobs 350 and 351, the first submission of the two stages, were cancelled
  before they measured anything: the task directory's anchor bundle still
  had the index of the first package (manifest `a75c69ef…`), and `seed-accept`
  and every row refused it for the tree's manifest (`802ee177…`). The bundle
  of the new package — the same 46 operand files, with an index naming the
  new manifest — was made beside it; the first package's is left as it was
  for the runs recorded before.
- Jobs 352 and 353, the resubmission, failed on a path. The override I gave
  `sbatch --export` had an empty `$T` (the variable was not set in the shell
  the command was typed in), so both jobs looked for the bundle at
  `/anchor-bundle-a5fd359e/zqcbench-seed-v1`. Job 352 exited 1 on every
  invocation; job 353 failed exactly one test in three of its invocations —
  `the_anchor_bundle_is_the_manifest_s`, on that path — and passed every
  other check. Their outputs are kept as `results/discarded-tier1-352/` and
  `results/discarded-checks-m1-353/` on the recording host and are not
  results. The job script now names the new package's bundle and vectors by
  its own default; jobs 354 and 355 are the ones cited.

## The gate's measurement

`seed-gate` asked one question of each call of an anchor row — does the call
take the same time on the seeded operands as on the recorded ones — and
measured the two from two separately allocated buffers, once each. Three
things could make a difference that is not the operands': where a buffer was
placed by the allocator, the denormal elements a buffer had carried before
(an output buffer is reused), and the order of the measurements. The gate now
holds all three still:

- **One block a call.** The call's distinct arrays are read from one
  page-aligned block, each at a page boundary. Before a measurement an arm's
  values are copied into it, outside anything timed, and what was written is
  checked against its source, bit for bit. Recorded and seeded operands are
  timed at the same addresses.
- **Four measurements a round**, in one order: recorded, seeded, recorded
  again, recorded a third time. The recorded-again measurement is the null:
  what the same operands take when they are measured a second time. A
  settling round is measured and dropped first, so that the allocator has
  given the output buffer its steady address before anything is counted (the
  first measurement of a process wrote it elsewhere).
- **The rule, declared before any run**: seeded/real departs from 1 by more
  than twice the null's departure and at least 5%.
- **What is reported per cell**: every raw sample; the pooled statistic of
  each measurement; the four ratios; the spread within a run; the engines'
  agreement on each arm; the addresses of the block and of the output buffer;
  what the kernel says of the block (anonymous huge pages, NUMA node); and a
  census of the values (elements, zeros, subnormals).
- **Across processes**, `zqcbench_gate_summary.py` pools the runs: per cell
  the median of each ratio over the runs with its least and greatest value,
  in how many runs the cell departs, the run-to-run spread beside the largest
  within-run spread. A cell that departs in one run and not in another is
  reported as departing in that run.

The declared run is `--statistic median --rounds 8` with the defaults of 5
samples after 1500 ms of priming, five processes at each thread count, the
summarizer over the five; it is in the README of the harness and was written
before the gate ran anywhere exclusive.

## What is left

- **The gate on an exclusive node**: the declared run, at this commit. Its
  record is `2026-12-12-zqcbench-seed-gate.md`, the follow-up of this
  worklog — run on HPC2, no cell departing; what that run leaves open is
  listed there — and its rerun with the output written into one buffer of
  the call's is `2026-12-13-zqcbench-seed-placement.md`.
- **Against a recorded output, only the anchors.** 15 calls of 12 rows are
  compared with what the application recorded; every other row that runs is
  checked across the two engines only — at the reference extents no recorded
  output exists for any of the twelve.
- **Away from the reference extents, unverified**; `--l2` is refused for a
  realized row.
- **Tier 2**: 7 rows, named and not run, never generated, allocated or
  shrunk. The two of them that were in the original 14-row plan
  (`pbc_rccsd_corpus/t2.vvvv`, `pbc_rccsd_corpus/wvvvv.t1`) state their call
  sites so that the plan covers them and remain `plan_only`.
- **Target 2.2 and the whole revised ZQCBench suite are not complete.**
