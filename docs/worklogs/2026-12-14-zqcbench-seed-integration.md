# zqcbench: the seed branch integrated with the alignment summary and the experiment readers, on main

> Seventh step of the ZQCBench seed member on this branch, after
> `2026-12-14-zqcbench-seed-alignment.md`. An integration, not a measurement:
> the two reviewed commits that sat beside the branch — the gate summariser's
> alignment columns (`cd7743ea`) and the seed-align experiment's protocol and
> readers with their CI tests (`d430c522`) — are cherry-picked onto
> `zqcbench-seed-v1`, and the branch is rebased onto local `main` (`eafb60c0`).
> Ten commits replayed, every one patch-identical to what it was, no conflict
> to resolve; the tree at the integrated tip is the tree of the two picks
> together plus `main`'s sixteen lines in two kernel files. **Nothing under
> `crates/` or `benchmarks/src` changes in the two picks, the gate is as it
> was, and no gate was rerun.** This commit adds this file and nothing else.
>
> The worklogs keep the commit IDs and binary hashes their measurements were
> made at; they are not rewritten. The table below maps each old ID to its
> replayed commit.

## What was done

1. **Inspected.** `tcontract-rs` was clean on `zqcbench-seed-v1` at
   `54f0895a`; the two worktrees of the reviewed commits
   (`tcontract-rs-summary-alignment` at `cd7743ea`,
   `tcontract-rs-experiment-scripts` at `d430c522`) were clean and are not
   touched. Both commits have `54f0895a` for their parent and touch disjoint
   files (3 and 15), so neither could conflict with the other.
2. **A safety net** for the history the rebase rewrites, in the repository's
   own naming: the branch `backup/zqcbench-seed-v1-54f0895a`. The pre-rebase
   commits stay reachable through it and through the two worktree branches.
3. **The cherry-picks**, in the order asked: `cd7743ea` (`-x`, so the message
   names the commit it came from), then `d430c522`. Both applied cleanly;
   `git patch-id --stable` of each pick equals its source's
   (`6a8e429f…` and `10997b8a…`), and the tree after the second is the tree
   of either source plus the other's diff exactly.
4. **The rebase.** `main` was read immediately before it (`eafb60c0`, *fix(kernel):
   apply_order is a no-op on an empty (dtype-off) menu*, #249) and that commit
   was the target. `git rebase` replayed the ten commits without stopping:
   neither `.github/workflows/ci.yml` nor the ZQCBench README conflicted,
   because `main`'s one commit since the merge base (`886ccee6`) touches
   `crates/tcontract-kernel/src/select/host.rs` and its tests alone and the
   branch touches neither. `git range-diff 886ccee6..a65dac37 eafb60c0..HEAD`
   reads `=` for all ten. `git diff a65dac37 15bebe2b --stat` is `main`'s two
   files, 16 insertions, and nothing else.

| before (as the records cite it) | after the rebase | subject |
|---|---|---|
| `3f602fd7` | `9880facf` | benchmarks: add ZQCBench seed generator and acceptance path |
| `636fc7a6` | `3c9e70c9` | benchmarks: extend ZQCBench tier-1 correctness coverage |
| `8d6ab6d7` | `72354575` | benchmarks: realize the twelve remaining ZQCBench tier-1 rows |
| `80a9706f` | `7106c4de` | benchmarks: record the ZQCBench seed timing gate on an exclusive node |
| `6dc9a12f` | `3f2cd69b` | benchmarks: write the seed gate's output into one buffer of the call's |
| `4dde132a` | `c0e87d00` | benchmarks: record the seed gate's rerun with the output at one address |
| `730a121b` | `d6d1625d` | benchmarks: add the seed-align experiment on the output's address |
| `54f0895a` | `46cc0978` | benchmarks: record the output-alignment experiment and its findings |
| `cd7743ea` (pick `316c6e49` before the rebase) | `9496e9ea` | benchmarks: the gate summariser reports the output's alignment |
| `d430c522` (pick `a65dac37` before the rebase) | `15bebe2b` | benchmarks: carry the seed-align experiment's protocol and readers |

`a65dac37` was the integrated tip between the picks and the rebase; it is on
no branch now, and `backup/zqcbench-seed-v1-54f0895a` holds `54f0895a`.

## The records keep what they were measured at

The three binaries the gates and the experiment ran were built from the
pre-rebase commits, and the worklogs and the cluster's records say so:
`a3ff93568bd4…` (16,116,536 bytes; `8d6ab6d7`, jobs 14475771 and 14477915),
`d3a102b50f6a…` (16,129,920 bytes; `6dc9a12f`, jobs 14492294 and 14493984) and
`dc36a92d840e…` (16,261,000 bytes; `730a121b`, the seven jobs of the alignment
investigation). None of those IDs is on the branch as it stands, and none of
those binaries is rebuilt here: the table is how an ID in a worklog is read,
and a binary is the binary of the ID it names. No record is edited to make an
old binary appear to come from a replayed commit.

Local `main` is six commits behind the last-fetched `origin/main` (`22d802d3`:
two release trains, a `Registry::select` error-path fix, the CI lane that
tests it and a changelog move). Nothing was fetched for
this integration, and the rebase target was local `main` as it stood; before
the branch is proposed for merge it is to be rebased again, on whichever
`main` is current then, and the table extended.

## What `main` brought, and why the gate was not rerun

`eafb60c0` gives `apply_order` an early return on an empty menu: a dtype
turned off by the feature set has one, and the table order tripped a
`debug_assert` in a debug build where the caller reports `Unsupported`
(#248). The campaign builds the harness with the default feature set, all four
`dtype-*` on, so no menu it orders is empty and the new branch is not taken.
It is nevertheless a change in `crates/tcontract-kernel`, and by the alignment
investigation's second finding a time of the plan engine is the time of one
binary: a binary built at the integrated tip differs from the gates' binaries
in that crate as well as in the harness. So the conditional verdict of job
14493984 stands as the verdict of the binary and the commit it names
(`d3a102b5…`, `6dc9a12f`), nothing here extends it to another build, and every
comparison the campaign makes is to be made within the one build it pins. The
five-hour gate was not rerun for the consolidation; the correctness coverage
the change touches was (below).

## Checks run

On the workstation through its Slurm (job 875, 6 CPUs, 7 GiB; rustc 1.99.0),
on the tree at `15bebe2b`:

- **Python, as CI's `scripts` job runs them**: the summariser's 19 tests; the
  six readers of the seed-align protocol — `align_summary` 19, `shift_summary`
  15, `check_placement` 13, `plans_compare` 9, `symbols` 7, `disasm_compare`
  9: 72; the seed sync's 8, `idle_cpus`' 7 and the TBLIS decision's 6;
  `zqcbench_seed_sync.py --check` against the corpus checkout at `aa60ad5`
  (it contains the pinned `a5fd359e`, and no seed file changed since);
  `py_compile`, `bash -n` of the shell scripts and `check-agent-skills.py`.
  All pass.
- **`cargo fmt --all -- --check`**, and **`cargo clippy -p tcontract-bench
  --all-targets --features tblis -- -D warnings`** against this device's TBLIS
  prefix: clean.
- **The package's tests with TBLIS**, `cargo test -p tcontract-bench --features
  tblis`: 151 passed and 1 failed over the nine targets. The one is
  `the_census_counts_zeros_and_subnormals`, and it is this device's doing, as
  the tier-1 and placement logs recorded before: the `libtblis.so` of the
  DIRAC tree the prefix points at sets FTZ and DAZ in the MXCSR when it is
  loaded (`mxcsr_probe.py`: `0x1fa0` before, `0x9fe0` after, in the loading
  thread and in a thread made after), so no subnormal survives to be counted.
  The same binary with the two bits cleared after the library's constructor
  (`LD_PRELOAD` of `unset_ftz.c`, a check of this device and used by nothing
  that measures) passes 60 of 60. HPC2's library leaves the register alone.
- **The kernel tests of `main`'s change**: `cargo test -p tcontract-kernel
  --lib`, 88 passed with the default features and 87 with
  `--no-default-features --features std,dtype-f64,dtype-c64` (the lane in
  which a menu is empty), the new `apply_order_on_an_empty_menu_is_a_noop`
  among the two `apply_order` tests.
- **rustdoc** with warnings refused: `cargo doc -p tcontract-bench --no-deps
  --features tblis` and `cargo doc --workspace --no-deps`.
- **A native release build** of the tree (`-C target-cpu=native -C
  link-arg=-Wl,--allow-shlib-undefined`, `--features tblis`; binary
  `a187f71afd55…`, 16,077,024 bytes, loading the prefix's `libtblis.so`,
  `c76cbcc25c17…`), and with it, pinned through `pinned.sh` and with the two
  bits cleared as above, `seed-accept` and `seed-verify --rows all` at 1 and
  at 4 threads (the idle guard discarded a first attempt of each for cores
  busier than 5% and the second was valid; both logs keep both): 13 of 13
  golden tensors byte for byte; 70 rows accepted (63 of
  tier 1, 7 of tier 2; 30 `measured_reference`, 40 `declared`); the anchor
  bundle's 46 files, 225,942,512 bytes, every size and SHA-256 as indexed; 37
  calls through the engines, 84 engine arms, none disagreed, 29 calls named
  above `--max-gib 2`, `coulomb.metric` within its rounding allowance as
  recorded (exit 3 by design). A correctness smoke of this tree on this
  device, not a timing, and not the binary the campaign pins.

## The summariser on the recorded gates

`zqcbench_gate_summary.py` as it was at `54f0895a` and as it is at `9496e9ea`
were run on the raw CSVs of job 14477915 (the allocator-era record, whose CSV
carries no `output_policy`) and of job 14493984 (one buffer), at 1 and at 4
threads. Exit statuses equal (0 and 0, four times). The report is byte for
byte the old one up to the section the new one adds — *the output's alignment,
read from the runs' `output_*` addresses: reported, never a condition of the
gate* — and ends with the same two lines. In the summary CSV the 40 (allocator
era) and 41 (one buffer) columns are a prefix of the 46 and 47, every old cell
equal, and the six new ones are last: `output_alignment`,
`output_alignment_runs`, `output_mod16`, `output_mod32`, `output_mod64`,
`output_page`. The allocator-era record reads `mixed` where its cells moved
(20 cells at 4 threads), as the pick's message says it does.

## CI

The `scripts` job lists every test of `benchmarks/scripts` once, the six
readers included (checked against the directory). `PROTOCOL.md` as carried
digests `8ea28a3d…`, the digest its commit message declares. What CI does not
do is unchanged and still open: its clippy and rustdoc run without the `tblis`
feature, so that code is linted only where a prefix exists — here, on this
device.

## What this commit is to the campaign

The tip of `zqcbench-seed-v1` after this commit is the harness revision the
campaign branch `campaign/zqcbench-seed-v1` records; this commit changes this
file only (`git diff --stat 15bebe2b HEAD`). The binary the campaign pins is
built on HPC2 from that tip by the campaign's own build script and is recorded
there, in that repository's worklog: a commit cannot hold its own hash, and
the binary's hash belongs beside the toolchain and the TBLIS prefix it was
built with.

## Not done here

- The timing gate is not rerun and its conditional verdict is not extended to
  the integrated tip; the 51 tier-1 rows that are not anchor rows are not
  timing-gated.
- Away from the reference extents, timing is unverified.
- Tier 2 is not run: 7 rows, 93.4 GiB to 100.2 TiB, no host named.
- The corpus repository stated no license at the time; MIT was added on
  2026-12-15 at commit `400a8d1` of the pull request's rebased history
  (`41d5a13f` before the rebase, `33e5717f` before the history cleanup; root
  `LICENSE`, copyright 2026 Ning-Yuan Chen; the whole repository at
  `576d078`).
- Nothing here is a campaign result, and Target 2.2 and the revised suite are
  not complete.
