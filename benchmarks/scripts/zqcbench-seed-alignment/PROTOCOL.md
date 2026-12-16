# Output alignment and the binary shift: the protocol

Declared on 2026-12-13, before any measurement of this task was made. The
rules here do not change after a result is seen; what is added later is
dated and marked as added.

Branch `zqcbench-seed-v1` of tcontract-rs. The experiment commit is
`730a121beffb86dafeaa34406ab8f9f7dd1a3eb2` (the `seed-align` command and the runner's output view). The
corpus commit is `a5fd359eeb88b81a6099085bcac2bc6c04225e87`. The recorded
gate this investigates is `place-gate-14493984` (binary `d3a102b5…`, commit
`6dc9a12f`) against `gate-14477915` (binary `a3ff9356…`, commit
`8d6ab6d7`).

> Added 2026-12-15. This protocol and its recorded gate/smoke results belong
> to the previous ZQCBench seed baseline: corpus commit `a5fd359e`, the
> 127-tensor/46-file manifest (225,942,512 bytes) and the binaries built from
> it. The active contract is corpus commit `9d290237` (121 tensors, 37
> anchor-bundle files, 159,054,256 bytes, one canonical call per row); those
> results do not cover the changed active contract and are historical
> evidence only.

## 1. The questions

1. Does the output's alignment alone change a call's time, when the output
   stays in one allocated block and only its start offset changes?
2. What moves the plan engine's time between the two recorded binaries:
   `energy.coulomb@` by −5.35% (1 thread) and −5.05% (4), and
   `df.mo_vo_right@k0-1` by +4.12% and +4.32%? Code layout, output
   placement, heap state, or a real execution-path change.

Nothing here is a gate result. The seeded/recorded verdict of
`place-gate-14493984` stands as it is; the gate's tolerance, its threshold
(5%, beyond twice the null) and its decision are not touched.

## 2. What is held still

- Node `cpu3-7` (AMD EPYC 7763), partition `a128m512ue`, `--exclusive`,
  4 CPUs, 16 GiB, `--cpu-freq=Performance` on `sbatch` and on `srun`. The
  governor is read on the four cores before anything is built, and before
  and after every run; `scaling_cur_freq` is sampled about once a second.
  Turbo is on (`cpufreq/boost` is root's): this is not a fixed frequency and
  is not called one.
- 1 thread on the first core of one L3 domain; 4 threads on four cores of
  one L3 domain. Pinned through the commit's `benchmarks/scripts/pinned.sh`.
  Measurements are sequential; nothing else of the job runs while one is
  made but the frequency sampler, whose processor time per run is recorded.
- Engines `plan` then `tblis`, in that order, every measurement. TBLIS
  `v2.0-beta2` for zen3, the build of the recorded gates (`$TBLIS_ROOT`,
  its `PROVENANCE`). 1500 ms of priming, 5 timed samples, the median of
  them: the gate's own.
- The operands the application recorded (anchor bundle `a5fd359e`), copied
  into one page-aligned block before every measurement outside anything
  timed, and checked bit for bit. Within a process the operands are at the
  same addresses in every measurement.
- The floating-point control register is read on the node after the TBLIS
  library is loaded (`mxcsr_probe.py`); FTZ or DAZ set there would be a
  condition of every measurement.

## 3. Milestone 1: the controlled alignment experiment

**Command.** `zqcbench seed-align` of `730a121beffb86dafeaa34406ab8f9f7dd1a3eb2`. It is not the gate and
the gate does not call it.

**Calls.** Four, each through both engines:

| call | m, n, k | output | why |
|---|---|---|---|
| `pbc_r_ri_gw_corpus/sigma.green@call001` | 3364, 1, 58 | 3364 c64 = 53,824 B | where TBLIS read 4–6% apart between alignment classes |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k0` | 58, 58, 18144 | 3364 c64 | the same output size, a long sum: the control |
| `pbc_r_ri_gdf_hf_corpus/energy.coulomb@` | 1, 1, 90828 | 1 c64 | a shifted plan-engine cell; its output is 16 bytes |
| `cd_ri_ao2mo_corpus/df.mo_vo_right@k0-1` | 9072, 4, 58 | 36,288 c64 = 580,608 B | the other shifted plan-engine cell |

**The one variable.** One page-aligned block per call (`Arena`), allocated
when the call is prepared and never moved, sized to the output and the
furthest offset. The output is written at one of eight offsets of it, in
bytes: `0, 16, 32, 48, 64, 80, 4096, 4112`. Of them: 0, 64 and 4096 are
64-byte aligned; 32 is 32-byte and not 64; 16, 48, 80 and 4112 are 16-byte
only. 4096 and 4112 are the same two alignments on the next page (4112 is
where the allocator puts a block it maps: a page and 16 bytes). No two
allocations are compared: the block, its page and its neighbours are the
same at every offset.

**A measurement.** The recorded operands are copied into the block and
checked; the output's view at the offset is cleared outside anything timed;
the engines run, each writing into the view. The address each engine wrote
at is read back from the runner, and must be the view's, with the distances
from the 16-, 32- and 64-byte boundaries that the offset says. Otherwise the
call is not measured again and the process says so.

**Arms.** Each offset is measured twice in a row: the *offset* arm, which
counts, and the *null* arm, the same offset again right after. Before the
first round that counts, every offset is measured once and dropped.

**Order.** In process `p` (from 0) and round `r` (from 0) the offsets are
tried from index `(p × rounds + r) mod 8` on, ascending and round. With
eight processes and two rounds every offset is first exactly twice at each
thread count, and none is always first.

**Size.** 8 processes × 2 rounds at 1 thread, and the same at 4 threads.
Per call, engine, offset and thread count: 80 samples of the offset arm and
80 of the null.

**The statistic.** For a call, engine, thread count and offset `o`:
`T(o)` is the median of every offset-arm sample pooled over the processes
and rounds; `N(o)` the same of the null arms.

- Effect of an offset: `E(o) = T(o) / T(0) − 1`; offset 0 is the reference.
- The null at an offset: `ν(o) = N(o) / T(o) − 1`; the run's null is
  `ν = max_o |ν(o)|`.
- Per process: `E_p(o) = T_p(o) / T_p(0) − 1` and `ν_p(o)`, on that
  process's own samples.

**The rule, declared now.** An offset *differs* from offset 0 for a call,
engine and thread count when both hold:

(a) `|E(o)| > max(2ν, 0.01)`;
(b) in at least 6 of the 8 valid processes `E_p(o)` has the sign of `E(o)`
    and `|E_p(o)| > |ν_p(o)|`.

Alignment *changes the time* of a cell when at least one offset differs from
offset 0. Two offsets `a` and `b` *differ from each other* under the same
rule with `T(b)/T(a) − 1` in place of `E(o)` (and per process). The floor of
1% is this experiment's, because the effect to reproduce is 4–6%: the
gate's 5% is not borrowed.

**What is read off the result, in these terms.**

- Reproduced: for `sigma.green@call001` and TBLIS at a thread count, the
  16-byte-only offsets differ from the 32-byte one, in the direction and of
  the size seen between processes (101.4–102.4 µs against 107.0–107.8 at 1
  thread; 47.84–47.95 against 49.88–50.28 at 4).
- A 16/32 boundary: every 16-byte-only offset differs from offset 0 and
  offset 32 does not. A 32/64 boundary: 32 and the 16-byte-only ones differ
  and 64 and 4096 do not. Continuous with the address mod 64: offsets of one
  class differ from each other. Depends on the page: 0 and 4096, or 16 and
  4112, differ while offsets of one class within a page do not.
- Stable: the same reading at 1 and at 4 threads, and in each process.

**Validity gates.** A process is *valid* only if every one holds:

1. The stage is `OK`: the node the job's alone, the four cores at the
   `performance` governor, the binary's digest unchanged from start to end.
2. Every row has `mismatch = no`, an empty `agreement` or one within 1e-10
   (or the call's allowance), and an `output_at` that is the view's with the
   residues the offset says (the command refuses otherwise).
3. One `arena_at` per call and process, at a page boundary; one
   `buffer_a`/`buffer_b` pair per call and process.
4. `real_sha256` of a call is one value over every process and thread count,
   and is the `real_sha256` the recorded gate has for the call
   (`place-gate-14493984`, `gate-*-r*.csv`).
5. Every sample positive, and 5 samples in every row that counts.

A process that fails a gate is excluded and listed. With fewer than 6 valid
processes at a thread count that thread count is INCONCLUSIVE. Whether the
last engine's output (`output_sha256`) is the same bits at every offset is
reported, not gated.

**What would be said.** "Confirmed" only under the rule above; otherwise the
measured bound: the largest `|E(o)|` that did not clear it, with the null,
per engine and thread count. Nothing is said about calls, machines or
conditions not measured.

## 4. Milestone 2: the plan-engine shifts

**(A) The two recorded binaries, interleaved.** `old` is the retained
`binary-a128-a3ff93568bd4`, `new` the retained `binary-a128-d3a102b50f6c`
(their sha256 read before and after), and `exp` the native build of
`730a121beffb86dafeaa34406ab8f9f7dd1a3eb2`. All three have `crates/` and `benchmarks/src` byte for byte
identical (tree `74877e2c…` and `b38d2f5b…` at `8d6ab6d7` and `4dde132a`).
What differs is the harness: `old` allocates the output afresh for each
measurement, `new` and `exp` write it into one buffer of the call's.

Each run is the declared gate, whole: `seed-gate --threads t --statistic
median --rounds 1 --prime-ms 1500 --reps 5 --csv …`, on the node, pinned.
Four cycles at each thread count; in cycle `k` (from 1) the three run in the
order turned by `k` (1: old, new, exp; 2: new, exp, old; 3: exp, old, new;
4: old, new, exp). So 12 processes at each thread count, 4 of each binary.

Read per cell, engine and thread count: each process's `real_s`; the median
of a binary's 4 processes and their least and greatest. The shift of a
binary against another is `median / median − 1`. *Reproduced* when the four
processes of one all lie beyond the four of the other and `|shift| > 1%`;
*not reproduced* when the ranges overlap and `|shift| ≤ 1%`; else
inconclusive. `real_again_over_real` and `real_third_over_real` are each
process's own null. The two shifted cells are read first, then every cell
of the plan engine, to see whether anything else moves with the binary.
`exp` against `new` is also the check that the refactor left the gate as it
was.

**(B) Counters, if the node allows them.** `perf stat` is tried first on
the node (`/usr/bin/perf`; the login node has `kernel.perf_event_paranoid =
3`, which refuses unprivileged counting). The refusal or the counts are
kept. If counts are to be had, each binary runs at each thread count
`seed-gate --rows <the row> --rounds 1 --prime-ms 0 --reps N` under `perf
stat -e cycles,instructions,branches,branch-misses,cache-references,cache-misses`
for `N = 100` and `N = 5000`, for the row of each shifted call; the `exp`
binary also one engine at a time (the two retained binaries are run with
both engines: with one engine selected, `run_operands_into` of `new` empties
the caller's buffer, a defect this task found and `730a121beffb86dafeaa34406ab8f9f7dd1a3eb2` fixes).
The count of a call is the slope between the two `N`. *Unchanged* when the
slopes of `old` and `new` agree within 0.1%. If counting is refused the
error is the record and the attribution rests on timing and plan metadata.

**(C) The output path and the held buffers, in one binary.** `seed-align` of
`exp` on `energy.coulomb@` and `df.mo_vo_right@k0-1`, both engines, both
thread counts, 2 processes × 2 rounds, in four modes: `arena` with 0 held
buffers (Milestone 1's), `arena` with 15, `fresh` with 0, `fresh` with 15
(`--held`: buffers of the output's size kept alive, allocated after the
operands' block and before the output's). `fresh` allocates a zeroed
buffer per measurement, as `old` did. Per mode: the median of the pooled
samples of each arm. A mode *differs* from `arena`/0 when its median ratio
is beyond `max(2 × the larger null of the two modes, 1%)` and on the same
side in both processes. Operand addresses must be one pair per call over the
four modes of a process.

**(D) The plan.** The complete `PlanReport` of every call, as `{:?}` gives
it: from `exp` (`seed-align … --prime-ms 0 --reps 1`, `*.plans.txt`), and
from each retained commit by a probe built on it in a worktree of its own
(a patch kept in this directory that prints the report where the runner
builds the plan; the retained binaries are not rebuilt). Also: the planner's
own input lines of the two recorded gates (`verify-*.out`: tuning class,
default menu, caches, L3 domains, TBLIS), and `git diff --stat` of `crates/`
and `benchmarks/src` between the commits. *Unchanged* when the reports are
equal, text for text, per call.

**(E) The inputs.** From (A)'s CSVs: `real_sha256` of each call is one value
over the three binaries, and `buffer_a`/`buffer_b` are one pair within a
process over every arm; `mismatch = no` in every row and every `agreement_*`
within 1e-10 or the allowance. From Milestone 1: the same, and
`output_sha256`.

**(F) The register.** `mxcsr_probe.py` on the node with the TBLIS library
that times, in every measured stage.

**(G) Added if (A) reproduces a shift and (B) is refused.** Three more
builds of `730a121beffb86dafeaa34406ab8f9f7dd1a3eb2` that differ from `exp` only in where the code lies:
a function of 16, 32 or 48 bytes added before the complex AVX2 kernels
(`crates/tcontract-kernel/src/kernels/x86/avx2_complex.rs`), in a worktree
of its own, never committed. Each is measured with `seed-gate --rows
pbc_r_ri_gdf_hf_corpus/energy.coulomb,cd_ri_ao2mo_corpus/df.mo_vo_right
--rounds 1`, 4 processes at each thread count, interleaved with `exp` under
the rule of (A). The addresses of the kernels' symbols (`nm -n`) are the
record that the pad moved them. If the plan engine's time moves by the rule
between builds of one source, code position is shown to be able to move it.

## 5. What decides the attribution

For each shifted cell:

- *A real execution-path change* if (D)'s reports differ, or a plan note
  differs between the binaries. Reported on its own.
- *Output alignment* if Milestone 1 finds the plan engine's time changes
  with the offset for that call, and (C) agrees.
- *Heap state (the output path)* if the plan is the same, the inputs are the
  same, and (C) finds a mode differs while Milestone 1 finds no offset does.
- *Code layout* if the plan is the same, the inputs are the same, the counts
  are unchanged where they can be read, (C) finds no mode differs, and (A)
  reproduces the shift between binaries of one engine source.
- Otherwise: bounded. What is shown unchanged (plan, inputs, counts where
  readable), what was seen to move, and what remains unresolved are stated.

No engine code is changed to make a time agree.

## 6. Records

`scratch/zqcbench-seed-v1/align-smoke-<jobid>/`, `align-1-<jobid>/`,
`align-2-<jobid>/` and `build-<stage>-<jobid>/`, each with `SHA256SUMS`;
`PROVENANCE.txt`, `node.txt`, `mxcsr.txt`, every CSV, `*.plans.txt`,
`perf-*.txt`, the probes' logs, the frequency sampler's readings. Copied to
the workstation under `tmp/zqc_seed_rust_port/hpc2/results/` and checked
against the digests.

## 7. Jobs

One submission each; none repeated to replace a result.

| stage | what | limit |
|---|---|---|
| `align-smoke` | the node check, the build and the tests, `perf` tried, a short `seed-align` at both thread counts, one process of the production gate against the `new` binary | 2 h |
| `align-1` | Milestone 1 | 4 h |
| `align-2` | Milestone 2 (A)–(F), and (G) if its condition is met | 6 h |

## 8. Added on 2026-12-13, still before any measurement

No rule above changes. What is added is where things are recorded and how
the work is split into jobs.

- **The experiment commit** is `730a121beffb86dafeaa34406ab8f9f7dd1a3eb2`
  (in place of the placeholder above).
- **Where the code lies** (section 4, compiled-binary effects): the
  comparison of the three binaries' symbols, in address order, is made
  inside the recorded job (`symbols.py`, output `symbols.txt`, the `nm`
  listings beside it), not by hand on the login node. It reports, per pair
  of binaries, how many common code symbols lie at the same address, the
  commonest distances, and per family of symbols how many moved by a
  distance that is not a multiple of 64 bytes. A description for the record:
  it proves nothing by itself.
- **The jobs.** Milestone 2 is two jobs, each submitted once: `align-2`
  holds (A), (C), (D), (E) and (F); `align-3` holds (B) if the node gives
  counts and otherwise (G), which it decides itself at its start with a
  probe that is recorded (`route.txt`: `perf stat` on a command that is
  nothing, and `perf_event_open` directly), and writes `ROUTE`. The
  `--time` limits are 5 h and 3 h.
- **The pads of (G)** are a function put before the complex AVX2 kernels,
  of a size the build makes of 16, 32 or 48 bytes by design; what it came
  to, and how far the kernels moved, is read off the binaries (`nm -S`),
  and that is the record.
- **The smoke** also runs the production gate of `exp` and of the retained
  `new` binary, two processes each at each thread count, on the rows of the
  four calls: the check that the refactor left the gate as it was.
- **Cargo's home.** The experiment's build names a cargo home of this task's
  own (`scratch/zqcbench-seed-v1/cargo-home-alignment`), where the two
  recorded gates named the shared `tools/cargo`. The sources are the same
  vendored directory and the build is offline, so nothing of the registry is
  read and the build does not depend on the home; the shared home's
  package-cache lock is every task's to wait for, and another task's `cargo
  vendor` held it while this was prepared. The toolchain (rustc 1.100.0,
  0ef1bc386 2026-11-09; cargo 1.100.0), TBLIS and the flags are the recorded
  gates'.


## 9. Added on 2026-12-14, after the smoke, before any measured job

No rule above changes. What is added is what the smoke (job 14511587,
`cpu3-7`) left, three corrections of the readers that the records showed to
be needed, and a change of node that the measured jobs are given.

- **The smoke ran as asked, and its marker is FAILED.** Every step of it
  that built, tested or measured ended with the status asked for: the
  build (240 s), the harness's and the kernel's tests, seed-accept,
  seed-verify (37 calls through the engines, 84 arms, none disagreed; the
  previous 127-tensor/46-file manifest), the
  short `seed-align` at 1 and 4 threads, and the production gate of `exp`
  and of the retained `new` binary. Its one failure is in the last step,
  the reading of the gate group: `shift_summary.py` stopped on the row of a
  call that is an alias row (one buffer read twice; the CSV leaves
  `buffer_b` empty, and the reader took the distance of an address that is
  not there). That is a defect of the reader, not of a measurement.
- **Three corrections of `shift_summary.py`, found by running it on the real
  records.** An alias row has no distance B − A and is counted as such; the
  address of a cell's output is compared within a process, never across
  processes (the rule of section 4(E) was always one address in every
  measurement *of the process*; the reader had pooled the processes of a
  binary, which would have called every cell of every binary "moved"); and
  the first gate's CSV has no `output_policy` column, so nothing is
  required of where that binary wrote, as section 4(E) already said. The
  test of the reader now builds its records as the gate writes them: one
  buffer of its own for every process, an alias row among the calls, the
  old binary without a policy column, an output that moves within a
  process. The reader was run on the CSVs of the two recorded gates and of
  the smoke as a check of its reading, not as a measurement: the six cells
  it finds beyond 1% there are the six the placement worklog lists.
- **The smoke's gate group was read on the workstation**, from the CSVs
  fetched from the run directory and checked against its `SHA256SUMS`
  (`align-smoke-14511587.gate.workstation.txt`, kept beside the record,
  not inside it). It says: one digest of each call's operands over every
  process of both binaries; for the three calls with two buffers B − A the
  same in every process of both; `one_buffer` in both, one address of the
  output in every process; and `exp` against `new` on the rows asked for:
  `energy.coulomb@` plan +11.5% at 1 thread and +11.8% at 4 threads, the two
  processes of one beyond the two of the other; `df.mo_vo_right@k0-1` plan
  −0.2% and −0.9%; TBLIS within 0.6% except `sigma.green@call001` at 4
  threads (+2.2%, two processes). The refactor of the runner left the
  operands and the outputs' placement as they were; the engine's time on
  `energy.coulomb@` did not stay where the `new` binary's is.
- **A wording of `align_summary.py`** is corrected: a cell with fewer than
  six valid processes said "alignment does not change the time" above a
  table that might show otherwise. It now says `NO READING of this cell
  (INCONCLUSIVE: fewer than 6 valid processes)` and does not call what it
  shows a bound. The rule is as it was.
- **What the smoke's short record shows, which is no reading** (two
  processes of one round): TBLIS on `sigma.green@call001` is 5.9% to 6.6%
  slower at 1 thread and 4.8% to 6.1% slower at 4 threads at the four
  offsets aligned to 16 bytes only than at offset 0, with the null within
  0.6%; the offsets aligned to 32 and to 64 are within 0.4% of offset 0.
  No cell of the plan engine is beyond 0.45% of offset 0 at any offset. And
  in the block of `seed-align`, as in the gate, `energy.coulomb@` plan takes
  1044 µs in `exp`, where the retained `new` binary takes 935 µs and the
  retained `old` one 983 to 991 µs: the experiment's own build is a third
  layout of the same engine code, and section 4 is read with three builds:
  (A) interleaves `old`, `new` and `exp` and reads `exp` against each of the
  others as it reads `new` against `old`; (C) is made in `exp`; (G) is made
  against `exp`. Nothing of the design changes for this; it is recorded so
  that the reading is not mistaken for one made blind to it.
- **Counting is refused on the node.** The smoke's probe (its `perf.txt`):
  `kernel.perf_event_paranoid` is 3 and `perf stat` on a command that is
  nothing exits 255, "You may not have permission to collect stats". The
  instruction counts of section 4(B) are not to be had there, and the
  refusal is the record of it; `align-3` still decides its route by its own
  probe on its own node (`route.txt`), and the route expected is `pads`.
  What is left without counts is said as left: no instruction count of
  either binary is compared, so a difference of path that costs no time
  would not be seen by counts here.
- **`cpu3-7` was not to be had.** From 2026-12-13T23:15Z it is held by
  another user's job (14512140, a limit of six days). The measured jobs are
  given `--nodelist=<an idle node of a128m512ue>` on the command line of
  `sbatch`; the node check of each job refuses a node whose processor is
  not the retained builds' (`AMD EPYC 7763 64-Core Processor`, the model of
  `cpu3-7`, with which `target-cpu=native` was built and for which TBLIS
  is built), and `node.txt` records which node it is and whether it is the
  recorded gates'. Every verdict of these jobs is a comparison made within
  one job on one node, so none of them depends on the node's being `cpu3-7`;
  "reproduced" (section 4, rule A) is to be read as: on the node of that
  job. A time of these jobs is not compared with a time of the recorded
  gates as a verdict, only as a description, and that is said wherever it
  is done.
- **The floating-point control register** on `cpu3-7`, after the TBLIS that
  times is loaded: 0x1fa0, DAZ=0 FTZ=0, in the loading thread and in a
  thread created after the load (`mxcsr.txt`); it is read again on the node
  of every measured stage before its first run.
- **The first submission of Milestone 1 (job 14524439, `cpu3-8`, 02:29Z)**
  measured nothing. Its node check found the node as needed and then
  stopped, in its first second, at its own last line (the marker), on a
  variable that the edit of that morning had left unbound. Corrected in
  `stage.sh`; the run directory `align-1-14524439` holds `node.txt` and is
  kept; the second submission is the measured one.
- **A null pad is added to (G), before any pad is measured.** The pads are
  built in worktrees of their own; `exp` was built in another. A pad
  against `exp` would then be the pad and the making both, if a rebuild of
  the commit were to differ from `exp` by itself. So a fourth build is made
  as the pads are, with the same probe function and no nop in it
  (`pad-00.patch`, the binary `pad00`), in a worktree whose path is as long
  as theirs; it is read like a pad: `exp` against `pad00` says what the
  making alone does, a pad against `pad00` what the pad alone does. No rule
  changes: four processes at each thread count, each of the five builds
  once in each process, the order turned so that each is absent from one
  position and no two from the same.
- **The symbols are listed by name too.** `symbols.py` writes, besides its
  tables, the symbols of the complex AVX2 family (`kernels::x86::avx2_complex`,
  the family the shifted calls' plans name: `avx2.c64.planar.4x5`) in every
  build compared, with size, address, distance and the distance's class
  modulo 64; for the pads the probe function as well. A name that more than
  one symbol carries is not compared two by two, in either binary's list:
  there is no saying which of one build's is which of the other's. It is
  counted where it is left out.
- **The readers are tested in the job.** Before the first run of every
  measured stage the tests of the three readers (`test_align_summary.py`,
  `test_shift_summary.py`, `test_symbols.py`) run on the node.
- **The probes' binaries are read as the retained ones are**: size,
  sections, the compiler's comment and the symbols in address order, in the
  build directory of the stage that built them.
- **The instructions are compared function by function**, in place of the
  counts the node refuses. `disasm_compare.py` reads `objdump -d -C` of each
  binary and compares, for every function that two builds list under a name
  that each carries once, the number of its instructions and its text
  instruction for instruction, with what must differ when code only moves
  taken out: the address, the displacement of a rip-relative reference, the
  address of a jump's or a call's target beyond the function; the fill after
  a function's last instruction is not the function's and is not counted. It
  is run in `align-2` on `exp`, `old` and `new`, and in `align-3` on the
  pads. It is a description for the record: that the instructions are the
  same says that what was compiled is the same, not how many times each
  instruction runs, which is what (B) would have counted and the node
  refuses.
- **The node's `nm` and `objdump` do not demangle Rust's v0 names.** Two
  builds are compared name by name all the same; the names asked for are
  asked for as the node prints them; and a reading with the names demangled
  is made on the workstation, from the same binaries by their sha256, and
  kept beside the record. It is said of every such reading where it was
  made.
- **The first submission of `align-3` (job 14524852, `cpu3-8`, 08:05Z to
  08:10Z) built nothing and measured nothing.** Its route probe refused
  counting, as the smoke's had (`perf stat` exit 255, `perf_event_open`
  refused; `route.txt`), and chose the pads; the four pad builds stopped at
  the compile: the probe function carried `#[used]`, which rustc 1.100.0 does
  not allow on a function ("the `used` attribute can only be applied to
  statics"). The patches had been tried on the tree with `git apply
  --check`, never compiled, and the smoke builds no pad. The run directory
  and the build logs are kept (`align-3-14524852/`,
  `build-align-3-14524852/`). Corrected before the second submission, and
  compiled first on the workstation through its Slurm (jobs 780 and 781):
  the function is kept by a `#[used]` static that holds its address, with
  0, 16, 32 and 48 nops (3, 19, 35 and 51 bytes; the first submission had 1,
  16 and 32); and it is exported under a name that sorts before every
  mangled name of the kernel crate, because a crate's functions lie in its
  object in the order of their symbol names — in job 780, under its Rust
  name, the function lay after the kernels and would have moved nothing; in
  job 781 `tile_c64` lies 16, 32 and 48 bytes further on than in the null
  pad, and what lies before the pad where it was. The build stage now
  refuses to go on unless, in each pad's binary, `nm` shows the probe
  function before the kernels and the kernels moved by the designed
  distance. No rule of reading changes: a pad is read against `pad00` as
  (A) reads two binaries, and what each pad came to is the record.
- **What `align-2` (job 14524849) had shown before the second submission of
  `align-3`**, recorded so that the pads' reading is not mistaken for one
  made blind to it: the shift of `new` against `old` is reproduced for both
  cells (`energy.coulomb@` plan −5.08% at 1 thread and −5.19% at 4;
  `df.mo_vo_right@k0-1` plan +3.76% and +4.04%), and `exp`, a third build of
  the same engine source, differs from both on `energy.coulomb@` (+11.80%
  over `new` and +6.12% over `old` at 1 thread; +11.70% and +5.90% at 4) and
  from `new` on `df.mo_vo_right@k0-1` (−2.25% and −1.77%); of (C)'s sixteen
  readings one is beyond its floor (`energy.coulomb@` plan at 1 thread,
  `fresh` with 0 held: −1.03%, two processes, the floor 1.00%), the others
  within; the plan report of each of the four calls is the same text in the
  three builds; and no function common to two builds lies at the same
  address, while every function of the engine has the same text. Read also,
  from the symbol listings, where the three builds begin to differ: the
  first function that one build has and another has not is a formatting
  function of the standard library that the harness instantiates, near the
  start of the code, so that all the engine's code after it is displaced —
  by 15,136 bytes at the kernels between `old` and `exp`.
- **The second submission of `align-3` (job 14533747, `cpu3-9`, 08:54Z to
  09:10Z) built all four pads and measured nothing.** Its new build-time
  check caught a 16-byte alignment difference on the cluster's rustc 1.100:
  with 0 nops (`pad00`, 3 bytes) `ZQC_PROBE_PAD` was placed at a 4-byte
  boundary (`0x99e22c`) while `pad16`/`pad32`/`pad48` (with `asm!`) were
  16-byte aligned at `0x99e230`, so `tile_c64` jumped +32 from `pad00` to
  `pad16` (`0x9d7b90 -> 0x9d7bb0 -> 0x9d7bc0 -> 0x9d7bd0`) and skipped the
  mod-64 = 32 class. The build stopped before any measurement; its record
  (`align-3-14533747/`, `build-align-3-14533747/`) is kept. All four pad
  patches now carry 16, 32, 48 and 64 nops (baseline 16 nops for `pad00`,
  then +16/+32/+48 bytes), which the cluster's own job 14533747 already
  showed align to `0x99e230` and step `tile_c64` by exact 16-byte
  increments across all four mod-64 classes.
- **The third submission of `align-3` (job 14534885, `cpu3-8`, 09:23Z to
  10:18:52Z) measured the pads.** The build-time check found the probe
  function at `0x99e230` in all four binaries and `tile_c64` at
  `0x9d7bb0`, `0x9d7bc0`, `0x9d7bd0`, `0x9d7be0`: a step of exactly 16
  bytes each. Counters were refused again (`perf stat` exit 255,
  `perf_event_open` "Permission denied"), so the stage took the `pads`
  route. The record is `align-3-14534885/` and `build-align-3-14534885/`.
- **What the pad moves, read from the symbol listings after the run.** Not
  the engine's code only. Of 6,975 symbols that `pad00` and `pad16` hold
  under one name, 2,156 lie 16 bytes on in `pad16`: 1,935 functions (78
  global, 1,857 local), 180 initialised and 41 uninitialised statics, from
  the first function after the probe (`0x99e9c0`) to the last static of the
  data segment (`0xd57530`); 4,819 lie where they did (the code and the
  named read-only data linked before the kernel crate's object, and the
  probe itself). `pad32` and `pad48` move the same 2,156 by 32 and by 48.
  So the controlled variable of (G) is the position of the kernel crate's
  code and of what follows it in the data segment, against the rest of the
  program; code position and data position are not told apart by this
  design, and the worklog says so.
- **The output's page offset is one value per binary at 1 thread and not at
  4.** At 1 thread the output of `df.mo_vo_right@k0-1` lies at 1536 modulo
  4096 and that of `energy.coulomb@` at 2016, in every process of every
  binary. At 4 threads it is 160, 272 or 960 (the first) and 864, 1,072,
  1,696 or 1,728 (the second), differently from process to process within a
  binary, as in the production gate. The 4-thread readings of (G) are read
  per process for it: a binary's processes agree within 0.4% whatever
  offset their output had.
- **A module number in names.** The node's comparison lists 28 functions of
  `pad16` against `pad00` with another text and 821 of `pad00` against
  `exp`; 108 names of `pad00` are not in `pad16` and 108 of `pad16` not in
  `pad00` (317 and 319 between `exp` and `pad00`). They are LLVM's numbers
  for symbols of its own, `.llvm.<digits>` at the end of a name, made from
  what the module holds: the pad changes the kernel crate's module, so the
  same symbol carries another number in every build (one number for all
  108 of a pad; fifteen modules' numbers differ between `exp` and `pad00`),
  and a call to such a function prints the number. Read on the workstation
  (binutils 2.42) from the binaries by their sha256: every one of the 108
  and 108 carries the number and they are the same 108 names without it
  (19,995 bytes in each); the first 7 of the 821 (14 names) and 2 of the 28
  differ in no instruction but a called function's number. For the whole of
  it `disasm_compare.py` has `--without-module-number`, tested in
  `test_disasm_compare.py`; run on the workstation (job 783 of its Slurm;
  the first run, job 782, failed on an edit of the reader that its test had
  not gone through) over `exp` and the four pads with the names demangled:
  9,695 functions of one name each (546 names of more than one are not
  compared), every one with the same text in `exp` and in every pad, and
  between pads only the pad's own function differs. This reading is kept
  beside the record, not in it.
