# zqcbench: the output's alignment, and the plan engine's time between two binaries

> Sixth step of the ZQCBench seed member on this branch, after
> `2026-12-13-zqcbench-seed-placement.md`, and the two questions that log
> left open. An investigation, not a gate: the rule, the tolerance, the
> threshold and the decision of `seed-gate` are as they were, and the
> recorded verdict of job 14493984 stands as it is. **(1) The output's
> alignment, on its own.** A new experiment command beside the gate,
> `seed-align`, writes a call's output at eight chosen offsets of one
> page-aligned block and moves nothing else; run with eight processes at
> each thread count on a node the job held alone, it confirms what the two
> recorded runs could only suggest: through TBLIS, `sigma.green@call001`
> takes 6.0% to 6.9% longer at 1 thread and 3.8% to 4.2% at 4 when its output
> is aligned to 16 bytes only than when it is aligned to 32, in every one of
> the eight processes at each thread count, against nulls of at most 0.15%
> and 0.38%; the page does not matter; and in the other fifteen cells no
> offset moves the time under the rule declared before the run — the plan
> engine's least of all: at most 0.06% in `energy.coulomb@` and 0.15% in
> `df.mo_vo_right@k0-1`, the two cells whose time moved between the binaries.
> The output's alignment is not what moved the plan engine.
>
> **(2) The plan engine's time between two binaries.** In one job the two
> recorded binaries and a third build of the same engine source ran the
> declared gate interleaved: both shifts are reproduced (`energy.coulomb@`
> −5.1%, `df.mo_vo_right@k0-1` +3.8% and +4.0%, at 1 and at 4 threads), and
> the third build reads a third time (+11.8% and −2.3% against the rerun's).
> The plans are identical text for text, the engine's instructions
> identical function for function, the inputs and the outputs' values
> identical, and counting is refused on the cluster. The output's path moves
> `df.mo_vo_right@k0-1` not at all and `energy.coulomb@` by 1.03% in one
> mode at 1 thread. Four builds of the one source, each 16 bytes of code on
> from the last and otherwise identical, interleaved in a second job, read
> 953.9, 978.7, 976.4 and 992.0 µs on the first cell and 982.3, 1026.2,
> 1040.8 and 934.9 µs on the second at 1 thread — all six pairs among them
> beyond the rule on the first cell and five of the six on the second, at
> each thread count; TBLIS on the same calls flat within 0.33%. Where the
> code lies in the binary is able to move these two cells by more than the
> shifts that were asked about; by which mechanism is not resolved. The
> declared gate is left as it is: no option, no condition and no alignment
> policy is added to it.
>
> Author-level measurements on one node type, not campaign results: nothing
> is published and the results repository is not touched. Target 2.2 and the
> whole revised suite are not complete (last heading).

## The two questions

The fifth log ended with two things not known.

- **Does the output's alignment change a call's time?** In both recorded
  runs the time of `sigma.green@call001` through TBLIS followed the class of
  its output's address: 4 to 6% apart between aligned to 16 bytes only and
  aligned to 32. That was an observation over the processes of two runs, in
  which the class went with everything else the allocator had decided for
  that process. The same call at one address shifted by 16 bytes had not
  been run.
- **Why did the plan engine's time move between the two binaries?** The
  kernels' source is the same in both; through the plan engine
  `energy.coulomb@` read 988 µs in the first gate's binary and 935 µs in the
  rerun's (−5.4% at 1 thread, −5.1% at 4), and `df.mo_vo_right@k0-1` 959 and
  998 µs (+4.1% and +4.3%). Candidates: where the code lies in the binary,
  where the output was written, the heap the engine finds, or a real change
  of the path it executes.

How the second was asked is fixed in `PROTOCOL.md`, sections 4 and 5,
written before any measurement of this task: **(A)** the two retained
binaries and a third build of the same engine source run the declared gate
whole, interleaved in one job; **(D)** their plans compared text for text;
**(E)** the inputs; **(C)** the output's path and the held buffers varied
inside one binary; **(B)** instruction counts, if the node allows them; and
**(G)**, if a shift is reproduced and counting is refused, builds of the one
source that differ only in where the code lies. The rule that decides the
attribution is quoted where it is applied.

## The experiment: one block, eight offsets

`zqcbench seed-align` (`benchmarks/benchmarks/zqcbench/l1/gate/align.rs`,
its tests in `align/tests.rs`, of the package's `l1` commands as the gate
is) is an experiment the gate does not run. It is a command of its own,
documented as such in the package's README; it adds no option, no
environment variable and no condition to `seed-gate`.

**What moves, and nothing else.** A call's output is written into one
page-aligned block (`Arena`), allocated when the call is prepared and never
moved, as a view that starts at one of eight offsets of it, in bytes:

| offset | 0 | 64 | 4096 | 32 | 16 | 48 | 80 | 4112 |
|---|---|---|---|---|---|---|---|---|
| aligned to | 64 | 64 | 64 | 32, not 64 | 16 only | 16 only | 16 only | 16 only |

The four places a 16-byte allocator puts a buffer within a cache line, two
a line further on, and two on the next page: 4096 as 0 is, and 4112, where
the allocator puts a block it maps. The block is sized to the output and the
furthest offset, up to a page: 8,192 bytes for `energy.coulomb@`, 61,440
for `exchange.matrix@k0` and `sigma.green@call001`, 585,728 for
`df.mo_vo_right@k0-1`.

**Why not two allocations.** Two buffers that happen to have different
alignment differ in everything else the allocator decided at the same time:
their pages, what shares those pages, where they lie among the call's other
buffers and the process's, and the order of the allocator's bookkeeping.
The recorded runs were exactly that, and it is why they could suggest and
not show: in the first gate the allocator handed the larger outputs to four
blocks in turn; in the rerun each call had a buffer of its own, at a class
the allocator chose; in both, a class of address came with a whole heap. A
difference seen between two such allocations cannot be given to the
alignment. In one block the page, its neighbours and the block's own
address are the same at every offset: the output's first byte is all that
moves. The block's address is the same within a process at every offset,
and the addresses differ between processes as every process's do (below);
no comparison is made between processes's blocks.

**What is held.** The operands the application recorded (anchor bundle
`a5fd359e`), copied into one page-aligned block before every measurement,
outside anything timed, and checked against their source bit for bit: one
pair of addresses for a call in a process, the same in every measurement.
The engines `plan` then `tblis`, in that order, every measurement. 1 thread
on the first core of one L3 domain, 4 threads on four cores of one; 1500 ms
of priming, 5 timed samples, their median: the gate's own. The output's
view is cleared outside anything timed before the engines run. After them,
outside anything timed, the address each engine wrote at is read back from
the runner and must be the view's, with the distances from the 16-, 32- and
64-byte boundaries that the offset says; and the engines' outputs are
compared with each other and with what the application recorded. A
measurement an engine wrote anywhere else makes no round, and the call is
not measured again.

**Arms, order, size.** Every offset is measured twice in a row, a round at
a time: the *offset* arm, which counts, and the *null* arm, the same offset
again right after — how far two measurements at one offset differ when
nothing changed. Before the first round that counts, every offset is
measured once and dropped (the settle round). In process `p` and round `r`
the offsets are tried from index `(p × rounds + r) mod 8` on: with eight
processes and two rounds every offset is first exactly twice at each thread
count. Eight processes at 1 thread and eight at 4, one at a time: 16 of
494 to 501 s. Per call, engine, offset and thread count, 80 samples of each
arm.

**The rule, declared before any measurement** (`PROTOCOL.md`, section 3,
2026-12-13). With `T(o)` the median of every offset-arm sample at offset
`o` pooled over the processes and rounds, `N(o)` the same of the null arms,
`E(o) = T(o)/T(0) − 1` and the run's null `ν = max_o |N(o)/T(o) − 1|`, an
offset *differs from* 0 when both hold: `|E(o)| > max(2ν, 1%)`; and in at
least 6 of the 8 valid processes `E_p(o)` has the sign of `E(o)` and lies
beyond that process's own null `|ν_p(o)|`. Alignment *changes the time* of
a cell when some offset differs from 0. The floor of 1% is this
experiment's — the effect to reproduce is 4 to 6% — and the gate's 5% is
not borrowed. Two offsets differ *from each other* under the same rule with
`T(b)/T(a) − 1` in place of `E(o)`. It was not adjusted after any result.

**What the runner had to take.** To write at a view, the engine runner's
`run_operands_into` now takes any `&mut [T]` of exactly the output's length
instead of `&mut Vec<T>`, and moves nothing out of it. The same change
fixes a defect that path had had since the placement commit: with one
engine selected, that engine was the last arm measured too, and the last
arm handed its buffer back by emptying it — the caller's buffer, which it
had only been lent. No recorded run selected one engine, so no recorded
result is affected; the gate binary's tests cover it. `run_operands` now
hands back the buffer the last arm left in place, and an arm with a buffer
of its own (TTGT) that one.

**The gate is not touched by it.** In `seed-gate`'s own files the experiment
commit declares the module, routes the one new command to it, extracts a
helper without changing its logic and makes `round_up` visible to the
module; nothing of the gate's measurement, its CSV's decision columns, its
tolerance or its rule changes. The gate still declares one output buffer a
call (`output_policy = one_buffer`), allocated by the allocator before
anything is timed, and records where that was. The alignment of the output
is recorded only by the experiment, as its own metadata (`output_mod16`,
`output_mod32`, `output_mod64`, `output_class`, `output_page`,
`output_in_page`), and is a condition of no gate.

## The protocol, and what was added to it

`PROTOCOL.md` was written on 2026-12-13 before any measurement of this
task, and is kept with the scripts. Sections 1 to 7 are the design above
and Milestone 2's; section 8, still of that day, adds where the symbols of
the binaries are compared, the split of Milestone 2 into two jobs and a
cargo home of the task's own. Section 9 is of 2026-12-14, and every item in
it is dated; no rule in it changes. Its first items were written after the
smoke and before any measured job: what the smoke showed; three corrections
of a reader, found by running it on real records; the change of node; that
counting is refused on the cluster; a fourth build for the pads (below);
and that the readers are tested inside every measured job. Everything the
smoke showed was written down before the jobs that measure were submitted,
so that the readings are not mistaken for ones made blind to it. As the
measured jobs went, section 9 took what each failed submission showed and
what was changed before the next; its last three items were read from the
record of job 14534885 after it — what the pad moves, where the output lay
at 4 threads, and a number in symbol names — and none of the three changes
a rule.

The readers that apply the rules are programs (`align_summary.py`,
`shift_summary.py`), each with a test, and each run's output is what the
worklog quotes.

## Where and how it ran

All on HPC2 through Slurm, one job at a time, each submission made once
and recorded (`logs/zqcbench-seed-v1-submit-align-*.txt`). The request of
every job is the recorded gates' — `--partition=a128m512ue --exclusive
--nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --cpu-freq=Performance` —
a small-memory experiment: 4 CPUs and 16 GiB are asked for, and
`--exclusive` has Slurm allocate and account the whole node (128 CPUs), as
it did for the two gates. No large-memory partition and no more memory than
that is used.

**The node.** `cpu3-7`, where the two gates were recorded, has been held by
another user's job (14512140) since 2026-12-13T23:15Z. The measured jobs
were therefore given `--nodelist=cpu3-8` on the command line of `sbatch`:
another node of the partition, of the same processor model (`AMD EPYC 7763
64-Core Processor`, for which `target-cpu=native` built the binaries and
TBLIS is built); one submission that measured nothing (14533747) was given
`cpu3-9`, of the same model, `cpu3-7` and `cpu3-8` being allocated then.
Each job's check refuses a node of another model, and `node.txt` says which
node it is and that it is not the gates'. Every
verdict here is a comparison made within one job on one node, so none
depends on the node's being `cpu3-7`; a time of these jobs is set beside a
time of the recorded gates only as a description.

**What holds for every measured run.** The job alone on the node. 1 thread
on core 0, 4 threads on cores 0 to 3 of one L3 domain, pinned through the
commit's `pinned.sh`. The four cores at the `performance` governor in the
step that measures — asked on `sbatch` and on `srun`, read before and after
every run (`governor-*.txt`) — with the warning kept that the batch step's
own shell reads `ondemand` (`zq-gov-check: WARN governor=ondemand !=
performance (batch-shell)`). `scaling_cur_freq` sampled about once a second
by a shell of the job, which took 0.05% to 0.06% of one core: in Milestone 1
the measured core read 3.240 GHz at the median in the 1-thread runs (the
tenth and the ninetieth percentile 3.23 and 3.24) and the four cores 3.243
GHz in the 4-thread runs (the tenth percentile from 3.23); in Milestone 2's
jobs 3.241 GHz in every 1-thread gate run and 3.243 GHz in the 4-thread runs
(`align-2`), 3.240 and 3.242 (`align-3`), against a nominal
maximum of 2.4 GHz: boost is on — this is not a fixed frequency and is not
called one. The floating-point control register, read on the node after the
TBLIS library that times is loaded: 0x1fa0, DAZ=0 FTZ=0, in the loading
thread and in a thread created after it (`mxcsr.txt`). The toolchain is the
gates' (rustc 1.100.0, cargo 1.100.0), TBLIS `v2.0-beta2` for `zen3` from
the same prefix (`libtblis.so` `61241a5c…`), the build offline from the
vendored sources with a cargo home of this task's own
(`cargo-home-alignment`; nothing of a registry is read). Counting with
`perf` is refused on the cluster (`kernel.perf_event_paranoid = 3`); the
refusal is kept (`perf.txt`, `route.txt`).

| job | stage | node | start → end (UTC) | elapsed | state |
|---|---|---|---|---|---|
| 14511587 | `align-smoke`: the check, the build (240 s), the tests, `perf` tried, a short `seed-align`, the production gate of `exp` and of `new` | `cpu3-7` | 12-13 14:16:57 → 15:08:23 | 51 min 26 s | FAILED 1:0 — the reader of the gate group alone; every measured step as asked |
| 14524439 | `align-1`, the first submission | `cpu3-8` | 12-14 02:29:49 → 02:29:50 | 1 s | FAILED 1:0 — nothing built, nothing measured |
| 14524495 | `align-1`: Milestone 1 | `cpu3-8` | 12-14 02:32:51 → 04:45:46 | 2 h 12 min 55 s | COMPLETED 0:0; `OK` |
| 14524849 | `align-2`: (A) the gates of `old`, `new` and `exp` interleaved, (C) the modes, (D) the plans, the symbols and the instructions | `cpu3-8` | 12-14 04:45:46 → 08:05:46 | 3 h 20 min 00 s | COMPLETED 0:0; `OK` |
| 14524852 | `align-3`, the first submission | `cpu3-8` | 12-14 08:05:46 → 08:10:41 | 4 min 55 s | FAILED 1:0 — the pads did not compile; nothing measured |
| 14533747 | `align-3`, the second submission | `cpu3-9` | 12-14 08:54:08 → 09:10:36 | 16 min 28 s | FAILED 1:0 — the build check refused the pads; nothing measured |
| 14534885 | `align-3`: (G) the four pads with `exp` | `cpu3-8` | 12-14 09:23:42 → 10:19:00 | 55 min 18 s | COMPLETED 0:0; `OK` |

The limits asked were 2 h, 4 h, 5 h, 3 h, 3 h and 3 h. The records are under
`scratch/zqcbench-seed-v1/` on the cluster — `align-smoke-14511587/`,
`align-1-14524439/` (the check's `node.txt` only), `align-1-14524495/`,
`align-2-14524849/`, `align-3-14524852/`, `align-3-14533747/`,
`align-3-14534885/`, the `build-<stage>-<jobid>/` directories and the
probes' — each with `SHA256SUMS`, copied to the
workstation's `hpc2/results/` and checked against them. Each holds
`PROVENANCE.txt`, `node.txt`, `mxcsr.txt`, the `perf` probe, every CSV with
its `*.plans.txt`, the readings (`alignment.txt`, `shift.txt`, `modes.txt`,
`plans.txt`, `symbols.txt`, `disasm.txt`, `pads.txt`), the `nm` listings,
the frequency sampler's readings, GNU `time` of every run, and the scripts
as the job ran them (`scripts/`). The protocol is kept beside the scripts
(`script/zqcbench-seed-v1/alignment/PROTOCOL.md`), its digest in each
record's `PROVENANCE.txt`.

## Milestone 1: the output's alignment

Job 14524495. 64 cell-processes read (4 calls × 2 engines × 2 thread counts
× 8 processes), 64 valid, none excluded; 5,120 rows, 4,096 of them counted.

### Where the output and the operands were

Every process allocates the blocks for itself, so their addresses differ
from process to process; what the experiment needs is that within a
process a call's block, its page and its operands are the same at every
offset. Checked of every one of the 5,120 rows: the address each engine
wrote at is the block's plus the offset's, and its residues modulo 16, 32
and 64 are the offset's; rows not so: 0. Every block is at a page boundary,
one per call and process. The blocks:

| threads | process | `df.mo_vo_right@k0-1` | `energy.coulomb@` | `exchange.matrix@k0` | `sigma.green@call001` |
|---:|---:|---|---|---|---|
| 1 | 0 | `55bbc727b000` | `55bbc5a24000` | `55bbc6b7c000` | `55bbc5a5e000` |
| 1 | 1 | `564d80788000` | `564d7ef31000` | `564d80089000` | `564d7ef6b000` |
| 1 | 2 | `55b72b49d000` | `55b729c46000` | `55b72ad9e000` | `55b729c80000` |
| 1 | 3 | `563a9a8d6000` | `563a9907f000` | `563a9a1d7000` | `563a990b9000` |
| 1 | 4 | `5619eb6f4000` | `5619e9e9d000` | `5619eaff5000` | `5619e9ed7000` |
| 1 | 5 | `564814da5000` | `56481354e000` | `5648146a6000` | `564813588000` |
| 1 | 6 | `55591681c000` | `555914fc5000` | `55591611d000` | `555914fff000` |
| 1 | 7 | `563283caf000` | `563282458000` | `5632835b0000` | `563282492000` |
| 4 | 0 | `5628c1b57000` | `5628c02ee000` | `5628c1458000` | `5628c03a9000` |
| 4 | 1 | `55c9f86d8000` | `55c9f6e7e000` | `55c9f7fd9000` | `55c9f6f2a000` |
| 4 | 2 | `5608a30fe000` | `5608a18a4000` | `5608a29ff000` | `5608a1950000` |
| 4 | 3 | `556724c9d000` | `556723443000` | `55672459e000` | `5567234ef000` |
| 4 | 4 | `564bd9f35000` | `564bd86db000` | `564bd9836000` | `564bd8787000` |
| 4 | 5 | `5560da8ce000` | `5560d905c000` | `5560da1cf000` | `5560d9120000` |
| 4 | 6 | `558ed3757000` | `558ed1efd000` | `558ed3058000` | `558ed1fa9000` |
| 4 | 7 | `563dccfb7000` | `563dcb75d000` | `563dcc8b8000` | `563dcb809000` |

So, for example, in process 0 at 1 thread the output of `sigma.green@call001`
was written at `55bbc5a5e000`, `…e010`, `…e020`, `…e030`, `…e040`, `…e050`,
`55bbc5a5f000` and `…f010`: the same block, one page. The operands, against
the block (`A`, `B` the two buffers a call reads; `exchange.matrix@k0` is
an alias row and reads one buffer twice):

| call | threads | A − block (bytes) | B − A (bytes) | A, B at page boundaries |
|---|---:|---:|---:|---|
| `df.mo_vo_right@k0-1` | 1, 4 | 17,887,232 | 8,421,376 | yes |
| `energy.coulomb@` | 1 | 22,609,920 | 1,454,080 | yes |
| `energy.coulomb@` | 4 | 22,622,208, 22,683,648 or 22,720,512 | 1,454,080 | yes |
| `exchange.matrix@k0` | 1, 4 | −16,842,752 | — (one buffer, read twice) | yes |
| `sigma.green@call001` | 1, 4 | another mapping, 64 to 66 TiB away | 3,125,248 | yes |

One pair of operand addresses for a call in every process, as the validity
gates require, and B − A one value for a call over all sixteen processes.
How far the operands lie from the block is the allocator's and is not
controlled: the the same in every process for two calls, within 0.5% for a
third, and for the fourth tens of TiB away, in a mapping of the allocator's
own rather than the heap. It is one at every offset of a
process, which is what the comparison needs.

The operands' SHA-256 is one value for a call over every process and thread
count, and is the recorded gate's: `abd4d3fa…` (`df.mo_vo_right@k0-1`),
`670794a8…` (`energy.coulomb@`), `e8c93333…` (`exchange.matrix@k0`),
`15f5f0e9…` (`sigma.green@call001`). The plan's identity (`plan_id`) is one
value for a call at both thread counts and in every process:
`e7afd96956615251`, `dcc59c3228144f31`, `46b6a51f424499f1` and
`dc1b33ff85b39dba`, all four the packed family `avx2.c64.planar.4x5`; the
complete report of each is in the record (`*.plans.txt`).

### The result, cell by cell

`E`, in per cent, of each offset against offset 0: the four aligned to 16
bytes only at their least and greatest, then 32, 64 and 4096; `ν` the run's
null of the cell; the floor is `max(2ν, 1%)`. `T(0)` in µs.

| call | engine | threads | T(0) | 16, 48, 80, 4112 | 32 | 64 | 4096 | ν | read |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `sigma.green@call001` | tblis | 1 | 101.27 | +6.97 … +7.77 | +0.87 | +0.94 | +0.02 | 0.15 | **changes** |
| `sigma.green@call001` | tblis | 4 | 47.72 | +4.15 … +4.53 | +0.33 | +0.34 | +0.24 | 0.38 | **changes** |
| `sigma.green@call001` | plan | 1 | 362.7 | −0.41 … +0.02 | −0.08 | −0.05 | +0.04 | 0.10 | does not |
| `sigma.green@call001` | plan | 4 | 108.7 | −0.56 … +0.01 | −0.17 | −0.08 | −0.06 | 0.55 | does not |
| `exchange.matrix@k0` | tblis | 1 | 19,168 | +0.07 … +0.17 | −0.03 | +0.08 | −0.05 | 0.12 | does not |
| `exchange.matrix@k0` | tblis | 4 | 6,718 | −0.10 … +0.04 | +0.03 | +0.01 | +0.13 | 0.12 | does not |
| `exchange.matrix@k0` | plan | 1 | 14,031 | −0.03 … +0.11 | +0.00 | +0.05 | +0.02 | 0.05 | does not |
| `exchange.matrix@k0` | plan | 4 | 4,739 | +0.21 … +0.29 | +0.10 | +0.11 | +0.01 | 0.16 | does not |
| `energy.coulomb@` | tblis | 1 | 679.9 | −0.28 … −0.06 | −0.15 | −0.04 | −0.13 | 0.11 | does not |
| `energy.coulomb@` | tblis | 4 | 640.5 | −0.07 … +0.09 | +0.04 | −0.03 | −0.01 | 0.14 | does not |
| `energy.coulomb@` | plan | 1 | 1,044 | −0.01 … +0.04 | +0.06 | +0.03 | +0.04 | 0.08 | does not |
| `energy.coulomb@` | plan | 4 | 1,043 | +0.02 … +0.06 | +0.03 | +0.06 | +0.03 | 0.08 | does not |
| `df.mo_vo_right@k0-1` | tblis | 1 | 2,616 | +0.02 … +0.10 | +0.02 | +0.02 | 0.00 | 0.05 | does not |
| `df.mo_vo_right@k0-1` | tblis | 4 | 716.1 | −0.06 … +0.16 | −0.03 | −0.02 | −0.02 | 0.21 | does not |
| `df.mo_vo_right@k0-1` | plan | 1 | 976.5 | −0.02 … +0.12 | +0.08 | +0.03 | +0.06 | 0.14 | does not |
| `df.mo_vo_right@k0-1` | plan | 4 | 261.6 | +0.02 … +0.14 | +0.09 | 0.00 | +0.01 | 0.10 | does not |

Read as the protocol says:

- **Reproduced: `sigma.green@call001` through TBLIS, at both thread counts.**
  Every offset aligned to 16 bytes only differs from 0, and each of the four
  differs from offset 32: by +6.05%, +6.85%, +6.42% and +5.95% at 1 thread
  (16, 48, 80, 4112) and by +4.17%, +4.19%, +4.14% and +3.81% at 4 — the
  direction and the size seen between the processes of the recorded runs
  (101.4 to 102.4 µs against 107.0 to 107.8 at 1 thread; 47.84 to 47.95
  against 49.88 to 50.28 at 4), here at 102.1 against 108.2 to 109.1 µs and
  47.9 against 49.7 to 49.9.
- **A 16/32 boundary.** In each of the eight processes at each thread count
  the 16-byte-only offsets lie beyond offset 32 by more than the sum of the
  two nulls of that process; offset 32 does not differ from 0 under the
  rule. It is not a 32/64 boundary (32 and the 16-byte-only ones would
  differ, 64 would not): 64 reads as 32 does.
- **It does not depend on the page.** 4112 reads as 16, 80 and 48 do, and
  4096 as 0 does.
- **The other fifteen cells do not change with the alignment.** Among the
  fourteen that lie quiet, the greatest `|E|` that did not clear the rule:
  0.29% (`exchange.matrix@k0`,
  plan, 4 threads, null 0.16%); 0.28% (`energy.coulomb@`, TBLIS, 1 thread,
  null 0.11%); in the plan engine's two shifted cells 0.06% and 0.14%
  (nulls 0.08% to 0.14%). The fifteenth is the cell with a second state
  (0.55%, against a null of 0.55%; below). These are bounds measured under
  these conditions, not claims that the alignment never matters to those
  cells.

### Every process, every offset

`T(0)` is the process's median at offset 0; each other column is
`E_p(o) = T_p(o)/T_p(0) − 1` and, in parentheses, that process's own null
at the offset. The settle round is not counted.

**`sigma.green@call001`, TBLIS, 1 thread**

| process | T(0) | 16 | 32 | 48 | 64 | 80 | 4096 | 4112 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 101.2 µs | +7.27% (+0.11%) | +0.08% (−0.04%) | +7.48% (+0.19%) | +0.68% (−0.04%) | +7.59% (+0.13%) | 0.00% (+0.01%) | +7.54% (−0.16%) |
| 1 | 101.3 µs | +5.97% (+0.02%) | +0.03% (−0.04%) | +5.96% (+0.06%) | +0.03% (−0.04%) | +5.87% (+0.03%) | −0.27% (+0.03%) | +6.26% (+0.05%) |
| 2 | 101.1 µs | +7.07% (+0.02%) | +1.68% (−0.05%) | +8.32% (+0.07%) | +1.44% (−0.01%) | +7.48% (−0.10%) | +0.22% (−0.04%) | +7.31% (0.00%) |
| 3 | 101.4 µs | +6.55% (+0.12%) | +0.74% (−0.05%) | +7.05% (−0.04%) | +0.73% (−0.07%) | +6.75% (−0.07%) | −0.08% (−0.14%) | +6.64% (−0.10%) |
| 4 | 101.0 µs | +7.27% (+0.04%) | +1.63% (−0.04%) | +8.14% (+0.16%) | +1.58% (0.00%) | +7.82% (+0.02%) | +0.43% (−0.06%) | +6.30% (−0.04%) |
| 5 | 101.4 µs | +6.68% (−0.18%) | +0.64% (0.00%) | +6.92% (−0.02%) | +0.56% (+0.02%) | +6.86% (−0.01%) | +0.33% (−0.01%) | +9.25% (−0.07%) |
| 6 | 101.5 µs | +8.36% (−0.09%) | +2.12% (−0.01%) | +9.66% (+0.19%) | +2.17% (−0.05%) | +8.95% (+0.03%) | −0.37% (+0.06%) | +5.84% (−0.06%) |
| 7 | 101.2 µs | +7.54% (+0.12%) | +0.77% (+0.06%) | +8.22% (+0.13%) | +0.95% (−0.29%) | +8.01% (0.00%) | −0.19% (0.00%) | +7.09% (−0.10%) |

**`sigma.green@call001`, TBLIS, 4 threads**

| process | T(0) | 16 | 32 | 48 | 64 | 80 | 4096 | 4112 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 47.8 µs | +3.92% (−0.14%) | +0.17% (−0.65%) | +3.86% (+0.55%) | −0.22% (+0.36%) | +3.89% (+0.41%) | +0.25% (−0.38%) | +4.71% (−0.17%) |
| 1 | 47.6 µs | +4.61% (+0.49%) | +0.84% (−0.23%) | +5.14% (+0.32%) | +1.00% (+0.19%) | +5.16% (+0.24%) | +0.14% (+0.09%) | +3.93% (+0.68%) |
| 2 | 47.7 µs | +4.33% (+0.28%) | −0.19% (+0.47%) | +4.61% (−0.16%) | +0.22% (−0.07%) | +3.90% (+0.35%) | +0.35% (−0.47%) | +4.25% (+0.37%) |
| 3 | 47.7 µs | +4.55% (−0.01%) | +0.20% (−0.41%) | +4.50% (−0.14%) | +0.47% (+0.20%) | +4.23% (+0.09%) | +0.34% (−0.01%) | +4.52% (−0.08%) |
| 4 | 47.9 µs | +4.82% (+0.09%) | +1.63% (−0.15%) | +6.43% (−0.44%) | +1.65% (+0.37%) | +5.23% (+0.27%) | +0.34% (−0.47%) | +3.66% (+0.64%) |
| 5 | 47.6 µs | +3.79% (+0.78%) | +0.23% (−0.29%) | +4.38% (+0.14%) | +0.41% (+0.08%) | +4.78% (−0.03%) | +0.32% (−0.24%) | +4.09% (+0.04%) |
| 6 | 47.6 µs | +4.99% (−0.17%) | +0.46% (−0.45%) | +4.07% (+0.43%) | +0.49% (+0.02%) | +4.49% (−0.01%) | +0.39% (−0.14%) | +4.20% (+0.67%) |
| 7 | 47.8 µs | +4.59% (−0.56%) | +0.04% (+0.19%) | +4.54% (−0.10%) | +0.19% (+0.03%) | +4.78% (−0.60%) | +0.42% (−0.37%) | +5.38% (+0.51%) |

In the sixteen rows the four 16-byte-only offsets lie +3.66% to +9.66%
over offset 0 and the null beside each is within 0.78%; `T(0)` itself is
within 0.5% at 1 thread and 0.7% at 4 over the eight processes. The tables of
the other fourteen cells are in the record (`alignment.txt`, the CSVs);
their offsets lie within the bounds above.

### What is confirmed, and what is not read

- **Confirmed, under the rule declared before the run:** the time of
  `sigma.green@call001` through TBLIS follows the alignment of its output's
  address, alone — same block, page, operands, engines, threads and samples
  — at a 16/32 boundary: aligned to 16 bytes only it is 6 to 7% slower at 1
  thread and 4% at 4 than aligned to 32 bytes.
- **Not read, and said so.** At 1 thread the 32-byte offsets 32 and 64 are
  0.87% and 0.94% over offset 0 (64-byte aligned), with 7 of 8 processes of
  that sign beyond their null: under the floor of 1%, not a difference by
  the rule, which was not moved to make it one. A smaller step between
  32-byte and 64-byte alignment is neither shown nor excluded by this
  record; at 4 threads the same offsets are within the null (0.33%, null
  0.38%). In the same way, three cells show the sign of the effect at about
  a twentieth of its size, below the floor: `exchange.matrix@k0` through the
  plan engine at 4 threads (+0.21% to +0.29% at the 16-byte-only offsets
  against +0.01% to +0.11% at the others, null 0.16%) and through TBLIS at
  1 thread (+0.17% at 16 and at 80, 7 of 8 processes each, null 0.12%).
- **A second state of one cell, which is not an alignment effect.**
  `sigma.green@call001` through the plan engine at 4 threads took 125 to 137
  µs instead of 108.6 µs (+15% to +26%) in 26 of its 256 measurements that
  count, and 111 to 115 µs in 3 more; in every process (7 of 32 in one, 1
  to 5 in the others), at offsets of all three classes, and in the null arm
  as often as in the offset arm (14 and 12). It is
  caught by the null, it is what makes that cell's null (0.55%) the plan
  engine's largest, and it is not tied to the offset; what switches it was
  not sought here.
- **What is covered.** Four calls at their reference extents, the recorded
  operands, one binary of one commit, one node of the EPYC 7763 kind held
  alone, TBLIS v2.0-beta2 for `zen3`, 1 and 4 threads, eight processes of two
  rounds at each, turbo on. Nothing here says anything of the other anchor
  calls, of other extents, machines, thread counts or a fixed frequency.

## Milestone 2: the plan engine's time between two binaries

Two jobs. `align-2` (14524849) holds (A), (C), (D), the symbols and the
instructions of the three binaries; `align-3` (14534885) holds (G), the pads.
The three submissions that measured nothing are under the attempts, below.
Every rule quoted here was written in `PROTOCOL.md` before the first of them
and none was changed after a reading.

### (A) The two recorded binaries, and a third build of the same engine source

`old` is the first gate's binary (`a3ff9356…`, built at `8d6ab6d7`), `new` the
rerun's (`d3a102b5…`, at `6dc9a12f`), and `exp` is `730a121b` built for the
same processor. In `crates/` and `benchmarks/src` the three commits are byte
for byte the same. What differs is the harness: `old` allocates the output
afresh for each measurement, `new` and `exp` write it into one buffer of the
call's, and `exp` carries the experiment of Milestone 1, which the gate does
not run. Each binary ran the declared gate whole — `seed-gate --threads t
--statistic median --rounds 1 --prime-ms 1500 --reps 5` — four times at each
thread count, the order turned by cycle, in one job on one node: 24
processes, all exit 0.

The two cells that moved between the recorded runs, through the plan engine;
µs, the median of a binary's four processes and their least and greatest in
parentheses:

| threads | call | `old` | `new` | `exp` | `new / old` | `exp / new` | `exp / old` | null |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `energy.coulomb@` | 982.3 (980.1–995.2) | 932.3 (932.0–936.9) | 1042.3 (1040.5–1049.0) | −5.08% **reproduced** | +11.80% **differs** | +6.12% **differs** | ≤ 0.20% |
| 1 | `df.mo_vo_right@k0-1` | 964.5 (959.0–966.4) | 1000.7 (996.5–1030.1) | 978.2 (972.5–984.1) | +3.76% **reproduced** | −2.25% **differs** | +1.42% **differs** | ≤ 2.78% |
| 4 | `energy.coulomb@` | 982.1 (980.0–982.8) | 931.2 (929.3–933.1) | 1040.1 (1036.4–1044.3) | −5.19% **reproduced** | +11.70% **differs** | +5.90% **differs** | ≤ 0.45% |
| 4 | `df.mo_vo_right@k0-1` | 257.2 (256.9–262.1) | 267.6 (266.7–268.3) | 262.8 (261.5–264.2) | +4.04% **reproduced** | −1.77% **differs** | +2.20% inconclusive | ≤ 1.40% |

*Reproduced*: the four processes of one binary all lie beyond the four of
the other and the shift is beyond 1%; *not reproduced*: the ranges overlap
and the shift is within 1%; else inconclusive. For a pair with `exp` the
words are *differs* and *does not differ*. The null is the greatest of the
three binaries' median nulls (`real_again_over_real`). Three decimals in
`shift.txt`; the shifts against the recorded run's are −5.082% and −5.188%,
+3.756% and +4.038%.

- **Both recorded shifts are reproduced**, in one job: `energy.coulomb@`
  reads 5.1% lower in `new` than in `old` at both thread counts and
  `df.mo_vo_right@k0-1` 3.8% and 4.0% higher, no process of one among the
  other's.
- **`exp`, the engine source of `new` built once more, is a third time on
  both cells**: `energy.coulomb@` 11.8% over `new` and 6.1% over `old` at 1
  thread (11.7% and 5.9% at 4); `df.mo_vo_right@k0-1` 2.3% under `new` and
  1.4% over `old` (1.8% under and 2.2%, inconclusive, at 4 threads). So the
  change of the output's placement between `old` and `new` is not what moved
  these cells: a binary with `new`'s placement reads below `old` (`new`) and
  above it (`exp`) on `energy.coulomb@`.
- **Through TBLIS the same two calls do not move**: within 0.35% between any
  two of the three (`df.mo_vo_right@k0-1` 2615.7, 2614.4, 2616.5 µs at 1
  thread; `energy.coulomb@` 678.8, 679.7, 679.6).
- **One TBLIS cell moves, and it is the first question's.** `sigma.green@call001`
  at 1 thread reads 101.9 µs in `old` and 109.2 µs in `new`: +7.07%,
  reproduced; `exp` reads 108.5 µs, within 0.56% of `new`. The output of
  this cell lies at 3872 in its page in every process of `old` (aligned to
  32 bytes) and at 3696 in every process of `new` and `exp` (aligned to 16
  bytes only): the two classes that Milestone 1 told apart on the same cell,
  by 6.0% to 6.9%. At 4 threads two processes of `exp` wrote it at 1024
  (32 bytes) and read 47.7 µs, two at 1744 and 3824 (16 only) and read 50.3
  and 50.5 µs; in `old` the two classes read alike (48.8 against 49.8 to
  50.2), and the null of that cell is 1.24%: not pursued.
- **Smaller shifts of the plan engine between `old` and `new`**, beyond 1%
  and reproduced: `df.mo_vv_right@k0-1` +1.31% at 1 thread and +1.12% at 4,
  `screened.left@k0` +1.28%, `screened.left@k1` +1.21%, `bse.screened@k0-1`
  +1.03% and `sigma.contract@call001` +1.70% at 4 threads; `df.mo_occ_left@k0-1`
  +1.79% inconclusive (null 3.04%). `exp` against both: `response.static@call001`
  at 4 threads −1.87% against `new` and −1.57% against `old`;
  `sigma.contract@call001` at 4 threads −1.55% against `new` and +0.12%
  against `old`; `coulomb.metric@` at 4 threads −1.01% against `old`. The
  other plan cells are within 1% or inconclusive; the largest null is that of
  the bimodal `sigma.green@call001` at 4 threads (16.8%).
- **Two TBLIS readings at about the floor**, `new` apart from both others:
  `screened.left@k1` −1.67% at 1 thread (`exp` +0.75% from `new`) and +1.22%
  at 4 (`exp` +0.01%): of opposite signs at the two thread counts. Not asked
  about, not pursued.

**What the gate decided in `exp`.** `exp` against `new` is also the check
that `730a121b` left the gate as it was. In what it decides the three are
alike: in each of the 24 processes, 30 cells; none with an output the
engines did not agree on; none departing; `mismatch = no` in all 720
whole-run rows. The seeded operands against the recorded ones — the
greatest distance of a cell's median from 1 over its four processes: 0.36%,
0.60% and 1.15% at 1 thread (`old`, `new`, `exp`), 1.40%, 0.95% and 7.13% at
4; the greatest median null 0.69%, 1.53% and 0.93% at 1 thread and 6.69%,
1.39% and 8.25% at 4 — the large ones being the bimodal `sigma.green@call001`
through the plan engine, in whichever binary it happened to be bimodal. In
what it measures `exp` is not `new`, by the two cells above; (G) says why.

### (D) The plan, and (E) the inputs

**The plan is unchanged.** `plans.txt`: the complete `PlanReport` of each of
the four calls is UNCHANGED — the same text in `exp`, in `old` and in `new`,
the two retained commits read by a probe built on each in a worktree of its
own (`bin-probe-old`, `97859e9a…`, built in 249 s; `bin-probe-new`), the
retained binaries themselves not rebuilt. The planner's environment lines
(`info-*.out`: processor features, tuning class, default menu, caches, L3
domains, TBLIS) are the same in the three. `git diff --stat` of `crates/`
and of `benchmarks/src` between `8d6ab6d7` and `6dc9a12f`, and from there to
`730a121b`, is empty: the trees are `74877e2c…` and `b38d2f5b…` in the three;
only `benchmarks/benchmarks/zqcbench/`, the harness, differs.

**The inputs are unchanged.** `real_sha256` is one value per call over the
24 processes, for each of the 15 calls; `mismatch = no` in every row and
every `agreement_*` within 1e-10 or the allowance; `buffer_a` and
`buffer_b` are one pair per call within a process — B − A the same in every
process of a thread count for the 13 calls with two buffers, two calls
aliasing one buffer read twice. The output: `one_buffer` in `exp` and `new`
with one address per cell in each process; in `old`, which has no
`output_policy` column, 1, 2 or 4 addresses within a process.

### The code: where it lies, and what it is

`symbols.txt` (`nm -n -S`) and `disasm.txt` (`objdump -d -C`) of the three,
made on the node; a function is compared where each build lists a name that
each carries once, by the number of its instructions and by its text with
what must differ when code only moves taken out (addresses, rip-relative
displacements, the address of a call's or a jump's target beyond the
function):

| pair | code symbols in common | at the same address | functions in common | same instruction count | same text | another text |
|---|---:|---:|---:|---:|---:|---:|
| `old` against `exp` | 6,494 | 0 | 10,845 | 10,832 | 10,830 | 15 |
| `new` against `exp` | 6,502 | 0 | 10,853 | 10,839 | 10,839 | 14 |
| `new` against `old` | 6,498 | 0 | 10,849 | 10,836 | 10,836 | 13 |

The 15, 14 and 13 are functions of the harness alone (`measure_round`,
`run_operands`, `run_call`, `Trial::csv_row`, `Trial::new`, `gate::run`,
`l1::run`, `verify::run`, drop glue of harness types): the harness changed
between the commits, as it was meant to. **Every function of
`tcontract-kernel` and of `tcontract` — the engine — holds the same
instructions in the same order in the three builds.** The complex AVX2
kernels, the same 748 bytes and 147 instructions (`tile_c32`) and 741 and 145
(`tile_c64`) in each:

| binary | `tile_c32` | `tile_c64` | `tile_c64`'s place, mod 64 | from `exp` |
|---|---|---|---:|---|
| `exp` | `0x9d7050` | `0x9d7350` | 16 | — |
| `old` | `0x9d3530` | `0x9d3830` | 48 | −15,136 bytes |
| `new` | `0x9d3b70` | `0x9d3e70` | 48 | −13,536 bytes |

Not one function common to two builds lies at the same address. The
displacement is not one number: the code symbols that `old` and `exp` hold
in common lie, from `exp`'s, −15,040 bytes (3,252 of them), −15,056 (1,074),
−15,136 (872), −21,376 (304) and −129,488 (230); `new`'s against `exp`'s
−13,440 (3,252), −13,456 (1,074) and −13,536 (872). Where it begins: the three listings agree, address for
address, up to their 67th symbol, `<core::fmt::Formatter>::debug_struct_field5_finish`,
a formatting function of the standard library that the harness instantiates
near the start of the code; one build has a function there that the others
have not, and every function after it is displaced. A crate's functions lie
in its object in the order of their names and each crate's object after the
others' in link order, so one function added anywhere in a crate moves every
function of that crate whose name sorts after it — here, all of the
engine's.

Read again on the workstation (job 779 of its Slurm, binutils 2.42, the same
binaries by sha256): 9,620 of 9,635 common functions with the same text
between `old` and `exp`, none at the same address.

### (C) The output's path and the held buffers, in one binary

`seed-align` of `exp` on the two calls, in four modes: the output in the
block as in Milestone 1 (`arena`), or a buffer allocated afresh and zeroed
for each measurement as `old` did (`fresh`); with 0 held buffers, or 15 of
the output's size kept alive between the operands and the output. Two
processes × two rounds; a mode *differs* from `arena`/0 when the ratio of
the medians is beyond `max(2 × the larger null of the two, 1%)` on the same
side in both processes. Plan engine:

| call | threads | `arena`/0 (the reference) | `arena`/15 | `fresh`/0 | `fresh`/15 |
|---|---:|---:|---:|---:|---:|
| `energy.coulomb@` | 1 | 1048.8 µs | −0.94% no | −1.03% **YES** | −0.61% no |
| `energy.coulomb@` | 4 | 1041.2 µs | +0.68% no | +0.005% no | −0.03% no |
| `df.mo_vo_right@k0-1` | 1 | 974.4 µs | −0.16% no | +0.09% no | −0.23% no |
| `df.mo_vo_right@k0-1` | 4 | 262.4 µs | −0.06% no | +0.54% no | +0.86% no |

Nulls at most 0.32% (`df.mo_vo_right@k0-1` at 4 threads); through TBLIS no
mode differs, within 0.87%. Per process for the one that does
(`energy.coulomb@`, 1 thread, processes 0 and 1): `arena`/0 1049.2 and
1045.2 µs, `arena`/15 1039.3 and 1037.7, `fresh`/0 1038.6 and 1037.4,
`fresh`/15 1042.6 and 1040.3.

Read: allocating the output afresh moves `energy.coulomb@` by about 1% at 1
thread — one mode is beyond the floor, by 0.03 points; the three others are
within 0.94%, with the same sign — and nothing at 4 threads;
`df.mo_vo_right@k0-1` does not move in any mode. The shift recorded between
`old` and `new` on `energy.coulomb@` is 5.1%.

### (B) Counters: refused

`perf stat` on the node exits 255 with the kernel's advice
(`kernel.perf_event_paranoid = -1`; the node's is 3), and `perf_event_open`
of a hardware cycle counter returns "Permission denied" from a probe built
on the node (`perf_probe`). The refusals are kept (`route.txt`,
`perf-*.out`, `perf-nothing.stat`). **No instruction was counted**, in any
job: what follows on the code is what was compiled, read from the binaries,
and "the counts are unchanged where they can be read" is a condition that
could not be examined here — said so, not assumed.

### (G) The pads: one source, four positions

Added by the protocol for this case. Four builds of `730a121b` that differ
from one another in one function only: `ZQC_PROBE_PAD`, nops, put before the
complex AVX2 kernels in the kernel crate's source (`avx2_complex.rs`), in a
worktree of its own and never committed. It has 16 nops in `pad00`, 32 in
`pad16`, 48 in `pad32` and 64 in `pad48`: so `pad16` holds 16 bytes more
code than `pad00` before the kernels, `pad32` 32 and `pad48` 48. It is
exported under a name that sorts before every Rust symbol (a crate's
functions lie in the order of their names, so a probe named after the
kernels moved nothing: device job 780) and kept by a `#[used]` static
(`#[used]` on a function is refused by rustc 1.100: job 14524852, below).
Each build was measured with `seed-gate --rows <the two calls> --rounds 1`,
four processes at each thread count, interleaved with `exp` under the rule
of (A): 40 processes.

**The build check, on the node, before anything was measured.** The probe
function at `0x99e230` in all four binaries, the kernels after it, each
exactly 16 bytes on from the last:

| build | sha256 | `tile_c32` | `tile_c64` | `tile_c64`'s place, mod 64 | symbols in common with `pad00` | of them at the same address | of them moved |
|---|---|---|---|---:|---:|---:|---|
| `pad00` | `15d9c2ca4a7ecd00…` | `0x9d78b0` | `0x9d7bb0` | 48 | — | — | — |
| `pad16` | `6fb6aff51544b0bb…` | `0x9d78c0` | `0x9d7bc0` | 0 | 6,975 | 4,819 | 2,156 by +16 |
| `pad32` | `7243eb9cde056dc3…` | `0x9d78d0` | `0x9d7bd0` | 16 | 6,975 | 4,819 | 2,156 by +32 |
| `pad48` | `9cab4cd0b028ebec…` | `0x9d78e0` | `0x9d7be0` | 32 | 6,975 | 4,819 | 2,156 by +48 |

What the pad moves, read from the `nm` listings: those 2,156 symbols, and
only they — 1,935 functions (78 global, 1,857 local) and 221 statics (180
initialised, 41 not), from the first function after the probe
(`0x99e9c0`) to the last static of the data segment (`0xd57530`). The 4,819
others, the code and the named read-only data of the crates linked before
the kernel crate's object, stay where they were. Against `exp` no symbol of
a pad is at the same address (`tile_c64`: +2,144 bytes in `pad00`).

**The instructions are the same.** On the node: of 10,868 names that two
pads hold in common, 10,867 with the same number of instructions and 10,839
with the same text; the 29 others are the pad's own function and 28
functions whose text differs in the *name* of a called function only. The
names: LLVM gives a symbol of its own a number made from what its module
holds, `.llvm.<digits>` at the end of the name; the pad changes the kernel
crate's module, so 108 names of `pad00` are not in `pad16` and 108 of
`pad16` not in `pad00` — the same 108 symbols without the number, 19,995
bytes in each — and a call to one of them prints the number (between `exp`
and `pad00`, 317 and 319 such names: fifteen modules' numbers differ). On
the workstation (job 783; job 782 failed on an edit of the reader, below),
with the names demangled and the numbers taken out: 9,695 functions compared,
every one with the same text in `exp` and in each of the four pads, and
between pads only the pad's own function differs. `pad00` is `exp` and
sixteen nops, instruction for instruction.

**The times.** Plan engine; µs, the median of four processes and their least
and greatest in parentheses:

| threads | call | `exp` | `pad00` | `pad16` | `pad32` | `pad48` |
|---|---|---:|---:|---:|---:|---:|
| 1 | `energy.coulomb@` | 1042.6 (1041.6–1052.6) | 982.3 (981.6–983.0) | 1026.2 (1020.1–1036.7) | 1040.8 (1039.5–1042.2) | 934.9 (933.7–937.1) |
| 1 | `df.mo_vo_right@k0-1` | 973.1 (971.8–977.3) | 953.9 (953.3–959.9) | 978.7 (971.7–985.3) | 976.4 (973.2–979.0) | 992.0 (989.8–999.8) |
| 4 | `energy.coulomb@` | 1039.6 (1039.3–1040.5) | 983.9 (981.6–985.7) | 1030.4 (1026.5–1036.2) | 1041.6 (1040.2–1043.1) | 935.6 (932.9–940.2) |
| 4 | `df.mo_vo_right@k0-1` | 262.2 (261.3–263.6) | 256.8 (256.2–258.9) | 261.8 (260.8–264.2) | 262.1 (261.9–262.5) | 267.0 (264.4–273.4) |

Every pair under the rule of (A); a shift without a word is beyond 1% with
the four processes of one all beyond the four of the other:

| threads | call | `pad00` / `pad16` | `pad00` / `pad32` | `pad00` / `pad48` | `pad16` / `pad32` | `pad16` / `pad48` | `pad32` / `pad48` | `exp` / `pad00` | null ≤ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `energy.coulomb@` | −4.28% | −5.63% | +5.07% | −1.41% | +9.76% | +11.33% | +6.14% | 0.87% |
| 1 | `df.mo_vo_right@k0-1` | −2.53% | −2.30% | −3.83% | +0.23%, does not differ | −1.34% | −1.57% | +2.01% | 0.88% |
| 4 | `energy.coulomb@` | −4.51% | −5.55% | +5.16% | −1.08% | +10.13% | +11.34% | +5.67% | 0.45% |
| 4 | `df.mo_vo_right@k0-1` | −1.89% | −2.00% | −3.82% | −0.11%, does not differ | −1.97% | −1.86% | +2.09% | 2.48% |

`exp` against the pads, in the columns' order (`energy.coulomb@`, then
`df.mo_vo_right@k0-1`): at 1 thread +1.60% **differs** and −0.57% does not
differ against `pad16`; +0.17% and −0.34%, does not differ, against `pad32`;
+11.52% and −1.90%, differs, against `pad48`. At 4 threads +0.90%,
inconclusive, and +0.16%; −0.19% and +0.05%; +11.12% and −1.81%, differs.
Through TBLIS no pair differs on either call, at either thread count:
within 0.33%.

Every process, the plan engine at 1 thread; and where in its page each
process's output lay (at 1 thread the same in every process of every
binary):

| build | process | `energy.coulomb@` | `df.mo_vo_right@k0-1` | output in its page |
|---|---:|---:|---:|---:|
| `exp` | 0 / 1 / 2 / 3 | 1042.9 / 1042.3 / 1041.6 / 1052.6 | 973.8 / 972.4 / 971.8 / 977.3 | 2016 / 1536 |
| `pad00` | 0 / 1 / 2 / 3 | 983.0 / 982.6 / 981.6 / 982.0 | 954.4 / 953.5 / 953.3 / 959.9 | 2016 / 1536 |
| `pad16` | 0 / 1 / 2 / 3 | 1029.8 / 1036.7 / 1020.1 / 1022.6 | 971.7 / 974.5 / 982.8 / 985.3 | 2016 / 1536 |
| `pad32` | 0 / 1 / 2 / 3 | 1039.5 / 1042.2 / 1041.2 / 1040.5 | 973.2 / 979.0 / 975.0 / 977.8 | 2016 / 1536 |
| `pad48` | 0 / 1 / 2 / 3 | 937.1 / 936.0 / 933.8 / 933.7 | 989.8 / 993.2 / 999.8 / 990.7 | 2016 / 1536 |

At 4 threads the output's place in its page is not one value per binary —
160, 272 or 960 for `df.mo_vo_right@k0-1`, 864, 1,072, 1,696 or 1,728 for
`energy.coulomb@`, differently from process to process, as in the
production gate — so at 4 threads (G) does not hold the output's place
still, and it is read with that in view. The time does not follow it: at
the same place, 272, `df.mo_vo_right@k0-1` reads 256.6 and 257.1 µs in
`pad00`, 260.8 to 264.2 in `pad16`, 262.0 in `pad32` and 262.1 to 263.6 in
`exp`; at 960, 256.2 and 258.9 in `pad00`, 261.9 in `pad32` and 266.4 to
273.4 in `pad48`. `energy.coulomb@` at 864: 981.6 and 982.3 µs in `pad00`,
934.4, 936.8 and 940.2 in `pad48`. But the processes of one binary are less
alike at 4 threads than at 1 — `energy.coulomb@` within 0.1% to 1.0%
according to the binary, `df.mo_vo_right@k0-1` within 0.2% to 3.4%, its null
there being 2.5% — so the 4-thread readings of (G) on that cell are the
weaker of the two; `energy.coulomb@` at 4 threads is as clear as at 1.

**What (G) shows.** One source, one plan, one input, one output's path, the
same instructions; the kernel crate's object 16, 32 or 48 bytes on; and the
time of both cells moves: `energy.coulomb@` over 934.9 to 1,040.8 µs at 1
thread (11.3% between `pad48` and `pad32`, 11.3% at 4 threads too),
`df.mo_vo_right@k0-1` over 953.9 to 992.0 µs (4.0%). Not with the size of
the step — `pad48` is the fastest on one cell and the slowest on the other —
but with where the code lies. TBLIS, whose kernels are in `libtblis.so`
(the same file, `61241a5c…`, in every run), does not move. And `pad00`,
which is `exp` and sixteen nops, reads 6.1% under `exp` on `energy.coulomb@`
and 2.0% under on `df.mo_vo_right@k0-1` with the same instructions: *the
making of a binary* suffices. That is all that separates `old`, `new` and
`exp` on these cells.

**What (G) does not show.** By what mechanism the position acts: the code
and the kernel crate's statics moved together, and no counter could be
read, so an instruction-cache conflict, the µop cache or the loop-stream
detector (which work on fixed-size windows of the instruction stream), the
branch predictor and the statics' addresses are not told apart. Nor is it
the kernel's own address modulo 64. `tile_c64` is at 48 in `pad00`, 0 in
`pad16`, 16 in `pad32` and 32 in `pad48`; at 48 in `old` and in `new` too,
and at 16 in `exp`. In the class 48 `energy.coulomb@` reads at 1 thread 982.3 µs in `old`,
982.3 in `pad00` and 932.3 in `new`; in the class 16, 1042.6 in `exp` and
1040.8 in `pad32`: a binary shares its kernel's class with another and
reads 5% from it. What acts is the engine's code against the
rest of what is hot, in more than six bits. Four positions 16 bytes apart,
two calls, one node: how wide the swings are over a longer range was not
measured.

### The attribution, by the rule of section 5

The rule, as written on 2026-12-13: *a real execution-path change* if the
plan reports differ or a plan note differs; *output alignment* if Milestone
1 finds the plan engine's time changes with the offset and (C) agrees; *heap
state (the output path)* if the plan is the same, the inputs are the same
and (C) finds a mode differs while Milestone 1 finds no offset does; *code
layout* if the plan is the same, the inputs are the same, the counts are
unchanged where they can be read, (C) finds no mode differs and (A)
reproduces the shift between binaries of one engine source; otherwise
bounded. Applied as it stands:

| condition | `df.mo_vo_right@k0-1` | `energy.coulomb@` |
|---|---|---|
| the plan reports differ | no: 4 of 4 UNCHANGED | no |
| an offset moves the time (Milestone 1) | no: at most 0.14%, the nulls 0.10% to 0.14% | no: at most 0.06%, the nulls 0.08% |
| the inputs differ | no | no |
| a mode of (C) differs | no, at 1 or at 4 threads | 1 thread: one, `fresh`/0, −1.03%; 4 threads: none |
| (A) reproduces the shift of one engine source | yes: +3.76%, +4.04% | yes: −5.08%, −5.19% |
| the counts | not readable | not readable |

- **`df.mo_vo_right@k0-1`: code layout.** Every condition of that branch
  that can be examined holds, and (G) shows it acting: four positions of one
  source, 953.9 to 992.0 µs at 1 thread and 256.8 to 267.0 µs at 4, with
  the output's path, the plan, the inputs and the instructions the same.
- **`energy.coulomb@`: code layout at 4 threads; at 1 thread the rule's
  letter gives the heap-state branch**, because one mode of (C) differs. The
  rule has no branch for two causes, and none is added now. Both readings
  are as they are: the output's path moves this cell by 1.03% at 1 thread,
  in one mode of four, by 0.03 points beyond the floor; code position moves
  it by up to 11.3% at both thread counts, with one output's path. The
  5.1% recorded between `old` and `new` lies within what code position alone
  does on this cell. How much each contributed to that 5.1% is not
  established.

**Established, under the declared rules.**

- The shifts are not a change of the path executed: the plan reports are
  identical and every function of the engine holds the same instructions in
  every binary.
- They are not the output's alignment: under control it moves the plan
  engine of these calls by at most 0.14%.
- The output's path (a buffer allocated afresh, held buffers) moves
  `df.mo_vo_right@k0-1` not at all and `energy.coulomb@` by 1.03% at 1
  thread in one mode, nothing at 4 threads.
- Where the code lies is able to move both cells by more than the shifts
  that were asked about — on `energy.coulomb@` 11.3% between two builds 16
  bytes of code apart, on `df.mo_vo_right@k0-1` 4.0% between two 48 bytes
  apart — and a third build of one source reads a third time.
- The one TBLIS cell that moved between the binaries, `sigma.green@call001`
  at 1 thread (+7.07%), is the output's alignment (first question), not
  the binary.

**Hypothesis, not established.** The mechanism of the layout effect, and
therefore whether it would survive another processor, another compiler or
another linker; and how much of the 5.1% of `energy.coulomb@` each of its two
supported causes carries. Not resolved either: the other plan cells that
moved by 1% to 2% between the binaries (their plans were not compared — (D)
covers the four anchor calls, not the other eleven); `screened.left@k1`
through TBLIS, 1.2% to 1.7% apart between binaries, of opposite signs at
the two thread counts; and the second state of `sigma.green@call001` through
the plan engine at 4 threads (Milestone 1).

## What the value gate should do about alignment

Nothing in `seed-gate` is changed by this log, and nothing below is made:
each is a recommendation to the review that the decision is left to.

1. **Leave the declared gate as it is: one buffer a call, and no condition
   on alignment.** For the plan engine the output's alignment is not a cause
   worth a condition — under control it moved these cells by at most 0.14%,
   and the output's whole path by at most 1.03%, in one cell at one thread
   count — and what does move them, where the code lies, is out of the
   output's reach. Through TBLIS one cell, `sigma.green@call001`, is 6% to
   7% slower at 1 thread and 4% at 4 with its output aligned to 16 bytes
   only. To pin that call's output to the 32-byte class would lower and
   steady its time, but it would make the recorded time the time of a
   placement that an application may not give, and a condition of the gate
   that the protocol and this log were written to keep out of it.
2. **Read the output's class from the record.** Every row of the gate's CSV
   carries `output_real`; its residue mod 32 tells a 16-byte-only time of
   `sigma.green@call001` from a 32-byte one without a new run — 109.2
   against 101.9 µs in (A). A column of the summariser (the residue, per
   cell and process) would be a change to a reader, not to the gate; whether
   it is wanted is for the review.
3. **Do not read a time as a property of the source.** Between binaries of
   one engine source the plan engine's cells moved 4.0% to 5.1%, and up to
   11.3% between four builds of one source spaced by 16 bytes of code. The timing rule of the
   value gate — its threshold, which is not touched here — should be read
   with that: a verdict belongs to a binary (its sha256) on a node, as its
   record says; a time compared with a time of another binary, across a
   rerun after any change to the harness, needs a margin for this or should
   not be compared. Whether the threshold's margin holds for an 11% swing of
   two cells is the question this log hands on.
4. **If times that hold across builds are wanted, it is work on the engine,
   as an experiment of its own**: to align the kernels' entries and loop
   heads, or the pack loops, explicitly, and to see with pads whether the
   time then stops following the position. Not begun here: no engine code
   was changed to make two times agree.
5. **What is not recommended**: a hidden knob (an environment variable, or
   a default that aligns the gate's buffer); a tolerance or a threshold
   moved to cover these swings; a pinned class for the whole gate.

The declared gate is not changed until this has been reviewed and the
decision is explicit.

## Checks run

- **Before `730a121b`**, on the workstation through its Slurm (rustc
  1.99.0; thirteen jobs while the experiment was written, 763 to 775, the
  last with every step at exit 0): fmt; clippy with TBLIS and with the TTGT
  arm; the package's tests with TBLIS — 59 passed, the one failure the
  census test on this device, whose `libtblis` sets FTZ and DAZ, and 60
  passed with the two bits cleared; the zqcbench suite with TBLIS and the
  TTGT arm, 63 passed; rustdoc; the gate summariser's tests. As its commit
  message says.
- **The build on the cluster** (smoke job 14511587, rustc 1.100.0; every
  later stage ran the binary it kept, `binary-a128-dc36a92d`, its sha256
  read before and after): the harness's tests 156 passed and 0 failed; the
  kernel crate's 397 passed, 0 failed, 1 ignored; the scripts'
  `test_zqcbench_seed_sync` 8, `test_idle_cpus` 7 and `test_tblis_decision`
  6 passed; the route-level check: 20 captured calls through both engines,
  at worst 5.88e-16 from the route
  (`build-align-smoke-14511587/totals.txt`).
- **The readers' tests in every measured job**, on the node before the
  first run of the stage: `test_align_summary.py`, `test_shift_summary.py`,
  `test_symbols.py` and `test_disasm_compare.py`, each exit 0 in 14524495,
  14524849 and 14534885. On the workstation, in job 783:
  `test_disasm_compare.py` OK, then the command line itself on `/bin/true`
  before the long run.
- **The records as fetched**, each directory checked against its own
  `SHA256SUMS` by `fetch.sh`: `align-1-14524495` (146 files),
  `align-2-14524849`, `align-3-14534885` and their `build-*` directories,
  "as on HPC2". Two are not whole: `align-3-14533747` (25 of 33 digests —
  the build that was refused left files that the digest list, written for a
  run that did not follow, does not hold) and `align-3-14524852` (its route
  and node files alone). Neither holds a measurement.
- **The pads' build check**, on the node before anything was measured: the
  probe before the kernels and `tile_c64` moved by 0, 16, 32 and 48 bytes,
  or the stage stops. It stopped once (14533747) and passed once (14534885).
- **The production gate.** Nothing under `crates/` or `benchmarks/` changes
  after `730a121b` (`git diff --stat 730a121b -- crates benchmarks` is
  empty), so fmt, clippy and the tests were not run again for this log's
  commits. `seed-gate`'s rule, tolerance and threshold are as they were;
  `exp` ran the declared gate whole eight times in 14524849 and eight times
  in 14534885, with no disagreement and no departure in any process. The
  five-hour gate was not rerun: its behaviour did not change.
- **The docs against the implementation**: the README's lines on
  `seed-align` against `align.rs` and `align/tests.rs` — the offsets, the
  null arm, `--output fresh` and `--held`, the refusal of a write outside
  the view, that the gate does not run it; and this log's figures against
  `alignment.txt`, `shift.txt`, `modes.txt`, `plans.txt`, `symbols.txt`,
  `disasm.txt`, `pads.txt` and the CSVs, laid out by `record_tables.py` on
  the workstation.

## The attempts that are not results

- **Smoke, job 14511587** (`cpu3-7`, 51 min 26 s, FAILED 1:0). Every step
  that built, tested or measured ended as asked — the build, the tests,
  `seed-accept`, `seed-verify` (37 calls, 84 arms, none disagreed), a short
  `seed-align`, the production gate of `exp` and of `new`. The marker is
  FAILED for its last step alone: `shift_summary.py` stopped on an alias
  row, whose `buffer_b` the CSV leaves empty. Three corrections of that
  reader and one of `align_summary.py`'s wording followed, each written into
  `PROTOCOL.md` section 9 before any measured job, and each reader's test
  now builds its records as the gate writes them. The smoke's readings are
  not used in this log.
- **Job 14524439** (`cpu3-8`, 1 s): the node check found the node as needed
  and stopped at its own last line on a variable that an edit of that
  morning had left unbound. Nothing built, nothing measured; its `node.txt`
  is kept.
- **Job 14524852, the first submission of `align-3`** (`cpu3-8`, 4 min 55 s,
  FAILED 1:0): `#[used]` on a function is refused by rustc 1.100 ("can only
  be applied to statics"). The four pad patches had been checked with `git
  apply --check` and never compiled — an omission of mine. Corrected to a
  `#[used]` static holding the function; nothing built, nothing measured.
- **Workstation jobs 780 and 781**, builds of the four pads: in 780 the
  probe, named `zqc_probe_pad`, sorted after the kernels and moved nothing
  (a crate's functions lie in the order of their names); with an exported
  name that sorts first, 781 moved `tile_c64` by 0, 16, 32 and 48 bytes.
- **Job 14533747, the second submission** (`cpu3-9`, 16 min 28 s, FAILED
  1:0): all four pads built; the build-time check refused them — the pad of
  0 nops, 3 bytes long, lay at a 4-byte boundary while those with `asm!` lay
  at 16, so the kernels stepped +0, +32, +48, +64 and the +16 class was
  missing. Nothing measured; its binaries and logs are kept. Every pad was
  given at least 16 nops.
- **On the workstation**, through its Slurm: job 776 was OOM-killed (the
  comparison held every instruction's text in memory); 777 ran with an
  earlier normalisation and is superseded by 779; 774 and 778 were
  cancelled. Job 782, the
  instruction reading of the pads, failed at once on an edit of mine to
  `disasm_compare.py` that had dropped two lines of `main()` — which its
  test does not go through; restored, and the job script now runs the
  command line on `/bin/true` first (783).
- **A submission command that failed before it made a job**: the first
  command that submitted `align-3` read the JobID of the job it was to wait
  for from a `tee` inside `$(…)`, which printed it twice, and `sbatch` took
  the second for its script (`Unable to open file 14524849`). Rewritten
  from `sacct`; the job that was made is 14524852, once.
- **A correction I had planned and did not make**: the protocol's note on
  job 14533747 says the kernels "skipped the mod-64 = 32 class", which I
  took to be a slip; the addresses are `0x9d7b90`, `0x9d7bb0`, `0x9d7bc0`,
  `0x9d7bd0` — classes 16, 48, 0 and 16 — so it is right as it stands.

## What this says, and what it does not

It says, for four calls at their reference extents, on one kind of node held
alone, turbo on, through one binary and four builds of it:

- The output's alignment matters to one of the sixteen cells, and through
  TBLIS: `sigma.green@call001`, at a 16/32 boundary — 6% to 7% at 1 thread
  and 4% at 4. It does not matter to the plan engine's cells: at most 0.14%
  under control in three of the four, against nulls of 0.05% to 0.14%, and
  0.56% against a null of 0.55% in the fourth, the bimodal one.
- The plan engine's shifts between two binaries of one engine source are
  reproduced in one job, are not a change of the path executed, of the
  inputs or of the output's alignment, and lie within what the position of
  the engine's code alone does: four builds 16 bytes of code apart read over
  11.3% on `energy.coulomb@` and 4.0% on `df.mo_vo_right@k0-1`.
- A time of the plan engine is the time of a binary. The same source, built
  twice, gave `energy.coulomb@` 932 µs and 1,042 µs on one node, in one job.
  That is what the campaign should carry from this log.

It does not say by what mechanism the position acts; whether the effect has
this size on another processor, with another compiler or linker, or for the
eleven calls whose plans were not compared; how wide the swings are over
positions further apart than 48 bytes; whether the 1.03% of one mode of
`energy.coulomb@` is more than two processes reading 0.03 points beyond a
floor; or what switches the second state of `sigma.green@call001` through
the plan engine at 4 threads. And it does not put the recorded verdict of
job 14493984 in doubt: that verdict is not touched and stands, with the
sha256 of its binary. An author-level investigation on one node, not a
campaign result; target 2.2 and the whole revised suite are not complete.

## What is left

Before the campaign uses the seed gate:

- **The decision on alignment** — the recommendation above: the gate left as
  declared, and whether the summariser prints the output's class. Not made
  here.
- **The threshold's margin**, given that two cells of the plan engine swing
  by up to 11% between builds of one source: for the review of the value
  gate.
- **The mechanism of the layout effect**: a node where counters are allowed
  (they were refused on HPC2 in every job of this task), finer pads — inside
  the kernels' loops, at the pack loops, at the callers' — and, if times
  that hold across builds are wanted, an explicit alignment in the engine
  tried as an experiment of its own.
- **Not pursued, a small question each**: the second state of
  `sigma.green@call001` through the plan engine at 4 threads (+15% to +26%
  in a tenth of its measurements); `screened.left@k1` through TBLIS, 1.2%
  to 1.7% apart between binaries, of opposite signs at the two thread
  counts; the plan reports of the eleven calls (D) did not compare; the
  TBLIS 16/32 effect on other shapes and extents, and whether it is worth a
  word to TBLIS.
- **Out of this task by instruction, not begun**: campaign wiring, official
  recording, tier-2 execution and the L2 conditions.
- **Where things are.** The experiment is in the repository at `730a121b`
  (`align.rs`, its tests, the README's lines). The protocol, the stage and
  reader scripts and the pad and plan patches are under the task's root on
  the cluster (`script/zqcbench-seed-v1/alignment/`; digests
  `hpc2-scripts.sha256`, list `851db2a5c1b1734b`) with a copy on the
  workstation (`tmp/zqc_seed_rust_port/hpc2/alignment/`) and the fetched
  records beside it (`hpc2/results/`). None of the cluster's scripts is in
  the repository; whether they should be carried into it is not decided.
