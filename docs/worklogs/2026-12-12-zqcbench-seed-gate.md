# zqcbench: the seed timing gate on a node the job held alone

> Fourth step of the ZQCBench seed member on this branch, after
> `2026-12-11-zqcbench-tier1.md`: the record that log deferred. The gate's
> declared run — `seed-gate --statistic median --rounds 8`, five processes at
> 1 thread and five at 4 — was made at the milestone-1 commit (`8d6ab6d7ae42…`)
> on a node of HPC2 that the job held alone, through Slurm, with the four
> measured cores at the `performance` governor. **No cell departs in any of
> the ten processes, and `|seeded/real − 1|` is at most 0.3% of the per-cell
> medians at 1 thread and 0.5% at 4, against nulls of at most 0.3% and 0.5%** —
> the bound measured for these fifteen calls on this node type. The greatest
> reading of one process, 3.9%, is the address of an output buffer speaking —
> its third recorded measurement moved with it — and is reported as that.
> Author-level acceptance measurements on one node type, not campaign results:
> nothing is published and the results repository is not touched. Target 2.2
> and the whole revised suite are not complete (last heading).

> **Erratum, 2026-12-13, written with the rerun of this gate
> (`2026-12-13-zqcbench-seed-placement.md`); the text below is left as it was
> written.**
>
> - `coulomb.metric@`'s output is not a scalar: it is 470 float64 values
>   (3,760 bytes), and `energy.coulomb@`'s alone is one element. The log says
>   so twice ("a scalar output in 16 µs"; "the two rows whose output is a
>   scalar") and so counts thirteen calls "whose output is not a scalar";
>   there are fourteen. What it says of the output's addresses is incomplete
>   rather than wrong: `coulomb.metric@`'s output moved between 8 and 13
>   addresses in each of the ten processes — its CSVs say so — and the text,
>   counting it among the scalars, draws no conclusion from it.
> - The "one address" of the larger outputs was not a buffer a call could call
>   its own: the allocator handed the same block to several calls in turn, so
>   that in every process the thirteen larger outputs went to four blocks at 1
>   thread and to five at 4.
> - A process counts eight rounds — forty samples of an arm in its whole-run
>   row — not seven, as two passages say; and the sentence about the second
>   4-thread process leaves out that process's first round, whose seeded
>   median was 1.4% below its own recorded median (the eight, in order: −1.4,
>   +0.4, +16.0, +1.0, +2.3, +2.8, +0.3, +0.3%).
> - What the last section leaves open is done in the rerun: the gate writes
>   every measurement's output into one buffer of the call's, and the declared
>   run was made again on the same node. The two addresses of the third
>   4-thread process differed in the output's alignment — 16 bytes only
>   against 32 — and across both runs that cell's time follows the alignment.

> **Follow-up, 2026-12-14.** The question of the output's placement that the
> last section of this log leaves open is taken up in
> `2026-12-13-zqcbench-seed-placement.md` and measured under control in
> `2026-12-14-zqcbench-seed-alignment.md`: the output's alignment moves one
> cell, `sigma.green@call001` through TBLIS, by 6% to 7% at 1 thread (16
> bytes only against 32) and no other; the gate is not changed for it, and
> this log's verdict stands as it is.

## What was declared, and what a run is

The question and the rule are the previous log's, restated and not changed:
for each call of an anchor row, does the contraction take the same time on the
seeded operands as on the recorded ones, beyond what the recorded operands
take when they are measured again (the null)? Per engine, four measurements a
round in one order — recorded, seeded, recorded again, recorded a third time —
all read from one page-aligned block, each arm's values copied in outside
anything timed and checked against its source bit for bit; a settling round is
measured first and dropped. A cell **departs** when `|seeded/real − 1|` exceeds
twice `|again/real − 1|` and at least 5%. The declared run is the median of
every sample over 8 rounds (5 samples after 1500 ms of priming a measurement),
five processes at each thread count, read together by
`zqcbench_gate_summary.py`; nothing in it or in the rule was tuned after a
result was seen. The cells are the 15 calls of the 12 anchor rows through two
engines, 30 at each thread count.

## Where and how it ran

- **HPC2** (HKUST-GZ; `hpc2login.hpc.hkust-gz.edu.cn`, Slurm 23.02.3),
  partition `a128m512ue`, `--exclusive --nodes=1 --ntasks=1 --cpus-per-task=4
  --mem=16G --cpu-freq=Performance`: job 14477915 on `cpu3-7` (AMD EPYC 7763,
  two sockets of 64 cores and two NUMA nodes, 32 MiB of L3 to each eight
  cores; kernel 5.4.0-155), from 2026-12-12T06:39:39Z to 11:23:56Z — 4 h 44
  min 17 s, of which the measured step is 4 h 42 min 58 s. The request was
  `cpu=4,mem=16G,node=1`; an exclusive job is allocated and accounted the
  whole node (`AllocTRES cpu=128,mem=16G,node=1`), which is what having it
  alone costs there: a request for part of a node of this partition is placed
  among other jobs' — its nodes serve `a128m512u` as well — and the rehearsal
  below landed on one whose 128 cores carried a load of 264. No large-memory
  partition was asked for.
- **Why that partition.** The two candidates bill an exclusive job alike. The
  `t4a_bench` repository on the cluster has no consistent record of the
  frequency request on `i64m512ue`: a probe (13996228, 2026-11-18) found it
  leaving the step at `powersave`, 800 MHz, and its README calls that a
  powersave partition, while three jobs a day later (14015385/86/88) read
  `performance` at 3.2 GHz in their steps. For the `a128` nodes its records
  (jobs 14015387/89/90) and the jobs here agree: in the step that carries
  `--cpu-freq=Performance` Slurm holds `Governor=Performance`, accounts
  `ReqCPUFreqGov=Performance`, and the four cores read `performance`. (The
  partition was first chosen on a misreading of those three jobs as having
  found `powersave`. That was found and corrected while the gate ran — here
  and in the cluster's README; with the records as they are the two candidates
  stand alike, and the node the gate had is the one this record is of.)
- **Cores.** The measured step was confined by its cgroup to CPUs 0–3
  (`Cpus_allowed_list: 0-3`; `TaskPlugin = task/cgroup,task/affinity`,
  `SelectTypeParameters = CR_CORE_MEMORY`), four cores of the one L3 domain
  0–7, which the stage script picks out of what the step may use. Every run
  is pinned besides, by `pinned.sh` of the commit: 1 thread on CPU 0, 4
  threads on CPUs 0–3, a run valid only if those CPUs were at most 5% busy
  over the three seconds before and after it. Every run was made at its first
  attempt — sixteen in all: two of `seed-accept`, two of `seed-verify`, ten of
  the gate, two of the generator — none discarded and none retried; a process
  of the gate took 28 min at 1 thread and 27 min at 4, at 563 and 571 MiB.
  Measurements are sequential, one process at a time; no two arms ever ran
  together.
- **Frequency: a governor, not a fixed rate.** `sbatch` printed no warning.
  The driver is `acpi-cpufreq` and the nominal range 1.5 to 2.4 GHz;
  `cpufreq/boost` reads 1 and belongs to root, so turbo is on and no job can
  switch it off; there is no `intel_pstate` on these nodes and so no
  `no_turbo`. The four cores read `performance` when the stage began and
  before and after every run, and `scaling_cur_freq` read 3.242 GHz while a
  gate process went: 3.2417 to 3.2429 GHz between the 10th and the 90th
  percentile of the 1568 readings of each 1-thread process on its one core,
  3.241 to 3.244 GHz on each core of a 4-thread process — above the nominal
  maximum, as it is with turbo on. The cores left idle beside a 1-thread
  process read 2.59 GHz, and the first readings of every run, in the idle
  seconds with which it begins, 1.6 to 1.8 GHz. Outside the step that carries
  the request the node is at `ondemand` (the batch step read 1.49 GHz on an
  idle CPU 0): the request is what puts the step's cores at `performance`.
  **Nothing here ran at a fixed frequency.** The four measurements of a round
  share whatever the cores ran at, and the null is read under it.
- **The frequency was sampled** while each run went: a shell of the same step
  read the four cores' `scaling_cur_freq` about once a second, with its own
  builtins (no process was started for a reading). It is the only other
  process that ran while a measurement was made; it shares the four cores
  with the measured one, and its processor time was recorded per run
  (`sampler.txt`): at most 0.12% of one core in any run, and 0.07 to 0.08% in
  a gate process — 1.2 to 1.3 s over 1650 to 1687 s.
- **Build.** The tree's native release build of `8d6ab6d7` (`--release
  --offline --locked` on vendored crates, `-C target-cpu=native`, 4 parallel
  `rustc`; binary `a3ff93568bd4…`), with TBLIS v2.0-beta2 for `zen3`
  (`libtblis.so` `61241a5c…`, TBLIS `b16a7329`, BLIS `358e689c`), rustc
  1.100.0, python 3.8.10. The binary was built once, by job 14475382 on this
  node type (252 s, 925 MiB at the peak); every job after it compiled nothing
  and found the same digest, which was read again when the measured stage
  ended and had not changed. The tests of the build stage run in the batch
  step, where the job may use all 128 CPUs (the harness tests took 7123 s of
  user time in 63 s); only the `srun` steps are confined to four. The corpus
  package is `tcontract-qcbench` at
  `a5fd359eeb…`; its anchor bundle (46 files, manifest `802ee177…`) and the
  reference vectors were copied from the workstation and digested.
- **Records.** Each job wrote the node's facts (`node.txt`), the governor
  before and after every run, the frequency samples, GNU time of every run,
  what every command printed and its CSVs, the sampler's cost, a
  `PROVENANCE.txt`, and a `SHA256SUMS` over all of it with the marker among
  the digests — checked again on the workstation after the fetch, 124 digests
  for 124 files — with the scripts as they ran
  copied beside them. They are in the cluster's `t4a_bench` repository under
  `scratch/zqcbench-seed-v1/gate-14477915/`, with the scripts in
  `script/zqcbench-seed-v1/` and a README there that gives the commands, the
  layout, every job and the cleanup; `digest.py` beside them prints every
  figure this log cites. After the gate the binary was kept beside its digest
  (`binary-a128-a3ff93568bd4`) and the build caches of the task were removed;
  the task takes 861 MB there, and no job of it is queued.

## What ran before the gate

In the job, in this order:

1. **The check**, seconds, before anything was built: the node holds this job
   alone (listed from inside), four cores of one L3 domain are in what the
   step may use, and they read the `performance` governor. A node that is not
   as the gate needs is refused with its facts and the job ends; nothing is
   built.
2. **The build and its tests**, on the node: the binary (nothing to compile,
   the digest as before); the harness's tests with TBLIS in release (138
   passed, 0 failed, with the doc-tests, of which there are none); the
   kernel's (397 passed, 0 failed, 1 ignored; the 53 doc-tests included); the
   binary's tests on the routes' own operands and output (20 captured calls,
   both engines at worst `5.88e-16` from the route); the Python tests (the
   gate summary's 8, the sync script's 8, `idle_cpus`'s 7,
   `tblis_decision`'s 6); the sync check.
3. **In the measured step**, sequential: `seed-accept` at 1 and at 4 threads
   (13 of the 13 golden tensors byte for byte at each; the anchor bundle's 46
   files as indexed); `seed-verify --rows all` at each — a correctness smoke
   under the job's 16 GiB, at the default `--max-gib 2`: the tier-1 rows of at
   most 2 GiB of A+B+C through both engines (37 calls, 84 engine arms, none
   disagreed; 3.0 GiB at the peak), the other 29 named as not run — each a
   tier-1 row above the bound, the largest 27.4 GiB — and not shrunk. The 63
   rows at the reference extents are job 355's, at
   96 GiB, in the previous log; the stage fails unless every call not run is
   one named above the bound and no engine arm disagreed.
4. **The gate**: at 1 thread, five processes of `seed-gate --threads 1
   --statistic median --rounds 8` (the default 5 samples after 1500 ms of
   priming); then the same at 4 threads. A process counts as a run made when
   its own status is 0 or 1 (1: a cell departs — a finding, not a failure),
   its CSV holds every cell, and no output failed to agree between the
   engines.
5. **The generator**, `seed-gen` on `periodic:p_iu@k0`, at each thread count,
   after the gate.

## What the gate found

### The rule

**Under the declared rule, no cell departs**: at each thread count, 0 of the
30 cells in each of the five processes (`departs` 0/5 in the tables at the end
of this section), and no process exited 1. The cell nearest the rule is 0.3%
from agreement against the floor of 5% (`screened.left@k1` through the plan
engine at 1 thread) and 0.5% at 4 threads (`screened.left@k0` through tblis,
`screened.left@k1` through the plan engine). Each process states the bound it
measured, over its own 30 cells:

| process | 1 thread: seeded within … of recorded | its null at most | 4 threads: seeded within … of recorded | its null at most |
|---|---:|---:|---:|---:|
| 1 | 0.4% | 0.7% | 0.7% | 1.4% |
| 2 | 1.0% | 0.9% | 2.1% | 1.0% |
| 3 | 0.6% | 0.6% | 3.9% | 1.1% |
| 4 | 0.6% | 0.8% | 0.6% | 0.6% |
| 5 | 0.5% | 0.8% | 1.2% | 1.1% |

### How close the ratios are

Over the five processes, the greatest `|ratio − 1|` among the 30 cells:

| | seeded / recorded, of the medians | in any one process | recorded again / recorded (the null), of the medians | in any one process | recorded a third time / recorded, of the medians | in any one process |
|---|---:|---:|---:|---:|---:|---:|
| 1 thread | 0.3% | 1.0% | 0.3% | 0.9% | 0.4% | 0.7% |
| 4 threads | 0.5% | 3.9% | 0.5% | 1.4% | 1.1% | 4.2% |

"Of the medians" is the median over the five processes; the 3.9% and the 4.2%
are one cell of one process, told of two subsections down. A process as a
whole sits on 1: the geometric mean of its 30 cells' seeded/recorded is
0.9997, 0.9996, 1.0000, 1.0001, 1.0000 at 1 thread and 1.0000, 1.0005,
0.9990, 1.0004, 0.9993 at 4; of its nulls 0.9996, 0.9994, 1.0002, 1.0003,
0.9995 and 1.0003, 1.0004, 1.0003, 1.0004, 0.9992. Cell by cell, the null
reaches from 0.991 to 1.008 among the 1-thread processes and from 0.986 to
1.011 among the 4-thread ones: the recorded operands measured twice in a
round move as far as the ratio does.

Outside the cell that the 3.9% and the 4.2% come from, the widest readings:

- `sigma.green@call001` through the plan engine read 1.0211 in the second
  4-thread process — its null there 1.0047, its third 0.9988 — and 0.9960 to
  1.0020 in the other four. Round by round, the medians of its seeded arm were
  16% high in one of the seven counted rounds, 2.3% and 2.8% in two, and
  within 1.1% in the other four; every arm of every round wrote at one address
  in that process. This is the scatter of a 108 µs call, seen once.
- `df.mo_occ_left@k0-1` through tblis at 1 thread: 0.9900 to 1.0061 over the
  five processes, its null 0.9912 to 1.0069 — the null as wide as the ratio.
- `coulomb.metric@` through tblis at 4 threads, a scalar output in 16 µs:
  0.988 to 0.998, its null 0.986 to 1.002, its third 0.982 to 1.009.

### From process to process, and within one

The time of a cell on the recorded operands moves, from process to process,
at most 4.37% at 1 thread and 4.16% at 4 threads, and 0.82% and 0.65% at the
median cell. The 4.37% is `exchange.matrix@k0` through tblis: 19.95 ms in the
first process and 19.11 to 19.17 ms in the other four — with its twin `@k1`
(19.90 ms, then 19.10 to 19.15 ms) — while through the plan engine the same
call moves 0.8% (13.89 to 14.00 ms). Every arm of that process moved with it:
the cell's ratios read 0.9991 to 1.0002. That is what the interleaved order
is for; the operand block's address differs from process to process, as the
kernel places it, and five processes cannot say whether that is the cause.
The 4.16% at 4 threads is `sigma.green@call001` through tblis and is the next
subsection's process.

Within one process the 40 samples of an arm scatter more than that, as
(greatest − least)/median: 9.99% at the median cell at 1 thread and 16.10% at
4, and up to 498% (`screened.left@k0`, tblis) and 848%
(`df.mo_vo_right@k0-1`, tblis) where single samples are outliers — which is
why the statistic is the median of every sample, and why one sample is never
compared. In one cell only (`exchange.matrix@k1` through tblis at 1 thread)
is the process-to-process spread of the recorded arm's time above its spread
within a process.

### Where the output went: a placement effect, seen once

The gate holds a call's *operands* at one address; the output is each
engine's own allocation, once per measurement, and the gate records where it
went (`output_*` of the CSVs, per arm). In nine of the ten processes every
arm of every round wrote the output of each of the 13 calls whose output is
not a scalar at one address. In the third 4-thread process three did not:
from the second round on for `sigma.green@call001`, and the third for
`exchange.matrix@k0` and `@k1`, the recorded and the recorded-again arms
wrote at one address and the seeded and the recorded-third arms at another.

Through tblis, `sigma.green@call001` — 48 µs, the shortest of the thirteen at
4 threads — took 49.6 to 50.3 µs at the first address and 47.5 to 48.3 µs at
the second, in the median of every counted round: the recorded operands
measured into the second address were as fast as the seeded ones. An arm's
slot in the round order is not what does it: the arms of the first and third
slots time within 1% of those of the second and fourth for these calls in the
other nine processes (208 values, 0.991 to 1.008) and within 0.6% for the
other twelve calls in this one. The cell's
seeded/recorded read 0.9613, its third/recorded 0.9581, and its null —
recorded against recorded, at one address — 1.0015. That is the greatest
reading of `|seeded/real − 1|` in the gate, the 3.9% of the tables above. It
is below the floor of 5%, so the rule does not flag it; above the floor, the
rule alone would have called it a departure on values, and only the third
measurement shows that it is not one. In the other four 4-thread processes
the cell read 0.9999 to 1.0010. Through the plan engine the call's four arms
read 107.9, 107.5, 109.1 and 108.3 µs over that process: no such split. Nor
do the two `exchange.matrix` calls show one beyond the scatter of their
rounds (4.7 ms through the plan engine and 6.7 ms through tblis; in that
process 1.0036 and 1.0021 seeded/recorded through the plan engine, against
0.9983 and 0.9968 through tblis). The two rows whose output is a scalar
(`coulomb.metric@`, `energy.coulomb@`) wrote their output at an address of
nearly every measurement's own and show nothing of this: their ratios move
with their nulls.

What it means is not decided here. It is recorded because it is the one
place among the calls whose output is not a scalar where the arms of a round
did not differ in their values alone, and
because its size — 4.3% for a call of 48 µs — is of the order the gate is
asked to resolve.

### The engines and the operands

- **The engines** agreed on every output of every measurement: within 1e-10
  in 14 of the 15 calls compared, and for `coulomb.metric@` within the
  contraction's rounding allowance (1.5e-09). None disagreed beyond it.
- **The operands** of the two sets of a call were read at the same addresses
  in every round of every run, from one page-aligned block (0.87 to 29.9 MiB
  a call, 159 MiB over the fifteen), each arm's values checked against their
  source bit for bit before anything was timed. No element was subnormal.
  Zeros are present in both sets of ten calls, in nearly equal counts (for
  `df.mo_vo_right@k0-1`, 29 232 recorded and 29 229 seeded). Transparent huge
  pages backed none of the blocks. The kernel reported no node for their
  pages, and the processor has two: nothing here says whether a block was on
  the node of the four cores that read it.

### The cells

`gate-{1,4}-summary.csv` as it stands: the median over the five processes and,
in parentheses, the least and the greatest of one process; `recorded` is the
median time on the recorded operands; `departs` counts the processes in which
the cell departs.

**1 thread, 5 processes**

| call | engine | recorded | seeded / recorded, over the processes | again / recorded, over the processes | third / recorded | departs |
|---|---|---:|---:|---:|---:|---:|
| `cd_ri_ao2mo_corpus/df.mo_occ_left@k0-1` | plan | 1.29 ms | 1.002 (0.994–1.002) | 0.999 (0.998–1.008) | 0.998 (0.993–1.006) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_occ_left@k0-1` | tblis | 2.87 ms | 1.000 (0.990–1.006) | 1.000 (0.991–1.007) | 1.001 (0.999–1.004) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vir_left@k0-1` | plan | 7.15 ms | 1.000 (0.999–1.000) | 1.000 (0.999–1.000) | 1.000 (0.999–1.001) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vir_left@k0-1` | tblis | 8.37 ms | 0.999 (0.997–1.003) | 0.999 (0.997–1.001) | 0.999 (0.996–1.001) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vo_right@k0-1` | plan | 959 µs | 1.000 (0.999–1.001) | 1.000 (0.998–1.000) | 1.000 (0.999–1.001) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vo_right@k0-1` | tblis | 2.61 ms | 1.000 (0.999–1.000) | 1.000 (0.999–1.000) | 1.000 (0.999–1.000) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vv_right@k0-1` | plan | 6.61 ms | 1.000 (1.000–1.000) | 1.000 (1.000–1.001) | 1.000 (1.000–1.000) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vv_right@k0-1` | tblis | 7.93 ms | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0/5 |
| `complex_ri_ghf_gks_corpus/coulomb.metric@` | plan | 79 µs | 1.001 (0.999–1.001) | 1.000 (0.999–1.002) | 1.000 (1.000–1.001) | 0/5 |
| `complex_ri_ghf_gks_corpus/coulomb.metric@` | tblis | 35 µs | 1.000 (0.999–1.002) | 1.000 (0.999–1.001) | 1.000 (0.999–1.001) | 0/5 |
| `pbc_r_ri_bse_corpus/bse.screened@k0-1` | plan | 2.19 ms | 1.000 (0.999–1.001) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0/5 |
| `pbc_r_ri_bse_corpus/bse.screened@k0-1` | tblis | 3.23 ms | 1.000 (0.996–1.002) | 0.997 (0.992–1.003) | 1.002 (1.000–1.003) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call001` | plan | 31.48 ms | 1.000 (0.998–1.000) | 1.000 (0.998–1.000) | 1.000 (0.998–1.000) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call001` | tblis | 34.55 ms | 1.000 (1.000–1.002) | 1.000 (1.000–1.001) | 1.000 (0.999–1.001) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call002` | plan | 31.47 ms | 1.000 (0.999–1.002) | 1.000 (0.998–1.000) | 1.000 (0.998–1.001) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call002` | tblis | 34.56 ms | 1.000 (1.000–1.001) | 1.000 (0.999–1.001) | 1.001 (0.999–1.001) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k0` | plan | 899 µs | 1.000 (0.998–1.001) | 0.998 (0.996–1.001) | 1.001 (0.998–1.003) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k0` | tblis | 1.01 ms | 1.002 (0.995–1.005) | 1.000 (0.998–1.004) | 0.999 (0.997–1.005) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k1` | plan | 899 µs | 0.997 (0.994–1.004) | 1.000 (0.995–1.000) | 0.996 (0.994–1.004) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k1` | tblis | 1.01 ms | 0.999 (0.996–1.002) | 0.999 (0.995–1.004) | 1.002 (0.999–1.006) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/energy.coulomb@` | plan | 988 µs | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.001) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/energy.coulomb@` | tblis | 678 µs | 1.000 (1.000–1.001) | 1.000 (0.999–1.000) | 1.000 (1.000–1.001) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k0` | plan | 13.95 ms | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (0.999–1.000) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k0` | tblis | 19.15 ms | 0.999 (0.999–1.000) | 1.000 (0.999–1.001) | 1.000 (0.999–1.000) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k1` | plan | 13.95 ms | 1.000 (0.999–1.000) | 1.000 (0.999–1.000) | 1.000 (0.999–1.000) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k1` | tblis | 19.14 ms | 1.000 (1.000–1.000) | 1.000 (1.000–1.001) | 1.000 (1.000–1.001) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.contract@call001` | plan | 7.31 ms | 1.000 (0.998–1.000) | 1.001 (0.998–1.007) | 1.000 (0.998–1.001) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.contract@call001` | tblis | 10.45 ms | 1.000 (0.998–1.001) | 1.000 (0.998–1.002) | 1.001 (0.998–1.004) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.green@call001` | plan | 361 µs | 1.001 (1.001–1.001) | 1.000 (1.000–1.001) | 1.000 (1.000–1.000) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.green@call001` | tblis | 102 µs | 1.000 (0.999–1.002) | 1.000 (1.000–1.001) | 1.000 (1.000–1.001) | 0/5 |

**4 threads, 5 processes**

| call | engine | recorded | seeded / recorded, over the processes | again / recorded, over the processes | third / recorded | departs |
|---|---|---:|---:|---:|---:|---:|
| `cd_ri_ao2mo_corpus/df.mo_occ_left@k0-1` | plan | 362 µs | 1.000 (0.998–1.004) | 0.999 (0.995–1.001) | 0.998 (0.992–1.002) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_occ_left@k0-1` | tblis | 804 µs | 1.002 (0.999–1.004) | 1.001 (0.998–1.004) | 1.000 (0.998–1.001) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vir_left@k0-1` | plan | 1.83 ms | 1.000 (0.999–1.001) | 1.000 (0.999–1.002) | 1.000 (0.998–1.001) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vir_left@k0-1` | tblis | 2.31 ms | 1.001 (0.999–1.012) | 0.999 (0.994–1.006) | 1.000 (0.995–1.004) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vo_right@k0-1` | plan | 259 µs | 1.001 (1.000–1.003) | 1.001 (1.001–1.003) | 1.000 (0.996–1.001) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vo_right@k0-1` | tblis | 717 µs | 1.001 (1.000–1.003) | 1.000 (0.999–1.002) | 0.999 (0.998–1.002) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vv_right@k0-1` | plan | 2.16 ms | 1.000 (1.000–1.001) | 0.999 (0.999–1.001) | 1.000 (0.999–1.001) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vv_right@k0-1` | tblis | 2.04 ms | 1.000 (1.000–1.001) | 1.001 (0.999–1.002) | 1.001 (0.999–1.001) | 0/5 |
| `complex_ri_ghf_gks_corpus/coulomb.metric@` | plan | 81 µs | 1.000 (0.999–1.001) | 1.000 (0.999–1.001) | 1.001 (1.000–1.001) | 0/5 |
| `complex_ri_ghf_gks_corpus/coulomb.metric@` | tblis | 16 µs | 0.996 (0.988–0.998) | 0.995 (0.986–1.002) | 0.989 (0.982–1.009) | 0/5 |
| `pbc_r_ri_bse_corpus/bse.screened@k0-1` | plan | 565 µs | 0.999 (0.995–1.001) | 1.000 (0.994–1.006) | 0.999 (0.994–1.002) | 0/5 |
| `pbc_r_ri_bse_corpus/bse.screened@k0-1` | tblis | 840 µs | 1.000 (0.998–1.002) | 1.001 (0.999–1.002) | 1.001 (0.998–1.002) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call001` | plan | 9.05 ms | 1.000 (0.999–1.006) | 1.000 (1.000–1.003) | 1.000 (0.999–1.001) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call001` | tblis | 9.96 ms | 0.999 (0.999–1.000) | 1.000 (1.000–1.001) | 1.000 (0.999–1.001) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call002` | plan | 9.05 ms | 1.000 (0.997–1.000) | 1.000 (0.996–1.000) | 1.000 (1.000–1.002) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call002` | tblis | 9.96 ms | 1.000 (0.999–1.000) | 1.000 (1.000–1.001) | 1.000 (0.999–1.001) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k0` | plan | 263 µs | 1.002 (0.993–1.003) | 1.001 (0.998–1.003) | 1.001 (0.999–1.007) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k0` | tblis | 308 µs | 0.995 (0.994–1.007) | 0.998 (0.995–1.010) | 0.997 (0.991–1.010) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k1` | plan | 262 µs | 1.005 (0.998–1.005) | 1.002 (0.998–1.004) | 1.003 (0.994–1.006) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k1` | tblis | 309 µs | 1.001 (0.993–1.002) | 0.998 (0.994–1.004) | 1.001 (0.993–1.003) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/energy.coulomb@` | plan | 983 µs | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/energy.coulomb@` | tblis | 641 µs | 1.000 (0.998–1.001) | 1.001 (0.999–1.002) | 1.000 (0.998–1.002) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k0` | plan | 4.74 ms | 1.000 (0.998–1.004) | 1.000 (0.999–1.002) | 0.999 (0.999–1.005) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k0` | tblis | 6.73 ms | 1.000 (0.998–1.002) | 1.000 (0.998–1.002) | 0.999 (0.998–1.000) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k1` | plan | 4.74 ms | 1.001 (0.999–1.002) | 0.999 (0.999–1.001) | 1.001 (1.000–1.002) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k1` | tblis | 6.73 ms | 1.000 (0.997–1.001) | 1.000 (0.998–1.001) | 1.000 (0.998–1.001) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.contract@call001` | plan | 1.93 ms | 0.999 (0.997–1.000) | 0.999 (0.998–0.999) | 1.000 (0.997–1.000) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.contract@call001` | tblis | 4.08 ms | 0.999 (0.996–1.004) | 1.000 (0.997–1.004) | 1.001 (0.997–1.004) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.green@call001` | plan | 108 µs | 1.000 (0.996–1.021) | 1.005 (0.998–1.011) | 1.000 (0.999–1.012) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.green@call001` | tblis | 48 µs | 1.000 (0.961–1.001) | 1.001 (0.998–1.002) | 1.000 (0.958–1.000) | 0/5 |

### What this says, and what it does not

For these fifteen calls at their reference extents, on this node type, with
this binary and this TBLIS build, at 1 and 4 threads, the seeded operands
take the same time as the recorded ones to within 0.3% of the per-cell medians
at 1 thread and 0.5% at 4 — as fine as five processes resolve, a cell's time
moving 0.82% and 0.65% from process to process at the median — and no cell
comes near the rule. That is a bound measured under tested conditions, not a
claim that a call's time never depends on its values. In particular the null
is the recorded operands measured again in the same round, at the same operand
address and — in every process but one — into the same output address: a
difference that rides on where the output lands is outside what the null
sees, and nothing here sizes such an effect in general. Nothing in the rule,
the floor, the protocol or the harness was changed after these results were
seen.

## The generator

`seed-gen` on `periodic:p_iu@k0`, after the gate at each thread count, timed
outside every contraction's timed region: one complex128 tensor of extents
[27, 168, 4, 58] — 1 052 352 elements, 16 837 632 bytes — and the sha256 of
its stored order `7cd7f371…` at both thread counts, as in the smoke.

| threads | seconds | elements / s | MiB / s | peak RSS (VmHWM) |
|---|---:|---:|---:|---|
| 1 | 0.156 | 6.73 M | 102.8 | 24.4 MiB (7.3 before) |
| 4 | 0.099 | 10.59 M | 161.5 | 24.5 MiB (7.5 before) |

For scale, by arithmetic and not measured: the gate's largest operand block,
29.9 MiB, is filled in under a third of a second at one thread; the largest
tier-1 row's 27.4 GiB of operands would take under five minutes at that rate
and under three at four threads.

## Checks run

- **On the node, in the gate job** (`cpu3-7`, AMD EPYC 7763; rustc 1.100.0;
  the cluster's TBLIS prefix of v2.0-beta2 for `zen3`): the build stage of
  the previous section, in full. The smoke job ran the same before it.
- **Not rerun for this record**, because this commit changes no code: the
  previous log's lists stand — the editing host's and the recording host's
  (job 354) — and the ISA-specific gates stay unrun, for the reason given
  there. The stage script and the wrapper files that ran on HPC2 are not of
  this repository; they are in the cluster's `t4a_bench` repository, with
  the README that says how they were tried before an exclusive node was
  asked for.

## The attempts that are not results

- **The shared-node runs on the recording host** (the `research` partition,
  68 of 128 CPUs busy; five runs, 2 to 5 rounds) are the pilot evidence of
  the seed log and stay that: there a ratio moved to either side of 1 from
  run to run and the null moved as much, so no verdict was drawn. They are
  not compared with the gate's numbers, and nothing of them is folded into
  it.
- **On HPC2, before a run was made**: job 14475240, a rehearsal on `debug`,
  cancelled while pending (that partition's QoS caps the whole community at
  16 CPUs and 8 jobs, every user being under one account); job 14475376,
  failed in 0 s — a batch script's `$0` is Slurm's copy of it in the spool
  directory, so the wrapper looked for `env.sh` in the wrong place; job
  14475382, failed after 21 m 52 s with nothing measured — the build, 138
  harness tests, 344 kernel tests and every other check passed, and the step
  failed when the doc-tests could not start, `rustdoc` not being named for a
  PATH without rustup's shims (fixed by `RUSTDOC`); job 14475552, the
  rehearsal as an ordinary 4-CPU job, cancelled after 21 m — its node was
  shared with jobs holding 112 of the 128 CPUs, its build passed and its
  tests were still running. What each of them cost is in the cluster
  repository's README with its state and its log.
- **The smoke, job 14475771** (`cpu3-7`, 2026-12-12T05:52:35Z to 06:36:22Z,
  43 m 47 s): the whole path on the exclusive
  node with the gate at 2 rounds and two processes a thread count. It gave
  the walltime and showed the path; its numbers are not the gate's and are
  not read as a verdict.
- **On the workstation**, through its own Slurm: the stage script was tried
  against a tree of made-up cpufreq files (this host's kernel shows none)
  and on a build of the same commit. A measure refused there — by another job
  on the node, by a governor other than the one asked for, by cores not idle
  before or after a run — is the guard working, and nothing measured there
  is a number of this record. The direct large-memory run of the previous
  session, which took the workstation's WSL instance down, was never a
  result either; since then nothing of this task runs on that device outside
  Slurm, and nothing large runs on it at all.

## What is left

- **What the verdict does not cover.** It is a bound measured under these
  conditions: fifteen calls of twelve anchor rows at their reference extents,
  one binary of one commit, one node type, TBLIS v2.0-beta2 for `zen3`, 1 and
  4 threads, seven counted rounds in each of five processes, with turbo on —
  the loaded cores read 3.242 GHz throughout, but nothing fixed them there,
  and the four measurements of a round share whatever the cores ran at, so a
  rate that moved within a round would be read in the ratio and in its null
  alike. It says nothing about the 51 tier-1 rows that are not anchors, about
  other extents, other thread counts, other machines or a fixed frequency. A
  difference smaller than the scatter of these processes would not have been
  seen: 0.8% at 1 thread and 0.65% at 4, from process to process at the
  median cell.
- **The output's placement.** The harness holds the operands at one address
  and only records where each measurement's output went. In one process of
  the ten that was two addresses, by arm slot, and a 4.3% difference followed
  it for one cell. Whether the gate should hold the output at one address as
  it holds the operands, or count a round only when every arm's output is at
  one address, is not decided here; were the harness changed for it, the gate
  would be run again, and this record would stand as it is.
- **Against a recorded output, only the anchors**, as before: 15 calls of 12
  rows are compared with what the application recorded, and every other row
  that runs is checked across the two engines only.
- **Away from the reference extents, unverified**; `--l2` is refused for a
  realized row.
- **Tier 2**: 7 rows, named and not run, never generated, allocated or
  shrunk.
- **Before an official record**: the campaign wiring in
  `tcontract-benchmark` (the revision pin, the suite declaration, the
  pages), as for the fixed-extent families; the TBLIS prefix's `config` read
  and not mixed with another's (`zen3` here, `skx` on the AVX-512 recording
  host); a host whose frequency is fixed, or whose condition is recorded as
  it is here — the recording host's `bench` partition was occupied when the
  gate was first tried, and this record says what a node the job held alone
  with turbo on can and cannot show; and CI linting the `tblis`-gated code
  where a prefix exists.
- **License**: the corpus repository states none.
- **Target 2.2 and the whole revised ZQCBench suite are not complete.**
