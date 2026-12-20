# zqcbench: the seed timing gate with its output at one address

> Fifth step of the ZQCBench seed member on this branch, after
> `2026-12-12-zqcbench-seed-gate.md`, and what that log left open: where the
> output went. In the first gate the engine runner allocated the output afresh
> for each measurement, and the gate only recorded where; in one of the ten
> processes two arms of a round wrote at one address and two at another, a
> cell's time followed the address, and the rule's null did not see it. The
> gate now writes every measurement's output into one buffer of the call's —
> allocated before anything is timed, never moved — and makes no round of a
> measurement written anywhere else. **The declared run was made again at the
> placement commit (`6dc9a12fea4f…`) on the node the first gate had (HPC2 job
> 14493984, `cpu3-7`, held alone): every engine wrote the output of every cell
> at one address in every measurement of every round of every process; no cell
> departs in any of them; `|seeded/real − 1|` is at most 0.2% of the per-cell
> medians at 1 thread and 0.4% at 4, against nulls of at most 0.2% and 0.3%.**
> No seeded-versus-real departure is resolved by the change, because under the
> rule there was none: the one reading that was an address speaking (3.9%)
> does not recur, and that cell now reads within 0.53% of 1 in every process.
> Author-level acceptance measurements on one node type, not campaign results:
> nothing is published and the results repository is not touched. Target 2.2
> and the whole revised suite are not complete (last heading).

## What was wrong

The gate holds a call's *operands* at one address, each array of the block at
a page boundary. Its *output* was the engine runner's: `run_operands` made a
new buffer of the call's output for every measurement, every engine of that
measurement wrote into it, and it was dropped with the measurement. The gate
recorded where each arm's output went (`output_*` of the CSVs) and held
nothing. What the raw CSVs of job 14477915 say of it, a process at a time:

| call | output | addresses a process wrote it at, 1 thread | 4 threads |
|---|---|---|---|
| `energy.coulomb@` | 1 c64 | 29, 30, 28, 30, 28 | 29, 27, 31, 31, 27 |
| `coulomb.metric@` | 470 f64 | 9, 10, 10, 12, 11 | 8, 8, 13, 10, 9 |
| `exchange.matrix@k0`, `@k1`, `sigma.green@call001` | 3,364 c64 | 1, 1, 1, 1, 1 | 1, 1, **2**, 1, 1 |
| the ten others | 28,224 to 526,176 elements | 1 each | 1 each |

The "1" of the larger outputs was not a buffer a call could call its own: the
allocator handed the same block to several calls in turn, so that in every
process the thirteen larger outputs went to four blocks at 1 thread — the
three of 3,364 elements to one, three calls to a second, three to a third and
four to a fourth — and to five at 4 (one, two, three, three and four calls),
and 40 to 50 blocks served the fifteen calls. That was the allocator's doing,
the same in nine processes. In the third 4-thread process it was not: from
the second round on for `sigma.green@call001`, and the third for the two
`exchange.matrix` calls, the recorded and the recorded-again arms wrote at one
address and the seeded and the recorded-third arms at another.

What that did is in the first log. Through tblis, `sigma.green@call001` at 4
threads took 49.6 to 50.3 µs at `…0dfb0` and 47.5 to 48.3 µs at `…33380`: the
recorded operands measured into the second address were as fast as the seeded
ones. The cell's seeded/recorded read 0.9613, its third/recorded 0.9581, and
its null — recorded against recorded, at one address — 1.0015. The rule did
not flag it, 3.9% being under the floor of 5%; above the floor it would have
called it a departure on values, and only the third measurement showed that
it was not one. The null is "the recorded operands measured again in the same
round": where two arms of a round differ in anything but their values, the
null is blind to it. An application allocates its output once and calls into
it again and again; the output's address is no property of the values, and a
gate about values should not let it vary between the arms.

An erratum to the first log is written there: it calls `coulomb.metric@`'s
output a scalar. It is 470 float64 values, and it moved.

## The policy: one buffer of the call's

`output_policy = one_buffer`, in `benchmarks/benchmarks/zqcbench/l1/gate.rs`
and the engine runner's output plumbing:

- **One buffer, allocated before anything is timed.** A call prepared for the
  gate owns a `Vec<T>` of its output's size, made when the call is prepared —
  with the operand block — and never reallocated or moved.
- **Cleared outside the timed region.** Before each measurement the buffer is
  set to zero. The engines write it with β = 0 and read none of what it held;
  clearing keeps what a buffer newly allocated for each measurement gave, that
  an element no engine writes reads zero and not the measurement before.
- **The runner writes into the buffer it is given.** A new entry point,
  `run_operands_into`, returns what the engines measured and where each of
  them wrote (`Measured::written`) and no output; `run_operands`, which
  `tcbench` and `qcbench` call, is as it was, on the same private function. A
  buffer of another size is refused: nothing runs. The runner's copy of the
  first engine's output, against which the others are held, is made outside
  the timed regions, as before.
- **A round is made only of measurements written into that buffer.**
  `round_of` refuses a round in which any engine of any arm wrote anywhere
  else: the round is not made, no later arm or round of the call is measured,
  and the call counts as not run — the gate ends incomplete (exit 3, unless an
  engine disagreed), naming the engine and both addresses. A measurement no
  engine made makes no round, as before, and a gate that measured nothing
  still does not exit 0.
- **The CSV says so.** `output_*` is the address of each measurement — now
  the same one — `output_elements` the buffer's size in elements, and
  `output_policy` the policy. The report says of each call that every engine
  wrote its output, so many elements, into the call's one buffer at such an
  address.

**Not changed:** the operands' values and shapes; the operand block and its
page boundaries; the engines and their order; the arms and their order; the
settling round, the priming, the samples, the rounds, the processes and the
statistic; the rule and its floor. The commit touches the gate, its tests,
the runner's output plumbing (`tcbench/engines/run.rs`, `mod.rs`), the
cross-process summariser and the README — seven files, +898 and −102. The
kernels and the generator are not among them, and nothing of this is a new
condition of the benchmark: the policy is a property of the gate, written
into every row, not a setting of it.

**What it does not fix:** the buffer's alignment. A `Vec<T>` is aligned to
`T`, and where it lands is the allocator's; the page boundaries fixed are the
operands'. That bore on one cell in the rerun and may have on another, two
sections below.

## The tests

Seven tests were added to `l1/gate/tests.rs` and two extended; through
`cargo test -p tcontract-bench --features tblis` the gate binary's tests went
from 42 to 49 and the package's from 138 to 145. Each runs the engines for
real, through both.

- **`the_output_stays_at_one_address_between_two_free_blocks_of_its_size`** —
  `exchange.matrix`, 3,364 elements, the size that moved in job 14477915. Two
  free blocks of the output's size are shaped before the first measurement
  and kept free, and strings come and go between the arms; over three rounds
  of the four measurements every engine's address is the buffer's, which has
  not moved.
- **`a_scalar_output_stays_at_one_address_between_strings_that_come_and_go`** —
  `energy.coulomb`, one element: the same shaping over eight rounds, then
  eight rounds through `round_of`, each arm's recorded address the buffer's.
- **`a_float64_call_writes_its_small_output_into_the_calls_one_buffer`** —
  `coulomb.metric`, 470 float64, a cancelling sum: three rounds shaped and
  eight through `round_of`, every address the buffer's and no arm mismatched:
  the engines still agree through the call's buffer.
- **`an_output_written_anywhere_else_than_the_calls_buffer_is_refused`** —
  `at_one_place` accepts both engines at the buffer, names the engine and
  both addresses when one wrote elsewhere (at job 14477915's second address),
  refuses an engine whose address is not known, and has nothing to refuse
  when nothing ran.
- **`a_round_is_made_only_when_every_measurement_wrote_into_the_calls_buffer`**
  — replays job 14477915's pattern, the recorded arms at one address and the
  seeded arm's at another: no round is made and none recorded; a measurement
  no engine made makes none either; every engine of every arm in the buffer
  makes one, which says where each wrote.
- **`the_runner_writes_into_the_buffer_it_is_given_and_hands_no_output_back`**
  — `run_operands` as every caller had it (one buffer for the engines, the
  last engine's handed back) beside `run_operands_into` into a buffer holding
  values no engine wrote: both engines write it, it is not moved, grown or
  shrunk, what they wrote is what the owned run returned, and nothing comes
  back in `outputs`; a buffer of another size runs nothing and is left as it
  was.
- **`a_measured_calls_csv_rows_say_where_every_measurement_wrote`** — the
  CSV's `output_*`, `output_elements` and `output_policy`.

The extended two are `every_arm_is_measured_at_one_place_and_the_block_holds_what_it_says`
(the output at one place, its size) and `the_csv_carries_each_round_and_the_run_with_what_they_are_read_against`
(the new columns). The summariser's tests went from 8 to 11: a run that
declares `one_buffer` is held to it — its rows must show every cell at one
recorded address in every measurement, or it is refused with the cells named
(exit 1) — runs of the two policies are not read together, and a run without
the column is read as `allocator` and reported as it is.

**Do they fail where the defect was?** A test to the same effect, adapted to
the gate as it was at `80a9706f` and run on that tree through the
workstation's Slurm (job 761), measured three calls: 0 passed, 1 failed. The
one-element output was written at 12 addresses in 12 measurements — three a
round, by arm slot — and at 28 over eight rounds, where the new gate writes
at one. The 3,364- and the 470-element outputs did not move on that host
under the tests' shaping, on the old gate as on the new: its allocator did not
do there what the cluster's did in job 14477915. Their moving is covered by
the two refusal tests, which replay the job's own pattern and address, and by
the rerun's records.

**A finding of the editing host.** Its `libtblis.so` — a TBLIS built as a
dependency of a DIRAC 26.1 source tree on that host — sets FTZ and DAZ in the
MXCSR when it is loaded: 0x1fa0 becomes 0x9fe0, and a thread made after
inherits them. The library's recorded compiler flags end in `-Ofast`, which
has GCC link `crtfastmath.o`, whose constructor sets both bits. The census
test of the gate
(`the_census_counts_zeros_and_subnormals`, code this change does not touch)
therefore sees no subnormal there and fails, alone and in the suite, on
`80a9706f` as on the new tree (job 757). With the two bits cleared after the
library's constructor the suite is whole: 49 of 49 (job 762). The cluster's
library leaves the register alone, as its record shows below.

## Where and how it ran

- **HPC2** (HKUST-GZ; `hpc2login.hpc.hkust-gz.edu.cn`, Slurm 23.02.3),
  partition `a128m512ue`, `--nodelist=cpu3-7 --exclusive --nodes=1
  --ntasks=1 --cpus-per-task=4 --mem=16G --cpu-freq=Performance`: job 14493984
  on `cpu3-7` (AMD EPYC 7763, the node of the first gate; kernel 5.4.0-155),
  from 2026-12-12T14:31:29Z to 19:18:18Z — 4 h 46 min 49 s, of which the
  measured step is 4 h 42 min 59 s. The request was `cpu=4,mem=16G,node=1`;
  an exclusive job is allocated and accounted the whole node
  (`AllocTRES billing=128,cpu=128,mem=16G,node=1`). `--time=06:00:00`: the
  first gate took 4 h 44 min 17 s. `sbatch` printed no warning; `cpu3-7` was
  idle in both its partitions when it was submitted, and the account's queue
  was empty. No shared and no large-memory partition was asked for.
- **Cores.** The measured step was confined to CPUs 0–3 (`Cpus_allowed_list:
  0-3`), four cores of the one L3 domain 0–7; every run pinned besides, by
  `pinned.sh` of the commit: 1 thread on CPU 0, 4 threads on CPUs 0–3, a run
  valid only if those CPUs were at most 5% busy over the three seconds before
  and after it. Sixteen runs, all valid at the first attempt: two of
  `seed-accept`, two of `seed-verify`, ten of the gate, two of the generator.
  A process of the gate took 28 min at 1 thread (1685 to 1687 s) and 27 min
  at 4 (1649 to 1650 s), at 576 to 577 MiB and 580 to 581 MiB. Measurements
  are sequential, one process at a time.
- **Frequency: a governor, not a fixed rate.** The driver is `acpi-cpufreq`
  and the nominal range 1.5 to 2.4 GHz; `cpufreq/boost` reads 1 and belongs
  to root, so turbo is on and no job can switch it off; there is no
  `intel_pstate` and no `amd_pstate` on the node. The four cores read
  `performance` when the stage began and before and after every run.
  `scaling_cur_freq` of the loaded core read 3.2415 to 3.2428 GHz between the
  10th and the 90th percentile of the 1568 readings of each 1-thread process,
  and on each core of a 4-thread process 3.2409 to 3.2439 GHz; the cores left
  idle beside a 1-thread process read 2.59 GHz. **Nothing here ran at a fixed
  frequency.** The four measurements of a round share whatever the cores ran
  at, and the null is read under it. The sampler — a shell of the same step
  reading the four cores about once a second — took at most 0.09% of one core
  in any run, 0.07 to 0.08% in a gate process.
- **The floating-point control register**, read on the node before and after
  the TBLIS library is loaded and in a thread created after: `0x1fa0`, FTZ
  and DAZ clear, each time (`mxcsr.txt`). It is read because the editing
  host's build of the library sets both when it is loaded (The tests).
- **Build.** The tree's native release build of `6dc9a12f` (`--release
  --offline --locked` on vendored crates, `-C target-cpu=native`, 4 parallel
  `rustc`; binary `d3a102b50f6a…`, 16,129,920 bytes), with TBLIS v2.0-beta2
  for `zen3` (`libtblis.so` `61241a5c…`), rustc 1.100.0, python 3.8.10. It was
  built once, by the smoke job 14492294 on this node (237 s, 926 MiB at the
  peak, 90 crates); the gate job compiled nothing and read the same digest
  when its measured stage ended. The corpus package is `tcontract-qcbench`
  at `a5fd359eeb…`, its anchor bundle and reference vectors as in the first
  gate.
- **Records.** As for the first gate — the node's facts, the governor before
  and after every run, the frequency samples, GNU time of every run, what
  every command printed and its CSVs, the sampler's cost, `PROVENANCE.txt`
  (the commit, the binary's sha256, what the sbatch file asks, the policy and
  the rule), the scripts as they ran, and a `SHA256SUMS` over all of it with
  the marker among the digests — in the cluster's `t4a_bench` repository under
  `scratch/zqcbench-seed-v1/place-gate-14493984/`, checked again on the
  workstation after the fetch: 125 digests for 125 files.
  `place-smoke-14492294/` (83 digests) is the smoke's. The scripts are in
  `script/zqcbench-seed-v1/placement/`, with a README that gives the commands,
  the layout, every job and the cleanup; beside them `digest.py` prints every
  figure this log cites, `check_placement.py` reads the placement off the raw
  CSVs with nothing of the stage script or the summariser, and `alignment.py`
  the recorded time by the output's alignment. After the gate the binary was
  kept beside its digest (`binary-a128-d3a102b50f6c`) and the build cache
  removed; the task takes 1.1 GB there, and no job of it is queued.

## What the rerun found

Author-level, one node type; 15 calls of the 12 anchor rows through two
engines, five processes at each thread count, eight rounds each. Nothing in
the rule or its 5% floor was changed after a result was seen.

### The placement

Read off the raw CSVs of the ten processes (`check_placement.py`, exit 0), and
the same from the stage script's own reading and the summariser's:

| | each of the five processes at 1 thread | at 4 threads |
|---|---|---|
| rows declaring `output_policy` | `one_buffer`, every one | `one_buffer`, every one |
| cells × rounds, each row carrying four addresses | 30 × 8 = 240 | 30 × 8 = 240 |
| distinct addresses over all those measurements, per cell | 1, in all 30 | 1, in all 30 |
| measurements of a round without an address | 0 | 0 |
| distinct buffers for the call's 15 outputs | 15 | 15 |

So 9,600 measurements of the gate (2 thread counts × 5 processes × 30 cells ×
8 rounds × 4 arms) each wrote into its call's buffer, and no two calls of a
process were given the same buffer. The address is another from process to
process, as every heap address is. At 1 thread the low 12 bits of a call's
address are the same in all five processes — its place in the heap is fixed,
and the heap's start differs; at 4 threads they are not, six of the calls
sitting at another offset in one process than in another. In the smoke (job
14492294: two processes of two rounds a thread count) the same, in its four
processes.

### The rule

**Under the declared rule, no cell departs**: at each thread count, 0 of the
30 cells in each of the five processes, and no process exited 1. The cells
nearest the rule are 0.2% from agreement against the floor of 5% at 1 thread
(`screened.left@k1` through tblis, `sigma.contract@call001` through the plan
engine) and 0.4% at 4 (`df.mo_vir_left@k0-1` through tblis). Each process
states the bound it measured, over its own 30 cells:

| process | 1 thread: seeded within … of recorded | its null at most | 4 threads: seeded within … of recorded | its null at most |
|---|---:|---:|---:|---:|
| 1 | 0.5% | 0.5% | 1.3% | 1.2% |
| 2 | 0.6% | 0.6% | 1.2% | 1.3% |
| 3 | 0.5% | 0.5% | 0.7% | 0.7% |
| 4 | 0.6% | 0.7% | 0.7% | 0.8% |
| 5 | 1.4% | 1.2% | 1.4% | 1.6% |

The first gate's bounds were 0.4, 1.0, 0.6, 0.6, 0.5% at 1 thread and 0.7,
2.1, **3.9**, 0.6, 1.2% at 4.

### How close the ratios are

Over the five processes, the greatest `|ratio − 1|` among the 30 cells, with
the first gate's beside them:

| | seeded / recorded, of the medians | in any one process | recorded again / recorded (the null), of the medians | in any one process | recorded a third time / recorded, of the medians | in any one process |
|---|---:|---:|---:|---:|---:|---:|
| 1 thread | 0.2% | 1.4% | 0.2% | 1.2% | 0.2% | 1.2% |
| 4 threads | 0.4% | 1.4% | 0.3% | 1.6% | 0.5% | 2.3% |
| first gate, 1 thread | 0.3% | 1.0% | 0.3% | 0.9% | 0.4% | 0.7% |
| first gate, 4 threads | 0.5% | **3.9%** | 0.5% | 1.4% | 1.1% | **4.2%** |

"Of the medians" is the median over the five processes. A process as a whole
sits on 1: the geometric mean of its 30 cells' seeded/recorded is 1.0002,
1.0004, 0.9996, 1.0003, 1.0005 at 1 thread and 0.9998, 0.9996, 1.0008,
1.0012, 0.9996 at 4; of its nulls 1.0003, 1.0004, 0.9996, 0.9995, 1.0005 and
1.0004, 0.9997, 1.0007, 1.0007, 1.0001. The widest readings of one process:

- `sigma.green@call001` through the plan engine at 4 threads read 0.9864 to
  1.0130 over the five processes, its null 0.9842 to 1.0119, its third 0.9767
  to 1.0030 — seeded and null moving together in each process (1.0130 with
  1.0119; 0.9864 with 0.9842). It is the scatter of a 108 µs call whose 40
  samples spread 12 to 26% within a process, as it was in the first gate.
- `df.mo_occ_left@k0-1` through tblis at 1 thread read 1.0144 in the fifth
  process, its null 1.0049 there, and 0.9977 to 1.0045 in the other four.
- `coulomb.metric@` through tblis at 4 threads, 470 float64 in 16.5 µs:
  0.9927 to 1.0033, its null 0.9898 to 1.0071.

### The cell that moved in the first gate

`sigma.green@call001` through tblis at 4 threads, with every arm of every
round at one address:

| process | recorded | seeded | seeded / recorded | null | third / recorded |
|---|---:|---:|---:|---:|---:|
| 1 | 50.005 µs | 49.875 µs | 0.9974 | 0.9996 | 0.9995 |
| 2 | 47.946 µs | 47.831 µs | 0.9976 | 0.9994 | 0.9996 |
| 3 | 50.251 µs | 50.090 µs | 0.9968 | 1.0008 | 1.0027 |
| 4 | 47.841 µs | 48.086 µs | 1.0051 | 1.0052 | 1.0043 |
| 5 | 50.276 µs | 50.396 µs | 1.0024 | 0.9974 | 0.9971 |

In the first gate the third process read 0.9613 here, with a null of 1.0015.
The cell now reads within 0.53% of 1 in every process, and where its seeded arm
moves its null moves with it. That reading does not recur.

### What the two addresses were

The recorded time of this cell is not one number: it is 47.9 µs in two of the
five processes above and 50.0 to 50.3 µs in three. Sorted by the output's
address modulo 32 bytes, the times of both runs fall into two classes:

| `sigma.green@call001` through tblis | output 32-byte aligned | output aligned to 16 bytes only |
|---|---|---|
| 1 thread, recorded | 101.4 to 102.4 µs (five processes, first gate) | 107.0 to 107.8 µs (five, rerun) |
| 4 threads, recorded | 47.84 to 47.95 µs (six, over both runs) | 49.88 to 50.28 µs (four, over both runs) |

The smoke's two processes, not counted above, read 106.8 and 108.6 µs at 1
thread and 49.9 and 50.4 µs at 4, at the 16-byte class.

The first gate's two addresses in its third 4-thread process are one of each:
`…0dfb0` is aligned to 16 bytes only, `…33380` to 32. The call is
3364 × 1 × 58 (m, n, k): its output is a column of 3,364 elements. The other
two calls of that output size, `exchange.matrix@k0` and `@k1` (58 × 58), show
nothing of it — 6.7 ms at either alignment — nor does any other cell where
one run holds both classes among its five processes: there every other cell
reads within 1% at either, usually one process against four. Between the two
runs one other cell differs by 4% from class to class, `df.mo_vo_right@k0-1`
through the plan engine at 4 threads; there the class changed with the
binary, and the two are not to be told apart by these runs (Against the
first gate, below).

So in the first gate the address decided the time, the arms of a round had two
addresses, and the ratio took the difference (4.3%). In the rerun each process
has one address for the cell, all four arms share it, and the ratios agree —
but the address is the allocator's: in the rerun the buffer is aligned to 16
bytes only in all five 1-thread processes and in three of the five at 4
threads. **The gate's question is answered within a process, where every arm
shares the placement; an absolute time of this cell is a time at an alignment,
and the gate does not yet say which.**

### From process to process, and within one

The time of a cell on the recorded operands moves, from process to process,
at most 2.00% at 1 thread (`df.mo_vo_right@k0-1`, tblis) and 4.87% at 4 —
`sigma.green@call001` through tblis, the two alignment classes above — and
0.77% and 0.64% at the median cell (first gate: 4.37%, 4.16%, 0.82%, 0.65%).
The first gate's 4.37% was the first process of `exchange.matrix@k0` through
tblis, 19.95 ms against 19.11 to 19.17 ms; in the rerun it reads 19.11 to
19.25 ms over the five processes, a spread of 0.7%, every arm of every
process with it.

Within one process the 40 samples of an arm scatter more than that. Over
the thirty cells, taking for each the process that scattered most — the
summariser's `real_within_spread` — (greatest − least)/median of the recorded
arm is 23.68% at the median cell at 1 thread and 14.58% at 4 (first gate:
9.99% and 16.10%), and far more where single samples are outliers, which is
why the statistic is the median of every sample. So measured, the largest
process against the five, in no cell is the process-to-process spread of the
recorded arm's time above its spread within a process (first gate: one cell,
at 1 thread). By the median process instead of the largest one cell is, at
1 thread — `df.mo_vo_right@k0-1` through tblis, 2.00% from process to
process against 1.15% within — and four were in the first gate.

### The engines and the operands

- **The engines** agreed on every output of every measurement: within 1e-10
  in 14 of the 15 calls compared, and for `coulomb.metric@` within the
  contraction's rounding allowance (1.5e-09) — as in the first gate, now with
  the second engine writing into the first's buffer. `seed-verify` at each
  thread count ran 37 calls through both engines — 84 engine arms — and none
  disagreed; the 29 calls not run are the rows above `--max-gib 2`, named and
  as large as 27.4 GiB.
- **The operands** were read at the same addresses in every round of every
  run, from one page-aligned block a call (0.87 to 29.9 MiB, 159 MiB over the
  fifteen), each arm's values checked against their source bit for bit before
  anything was timed. No element was subnormal. Zeros are present in both
  sets of ten calls, in nearly equal counts. Transparent huge pages backed
  none of the blocks; the kernel reported no node for their pages.

### The cells

`gate-{1,4}-summary.csv` as it stands: the median over the five processes and,
in parentheses, the least and the greatest of one process; `recorded` is the
median time on the recorded operands; `departs` counts the processes in which
the cell departs.

**1 thread, 5 processes**

| call | engine | recorded | seeded / recorded, over the processes | again / recorded, over the processes | third / recorded | departs |
|---|---|---:|---:|---:|---:|---:|
| `cd_ri_ao2mo_corpus/df.mo_occ_left@k0-1` | plan | 1.31 ms | 1.000 (0.994–1.002) | 0.998 (0.996–1.000) | 1.000 (0.998–1.002) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_occ_left@k0-1` | tblis | 2.84 ms | 1.001 (0.998–1.014) | 1.002 (0.998–1.005) | 1.000 (0.998–1.005) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vir_left@k0-1` | plan | 7.21 ms | 0.999 (0.999–1.000) | 1.000 (0.999–1.000) | 1.000 (0.999–1.000) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vir_left@k0-1` | tblis | 8.34 ms | 1.001 (0.999–1.005) | 1.000 (0.998–1.005) | 1.000 (0.997–1.006) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vo_right@k0-1` | plan | 998 µs | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.001) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vo_right@k0-1` | tblis | 2.61 ms | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vv_right@k0-1` | plan | 6.68 ms | 1.000 (1.000–1.002) | 1.000 (1.000–1.002) | 1.000 (1.000–1.002) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vv_right@k0-1` | tblis | 7.89 ms | 1.000 (1.000–1.001) | 1.000 (0.999–1.000) | 1.000 (1.000–1.000) | 0/5 |
| `complex_ri_ghf_gks_corpus/coulomb.metric@` | plan | 79 µs | 0.999 (0.999–1.000) | 1.000 (0.999–1.000) | 0.999 (0.999–1.000) | 0/5 |
| `complex_ri_ghf_gks_corpus/coulomb.metric@` | tblis | 35 µs | 1.001 (0.999–1.001) | 1.000 (0.999–1.002) | 1.000 (0.998–1.000) | 0/5 |
| `pbc_r_ri_bse_corpus/bse.screened@k0-1` | plan | 2.20 ms | 1.000 (0.999–1.001) | 1.000 (0.999–1.000) | 1.000 (0.999–1.000) | 0/5 |
| `pbc_r_ri_bse_corpus/bse.screened@k0-1` | tblis | 3.24 ms | 0.999 (0.996–1.004) | 1.000 (0.998–1.003) | 0.999 (0.998–1.002) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call001` | plan | 31.74 ms | 1.000 (0.999–1.000) | 1.000 (0.999–1.000) | 1.000 (0.999–1.000) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call001` | tblis | 34.68 ms | 1.000 (0.999–1.000) | 1.000 (0.999–1.002) | 1.001 (0.999–1.001) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call002` | plan | 31.73 ms | 1.000 (0.998–1.002) | 1.000 (0.998–1.002) | 1.000 (0.997–1.000) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call002` | tblis | 34.66 ms | 1.000 (0.999–1.000) | 1.000 (0.999–1.000) | 1.000 (0.999–1.001) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k0` | plan | 904 µs | 1.001 (1.000–1.005) | 1.000 (0.994–1.005) | 1.002 (1.000–1.005) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k0` | tblis | 1.01 ms | 1.000 (0.995–1.008) | 1.001 (0.994–1.012) | 1.000 (0.997–1.012) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k1` | plan | 907 µs | 1.000 (0.997–1.001) | 0.999 (0.993–1.004) | 1.000 (0.995–1.005) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k1` | tblis | 1.01 ms | 1.002 (1.000–1.006) | 1.002 (0.999–1.005) | 1.002 (1.000–1.006) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/energy.coulomb@` | plan | 935 µs | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (0.999–1.000) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/energy.coulomb@` | tblis | 678 µs | 1.000 (0.999–1.001) | 1.000 (0.999–1.001) | 1.000 (0.999–1.002) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k0` | plan | 13.97 ms | 1.000 (0.999–1.000) | 1.000 (1.000–1.000) | 1.000 (0.999–1.000) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k0` | tblis | 19.18 ms | 1.000 (1.000–1.000) | 1.000 (0.999–1.000) | 1.000 (1.000–1.000) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k1` | plan | 13.97 ms | 1.000 (1.000–1.000) | 1.000 (0.999–1.000) | 1.000 (0.999–1.000) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k1` | tblis | 19.19 ms | 1.001 (1.000–1.001) | 1.000 (1.000–1.001) | 1.000 (1.000–1.001) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.contract@call001` | plan | 7.39 ms | 0.998 (0.997–0.999) | 0.998 (0.996–0.999) | 1.000 (0.997–1.001) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.contract@call001` | tblis | 10.42 ms | 1.001 (0.998–1.002) | 1.000 (0.997–1.003) | 1.001 (0.998–1.008) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.green@call001` | plan | 362 µs | 1.001 (1.001–1.001) | 1.001 (1.000–1.001) | 1.000 (1.000–1.001) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.green@call001` | tblis | 108 µs | 1.000 (0.999–1.001) | 1.000 (0.999–1.000) | 1.000 (1.000–1.000) | 0/5 |

**4 threads, 5 processes**

| call | engine | recorded | seeded / recorded, over the processes | again / recorded, over the processes | third / recorded | departs |
|---|---|---:|---:|---:|---:|---:|
| `cd_ri_ao2mo_corpus/df.mo_occ_left@k0-1` | plan | 363 µs | 1.001 (1.000–1.004) | 1.000 (0.995–1.004) | 1.002 (1.000–1.003) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_occ_left@k0-1` | tblis | 809 µs | 0.999 (0.995–1.004) | 0.999 (0.997–1.008) | 0.999 (0.996–1.006) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vir_left@k0-1` | plan | 1.84 ms | 1.000 (1.000–1.001) | 1.000 (0.999–1.002) | 1.000 (1.000–1.000) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vir_left@k0-1` | tblis | 2.32 ms | 1.004 (0.999–1.005) | 1.000 (0.994–1.002) | 0.999 (0.996–1.002) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vo_right@k0-1` | plan | 270 µs | 1.000 (0.997–1.005) | 0.999 (0.996–1.003) | 0.999 (0.991–1.005) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vo_right@k0-1` | tblis | 714 µs | 1.002 (1.001–1.003) | 1.002 (1.000–1.004) | 1.001 (1.000–1.002) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vv_right@k0-1` | plan | 2.17 ms | 1.000 (0.996–1.001) | 1.000 (1.000–1.001) | 1.000 (0.999–1.002) | 0/5 |
| `cd_ri_ao2mo_corpus/df.mo_vv_right@k0-1` | tblis | 2.05 ms | 0.999 (0.998–1.001) | 1.000 (0.999–1.001) | 0.999 (0.998–1.002) | 0/5 |
| `complex_ri_ghf_gks_corpus/coulomb.metric@` | plan | 81 µs | 1.000 (0.999–1.001) | 1.000 (0.999–1.001) | 1.001 (0.999–1.001) | 0/5 |
| `complex_ri_ghf_gks_corpus/coulomb.metric@` | tblis | 17 µs | 0.998 (0.993–1.003) | 1.002 (0.990–1.007) | 0.995 (0.989–1.005) | 0/5 |
| `pbc_r_ri_bse_corpus/bse.screened@k0-1` | plan | 568 µs | 0.998 (0.995–1.007) | 1.001 (0.994–1.005) | 0.999 (0.993–1.005) | 0/5 |
| `pbc_r_ri_bse_corpus/bse.screened@k0-1` | tblis | 839 µs | 1.001 (0.999–1.007) | 1.000 (0.998–1.001) | 0.999 (0.998–1.001) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call001` | plan | 9.09 ms | 1.001 (0.999–1.002) | 1.002 (1.000–1.005) | 1.000 (0.999–1.003) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call001` | tblis | 9.92 ms | 1.001 (1.000–1.001) | 1.001 (1.000–1.001) | 1.000 (0.999–1.001) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call002` | plan | 9.06 ms | 1.000 (1.000–1.002) | 1.000 (0.999–1.004) | 1.001 (0.999–1.001) | 0/5 |
| `pbc_r_ri_bse_corpus/response.static@call002` | tblis | 9.98 ms | 1.000 (0.999–1.001) | 1.000 (0.999–1.001) | 1.000 (0.999–1.001) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k0` | plan | 263 µs | 1.001 (0.993–1.002) | 0.998 (0.991–1.004) | 0.999 (0.992–1.004) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k0` | tblis | 307 µs | 1.000 (0.996–1.001) | 0.998 (0.995–1.006) | 0.998 (0.993–1.003) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k1` | plan | 264 µs | 1.001 (0.994–1.006) | 1.003 (1.000–1.006) | 1.002 (0.996–1.007) | 0/5 |
| `pbc_r_ri_bse_corpus/screened.left@k1` | tblis | 307 µs | 1.001 (0.997–1.003) | 1.003 (1.001–1.005) | 0.999 (0.994–1.002) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/energy.coulomb@` | plan | 934 µs | 1.000 (1.000–1.002) | 1.000 (1.000–1.002) | 1.000 (1.000–1.002) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/energy.coulomb@` | tblis | 641 µs | 1.000 (0.999–1.003) | 1.001 (0.999–1.002) | 1.000 (0.998–1.003) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k0` | plan | 4.74 ms | 1.001 (0.998–1.001) | 1.000 (0.998–1.002) | 1.000 (0.999–1.002) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k0` | tblis | 6.73 ms | 1.000 (1.000–1.001) | 0.999 (0.999–1.000) | 1.000 (0.999–1.002) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k1` | plan | 4.74 ms | 1.000 (1.000–1.001) | 1.000 (0.998–1.001) | 1.000 (1.000–1.002) | 0/5 |
| `pbc_r_ri_gdf_hf_corpus/exchange.matrix@k1` | tblis | 6.73 ms | 1.000 (1.000–1.002) | 1.001 (1.000–1.001) | 1.000 (1.000–1.001) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.contract@call001` | plan | 1.95 ms | 1.000 (0.999–1.003) | 0.998 (0.997–1.002) | 0.999 (0.998–1.002) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.contract@call001` | tblis | 4.09 ms | 1.000 (0.998–1.003) | 1.003 (1.001–1.008) | 1.005 (1.000–1.007) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.green@call001` | plan | 108 µs | 1.001 (0.986–1.013) | 0.999 (0.984–1.012) | 0.998 (0.977–1.003) | 0/5 |
| `pbc_r_ri_gw_corpus/sigma.green@call001` | tblis | 50 µs | 0.998 (0.997–1.005) | 1.000 (0.997–1.005) | 1.000 (0.997–1.004) | 0/5 |

### Against the first gate

- **Placement.** The 1-element output went from 27 to 31 addresses a process
  to 1; the 470-element output from 8 to 13 to 1; the three 3,364-element
  outputs from one block shared in turn — two, by arm slot, in one process —
  to a buffer each; the ten others from three shared blocks at 1 thread and
  four at 4 to a buffer each. A process went from 40 to 50 buffers for 15
  calls to 15.
- **The ratios** tightened where the address had spoken and nowhere else
  beyond the scatter: of the medians, seeded within 0.3% and 0.5% of 1 in the
  first gate and within 0.2% and 0.4% in the rerun, the nulls within 0.3% and
  0.5%, then 0.2% and 0.3%; in any one process the seeded reading from 3.9%
  to 1.4%, the null from 1.4% to 1.6%, the third from 4.2% to 2.3%. No cell
  departed in either run.
- **The recorded time** of a cell is not the same in the two runs, though: of
  the 30 cells it moved by more than 1% between the medians in six at 1
  thread and four at 4, in every process alike. Through tblis one, the
  alignment above (`sigma.green@call001`, +5.6% and +4.3%). Through the plan
  engine, `energy.coulomb@` −5.4% at 1 thread (988 to 935 µs) and −5.1% at 4
  (983 to 934 µs), `df.mo_vo_right@k0-1` +4.1% (959 to 998 µs) and +4.3% (259
  to 270 µs), `sigma.contract@call001` +1.1% and +1.3%, and at 1 thread
  `df.mo_vv_right@k0-1` +1.2% and `df.mo_occ_left@k0-1` +1.3%. The output's
  alignment to 32 bytes does not explain them. Two moved at the same class in
  both runs (`df.mo_vo_right@k0-1` at 1 thread and `df.mo_occ_left@k0-1`,
  32-byte aligned in both); two moved the same way under opposite changes of
  class (`df.mo_vv_right@k0-1`: aligned to 16 bytes only in the first gate
  and 32-byte aligned in the rerun at 1 thread, the other way at 4;
  `sigma.contract@call001` the same); within one run no cell of the plan
  engine reads above 1% differently at the two classes; and `energy.coulomb@`
  in the new binary reads 931.8 to 935.9 µs at 4 threads at both. What the
  two runs do not separate is `df.mo_vo_right@k0-1` at 4 threads: there its
  output was aligned to 16 bytes only in the first gate and 32-byte aligned
  in the smoke and the rerun, and its +4.3% is the size of the 1-thread move,
  which was made at a class that did not change. The kernels' source is not
  among the seven files the placement commit changes, and in every one of
  these cells the seeded/recorded median stayed within 0.25% of 1 in both
  runs. What moved the plan engine's time — the binary's layout, or the heap
  it finds with fifteen output buffers alive instead of none — is not
  established here, and nothing here needs it to be: the gate compares arms
  within a process.

## The generator

`seed-gen` on `periodic:p_iu@k0`, after the gate at each thread count, timed
outside every contraction's timed region: one complex128 tensor of extents
[27, 168, 4, 58] — 1 052 352 elements, 16 837 632 bytes — and the sha256 of
its stored order `7cd7f371…` at both thread counts, as in the first gate.

| threads | seconds | elements / s | MiB / s | peak RSS (VmHWM) |
|---|---:|---:|---:|---|
| 1 | 0.157 | 6.70 M | 102.2 | 24.5 MiB (7.3 before) |
| 4 | 0.100 | 10.56 M | 161.1 | 24.6 MiB (7.6 before) |

## Checks run

- **On the node, in both jobs** (`cpu3-7`, AMD EPYC 7763; rustc 1.100.0; the
  cluster's TBLIS prefix of v2.0-beta2 for `zen3`): the build stage in full —
  `cargo build --release --offline --locked`, 145 harness tests (the gate
  binary's 49 among them, the census test passing with this library), 397
  kernel tests (1 ignored), the route-level check (20 captured calls through
  both engines, at worst 5.88e-16 from the route), the Python tests of the
  seed sync, the gate summary, `idle_cpus` and the TBLIS decision, and the
  sync check of the seed package against its pins and the corpus checkout.
  Then `seed-accept` at each thread count (exit 0) and `seed-verify --rows
  all` at the default `--max-gib 2` at each (37 calls, 84 engine arms, none
  disagreed): the gate's output is no engine's to keep, and no engine output
  regressed.
- **On the workstation, through its Slurm** (rustc 1.99.0), on the tree that
  became the commit: `cargo fmt --all -- --check`, `cargo clippy -p
  tcontract-bench --all-targets --features tblis -- -D warnings`, the same
  with `blas,tblis`, `cargo doc --no-deps` with warnings refused, the
  summariser's 11 tests, and the package's tests with TBLIS — 49 of 49 in the
  gate binary with the device library's FTZ and DAZ cleared after its load,
  48 of 49 without (the census test; above). The tests of the gate as it was
  at `80a9706f`, with these tests adapted to it, fail on the one-element
  output (above).
- **Not rerun for this record**, because the change touches no dispatch or
  kernel path: the ISA-specific gates, for the reason given in the tier-1 log;
  the correctness of the 63 tier-1 rows through both engines stands as
  recorded there, and `seed-verify` was run again here as the smoke of it.
- **The scripts**, on the login node before a job was submitted: `prepare.sh`
  (the bundle's digest, the commit's worktree, the offline resolution of the
  lock file, the anchor bundle's and the vectors' digests, the Python tests,
  the sync check, the control register); and the stage script's reading of
  placement was tried against the first gate's record before it was used: it
  fails on each of the ten processes of job 14477915, whose CSVs declare no
  policy and in four of whose cells — ten, in one process — the output moved.

## The attempts that are not results

- **The smoke, job 14492294** (`cpu3-7`, 2026-12-12T13:21:32Z to 14:28:34Z, 1 h
  07 min 02 s; the same request with `--time=02:00:00`): the build (237 s),
  the tests, and the whole measured path with the gate at two processes of
  two rounds a thread count — every run made (`OK`, 83 digests), each of the
  four processes writing every cell's output at one address. Its gate
  processes took 569, 569, 557 and 556 s, as the first gate's smoke's had; its
  ratios are two processes of two rounds and are not read as a verdict.
- **On the workstation**, through its Slurm, while the change was being
  made: jobs 753 to 756 and 758, the checks as the code and the tests were
  still being written (compile errors, then test failures found and fixed);
  job 753 was cancelled because its script wrote six step logs into the
  repository's `benchmarks/` — they were moved to the task's area and the
  script fixed, and `git status` showed nothing of them; job 757, the
  diagnosis of the census test, whose "old tree" steps had run the new tree's
  binary, cargo's fingerprints being the same for two copies of one workspace
  that share a build directory — the old tree has had a directory of its own
  since; jobs 759 and 760, the adapted tests not compiling against the old
  tree. Jobs 761 and 762 are the ones cited above.
- **The first gate**, job 14477915, stands as it is: the record of the gate
  as it was, and what this rerun is compared with.

## What this says, and what it does not

**Conditional verdict.** With the output written at one address in every arm
— on this one EPYC 7763 node, held alone, with turbo on and no fixed
frequency, through this binary and this TBLIS build, at 1 and at 4 threads —
no seeded-versus-real departure remains among the fifteen anchor calls under
the unchanged rule: 0 of 30 cells in each of five processes at each thread
count, the greatest `|seeded/real − 1|` of the medians 0.2% and 0.4%, as fine
as five processes resolve (a cell's time moving 0.77% and 0.64% from process
to process at the median). The change resolved no departure on values, for
under the rule there was none before either; what it resolved is the one
reading that was the output's address speaking, and the possibility of
another: no arm of a round can differ from its fellows in placement now, and
a round in which one did would not be made. That is a bound measured under
tested conditions, not a claim that a call's time never depends on its
values: here is one call whose time follows its output's alignment from
process to process, within one run.

**Not covered.** The fifteen anchor calls at their reference extents, one
binary of one commit, one node type, TBLIS v2.0-beta2 for `zen3`, 1 and 4
threads, eight rounds in each of five processes, with turbo on: nothing here
says anything of the other 51 tier-1 rows, which are not timing-gated, nor of
other extents, other thread counts, other machines or a fixed frequency, nor
of anything away from the reference extents, which is unverified. Nothing in
the rule, the floor, the protocol or the harness was changed after these
results were seen, and nothing here is a campaign result.

## What is left

- **The output's alignment is not the gate's to choose yet.** With one buffer
  every arm of a process shares it, which is what the gate's question needs.
  But the time of one TBLIS call follows it by 4 to 6%, and which alignment a
  process gets is the allocator's. Whether the gate should hold the output's
  alignment as it holds the operands' page boundaries is not decided here:
  an application's output sits where its own allocator puts it, so no one
  alignment is the application's. The alignment reading itself is an
  observation over the processes of two runs and a smoke, not a controlled
  experiment: the same call at one address shifted by 16 bytes has not been
  run. *(2026-12-14: it has been run —
  `2026-12-14-zqcbench-seed-alignment.md`, whose first half answers this
  item and leaves the decision to the review, the gate as it is.)*
- **Why the plan engine's time moved between the two binaries** on
  `energy.coulomb@` and `df.mo_vo_right@k0-1` is not known (above); on the
  second, at 4 threads, the output's alignment changed with the binary, and
  the move there is not told from an alignment effect by these runs — the
  1-thread move, at an alignment that did not change, is what is. *(2026-12-14:
  the same log's second half reproduces both moves in one job and finds them
  to be where the engine's code lies in the binary — the plan, the inputs
  and the instructions being the same — not the output: four builds of one
  source 16 bytes of code apart read 11.3% apart on the one and 4.0% on the
  other.)*
- **What the verdict does not cover**: as the paragraph before.
- **Against a recorded output, only the anchors**: 15 calls of 12 rows are
  compared with what the application recorded; every other row that runs is
  checked across the two engines only.
- **Away from the reference extents, unverified**; `--l2` is refused for a
  realized row.
- **Tier 2**: 7 rows, named and not run, never generated, allocated or
  shrunk.
- **The editing host's TBLIS build** sets FTZ and DAZ at load; its checks are
  to be run with the bits cleared after the load, as here, until the prefix
  is rebuilt — and a census that finds no subnormal on a host is to be read
  as the host's doing first.
- **Before an official record**: the campaign wiring in
  `tcontract-benchmark` (the revision pin, the suite declaration, the pages);
  the TBLIS prefix's `config` read and not mixed with another's; a host whose
  frequency is fixed, or whose condition is recorded as it is here; and CI
  linting the `tblis`-gated code where a prefix exists.
- **License**: the corpus repository states none.
- **Target 2.2 and the whole revised ZQCBench suite are not complete.**
