# ZQCBench output alignment and binary shift: the protocol and its readers

`PROTOCOL.md` here is the rule book of the experiment on where the output of a
`zqcbench` call is written and on why two builds of the gate time a call
differently: the questions, what is held still, the verdicts and their floors,
declared before any record was made. The six readers in `benchmarks/scripts/`
named below apply it to records and hold no rule of their own: a change to a
reader does not change a verdict, and a change to a rule is a change to
`PROTOCOL.md`, made and dated there.

The records, the jobs that made them and the node they ran on are not here
(section [What is not here](#what-is-not-here)).

## What is here

| Reader, in `benchmarks/scripts/` | Applies | Reads |
|---|---|---|
| `zqcbench_align_summary.py alignment` | PROTOCOL.md §3 (Milestone 1) | the seed-align CSVs |
| `zqcbench_align_summary.py modes` | PROTOCOL.md §4(C) | the seed-align CSVs of the output modes |
| `zqcbench_shift_summary.py` | PROTOCOL.md §4(A), §4(G) | seed-gate CSVs made by more than one binary |
| `zqcbench_plans_compare.py` | PROTOCOL.md §4(D) | the planner's report of each call, from three builds |
| `zqcbench_symbols.py` | PROTOCOL.md §4, §8 | the binaries, through `nm` |
| `zqcbench_disasm_compare.py` | PROTOCOL.md §4, §9 | the binaries, through `objdump` |
| `zqcbench_check_placement.py` | the placement of a seed-gate run ([worklog](../../../docs/worklogs/2026-12-13-zqcbench-seed-placement.md)) | a run directory's `gate-{1,4}-r*.csv` |

`PROTOCOL.md` names its readers as the task directory had them:
`align_summary.py`, `shift_summary.py`, `symbols.py` and `disasm_compare.py`
are `zqcbench_align_summary.py`, `zqcbench_shift_summary.py`,
`zqcbench_symbols.py` and `zqcbench_disasm_compare.py` here, and their tests
`test_*.py` are `test_zqcbench_*.py`. `plans_compare.py` and
`check_placement.py` are carried under the same names with the same prefix.
The protocol's text is unchanged (sha256
`8ea28a3d6c9b5316ece398d475412a136f13d26b5768a6692a3ed24524596929`).

Each reader has a test beside it, `benchmarks/scripts/test_zqcbench_<name>.py`,
on records written for the purpose into a temporary directory; none needs a
record from the cluster, a built binary, or `nm` or `objdump` to run.

## Commands

Run from the repository's root. Every reader is standard-library Python and
takes its inputs as arguments; nothing is read from a fixed path. A file a
reader writes (`--out`) belongs outside the checkout.

```
python3 benchmarks/scripts/zqcbench_align_summary.py alignment [--gate-glob PATTERN] [--out CSV] CSV...
python3 benchmarks/scripts/zqcbench_align_summary.py modes       [--gate-glob PATTERN] [--out CSV] CSV...
python3 benchmarks/scripts/zqcbench_shift_summary.py [--out CSV] [--first CALL:ENGINE,...] CSV...
python3 benchmarks/scripts/zqcbench_check_placement.py RUN_DIRECTORY [--as-it-is]
python3 benchmarks/scripts/zqcbench_plans_compare.py --calls CALL,... --exp FILE --old FILE --new FILE --out FILE
python3 benchmarks/scripts/zqcbench_symbols.py --out OUT.txt [--nm-dir DIR] [--grep REGEX ...] NAME:BIN [NAME:BIN ...]
python3 benchmarks/scripts/zqcbench_disasm_compare.py --out OUT.txt [--grep REGEX ...] [--list N] [--without-module-number] NAME:BIN [NAME:BIN ...]
```

| Reader | Required | Optional |
|---|---|---|
| `alignment`, `modes` | the seed-align CSVs, a process each | `--gate-glob PATTERN`: the recorded gate's CSVs, for the digest of the operands (without it the processes' digests are compared among themselves); `--out CSV`: a row a cell |
| `zqcbench_shift_summary.py` | the seed-gate CSVs | `--out CSV`: a row a cell read; `--first`: the cells read first, `CALL:ENGINE,...` (the default is the protocol's two) |
| `zqcbench_check_placement.py` | the run directory | `--as-it-is`: a run of the first gate, whose output was allocated afresh: report, and exit 0 |
| `zqcbench_plans_compare.py` | `--calls`, `--exp`, `--old`, `--new`, `--out` | — (beside `--out`, `OUT.whole.txt` is written: the reports that differ) |
| `zqcbench_symbols.py` | `--out`; the builds, as `NAME:BIN` | `--nm-dir DIR`: the `nm` listings are kept there as `nm-NAME.txt.gz` and read again before `nm` is run; `--grep REGEX`, more than once |
| `zqcbench_disasm_compare.py` | `--out`; the builds, as `NAME:BIN` | `--grep REGEX`, more than once; `--list N`, how many names a class lists; `--without-module-number` (PROTOCOL.md §9) |

`nm` and `objdump` of binutils must be on `PATH` for the last two readers
(`symbols.py` only where a listing is not already in `--nm-dir`). Each
reader's docstring says what it prints.

## Records

**A seed-align CSV** (`zqcbench_align_summary.py`) is one process of
`zqcbench seed-align`: a row a round, an arm, a position and an engine, with
the command's columns. The paths are taken as given; a file is refused without
an `experiment` column. What is read: `call`, `dtype`, `threads`, `process`,
`round` (a `settle` row is not counted), `arm`, `engine`, `offset_bytes`,
`samples` (space-separated), `rounds`, `output_mode`, `held_buffers`,
`arena_at`, `output_at` with `output_mod16`, `output_mod32`, `output_mod64`,
`buffer_a`, `buffer_b`, `real_sha256`, `mismatch`, `agreement` and
`allowance_used`. A process that fails a validity gate of PROTOCOL.md §3 is
excluded and listed; it is not an error of the reading. A `--gate-glob` CSV is
any seed-gate CSV: `call`, `dtype` and `real_sha256` are read of it.

**A seed-gate CSV** (`zqcbench_shift_summary.py`) is one process of
`zqcbench seed-gate`, named `GROUP-THREADS-RUN-BINARY.csv`: the group is read
off the name and the records of one group are read together; `RUN` is a cycle
(`k2`), a process (`p1`) or a round (`r5`); the thread count is the name's,
not the column's.
Columns read: `call`, `engine`, `round`, `real_s` (the `round = all` rows),
`real_again_over_real`, `mismatch`, `real_sha256`, `buffer_a`, `buffer_b`,
`tcontract_rs_commit`, and `output_real`, `output_seeded`, `output_real_again`,
`output_real_third` with `output_policy` where the CSV has them (the first
gate's binary has none: said so, and its afresh addresses reported, not
required).

**A run directory** (`zqcbench_check_placement.py`) holds the raw
`gate-1-r*.csv` and `gate-4-r*.csv` of one gate run and nothing else is read
of it. Columns read: `call`, `engine`, `round`, `rounds`, the four
`output_*` addresses, and `output_policy` and `output_elements` where the CSV
has them. A call's output has one address in a process, every measurement
saying so, or the process says what it found.

**The planner's reports** (`zqcbench_plans_compare.py`): `--exp` is the
`*.plans.txt` beside an experiment's CSV (a header, then `call`, `plan_id`,
`plan_report` in tabs, a call a line); `--old` and `--new` are the standard
error of a probe built on each commit, which prints
`ZQCPLAN<TAB>call<TAB>dtype<TAB>report` wherever the runner builds a plan.
Other lines of that output are passed over.

**Binaries** (`zqcbench_symbols.py`, `zqcbench_disasm_compare.py`): any file
`nm -C -n -S --defined-only` or `objdump -d -C` lists; a build is given as
`NAME:BIN`, and what is compared is the listing, never run.

## Exit status

Every reader prints what it finds and exits 0; a finding is not an error. An
error is one line on standard error, beginning with the reader's name.

| Reader | 0 | 1 | 2 |
|---|---|---|---|
| `zqcbench_align_summary.py` | the records were read, whatever they say | a record is not a seed-align CSV, cannot be read, or a column is missing or malformed | usage |
| `zqcbench_shift_summary.py` | the records were read, whatever they say (`NOT AS THE PROTOCOL NEEDS`, `THE OUTPUT MOVED` are findings) | a record is not named as the records are, is not a seed-gate CSV, cannot be read, or a column is missing or malformed | usage |
| `zqcbench_check_placement.py` | one address a call in every process read, every measurement saying so, under `one_buffer`; with `--as-it-is`, whatever the rows say | otherwise; or the directory holds no gate CSV; or a CSV cannot be read | usage |
| `zqcbench_plans_compare.py` | the reports were compared, whatever they say | a call asked for has no report from every build (`NOT READ` on standard error), or an input cannot be read | usage |
| `zqcbench_symbols.py` | written, whatever it says | a binary is not there, `nm` fails, or a listing cannot be read | usage |
| `zqcbench_disasm_compare.py` | written, whatever it says | a binary is not there, `objdump` fails, or a listing cannot be read | usage |

## What is not here

- **The protocol's definitions are in `PROTOCOL.md`; this page does not
  restate them.** A reader applies them. The production gate's own acceptance
  rule is the gate's (`benchmarks/benchmarks/zqcbench/README.md`), not this
  experiment's.
- **The HPC orchestration is not here**: the job and stage scripts, the
  patches that built the experiment's binaries from the experiment commit, the
  node probes and the account and path settings of one cluster. They belong to
  the task directory that ran the experiment and are described in its worklog;
  they are not needed to read a record and are not portable.
- **No record, log, digest or output is in git.** A reading is reproduced by
  running a reader on the records of a rerun, with `--out` outside the
  checkout.

## Provenance

- Experiment commit `730a121beffb86dafeaa34406ab8f9f7dd1a3eb2` (the
  `seed-align` command and the runner's output view), branch `zqcbench-seed-v1`.
- The experiment and its findings: [docs/worklogs/2026-12-14-zqcbench-seed-alignment.md](../../../docs/worklogs/2026-12-14-zqcbench-seed-alignment.md).
  The placement the checker reads:
  [docs/worklogs/2026-12-13-zqcbench-seed-placement.md](../../../docs/worklogs/2026-12-13-zqcbench-seed-placement.md).
- The readers are those of the task directory's `alignment/` and `placement/`.
  What they read of a record and how they read it is as it was; they differ
  only in what a command in this repository needs: a `main(argv)` that returns
  the exit status above, an error as one line on standard error instead of a
  traceback, and the names in their docstrings. `check_placement.py` takes its
  arguments through `argparse` and refuses a directory with nothing to read.
