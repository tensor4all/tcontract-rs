# ZQCBench: the 70-row seed-manifest corpus

`zqcbench` has one active corpus and one normal command path. The corpus is the
70-row ZQCBench seed manifest: 63 tier-1 rows at reference extents and 7 tier-2
rows declared with their original extents but not run. The old 105 fixed families
are retired, not maintained as a compatibility suite. Historical campaign results
remain immutable evidence only.

The ordinary commands are:

- `zqcbench verify` — list every manifest row, run selected calls through the
  engines and compare their outputs, including recorded outputs and conjugate
  views. It writes the standard timing-v2 census CSV (`--csv` or `--census-csv`)
  with `ok` and `skipped` cells for the requested dtype grid, and prints the
  clean-verification line expected by the campaign recorder.
- `zqcbench run` — time one canonical call per selected row through the same
  engines and write the standard timing-v2 timing CSV. Generation and bundle
  loading are outside the timed region.

There is no second normal `seed-run` or `seed-verify` command and no legacy timing
backend. `seed-accept`, `seed-gate`, `seed-gen` and `seed-align` are separate
experimental tools, not alternatives to standard verification or timing.

## Manifest and data

`seed/zqcbench_seed_manifest.json` defines each row's equation, index domains,
extents, dtype, scope provenance, recording status, aliases and conjugate views.
The vendored file is pin-checked and refreshed mechanically by
`benchmarks/scripts/zqcbench_seed_sync.py`; do not edit it by hand.

Rows use one of two data sources:

- **Recorded anchors.** An anchor-eligible row whose recorded call fits the 64 MiB
  bundle rule loads the application-recorded operands from `--anchor-bundle DIR`
  or `ZQCBENCH_ANCHOR_BUNDLE`. Files are checked for size and SHA-256 before use.
  Thirteen rows are eligible and twelve have every operand recorded. An eligible
  anchor without a bundle is not silently regenerated.
- **Seeded tensors.** Every other row is generated at the manifest's reference
  extents by `tcontract_bench::seed` (`benchmarks/src/seed/`). A row of declared
  scope is labelled `declared`; it is not described as measured at those extents.

Both paths construct the same `Sized` problem and use the same engine runner, so
`plan` and `tblis` see identical labels, extents and strides. Same-tensor aliases
reuse one array, conjugate views preserve the declared operation, and output
comparison uses the recorded output where available and cross-engine comparison
otherwise. Cancellation cases may use the contraction's documented rounding
allowance rather than a plain relative-error threshold.

Tier 2 is never shrunk, allocated or renamed to fit a host. Those seven rows are
reported as not run. A row whose tensors do not realize its equation is also
reported explicitly rather than generated with different extents.

The twelve periodic CCSD and CCSD(T) rows are **realized** rows: one call reads
blocks of parent tensors at the k-points named by the manifest realization
(Rule 2A), with conjugate views where declared. `--call name=k,…` chooses those
metadata k-points; an unspecified name is the Gamma point. One engine call at the
reference extents is the timed or verified unit; the application's outer k-point
loops and conserving tuples are not enumerated as separate cells. Realized rows are
never anchors, so their outputs are cross-engine comparisons.

The scope label `measured_reference` means every operand tensor was measured at
the reference extents; `declared` means the table was carried from other extents,
a related tensor or a side file. Both are generated, but a declared row's operands
are a declared model, not a measurement at those extents. Output comparison uses
relative Frobenius tolerance `1e-10`; strongly cancelling contractions may instead
hold to the documented elementwise rounding allowance, and the report says which
rule held.

## Standard options

| Option | Meaning |
|---|---|
| `--family corpus/case,…` | Select exact manifest rows. Standard `run` and `verify` default to every row in the selected tiers (tier 1 by default). |
| `--case SUBSTR` | Select manifest rows whose name contains `SUBSTR`. |
| `--rows plan,tblis` | Standard commands: engines to run, in rotation order (also accepted as `--engines`). Experimental `seed-*` commands use `--rows` for manifest rows. |
| `--dtype c64,f64` | Standard commands: declared dtype grid; the other-dtype cell of an intrinsic row is `skipped`. `seed-gen` takes a single `c64` or `f64`. |
| `--tiers 1`, `2` or `1,2` | Tiers to execute (default 1). |
| `--max-gib N` | Do not run a call whose A+B+C at reference extents exceeds N GiB (default 48 for standard commands; experimental default 2). |
| `--anchor-bundle DIR` | Verified recorded operands for anchor rows. |
| `--base-seed N` | Override the manifest's default base seed. |
| `--seeded` | Use generated operands even for anchor rows. |
| `--call name=k,…` | Metadata for a realized periodic call; unspecified names use the Gamma point. |
| `--l2 FACTOR` | Scale each label's extent and store B with reversed axes. Timing there is `unverified`. |
| `--threads N` | Host/provider thread budget. |
| `--reps N` | Timed repetitions per measurement (default 5). |
| `--prime-ms N` | Untimed time-based priming per arm (default 1500 ms). |
| `--statistic best\|median` | Statistic of timed samples (default best; timing-v2 recorder passes `median`). |
| `--csv PATH` | Standard timing-v2 timing CSV for `run`, or census CSV for `verify`. |
| `--census-csv PATH` | Declared-cell census CSV for `run` or `verify`. |
| `--n 1`, `--batch 1` | Timing-v2 identity sentinels, not extents. |
| `--regime LABEL` | Evidence regime (default `zqcbench`). |

`--size` is refused: the manifest supplies extents. Ordinary rows choose `c64` or
`f64` from their own tensors. A row whose operands are all float64 tensors of an
exactly-real scope runs end to end in `f64`.

## Experimental tools

- `seed-accept` checks all 13 golden tensors byte for byte, manifest counts and
  digests, and the 37 anchor-bundle files.
- `seed-gate` compares recorded and seeded anchor timings with a real-versus-real
  null, using one output buffer per call. It is not the campaign's normal timing
  command.
- `seed-gen` reports one generated tensor's digest, throughput and peak RSS.
- `seed-align` measures chosen output offsets within one page-aligned block to
  study placement effects. It is an experiment, not a gate condition.

The output policy and alignment metadata are reporting evidence, not benchmark
knobs. The placement gate's conditional result covers 15 anchor calls on one EPYC
7763 node with turbo enabled and no fixed frequency. It does not establish value
independence at other extents, on other hosts, or for the other 51 tier-1 rows.

## Provenance and remaining work

The seed implementation is a port of `corpus/seed_generator/` at corpus commit
`576d0783…` (MIT, copyright 2026 Ning-Yuan Chen); see `docs/provenance.md` for
its license and translation map.
Historical notes and measurements are in `docs/worklogs/`.

The campaign's only active declaration is `benchmarks/suites-v2/zqcbench.yaml`.
It is generated from the standard `verify` registry and timing-v2 census CSV and
declares 63 measured rows, 7 non-running tier-2 rows, two dtypes, two engines, two
thread budgets and 504 cells. The campaign pin moves only after the standard
`run`, standard `verify` and standard recorder all work directly with that
declaration.

The timing-gate result remains conditional on its recorded binary. L2 shape and
layout mechanics exist, but timing away from reference extents is unverified.
Corpus licensing, tier-2 hosts and official campaign recording are separate open
items.
