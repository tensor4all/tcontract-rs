# ZQCBench: the 70-row seed-manifest corpus

`zqcbench` has one active corpus and one normal command path. The corpus is the
70-row ZQCBench seed manifest: 63 tier-1 rows at reference extents and 7 tier-2
rows declared with their original extents but not run. The old 105 fixed families
are retired, not maintained as a compatibility suite. Historical campaign results
remain immutable evidence only.

The ordinary commands are:

- `zqcbench verify` — list every manifest row, run selected calls through the
  engines and compare their outputs, including conjugate views against the
  written-out conjugate. It writes the standard timing-v2 census CSV (`--csv` or
  `--census-csv`) with `ok` and `skipped` cells for the requested dtype grid, and
  prints the clean-verification line expected by the campaign recorder.
- `zqcbench run` — time one canonical call per selected row through the same
  engines and write the standard timing-v2 timing CSV. Operand generation is
  outside the timed region.

There is no second normal `seed-run` or `seed-verify` command and no legacy timing
backend. `seed-accept` and `seed-gen` are separate experimental tools, not
alternatives to standard verification or timing.

## Manifest and data

The runtime manifest is compiled in as generated Rust
(`benchmarks/src/seed/static_corpus.rs`): each row's equation, index domains,
tier, reference system, concrete operands (which tensor, which view) and, for
the periodic rows, its realization. The corpus repository's
`seed/zqcbench_seed_manifest.json` (schema 2) is the development source that
generated file was produced from — the harness neither vendors nor parses it.
A tensor's extents are its index domains on its system's extents; a row's GEMM
sides and bytes are derived from its equation; the k-point conservation table
is derived from the 3x3x3 reference mesh. None of these is stored twice. The
two vendored seed files (`golden_generator.json`, `generator_contract.json`)
are pin-checked against the corpus checkout and refreshed mechanically by
`benchmarks/scripts/zqcbench_seed_sync.py`; `call_realizations.json` is not
vendored (the corpus keeps it; tests read a checkout).

Every row runs on **seeded tensors**: generated at the manifest's reference
extents by `tcontract_bench::seed` (`benchmarks/src/seed/`) from the row's scope
tables, the generator contract's constants and the base seed. The operands the
application recorded are external statistical evidence the corpus repository
keeps (an anchor bundle outside git), and the evidence behind the corpus's rows
— scope provenance, recording status, canonical calls, selection numbers —
stays there too: this harness reads the runtime manifest, the golden fixture,
the record the manifest's `momentum.record` binds, and the generator contract,
and nothing else of the corpus. The runtime manifest is compiled in as
generated Rust (`benchmarks/src/seed/static_corpus.rs`); the corpus
repository's JSON manifest is a development source the harness neither vendors
nor parses. A run's inputs are that compiled-in corpus, the base seed
(`--base-seed`, or the manifest's default — every report names which one is
effective), and, for the realized rows, the `--call` k-points.
`momentum.record` names that record's file,
schema and SHA-256; `seed-accept` compares the binding with the README's pin, and
the tests read the record from a corpus checkout.

All rows construct the same `Sized` problem and use the same engine runner, so
`plan` and `tblis` see identical labels, extents and strides. Same-tensor aliases
reuse one array. Each operand's declared conjugate view — A's or B's, per the
row's operands — is read through the engines on that operand's array (for
`bse.coulomb`, whose A and B share one array with only A conjugated, that is
conj(A)·B), and outputs are compared across engines, against the written-out
conjugate and, for a reversed store, against the row-major one. Cancellation cases may use the contraction's
documented rounding allowance rather than a plain relative-error threshold.

Tier 2 is never shrunk, allocated or renamed to fit a host. Those seven rows are
reported as not run. A row whose tensors do not realize its equation is also
reported explicitly rather than generated with different extents.

The twelve periodic CCSD and CCSD(T) rows are **realized** rows: one call reads
blocks of parent tensors at the k-points named by the manifest realization
(Rule 2A), with conjugate views where declared. `--call name=k,…` chooses those
metadata k-points; an unspecified name is the Gamma point. One engine call at the
reference extents is the timed or verified unit; the application's outer k-point
loops and conserving tuples are not enumerated as separate cells. A realized
call has the shapes the route gives it, so `--l2` is refused for it.

The corpus records for every row whether its scope tables were measured at the
reference extents (`measured_reference`) or carried from other extents, a
related tensor or a side file (`declared`). The harness prints none of those
labels: it generates every row the same way from its tables. Output comparison
uses relative Frobenius tolerance `1e-10`; strongly cancelling contractions may
instead hold to the documented elementwise rounding allowance, and the report
says which rule held.

## Standard options

| Option | Meaning |
|---|---|
| `--family corpus/case,…` | Select exact manifest rows. Standard `run` and `verify` default to every row in the selected tiers (tier 1 by default). |
| `--case SUBSTR` | Select manifest rows whose name contains `SUBSTR`. |
| `--rows plan,tblis` | Standard commands: engines to run, in rotation order (also accepted as `--engines`). Experimental `seed-*` commands use `--rows` for manifest rows. |
| `--dtype c64,f64` | Standard commands: declared dtype grid; the other-dtype cell of an intrinsic row is `skipped`. `seed-gen` takes a single `c64` or `f64`. |
| `--tiers 1`, `2` or `1,2` | Tiers to execute (default 1). |
| `--max-gib N` | Do not run a call whose A+B+C at reference extents exceeds N GiB (default 48 for standard commands; experimental default 2). |
| `--base-seed N` | Override the manifest's default base seed. |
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

- `seed-accept` validates the static corpus (its accepted counts and the
  scope-floats and row-integers digests), the golden fixture byte for byte,
  the generator contract's parse and id, the mesh-derived kconserv digest,
  and the static `momentum.record` binding against the seed README's pin
  (file, schema, SHA-256). It parses no record schema and compares no
  realization row counts to a pin: realized/stated row counts are printed
  from the static corpus only. It reads no record and no external file.
- `seed-gen` reports one generated tensor's digest, throughput and peak RSS, at
  the reference extents or at `--extents`.

The timing gate (`seed-gate`) and the output-placement experiment (`seed-align`)
that compared recorded with seeded operands were removed with the anchor runtime;
their reports and scripts are history in `docs/worklogs/`. Their measurements
were made against the anchor/schema-1 contract at tcontract-rs `041bda27…` and
do not cover the schema-2, all-seeded path.

## Provenance and remaining work

The seed implementation is a port of `corpus/seed_generator/` at corpus commit
`3ef447c…` (MIT, copyright 2026 Ning-Yuan Chen). The harness vendors two
corpus files — the golden fixture and the generator contract — compiles the
runtime manifest in as generated static Rust, and binds `call_realizations.json`
by digest while the corpus keeps it; none of the provenance evidence is
vendored, as the corpus repository alone owns it; see `docs/provenance.md` for
the license and the translation map. Historical notes and measurements are in
`docs/worklogs/`.

The campaign's only active declaration is `benchmarks/suites-v2/zqcbench.yaml`.
It is generated from the standard `verify` registry and timing-v2 census CSV and
declares 63 measured rows, 7 non-running tier-2 rows, two dtypes, two engines, two
thread budgets and 504 cells. The campaign pin moves only after the standard
`run`, standard `verify` and standard recorder all work directly with that
declaration.

L2 shape and layout mechanics exist, but timing away from reference extents is
unverified. Corpus licensing, tier-2 hosts and official campaign recording are
separate open items.
