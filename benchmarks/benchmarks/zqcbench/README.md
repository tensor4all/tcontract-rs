# ZQCBench: the 70-row seed-manifest corpus

`zqcbench` has one active corpus and one normal command path. The corpus is the
70-row ZQCBench seed manifest: 55 tier-1 rows at reference extents and 15 tier-2
rows outside routine Tier-1 runs. Ordinary tier-2 reference shapes run only under
explicit `--tiers 2` (without a control) where `--max-gib` permits their reference
footprint, or as transformed diagnostics under the existing L2 controls. The old
105 fixed families are retired, not maintained as a compatibility suite.
Historical campaign results remain immutable evidence only.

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

Tier 1 is the routine default. Reference tier-2 shapes run only when tier 2 is
explicitly selected with `--tiers 2` and no control is given, and only where
`--max-gib` permits their reference footprint; they are never shrunk. Without
explicit `--tiers 2` those tier-2 rows are listed in the registry but not run.
Plan-only tier-2 rows never run, with or without a control. A new `--control`
diagnostic may still transform an ordinary tier-2 row to solver-chosen extents and
checks `--max-gib` against that realized footprint before allocation: under any
control (`--control` or legacy `--l2`) an ordinary tier-2 row keeps its reference
Tier-2 blocker, and all L2 tier-2 control rules are unchanged. A row whose tensors do not
realize its equation is reported explicitly rather than generated with different
extents.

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
| `--tiers 1`, `2` or `1,2` | Tiers to execute (routine default 1). Without a control, explicit tier 2 allows ordinary tier-2 reference shapes under `--max-gib`; with a control, tier-2 reference blockers are unchanged. |
| `--max-gib N` | Do not run a call whose A+B+C at reference extents exceeds N GiB (default 48 for standard commands; experimental default 2). |
| `--base-seed N` | Override the manifest's default base seed. |
| `--call name=k,…` | Metadata for a realized periodic call; unspecified names use the Gamma point. |
| `--l2 FACTOR` | Compatibility control: scale each label's extent and store B with reversed axes. It retains reference-tier/reference-cap blocking; timing away from reference extents is `unverified`. |
| `--control scale=F` | New uniform-scale diagnostic with realized-footprint cap and no implicit layout change. |
| `--control work=N` | Target integer MACs at unchanged aspect. |
| `--control footprint=N` | Target realized A+B+C bytes directly; MAC remains an output. |
| `--control aspect=R` | Target `v/o` near reference work, using explicit domain metadata and `naux=fixed`. |
| `--control layout=ORDER` | Change only layout: `reverse`, `reverse-b`, `interleaved`, `grouped:N`, `canonical`, or quoted `a=…;b=…;c=…` (labels fastest first). Grouped/canonical report why an unclassifiable case is not applicable. |
| `--control dtype=c64\|f64` | Exactly-real rows may run f64 or promoted c64 at fixed extents. Complex rows are never demoted; mixed rows are not promoted. |
| `--base TARGET` | Fix a scale/work/footprint/aspect base beneath layout or dtype. Required to make a tier-2 layout/dtype diagnostic smaller than its reference shape. |
| `--threads N` | Host/provider thread budget. The candidate condition table declares a ladder; there is no thread-control engine knob. |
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

## L2 evidence and candidate conditions

Every diagnostic gets a distinct `@l2=control:target` cell id and the
`zqcbench-l2` regime. Every id also carries its base and reference/realized policy.
Layout ids carry either the resolved full A/B/C tag or the explicit unresolved
request; failed layouts report `not_applicable`, never a borrowed base tag.
Explicit orders retain their declaration, and any unknown label is rejected.
Layout resolution precedes unrelated plan/tier/base blockers; `not_applicable` is
reserved for resolution failures. A rejected dtype condition retains the intrinsic
dtype and its real byte costs. Footprint targets use the selected storage width throughout solving, cap and
evidence. The existing 33 campaign CSV columns keep their order.
Versioned `l2_evidence=1` data in notes records the control, target/base,
requested/realized extents and differences, MAC, actual-dtype bytes, footprint,
peak, intensity, full A/B/C layout, value source, reference tier/blocker, cap and
route evidence. Layout generation and planner-route comparison are outside the
timed region. Cross-layout output verification compares logical C order.

`l1/conditions.rs` declares `zqcbench-l2-conditions/1`: a small typed candidate
fixture with applicability, target points, `naux=fixed`, layout orders, dtype rule,
threads ladder `[1,4,8]`, candidate probes and rationale. It is not the final plan
3.2 probe set or a scientific conclusion, and no runtime JSON is read.

The active contract uses the same deterministic seed generator for L1 and L2, so
the old L1-real-versus-random timing condition and anchor runtime are superseded.
FTZ/DAZ/MXCSR controls are not implemented: the generator's 2^-511 floor keeps
normal benchmark operands and products of generated moduli out of the denormal
range.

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
