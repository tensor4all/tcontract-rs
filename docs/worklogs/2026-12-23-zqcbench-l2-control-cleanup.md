# ZQCBench L2 control and evidence cleanup

## Decision

The L2 cleanup keeps the routine 55-row L1 population and all corpus/seed data
unchanged. It separates reference planning from diagnostic execution, rather than
adding another generator or a second layout taxonomy. The durable field and CLI
contract, alternatives, and schema migration are in
[`docs/design/zqcbench-l2-controls.md`](../design/zqcbench-l2-controls.md).

The important choices are:

- Explicit tier-2 selection admits reference-shape layout and applicable dtype
  diagnostics under the realized operand-footprint guard. Only a scale transform
  that realizes the reference extents retains the tier-2 policy blocker.
- Plan-only reference calls stay forbidden. An explicit non-legacy diagnostic may
  construct the manifest equation's abstract base with `Row::at`, but must realize
  different extents. It is labelled `abstract_equation_not_route_slice`; realized
  Rule 2A calls remain outside L2 controls.
- New scale controls honor `DomainPolicy`. The old all-label transform is isolated
  in the legacy `--l2` helper. The one-variant `NauxPolicy` layer is removed without
  changing aspect behavior or candidate probe membership.
- Shared tcbench variants are composed with ZQCBench's real base order. Raw grouped
  indices remain a compatibility spelling, explicit fastest-first labels are the
  recommended cross-row interface, and equivalent layouts retain separate cells
  with an explicit relation instead of disappearing.
- `--max-gib` remains the only spelling. Non-control/legacy reference caps retain
  canonical c64 `Numbers`; new controls use selected-dtype realized A+B+C bytes.
  It is documented as an operand-footprint guard, not scratch/RSS.
- Standard `--rows` remains the campaign engine-list alias. Empty selections are
  argument errors; selected but unexecuted diagnostics are incomplete.
- `l2_evidence=2` separates execution status and diagnostic context from scientific
  verdicts. The harness emits no verdict. The 33 timing CSV columns are unchanged.

A rejected alternative was to “fix” non-control f64 reference caps to use eight-byte
storage. That would change existing L1 admission and is outside this PR; only L2
cap documentation and evidence were changed.

## Integration review corrections

The full-diff review identified two non-obvious state/graph defects and motivated
explicit regression coverage. Layout relations now form a directed acyclic
first-preference graph rather than mutual `duplicate_of` links. Exact family lists
validate every row's tier, and empty selector spellings cannot turn into an
unrestricted run. Refused plan-only candidates retain solved extent evidence;
legacy plan-only refusals say `reference_declaration`. Execution evidence is printed
after the outcome rather than preemptively claiming `ok`, and a failed row-major
comparison arm is no longer discarded. The reference-cap documentation now
preserves the canonical-c64 versus realized-selected-dtype distinction.

## Verification and remaining limits

The new scale policy test failed before implementation by scaling a fixed component
from 3 to 2; it now preserves 3. Layout tests establish five distinct rebased
`coulomb.matrix` presets and explicit same-as-base/duplicate relations. Plan-only
`work=1` verifies through real engines at unit extents, while default, reference,
and legacy plan-only paths remain refused. Focused tests also cover realized Rule
2A refusal, actual-dtype cap widths, reference/value-source separation, default L1
representatives, empty selection, zero execution, failure notes, and the unchanged
33-column header.

The configured scratch verification gate was absent on the host. Non-timing checks
therefore used this worktree's dedicated scratch target, with no build in an L1
recording worktree. Slurm submissions remained pending on priority and were stopped
before doing work; the focused local runs used low build concurrency. No
`zqcbench run`, timing measurement, performance comparison, or scientific verdict
was produced. The existing `standard_run_times_one_canonical_call_per_row` test was
explicitly excluded from local ZQCBench test runs.

Focused release/TBLIS verification passed the same non-timing ZQCBench suite.
Full-workspace, cross-target, and MSRV validation are left to hosted CI. True
timing acceptance, final probe selection, and paired-spread analysis remain
blocked on the separately pinned L1 recording and an approved later measurement
protocol.
