# ZQCBench L2 diagnostic controls

## Decision and scope

This change builds on the merged canonical seed corpus at PR #263. It does not
change the seed generator, static corpus, Rule 2A, campaign declaration or prior
results. The implementation design is in
[`docs/design/zqcbench-l2-controls.md`](../design/zqcbench-l2-controls.md).

L1 and L2 use the same deterministic generator. The plan's real-versus-random
reference-timing condition is therefore superseded; no anchor-operand loader or
random-timing control is restored. FTZ/DAZ and MXCSR controls are also excluded:
the generator's 2^-511 floor keeps generated components and products of generated
moduli out of the denormal range on normal benchmark rows.

## Mechanism

- `seed::solver` has one extent-target model and one reference-`SitePlan`
  transformation boundary. Scale retains the old rounding/minimum-one behavior and
  uses the existing order-independent `with_extents`; work/footprint share a
  deterministic uniform integer search; aspect uses explicit `Row.labels` domains
  at equal reference work. Solutions retain continuous requested extents, integer
  realized extents and signed target differences. Errors are typed.
- The old `--l2 FACTOR` is a compatibility frontend with reversed B and reference
  tier/cap blocking. New controls use actual-dtype, realized-footprint caps.
- Reference and realized plans/blockers are separate. A new explicit control can
  run an ordinary tier-2 row only at extents different from the reference and below
  the realized cap. Plan-only and realized Rule 2A rows do not acquire an L2
  execution path. The registry remains a reference-shape report.
- The zqcbench adapter reuses `CaseAxes`, `LayoutOrder`, permutation validation,
  tags and the tcbench role taxonomy. It translates fastest-first orders to the
  generator's slowest-first requests and applies one permutation to labels,
  extents and strides of A, B and C. Aliases with identical tensor id/extents/
  layout share one array; different stored layouts retain the same logical seed
  values. Conjugate views are unchanged.
- Layout generation and route comparison are outside timing. Cross-engine checks
  within one layout compare stored outputs directly; cross-layout checks compare
  canonical logical C order, including the rounding allowance.
- Dtype conditions apply only to exactly-real rows. Promoted c64 preserves the f64
  real values with zero imaginary parts; complex demotion and mixed-row promotion
  are not applicable. Threads remain the existing explicit host `--threads`.

Diagnostic IDs contain `@l2=…` and use the `zqcbench-l2` regime. The standard 33
CSV columns are unchanged. Versioned evidence lives in the existing notes fields,
including successful census cells, so a diagnostic cannot silently occupy an L1
published cell.

## Candidate conditions

`zqcbench-l2-conditions/1` is a typed candidate fixture, not a final scientific
probe set. It proposes minimum/moderate work and footprint points for
`pbc_r_ri_gdf_hf_corpus/coulomb.matrix`, aspect ratios 1, 13.5 and 27 for
`pbc_r_ri_bse_corpus/response.static` (reference 54/4, `naux=fixed`), generic
layouts for `coulomb.matrix` and an explicit alias layout for `exchange.matrix`,
the f64/promoted-c64 pair for `complex_ri_ghf_gks_corpus/coulomb.metric`, and a
candidate thread ladder 1/4/8.
These choices exercise mechanisms and representative structure only. No measured
superiority, final plan 3.2 membership or scientific verdict is claimed.

## Verification and remaining constraint

The standard local Rust checks passed on the AMD EPYC 9575F host with the existing
TBLIS v2.0-beta2 prefix: formatting, test compilation, clippy with and without
TBLIS, 91 seed tests, 57 zqcbench tests without TBLIS and 58 with it, 216 tests in
the complete bench package, and the focused testkit test. The one workspace run
completed 108 targets with 1172 passed, zero failed and one pre-existing ignored
test. A final blocker-output-only correction was then covered by both affected
zqcbench suites and direct error-path smoke runs.

Both plan and TBLIS passed the reference L1 and representative work, footprint,
aspect, tier-2 and layout verification smokes. Seed acceptance reproduced all 13
golden cases byte for byte at one and four threads. The Rule 2A tests used the
record from the statically pinned corpus commit, with SHA-256 `48f52392…`, held in
a separate temporary fixture directory. No existing corpus checkout was changed.

The existing scientific Python environment (Python 3.12.3, NumPy 2.4.6) generated
fresh vectors from a separate pinned corpus checkout. The file has SHA-256
`91f39d130d447734c6a24b1dfa6b5cc0d910fd1a8f41f9827c063f7c7430e6e8` and covers
363 windows over 121 tensors, 69 whole tensors and all 121 L2 tensors. The oracle
check accepted 28 ranges, 13 scope tables and the package's mass/slope probes. The
release seed suite passed 91 tests with the vector and Rule 2A inputs set; its log
shows that the window, whole-tensor and L2 comparisons all ran. No existing corpus
checkout was changed.

No performance benchmark was run and no timing or scientific conclusion is made.

No campaign repository, campaign pin, historical worklog, historical result,
Topic 3 document or scientific corpus checkout was modified.


## Adversarial review corrections

The review of `6491925e67ab632754621c7343bfed5daa795c04` identified three real
defects, each reproduced and corrected:

- Footprint targets used canonical c64 bytes on intrinsic f64 rows. The solver now
  takes an explicit storage width and carries both canonical and selected-storage
  `Numbers`; search, target differences, cap and evidence use the same definition.
  The original one-million-byte probe now realizes 1,002,520 f64 bytes and reports
  the matching `+2,520` difference.
- Explicit layouts and fixed bases shared diagnostic IDs. Layout identity now
  includes the resolved full A/B/C tag and base; dtype identity includes its base.
  The two reviewed explicit orders produce distinct census families.
- Explicit orders dropped unknown labels through `filter_map`. Every declared
  character is now resolved with a typed error; the original unknown-`X` probe
  exits 3 before running a call.

Each finding has a focused regression test that failed before the fix and passes
after it. Post-fix verification passed formatting and clippy with and without
TBLIS, 92 seed tests, 59 zqcbench tests without TBLIS and 60 with it, 218 complete
bench-package tests, the focused testkit test, and 1175 workspace tests across 108
targets with zero failures and one pre-existing ignored test. The release seed
suite passed all 92 tests with the fresh reference vectors and Rule 2A fixture.
The review's verdict remains a record of its original head; the corrected head
needs fresh adversarial review.


## Follow-up identity review

The review of `e438794629fa4e4c7b618f3b6e6cc9c6b42f07ca` found two residual
identity defects: unresolved layouts borrowed the base tag, and legacy/new scale
shared an ID despite different layout and cap/tier policy. Both were reproduced.

The correction is one identity model rather than additional per-control patches:
every ID carries primary target, fixed base, reference/realized policy, and either
an actual layout tag or an explicit unresolved declaration. `Selected.layout` is
optional and is set only after successful resolution; failed layouts report
`not_applicable` without borrowing the base. Cell declaration and row evidence use
one shared layout-evidence helper. Explicit declarations retain their A/B/C text,
so distinct invalid requests also remain distinct.

Focused unresolved-layout and legacy/new-scale tests failed before the correction
and pass after it. Post-fix verification passed formatting and clippy with and
without TBLIS, 220 complete bench-package tests, 61 zqcbench tests without TBLIS
and 62 with it, the focused testkit test, and 1177 workspace tests across 108
targets with zero failures and one pre-existing ignored test. The release seed
suite again passed all 92 tests with the fresh reference vectors and Rule 2A
fixture. CLI repros confirmed distinct unresolved/base IDs, distinct legacy/new
policy IDs, and a normal plan+TBLIS canonical-layout comparison with zero residual.
Fresh review is required for the corrected head; no earlier verdict is reused.


## Final evidence review and coder audit

The review of `ff09a52cf1465a49e9e6d1381ed4c063c8491a0c` identified two evidence
errors. A rejected dtype control now preserves the intrinsic dtype and real byte
costs by assigning the requested dtype only after applicability succeeds. Layout
resolution now runs from the row equation before plan, tier, realized or base
gates, so an applicable reverse layout keeps its true tag even when another gate
fails; `not_applicable` remains specific to resolution failure.

A read-only coder audit of the integrated diff found no blocking issue. Its two
informational robustness notes were also resolved with focused red/green tests:
an overflowing initial work seed now enters the existing monotone bisection rather
than returning before the search, and a layout-resolution error clears the realized
plan so blocked evidence cannot present reference MAC/bytes as realized values.
The resumed coder review found no new findings or state inconsistency.

Final verification passed formatting and clippy with and without TBLIS, 222 complete
bench-package tests, 62 zqcbench tests without TBLIS and 63 with it, the focused
testkit test, and 1179 workspace tests across 108 targets with zero failures and
one pre-existing ignored test. The release seed suite passed all 93 tests with the
fresh reference vectors and pinned Rule 2A record. Direct CLI probes confirmed the
intrinsic c64 dtype/footprint on rejected dtype=f64, resolved reverse tags on an
unsolvable base and a plan-only row, and zero-residual plan/TBLIS canonical layout.
No performance benchmark or scientific conclusion is added.
