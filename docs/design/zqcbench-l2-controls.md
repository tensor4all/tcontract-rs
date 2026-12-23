# ZQCBench L2 diagnostic controls

## Scope

L2 reuses the compiled-in canonical corpus and its deterministic seed generator.
L1 uses reference extents; L2 uses a separately identified diagnostic `SitePlan`.
No anchor-operand runtime, runtime manifest/provenance parser, new seed generator,
or second corpus is introduced. L2 never changes the 55-row routine L1 population,
reference extents, cell names, or publication semantics.

The old `--l2 FACTOR` remains the compatibility spelling for all-label scaling plus
legacy reversed-B storage and reference tier/cap blocking. New diagnostics use
`--control TARGET`; an optional `--base TARGET` fixes extents beneath a layout or
dtype control. The controls are `scale=FACTOR`, `work=MACS`, `footprint=BYTES`,
`aspect=V_OVER_O`, `layout=ORDER`, and `dtype=f64|c64`. Threads remain the existing
explicit `--threads` option. Use `--engines` in new callers. Standard `--rows` is
retained as an engine-list alias because campaign-toolkit's `record_run.py` uses it;
experimental `seed-*` commands instead use `--rows` for manifest rows.

## One plan transformation

`seed::solver` owns the small generic extent model. `ExtentTarget` is uniform
scale, work, footprint, or aspect. `DomainPolicy` supplies exact domain names and
which domains are scalable or fixed; it is configuration, not a naming heuristic.
ZQCBench builds label domains from `Row.labels` and reference extents from the
`SitePlan`. Its scalable domains are `o`, `v`, `ao`, `nso`, `naux`, and `nk`;
`component` is fixed. An unknown domain, absent role, unsupported realized call,
overflow, or infeasible target is a typed error.

Every solution is one `SitePlan` transformation: tensor ids, views, equation and
label order survive, while label and operand extents and `Numbers` are recomputed
once. `nk` is an ordinary abstract domain extent here: any positive integer is
valid, with no cubic-mesh factorization or divisibility rule.

- **Scale:** round each scalable reference extent times the factor, retain the
  minimum of one, and hold fixed domains unchanged. Float-to-integer and
  address-space conversions are checked.
- **Work:** preserve aspect by one uniform scale over scalable extents. Find the
  nearest realized MAC count encountered by deterministic bisection over scale,
  including both sides of integer rounding jumps. A target below the all-one
  scalable extent minimum is infeasible rather than clamped.
- **Footprint:** use the same uniform transform and search, but target `A+B+C`
  bytes in the explicitly selected storage width. The solver, difference, cap and
  evidence share that width; canonical corpus `Numbers` remain c64. MAC is an
  output, not a second constraint. This does not claim that one isolated shape
  makes footprint statistically independent of work.
- **Aspect:** require both configured `o` and `v` roles. Change their extents at
  reference work; every other domain, including `naux` and `nk`, stays fixed.
  There is no one-variant `NauxPolicy` abstraction: fixed non-`o`/`v` extents are
  the operation itself, while evidence retains `naux_policy=fixed` for readers.
  Search deterministic integer neighbours of the continuous equal-work/equal-ratio
  point. Minimize the larger relative ratio/work error, then their sum and extents.

Requested real-valued extents, realized integer extents, target realization and
signed differences are retained in the solution. An approximate integer result is
valid evidence only with those fields; it is never presented as an exact hit.
The legacy helper alone scales every label and is called only for `--l2`.

## Admission, tier 2, and abstract plan-only diagnostics

Tier 1 is the routine default. Without a control, ordinary tier-2 reference shapes
run only under explicit `--tiers 2`; they are never shrunk. Explicit tier-2
selection also admits reference-shape layout and applicable dtype diagnostics.
Their realized operand footprint must pass the guard. A tier-2 `scale` control
whose realized extents equal the reference remains policy-refused, preventing
`scale=1` (or a rounding-equivalent spelling) from disguising that reference run.
Other controls report their own applicability and realization rather than being
caught by that scale-specific rule.

`SeedManifest::plan()` and every non-control path still refuse plan-only rows.
Realized Rule 2A route slices refuse all L2 controls. For an explicit non-legacy
control alone, `apply_control` constructs a plan-only row's abstract base with
`Row::at` over its manifest reference domain extents. The existing solver and
whole-tensor seed path then transform and generate that plan; there is no second
generator and no route-slice reconstruction. The abstract diagnostic must actually
leave the reference extents. Thus bare layout/dtype, `scale=1`, or an exact
reference-realizing transform remains refused, while transformed work, scale,
footprint, applicable aspect, and layout/dtype with such a base are candidates.
The guard and all ordinary applicability checks still run before allocation.

These cells carry `diagnostic_basis=abstract_equation_not_route_slice`. In
particular, `wvvvv.t1` describes only its manifest equation and does not claim
coverage of another route site's equation. Ordinary whole-tensor cells use
`diagnostic_basis=whole_tensor`; a refused realized declaration retains
`route_slice`; a legacy plan-only refusal that never constructed the abstract plan
uses `reference_declaration`. A refused non-legacy reference-equivalent solution
retains its solved plan and residual evidence even though its blocker prevents
execution. `away_from_reference_extents` is an independent extent comparison, not
a property of this basis label.

The registry remains a reference-shape report. Its plan-only blocker and the
non-control census do not acquire an execution path.

## Operand footprint guard

`--max-gib` is the sole CLI spelling; no redundant long alias is added. It limits
logical **A+B+C operand footprint**. Non-control and legacy reference caps retain
the reference canonical-c64 `Numbers`; a new control instead uses its realized plan
in the selected storage dtype's bytes. The comparison is strictly above the cap;
evidence says `cap_basis=operand_footprint_ABC` beside the existing `cap_policy`,
`max_gib`, and candidate-plan `footprint` fields. Under `cap_policy=reference`, the
cap input is specifically `reference_c64_footprint`, not the scaled candidate
`footprint`; under `cap_policy=realized`, it is `footprint`.

This is not A+B+2C logical peak and not process memory. It does not bound planner
scratch, rounding-bound temporaries, verification copies, or peak RSS. The host's
external memory limit (for example Slurm) supplies that hard bound. `seed-gen`
keeps its separate experimental single-tensor guard; `seed-accept` has no call cap.
Non-control L1 cap calculations and results are deliberately unchanged.

## Layout

The binary continues to include `tcbench/layout.rs` unchanged. `CaseAxes`,
`LayoutOrder`, permutation validation, tags, role classification, and family
generation are reused. ZQCBench's real base is fastest-first reverse equation
order. A shared tcbench variant `V` is instead defined relative to identity `I`.
The adapter composes it with the real base `B` as `O[k] = B[V[k]]`; it does not
copy the taxonomy or change published tcbench layouts.

- `base` is `B`; `reverse` fully reverses `B` and therefore yields equation order.
- `interleaved` is the last distinct member of the shared interleaved family,
  composed with `B`; rank degeneracy can make it duplicate another preset.
- `canonical` is the shared m/k, k/n, m/n role order composed with `B`.
- `grouped:N` is retained as a compatibility spelling for raw shared role-family
  member `N`, composed with `B`. The raw family is not filtered against `B`, so an
  equivalent-to-base member is still a declared point. Its numeric index is not a
  stable cross-row scientific label.
- Explicit `a=…;b=…;c=…` gives each operand's labels fastest-first and is the
  recommended cross-row spelling. A named permutation should be chosen for stable
  meaning across rows rather than promoting `grouped:N` indices.

Every resolved control reports `layout_relation=base`, `distinct`, `same_as_base`,
or `duplicate_of:<first-equivalent-preset>`. Duplicate names keep distinct control
IDs and cells; none is silently dropped. A duplicate is not independent scientific
evidence and must not be counted as another discriminating layout point.

Reverse, interleaved, and explicit permutations are general. Grouped/canonical are
applicable only where every axis has an m/n/k role; batch, outer-product,
single-operand, or other unclassifiable axes return `not_applicable` with that
reason. An out-of-range grouped index is invalid rather than a taxonomy failure.
Rank zero/one retain valid permutations. Layout resolution depends on the equation
and precedes unrelated plan/tier/base gates, so a failed layout never borrows the
base tag.

Generation is materialization and stays outside timing. Requests sharing tensor
id, extents and layout share one array, including conjugate views. Different
layouts of an aliased tensor retain the same logical values. Planner route
signatures are computed outside timing at selected and base layouts. Stdout carries
shared planner context; successful notes carry per-engine route fields, with
`not_applicable` for non-planner engines and no invented route on blocked cells.

## Dtype and threads

The dtype control changes storage at fixed extents and base layout. `f64` is valid
for an exactly-real row. Promoting that row to `c64` preserves the same generated
real values. Demoting a complex-valued row to `f64` is not applicable. Mixed
real/complex input rows retain intrinsic `c64` and are not promoted as an
exactly-real condition.

No thread engine knob or pool is added. The condition table declares a candidate
ladder only; each execution uses one explicit `--threads` value and the existing
host-owned `Exec`.

## Empty selections and execution outcomes

An unknown, empty, or wholly tier-mismatched `--family`/`--case` selection is an
argument error (exit 2) before pool construction. Every exact `--family` entry must
also belong to the selected tiers: a mixed list cannot silently lose rows. A
`--case` substring retains its existing intersection semantics. These rules also
make a stale mixed-tier L1 declaration fail closed instead of verifying only its
tier-1 subset. The deliberate exception to unchanged explicit L1 arguments is that
a tier-2-only family under default tiers no longer performs an empty registry-only
verify with exit 0; the routine 55-row L1 selection and normal aligned recorder
calls are unchanged.

For selected diagnostics, policy refusal, inapplicability, unsolvability, above-cap
plans, and dtype exclusions produce named skipped cells with reasons. A command
with zero executed diagnostic calls is `INCOMPLETE` (exit 3), including a dtype
grid that filters out every selected diagnostic. Engine/check failures remain exit
1 and take precedence. Generation/planning preparation failures retain their
existing incomplete exit while their cells say `execution_status=failed`; engine
and comparison failures use the same cell status with failed exit. Normal aligned
L1 recorder calls retain their engine alias and successful exit behavior.

`execution_status` is one of `ok`, `not_applicable`, `unsolvable`, `above_cap`,
`refused_by_policy`, or `failed`. `Tier2` and non-admitted `PlanOnly` map to
`refused_by_policy`; layout/domain/dtype applicability failures map to
`not_applicable`; invalid or infeasible solving maps to `unsolvable`; cap and
runtime/engine failures use their named statuses. It describes execution, never a
performance or scientific conclusion.

## Evidence schema and verdict boundary

`l2_evidence=2` lives in the existing census `note` and timing `notes`; the 33
timing CSV columns and their order are unchanged. Fields are separated by `; ` and
use stable keys. Consumers must parse known key boundaries rather than blindly
splitting on every semicolon, because explicit layouts contain semicolons.
`reason=` is the final field of a skipped note and retains its free text.

The evidence includes execution status, diagnostic basis, control/target/base,
requested and realized extents, signed differences, MAC, operand bytes, footprint,
logical peak, intensity, layout and layout relation, dtype, reference tier/blocker,
cap basis/policy, and per-engine route observations. `value_source=seeded` is the
only normal value source in both L1 and L2. `away_from_reference_extents=yes|no`
compares realized and reference extent maps exactly; `unavailable` means one side
could not be planned. Neither field is rewritten by the diagnostic basis.

The harness emits **no scientific `verdict`**. `confirmed`, `unresolved`, and
`uninformative` belong to the downstream analysis of a predeclared comparison.
They are meaningful only for successfully executed, scientifically valid points.
A blocked, invalid, or unexecuted cell has `verdict: null` in that downstream
schema, with its execution reason; a non-timing verify alone is not `confirmed` or
`unresolved` performance evidence. A duplicate layout may make a proposed design
uninformative only after that analysis, not through a fabricated harness verdict.

`zqcbench-l2-conditions/1` remains a typed candidate fixture, not a final probe
set. Its probe membership is unchanged. Final probes and scientific verdicts belong
to plan 3.2 after the L1 baseline and paired spreads; no performance conclusion is
part of this control contract.

### Migration from the 2026-12-21 schema draft

The external draft describes `l2_evidence=1`; consumers should require version 2
for this contract rather than guessing mixed semantics:

| v1/draft | v2 rule |
|---|---|
| `value_source=seeded at other extents` when an extent target exists | Always `seeded`; use realized/reference maps and `away_from_reference_extents` for shape scope. |
| `away_from_reference_extents=unverified` for a different realized shape | Literal `yes`; literal `no` means exact equality; `unavailable` means no comparable plan. Real-operand equivalence remains unclaimed. |
| CSV `status` plus inferred validity | Read the explicit `execution_status`; retain CSV `status` separately as `ok`/`skipped`. |
| Non-timing example `verdict=unresolved`, or refused conditions called `uninformative` | Harness supplies no verdict; downstream uses `verdict: null` until a valid scientific analysis exists. |
| Plan-only always refused; all reference-shape tier-2 controls refused | Only the narrow explicit abstract/transformed and explicit tier-2 rules above are admitted. |
| Layout names treated as independent points | Preserve every cell, but consume `layout_relation` and do not count duplicates as independent. |
| `max_gib` presented without a metric | Require `cap_basis=operand_footprint_ABC`; never interpret it as scratch or RSS. |

## Decision trade-offs

| Area | Chosen contract | Alternative not chosen | Compatibility and complexity effect |
|---|---|---|---|
| 1. Tier-2 admission | Explicit tier selection admits reference layout/dtype; scale-only reference realization stays refused | Keep every reference-shape control blocked, or admit every control including `scale=1` | Default L1 and legacy blocking are unchanged. One narrow scale guard replaces the blanket plan-equality guard. |
| 2. Plan-only | Construct the abstract base only inside explicit non-legacy `apply_control`; require transformed extents | Change `SeedManifest::plan()` globally, or permit reference plan-only layout | Default/non-control and legacy plan-only refusal remain intact. Reuses `Row::at`, solver, and whole-tensor seeding; adds no generator or route model. |
| 3. Scale/policy | New scale honors `DomainPolicy`; a small legacy solver entry keeps all-label scaling | Make all scale legacy-compatible, or thread policy branches through every caller | Existing corpus has no fixed domains, so current L1/L2 shapes do not change. Legacy behavior is isolated; single-variant `NauxPolicy` is removed. |
| 4. Layout | Compose shared variants with real `B`; retain raw grouped compatibility and emit duplicate relations | Copy the classifier, change shared tcbench behavior, silently deduplicate, or keep identity-relative ZQC orders | Default L1 and tcbench are unchanged. Old scratch layout tags are not identity-comparable to v2; explicit labels are recommended. One adapter and one relation query avoid a second taxonomy. |
| 7. Empty CLI | Empty selection is exit 2; selected but unexecuted diagnostics are exit 3; `--rows` remains an engine alias | Return success, turn all blockers into argument errors, or repurpose standard `--rows` as row names | Normal L1 `record_run` remains compatible. Blocked cells retain CSV evidence instead of disappearing before execution. No second selector is added. |
| 8. Status/verdict | Add execution facts to `l2_evidence=2`; leave scientific verdict downstream and null for non-executed points | Infer verdict from blockers/status, or label every incomplete diagnostic `unresolved` | Existing 33 columns stay fixed. Draft consumers need the explicit migration above; code maps existing blocker/error types rather than adding a serialization layer. |
