# ZQCBench L2 diagnostic controls

## Scope

L2 reuses the compiled-in canonical corpus and its deterministic seed generator.
L1 uses reference extents; L2 uses extents obtained by transforming the reference
`SitePlan`. No anchor-operand runtime, runtime manifest/provenance parser, new seed
generator, or second corpus is introduced.

The old `--l2 FACTOR` remains the compatibility spelling for uniform scaling plus
legacy reversed-B storage. New diagnostics use `--control TARGET`; an optional
`--base TARGET` fixes extents beneath a layout or dtype control. The controls are
`scale=FACTOR`, `work=MACS`, `footprint=BYTES`, `aspect=V_OVER_O`, `layout=ORDER`,
and `dtype=f64|c64`. Threads remain the existing explicit `--threads` option.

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
once. `Row::at` is not called to reinterpret a diagnostic row. Legacy scaling uses
the same transformation.

- **Scale:** round each reference extent times the factor and retain the legacy
  minimum of one. Float-to-integer and address-space conversions are checked.
- **Work:** preserve aspect by one uniform scale over scalable extents. Find the
  nearest realized MAC count encountered by deterministic bisection over scale,
  including both sides of integer rounding jumps. A target below the all-one
  scalable extent minimum is infeasible rather than clamped.
- **Footprint:** use the same uniform transform and search, but target `A+B+C`
  bytes in the explicitly selected storage width. The solver, difference, cap and
  evidence share that width; canonical corpus `Numbers` remain c64. MAC is an
  output, not a second constraint. This distinguishes
  the input control from work; it does not claim that one isolated shape makes
  footprint statistically independent of work.
- **Aspect:** require both configured `o` and `v` roles. Change their extents at
  reference work; every other domain, including `naux` and `nk`, stays fixed under
  the initial `naux=fixed` policy. Search deterministic integer neighbours of the
  continuous equal-work/equal-ratio point. Minimize the larger relative ratio/work
  error, then their sum and the extents. Record both differences.

Requested real-valued extents, realized integer extents, target realization and
signed differences are retained in the solution. An approximate integer result is
valid evidence only with those fields; it is never presented as an exact hit.

## Tier 2 and caps

Tier 1 is the routine default (`--tiers` defaults to `1`). Without a control,
ordinary tier-2 reference shapes run only when tier 2 is explicitly selected with
`--tiers 2`; they run at their reference extents, are never shrunk, and
`--max-gib` checks their reference A+B+C footprint. Plan-only rows never run, with
or without a control, and are rejected before any tier/cap decision. Default
execution stays tier 1. The corpus repin moves eight rows to tier 2, changing the
tier census and registry/output tier split to 55 tier-1 and 15 tier-2 rows;
campaign declarations and campaign cells are outside this change's scope.

Reference planning and reference blockers remain separate from the selected L2
plan, and all L2 tier-2 control rules are unchanged. With any control (`--control`
or `--l2`), an ordinary tier-2 row keeps its reference `Tier2` blocker in `plan_and_blocker`
and in the registry; the registry always shows reference tier, footprint and
blocker. Only an explicit new `--control` may realize a non-plan-only tier-2 row at
smaller extents. Its `--max-gib` checks the transformed plan's footprint in the
selected storage width before any operand allocation. Above-cap, unsolvable and
not-applicable rows produce named skipped cells and a nonzero
incomplete/failed status. Every tier-2 diagnostic says
`reference_tier=2`, its reference blocker, realized extents/cap, and
`away_from_reference_extents=unverified`; its cell id contains `@l2=…`, so it is
not an L1 published cell.

The compatibility `--l2 FACTOR` keeps its established reference-tier/reference-cap
blocking behavior. This is a policy compatibility boundary, not another planner.

## Layout

The binary continues to include `tcbench/layout.rs`. `CaseAxes`, `LayoutOrder`,
permutation validation and `tag` are reused; grouped/canonical role taxonomy and
family generation are not copied. A zqcbench adapter only translates between
`LayoutOrder`'s fastest-axis-first order and the generator's slowest-axis-first
request, then builds matching labels, extents and strides for plan and TBLIS.

Reverse, interleaved and explicit `a=…;b=…;c=…` orders apply generally.
Grouped/canonical return not-applicable with the taxonomy reason when a case has
batch, outer-product or other unclassifiable axes. Layout resolution depends only
on the equation and runs before plan, tier or base gates, so an unrelated blocker
does not turn an applicable layout into `not_applicable`. Rank zero/one retain valid
identity permutations. Output C uses the same mechanism as A and B.

Generation is materialization and stays outside timing. Requests sharing tensor
id, extents and layout share one array, including conjugate views. Different
layouts of an aliased tensor are two stored views generated from the same logical
values, never two independent random tensors. Legacy reversed-B is one value of
this generalized layout path.

A layout control holds its base extents fixed. `--base` may select an L2 base for
tier 2, but the reported control remains layout and the base transform is named
separately. Planner route signatures are computed outside timing at the selected
and base layouts; rows report whether the route changed, or not-applicable for a
non-planner engine.

## Dtype and threads

The dtype control changes storage at fixed extents and base layout. `f64` is valid
for an exactly-real row. Promoting that row to `c64` preserves the same generated
real values. Demoting a complex-valued row to `f64` is not applicable; the
generator's lossy real view is not used for this control. Mixed real/complex input
rows retain their intrinsic `c64` type and are not promoted as an exactly-real
condition.

No thread engine knob or pool is added. The condition table declares a candidate
ladder only; each execution still uses one explicit `--threads` value and the
existing host-owned `Exec`.

## Condition schema and evidence

`zqcbench-l2-conditions/1` is a typed Rust candidate fixture, not a final scientific
probe set. Each entry declares control, applicable cases, target points, aspect /
`naux` policy, layout orders, dtype applicability, threads ladder and candidate
probe membership. The initial candidates cover each mechanism with a few named
rows; they do not expand the 70-row corpus into a condition grid. Final probes and
scientific verdicts belong to plan 3.2 and, once selected scientifically, to a
reviewed corpus change rather than runtime JSON.

The existing 33-column campaign CSV remains byte-compatible for L1. Diagnostic
cell identity carries control, target, fixed base and legacy-reference/realized
policy. It also carries the actual layout, or the explicit unresolved declaration;
a failed layout never borrows the base tag. The existing `notes`/`note` fields
carry versioned `l2_evidence=1` key/value data: control, target, base control,
requested and realized extents, MAC, operand bytes, footprint, peak, intensity,
layout, dtype, value source, route and route-change status, reference tier/blocker,
realized cap and the unverified marker. Stdout and the registry present the same
facts. No JSON result/provenance reader is added.

## Explicitly superseded or absent conditions

The active canonical contract uses the same deterministic generator for L1 and L2.
Therefore the plan's L1-real-versus-random timing check and anchor loader are
superseded and are not implemented. FTZ/DAZ and MXCSR controls are also absent:
the generator's 2^-511 floor prevents denormal generated operands and products of
generated moduli, and the plan's evidence does not justify a condition on normal
benchmark rows.
