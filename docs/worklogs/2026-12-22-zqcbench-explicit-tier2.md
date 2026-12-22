# ZQCBench explicit reference tier 2

## Decision

The active seed corpus follows chenningyuan/tcontract-qcbench#3 at commit `ccb5d4bdddb8c4799e53ecbe89ab0b915550d4b4`. Its compute-load rule moves eight rows from tier 1 to tier 2 without changing tensor data or realizations.

Tier 1 remains the routine default. Ordinary tier-2 rows run at reference extents only when explicitly selected without a control; the normal reference-footprint cap still applies. Plan-only rows remain refused before tier or cap planning. L2 controls retain their reference tier-2 blocker, transformed extents, and realized-footprint cap.

Default `verify` accepts a declared uncontrolled tier-2 family for registry reporting even though tier selection excludes it from execution. Tier-mismatched families or cases (such as a tier-1 family or case under `--tiers 2`) and tier-2 selections with a control under default tiers still refuse before startup. The `run` command keeps its empty-selection refusal.

## Integration

Realized rows may now belong to either tier, matching the corpus's moved `t2.wvoov_exchange` row. Plan-only rows must still be tier 2. Generated corpus Rust comes from the seed-sync tool; only its owning runtime digest and acceptance pins were updated beside it.

## Verification and limits

Release seed and non-timing ZQCBench tests cover the new tier census and selection semantics. CLI correctness smokes confirm default exclusion, explicit reference execution, AboveCap refusal, and PlanOnly refusal with and without a control. No timing benchmark was run.

Campaign declarations, campaign pins, production recording checkouts, corpus source data, and historical results are unchanged. Hosted CI remains needed for the dependency-ban and public-API placement lanes because their cargo subcommands are unavailable locally. The optional campaign-toolkit suite remains unverified in this environment for lack of its declared `markdown` dependency and a package installer.
