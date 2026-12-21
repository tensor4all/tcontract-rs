//! Versioned candidate conditions for plan 3.2, not a final scientific probe set.
//!
//! These are reviewed Rust fixtures, not runtime JSON. They make the proposed
//! points and their applicability auditable without adding a manifest parser or
//! expanding the default campaign.

use tcontract_bench::seed::manifest::SeedManifest;
use tcontract_bench::seed::solver::{self, ExtentTarget, NauxPolicy};

use super::call;
use super::control::{ControlKind, LayoutRequest, ZQC_POLICY};

pub const CONDITION_SCHEMA: &str = "zqcbench-l2-conditions/1";
pub const THREAD_LADDER: &[usize] = &[1, 4, 8];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Applicability {
    /// A non-realized row with whole tensor operands.
    Ordinary,
    /// Explicit `o` and `v` domains must both occur.
    AspectRoles,
    /// Every input must have exactly-real float64 storage.
    ExactlyReal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DTypeApplicability {
    Intrinsic,
    ExactlyRealPair,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TargetPoint {
    Work(u64),
    Footprint(u64),
    Aspect(f64),
}

impl TargetPoint {
    fn extent(self) -> ExtentTarget {
        match self {
            TargetPoint::Work(target) => ExtentTarget::Work(target),
            TargetPoint::Footprint(target) => ExtentTarget::Footprint(target),
            TargetPoint::Aspect(ratio) => ExtentTarget::Aspect {
                ratio,
                naux: NauxPolicy::Fixed,
            },
        }
    }

    fn matches(self, control: ControlKind) -> bool {
        matches!(
            (self, control),
            (TargetPoint::Work(_), ControlKind::Work)
                | (TargetPoint::Footprint(_), ControlKind::Footprint)
                | (TargetPoint::Aspect(_), ControlKind::Aspect)
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutPoint {
    Reverse,
    Interleaved,
    Grouped(usize),
    Canonical,
    Explicit {
        a: &'static str,
        b: &'static str,
        c: &'static str,
    },
}

impl LayoutPoint {
    fn request(self) -> LayoutRequest {
        match self {
            LayoutPoint::Reverse => LayoutRequest::Reverse,
            LayoutPoint::Interleaved => LayoutRequest::Interleaved,
            LayoutPoint::Grouped(index) => LayoutRequest::Grouped(index),
            LayoutPoint::Canonical => LayoutRequest::Canonical,
            LayoutPoint::Explicit { a, b, c } => LayoutRequest::Explicit {
                a: a.to_string(),
                b: b.to_string(),
                c: c.to_string(),
            },
        }
    }
}

/// One candidate condition. `candidate_probes` is membership in the proposed
/// test set, not a scientific verdict or a final publication list.
#[derive(Clone, Copy, Debug)]
pub struct Condition {
    pub control: ControlKind,
    pub applicability: Applicability,
    pub targets: &'static [TargetPoint],
    pub aspect_naux: Option<NauxPolicy>,
    pub layout_orders: &'static [LayoutPoint],
    pub dtype: DTypeApplicability,
    pub threads: &'static [usize],
    pub candidate_probes: &'static [&'static str],
    pub rationale: &'static str,
}

const WORK_TARGETS: &[TargetPoint] = &[TargetPoint::Work(1), TargetPoint::Work(1_000_000)];
const FOOTPRINT_TARGETS: &[TargetPoint] = &[
    TargetPoint::Footprint(48),
    TargetPoint::Footprint(1_048_576),
];
const ASPECT_TARGETS: &[TargetPoint] = &[
    TargetPoint::Aspect(1.0),
    TargetPoint::Aspect(13.5),
    TargetPoint::Aspect(27.0),
];
const GENERAL_LAYOUTS: &[LayoutPoint] = &[
    LayoutPoint::Reverse,
    LayoutPoint::Interleaved,
    LayoutPoint::Grouped(0),
    LayoutPoint::Canonical,
];
const ALIAS_LAYOUT: &[LayoutPoint] = &[LayoutPoint::Explicit {
    a: "uiPr",
    b: "rPiv",
    c: "vu",
}];

/// Six small declarations: the five controls plus one explicit alias layout.
/// No timing result or final 3.2 membership is asserted here.
pub const CONDITIONS: &[Condition] = &[
    Condition {
        control: ControlKind::Work,
        applicability: Applicability::Ordinary,
        targets: WORK_TARGETS,
        aspect_naux: None,
        layout_orders: &[],
        dtype: DTypeApplicability::Intrinsic,
        threads: THREAD_LADDER,
        candidate_probes: &["pbc_r_ri_gdf_hf_corpus/coulomb.matrix"],
        rationale: "A whole-tensor periodic GEMM-like row spans minimum and moderate MAC targets.",
    },
    Condition {
        control: ControlKind::Footprint,
        applicability: Applicability::Ordinary,
        targets: FOOTPRINT_TARGETS,
        aspect_naux: None,
        layout_orders: &[],
        dtype: DTypeApplicability::Intrinsic,
        threads: THREAD_LADDER,
        candidate_probes: &["pbc_r_ri_gdf_hf_corpus/coulomb.matrix"],
        rationale: "The same row targets bytes directly while recording MAC as an output.",
    },
    Condition {
        control: ControlKind::Aspect,
        applicability: Applicability::AspectRoles,
        targets: ASPECT_TARGETS,
        aspect_naux: Some(NauxPolicy::Fixed),
        layout_orders: &[],
        dtype: DTypeApplicability::Intrinsic,
        threads: THREAD_LADDER,
        candidate_probes: &["pbc_r_ri_bse_corpus/response.static"],
        rationale: "The reference v/o is 54/4; candidate points bracket it with naux fixed.",
    },
    Condition {
        control: ControlKind::Layout,
        applicability: Applicability::Ordinary,
        targets: &[],
        aspect_naux: None,
        layout_orders: GENERAL_LAYOUTS,
        dtype: DTypeApplicability::Intrinsic,
        threads: THREAD_LADDER,
        candidate_probes: &["pbc_r_ri_gdf_hf_corpus/coulomb.matrix"],
        rationale: "One classifiable row exercises generic and role-taxonomy layouts.",
    },
    Condition {
        control: ControlKind::Layout,
        applicability: Applicability::Ordinary,
        targets: &[],
        aspect_naux: None,
        layout_orders: ALIAS_LAYOUT,
        dtype: DTypeApplicability::Intrinsic,
        threads: THREAD_LADDER,
        candidate_probes: &["pbc_r_ri_gdf_hf_corpus/exchange.matrix"],
        rationale: "An explicit B-only order checks alias identity and conjugate views.",
    },
    Condition {
        control: ControlKind::DType,
        applicability: Applicability::ExactlyReal,
        targets: &[],
        aspect_naux: None,
        layout_orders: &[],
        dtype: DTypeApplicability::ExactlyRealPair,
        threads: THREAD_LADDER,
        candidate_probes: &["complex_ri_ghf_gks_corpus/coulomb.metric"],
        rationale: "An exactly-real row compares intrinsic f64 with promoted c64 at one shape.",
    },
];

/// A candidate declaration that does not apply or cannot be realized.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("condition {control} probe {probe}: {reason}")]
pub struct ConditionError {
    pub control: &'static str,
    pub probe: &'static str,
    pub reason: String,
}

/// Validate every candidate probe, target and layout against the static corpus.
/// This checks mechanism and applicability only; it makes no scientific verdict.
///
/// # Errors
///
/// Returns [`ConditionError`] for an unknown or inapplicable probe, an extent
/// target the solver refuses, or an invalid/not-applicable layout declaration.
pub fn validate(manifest: &SeedManifest) -> Result<(), ConditionError> {
    for condition in CONDITIONS {
        if condition.threads.is_empty() {
            return Err(ConditionError {
                control: condition.control.name(),
                probe: "threads",
                reason: "the explicit threads ladder is empty".to_string(),
            });
        }
        for probe in condition.candidate_probes {
            let index = manifest
                .rows
                .iter()
                .position(|row| row.name() == *probe)
                .ok_or_else(|| ConditionError {
                    control: condition.control.name(),
                    probe,
                    reason: "no such static corpus row".to_string(),
                })?;
            let row = &manifest.rows[index];
            let plan = manifest.plan(index).map_err(|problems| ConditionError {
                control: condition.control.name(),
                probe,
                reason: problems.join("; "),
            })?;
            match condition.applicability {
                Applicability::Ordinary if row.is_realized() => {
                    return Err(ConditionError {
                        control: condition.control.name(),
                        probe,
                        reason: "a realized Rule 2A row is outside this fixture".to_string(),
                    });
                }
                Applicability::AspectRoles => {
                    for role in [ZQC_POLICY.occupied, ZQC_POLICY.virtual_] {
                        if !row.labels.iter().any(|(_, domain)| *domain == role) {
                            return Err(ConditionError {
                                control: condition.control.name(),
                                probe,
                                reason: format!("missing explicit domain role {role}"),
                            });
                        }
                    }
                }
                Applicability::ExactlyReal if !call::all_real(manifest, &plan) => {
                    return Err(ConditionError {
                        control: condition.control.name(),
                        probe,
                        reason: "the dtype pair requires exactly-real float64 inputs".to_string(),
                    });
                }
                _ => {}
            }
            for target in condition.targets {
                if !target.matches(condition.control) {
                    return Err(ConditionError {
                        control: condition.control.name(),
                        probe,
                        reason: "target point belongs to another control".to_string(),
                    });
                }
                solver::solve(
                    &plan,
                    &row.labels,
                    &ZQC_POLICY,
                    if call::all_real(manifest, &plan) {
                        8
                    } else {
                        16
                    },
                    target.extent(),
                )
                .map_err(|error| ConditionError {
                    control: condition.control.name(),
                    probe,
                    reason: error.to_string(),
                })?;
            }
            for layout in condition.layout_orders {
                layout
                    .request()
                    .resolve(&call::row_case(row))
                    .map_err(|error| ConditionError {
                        control: condition.control.name(),
                        probe,
                        reason: error.to_string(),
                    })?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
