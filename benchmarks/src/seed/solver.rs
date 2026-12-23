//! Deterministic extent controls over a reference [`SitePlan`].
//!
//! The solver knows only explicit domain policy and the plan's existing labels.
//! It never derives a domain from a label's spelling and never calls `Row::at`.
//! One transformation preserves tensor ids, views and the equation while deriving
//! the realized [`Numbers`] again.

use std::collections::BTreeMap;

use super::manifest::{Numbers, PlannedOperand, Role, SitePlan};

/// The exact domain names a suite uses for its abstract roles and uniform sizing.
#[derive(Clone, Copy, Debug)]
pub struct DomainPolicy {
    pub occupied: &'static str,
    pub virtual_: &'static str,
    pub auxiliary: &'static str,
    pub momentum: &'static str,
    pub scalable: &'static [&'static str],
    pub fixed: &'static [&'static str],
}

/// One requested extent constraint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExtentTarget {
    /// Scale `policy.scalable` extents by this positive factor (minimum one);
    /// `policy.fixed` extents stay unchanged. Legacy all-label scaling is
    /// [`solve_legacy_scale`].
    Scale(f64),
    /// Realized MAC count, at unchanged aspect.
    Work(u64),
    /// Realized A+B+C bytes, with MAC left as an output.
    Footprint(u64),
    /// `v/o`, at the reference plan's work.
    Aspect { ratio: f64 },
}

impl ExtentTarget {
    pub fn name(self) -> &'static str {
        match self {
            ExtentTarget::Scale(_) => "scale",
            ExtentTarget::Work(_) => "work",
            ExtentTarget::Footprint(_) => "footprint",
            ExtentTarget::Aspect { .. } => "aspect",
        }
    }

    /// The requested target in a stable report spelling.
    pub fn value(self) -> String {
        match self {
            ExtentTarget::Scale(factor) => factor.to_string(),
            ExtentTarget::Work(target) | ExtentTarget::Footprint(target) => target.to_string(),
            ExtentTarget::Aspect { ratio } => ratio.to_string(),
        }
    }
}

/// Realized-minus-requested differences of a solved control.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Difference {
    /// Per-extent requested/realized values carry a scale approximation.
    Scale,
    Work(i128),
    Footprint(i128),
    Aspect {
        ratio: f64,
        work: i128,
    },
}

/// A transformed plan and the audit trail of its integer approximation.
#[derive(Clone, Debug)]
pub struct Solution {
    pub target: ExtentTarget,
    pub plan: SitePlan,
    /// Continuous requested extents in `SitePlan::labels` order. Fixed extents
    /// are represented exactly by their reference value.
    pub requested_extents: Vec<(char, f64)>,
    /// The same plan's costs in the selected storage width. `plan.numbers`
    /// remains the canonical corpus c64 contract.
    pub storage: Numbers,
    pub difference: Difference,
}

impl Solution {
    pub fn intensity(&self) -> f64 {
        self.storage.macs as f64 / self.storage.footprint as f64
    }

    /// `label=requested->realized`, in the plan's stable label order.
    pub fn extent_evidence(&self) -> String {
        self.requested_extents
            .iter()
            .zip(&self.plan.labels)
            .map(|((label, requested), &(seen, realized))| {
                debug_assert_eq!(*label, seen);
                format!("{label}:{requested}->{realized}")
            })
            .collect::<Vec<_>>()
            .join(",")
    }

    /// The target difference in a stable report spelling.
    pub fn difference_evidence(&self) -> String {
        match self.difference {
            Difference::Scale => "per_extent".to_string(),
            Difference::Work(difference) | Difference::Footprint(difference) => {
                difference.to_string()
            }
            Difference::Aspect { ratio, work } => {
                format!("ratio={ratio};work={work}")
            }
        }
    }
}

/// A control that cannot be realized without hiding the reason.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum SolveError {
    #[error("invalid {control} target: {reason}")]
    InvalidTarget {
        control: &'static str,
        reason: String,
    },
    #[error("{control} is not applicable to {case}: {reason}")]
    NotApplicable {
        case: &'static str,
        control: &'static str,
        reason: String,
    },
    #[error("{case}: label {label} has domain {domain:?}, which the explicit control policy does not classify")]
    UnknownDomain {
        case: &'static str,
        label: char,
        domain: &'static str,
    },
    #[error("{case}: aspect needs both {occupied:?} and {virtual_:?} domain roles")]
    MissingRole {
        case: &'static str,
        occupied: &'static str,
        virtual_: &'static str,
    },
    #[error("{case}: {control} target {target} is unsolvable: {reason} (minimum {minimum})")]
    Unsolvable {
        case: &'static str,
        control: &'static str,
        target: u64,
        minimum: u64,
        reason: String,
    },
    #[error("{case}: {what} overflows its checked integer representation")]
    Overflow { case: &'static str, what: String },
    #[error("{case}: transformed plan is invalid: {reason}")]
    Plan { case: &'static str, reason: String },
}

/// Derive the plan's costs in a selected storage width. The canonical corpus
/// numbers use 16-byte elements; all byte conversion and accumulation is checked.
///
/// # Errors
///
/// Returns [`SolveError::Overflow`] if an operand, footprint or peak does not fit
/// `u64`, or [`SolveError::InvalidTarget`] for a zero-width storage type.
pub fn storage_numbers(plan: &SitePlan, element_bytes: u64) -> Result<Numbers, SolveError> {
    if element_bytes == 0 {
        return Err(SolveError::InvalidTarget {
            control: "storage",
            reason: "an element has zero bytes".to_string(),
        });
    }
    let convert = |bytes: u64| {
        (bytes / super::manifest::BYTES_PER_ELEMENT)
            .checked_mul(element_bytes)
            .ok_or_else(|| SolveError::Overflow {
                case: plan.name,
                what: "storage operand bytes".to_string(),
            })
    };
    let operand_bytes = [
        convert(plan.numbers.operand_bytes[0])?,
        convert(plan.numbers.operand_bytes[1])?,
        convert(plan.numbers.operand_bytes[2])?,
    ];
    let footprint = operand_bytes[0]
        .checked_add(operand_bytes[1])
        .and_then(|sum| sum.checked_add(operand_bytes[2]))
        .ok_or_else(|| SolveError::Overflow {
            case: plan.name,
            what: "storage footprint".to_string(),
        })?;
    let peak = footprint
        .checked_add(operand_bytes[2])
        .ok_or_else(|| SolveError::Overflow {
            case: plan.name,
            what: "storage peak".to_string(),
        })?;
    Ok(Numbers {
        operand_bytes,
        footprint,
        peak,
        gemm: plan.numbers.gemm,
        macs: plan.numbers.macs,
    })
}

/// Solve `target` by transforming `reference` once.
///
/// `domains` is the row's explicit label-to-domain metadata. `element_bytes` is
/// the selected storage width, shared by footprint search, difference and costs;
/// the plan's canonical `Numbers` remain c64. Scale, work and footprint classify
/// every label's domain through `policy`, scaling `policy.scalable` and keeping
/// `policy.fixed` unchanged. Aspect uses only the policy's exact `o`/`v` names and
/// keeps every other domain fixed.
///
/// # Errors
///
/// Returns [`SolveError`] for invalid or infeasible targets, unclassified or
/// missing domain roles, route-specific operand orders that a `SitePlan` cannot
/// relabel, checked arithmetic overflow, and invalid transformed plan numbers.
pub fn solve(
    reference: &SitePlan,
    domains: &[(char, &'static str)],
    policy: &DomainPolicy,
    element_bytes: u64,
    target: ExtentTarget,
) -> Result<Solution, SolveError> {
    match target {
        ExtentTarget::Scale(factor) => {
            policy_scale_solution(reference, domains, policy, element_bytes, factor)
        }
        ExtentTarget::Work(target) => uniform_solution(
            reference,
            domains,
            policy,
            element_bytes,
            target,
            ExtentTarget::Work(target),
        ),
        ExtentTarget::Footprint(target) => uniform_solution(
            reference,
            domains,
            policy,
            element_bytes,
            target,
            ExtentTarget::Footprint(target),
        ),
        ExtentTarget::Aspect { ratio } => {
            aspect_solution(reference, domains, policy, element_bytes, ratio, target)
        }
    }
}

/// Scale every label's extent by `factor` for the legacy `--l2` compatibility
/// frontend, ignoring `DomainPolicy`.
///
/// # Errors
///
/// Returns [`SolveError`] for a non-positive or non-finite factor, overflow, or
/// invalid transformed plan numbers.
pub fn solve_legacy_scale(
    reference: &SitePlan,
    element_bytes: u64,
    factor: f64,
) -> Result<Solution, SolveError> {
    validate_scale_factor(factor)?;
    scale_solution(
        reference,
        element_bytes,
        factor,
        ExtentTarget::Scale(factor),
    )
}

fn validate_scale_factor(factor: f64) -> Result<(), SolveError> {
    if !factor.is_finite() || factor <= 0.0 {
        return Err(SolveError::InvalidTarget {
            control: "scale",
            reason: format!("factor {factor} is not positive and finite"),
        });
    }
    Ok(())
}

fn policy_scale_solution(
    reference: &SitePlan,
    domains: &[(char, &'static str)],
    policy: &DomainPolicy,
    element_bytes: u64,
    factor: f64,
) -> Result<Solution, SolveError> {
    validate_scale_factor(factor)?;
    let mut realized = Vec::with_capacity(reference.labels.len());
    let mut requested = Vec::with_capacity(reference.labels.len());
    for &(label, extent) in &reference.labels {
        let domain = domain_of(reference, domains, label)?;
        if policy.scalable.contains(&domain) {
            let ideal = extent as f64 * factor;
            realized.push((label, rounded_extent(reference.name, label, ideal)?));
            requested.push((label, ideal));
        } else if policy.fixed.contains(&domain) {
            realized.push((label, extent));
            requested.push((label, extent as f64));
        } else {
            return Err(SolveError::UnknownDomain {
                case: reference.name,
                label,
                domain,
            });
        }
    }
    solution(
        reference,
        element_bytes,
        ExtentTarget::Scale(factor),
        realized,
        requested,
        |_, _| Ok(Difference::Scale),
    )
}

fn scale_solution(
    reference: &SitePlan,
    element_bytes: u64,
    factor: f64,
    target: ExtentTarget,
) -> Result<Solution, SolveError> {
    let mut realized = Vec::with_capacity(reference.labels.len());
    let mut requested = Vec::with_capacity(reference.labels.len());
    for &(label, extent) in &reference.labels {
        let ideal = extent as f64 * factor;
        realized.push((label, rounded_extent(reference.name, label, ideal)?));
        requested.push((label, ideal));
    }
    let by_reference: BTreeMap<u64, u64> = reference
        .labels
        .iter()
        .map(|&(_, extent)| extent)
        .zip(realized.iter().map(|&(_, extent)| extent))
        .collect();
    // INVARIANT: by_reference contains every reference label extent, and one
    // uniform factor gives the same rounded value wherever that extent occurs.
    let plan = reference
        .with_extents(|extent| {
            *by_reference
                .get(&extent)
                .expect("every reference label extent was scaled above")
        })
        .map_err(|problems| SolveError::Plan {
            case: reference.name,
            reason: problems.join("; "),
        })?;
    let storage = storage_numbers(&plan, element_bytes)?;
    Ok(Solution {
        target,
        plan,
        requested_extents: requested,
        storage,
        difference: Difference::Scale,
    })
}

fn rounded_extent(case: &'static str, label: char, requested: f64) -> Result<u64, SolveError> {
    if !requested.is_finite() {
        return Err(SolveError::Overflow {
            case,
            what: format!("extent {label} requested as {requested}"),
        });
    }
    let rounded = requested.round().max(1.0);
    if rounded >= i64::MAX as f64 || rounded > usize::MAX as f64 {
        return Err(SolveError::Overflow {
            case,
            what: format!("extent {label} requested as {requested}"),
        });
    }
    let extent = rounded as u64;
    usize::try_from(extent).map_err(|_| SolveError::Overflow {
        case,
        what: format!("extent {label} does not fit usize"),
    })?;
    Ok(extent)
}

fn transform_plan(reference: &SitePlan, realized: &[(char, u64)]) -> Result<SitePlan, SolveError> {
    if realized.len() != reference.labels.len()
        || realized
            .iter()
            .zip(&reference.labels)
            .any(|(&(a, _), &(b, _))| a != b)
    {
        return Err(SolveError::Plan {
            case: reference.name,
            reason: "the transformed labels differ from the reference labels".to_string(),
        });
    }
    let extents: BTreeMap<char, u64> = realized.iter().copied().collect();
    let at = |plan: &SitePlan, label: char| -> Result<u64, SolveError> {
        plan.labels
            .iter()
            .find(|&&(found, _)| found == label)
            .map(|&(_, extent)| extent)
            .ok_or_else(|| SolveError::Plan {
                case: plan.name,
                reason: format!("label {label} has no extent"),
            })
    };
    let operands: [Result<Option<PlannedOperand>, SolveError>; 3] = std::array::from_fn(|index| {
        reference.operands[index]
            .as_ref()
            .map(|operand| -> Result<PlannedOperand, SolveError> {
                let role = Role::ALL[index];
                let labels = reference.equation.text(role);
                let expected = labels
                    .chars()
                    .map(|label| at(reference, label))
                    .collect::<Result<Vec<_>, _>>()?;
                if operand.extents != expected {
                    return Err(SolveError::NotApplicable {
                        case: reference.name,
                        control: "extent transform",
                        reason: format!(
                            "{} operand extents follow a realized read order that the plan does not carry",
                            role.name()
                        ),
                    });
                }
                Ok(PlannedOperand {
                    tensor: operand.tensor,
                    view: operand.view,
                    extents: labels
                        .chars()
                        .map(|label| {
                            extents.get(&label).copied().ok_or_else(|| SolveError::Plan {
                                case: reference.name,
                                reason: format!("label {label} has no transformed extent"),
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                })
            })
            .transpose()
    });
    let operands = operands.into_iter().collect::<Result<Vec<_>, _>>()?;
    let operands: [Option<PlannedOperand>; 3] =
        operands.try_into().map_err(|_| SolveError::Plan {
            case: reference.name,
            reason: "a binary contraction does not have three roles".to_string(),
        })?;
    let numbers =
        Numbers::of(&reference.equation, realized).map_err(|reason| SolveError::Plan {
            case: reference.name,
            reason,
        })?;
    Ok(SitePlan {
        name: reference.name,
        equation: reference.equation,
        labels: realized.to_vec(),
        operands,
        numbers,
    })
}

fn solution(
    reference: &SitePlan,
    element_bytes: u64,
    target: ExtentTarget,
    realized: Vec<(char, u64)>,
    requested_extents: Vec<(char, f64)>,
    difference: impl FnOnce(&SitePlan, &Numbers) -> Result<Difference, SolveError>,
) -> Result<Solution, SolveError> {
    let plan = transform_plan(reference, &realized)?;
    let storage = storage_numbers(&plan, element_bytes)?;
    let difference = difference(&plan, &storage)?;
    Ok(Solution {
        target,
        plan,
        requested_extents,
        storage,
        difference,
    })
}

fn metric_difference(
    target: ExtentTarget,
    plan: &SitePlan,
    storage: &Numbers,
    requested: u64,
) -> Difference {
    match target {
        ExtentTarget::Work(_) => {
            Difference::Work(i128::from(plan.numbers.macs) - i128::from(requested))
        }
        ExtentTarget::Footprint(_) => {
            Difference::Footprint(i128::from(storage.footprint) - i128::from(requested))
        }
        _ => unreachable!("metric differences belong to work or footprint"),
    }
}

fn metric(target: ExtentTarget, solution: &Solution) -> u64 {
    match target {
        ExtentTarget::Work(_) => solution.plan.numbers.macs,
        ExtentTarget::Footprint(_) => solution.storage.footprint,
        _ => unreachable!("uniform search has a work or footprint target"),
    }
}

fn uniform_solution(
    reference: &SitePlan,
    domains: &[(char, &'static str)],
    policy: &DomainPolicy,
    element_bytes: u64,
    requested_target: u64,
    target: ExtentTarget,
) -> Result<Solution, SolveError> {
    if requested_target == 0 {
        return Err(SolveError::InvalidTarget {
            control: target.name(),
            reason: "the target must be positive".to_string(),
        });
    }
    for &(label, _) in &reference.labels {
        let domain = domain_of(reference, domains, label)?;
        if !policy.scalable.contains(&domain) && !policy.fixed.contains(&domain) {
            return Err(SolveError::UnknownDomain {
                case: reference.name,
                label,
                domain,
            });
        }
    }
    let scalable = reference
        .labels
        .iter()
        .filter(|&&(label, _)| {
            domain_of(reference, domains, label)
                .is_ok_and(|domain| policy.scalable.contains(&domain))
        })
        .count();
    let evaluate = |scale: f64| -> Result<Solution, SolveError> {
        let mut realized = Vec::with_capacity(reference.labels.len());
        let mut requested = Vec::with_capacity(reference.labels.len());
        for &(label, extent) in &reference.labels {
            let domain = domain_of(reference, domains, label)?;
            let ideal = if policy.scalable.contains(&domain) {
                extent as f64 * scale
            } else {
                extent as f64
            };
            realized.push((label, rounded_extent(reference.name, label, ideal)?));
            requested.push((label, ideal));
        }
        solution(
            reference,
            element_bytes,
            target,
            realized,
            requested,
            |plan, storage| Ok(metric_difference(target, plan, storage, requested_target)),
        )
    };
    let minimum = evaluate(0.0)?;
    let minimum_metric = metric(target, &minimum);
    if requested_target < minimum_metric || (scalable == 0 && requested_target != minimum_metric) {
        return Err(SolveError::Unsolvable {
            case: reference.name,
            control: target.name(),
            target: requested_target,
            minimum: minimum_metric,
            reason: if scalable == 0 {
                "the plan has no scalable domain".to_string()
            } else {
                "scalable extents cannot be smaller than one".to_string()
            },
        });
    }
    if requested_target == minimum_metric {
        return Ok(minimum);
    }

    let mut best = minimum;
    let reference_metric = match target {
        ExtentTarget::Work(_) => reference.numbers.macs,
        ExtentTarget::Footprint(_) => storage_numbers(reference, element_bytes)?.footprint,
        _ => unreachable!("uniform search has a work or footprint target"),
    };
    if reference_metric == 0 {
        return Err(SolveError::Unsolvable {
            case: reference.name,
            control: target.name(),
            target: requested_target,
            minimum: minimum_metric,
            reason: "the reference metric is zero".to_string(),
        });
    }
    let initial = (requested_target as f64 / reference_metric as f64)
        .powf(1.0 / scalable as f64)
        .max(f64::MIN_POSITIVE);
    if let Ok(candidate) = evaluate(initial) {
        if consider(&mut best, candidate, requested_target, target) {
            return Ok(best);
        }
    }

    let mut low = 0.0;
    let mut high = initial;
    for _ in 0..128 {
        match evaluate(high) {
            Ok(candidate) => {
                let value = metric(target, &candidate);
                if consider(&mut best, candidate, requested_target, target) {
                    return Ok(best);
                }
                if value >= requested_target {
                    break;
                }
                low = high;
            }
            Err(_) => break,
        }
        high *= 2.0;
        if !high.is_finite() {
            break;
        }
    }
    for _ in 0..128 {
        let middle = low + (high - low) / 2.0;
        if middle == low || middle == high {
            break;
        }
        match evaluate(middle) {
            Ok(candidate) => {
                let value = metric(target, &candidate);
                if consider(&mut best, candidate, requested_target, target) {
                    return Ok(best);
                }
                if value < requested_target {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            Err(_) => high = middle,
        }
    }
    consider(&mut best, evaluate(low)?, requested_target, target);
    if let Ok(candidate) = evaluate(high) {
        consider(&mut best, candidate, requested_target, target);
    }
    Ok(best)
}

/// Returns whether the candidate is exact. Ties keep the lexicographically
/// smallest realized label/extent vector.
fn consider(
    best: &mut Solution,
    candidate: Solution,
    requested: u64,
    target: ExtentTarget,
) -> bool {
    let distance =
        |solution: &Solution| (i128::from(metric(target, solution)) - i128::from(requested)).abs();
    let candidate_distance = distance(&candidate);
    if candidate_distance < distance(best)
        || (candidate_distance == distance(best) && candidate.plan.labels < best.plan.labels)
    {
        *best = candidate;
        if candidate_distance == 0 {
            return true;
        }
    }
    candidate_distance == 0
}

fn domain_of(
    reference: &SitePlan,
    domains: &[(char, &'static str)],
    label: char,
) -> Result<&'static str, SolveError> {
    domains
        .iter()
        .find(|&&(found, _)| found == label)
        .map(|&(_, domain)| domain)
        .ok_or(SolveError::NotApplicable {
            case: reference.name,
            control: "extent transform",
            reason: format!("label {label} has no declared domain"),
        })
}

fn aspect_solution(
    reference: &SitePlan,
    domains: &[(char, &'static str)],
    policy: &DomainPolicy,
    element_bytes: u64,
    ratio: f64,
    target: ExtentTarget,
) -> Result<Solution, SolveError> {
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(SolveError::InvalidTarget {
            control: "aspect",
            reason: format!("ratio {ratio} is not positive and finite"),
        });
    }
    let declared = reference
        .labels
        .iter()
        .map(|&(label, extent)| {
            domain_of(reference, domains, label).map(|domain| (label, extent, domain))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut occupied_power = 0u32;
    let mut virtual_power = 0u32;
    let mut other = 1u64;
    for &(_, extent, domain) in &declared {
        if domain == policy.occupied {
            occupied_power += 1;
        } else if domain == policy.virtual_ {
            virtual_power += 1;
        } else {
            other = other
                .checked_mul(extent)
                .ok_or_else(|| SolveError::Overflow {
                    case: reference.name,
                    what: "non-aspect extent product".to_string(),
                })?;
        }
    }
    if occupied_power == 0 || virtual_power == 0 {
        return Err(SolveError::MissingRole {
            case: reference.name,
            occupied: policy.occupied,
            virtual_: policy.virtual_,
        });
    }
    let work = reference.numbers.macs;
    let power = occupied_power + virtual_power;
    let occupied_ideal =
        (work as f64 / (other as f64 * ratio.powf(virtual_power as f64))).powf(1.0 / power as f64);
    let virtual_ideal = ratio * occupied_ideal;
    if !occupied_ideal.is_finite() || !virtual_ideal.is_finite() {
        return Err(SolveError::Overflow {
            case: reference.name,
            what: "continuous aspect point".to_string(),
        });
    }

    let mut best: Option<(Solution, f64, f64, u64, u64)> = None;
    let mut first_error = None;
    let mut occupied_candidates = integer_neighbours(occupied_ideal);
    if let Some(&(_, reference_o, _)) = declared
        .iter()
        .find(|&&(_, _, domain)| domain == policy.occupied)
    {
        occupied_candidates.push(reference_o);
    }
    occupied_candidates.sort_unstable();
    occupied_candidates.dedup();
    for occupied in occupied_candidates {
        let Some(occupied_factor) = checked_pow(occupied, occupied_power) else {
            continue;
        };
        let Some(denominator) = other.checked_mul(occupied_factor) else {
            continue;
        };
        let equal_work_v = (work as f64 / denominator as f64).powf(1.0 / virtual_power as f64);
        let mut virtual_candidates = integer_neighbours(ratio * occupied as f64);
        virtual_candidates.extend(integer_neighbours(equal_work_v));
        virtual_candidates.sort_unstable();
        virtual_candidates.dedup();
        for virtual_ in virtual_candidates {
            let realized: Vec<(char, u64)> = declared
                .iter()
                .map(|&(label, extent, domain)| {
                    let extent = if domain == policy.occupied {
                        occupied
                    } else if domain == policy.virtual_ {
                        virtual_
                    } else {
                        extent
                    };
                    (label, extent)
                })
                .collect();
            let requested = declared
                .iter()
                .map(|&(label, extent, domain)| {
                    let ideal = if domain == policy.occupied {
                        occupied_ideal
                    } else if domain == policy.virtual_ {
                        virtual_ideal
                    } else {
                        extent as f64
                    };
                    (label, ideal)
                })
                .collect();
            let candidate = match solution(
                reference,
                element_bytes,
                target,
                realized,
                requested,
                |plan, _| {
                    let extent_of = |wanted: &'static str| {
                        plan.labels
                            .iter()
                            .find_map(|&(label, extent)| {
                                domain_of(reference, domains, label)
                                    .ok()
                                    .filter(|domain| *domain == wanted)
                                    .map(|_| extent)
                            })
                            .ok_or(SolveError::MissingRole {
                                case: reference.name,
                                occupied: policy.occupied,
                                virtual_: policy.virtual_,
                            })
                    };
                    let occupied_extent = extent_of(policy.occupied)?;
                    let virtual_extent = extent_of(policy.virtual_)?;
                    Ok(Difference::Aspect {
                        ratio: virtual_extent as f64 / occupied_extent as f64 - ratio,
                        work: i128::from(plan.numbers.macs) - i128::from(work),
                    })
                },
            ) {
                Ok(candidate) => candidate,
                Err(error) => {
                    first_error.get_or_insert(error);
                    continue;
                }
            };
            let realized_ratio = virtual_ as f64 / occupied as f64;
            let ratio_error = (realized_ratio - ratio).abs() / ratio;
            let work_error = (i128::from(candidate.plan.numbers.macs) - i128::from(work)).abs()
                as f64
                / work as f64;
            let score = ratio_error.max(work_error);
            let total = ratio_error + work_error;
            let replace =
                best.as_ref()
                    .is_none_or(|(_, best_score, best_total, best_o, best_v)| {
                        score.total_cmp(best_score).is_lt()
                            || (score == *best_score
                                && (total < *best_total
                                    || (total == *best_total
                                        && (occupied, virtual_) < (*best_o, *best_v))))
                    });
            if replace {
                best = Some((candidate, score, total, occupied, virtual_));
            }
        }
    }
    match best {
        Some((solution, ..)) => Ok(solution),
        None => Err(first_error.unwrap_or_else(|| SolveError::Overflow {
            case: reference.name,
            what: "no representable integer aspect candidate".to_string(),
        })),
    }
}

fn checked_pow(base: u64, power: u32) -> Option<u64> {
    (0..power).try_fold(1u64, |value, _| value.checked_mul(base))
}

fn integer_neighbours(ideal: f64) -> Vec<u64> {
    let mut out = vec![1];
    for requested in [ideal.floor(), ideal.ceil()] {
        if !requested.is_finite() || requested < 1.0 || requested >= i64::MAX as f64 {
            continue;
        }
        let center = requested as u64;
        if usize::try_from(center).is_err() {
            continue;
        }
        out.push(center);
        if center > 1 {
            out.push(center - 1);
        }
        if let Some(next) = center.checked_add(1) {
            if next < i64::MAX as u64 && usize::try_from(next).is_ok() {
                out.push(next);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

#[cfg(test)]
mod tests;
