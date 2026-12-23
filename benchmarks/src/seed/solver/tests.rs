use super::{solve, solve_legacy_scale, Difference, DomainPolicy, ExtentTarget, SolveError};
use crate::seed::manifest::{Equation, Numbers, PlannedOperand, Role, SitePlan, View};

const POLICY: DomainPolicy = DomainPolicy {
    occupied: "o",
    virtual_: "v",
    auxiliary: "naux",
    momentum: "nk",
    scalable: &["o", "v", "ao", "nso", "naux", "nk"],
    fixed: &["component"],
};

fn operand(tensor: &'static str, view: Option<View>, extents: &[u64]) -> Option<PlannedOperand> {
    Some(PlannedOperand {
        tensor,
        view,
        extents: extents.to_vec(),
    })
}

fn plan_of(
    equation_text: &'static str,
    extents: &[(char, u64)],
    operands: [Option<PlannedOperand>; 3],
) -> SitePlan {
    let equation = Equation::split(equation_text).expect("a synthetic equation");
    let labels = [Role::C, Role::A, Role::B]
        .into_iter()
        .flat_map(|role| equation.text(role).chars())
        .filter_map(|label| extents.iter().find(|&&(found, _)| found == label).copied())
        .fold(Vec::new(), |mut labels, (label, extent)| {
            if !labels.iter().any(|&(seen, _)| seen == label) {
                labels.push((label, extent));
            }
            labels
        });
    let numbers = Numbers::of(&equation, &labels).expect("synthetic plan numbers");
    SitePlan {
        name: "synthetic/control",
        equation,
        labels,
        operands,
        numbers,
    }
}

fn dense_plan() -> SitePlan {
    plan_of(
        "iP,aP->ia",
        &[('i', 2), ('a', 8), ('P', 3)],
        [
            operand("a", None, &[2, 3]),
            operand("b", None, &[8, 3]),
            None,
        ],
    )
}

fn domains(labels: &'static [(char, &'static str)]) -> Vec<(char, &'static str)> {
    labels.to_vec()
}

fn dense_domains() -> Vec<(char, &'static str)> {
    domains(&[('i', "o"), ('a', "v"), ('P', "naux")])
}

#[test]
fn legacy_scale_scales_fixed_components_and_preserves_plan() {
    let mut plan = plan_of(
        "ix,xi->",
        &[('i', 2), ('x', 3)],
        [
            operand("a", None, &[2, 3]),
            operand("b", None, &[3, 2]),
            None,
        ],
    );
    plan.operands[1] = operand("b", Some(View::Conj), &[3, 2]);
    let solved = solve_legacy_scale(&plan, 16, 0.5).expect("legacy scale");
    assert_eq!(solved.plan.labels, [('i', 1), ('x', 2)]);
    assert_eq!(solved.plan.operands[0].as_ref().unwrap().extents, [1, 2]);
    assert_eq!(solved.plan.operands[1].as_ref().unwrap().extents, [2, 1]);
    assert_eq!(solved.plan.operands[1].as_ref().unwrap().tensor, "b");
    assert_eq!(
        solved.plan.operands[1].as_ref().unwrap().view,
        Some(View::Conj)
    );
    assert_eq!(solved.plan.equation, plan.equation);
    assert_eq!(solved.requested_extents, [('i', 1.0), ('x', 1.5)]);
    assert!(matches!(solved.difference, Difference::Scale));
}

#[test]
fn new_scale_respects_the_domain_policy() {
    let plan = plan_of(
        "ix,xi->",
        &[('i', 2), ('x', 3)],
        [
            operand("a", None, &[2, 3]),
            operand("b", None, &[3, 2]),
            None,
        ],
    );
    let solved = solve(
        &plan,
        &domains(&[('i', "o"), ('x', "component")]),
        &POLICY,
        16,
        ExtentTarget::Scale(0.5),
    )
    .expect("policy-aware scale");
    assert_eq!(solved.plan.labels, [('i', 1), ('x', 3)]);
}

#[test]
fn new_scale_rejects_an_unknown_domain() {
    let error = solve(
        &dense_plan(),
        &domains(&[('i', "o"), ('a', "unclassified"), ('P', "naux")]),
        &POLICY,
        16,
        ExtentTarget::Scale(0.5),
    )
    .expect_err("scale must not guess an unclassified domain");
    assert!(matches!(
        error,
        SolveError::UnknownDomain {
            label: 'a',
            domain: "unclassified",
            ..
        }
    ));
}

#[test]
fn work_and_footprint_share_a_transform_but_not_a_target() {
    let plan = plan_of(
        "ij,j->i",
        &[('i', 2), ('j', 3)],
        [operand("a", None, &[2, 3]), operand("b", None, &[3]), None],
    );
    let domains = domains(&[('i', "o"), ('j', "v")]);
    let work = solve(&plan, &domains, &POLICY, 16, ExtentTarget::Work(24)).expect("work");
    assert_eq!(work.plan.labels, [('i', 4), ('j', 6)]);
    assert_eq!(work.plan.numbers.macs, 24);
    assert_eq!(work.difference, Difference::Work(0));

    let footprint = solve(
        &plan,
        &domains,
        &POLICY,
        16,
        ExtentTarget::Footprint(work.plan.numbers.footprint),
    )
    .expect("footprint");
    assert_eq!(footprint.plan.labels, work.plan.labels);
    assert_eq!(footprint.difference, Difference::Footprint(0));
    assert_eq!(footprint.plan.numbers.macs, 24);
    assert_eq!(work.target.name(), "work");
    assert_eq!(footprint.target.name(), "footprint");
}

#[test]
fn approximate_work_records_the_signed_difference() {
    let plan = plan_of(
        "ij,j->i",
        &[('i', 2), ('j', 3)],
        [operand("a", None, &[2, 3]), operand("b", None, &[3]), None],
    );
    let solved = solve(
        &plan,
        &domains(&[('i', "o"), ('j', "v")]),
        &POLICY,
        16,
        ExtentTarget::Work(7),
    )
    .expect("an integer approximation");
    let Difference::Work(difference) = solved.difference else {
        panic!("work difference")
    };
    assert_eq!(
        difference,
        i128::from(solved.plan.numbers.macs) - 7,
        "the signed realized-minus-requested difference"
    );
    assert_ne!(difference, 0, "7 is not a product near the reference");
    assert_eq!(solved.plan.numbers.macs, 6);
}

#[test]
fn work_below_the_fixed_extent_minimum_is_unsolvable() {
    let plan = plan_of(
        "ix,xi->",
        &[('i', 2), ('x', 3)],
        [
            operand("a", None, &[2, 3]),
            operand("b", None, &[3, 2]),
            None,
        ],
    );
    let error = solve(
        &plan,
        &domains(&[('i', "o"), ('x', "component")]),
        &POLICY,
        16,
        ExtentTarget::Work(1),
    )
    .expect_err("fixed component three cannot shrink to work one");
    assert!(matches!(
        error,
        SolveError::Unsolvable {
            minimum: 3,
            target: 1,
            ..
        }
    ));
}

#[test]
fn aspect_hits_equal_work_and_keeps_naux_fixed() {
    let solved = solve(
        &dense_plan(),
        &dense_domains(),
        &POLICY,
        16,
        ExtentTarget::Aspect { ratio: 1.0 },
    )
    .expect("aspect");
    assert_eq!(solved.plan.labels, [('i', 4), ('a', 4), ('P', 3)]);
    assert_eq!(solved.plan.numbers.macs, dense_plan().numbers.macs);
    assert_eq!(
        solved.difference,
        Difference::Aspect {
            ratio: 0.0,
            work: 0,
        }
    );
}

#[test]
fn aspect_requires_explicit_occupied_and_virtual_roles() {
    let plan = plan_of(
        "PQ,Q->P",
        &[('P', 4), ('Q', 3)],
        [operand("a", None, &[4, 3]), operand("b", None, &[3]), None],
    );
    let error = solve(
        &plan,
        &domains(&[('P', "naux"), ('Q', "naux")]),
        &POLICY,
        16,
        ExtentTarget::Aspect { ratio: 2.0 },
    )
    .expect_err("no occupied or virtual role");
    assert!(matches!(error, SolveError::MissingRole { .. }));
}

#[test]
fn an_unknown_uniform_domain_is_not_guessed() {
    let error = solve(
        &dense_plan(),
        &domains(&[('i', "occupied_guess"), ('a', "v"), ('P', "naux")]),
        &POLICY,
        16,
        ExtentTarget::Work(96),
    )
    .expect_err("the domain is not in the explicit policy");
    assert!(matches!(
        error,
        SolveError::UnknownDomain {
            label: 'i',
            domain: "occupied_guess",
            ..
        }
    ));
}

#[test]
fn route_specific_operand_order_is_not_reinterpreted() {
    let mut plan = dense_plan();
    plan.operands[0] = operand("a", None, &[3, 2]);
    let error = solve(&plan, &dense_domains(), &POLICY, 16, ExtentTarget::Work(96))
        .expect_err("the plan does not carry the realized read labels");
    assert!(matches!(error, SolveError::NotApplicable { .. }));
}

#[test]
fn scale_overflow_is_a_typed_error_not_a_saturating_cast() {
    let error = solve(
        &dense_plan(),
        &dense_domains(),
        &POLICY,
        16,
        ExtentTarget::Scale(u64::MAX as f64),
    )
    .expect_err("the extents exceed u64");
    assert!(matches!(error, SolveError::Overflow { .. }));
}

#[test]
fn footprint_search_and_difference_use_the_selected_storage_width() {
    let plan = plan_of(
        "PQ,Q->P",
        &[('P', 4), ('Q', 3)],
        [operand("a", None, &[4, 3]), operand("b", None, &[3]), None],
    );
    let solved = solve(
        &plan,
        &domains(&[('P', "naux"), ('Q', "naux")]),
        &POLICY,
        8,
        ExtentTarget::Footprint(152),
    )
    .expect("the reference point in f64 bytes");
    assert_eq!(solved.plan.labels, [('P', 4), ('Q', 3)]);
    assert_eq!(solved.plan.numbers.footprint, 304, "canonical c64 numbers");
    assert_eq!(solved.storage.footprint, 152, "selected f64 footprint");
    assert_eq!(solved.difference, Difference::Footprint(0));
    assert_eq!(solved.intensity(), 12.0 / 152.0);
}

#[test]
fn an_overflowing_initial_work_seed_still_searches_for_a_realizable_point() {
    let plan = plan_of(
        "i,i->",
        &[('i', 1)],
        [operand("a", None, &[1]), operand("b", None, &[1]), None],
    );
    let solved = solve(
        &plan,
        &domains(&[('i', "o")]),
        &POLICY,
        16,
        ExtentTarget::Work(u64::MAX),
    )
    .expect("the search can step below an overflowing initial seed");
    assert!(solved.plan.labels[0].1 > 1);
    assert_eq!(
        solved.difference,
        Difference::Work(i128::from(solved.plan.numbers.macs) - i128::from(u64::MAX))
    );
}
