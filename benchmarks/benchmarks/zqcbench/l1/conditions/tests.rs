use super::{validate, Applicability, DTypeApplicability, CONDITIONS, CONDITION_SCHEMA};
use crate::l1::control::ControlKind;
use tcontract_bench::seed::manifest::SeedManifest;
use tcontract_bench::seed::solver::NauxPolicy;

#[test]
fn the_candidate_table_is_small_versioned_and_mechanically_applicable() {
    assert_eq!(CONDITION_SCHEMA, "zqcbench-l2-conditions/1");
    validate(SeedManifest::corpus()).expect("candidate fixtures realize their declarations");
    assert_eq!(
        CONDITIONS.len(),
        6,
        "five controls plus the alias layout fixture"
    );
    for control in [
        ControlKind::Work,
        ControlKind::Footprint,
        ControlKind::Aspect,
        ControlKind::Layout,
        ControlKind::DType,
    ] {
        assert!(CONDITIONS
            .iter()
            .any(|condition| condition.control == control));
    }
    assert!(CONDITIONS
        .iter()
        .all(|condition| condition.threads == [1, 4, 8]));
    assert!(CONDITIONS
        .iter()
        .all(|condition| !condition.candidate_probes.is_empty()));
    assert!(CONDITIONS
        .iter()
        .all(|condition| !condition.rationale.is_empty()));
}

#[test]
fn scientific_policies_are_explicit_not_inferred() {
    let aspect = CONDITIONS
        .iter()
        .find(|condition| condition.control == ControlKind::Aspect)
        .unwrap();
    assert_eq!(aspect.applicability, Applicability::AspectRoles);
    assert_eq!(aspect.aspect_naux, Some(NauxPolicy::Fixed));
    let dtype = CONDITIONS
        .iter()
        .find(|condition| condition.control == ControlKind::DType)
        .unwrap();
    assert_eq!(dtype.applicability, Applicability::ExactlyReal);
    assert_eq!(dtype.dtype, DTypeApplicability::ExactlyRealPair);
}
