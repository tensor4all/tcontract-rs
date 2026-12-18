use super::*;

/// The L2 transformation of a reference plan is the row's own `at` at
/// the scaled extents -- for an ordinary row and a realized one: the
/// labels, the per-operand extents (a realized parent's, not a row
/// operand declaration's) and the numbers all agree, and the equation
/// and name stay the reference plan's.  A scale whose numbers cannot
/// fit is refused with the derivation's words, not a panic.
#[test]
fn a_transformed_l2_plan_equals_the_row_at_plan() {
    let manifest = SeedManifest::corpus();
    let scale = |extent: u64| extent / 2 + 1;
    for name in [
        "pbc_r_ri_gdf_hf_corpus/exchange.matrix",
        "pbc_rccsd_corpus/tau.t1_outer",
    ] {
        let (index, row) = manifest
            .rows
            .iter()
            .enumerate()
            .find(|(_, row)| row.name() == name)
            .expect("a row of the manifest");
        let base = &manifest.systems[&row.system];
        let want = row
            .at(|domain| base.get(domain).map(|&extent| scale(extent)))
            .expect("the scaled plan");
        let reference = manifest.plan(index).expect("the reference plan");
        let got = reference.with_extents(scale).expect("the transformed plan");
        assert_eq!(got, want, "{name}");
        assert_eq!(got.equation, reference.equation, "{name}");
        assert_ne!(
            got.numbers.footprint, reference.numbers.footprint,
            "{name}: the numbers scale with the labels"
        );
    }

    let (index, row) = manifest
        .rows
        .iter()
        .enumerate()
        .find(|(_, row)| row.name() == "pbc_r_ri_gdf_hf_corpus/exchange.matrix")
        .expect("a row of the manifest");
    let reference = manifest.plan(index).expect("the reference plan");
    let error = reference
        .with_extents(|_| u64::MAX)
        .expect_err("the scaled numbers do not fit");
    let want = row
        .at(|_| Some(u64::MAX))
        .expect_err("`at` refuses the same");
    assert_eq!(error, want);
}
