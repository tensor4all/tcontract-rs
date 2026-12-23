use super::{base_order, Control, ControlError, LayoutRequest, ZQC_POLICY};
use crate::corpus::{Case, Extents, Family};
use crate::layout::LayoutOrder;
use std::collections::BTreeSet;

use tcontract_bench::seed::generator::DType;
use tcontract_bench::seed::manifest::SeedManifest;
use tcontract_bench::seed::solver::ExtentTarget;

static NONE: Extents = Extents { o: 0, v: 0, k: 0.0 };

fn case(a: &'static str, b: &'static str, c: &'static str) -> Case {
    Case {
        name: "synthetic/layout",
        group: "test",
        c,
        a,
        b,
        extents: &NONE,
        family: Family::Spatial,
        doms: &[],
    }
}

#[test]
fn legacy_l2_is_the_scale_and_reverse_b_frontend() {
    let control = Control::legacy(0.5);
    assert_eq!(control.extent_target(), Some(ExtentTarget::Scale(0.5)));
    assert!(control.is_legacy());
    assert_eq!(control.target(), "0.5");
    assert_eq!(Control::parse("work=24").unwrap().target(), "24");
    assert_eq!(Control::parse("mem=4096").unwrap().target(), "4096");
    assert_eq!(Control::parse("ov=2.5").unwrap().target(), "2.5");
    assert!(Control::parse("layout=reverse").is_ok());
    assert!(Control::parse("dtype=c64").is_ok());
    assert!(Control::parse("random").is_err());
    assert!(Control::parse("ftz=on").is_err());
}

#[test]
fn base_is_only_a_fixed_extent_input_of_layout_or_dtype() {
    let mut control = Control::parse("layout=reverse").unwrap();
    control
        .set_base(ExtentTarget::Work(100))
        .expect("a layout base");
    assert_eq!(control.extent_target(), Some(ExtentTarget::Work(100)));
    assert_eq!(control.base_evidence(), "work=100");
    assert!(Control::parse("work=100")
        .unwrap()
        .set_base(ExtentTarget::Scale(0.5))
        .is_err());
}

#[test]
fn base_and_legacy_reverse_b_are_absolute_layout_orders() {
    let case = case("ij", "jk", "ik");
    let base = base_order(&case);
    assert_eq!(base.a, [1, 0]);
    assert_eq!(base.b, [1, 0]);
    assert_eq!(base.c, [1, 0]);

    let legacy = LayoutRequest::ReverseB.resolve(&case).unwrap();
    assert_eq!(legacy.a, base.a);
    assert_eq!(legacy.b, [0, 1]);
    assert_eq!(legacy.c, base.c);
    assert_eq!(legacy.tag(&case), "A=ji;B=jk;C=ki");

    let reversed = LayoutRequest::Reverse.resolve(&case).unwrap();
    assert_eq!(reversed, LayoutOrder::base(&case));
    assert!(reversed.is_valid(&case));
}

#[test]
fn explicit_per_operand_orders_validate_every_permutation() {
    let case = case("ij", "jk", "ik");
    let explicit = LayoutRequest::parse("a=ij;b=kj;c=ki").unwrap();
    let order = explicit.resolve(&case).unwrap();
    assert_eq!(order.a, [0, 1]);
    assert_eq!(order.b, [1, 0]);
    assert_eq!(order.c, [1, 0]);
    assert_eq!(order.tag(&case), "A=ij;B=kj;C=ki");

    for invalid in [
        "a=ii;b=jk;c=ik",
        "a=ix;b=jk;c=ik",
        "a=i;b=jk;c=ik",
        "a=ijX;b=jk;c=ik",
    ] {
        let error = LayoutRequest::parse(invalid)
            .unwrap()
            .resolve(&case)
            .expect_err("not a per-operand permutation");
        assert!(matches!(error, ControlError::InvalidLayout { .. }));
    }
}

#[test]
fn grouped_and_canonical_report_an_unclassifiable_case() {
    let batched = case("pik", "pjk", "pij");
    for request in [LayoutRequest::Grouped(0), LayoutRequest::Canonical] {
        let error = request
            .resolve(&batched)
            .expect_err("the batch axis has no m/n/k role");
        assert!(matches!(error, ControlError::NotApplicable { .. }));
        assert!(error.to_string().contains("m/n/k"), "{error}");
    }

    let ordinary = case("ik", "kj", "ij");
    assert!(LayoutRequest::Canonical.resolve(&ordinary).is_ok());
    assert!(LayoutRequest::Grouped(0).resolve(&ordinary).is_ok());
    assert!(LayoutRequest::Grouped(99).resolve(&ordinary).is_err());
}

#[test]
fn scalar_and_vector_axes_keep_valid_identity_orders() {
    for (a, b, c) in [("i", "i", ""), ("i", "j", "ij")] {
        let case = case(a, b, c);
        for request in [LayoutRequest::Base, LayoutRequest::Interleaved] {
            let order = request.resolve(&case).unwrap();
            assert!(order.is_valid(&case));
            assert_eq!(order.c.len(), c.len());
        }
    }
}

#[test]
fn named_layouts_are_relative_to_the_zqcbench_base() {
    let manifest = SeedManifest::corpus();
    let row = manifest
        .rows
        .iter()
        .find(|row| row.name() == "pbc_r_ri_gdf_hf_corpus/coulomb.matrix")
        .unwrap();
    let case = crate::l1::call::row_case(row);
    let requests = [
        LayoutRequest::Base,
        LayoutRequest::Reverse,
        LayoutRequest::Interleaved,
        LayoutRequest::Grouped(0),
        LayoutRequest::Canonical,
    ];
    let orders: Vec<LayoutOrder> = requests
        .iter()
        .map(|request| request.resolve(&case).unwrap())
        .collect();
    let tags: BTreeSet<String> = orders.iter().map(|order| order.tag(&case)).collect();
    assert_eq!(tags.len(), 5, "{tags:?}");
    assert_eq!(orders[0].tag(&case), "A=P;B=vuPr;C=vur");
    assert_eq!(orders[1].tag(&case), "A=P;B=rPuv;C=ruv");
    assert_eq!(orders[2].tag(&case), "A=P;B=uPrv;C=urv");
    assert_eq!(orders[3].tag(&case), "A=P;B=vPru;C=vur");
    assert_eq!(orders[4].tag(&case), "A=P;B=uvPr;C=vur");
}

#[test]
fn duplicate_named_layouts_are_explicit_without_dropping_the_request() {
    let manifest = SeedManifest::corpus();
    for name in [
        "pbc_r_ri_bse_corpus/screened.left",
        "complex_ri_ghf_gks_corpus/coulomb.metric",
    ] {
        let row = manifest.rows.iter().find(|row| row.name() == name).unwrap();
        let case = crate::l1::call::row_case(row);
        let request = LayoutRequest::Grouped(7);
        let order = request.resolve(&case).unwrap();
        assert_eq!(order, base_order(&case), "{name}");
        assert_eq!(request.relation(&order, &case), "same_as_base");
    }

    let row = manifest
        .rows
        .iter()
        .find(|row| row.name() == "complex_ri_ghf_gks_corpus/coulomb.metric")
        .unwrap();
    let case = crate::l1::call::row_case(row);
    let interleaved = LayoutRequest::Interleaved;
    let order = interleaved.resolve(&case).unwrap();
    assert_eq!(interleaved.relation(&order, &case), "duplicate_of:reverse");
    let reverse = LayoutRequest::Reverse;
    let order = reverse.resolve(&case).unwrap();
    assert_eq!(reverse.relation(&order, &case), "distinct");

    let row = manifest
        .rows
        .iter()
        .find(|row| row.name() == "pbc_r_ri_gdf_hf_corpus/coulomb.matrix")
        .unwrap();
    let case = crate::l1::call::row_case(row);
    let canonical = LayoutRequest::Canonical;
    let order = canonical.resolve(&case).unwrap();
    assert_eq!(canonical.relation(&order, &case), "distinct");
    let grouped = LayoutRequest::Grouped(7);
    let order = grouped.resolve(&case).unwrap();
    assert_eq!(grouped.relation(&order, &case), "duplicate_of:canonical");
}

#[test]
fn dtype_names_and_domain_roles_are_explicit() {
    let control = Control::parse("dtype=f64").unwrap();
    assert_eq!(control.dtype, Some(DType::F64));
    assert_eq!(control.dtype_name(), Some("f64"));
    assert_eq!(ZQC_POLICY.occupied, "o");
    assert_eq!(ZQC_POLICY.virtual_, "v");
    assert_eq!(ZQC_POLICY.auxiliary, "naux");
    assert_eq!(ZQC_POLICY.momentum, "nk");
}
