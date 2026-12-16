use super::*;

#[test]
fn there_is_no_static_fixed_family_corpus() {
    assert!(
        corpus().is_empty(),
        "the seed manifest is the only active corpus"
    );
}

#[test]
fn generic_layout_types_keep_their_storage_semantics() {
    let case = Case {
        name: "layout",
        group: "layout",
        c: "ij",
        a: "ik",
        b: "kj",
        extents: &KNOWN_VALUE_EXTENTS,
        family: Family::Spatial,
        doms: doms!['i': O, 'j': V, 'k': O],
    };
    let sized = size_case_stressed(&case, 0.0, Stress::None);
    assert_eq!(sized.elems_a(), 4);
    assert_eq!(sized.elems_b(), 6);
    assert_eq!(sized.elems_c(), 6);
    assert_eq!(sized.macs(), 12);
    assert_eq!(sized.la.strides(), &[1, 2]);
    assert_eq!(sized.lb.strides(), &[1, 2]);
    assert_eq!(sized.lc.strides(), &[1, 2]);
}
