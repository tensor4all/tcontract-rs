use std::collections::BTreeSet;

use super::*;
use crate::seed::manifest::SpecScope;
use crate::seed::static_corpus as statics;

/// `check_accepted` holds the accepted counts of the corpus.
#[test]
fn the_accepted_counts_pin_the_reference_table() {
    let manifest = SeedManifest::corpus();
    manifest.check_accepted().expect("accepted");
}

/// Every row's numbers are derived from its equation, domains and
/// extents, and their digest is the accepted one; the peak counts the
/// output's storage twice.
#[test]
fn the_derived_numbers_are_the_accepted_ones() {
    let manifest = SeedManifest::corpus();
    assert_eq!(
        manifest.row_integers_sha256(),
        "1878270a6618c97fd83a623fe796ffdb0d5fc9d7c4ed3fdede7634e7159a1513",
        "every derived integer, rows in order"
    );
    for row in &manifest.rows {
        assert_eq!(
            row.numbers.peak,
            row.numbers.footprint + row.numbers.operand_bytes[2],
            "{}",
            row.name()
        );
    }
    let trace = manifest
        .rows
        .iter()
        .find(|row| row.name().ends_with("/energy.trace"))
        .unwrap();
    assert!(trace.equation.scalar());
    assert_eq!(trace.numbers.operand_bytes[2], 16);
    assert_eq!(trace.operands[2], None);
}

/// The compiled-in corpus source is the pinned commit and manifest.
#[test]
fn the_corpus_source_is_the_pinned_commit_and_manifest() {
    assert_eq!(
        statics::CORPUS_SOURCE_COMMIT,
        crate::seed::vendored::source_commit().expect("the README names its commit")
    );
    assert_eq!(
        statics::CORPUS_SOURCE_SHA256,
        "f8d3538622a9fdb21a5e921b91061a57b71057dfee955de7b7acb271312e5d34"
    );
}

/// The scope tables are shared by exact bits: the registry holds 97
/// distinct ones, no two alike, every tensor names one, and every
/// tensor's table builds a valid scope.
#[test]
fn the_scope_tables_are_deduplicated_by_their_exact_bits() {
    let pattern = |scope: &SpecScope| {
        (
            scope.zero_bits,
            scope.im_bits,
            scope.exactly_real,
            scope.quantiles.map(|bits| bits.to_vec()),
        )
    };
    assert_eq!(statics::SCOPES.len(), 97);
    let mut patterns = BTreeSet::new();
    for scope in statics::SCOPES {
        assert!(
            patterns.insert(pattern(scope)),
            "two scope tables hold one bit pattern"
        );
    }
    let mut used = BTreeSet::new();
    for tensor in statics::TENSORS {
        assert!(
            tensor.scope < statics::SCOPES.len(),
            "{}: scope {}",
            tensor.id,
            tensor.scope
        );
        used.insert(pattern(&statics::SCOPES[tensor.scope]));
    }
    assert_eq!(
        used.len(),
        statics::SCOPES.len(),
        "a scope table is named by no tensor"
    );
    for (id, tensor) in &SeedManifest::corpus().tensors {
        let spec = tensor.scope_spec().expect(id);
        assert_eq!(
            spec.exactly_real,
            tensor.structure == Structure::ExactlyReal,
            "{id}: the structure and the scope table's exactly_real"
        );
    }
}
