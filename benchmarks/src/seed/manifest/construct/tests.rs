use super::*;

/// The seed-gen path -- a tensor looked up in the shared registry, its
/// scope table prepared, its request's extent arithmetic -- constructs
/// no rows and no row numbers: it works from
/// [`SeedManifest::tensor_registry`] alone.  The counter is
/// thread-local, so the count on this thread moves only when this
/// thread constructs the rows.
#[test]
fn the_seed_gen_path_constructs_no_rows() {
    let before = rows_constructions_on_this_thread();
    let registry = SeedManifest::tensor_registry();
    assert_eq!(registry.tensors.len(), 121);
    let tensor = registry.tensors.get("ghf:v_inv").expect("a tensor");
    let spec = tensor.scope_spec().expect("the tensor's scope");
    let request = crate::seed::generator::TensorRequest::new("ghf:v_inv", &tensor.extents, &spec);
    let total = request.total().expect("the request totals");
    assert_eq!(total, 220_900, "the reference elements of ghf:v_inv");
    assert_eq!(
        rows_constructions_on_this_thread(),
        before,
        "the seed-gen path constructed rows or row numbers"
    );
}

/// `corpus_rows` is the one construction of the 70 rows and their
/// derived numbers, from the shared registry; `SeedManifest::corpus`
/// composes it with the registry and is built once per process.
#[test]
fn corpus_rows_are_the_seventy_rows_and_corpus_builds_once() {
    let registry = SeedManifest::tensor_registry();
    let before = rows_constructions_on_this_thread();
    let rows = corpus_rows(registry);
    assert_eq!(rows.len(), 70);
    assert_eq!(
        rows_constructions_on_this_thread(),
        before + 1,
        "corpus_rows did not construct the rows"
    );
    let first = SeedManifest::corpus();
    let after_first = rows_constructions_on_this_thread();
    let second = SeedManifest::corpus();
    assert!(
        std::ptr::eq(first, second),
        "corpus returns the same manifest"
    );
    assert_eq!(
        rows_constructions_on_this_thread(),
        after_first,
        "a later corpus call constructed the rows again on this thread"
    );
}
