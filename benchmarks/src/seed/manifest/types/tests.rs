use super::*;

/// The equation grammar and the domain grammar the corpus uses: split,
/// scalar output, malformed refusal, domain parsing and its refusals.
#[test]
fn equations_domains_are_the_grammar_the_corpus_uses() {
    assert_eq!(
        Equation::split("rPiu,rPiv->uv").expect("an equation"),
        Equation {
            a: "rPiu",
            b: "rPiv",
            c: "uv"
        }
    );
    assert_eq!(Equation::split("ruv,rvu->").expect("scalar").c, "");
    for text in ["uv", "a,b", "a,b->c,d", "a1,b->c", ",b->c"] {
        assert!(Equation::split(text).is_err(), "{text}");
    }
    assert_eq!(
        parse_domains("r:nk,P:naux").expect("domains"),
        [('r', "nk"), ('P', "naux")]
    );
    for text in ["r", "r:", "nk", "rr:nk", "r:nk,r:naux", "r:n-k", "r:,s:o"] {
        assert!(parse_domains(text).is_err(), "{text}");
    }
}

/// Every tensor's scope table builds a valid scope: the check the lazy
/// scope build performs per tensor, over all 121.
#[test]
fn every_tensor_scope_is_prepared() {
    let manifest = SeedManifest::corpus();
    assert_eq!(manifest.tensors.len(), 121);
    for (id, tensor) in &manifest.tensors {
        let spec = tensor
            .scope_spec()
            .unwrap_or_else(|error| panic!("{id}: {error}"));
        assert_eq!(
            spec.exactly_real,
            tensor.structure == Structure::ExactlyReal,
            "{id}"
        );
    }
}
