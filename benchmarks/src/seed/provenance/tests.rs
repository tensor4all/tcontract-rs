//! The vendored provenance artifact: bound to the runtime manifest, the
//! evidence of its rows and tensors, and the record it names.

use super::*;

#[test]
fn the_vendored_artifact_is_the_manifest_s() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let provenance = Provenance::vendored(&manifest).expect("the vendored provenance");
    provenance
        .check_accepted(&manifest)
        .expect("the accepted evidence");
    assert_eq!(provenance.schema, SCHEMA);
    assert_eq!(
        provenance.runtime_manifest.schema,
        crate::seed::manifest::SCHEMA
    );
    assert_eq!(
        provenance.runtime_manifest.sha256,
        hex(&sha256(crate::seed::vendored::MANIFEST.as_bytes()))
    );
    // What the harness reports of a row and a tensor comes from here.
    let exchange = provenance
        .row("pbc_r_ri_gdf_hf_corpus/exchange.matrix")
        .expect("a row");
    assert_eq!(exchange.site(), Some("k0"));
    assert_eq!(
        exchange.canonical_call.selection,
        "lexicographically_smallest_recorded_site_tag"
    );
    assert_eq!(
        exchange.canonical_call.external_momentum,
        "recorded_site_tag"
    );
    assert_eq!(exchange.scope_provenance, "measured_reference");
    assert_eq!(exchange.recording.status, "exact_reference");
    assert_eq!(exchange.retired_sites.len(), 1);
    assert!(exchange.anchor.eligible && exchange.anchor.available);
    assert_eq!(
        provenance
            .row("pbc_r_ri_gw_corpus/screened.left")
            .unwrap()
            .canonical_call
            .external_momentum,
        "unknown_fixed_representative"
    );
    assert_eq!(
        provenance
            .row("pbc_r_ri_gw_corpus/sigma.green")
            .unwrap()
            .canonical_call
            .external_momentum,
        "recorded_kptij"
    );
    let l_ao = provenance.tensor("x2camf:l_ao").expect("a tensor");
    assert_eq!(l_ao.provenance.kind, "declared");
    assert_eq!(
        provenance
            .tensor("ghf:aux_density")
            .unwrap()
            .provenance
            .kind,
        "measured_reference"
    );
    assert_eq!(
        provenance
            .tensor("periodic:ccsd.occupied")
            .unwrap()
            .provenance
            .kind,
        "declared"
    );
    // The anchor index is external: its summary names the file and its hash.
    assert_eq!(provenance.anchor_bundle.files, 37);
    assert_eq!(provenance.anchor_bundle.total_bytes, 159_054_256);
    assert_eq!(provenance.anchor_bundle.index, "anchor_bundle/index.json");
    assert!(provenance.row("nowhere").is_none());
    assert!(provenance.tensor("nowhere").is_none());
}

#[test]
fn the_artifact_is_refused_for_another_manifest() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let provenance = Provenance::parse(crate::seed::vendored::PROVENANCE).expect("the artifact");
    let error = provenance
        .check_binding(&format!("{}\n", crate::seed::vendored::MANIFEST))
        .expect_err("another manifest")
        .to_string();
    assert!(error.contains("the runtime manifest hashes to"), "{error}");
    let error = Provenance::parse("{")
        .expect_err("not an artifact")
        .to_string();
    assert!(error.contains("not a provenance artifact"), "{error}");
    let other = crate::seed::vendored::PROVENANCE.replace("zqcbench-seed-provenance/1", "x/2");
    let error = Provenance::parse(&other)
        .expect_err("another schema")
        .to_string();
    assert!(error.contains("is schema x/2"), "{error}");
    // An artifact of other rows is refused as the manifest's evidence.
    let mut json: serde_json::Value =
        serde_json::from_str(crate::seed::vendored::PROVENANCE).expect("JSON");
    json["rows"]
        .as_object_mut()
        .unwrap()
        .remove("pbc_r_ri_gw_corpus/sigma.green");
    let other = Provenance::parse(&json.to_string()).expect("the artifact is consistent");
    assert!(Provenance::vendored(&manifest).is_ok());
    let error = other
        .check_accepted(&manifest)
        .expect_err("a row is missing")
        .to_string();
    assert!(error.contains("sigma.green"), "{error}");
}

#[test]
fn the_record_is_checked_against_the_manifest() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let provenance = Provenance::vendored(&manifest).expect("the vendored provenance");
    provenance
        .check_record(crate::seed::vendored::RECORD, &manifest)
        .expect("the record");
    // A record that realizes other rows than the manifest: the artifact names
    // its digest, so the record is read and then refused on its rows.
    let mut record: serde_json::Value =
        serde_json::from_str(crate::seed::vendored::RECORD).expect("JSON");
    record["realized"].as_array_mut().unwrap().pop();
    let text = record.to_string();
    let mut json: serde_json::Value =
        serde_json::from_str(crate::seed::vendored::PROVENANCE).expect("JSON");
    json["momentum"]["provenance"]["sha256"] = hex(&sha256(text.as_bytes())).into();
    let other = Provenance::parse(&json.to_string()).expect("the artifact is consistent");
    let error = other
        .check_record(&text, &manifest)
        .expect_err("another realized set")
        .to_string();
    assert!(error.contains("it realizes"), "{error}");
}
