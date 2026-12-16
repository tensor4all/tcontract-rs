//! The vendored record: it is the one the manifest names, and one that did
//! not pass is not read.

use super::*;
use crate::seed::manifest::SeedManifest;
use crate::seed::sha256::{hex, sha256};

#[test]
fn the_vendored_record_is_the_manifests() {
    let manifest = crate::seed::manifest::SeedManifest::vendored().expect("the vendored manifest");
    let record = Record::vendored().expect("the vendored record");
    // Reading the manifest held it to the record already; this is the same
    // check, and what it says of the record.
    manifest
        .check_record(vendored_text())
        .expect("the manifest's record");
    let provenance = &manifest.momentum.provenance;
    assert_eq!(record.schema, SCHEMA);
    assert_eq!(provenance.schema, SCHEMA);
    assert_eq!(
        record.fork.commit,
        "04c3ef9ef75f0252047b9c2945c3cbdfedfea8f3"
    );
    assert_eq!(provenance.fork_commit, record.fork.commit);
    assert_eq!(record.pyscf, "2.14.0");
    assert_eq!((record.realized.len(), record.plan_only.len()), (12, 2));
    assert_eq!(
        record
            .plan_only
            .iter()
            .map(|row| row.row.as_str())
            .collect::<Vec<_>>(),
        ["pbc_rccsd_corpus/t2.vvvv", "pbc_rccsd_corpus/wvvvv.t1"]
    );
    assert_eq!(
        record
            .fixture
            .iter()
            .map(|system| system.calls.len())
            .collect::<Vec<_>>(),
        [17, 528]
    );
    assert_eq!(record.calls.ccsd["tau.t1_outer"], 4);
    assert_eq!(record.calls.ccsd["t2.vvvv"], 27);
    assert_eq!(record.calls.ccsd["wvvvv.t1"], 54);
    assert_eq!(record.calls.triples["T.disconnected"], 591_948);
    assert_eq!(record.calls.triples["T.connected.virtual"], 90_661_356);
    // The k-point table is the reference mesh's, and the one the manifest
    // carries: of a - b + c on a 3x3x3 Gamma-centred mesh.
    assert_eq!(record.reference_mesh.mesh, [3, 3, 3]);
    assert_eq!(
        record.reference_mesh.kconserv,
        manifest.momentum.kconserv.as_slice()
    );
    let table = &manifest.momentum.kconserv;
    assert_eq!(table.nk(), 27);
    assert_eq!(table.get(0, 0, 0), 0);
    assert_eq!(table.get(1, 1, 0), 0);
    assert_eq!(table.get(9, 9, 4), 4);
    assert_eq!(table.get(5, 0, 0), 5);
    assert!(record.system("ccsd-nk2").is_some());
    assert!(record.system("nowhere").is_none());
    let system = record.system("he2-112").expect("a system");
    assert_eq!(
        system.calls_of("pbc_rccsd_t_corpus/T.disconnected").count(),
        48
    );
    assert_eq!(system.table().expect("a table").nk(), 2);
}

fn vendored_text() -> &'static str {
    crate::seed::vendored::RECORD
}

#[test]
fn a_record_that_did_not_pass_is_refused() {
    let text = vendored_text();
    let not_passed = text.replace("\"passed\": true", "\"passed\": false");
    assert_ne!(not_passed, text, "the record states that it passed");
    let error = Record::parse(&not_passed)
        .expect_err("did not pass")
        .to_string();
    assert!(error.contains("did not pass"), "{error}");
    let other = text.replace(
        "zqcbench-call-realizations/1",
        "zqcbench-call-realizations/2",
    );
    let error = Record::parse(&other)
        .expect_err("another schema")
        .to_string();
    assert!(
        error.contains("is schema zqcbench-call-realizations/2, not"),
        "{error}"
    );
    for text in ["{", "", "[]"] {
        assert!(Record::parse(text).is_err());
    }
}

#[test]
fn the_manifest_refuses_another_record() {
    let manifest = crate::seed::manifest::SeedManifest::vendored().expect("the vendored manifest");
    let text = vendored_text();
    // Another byte: another record.
    let altered = text.replace("\"passed\": true", "\"passed\": true ");
    assert_ne!(altered, text);
    let error = manifest
        .check_record(&altered)
        .expect_err("another digest")
        .to_string();
    assert!(error.contains("the record hashes to"), "{error}");
    // The digest of these bytes, stated by a manifest: then the record must
    // be one that passed, and of the manifest's routes.
    let mut json: serde_json::Value = serde_json::from_str(text).expect("JSON");
    json["passed"] = false.into();
    let failed = json.to_string();
    let other = manifest_altered(|manifest| {
        manifest["momentum"]["provenance"]["sha256"] = hex(&sha256(failed.as_bytes())).into();
    });
    let error = SeedManifest::parse(&other)
        .expect("the manifest is consistent")
        .check_record(&failed)
        .expect_err("a record that did not pass")
        .to_string();
    assert!(error.contains("did not pass"), "{error}");
    // The record's digest, as stated for another commit of the routes.
    let other = manifest_altered(|manifest| {
        manifest["momentum"]["provenance"]["fork_commit"] =
            "0000000000000000000000000000000000000000".into();
    });
    let error = SeedManifest::parse(&other)
        .expect("the manifest is consistent")
        .check_record(text)
        .expect_err("another commit of the routes")
        .to_string();
    assert!(error.contains("it ran the routes at commit"), "{error}");
}

/// The vendored manifest as JSON text, after `alter`.
fn manifest_altered(alter: impl FnOnce(&mut serde_json::Value)) -> String {
    let mut json: serde_json::Value =
        serde_json::from_str(crate::seed::vendored::MANIFEST).expect("the manifest is JSON");
    alter(&mut json);
    json.to_string()
}
