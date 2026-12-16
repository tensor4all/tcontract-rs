//! The vendored record: it is the one the provenance artifact names, and one
//! that did not pass is not read.

use super::*;
use crate::seed::manifest::SeedManifest;
use crate::seed::momentum::{Mesh, REFERENCE};
use crate::seed::provenance::Provenance;
use crate::seed::sha256::{hex, sha256};

#[test]
fn the_vendored_record_is_the_provenance_s() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let provenance = Provenance::vendored(&manifest).expect("the vendored provenance");
    provenance
        .check_record(crate::seed::vendored::RECORD, &manifest)
        .expect("the artifact's record");
    let record = Record::vendored().expect("the vendored record");
    let stated = &provenance.momentum.provenance;
    assert_eq!(record.schema, SCHEMA);
    assert_eq!(stated.schema, SCHEMA);
    assert_eq!(
        record.fork.commit,
        "04c3ef9ef75f0252047b9c2945c3cbdfedfea8f3"
    );
    assert_eq!(stated.fork_commit, record.fork.commit);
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
    // The reference mesh is the manifest's, and the record pins the digest
    // of the table the mesh gives: no table is stored.
    assert_eq!(record.reference_mesh.mesh, [3, 3, 3]);
    assert_eq!(record.reference_mesh.mesh, REFERENCE.as_slice());
    assert_eq!(
        record.reference_mesh.kconserv_sha256,
        REFERENCE.digest().expect("the reference table")
    );
    assert_eq!(
        manifest
            .momentum
            .mesh
            .digest()
            .expect("the reference table"),
        record.reference_mesh.kconserv_sha256
    );
    assert_eq!(manifest.momentum.kpoint_of(0, 0, 0), 0);
    assert_eq!(manifest.momentum.kpoint_of(1, 1, 0), 0);
    assert_eq!(manifest.momentum.kpoint_of(9, 9, 4), 4);
    assert_eq!(manifest.momentum.kpoint_of(5, 0, 0), 5);
    // The fixture systems name their meshes: ccsd-nk2 the 1-D two-point mesh,
    // he2-112 the 1x1x2 mesh; kconserv is derived, and is the table the
    // fixtures used to store (the digest the package pinned).
    assert!(record.system("nowhere").is_none());
    let ccsd = record.system("ccsd-nk2").expect("a system");
    assert_eq!(ccsd.mesh().expect("a mesh"), Mesh::new(&[2, 1, 1]).unwrap());
    assert_eq!(
        ccsd.mesh().unwrap().digest().expect("the two-point table"),
        "570d9df4d176b54b005541988a370cde5883b7e1abb340baff293cc0887228d3"
    );
    let he2 = record.system("he2-112").expect("a system");
    assert_eq!(he2.mesh().expect("a mesh"), Mesh::new(&[1, 1, 2]).unwrap());
    assert_eq!(
        he2.calls_of("pbc_rccsd_t_corpus/T.disconnected").count(),
        48
    );
}

#[test]
fn a_record_that_did_not_pass_is_refused() {
    let text = crate::seed::vendored::RECORD;
    let not_passed = text.replace("\"passed\": true", "\"passed\": false");
    assert_ne!(not_passed, text, "the record states that it passed");
    let error = Record::parse(&not_passed)
        .expect_err("did not pass")
        .to_string();
    assert!(error.contains("did not pass"), "{error}");
    let other = text.replace(
        "zqcbench-call-realizations/2",
        "zqcbench-call-realizations/3",
    );
    let error = Record::parse(&other)
        .expect_err("another schema")
        .to_string();
    assert!(
        error.contains("is schema zqcbench-call-realizations/3, not"),
        "{error}"
    );
    for text in ["{", "", "[]"] {
        assert!(Record::parse(text).is_err());
    }
}

/// A record whose fixture mesh does not have `nk` k-points is refused.
#[test]
fn a_fixture_mesh_of_another_size_is_refused() {
    let system = System {
        name: "a".to_string(),
        mesh: vec![2, 1, 1],
        nk: 3,
        o: 1,
        v: 1,
        tensors: BTreeMap::new(),
        calls: Vec::new(),
    };
    let error = system.mesh().expect_err("three k-points").to_string();
    assert!(error.contains("has 2 k-points, not 3"), "{error}");
    let bad = System {
        mesh: vec![0, 1, 1],
        ..system
    };
    let error = bad.mesh().expect_err("no extent").to_string();
    assert!(error.contains("not three positive extents"), "{error}");
}

#[test]
fn the_provenance_refuses_another_record() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let provenance = Provenance::vendored(&manifest).expect("the vendored provenance");
    let text = crate::seed::vendored::RECORD;
    // Another byte: another record.
    let altered = text.replace("\"passed\": true", "\"passed\": true ");
    assert_ne!(altered, text);
    let error = provenance
        .check_record(&altered, &manifest)
        .expect_err("another digest")
        .to_string();
    assert!(error.contains("the record hashes to"), "{error}");
    // The record's digest, as stated for another commit of the routes.
    let mut json: serde_json::Value =
        serde_json::from_str(crate::seed::vendored::PROVENANCE).expect("the artifact is JSON");
    json["momentum"]["provenance"]["fork_commit"] =
        "0000000000000000000000000000000000000000".into();
    let other = Provenance::parse(&json.to_string()).expect("the artifact is consistent");
    let error = other
        .check_record(crate::seed::vendored::RECORD, &manifest)
        .expect_err("another commit of the routes")
        .to_string();
    assert!(error.contains("it ran the routes at commit"), "{error}");
    // A record that pins another table digest: the artifact is given its
    // digest, so the record is read and then refused on the mesh.
    let mut json: serde_json::Value = serde_json::from_str(text).expect("JSON");
    json["reference_mesh"]["kconserv_sha256"] = hex(&sha256(b"another table")).into();
    let altered = json.to_string();
    let mut artifact: serde_json::Value =
        serde_json::from_str(crate::seed::vendored::PROVENANCE).expect("JSON");
    artifact["momentum"]["provenance"]["sha256"] = hex(&sha256(altered.as_bytes())).into();
    let other = Provenance::parse(&artifact.to_string()).expect("the artifact is consistent");
    let error = other
        .check_record(&altered, &manifest)
        .expect_err("another table digest")
        .to_string();
    assert!(
        error.contains("it pins kconserv of the reference mesh as"),
        "{error}"
    );
    let _ = vendored_text();
}

fn vendored_text() -> &'static str {
    crate::seed::vendored::RECORD
}
