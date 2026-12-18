//! The corpus's record, read from where `ZQCBENCH_CALL_REALIZATIONS` names it:
//! it is the one the manifest's `momentum.record` binds, and one that did not
//! pass is not read.

use std::collections::BTreeMap;

use super::*;
use crate::seed::manifest::SeedManifest;
use crate::seed::momentum::{Mesh, REFERENCE};
use crate::seed::SeedError;

#[test]
fn the_external_record_is_the_manifest_s() {
    let manifest = SeedManifest::corpus();
    let record = check_record(manifest, record_text()).expect("the bound record");
    assert_eq!(record.schema, SCHEMA);
    assert_eq!(record.schema, manifest.momentum.record.schema);
    assert_eq!(
        record.fork.commit,
        "04c3ef9ef75f0252047b9c2945c3cbdfedfea8f3"
    );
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
    let ccsd_mesh = system_mesh(ccsd).expect("a mesh");
    assert_eq!(ccsd_mesh, Mesh::new(&[2, 1, 1]).unwrap());
    assert_eq!(
        ccsd_mesh.digest().expect("the two-point table"),
        "570d9df4d176b54b005541988a370cde5883b7e1abb340baff293cc0887228d3"
    );
    let he2 = record.system("he2-112").expect("a system");
    assert_eq!(
        system_mesh(he2).expect("a mesh"),
        Mesh::new(&[1, 1, 2]).unwrap()
    );
    assert_eq!(
        he2.calls_of("pbc_rccsd_t_corpus/T.disconnected").count(),
        48
    );
    // The fixture is whole: the counts the corpus binds it by.
    let (parents, calls, held) = record.fixture.iter().fold((0, 0, 0), |(p, c, h), system| {
        (
            p + system.tensors.len(),
            c + system.calls.len(),
            h + system.calls.iter().filter(|call| call.a.is_some()).count(),
        )
    });
    assert_eq!(
        (record.fixture.len(), parents, calls, held),
        (2, 17, 545, 20)
    );
    println!(
        "rule2a fixture: {} systems, {} parents, {} captured calls, {} with their operands and \
         output, {} realized rows, {} stated rows",
        record.fixture.len(),
        parents,
        calls,
        held,
        record.realized.len(),
        record.plan_only.len()
    );
}

#[test]
fn a_record_that_did_not_pass_is_refused() {
    let text = record_text();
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
    let error = system_mesh(&system)
        .expect_err("three k-points")
        .to_string();
    assert!(error.contains("has 2 k-points, not 3"), "{error}");
    let bad = System {
        mesh: vec![0, 1, 1],
        ..system
    };
    let error = system_mesh(&bad).expect_err("no extent").to_string();
    assert!(error.contains("not three positive extents"), "{error}");
}

#[test]
fn the_external_bytes_are_what_the_binding_names() {
    use crate::seed::sha256::{hex, sha256};
    let binding = &SeedManifest::corpus().momentum.record;
    assert_eq!(
        hex(&sha256(record_text().as_bytes())),
        binding.sha256,
        "the vendored bytes are the ones momentum.record binds"
    );
    assert_eq!(
        binding.sha256,
        "48f5239236cb3e3c916e5b6c9eafdf77b691fa795e7d75be6fa211de46d5e103"
    );
    // The README pins the same digest, and the fixture bytes are not runtime
    // data: only the tests read them, from the corpus checkout.
    let (_, record_pin) = crate::seed::vendored::pins()
        .into_iter()
        .find(|(file, _)| *file == crate::seed::vendored::RECORD_FILE)
        .expect("the record is pinned");
    assert_eq!(record_pin, binding.sha256);
}

#[test]
fn the_binding_refuses_another_record() {
    let manifest = SeedManifest::corpus();
    // Another byte: another record, whatever its words.
    let altered = record_text().replace("\"passed\": true", "\"passed\": true ");
    assert_ne!(altered, record_text());
    let error = check_record(manifest, &altered)
        .expect_err("another digest")
        .to_string();
    assert!(error.contains("the record hashes to"), "{error}");
}

/// A file removed when the test ends, so a failed assertion leaves nothing in
/// the temp directory and two runs of the suite never share a path.
struct Removed(std::path::PathBuf);
impl Drop for Removed {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A fixture that is not there, or is another file, is refused saying how to
/// get the record: nothing is skipped, and nothing is read past its digest.
#[test]
fn a_missing_or_other_fixture_is_refused_with_the_remedy() {
    let manifest = SeedManifest::corpus();
    let (commit, digest) = (
        crate::seed::static_corpus::CORPUS_SOURCE_COMMIT,
        crate::seed::static_corpus::MOMENTUM_RECORD.sha256,
    );
    let says_how = |error: &SeedError| {
        let error = error.to_string();
        for expected in [
            "the Rule 2A conformance tests read",
            CORPUS_REPOSITORY,
            commit,
            digest,
            "git clone",
        ] {
            assert!(error.contains(expected), "{error}");
        }
    };
    let error = open_fixture(None, manifest).expect_err("no path");
    assert!(
        error
            .to_string()
            .contains(&format!("{FIXTURE_ENV} is not set")),
        "{error}"
    );
    says_how(&error);

    let unique = format!("zqcbench-record-test-{}.json", std::process::id());
    let absent = std::env::temp_dir().join(format!("absent-{unique}"));
    let _ = std::fs::remove_file(&absent);
    let error = open_fixture(Some(absent.as_path()), manifest).expect_err("not there");
    assert!(
        error.to_string().contains(absent.to_str().unwrap()),
        "{error}"
    );
    says_how(&error);

    // Another file: read, and refused on its digest.
    let other_path = std::env::temp_dir().join(format!("other-{unique}"));
    let _removed = Removed(other_path.clone());
    std::fs::write(
        &other_path,
        "{\"schema\": \"zqcbench-call-realizations/2\", \"passed\": true}",
    )
    .unwrap();
    let error = open_fixture(Some(other_path.as_path()), manifest).expect_err("another digest");
    assert!(
        error.to_string().contains("the record hashes to"),
        "{error}"
    );
    says_how(&error);
}

/// A fixture system whose parent-tensor map holds another count than the
/// corpus bound is refused, and the refusal names the remedy like every
/// other one.  The record here is synthetic (the manifest's own rows, mesh
/// and binding, with a wrong parent count), so this negative also runs --
/// and passes, refusing -- without the fixture, which g12's exact-failure
/// count depends on.
#[test]
fn a_system_with_another_parent_count_is_refused_with_the_remedy() {
    use crate::seed::sha256::{hex, sha256};
    use crate::seed::static_corpus::CORPUS_SOURCE_COMMIT;
    use tcontract_testkit::zqcbench::{Calls, Fork, Parent, ReferenceMesh, Stated};
    let manifest = SeedManifest::corpus();
    let mut tensors = BTreeMap::new();
    for index in 0..13 {
        tensors.insert(
            format!("p{index}"),
            Parent {
                labels: "ov".to_string(),
                extents: vec![1, 1],
                values: vec![0.0, 0.0],
            },
        );
    }
    let mut record = Record {
        schema: SCHEMA.to_string(),
        fork: Fork {
            commit: String::new(),
            branch: String::new(),
        },
        pyscf: String::new(),
        passed: true,
        reference_mesh: ReferenceMesh {
            mesh: manifest.momentum.mesh.as_slice().to_vec(),
            nk: manifest.momentum.nk(),
            gamma_index: manifest.momentum.gamma_index,
            kconserv_sha256: manifest
                .momentum
                .mesh
                .digest()
                .expect("the reference table"),
        },
        calls: Calls {
            ccsd: BTreeMap::new(),
            triples: BTreeMap::new(),
        },
        realized: Vec::new(),
        plan_only: Vec::new(),
        fixture: vec![
            System {
                name: "ccsd-nk2".to_string(),
                mesh: vec![2, 1, 1],
                nk: 2,
                o: 1,
                v: 1,
                tensors,
                calls: Vec::new(),
            },
            System {
                name: "he2-112".to_string(),
                mesh: vec![1, 1, 2],
                nk: 2,
                o: 1,
                v: 1,
                tensors: BTreeMap::new(),
                calls: Vec::new(),
            },
        ],
    };
    // The manifest's row sets and call-table counts, so every non-completeness
    // check of the reader holds and the refusal below is the wholeness one.
    for row in manifest.rows.iter().filter(|row| row.is_realized()) {
        record.realized.push(row.name().to_string());
        let (corpus, case) = row.name().split_once('/').expect("`corpus/case`");
        match corpus {
            "pbc_rccsd_corpus" => {
                record.calls.ccsd.insert(case.to_string(), 1);
            }
            "pbc_rccsd_t_corpus" => {
                record.calls.triples.insert(case.to_string(), 1);
            }
            _ => {}
        }
    }
    for row in manifest.rows.iter().filter(|row| row.is_plan_only()) {
        record.plan_only.push(Stated {
            row: row.name().to_string(),
            metadata: Vec::new(),
            reason: String::new(),
        });
    }
    let text = serde_json::to_string(&record).expect("the synthetic record is JSON");
    let manifest = crate::seed::manifest::build(|manifest| {
        manifest.momentum.record.sha256 = hex(&sha256(text.as_bytes()));
    });
    let unique = format!("zqcbench-record-test-{}.json", std::process::id());
    let extra = std::env::temp_dir().join(format!("extra-{unique}"));
    let _removed = Removed(extra.clone());
    std::fs::write(&extra, &text).unwrap();
    let error = open_fixture(Some(extra.as_path()), &manifest).expect_err("wrong parent counts");
    let error = error.to_string();
    assert!(
        error.contains("ccsd-nk2: 13 parent tensors, not 12"),
        "{error}"
    );
    // The remedy names the binding the reader was given -- here the altered
    // one, whose digest is the synthetic bytes' -- and how to get the record.
    for expected in [
        "the Rule 2A conformance tests read",
        CORPUS_REPOSITORY,
        CORPUS_SOURCE_COMMIT,
        manifest.momentum.record.sha256.as_str(),
        "git clone",
        "To get it:",
    ] {
        assert!(error.contains(expected), "{error}");
    }
}
