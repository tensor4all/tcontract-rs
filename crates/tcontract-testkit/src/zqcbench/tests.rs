//! The reader's own negatives, on synthetic records: a fixture system whose
//! parent-tensor map does not hold the expected count is refused, and a
//! whole-record failure names the remedy like every other refusal of the
//! fixture.

use std::collections::BTreeMap;

use super::*;

fn a_parent() -> Parent {
    Parent {
        labels: "ov".to_string(),
        extents: vec![1, 1],
        values: vec![0.0, 0.0],
    }
}

/// A record of the reader's schema, of the two fixture systems, whole apart
/// from what the caller put in them.
fn a_record(fixture: Vec<System>) -> Record {
    Record {
        schema: SCHEMA.to_string(),
        fork: Fork {
            commit: "04c3ef9ef75f0252047b9c2945c3cbdfedfea8f3".to_string(),
            branch: "b".to_string(),
        },
        pyscf: String::new(),
        passed: true,
        reference_mesh: ReferenceMesh {
            nk: 2,
            mesh: vec![2, 1, 1],
            gamma_index: 0,
            kconserv_sha256: "k".repeat(64),
        },
        calls: Calls {
            ccsd: BTreeMap::new(),
            triples: BTreeMap::new(),
        },
        realized: Vec::new(),
        plan_only: Vec::new(),
        fixture,
    }
}

fn a_system(name: &str, mesh: [usize; 3], parents: BTreeMap<String, Parent>) -> System {
    System {
        name: name.to_string(),
        mesh: mesh.to_vec(),
        nk: mesh.iter().product(),
        o: 1,
        v: 1,
        tensors: parents,
        calls: Vec::new(),
    }
}

fn a_context() -> RecordContext {
    RecordContext {
        file: RECORD_FILE.to_string(),
        schema: SCHEMA.to_string(),
        record_sha256: "f".repeat(64),
        corpus_commit: "3ef447c1591ba60eec887eed10c4929e03554a04".to_string(),
        reference_mesh: vec![2, 1, 1],
        reference_nk: 2,
        reference_gamma_index: 0,
        realized_rows: Vec::new(),
        plan_only_rows: Vec::new(),
    }
}

fn the_callbacks() -> (Sha256Hex, KconservDigest) {
    (|_: &[u8]| "f".repeat(64), |_: &[usize]| Ok("k".repeat(64)))
}

/// A fixture system whose parent-tensor map holds another count than the
/// corpus bound is refused, whether the extra parents are whole or partial.
#[test]
fn a_system_with_another_parent_count_is_refused() {
    let mut tensors = BTreeMap::new();
    for index in 0..13 {
        tensors.insert(format!("p{index}"), a_parent());
    }
    let mut record = a_record(vec![
        a_system("ccsd-nk2", [2, 1, 1], tensors),
        a_system("he2-112", [1, 1, 2], BTreeMap::new()),
    ]);
    let error = complete(&record).expect_err("13 parents against the bound 12");
    assert!(
        error.contains("ccsd-nk2: 13 parent tensors, not 12"),
        "{error}"
    );

    // The count, not only the values: back at twelve, no parent-count
    // problem of the first system is named (its other counts still are).
    let removed = record.fixture[0].tensors.remove("p0");
    assert!(removed.is_some());
    let error = complete(&record).expect_err("empty calls");
    assert!(
        !error.contains("ccsd-nk2: 12 parent tensors, not 12"),
        "{error}"
    );
}

/// A `Fixture::open` whose record is not whole fails through the same
/// actionable remedy as the digest, mesh and row-set refusals.
#[test]
fn a_whole_record_failure_names_the_remedy() {
    let mut tensors = BTreeMap::new();
    for index in 0..13 {
        tensors.insert(format!("p{index}"), a_parent());
    }
    let record = a_record(vec![
        a_system("ccsd-nk2", [2, 1, 1], tensors),
        a_system("he2-112", [1, 1, 2], BTreeMap::new()),
    ]);
    let text = serde_json::to_string(&record).expect("the synthetic record is JSON");
    let path = std::env::temp_dir().join(format!(
        "zqcbench-testkit-whole-{}.json",
        std::process::id()
    ));
    std::fs::write(&path, &text).expect("write the synthetic record");
    let (sha256_hex, kconserv_digest) = the_callbacks();
    let error = Fixture::open(Some(&path), &a_context(), sha256_hex, kconserv_digest)
        .expect_err("the fixture is not whole");
    let _ = std::fs::remove_file(&path);
    assert!(
        error.contains("ccsd-nk2: 13 parent tensors, not 12"),
        "{error}"
    );
    for expected in [
        "To get it:",
        "git clone",
        "3ef447c1591ba60eec887eed10c4929e03554a04",
    ] {
        assert!(error.contains(expected), "{error}");
    }
}
