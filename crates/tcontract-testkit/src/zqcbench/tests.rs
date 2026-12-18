//! The reader's one synthetic negative: a fixture system whose
//! parent-tensor map holds another count than the corpus bound is refused
//! by [`Fixture::open`], naming the system and the remedy like every other
//! refusal.  The valid-record control is the `external` fixture the bench's
//! tests read.

use super::*;
use serde_json::json;

/// One `Fixture::open` of a synthetic record that passes the digest,
/// schema, mesh and row-set checks and fails the parent-count bound:
/// 13 parents against the corpus's 12.
#[test]
fn a_parent_count_refusal_names_the_system_and_the_remedy() {
    let mut parents = serde_json::Map::new();
    for index in 0..13 {
        parents.insert(
            format!("p{index}"),
            json!({"labels": "ov", "extents": [1, 1], "values": [0.0, 0.0]}),
        );
    }
    let record = json!({
        "schema": SCHEMA,
        "fork": {"commit": "04c3ef9ef75f0252047b9c2945c3cbdfedfea8f3", "branch": "b"},
        "pyscf": "",
        "passed": true,
        "reference_mesh": {"nk": 2, "mesh": [2, 1, 1], "gamma_index": 0, "kconserv_sha256": "k".repeat(64)},
        "calls": {"ccsd": {}, "triples": {}},
        "realized": [],
        "plan_only": [],
        "fixture": [
            {"name": "ccsd-nk2", "mesh": [2, 1, 1], "nk": 2, "o": 1, "v": 1,
             "tensors": parents, "calls": []},
            {"name": "he2-112", "mesh": [1, 1, 2], "nk": 2, "o": 1, "v": 1,
             "tensors": {}, "calls": []},
        ],
    });
    let context = RecordContext {
        file: RECORD_FILE.to_string(),
        schema: SCHEMA.to_string(),
        record_sha256: "f".repeat(64),
        corpus_commit: "3ef447c1591ba60eec887eed10c4929e03554a04".to_string(),
        reference_mesh: vec![2, 1, 1],
        reference_nk: 2,
        reference_gamma_index: 0,
        realized_rows: Vec::new(),
        plan_only_rows: Vec::new(),
    };
    let path = std::env::temp_dir().join(format!("zqcbench-testkit-{}.json", std::process::id()));
    std::fs::write(&path, serde_json::to_string(&record).unwrap()).expect("write the record");
    let error = Fixture::open(
        Some(&path),
        &context,
        |_: &[u8]| "f".repeat(64),
        |_: &[usize]| Ok("k".repeat(64)),
    )
    .expect_err("13 parents against the bound 12");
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
