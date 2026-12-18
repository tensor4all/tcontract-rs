//! The static corpus, checked as the manifest was: its accepted counts, its
//! rows' identity and derived numbers, its plan-only rows, and the record
//! binding held to its fixture under altered bindings, records, meshes and
//! row sets.

use super::*;
use crate::seed::record::{check_record, record_text};
use crate::seed::sha256::sha256;
use crate::seed::vendored;

const DECLARED: &str = "periodic:ccsd.t1";
include!("tests_realized.rs");

/// The corpus as built, after `alter` has had its way with it: the negative
/// tests alter the built corpus in place, exactly as a wrong generated file
/// would have built.
fn corpus_with(alter: impl FnOnce(&mut SeedManifest)) -> SeedManifest {
    build(alter)
}

/// The index of the row `corpus/case`.
fn row_of(manifest: &SeedManifest, name: &str) -> usize {
    manifest
        .rows
        .iter()
        .position(|row| row.name() == name)
        .unwrap_or_else(|| panic!("no row {name}"))
}

#[test]
fn the_static_corpus_is_the_accepted_one() {
    let manifest = SeedManifest::corpus();
    assert_eq!(manifest.base_seed_default, 20261128);
    assert_eq!((manifest.rows.len(), manifest.tensors.len()), (70, 121));
    let count = |test: fn(&Row) -> bool| manifest.rows.iter().filter(|row| test(row)).count();
    assert_eq!(count(|row| row.tier == 1), 63);
    assert_eq!(count(|row| row.tier == 2), 7);
    assert!(manifest.rows.iter().all(|row| row.numbers.footprint > 0));
    let smallest_tier2 = manifest
        .rows
        .iter()
        .filter(|row| row.tier == 2)
        .map(|row| row.numbers.footprint)
        .min()
        .unwrap();
    assert_eq!(smallest_tier2, 100_268_036_352);
    manifest.check_accepted().expect("the accepted counts");
    let status = |status: &'static str| {
        manifest
            .rows
            .iter()
            .filter(|row| {
                row.realization
                    .as_ref()
                    .is_some_and(|realization| realization.name() == status)
            })
            .map(|row| row.name().to_string())
            .collect::<Vec<_>>()
    };
    let names = |names: &[&str]| {
        names
            .iter()
            .map(|name| name.to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(status("realized"), names(&REALIZED));
    assert_eq!(status("plan_only"), names(&PLAN_ONLY));
    // The reference mesh, and the kconserv derived from it: the pinned
    // digest of the 19,683 entries the manifest used to store.
    assert_eq!(manifest.momentum.nk(), 27);
    assert_eq!(manifest.momentum.mesh.as_slice(), [3, 3, 3]);
    assert_eq!(manifest.momentum.domain, "nk");
    assert_eq!(manifest.momentum.gamma_index, 0);
    assert_eq!(
        manifest
            .momentum
            .mesh
            .digest()
            .expect("the reference table"),
        REFERENCE_KCONSERV_SHA256
    );
    // Every operand names a concrete tensor: no template is left.
    for row in &manifest.rows {
        for operand in row.operands.iter().flatten() {
            assert!(
                !operand.tensor.contains("{site}"),
                "{}: {}",
                row.name(),
                operand.tensor
            );
            assert!(
                manifest.tensors.contains_key(operand.tensor),
                "{}: {}",
                row.name(),
                operand.tensor
            );
        }
    }
    // The two side files carry labels and extents; every other tensor's
    // labels and extents derive from its index domains.
    let side_files: Vec<&str> = manifest
        .tensors
        .iter()
        .filter(|(_, tensor)| tensor.index_domains.is_none())
        .map(|(id, _)| id.as_str())
        .collect();
    assert_eq!(side_files, ["x2camf:chol_ao_packed", "x2camf:coefficients"]);
    let chol = &manifest.tensors["x2camf:chol_ao_packed"];
    assert_eq!(chol.labels, "Pus");
    assert_eq!(chol.extents, [897, 370, 370]);
    let piu = &manifest.tensors["periodic:p_iu@k0"];
    assert_eq!(piu.labels, "rPiu");
    assert_eq!(piu.extents, [27, 168, 4, 58]);
    assert_eq!(piu.system, "periodic");
    assert_eq!(piu.structure, Structure::Complex);
    assert_eq!(piu.storage_dtype, Some(DType::C128));
    assert_eq!(
        manifest.tensors["ghf:aux_density"].storage_dtype,
        Some(DType::F64)
    );
    assert_eq!(manifest.tensors[DECLARED].storage_dtype, None);

    // The pins: the scope floats are the package's own doubles (the digest
    // the package's tests hold), and every derived integer, rows in order.
    assert_eq!(
        manifest.scope_floats_sha256(),
        "c8019862fb592eea7255b6a936cadc1994046efe75d35b535ecfbc78358d86bc"
    );
    assert_eq!(
        manifest.row_integers_sha256(),
        "1878270a6618c97fd83a623fe796ffdb0d5fc9d7c4ed3fdede7634e7159a1513"
    );
    assert_eq!(manifest.tensors.len(), 121);
}

/// Every row's numbers are derived from its equation, domains and extents,
/// and their digest is the accepted one; the peak counts the output's
/// storage twice.
#[test]
fn the_derived_numbers_are_the_accepted_ones() {
    let manifest = SeedManifest::corpus();
    assert_eq!(
        manifest.row_integers_sha256(),
        "1878270a6618c97fd83a623fe796ffdb0d5fc9d7c4ed3fdede7634e7159a1513",
        "every derived integer, rows in order"
    );
    for row in &manifest.rows {
        // The peak counts the output's storage twice; the sides multiply to
        // the multiply-add count where no label is summed inside an operand.
        assert_eq!(
            row.numbers.peak,
            row.numbers.footprint + row.numbers.operand_bytes[2],
            "{}",
            row.name()
        );
    }
    // A scalar output is one element: 16 bytes.
    let trace = manifest
        .rows
        .iter()
        .find(|row| row.name().ends_with("/energy.trace"))
        .unwrap();
    assert!(trace.equation.scalar());
    assert_eq!(trace.numbers.operand_bytes[2], 16);
    assert_eq!(trace.operands[2], None);
}

#[test]
fn every_call_is_planned_or_names_why_not() {
    let manifest = SeedManifest::corpus();
    let (mut planned, mut refused) = (0, 0);
    for (index, row) in manifest.rows.iter().enumerate() {
        let name = row.name();
        match &row.realization {
            Some(Realization::PlanOnly { reason, sites }) => {
                let error = manifest.plan(index).expect_err("plan only");
                assert_eq!(
                    error,
                    [format!(
                        "{name}: plan only, tier 2 ({sites} call site(s) stated): {reason}"
                    )]
                );
                refused += 1;
                assert_eq!(row.tier, 2, "{name} is plan only and not of tier 2");
            }
            Some(Realization::Realized(realized)) => {
                let plan = manifest.plan(index).expect("a realized row plans");
                assert_eq!(plan.operands[2], None, "{name}: no output tensor");
                assert_eq!(plan.operands[0].as_ref().unwrap().tensor, realized.a.tensor);
                assert_eq!(plan.operands[1].as_ref().unwrap().tensor, realized.b.tensor);
                assert_eq!(
                    plan.operands[0].as_ref().unwrap().extents,
                    realized.a.extents
                );
                assert_eq!(
                    plan.operands[1].as_ref().unwrap().extents,
                    realized.b.extents
                );
                planned += 1;
            }
            None => {
                let plan = manifest.plan(index).expect("a row with tensors plans");
                for (role, operand) in plan.operands.iter().enumerate() {
                    let Some(operand) = operand else {
                        continue;
                    };
                    let tensor = &manifest.tensors[operand.tensor];
                    assert_eq!(operand.extents, tensor.extents, "{name}: role {role}");
                    assert_eq!(
                        row.operands[role].as_ref().unwrap().view,
                        operand.view,
                        "{name}: role {role}"
                    );
                }
                planned += 1;
            }
        }
    }
    // 68 rows plan at the reference extents; the two stated rows do not.
    assert_eq!((planned, refused), (68, 2));
}

#[test]
fn a_call_names_its_tensors_extents_and_view() {
    let manifest = SeedManifest::corpus();
    let index = manifest
        .rows
        .iter()
        .position(|row| row.name() == "pbc_r_ri_gdf_hf_corpus/exchange.matrix")
        .unwrap();
    let row = &manifest.rows[index];
    // The alias row: A and B are one array and its conjugate view.
    assert_eq!(row.operands[0].as_ref().unwrap().tensor, "periodic:p_iu@k0");
    assert_eq!(row.operands[1].as_ref().unwrap().tensor, "periodic:p_iu@k0");
    assert_eq!(row.operands[1].as_ref().unwrap().view, Some(View::Conj));
    assert_eq!(row.operands[0].as_ref().unwrap().view, None);
    assert_eq!(
        row.operands[2].as_ref().unwrap().tensor,
        "periodic:k_matrix@k0"
    );
    let plan = manifest.plan(index).expect("the call plans");
    assert_eq!(plan.equation.text(Role::A), "rPiu");
    assert_eq!(plan.extents(Role::A), [27, 168, 4, 58]);
    assert_eq!(plan.extents(Role::C), [58, 58]);
    assert_eq!(plan.labels.len(), 5);
    // The row's system is its operands': every row's is one.
    assert_eq!(row.system, "periodic");
    for row in &manifest.rows {
        for operand in row.operands.iter().flatten() {
            assert_eq!(
                manifest.tensors[operand.tensor].system,
                row.system,
                "{}",
                row.name()
            );
        }
    }
}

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

#[test]
fn a_realized_row_plans_what_its_reads_build_and_a_stated_one_does_not() {
    let manifest = SeedManifest::corpus();
    let index = row_of(manifest, "pbc_rccsd_corpus/t2.occupied");
    let row = &manifest.rows[index];
    let Some(Realization::Realized(realized)) = &row.realization else {
        panic!("realized");
    };
    assert_eq!(realized.metadata, ["kb"]);
    assert_eq!(realized.a.tensor, "periodic:ccsd.occupied");
    assert_eq!(realized.a.labels, "rsakij");
    assert_eq!(realized.a.extents, [27, 27, 54, 4, 4, 4]);
    assert_eq!(realized.a.elements, 27 * 27 * 54 * 64);
    assert_eq!(realized.a.bytes, 16 * realized.a.elements);
    assert_eq!(row.numbers.operand_bytes[0], realized.a.bytes);
    assert!(!realized.alias);
    assert_eq!(realized.sector, None);
    let plan = manifest
        .plan(index)
        .expect("plans at the reference extents");
    assert_eq!(
        plan.operands[0].as_ref().unwrap().extents,
        realized.a.extents
    );
    // A smaller system gives the call the record's fixture holds of it.
    let fixture = BTreeMap::from([
        ("nk".to_string(), 2u64),
        ("o".to_string(), 2),
        ("v".to_string(), 3),
    ]);
    let small = manifest.rows[index]
        .at(|d| fixture.get(d).copied())
        .expect("plans at the fixture");
    assert_eq!(
        small.operands[0].as_ref().unwrap().extents,
        [2, 2, 3, 2, 2, 2]
    );
    assert_eq!(small.extents(Role::C), [2, 2, 2, 2, 3, 3]);
    // A (T) row: its sector is stated and its A is the conjugated block.
    let t = row_of(manifest, "pbc_rccsd_t_corpus/T.connected.virtual");
    let Some(Realization::Realized(realized)) = &manifest.rows[t].realization else {
        panic!("realized");
    };
    assert!(realized.a.conj);
    let sector = realized.sector.as_ref().expect("a sector");
    assert_eq!(sector.name, "kc");
    assert_eq!(
        sector.of.describe("diba", &realized.metadata),
        "K(K(K(K(ki, 0, kj), 0, kk), ka, 0), kb, 0)"
    );
    // The stated rows are tier 2 and refused by the planner.
    let stated = row_of(manifest, "pbc_rccsd_corpus/t2.vvvv");
    assert!(matches!(
        manifest.rows[stated].realization,
        Some(Realization::PlanOnly { sites: 1, .. })
    ));
    assert!(manifest.plan(stated).is_err());
}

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

#[test]
fn every_operand_of_a_row_is_of_one_system() {
    // Checked when the corpus is built: a row's operands are of the system
    // its extents are derived at.
    let manifest = SeedManifest::corpus();
    for row in &manifest.rows {
        for operand in row.operands.iter().flatten() {
            assert_eq!(
                manifest.tensors[operand.tensor].system,
                row.system,
                "{}: {}",
                row.name(),
                operand.tensor
            );
        }
    }
}

#[test]
fn the_accepted_counts_pin_the_reference_table() {
    let manifest = SeedManifest::corpus();
    manifest.check_accepted().expect("accepted");
}

/// The manifest binds the corpus's record; every piece of the binding is
/// checked, and a binding altered on any of them refuses the record.
#[test]
fn the_manifest_binds_the_external_record() {
    let manifest = SeedManifest::corpus();
    check_record(manifest, record_text()).expect("the external record is the bound one");
    assert_eq!(manifest.momentum.record.file, vendored::RECORD_FILE);
    assert_eq!(manifest.momentum.record.schema, crate::seed::record::SCHEMA);
    // The record is bound, not vendored: its README pin is the binding's
    // digest, the same bytes `seed-accept` states and the tests read from the
    // corpus checkout.
    let (_, record_pin) = vendored::pins()
        .into_iter()
        .find(|(file, _)| *file == vendored::RECORD_FILE)
        .expect("the record is pinned");
    assert_eq!(
        manifest.momentum.record.sha256, record_pin,
        "the binding names the vendored bytes"
    );
    assert_eq!(
        manifest.momentum.record.sha256,
        "48f5239236cb3e3c916e5b6c9eafdf77b691fa795e7d75be6fa211de46d5e103"
    );

    // A binding that names the record's bytes, altered: refused on the
    // digest.
    let other = corpus_with(|manifest| {
        manifest.momentum.record.sha256 = "0".repeat(64);
    });
    let error = check_record(&other, record_text())
        .expect_err("another digest")
        .to_string();
    assert!(error.contains("the record hashes to"), "{error}");

    // A binding of another schema: the record is read and refused.
    let other = corpus_with(|manifest| {
        manifest.momentum.record.schema = "zqcbench-call-realizations/1".to_string();
    });
    let error = check_record(&other, record_text())
        .expect_err("another schema")
        .to_string();
    assert!(
        error.contains("its schema is zqcbench-call-realizations/2, not"),
        "{error}"
    );

    // A binding that names another file: refused before anything is read.
    let other = corpus_with(|manifest| {
        manifest.momentum.record.file = "elsewhere.json".to_string();
    });
    let error = check_record(&other, record_text())
        .expect_err("another file")
        .to_string();
    assert!(
        error.contains("names \"elsewhere.json\", not the corpus's"),
        "{error}"
    );

    // A binding whose digest is not written the way digests are written: the
    // build of such a corpus is the generator's to refuse; the reader of the
    // binding here only refuses the record.
    let other = corpus_with(|manifest| {
        manifest.momentum.record.sha256 = hex(&sha256(record_text().as_bytes())).to_uppercase();
    });
    let error = check_record(&other, record_text())
        .expect_err("an upper-case digest")
        .to_string();
    assert!(error.contains("the record hashes to"), "{error}");
}

/// A record altered in its mesh or its rows, bound under its own digest, is
/// refused against the manifest's mesh and rows.
#[test]
fn an_altered_record_is_refused_against_the_manifest() {
    fn bound(record_changes: &dyn Fn(&mut serde_json::Value)) -> (SeedManifest, String) {
        let mut record: serde_json::Value =
            serde_json::from_str(record_text()).expect("the record is JSON");
        record_changes(&mut record);
        let altered = record.to_string();
        let manifest = build(|manifest| {
            manifest.momentum.record.sha256 = hex(&sha256(altered.as_bytes()));
        });
        (manifest, altered)
    }
    // The record pins another table digest: bound under its own digest, it is
    // read and refused on the mesh.
    let (other, altered) = bound(&|record| {
        record["reference_mesh"]["kconserv_sha256"] = "0".repeat(64).into();
    });
    let error = check_record(&other, &altered)
        .expect_err("another table digest")
        .to_string();
    assert!(
        error.contains("it pins kconserv of the reference mesh as"),
        "{error}"
    );

    // A record that realizes another set of rows: refused on the manifest's.
    let (other, altered) = bound(&|record| {
        record["realized"]
            .as_array_mut()
            .expect("the realized")
            .pop();
    });
    let error = check_record(&other, &altered)
        .expect_err("another realized set")
        .to_string();
    assert!(error.contains("it realizes"), "{error}");

    // A record that states another set of plan-only rows: refused the same
    // way.
    let (other, altered) = bound(&|record| {
        record["plan_only"]
            .as_array_mut()
            .expect("the stated")
            .pop();
    });
    let error = check_record(&other, &altered)
        .expect_err("another stated set")
        .to_string();
    assert!(error.contains("it states"), "{error}");

    // A manifest whose mesh is another consistent one of the same size: the
    // record's reference mesh is not the manifest's, and neither digest
    // agrees.
    let other = corpus_with(|manifest| {
        manifest.momentum.mesh =
            crate::seed::momentum::Mesh::new(&[27, 1, 1]).expect("a consistent mesh");
    });
    let error = check_record(&other, record_text())
        .expect_err("another mesh")
        .to_string();
    assert!(
        error.contains("its reference mesh is not the manifest's"),
        "{error}"
    );
    assert!(
        error.contains("it pins kconserv of the reference mesh as"),
        "{error}"
    );

    // A manifest that lost a realized row: the record realizes the manifest's
    // rows, and one is gone.
    let mut other = corpus_with(|_| {});
    other.rows.remove(row_of(&other, REALIZED[0]));
    let error = check_record(&other, record_text())
        .expect_err("another row set")
        .to_string();
    assert!(error.contains("it realizes"), "{error}");
}

#[test]
fn the_corpus_source_is_the_pinned_commit_and_manifest() {
    assert_eq!(
        statics::CORPUS_SOURCE_COMMIT,
        vendored::source_commit().expect("the README names its commit")
    );
    assert_eq!(
        statics::CORPUS_SOURCE_SHA256,
        "f8d3538622a9fdb21a5e921b91061a57b71057dfee955de7b7acb271312e5d34"
    );
}

/// The scope tables are shared by exact bits: the registry holds 97 distinct
/// ones, no two alike, every tensor names one, and every tensor's table
/// builds a valid scope -- the check the lazy scope build no longer makes
/// at startup.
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

/// The seed-gen path -- a tensor looked up in the shared registry, its scope
/// table prepared, its request's extent arithmetic -- constructs no rows and
/// no row numbers: it works from [`SeedManifest::tensor_registry`] alone.
/// The counter is thread-local, so the count on this thread moves only when
/// this thread constructs the rows.
#[test]
fn the_seed_gen_path_constructs_no_rows() {
    let before = crate::seed::manifest::rows_constructions_on_this_thread();
    let registry = SeedManifest::tensor_registry();
    assert_eq!(registry.tensors.len(), 121);
    // `ghf:v_inv`, the tensor the seed-gen smoke run names: lookup, scope
    // preparation, and the request's extent arithmetic, nothing of rows.
    let tensor = registry.tensors.get("ghf:v_inv").expect("a tensor");
    let spec = tensor.scope_spec().expect("the tensor's scope");
    let request = crate::seed::generator::TensorRequest::new("ghf:v_inv", &tensor.extents, &spec);
    let total = request.total().expect("the request totals");
    assert_eq!(total, 220_900, "the reference elements of ghf:v_inv");
    assert_eq!(
        crate::seed::manifest::rows_constructions_on_this_thread(),
        before,
        "the seed-gen path constructed rows or row numbers"
    );
}

/// `corpus_rows` is the one construction of the 70 rows and their derived
/// numbers, from the shared registry; `SeedManifest::corpus` composes it
/// with the registry and is built once per process.
#[test]
fn corpus_rows_are_the_seventy_rows_and_corpus_builds_once() {
    let registry = SeedManifest::tensor_registry();
    let before = crate::seed::manifest::rows_constructions_on_this_thread();
    let rows = crate::seed::manifest::corpus_rows(registry);
    assert_eq!(rows.len(), 70);
    assert_eq!(
        crate::seed::manifest::rows_constructions_on_this_thread(),
        before + 1,
        "corpus_rows did not construct the rows"
    );
    // The composed manifest: built once per process -- the second call
    // returns the same static and constructs no rows on this thread.
    let first = SeedManifest::corpus();
    let after_first = crate::seed::manifest::rows_constructions_on_this_thread();
    let second = SeedManifest::corpus();
    assert!(
        std::ptr::eq(first, second),
        "corpus returns the same manifest"
    );
    assert_eq!(
        crate::seed::manifest::rows_constructions_on_this_thread(),
        after_first,
        "a later corpus call constructed the rows again on this thread"
    );
}

/// The L2 transformation of a reference plan is the row's own `at` at the
/// scaled extents -- for an ordinary row and a realized one: the labels, the
/// per-operand extents (a realized parent's, not a row operand
/// declaration's) and the numbers all agree, and the equation and name stay
/// the reference plan's.  A scale whose numbers cannot fit is refused with
/// the derivation's words, not a panic.
#[test]
fn a_transformed_l2_plan_equals_the_row_at_plan() {
    let manifest = SeedManifest::corpus();
    let scale = |extent: u64| extent / 2 + 1;
    for name in [
        "pbc_r_ri_gdf_hf_corpus/exchange.matrix",
        "pbc_rccsd_corpus/tau.t1_outer",
    ] {
        let (index, row) = manifest
            .rows
            .iter()
            .enumerate()
            .find(|(_, row)| row.name() == name)
            .expect("a row of the manifest");
        let base = &manifest.systems[&row.system];
        let want = row
            .at(|domain| base.get(domain).map(|&extent| scale(extent)))
            .expect("the scaled plan");
        let reference = manifest.plan(index).expect("the reference plan");
        let got = reference.with_extents(scale).expect("the transformed plan");
        assert_eq!(got, want, "{name}");
        assert_eq!(got.equation, reference.equation, "{name}");
        assert_ne!(
            got.numbers.footprint, reference.numbers.footprint,
            "{name}: the numbers scale with the labels"
        );
    }

    // A transformed extent set whose numbers cannot fit 64 bits: refused in
    // the derivation's own words, like `row.at` refuses it, never a panic.
    let (index, row) = manifest
        .rows
        .iter()
        .enumerate()
        .find(|(_, row)| row.name() == "pbc_r_ri_gdf_hf_corpus/exchange.matrix")
        .expect("a row of the manifest");
    let reference = manifest.plan(index).expect("the reference plan");
    let error = reference
        .with_extents(|_| u64::MAX)
        .expect_err("the scaled numbers do not fit");
    let want = row
        .at(|_| Some(u64::MAX))
        .expect_err("`at` refuses the same");
    // The diagnostics are the derivation's own, word for word.
    assert_eq!(error, want);
}
