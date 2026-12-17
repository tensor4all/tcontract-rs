//! The manifest reader against the vendored manifest and against manifests
//! altered from it.

use super::*;
use crate::seed::sha256::sha256;

const TENSOR: &str = "periodic:c_occ@k0";
const DECLARED: &str = "periodic:ccsd.t1";
include!("tests_realized.rs");

/// The vendored manifest as JSON text, after `alter`.
fn altered(alter: impl FnOnce(&mut serde_json::Value)) -> String {
    let mut json: serde_json::Value =
        serde_json::from_str(vendored::MANIFEST).expect("the manifest is JSON");
    alter(&mut json);
    json.to_string()
}

/// The index of the row `corpus/case` in the manifest's JSON.
fn row(json: &serde_json::Value, name: &str) -> usize {
    json["rows"]
        .as_array()
        .expect("the rows")
        .iter()
        .position(|row| {
            format!(
                "{}/{}",
                row["corpus"].as_str().unwrap(),
                row["case"].as_str().unwrap()
            ) == name
        })
        .unwrap_or_else(|| panic!("no row {name}"))
}

/// The row `corpus/case` of the manifest's JSON, to alter.
fn the_row<'a>(json: &'a mut serde_json::Value, name: &str) -> &'a mut serde_json::Value {
    let index = row(json, name);
    &mut json["rows"][index]
}

/// Refuses the vendored manifest after `alter`, for the reason `expected`.
fn refused(what: &str, expected: &str, alter: impl FnOnce(&mut serde_json::Value)) {
    let text = altered(alter);
    let error = SeedManifest::parse(&text).expect_err(what).to_string();
    assert!(error.contains(expected), "{what}: {error}");
    assert!(matches!(
        SeedManifest::parse(&text),
        Err(SeedError::Manifest(_))
    ));
}

#[test]
fn the_vendored_manifest_is_the_accepted_one() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    assert_eq!(manifest.base_seed_default, 20261128);
    assert_eq!((manifest.rows.len(), manifest.tensors.len()), (70, 121));
    let count = |test: fn(&Row) -> bool| manifest.rows.iter().filter(|row| test(row)).count();
    assert_eq!(count(|row| row.tier == 1), 63);
    assert_eq!(count(|row| row.tier == 2), 7);
    assert!(manifest.rows.iter().all(|row| row.footprint_bytes > 0));
    let smallest_tier2 = manifest
        .rows
        .iter()
        .filter(|row| row.tier == 2)
        .map(|row| row.footprint_bytes)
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
            .map(Row::name)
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
                manifest.tensors.contains_key(&operand.tensor),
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

    // The pins: the manifest's hash is the README's, and the scope floats
    // are the package's own doubles (the digest the package's tests hold).
    assert_eq!(
        manifest.scope_floats_sha256(),
        "c8019862fb592eea7255b6a936cadc1994046efe75d35b535ecfbc78358d86bc"
    );
    assert_eq!(
        manifest.row_integers_sha256(),
        "1878270a6618c97fd83a623fe796ffdb0d5fc9d7c4ed3fdede7634e7159a1513"
    );
    let (_, pinned) = vendored::pins()
        .into_iter()
        .find(|(file, _)| *file == "zqcbench_seed_manifest.json")
        .expect("the manifest is pinned");
    assert_eq!(pinned, hex(&sha256(vendored::MANIFEST.as_bytes())));
    assert_eq!(manifest.tensors.len(), 121);
}

/// Every row's numbers are derived from its equation, domains and extents,
/// and their digest is the accepted one; the peak counts the output's
/// storage twice.
#[test]
fn the_derived_numbers_are_the_accepted_ones() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    assert_eq!(
        manifest.row_integers_sha256(),
        "1878270a6618c97fd83a623fe796ffdb0d5fc9d7c4ed3fdede7634e7159a1513",
        "every derived integer, rows in order"
    );
    for row in &manifest.rows {
        // The peak counts the output's storage twice; the sides multiply to
        // the multiply-add count where no label is summed inside an operand.
        assert_eq!(
            row.peak_bytes,
            row.footprint_bytes + row.operand_bytes[2],
            "{}",
            row.name()
        );
    }
    // A scalar output is one element: 16 bytes.
    let trace = manifest
        .rows
        .iter()
        .find(|row| row.case == "energy.trace")
        .unwrap();
    assert!(trace.equation.ends_with("->"));
    assert_eq!(trace.operand_bytes[2], 16);
    assert_eq!(trace.operands[2], None);
}

#[test]
fn every_call_is_planned_or_names_why_not() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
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
                    let tensor = &manifest.tensors[&operand.tensor];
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
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let index = manifest
        .rows
        .iter()
        .position(|row| row.case == "exchange.matrix" && row.corpus == "pbc_r_ri_gdf_hf_corpus")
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
                manifest.tensors[&operand.tensor].system,
                row.system,
                "{}",
                row.name()
            );
        }
    }
}

#[test]
fn a_realized_row_plans_what_its_reads_build_and_a_stated_one_does_not() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let index = manifest
        .rows
        .iter()
        .position(|row| row.name() == "pbc_rccsd_corpus/t2.occupied")
        .unwrap();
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
    assert_eq!(row.operand_bytes[0], realized.a.bytes);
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
    let small = manifest
        .plan_realized_at(index, &fixture)
        .expect("plans at the fixture");
    assert_eq!(
        small.operands[0].as_ref().unwrap().extents,
        [2, 2, 3, 2, 2, 2]
    );
    assert_eq!(small.extents(Role::C), [2, 2, 2, 2, 3, 3]);
    // A (T) row: its sector is stated and its A is the conjugated block.
    let t = manifest
        .rows
        .iter()
        .position(|row| row.name() == "pbc_rccsd_t_corpus/T.connected.virtual")
        .unwrap();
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
    let stated = manifest
        .rows
        .iter()
        .position(|row| row.name() == "pbc_rccsd_corpus/t2.vvvv")
        .unwrap();
    assert!(matches!(
        manifest.rows[stated].realization,
        Some(Realization::PlanOnly { sites: 1, .. })
    ));
    assert!(manifest.plan(stated).is_err());
}

#[test]
fn equations_domains_and_templates_are_read_or_refused() {
    assert_eq!(
        Equation::parse("rPiu,rPiv->uv").expect("an equation"),
        Equation {
            a: "rPiu".to_string(),
            b: "rPiv".to_string(),
            c: Some("uv".to_string())
        }
    );
    assert_eq!(Equation::parse("ruv,rvu->").expect("scalar").c, None);
    for text in ["uv", "a,b", "a,b->c,d", "a1,b->c", ",b->c"] {
        let error = Equation::parse(text).expect_err(text);
        assert!(error.contains("is not `A,B->C`"), "{text}: {error}");
    }
    assert_eq!(
        parse_domains("r:nk,P:naux").expect("domains"),
        [('r', "nk".to_string()), ('P', "naux".to_string())]
    );
    for text in ["r", "r:", "nk", "rr:nk", "r:nk,r:naux", "r:n-k", "r:,s:o"] {
        assert!(parse_domains(text).is_err(), "{text}");
    }
    refused("an equation that is not one", "is not `A,B->C`", |json| {
        json["rows"][0]["equation"] = "ria".into()
    });
    refused(
        "a label without a domain",
        "is not `label:domain`",
        |json| json["rows"][0]["index_domains"] = "r:nk,P:naux,i".into(),
    );
}

#[test]
fn a_manifest_that_is_not_consistent_with_itself_is_refused() {
    let text = altered(|_| {});
    let manifest = SeedManifest::parse(&text).expect("a consistent manifest");
    assert_eq!(manifest.rows.len(), 70);
    refused(
        "another schema",
        "schema zqcbench-seed-manifest/1, not",
        |json| {
            json["schema"] = "zqcbench-seed-manifest/1".into();
        },
    );
    refused(
        "an operand that names no tensor",
        "operand A names the undefined tensor periodic:nowhere",
        |json| json["rows"][0]["operands"]["A"]["tensor"] = "periodic:nowhere".into(),
    );
    refused(
        "a mesh with more k-points than a usize holds",
        "has more k-points than a usize holds",
        |json| json["momentum"]["mesh"] = serde_json::json!([usize::MAX, 2, 2]),
    );
    refused(
        "a row whose tensor does not fit its labels",
        "operand A is periodic:k_matrix@k0 with extents [58, 58], but its labels \"rPiu\" have",
        |json| {
            the_row(json, "pbc_r_ri_gdf_hf_corpus/exchange.matrix")["operands"]["A"]["tensor"] =
                "periodic:k_matrix@k0".into()
        },
    );
    refused(
        "a tier that is not 1 or 2",
        "tier 3 is not 1 or 2",
        |json| json["rows"][0]["tier"] = 3.into(),
    );
    refused("two rows of one name", "two rows have one name", |json| {
        json["rows"][1]["case"] = json["rows"][0]["case"].clone()
    });
    refused(
        "a tensor with neither domains nor extents",
        "not both or neither",
        |json| {
            json["tensors"][TENSOR]
                .as_object_mut()
                .unwrap()
                .remove("index_domains");
        },
    );
    refused(
        "a tensor with domains and extents",
        "not both or neither",
        |json| json["tensors"][TENSOR]["extents"] = serde_json::json!([1, 2]),
    );
    refused(
        "a domain without an extent",
        "has no extent in system periodic",
        |json| json["tensors"][TENSOR]["index_domains"] = "r:nk,P:nowhere,i:o,u:ao".into(),
    );
    refused(
        "a domain without an extent",
        "domain ao has extent 0",
        |json| json["systems"]["periodic"]["extents"]["ao"] = 0.into(),
    );
    refused(
        "a mesh that is not three extents",
        "is not three positive extents",
        |json| json["momentum"]["mesh"] = serde_json::json!([3, 3]),
    );
    refused("a mesh of another size than nk", "has 8 k-points", |json| {
        json["momentum"]["mesh"] = serde_json::json!([2, 2, 2])
    });
    refused(
        "a Gamma point that is not 0",
        "gamma_index is 1, not 0",
        |json| json["momentum"]["gamma_index"] = 1.into(),
    );
    refused(
        "a momentum domain that is not nk",
        "momentum.domain is \"k\", not \"nk\"",
        |json| json["momentum"]["domain"] = "k".into(),
    );
    refused("a scope the generator refuses", "zero_frac", |json| {
        json["tensors"][TENSOR]["scope"]["zero_frac"] = 1.5.into()
    });
    refused(
        "a table of another level count",
        "one value per quantile level",
        |json| {
            let levels = json["tensors"][TENSOR]["scope"]["abs_quantiles_log2"]
                .as_array_mut()
                .unwrap();
            levels.pop();
        },
    );
    refused(
        "a storage dtype that is not one",
        "storage dtype \"c32\" is not c64 or f64",
        |json| json["tensors"][TENSOR]["storage_dtype"] = "c32".into(),
    );
    for text in ["{", "", "[]"] {
        let error = SeedManifest::parse(text)
            .expect_err("not a manifest")
            .to_string();
        assert!(error.contains("not a manifest of schema"), "{error}");
    }
}

#[test]
fn every_operand_of_a_row_is_of_one_system() {
    // The row's extents are derived from its first operand's system, so an
    // operand of another system would be given extents that are not its own,
    // even where, as here, its own extents happen to fit the equation's
    // labels: a side file of the `real` system with the shape of the row's
    // output.  Refused for the system alone.
    refused(
        "an operand of another system",
        "operand C is real:k_copy of system \"real\", but the row's first operand is of system \
         \"periodic\"",
        |json| {
            let scope = json["tensors"]["periodic:k_matrix@k0"]["scope"].clone();
            json["tensors"]["real:k_copy"] = serde_json::json!({
                "labels": "uv",
                "extents": [58, 58],
                "scope": scope,
                "storage_dtype": "complex128",
            });
            the_row(json, "pbc_r_ri_gdf_hf_corpus/exchange.matrix")["operands"]["C"]["tensor"] =
                "real:k_copy".into();
        },
    );
    // The same tensor as a side file of the row's own system is taken: the
    // extents fit, and nothing else is wrong with it.
    let text = altered(|json| {
        let scope = json["tensors"]["periodic:k_matrix@k0"]["scope"].clone();
        json["tensors"]["periodic:k_copy"] = serde_json::json!({
            "labels": "uv",
            "extents": [58, 58],
            "scope": scope,
            "storage_dtype": "complex128",
        });
        the_row(json, "pbc_r_ri_gdf_hf_corpus/exchange.matrix")["operands"]["C"]["tensor"] =
            "periodic:k_copy".into();
    });
    let manifest = SeedManifest::parse(&text).expect("a side file of the row's system");
    let row = manifest
        .rows
        .iter()
        .find(|row| row.name() == "pbc_r_ri_gdf_hf_corpus/exchange.matrix")
        .expect("the row");
    assert_eq!(row.system, "periodic");
}

#[test]
fn a_realization_that_does_not_fit_its_row_is_refused() {
    let occupied = "pbc_rccsd_corpus/t2.occupied";
    refused(
        "a realized row of tier 2",
        "a realized row is of tier 2, not 1",
        |json| the_row(json, occupied)["tier"] = 2.into(),
    );
    refused(
        "a stated row of tier 1",
        "a row that is only stated is of tier 1, not 2",
        |json| the_row(json, "pbc_rccsd_corpus/t2.vvvv")["tier"] = 1.into(),
    );
    refused(
        "an alias the reads contradict",
        "one array, and the reads are not",
        |json| the_row(json, occupied)["realization"]["alias"] = true.into(),
    );
    refused(
        "a read of an undefined tensor",
        "operand A: read from the undefined tensor periodic:nowhere",
        |json| the_row(json, occupied)["realization"]["A"]["tensor"] = "periodic:nowhere".into(),
    );
    refused(
        "a read of a side file, which is no parent",
        "a side file is not a parent",
        |json| the_row(json, occupied)["realization"]["A"]["tensor"] = "x2camf:coefficients".into(),
    );
    refused(
        "a metadata name that is a label",
        "is a name of the call's metadata and a label of the equation",
        |json| the_row(json, occupied)["realization"]["metadata"] = serde_json::json!(["kb", "k"]),
    );
    refused(
        "an expression that is nothing",
        "is neither the Gamma point, a name of the call's metadata",
        |json| the_row(json, occupied)["realization"]["A"]["momenta"][0] = "Q".into(),
    );
    refused(
        "block axes that are not the operand's labels",
        "the block axes are read as",
        |json| the_row(json, occupied)["realization"]["A"]["axes"] = "akii".into(),
    );
    refused(
        "a stated row that says no reason",
        "says no reason",
        |json| the_row(json, "pbc_rccsd_corpus/t2.vvvv")["realization"]["reason"] = "".into(),
    );
    refused(
        "a sector the metadata does not name",
        "which the call's metadata does not name",
        |json| {
            let t = row(json, "pbc_rccsd_t_corpus/T.connected.virtual");
            let names = json["rows"][t]["realization"]["metadata"]
                .as_array_mut()
                .unwrap();
            names.pop();
        },
    );
}

#[test]
fn the_accepted_counts_pin_the_reference_table() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    manifest.check_accepted().expect("accepted");
    let text = altered(|json| {
        // Another mesh of 27 points, so that the manifest is consistent but
        // not the accepted one: its table digest is not the pinned one.
        json["momentum"]["mesh"] = serde_json::json!([27, 1, 1]);
    });
    let other = SeedManifest::parse(&text).expect("consistent");
    let error = other
        .check_accepted()
        .expect_err("not accepted")
        .to_string();
    assert!(
        error.contains("the reference mesh's kconserv digest: 0, not 1"),
        "{error}"
    );
    let text = altered(|json| {
        json["tensors"].as_object_mut().unwrap().remove(DECLARED);
    });
    let other = SeedManifest::parse(&text);
    assert!(other.is_err() || other.unwrap().check_accepted().is_err());
}

/// One row of the manifest, alone with its tensors: the smallest consistent
/// manifest, to alter.
fn one_row(json: &mut serde_json::Value) {
    let index = row(json, "pbc_r_ri_gdf_hf_corpus/exchange.matrix");
    let kept = json["rows"][index].clone();
    json["rows"] = serde_json::json!([kept]);
}

#[test]
fn a_consistent_manifest_parses_before_its_counts_are_looked_at() {
    let text = altered(one_row);
    let manifest = SeedManifest::parse(&text).expect("a consistent manifest");
    assert_eq!((manifest.rows.len(), manifest.tensors.len()), (1, 121));
    let error = manifest
        .check_accepted()
        .expect_err("not the accepted counts");
    assert!(error.contains("rows: 1, not 70"), "{error}");
    assert!(!error.contains("tensors: 121, not 121"), "{error}");
}

/// The manifest binds the vendored record; every piece of the binding is
/// checked, and a binding altered on any of them refuses the record.
#[test]
fn the_manifest_binds_the_vendored_record() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    manifest
        .check_record(vendored::RECORD)
        .expect("the vendored record is the bound one");
    assert_eq!(manifest.momentum.record.file, vendored::RECORD_FILE);
    assert_eq!(manifest.momentum.record.schema, crate::seed::record::SCHEMA);
    let (_, record_pin) = vendored::pins()
        .into_iter()
        .find(|(file, _)| *file == vendored::RECORD_FILE)
        .expect("the record is pinned");
    assert_eq!(manifest.momentum.record.sha256, record_pin);

    // A binding that names the record's bytes, altered: refused on the
    // digest.
    let text = altered(|json| json["momentum"]["record"]["sha256"] = "0".repeat(64).into());
    let other = SeedManifest::parse(&text).expect("a consistent manifest");
    let error = other
        .check_record(vendored::RECORD)
        .expect_err("another digest")
        .to_string();
    assert!(error.contains("the record hashes to"), "{error}");

    // A binding of another schema: the record is read and refused.
    let text = altered(|json| {
        json["momentum"]["record"]["schema"] = "zqcbench-call-realizations/1".into()
    });
    let other = SeedManifest::parse(&text).expect("a consistent manifest");
    let error = other
        .check_record(vendored::RECORD)
        .expect_err("another schema")
        .to_string();
    assert!(
        error.contains("its schema is zqcbench-call-realizations/2, not"),
        "{error}"
    );

    // A binding that names another file: refused before anything is read.
    let text = altered(|json| json["momentum"]["record"]["file"] = "elsewhere.json".into());
    let other = SeedManifest::parse(&text).expect("a consistent manifest");
    let error = other
        .check_record(vendored::RECORD)
        .expect_err("another file")
        .to_string();
    assert!(
        error.contains("names \"elsewhere.json\", not the vendored"),
        "{error}"
    );

    // A binding whose digest is not written the way digests are written: the
    // manifest is refused.
    let upper = hex(&sha256(vendored::RECORD.as_bytes())).to_uppercase();
    refused(
        "an upper-case digest",
        "not a 64-digit lowercase digest",
        |json| json["momentum"]["record"]["sha256"] = upper.into(),
    );
    // A manifest without the binding at all is not read.
    let text = altered(|json| {
        json["momentum"]
            .as_object_mut()
            .expect("the momentum")
            .remove("record");
    });
    assert!(SeedManifest::parse(&text).is_err());
}

/// A record altered in its mesh or its rows, bound under its own digest, is
/// refused against the manifest's mesh and rows.
#[test]
fn an_altered_record_is_refused_against_the_manifest() {
    let bound = |text: &str| {
        altered(|json| {
            json["momentum"]["record"]["sha256"] = hex(&sha256(text.as_bytes())).into();
        })
    };
    // The record pins another table digest: bound under its own digest, it is
    // read and refused on the mesh.
    let mut record: serde_json::Value =
        serde_json::from_str(vendored::RECORD).expect("the record is JSON");
    record["reference_mesh"]["kconserv_sha256"] = "0".repeat(64).into();
    let altered_record = record.to_string();
    let other = SeedManifest::parse(&bound(&altered_record)).expect("a consistent manifest");
    let error = other
        .check_record(&altered_record)
        .expect_err("another table digest")
        .to_string();
    assert!(
        error.contains("it pins kconserv of the reference mesh as"),
        "{error}"
    );

    // A record that realizes another set of rows: refused on the manifest's.
    let mut record: serde_json::Value =
        serde_json::from_str(vendored::RECORD).expect("the record is JSON");
    record["realized"]
        .as_array_mut()
        .expect("the realized")
        .pop();
    let altered_record = record.to_string();
    let other = SeedManifest::parse(&bound(&altered_record)).expect("a consistent manifest");
    let error = other
        .check_record(&altered_record)
        .expect_err("another realized set")
        .to_string();
    assert!(error.contains("it realizes"), "{error}");

    // A record that states another set of plan-only rows: refused the same
    // way.
    let mut record: serde_json::Value =
        serde_json::from_str(vendored::RECORD).expect("the record is JSON");
    record["plan_only"]
        .as_array_mut()
        .expect("the stated")
        .pop();
    let altered_record = record.to_string();
    let other = SeedManifest::parse(&bound(&altered_record)).expect("a consistent manifest");
    let error = other
        .check_record(&altered_record)
        .expect_err("another stated set")
        .to_string();
    assert!(error.contains("it states"), "{error}");

    // A manifest whose mesh is another consistent one of the same size: the
    // record's reference mesh is not the manifest's, and neither digest
    // agrees.
    let text = altered(|json| json["momentum"]["mesh"] = serde_json::json!([27, 1, 1]));
    let other = SeedManifest::parse(&text).expect("a consistent manifest");
    let error = other
        .check_record(vendored::RECORD)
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
}
