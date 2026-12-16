//! The seed manifest: the vendored one is the accepted one, every call of
//! every row is resolved into a plan or into the reason it has none, and a
//! manifest that is not consistent with itself is refused, naming every
//! problem.

use super::*;
use crate::seed::sha256::sha256;

/// A measured tensor of the vendored manifest.
const TENSOR: &str = "periodic:c_occ@k0";

/// A declared tensor of the vendored manifest.
const DECLARED: &str = "periodic:ccsd.t1";

/// The realized rows, in the registry's order: their calls are made from
/// parent tensors, the operands slices, gathered sectors and blocks of
/// tensors larger than they are, as the route makes them.
const REALIZED: [&str; 12] = [
    "pbc_rccsd_corpus/t2.wvoov_exchange",
    "pbc_rccsd_corpus/energy.w",
    "pbc_rccsd_corpus/t1.svovv",
    "pbc_rccsd_corpus/t2.lvv",
    "pbc_rccsd_corpus/wvovo.t1_virtual",
    "pbc_rccsd_corpus/t2.occupied",
    "pbc_rccsd_corpus/lac.vovv",
    "pbc_rccsd_corpus/t1.fov_theta",
    "pbc_rccsd_corpus/tau.t1_outer",
    "pbc_rccsd_t_corpus/T.connected.virtual",
    "pbc_rccsd_t_corpus/T.connected.occupied",
    "pbc_rccsd_t_corpus/T.disconnected",
];

/// The two rows of the fourteen that are stated and not realized.
const PLAN_ONLY: [&str; 2] = ["pbc_rccsd_corpus/t2.vvvv", "pbc_rccsd_corpus/wvvvv.t1"];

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
    assert_eq!(
        count(|row| row.scope_provenance == ProvenanceKind::MeasuredReference),
        30
    );
    assert_eq!(
        count(|row| row.scope_provenance == ProvenanceKind::Declared),
        40
    );
    assert_eq!(
        count(|row| row.recording.status == RecordingStatus::ExactReference),
        30
    );
    assert_eq!(
        count(|row| row.recording.status == RecordingStatus::OtherExtentsOnly),
        15
    );
    assert_eq!(
        count(|row| row.recording.status == RecordingStatus::None),
        25
    );
    assert_eq!(count(|row| row.anchor.eligible), 13);
    assert_eq!(count(|row| row.anchor.available), 12);
    assert_eq!(manifest.bundle.files.len(), 37);
    assert_eq!(manifest.bundle.total_bytes, 159_054_256);
    assert_eq!(
        manifest.coverage.anchor_footprint_bytes,
        manifest
            .rows
            .iter()
            .filter(|row| row.anchor.eligible)
            .map(|row| row.footprint_bytes)
            .sum::<u64>()
    );
    assert_eq!(
        manifest.coverage.anchor_rows_without_real_operands,
        ["complex_ri_ghf_gks_corpus/energy.trace"]
    );
    assert_eq!(
        manifest
            .rows
            .iter()
            .filter(|row| row.recording.sites.is_empty())
            .count(),
        40
    );
    // Every row says its timing was not checked away from the reference
    // extents, and no tier-2 row fits this or any one host.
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
    // The realizations: twelve rows realized, the two tier-2 rows of the
    // fourteen stated and never generated, on the reference mesh.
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
    assert_eq!(manifest.momentum.nk, 27);
    assert_eq!(manifest.momentum.mesh, [3, 3, 3]);
    assert_eq!(manifest.momentum.kconserv.len(), 27usize.pow(3));
    assert_eq!(manifest.momentum.domain, "nk");
    assert_eq!(
        manifest.coverage.rows_by_realization,
        [("plan_only", 2), ("realized", 12)].into()
    );
    assert_eq!(manifest.coverage.realized_operand_tensors, 15);
    // What the record says it checked.
    let checked = &manifest.momentum.provenance.checked;
    assert_eq!(checked.systems.len(), 5);
    assert_eq!(
        (checked.calls_of_routes, checked.realized_calls),
        (469_479, 461_414)
    );
    assert_eq!(
        (checked.stated_sites_checked, checked.stated_calls),
        (9, 39)
    );
    assert_eq!(checked.operands_apart, 0.0);
    assert!(checked.hand_relative < 1e-12);
    assert_eq!(manifest.momentum.provenance.file, "call_realizations.json");

    // What the reader read, as the package's own numbers hash: the bits of
    // every number the generator reads, the integers of every row, and the
    // anchor bundle's index.
    assert_eq!(
        manifest.scope_floats_sha256(),
        "c8019862fb592eea7255b6a936cadc1994046efe75d35b535ecfbc78358d86bc"
    );
    assert_eq!(
        manifest.row_integers_sha256(),
        "e2337e94d014a0343610bf55ab0e65c9ec069311cb718d732612b8eb15738c84"
    );
    assert_eq!(
        manifest.bundle.files_sha256(),
        "80b175ff7c093d7f038181eb6f6ba10d5ee1344d67f98b6484ba3ceef30223ba"
    );
    // The manifest's pin is the hash of its bytes: what the anchor
    // bundle's own index names.
    let (_, pinned) = vendored::pins()
        .into_iter()
        .find(|(file, _)| *file == "zqcbench_seed_manifest.json")
        .expect("the manifest is pinned");
    assert_eq!(pinned, hex(&sha256(vendored::MANIFEST.as_bytes())));
    assert_eq!(manifest.bundle.name, "zqcbench-seed-v1");
}

#[test]
fn every_call_is_planned_or_names_why_not() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let (mut planned, mut refused) = (0, 0);
    for (index, row) in manifest.rows.iter().enumerate() {
        let name = row.name();
        let realized = match &row.realization {
            Some(realization @ Realization::Realized(_)) => Some(realization),
            _ => None,
        };
        let stated = matches!(row.realization, Some(Realization::PlanOnly { .. }));
        assert_eq!(
            realized.is_some(),
            REALIZED.contains(&name.as_str()),
            "{name}"
        );
        assert_eq!(stated, PLAN_ONLY.contains(&name.as_str()), "{name}");
        let site = manifest.canonical_site(index);
        {
            match manifest.plan(&site) {
                Ok(plan) => {
                    assert!(!stated, "{name} is plan only: it has no plan");
                    planned += 1;
                    for role in Role::ALL {
                        match (&plan.operands[role.index()], &row.operands[role.index()]) {
                            (Some(operand), Some(reference)) => {
                                assert_eq!(
                                    operand.tensor,
                                    SeedManifest::resolve(&reference.tensor, site.tag.as_deref())
                                );
                                assert_eq!(operand.view, reference.view);
                                let at_reference = || {
                                    Some(operand.extents.as_slice())
                                        == manifest.tensors[&operand.tensor]
                                            .reference_extents
                                            .as_deref()
                                };
                                if let Some(Realization::Realized(realized)) = realized {
                                    // The operand is what the read builds: a
                                    // part of the parent, of the parent's own
                                    // tensor, at the extents the read gives.
                                    let read = [&realized.a, &realized.b][role.index()];
                                    assert_eq!(
                                        Some(operand.extents.as_slice()),
                                        Some(read.extents.as_slice())
                                    );
                                    assert_eq!(
                                        manifest.tensors[&operand.tensor]
                                            .reference_extents
                                            .as_deref(),
                                        Some(read.parent.as_slice())
                                    );
                                    assert!(read.elements <= read.parent.iter().product::<u64>());
                                } else {
                                    assert!(at_reference());
                                }
                            }
                            (None, None) => {}
                            _ => panic!("{}: operand {}", site.name(row), role.name()),
                        }
                    }
                    // `m * n * k * batch` is the product of the extents of
                    // the labels: each belongs to exactly one of the four.
                    let product: u64 = plan.labels.iter().map(|&(_, n)| n).product();
                    assert_eq!(row.gemm.macs(), product, "{}", site.name(row));
                    let distinct = plan
                        .equation
                        .text(Role::A)
                        .chars()
                        .chain(plan.equation.text(Role::B).chars())
                        .chain(plan.equation.text(Role::C).chars())
                        .collect::<BTreeSet<_>>();
                    assert_eq!(plan.labels.len(), distinct.len(), "{}", site.name(row));
                    // Every role, also one that names no tensor, has the
                    // extent of each of its labels.
                    for role in Role::ALL {
                        let labels: Vec<char> = plan.equation.text(role).chars().collect();
                        assert_eq!(plan.extents(role).len(), labels.len(), "{}", site.name(row));
                    }
                }
                Err(problems) => {
                    assert!(stated, "{name} is refused: {problems:?}");
                    assert!(!problems.is_empty());
                    for problem in &problems {
                        assert!(
                            problem
                                .starts_with(&format!("{}: plan only, tier 2 (", site.name(row))),
                            "{problem}"
                        );
                        assert!(
                            problem.contains("never generated, allocated or shrunk"),
                            "{problem}"
                        );
                    }
                    refused += 1;
                }
            }
        }
    }
    // 70 calls: the 40 site-less rows and the one recorded site of each of
    // the other 30 rows; 68 plan, and the 2 stated rows are refused as plan only.
    assert_eq!((planned, refused), (68, 2));
    assert_eq!(manifest.rows.len() - PLAN_ONLY.len(), 68);
}

#[test]
fn a_call_names_its_tensors_extents_and_view() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let row = manifest
        .rows
        .iter()
        .position(|row| row.name() == "pbc_r_ri_gdf_hf_corpus/exchange.matrix")
        .unwrap();
    let site = manifest.canonical_site(row);
    assert_eq!(site.tag.as_deref(), Some("k0"));
    assert!(matches!(site.evidence, Some(Evidence::Recording(_))));
    assert_eq!(
        manifest.rows[row]
            .retired_sites
            .iter()
            .map(|site| site.tag.as_str())
            .collect::<Vec<_>>(),
        ["k1"]
    );
    let plan = manifest.plan(&site).expect("the alias row plans");
    let a = plan.operands[Role::A.index()].as_ref().unwrap();
    let b = plan.operands[Role::B.index()].as_ref().unwrap();
    let c = plan.operands[Role::C.index()].as_ref().unwrap();
    assert_eq!(a.tensor, b.tensor, "A and B are one tensor");
    assert_eq!((a.view, b.view), (None, Some(View::Conj)));
    assert_eq!(a.extents, [27, 168, 4, 58]);
    assert_eq!(plan.extents(Role::C), [58, 58]);
    assert_eq!(c.tensor, "periodic:k_matrix@k0");
    assert_eq!(
        plan.labels,
        [('u', 58), ('v', 58), ('r', 27), ('P', 168), ('i', 4)]
    );
    // A row whose calls are not recorded has one site-less call.
    let row = manifest
        .rows
        .iter()
        .position(|row| row.name() == "cd_x2camf_ccsd_corpus/fae.cd_outer_o")
        .unwrap();
    let site = manifest.canonical_site(row);
    // A Dirac run is one recorded site, with an empty tag.
    assert_eq!(site.tag, Some(String::new()));
    assert_eq!(
        site.evidence,
        Some(Evidence::Dirac("fae.cd_outer_o".to_string(), 10))
    );
    let plan = manifest.plan(&site).unwrap();
    assert_eq!(plan.extents(Role::A), [302, 50, 897]);
    assert_eq!(plan.equation.text(Role::C), "ae");

    // A row without recorded sites: one site-less call, no evidence.
    let row = manifest
        .rows
        .iter()
        .position(|row| row.name() == "cd_x2camf_ccsd_t_corpus/T.energy.w_v")
        .unwrap();
    let site = manifest.canonical_site(row);
    assert_eq!(site.tag, None);
    assert_eq!(site.evidence, None);
    let plan = manifest.plan(&site).unwrap();
    assert_eq!(plan.equation.c, None);
    assert_eq!(plan.operands[Role::C.index()], None);
}

#[test]
fn a_realized_row_plans_what_its_reads_build_and_a_stated_one_does_not() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let realized = |name: &str| match &manifest
        .rows
        .iter()
        .find(|row| row.name() == name)
        .expect("the row")
        .realization
    {
        Some(Realization::Realized(realized)) => realized,
        _ => panic!("{name} is not realized"),
    };
    // T1 is one array: the outer product takes it as `ria` and as `sjb`.
    let outer = realized("pbc_rccsd_corpus/tau.t1_outer");
    assert!(outer.alias);
    assert!(outer.metadata.is_empty() && outer.sector.is_none());
    let row = manifest
        .rows
        .iter()
        .position(|row| row.name() == "pbc_rccsd_corpus/tau.t1_outer")
        .expect("the row");
    let site = manifest.canonical_site(row);
    assert_eq!(
        site.tag, None,
        "its calls are not recorded: one site-less call"
    );
    let plan = manifest.plan(&site).expect("the outer product plans");
    assert_eq!(plan.extents(Role::A), [27, 4, 54]);
    assert_eq!(plan.extents(Role::B), [27, 4, 54]);
    assert_eq!(plan.extents(Role::C), [27, 27, 4, 4, 54, 54]);
    assert_eq!(
        plan.labels,
        [
            ('r', 27),
            ('s', 27),
            ('i', 4),
            ('j', 4),
            ('a', 54),
            ('b', 54)
        ]
    );
    assert_eq!(
        outer.a.describe(&outer.metadata),
        "periodic:ccsd.t1[r, i, a]"
    );
    assert_eq!(
        outer.b.describe(&outer.metadata),
        "periodic:ccsd.t1[s, j, b]"
    );

    // A channel: one call per k-point `q`, of a parent with three momentum
    // axes, the third gathered through kconserv.
    let exchange = realized("pbc_rccsd_corpus/t2.wvoov_exchange");
    assert_eq!(exchange.metadata, ["q"]);
    assert_eq!(exchange.tag(&[13]), "q=13");
    assert_eq!(
        exchange.a.describe(&exchange.metadata),
        "periodic:ccsd.w_voov[r, s, K(r, q, 0), a, k, i, c]"
    );
    assert_eq!(exchange.a.parent, [27, 27, 27, 54, 4, 4, 54]);
    assert_eq!(exchange.a.extents, [27, 27, 54, 4, 4, 54]);
    assert_eq!(exchange.a.elements, 34_012_224);
    assert_eq!(exchange.a.bytes, 544_195_584);
    assert!(!exchange.a.conj && !exchange.b.conj && !exchange.alias);
    assert_eq!(exchange.coefficient, "-1");

    // The whole mesh is one call of the energy: both operands are whole
    // parents.
    let energy = realized("pbc_rccsd_corpus/energy.w");
    assert_eq!(energy.a.parent, energy.a.extents);
    assert_eq!(energy.b.parent, energy.b.extents);
    assert_ne!(energy.a.tensor, energy.b.tensor);
    assert!(!energy.alias);

    // A (T) call: six k-points of metadata, the sixth derived from the
    // others, and A the conjugated block.
    let virtual_ = realized("pbc_rccsd_t_corpus/T.connected.virtual");
    assert_eq!(virtual_.metadata, ["ki", "kj", "kk", "ka", "kb", "kc"]);
    assert_eq!(
        virtual_.sector.as_ref().map(|sector| sector.name.as_str()),
        Some("kc")
    );
    assert!(virtual_.a.conj && !virtual_.b.conj);
    assert_eq!(
        virtual_.a.describe(&virtual_.metadata),
        "periodic:cct.eris_vovv[K(kk, kc, kj), ki, kb, d, i, b, a]"
    );
    assert_eq!(virtual_.a.parent, [27, 27, 27, 54, 4, 54, 54]);
    assert_eq!(virtual_.a.extents, [54, 54, 54, 4]);

    // The two rows of tier 2 state their call sites and are refused as plan
    // only: no extents are substituted to make a row runnable.
    for (name, sites) in [
        ("pbc_rccsd_corpus/t2.vvvv", 1),
        ("pbc_rccsd_corpus/wvvvv.t1", 2),
    ] {
        let row = manifest
            .rows
            .iter()
            .position(|row| row.name() == name)
            .unwrap();
        assert_eq!(manifest.rows[row].tier, 2);
        assert_eq!(
            manifest.rows[row].realization,
            Some(Realization::PlanOnly {
                reason: "tier 2: stated so that the plan covers it, and never generated, allocated or shrunk".to_string(),
                sites,
            })
        );
        let site = manifest.canonical_site(row);
        let problems = manifest.plan(&site).expect_err("plan only");
        assert_eq!(problems.len(), 1);
        let head = format!("{name}@: plan only, tier 2 ({sites} call site(s) stated): tier 2");
        assert!(problems[0].starts_with(&head), "{}", problems[0]);
    }
}

#[test]
fn equations_domains_and_templates_are_read_or_refused() {
    let equation = Equation::parse("rPiu,rPiv->uv").expect("an equation");
    assert_eq!((equation.a.as_str(), equation.b.as_str()), ("rPiu", "rPiv"));
    assert_eq!(equation.c.as_deref(), Some("uv"));
    assert_eq!(
        Role::ALL.map(|role| equation.text(role)),
        ["rPiu", "rPiv", "uv"]
    );
    assert_eq!(Role::ALL.map(Role::name), ["A", "B", "C"]);
    let scalar = Equation::parse("uv,uv->").expect("a scalar output");
    assert_eq!((scalar.c.clone(), scalar.text(Role::C)), (None, ""));
    for bad in [
        "uv,uv",
        "uv->uv",
        "uv,vw,uw->",
        ",uv->",
        "uv,vw->1",
        "u1,v2->w",
    ] {
        assert!(Equation::parse(bad).is_err(), "{bad}");
    }

    let domains = parse_domains("r:nk,P:naux,i:o,u:ao,v:ao").expect("index domains");
    assert_eq!(
        domains,
        [
            ('r', "nk".to_string()),
            ('P', "naux".to_string()),
            ('i', "o".to_string()),
            ('u', "ao".to_string()),
            ('v', "ao".to_string()),
        ]
    );
    for bad in ["", "r", "rr:nk", "r:nk,r:naux", "r:", "r:nk,", "r:nk::ao"] {
        assert!(parse_domains(bad).is_err(), "{bad:?}");
    }

    assert_eq!(Role::A.index(), 0);
    assert_eq!(Role::B.index(), 1);
    assert_eq!(Role::C.index(), 2);

    let template = "periodic:p_iu@{site}";
    assert_eq!(
        SeedManifest::resolve(template, Some("k0")),
        "periodic:p_iu@k0"
    );
    assert_eq!(SeedManifest::resolve(template, None), "periodic:p_iu");
    assert_eq!(
        SeedManifest::resolve("periodic:p3c", Some("k0")),
        "periodic:p3c"
    );
}

/// The name of the one row the next manifest keeps.
const ONE_ROW: &str = "pbc_r_ri_gw_corpus/sigma.green";

/// Reduces the vendored manifest to one measured row, with its three
/// tensors and an empty bundle: consistent, but not the accepted manifest.
fn one_row(json: &mut serde_json::Value) {
    let row = json["rows"][row(json, ONE_ROW)].clone();
    let tag = row["recording"]["sites"][0]["tag"]
        .as_str()
        .unwrap()
        .to_string();
    let tensors: serde_json::Map<String, serde_json::Value> = ["A", "B", "C"]
        .into_iter()
        .map(|role| {
            let template = row["operands"][role]["tensor"].as_str().unwrap();
            let id = SeedManifest::resolve(template, Some(&tag));
            let tensor = json["tensors"][id.as_str()].clone();
            (id, tensor)
        })
        .collect();
    let mut row = row;
    row["anchor"]["available"] = false.into();
    row["anchor"]["reason"] = "no file in this bundle".into();
    *json["rows"].as_array_mut().unwrap() = vec![row.clone()];
    json["tensors"] = serde_json::Value::Object(tensors);
    json["anchor_bundle"]["files"] = serde_json::json!([]);
    json["anchor_bundle"]["total_bytes"] = 0.into();
    json["coverage"] = serde_json::json!({
        "rows": 1,
        "rows_by_provenance": {"measured_reference": 1},
        "rows_by_recording": {"exact_reference": 1},
        "tensors": 3,
        "tensors_by_provenance": {"measured_reference": 3},
        "declared_by_basis_kind": {},
        "declared_by_confidence": {},
        "anchor_rows": 1,
        "anchor_rows_with_every_operand_real": 0,
        "anchor_rows_without_real_operands": [ONE_ROW],
        "anchor_bundle_files": 0,
        "anchor_bundle_bytes": 0,
        "anchor_footprint_bytes": row["footprint_bytes"],
        "rows_by_realization": {},
        "realized_operand_tensors": 0,
        "canonical_call_selection": {"sole_recorded_site": 1},
        "canonical_call_external_momentum": {"recorded_kptij": 1},
        "retired_sites": 0,
    });
}

#[test]
fn a_consistent_manifest_parses_before_its_counts_are_looked_at() {
    let text = altered(one_row);
    let manifest = SeedManifest::parse(&text).expect("a consistent manifest");
    assert_eq!((manifest.rows.len(), manifest.tensors.len()), (1, 3));
    assert_eq!(manifest.rows[0].name(), ONE_ROW);
    assert!(!manifest.rows[0].anchor.available);
    assert!(manifest.bundle.files.is_empty());
    let plan = manifest
        .plan(&manifest.canonical_site(0))
        .expect("the row plans");
    assert_eq!(plan.extents(Role::A), [58, 58, 58]);
    assert_eq!(plan.extents(Role::B), [58]);
    assert_eq!(plan.extents(Role::C), [58, 58]);
    let error = manifest
        .check_accepted()
        .expect_err("not the accepted manifest")
        .to_string();
    for expected in [
        "rows: 1, not 70",
        "tier-1 rows: 1, not 63",
        "tensors: 3, not 121",
        "rows with a realization: 0, not 14",
        "realized rows: 0, not 12",
    ] {
        assert!(error.contains(expected), "{error}");
    }

    // The same row, claiming operands that the empty bundle does not hold.
    let claimed = altered(|json| {
        one_row(json);
        json["rows"][0]["anchor"]["available"] = true.into();
    });
    let error = SeedManifest::parse(&claimed)
        .expect_err("an anchor without files")
        .to_string();
    assert!(
        error.contains(&format!(
            "{ONE_ROW}: anchor.available true but not every of its operands is in the bundle"
        )),
        "{error}"
    );
}

#[test]
fn a_manifest_that_is_not_consistent_with_itself_is_refused() {
    const ROW: &str = "cd_x2camf_ccsd_corpus/fae.cd_outer_o";
    const ALIAS: &str = "pbc_r_ri_gdf_hf_corpus/exchange.matrix";
    const FILE: &str = "pbc_r_ri_gdf_hf_corpus__exchange.matrix__k0__A.c128";
    refused(
        "another schema",
        "schema zqcbench-seed-manifest/2, not",
        |json| {
            json["schema"] = "zqcbench-seed-manifest/2".into();
        },
    );
    refused(
        "another generator",
        "generator another/1, not zqcbench-philox-scope/1",
        |json| {
            json["generator"]["id"] = "another/1".into();
        },
    );
    refused(
        "other multipliers",
        "constants are not this port's",
        |json| {
            json["generator"]["constants"]["multipliers"][0] = "0x0".into();
        },
    );
    refused("nine rounds", "constants are not this port's", |json| {
        json["generator"]["constants"]["rounds"] = 9.into();
    });
    refused(
        "another stream label",
        "constants are not this port's",
        |json| {
            json["generator"]["constants"]["stream_label"] = "another/1".into();
        },
    );
    refused(
        "other quantile levels",
        "quantile_levels are not the generator's 21 levels",
        |json| {
            json["quantile_levels"][3] = 0.002.into();
        },
    );
    refused(
        "another floor",
        "denormal_policy.floor_log2 is -510, not -511",
        |json| {
            json["denormal_policy"]["floor_log2"] = (-510).into();
        },
    );
    refused(
        "a table that is no scope",
        "periodic:c_occ@k0: scope table: zero_frac 1.5 is outside [0, 1]",
        |json| {
            json["tensors"][TENSOR]["scope"]["zero_frac"] = 1.5.into();
        },
    );
    refused(
        "a structure that disagrees",
        "periodic:c_occ@k0: structure ExactlyReal disagrees",
        |json| {
            json["tensors"][TENSOR]["structure"] = "exactly_real".into();
        },
    );
    refused(
        "an undeclared system",
        "periodic:c_occ@k0: system nowhere is not declared",
        |json| {
            json["tensors"][TENSOR]["system"] = "nowhere".into();
        },
    );
    refused(
        "another extent",
        "periodic:c_occ@k0: extent 59 of domain ao is not the system's",
        |json| {
            json["tensors"][TENSOR]["reference_extents"][0] = 59.into();
        },
    );
    refused(
        "other labels",
        "periodic:c_occ@k0: labels \"mz\" are not the labels of index_domains",
        |json| {
            json["tensors"][TENSOR]["labels"] = "mz".into();
        },
    );
    refused(
        "quantiles that disagree",
        "periodic:c_occ@k0: abs_quantiles_log2 is not log2 of abs_quantiles",
        |json| {
            let logs = json["tensors"][TENSOR]["scope"]["abs_quantiles_log2"]
                .as_array_mut()
                .unwrap();
            logs[4] = (logs[4].as_f64().unwrap() + 1.0).into();
        },
    );
    refused(
        "extents without domains",
        "periodic:c_occ@k0: index_domains and reference_extents come together",
        |json| {
            json["tensors"][TENSOR]["index_domains"] = serde_json::Value::Null;
        },
    );
    refused(
        "a declared table without its basis",
        "periodic:ccsd.t1: declared without relation",
        |json| {
            json["tensors"][DECLARED]["provenance"]["relation"] = serde_json::Value::Null;
        },
    );
    refused(
        "related tensors that are not named",
        "periodic:ccsd.t1: declared from related tensors, but its basis",
        |json| {
            json["tensors"][DECLARED]["provenance"]["basis_kind"] = "related_tensor".into();
        },
    );
    refused(
        "a related basis that is not measured",
        "ghf:h_plus_fock: declared from related tensors, but its basis",
        |json| {
            json["tensors"]["ghf:h_plus_fock"]["provenance"]["basis"] =
                serde_json::json!(["ghf:c_occ", "ghf:h_plus_fock"]);
        },
    );
    refused(
        "another storage type",
        "storage_dtype \"complex64\" is not complex128 or float64",
        |json| {
            json["tensors"][TENSOR]["storage_dtype"] = "complex64".into();
        },
    );
    refused(
        "a tier that does not exist",
        &format!("{ROW}: tier 3"),
        |json| {
            the_row(json, ROW)["tier"] = 3.into();
        },
    );
    refused(
        "a claim away from the reference extents",
        "away_from_reference_extents is \"verified\", not \"unverified\"",
        |json| {
            the_row(json, ROW)["away_from_reference_extents"] = "verified".into();
        },
    );
    refused(
        "a footprint that does not add up",
        &format!("{ROW}: the operands take 434889664 bytes but the footprint is 434889665"),
        |json| {
            the_row(json, ROW)["footprint_bytes"] = 434889665.into();
        },
    );
    refused(
        "an undefined tensor",
        "periodic:nowhere is undefined",
        |json| {
            the_row(json, ROW)["operands"]["A"]["tensor"] = "periodic:nowhere".into();
        },
    );
    refused(
        "a recording status that disagrees",
        "recording status none, expected exact_reference from the operand tensors",
        |json| {
            the_row(json, ALIAS)["recording"]["status"] = "none".into();
        },
    );
    refused(
        "a provenance that disagrees",
        "scope_provenance declared, expected measured_reference for recording exact_reference",
        |json| {
            the_row(json, ALIAS)["scope_provenance"] = "declared".into();
        },
    );
    refused(
        "a recorded site without evidence",
        "a recorded site has neither a recording nor a Dirac run",
        |json| {
            let site = &mut the_row(json, ALIAS)["recording"]["sites"][0];
            site["recording"] = serde_json::Value::Null;
        },
    );
    refused(
        "calls beyond the sites, unsaid",
        "calls beyond the recorded sites and no unrecorded_sites",
        |json| {
            the_row(json, ALIAS)
                .as_object_mut()
                .unwrap()
                .remove("unrecorded_sites");
        },
    );
    refused(
        "another count of unrecorded calls",
        "24 unrecorded sites for 27 calls, 1 recorded and 1 retired",
        |json| {
            the_row(json, ALIAS)["unrecorded_sites"]["count"] = 24.into();
        },
    );
    refused(
        "a scope from a site that is not recorded",
        "which is not a recorded site",
        |json| {
            the_row(json, ALIAS)["unrecorded_sites"]["scope_from"] = "k9".into();
        },
    );
    refused(
        "unrecorded sites that are not declared",
        "the unrecorded sites are not declared",
        |json| {
            the_row(json, ALIAS)["unrecorded_sites"]["scope_provenance"] =
                "measured_reference".into();
        },
    );
    refused(
        "an anchor that is too large",
        "anchor.eligible true for a footprint of 434889664 bytes",
        |json| {
            the_row(json, ROW)["anchor"]["eligible"] = true.into();
        },
    );
    refused("two rows of one name", "two rows have one name", |json| {
        let first = json["rows"][0].clone();
        json["rows"].as_array_mut().unwrap().push(first);
    });
    refused(
        "a bundle of another layout",
        "the anchor bundle's layout is",
        |json| {
            json["anchor_bundle"]["layout"] = "Fortran order".into();
        },
    );
    refused("a file of another layout", "bundle file pbc_r_ri_gdf_hf_corpus__exchange.matrix__k0__A.c128: layout \"Fortran\" is not the bundle's", |json| {
        bundle_file(json, FILE)["layout"] = "Fortran".into();
    });
    refused(
        "a file of another storage type",
        "dtype \"complex64\" is not complex128 or float64",
        |json| {
            bundle_file(json, FILE)["dtype"] = "complex64".into();
        },
    );
    refused(
        "a file of another size",
        "elements of complex128 do not take 16837640 bytes",
        |json| {
            bundle_file(json, FILE)["bytes"] = 16837640.into();
        },
    );
    refused(
        "a hash that is not lower-case",
        "has no lower-case SHA-256",
        |json| {
            let upper = bundle_file(json, FILE)["sha256"]
                .as_str()
                .unwrap()
                .to_uppercase();
            bundle_file(json, FILE)["sha256"] = upper.into();
        },
    );
    refused(
        "a file of no row",
        "belongs to no row (nowhere/row)",
        |json| {
            bundle_file(json, FILE)["row"] = "nowhere/row".into();
        },
    );
    refused(
        "a file of a row that is not an anchor",
        "which is not an anchor",
        |json| {
            bundle_file(json, FILE)["row"] = ROW.into();
        },
    );
    refused(
        "a file of another tensor",
        "but operand A of pbc_r_ri_gdf_hf_corpus/exchange.matrix is periodic:p_iu@k0 there",
        |json| {
            bundle_file(json, FILE)["tensor"] = "periodic:p_iu@k1".into();
        },
    );
    refused(
        "a file of another view",
        "but the row's operand is the view None",
        |json| {
            bundle_file(json, FILE)["view"] = "conj".into();
        },
    );
    refused(
        "a file of another shape",
        "but the reference extents of periodic:p_iu@k0 differ",
        |json| {
            bundle_file(json, FILE)["shape"][0] = 26.into();
        },
    );
    refused("a file named twice", "named twice", |json| {
        let again = bundle_file(json, FILE).clone();
        json["anchor_bundle"]["files"]
            .as_array_mut()
            .unwrap()
            .push(again);
    });
    refused(
        "a bundle of another size",
        "the anchor bundle's files take",
        |json| {
            json["anchor_bundle"]["total_bytes"] = 225942520.into();
        },
    );
    refused(
        "an anchor file that is gone",
        "exchange.matrix: anchor.available true but not every of its operands is in the bundle",
        |json| {
            let index =
                bundle_file_index(json, "pbc_r_ri_gdf_hf_corpus__exchange.matrix__k0__B.c128");
            json["anchor_bundle"]["files"]
                .as_array_mut()
                .unwrap()
                .remove(index);
        },
    );
    refused(
        "another row count",
        "coverage.rows is not what the manifest holds",
        |json| {
            json["coverage"]["rows"] = 71.into();
        },
    );
    refused(
        "another provenance count",
        "coverage.rows_by_provenance is not what the manifest holds",
        |json| {
            json["coverage"]["rows_by_provenance"]["declared"] = 39.into();
        },
    );
    refused(
        "another count of realized rows",
        "coverage.rows_by_realization is not what the manifest holds",
        |json| {
            json["coverage"]["rows_by_realization"]["realized"] = 11.into();
        },
    );
    refused(
        "another count of realized tensors",
        "coverage.realized_operand_tensors is not what the manifest holds",
        |json| {
            json["coverage"]["realized_operand_tensors"] = 14.into();
        },
    );
    refused(
        "a k-point table that is not a - b + c",
        "momentum.kconserv is not a - b + c",
        |json| {
            json["momentum"]["kconserv"][0] = 1.into();
        },
    );
    refused(
        "a k-point table of another size",
        "momentum.kconserv:",
        |json| {
            let table = json["momentum"]["kconserv"].as_array_mut().unwrap();
            table.pop();
        },
    );
    refused(
        "a k-point that is not of the mesh",
        "momentum.kconserv: an entry of kconserv is not a k-point of the mesh",
        |json| {
            json["momentum"]["kconserv"][0] = 27.into();
        },
    );
    refused(
        "a mesh of another size",
        "momentum: a mesh of [3, 3, 3] has 27 k-points, not 26",
        |json| {
            json["momentum"]["nk"] = 26.into();
        },
    );
    refused(
        "the Gamma point elsewhere",
        "momentum: the Gamma point is k-point 1, where every realization writes it 0",
        |json| {
            json["momentum"]["gamma_index"] = 1.into();
        },
    );
    refused(
        "a record digest that is not one",
        "momentum.provenance.sha256 is not a lower-case SHA-256",
        |json| {
            json["momentum"]["provenance"]["sha256"] = "0".repeat(40).into();
        },
    );
    refused(
        "a read of other extents",
        "pbc_rccsd_corpus/t2.lvv: operand A reads periodic:ccsd.l_vv: the extents [53, 54] are \
         given, which the reference extents make [54, 54]",
        |json| {
            the_row(json, "pbc_rccsd_corpus/t2.lvv")["realization"]["A"]["extents"][0] = 53.into();
        },
    );
    refused(
        "a read of other bytes",
        "pbc_rccsd_corpus/tau.t1_outer: operand A reads periodic:ccsd.t1: 5832 elements of 93328 \
         bytes are stated, where the extents give Some(5832) elements of 16 bytes",
        |json| {
            the_row(json, "pbc_rccsd_corpus/tau.t1_outer")["realization"]["A"]["bytes"] =
                93328.into();
        },
    );
    refused(
        "an operand the row does not count",
        "pbc_rccsd_corpus/t2.occupied: the realization builds 40310784 bytes of operand A, the row \
         counts 40310768",
        |json| {
            the_row(json, "pbc_rccsd_corpus/t2.occupied")["operand_bytes"]["A"] = 40310768.into();
        },
    );
    refused(
        "a momentum axis that reads nothing",
        "pbc_rccsd_corpus/t2.lvv: the realization: \"zz\" is neither the Gamma point, a name of the \
         call's metadata [\"ka\"], nor a label of \"ac\"",
        |json| {
            the_row(json, "pbc_rccsd_corpus/t2.lvv")["realization"]["A"]["momenta"][0] = "zz".into();
        },
    );
    refused(
        "a block axis that is not one",
        "pbc_rccsd_corpus/t2.lvv: operand B reads periodic:ccsd.t2: the block axes are read as \
         \"ijcc\"; they are the operand's labels \"ijcb\"",
        |json| {
            the_row(json, "pbc_rccsd_corpus/t2.lvv")["realization"]["B"]["axes"] = "ijcc".into();
        },
    );
    refused(
        "an alias that is not one",
        "pbc_rccsd_corpus/tau.t1_outer: the realization says A and B are not one array, and the \
         reads are",
        |json| {
            the_row(json, "pbc_rccsd_corpus/tau.t1_outer")["realization"]["alias"] = false.into();
        },
    );
    refused(
        "a realized row of tier 2",
        "pbc_rccsd_corpus/t2.lvv: a realized row is of tier 2, not 1",
        |json| {
            the_row(json, "pbc_rccsd_corpus/t2.lvv")["tier"] = 2.into();
        },
    );
    refused(
        "a stated row of tier 1",
        "pbc_rccsd_corpus/t2.vvvv: a row that is only stated is of tier 1, not 2",
        |json| {
            the_row(json, "pbc_rccsd_corpus/t2.vvvv")["tier"] = 1.into();
        },
    );
    refused(
        "another declared basis count",
        "coverage.declared_by_basis_kind is not what the manifest holds",
        |json| {
            json["coverage"]["declared_by_basis_kind"]["related_tensor"] = 19.into();
        },
    );
    for text in ["{", "", "[]"] {
        let error = SeedManifest::parse(text)
            .expect_err("not a manifest")
            .to_string();
        assert!(error.contains("not a manifest of schema"), "{error}");
    }
}

#[test]
fn the_external_momentum_is_read_off_the_recordings() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let named = |kind: ExternalMomentum| -> Vec<String> {
        manifest
            .rows
            .iter()
            .filter(|row| row.canonical_call.external_momentum == kind)
            .map(Row::name)
            .collect()
    };
    assert_eq!(ExternalMomentum::RecordedKptij.name(), "recorded_kptij");
    assert_eq!(
        named(ExternalMomentum::RecordedKptij),
        [
            "pbc_r_ri_gw_corpus/sigma.contract",
            "pbc_r_ri_gw_corpus/sigma.green"
        ]
    );
    assert_eq!(
        named(ExternalMomentum::UnknownFixedRepresentative),
        [
            "pbc_r_ri_bse_corpus/response.static",
            "pbc_r_ri_gw_corpus/screened.left"
        ]
    );
    assert_eq!(named(ExternalMomentum::RecordedSiteTag).len(), 7);
    assert_eq!(named(ExternalMomentum::RealizationMetadata).len(), 14);
    assert_eq!(named(ExternalMomentum::NotApplicable).len(), 45);
    let coverage = &manifest.coverage.canonical_call_external_momentum;
    assert_eq!(coverage[&ExternalMomentum::RecordedKptij], 2);
    assert_eq!(coverage[&ExternalMomentum::UnknownFixedRepresentative], 2);
    // A recorded_site_tag tag carries its recording's k-point indices.
    for row in manifest
        .rows
        .iter()
        .filter(|row| row.canonical_call.external_momentum == ExternalMomentum::RecordedSiteTag)
    {
        let tag = row.canonical_call.site.as_deref().expect("a tag");
        assert!(tag.starts_with('k'), "{tag}");
    }
}

#[test]
fn an_external_momentum_that_is_not_the_recordings_is_refused() {
    refused(
        "a kptij row called recorded_site_tag",
        "pbc_r_ri_gw_corpus/sigma.green: canonical_call.external_momentum recorded_site_tag \
         but the row's is recorded_kptij",
        |json| {
            the_row(json, "pbc_r_ri_gw_corpus/sigma.green")["canonical_call"]
                ["external_momentum"] = "recorded_site_tag".into();
        },
    );
    refused(
        "the recorder's kptij removed from sigma.green's recording",
        "pbc_r_ri_gw_corpus/sigma.green: canonical_call.external_momentum recorded_kptij but \
         the row's is unknown_fixed_representative",
        |json| {
            json["recordings"]["pyscf"]["gw@diamond333.005"]["kptij"] = serde_json::json!([]);
        },
    );
    refused(
        "the GW screened.left called not_applicable",
        "pbc_r_ri_gw_corpus/screened.left: canonical_call.external_momentum not_applicable \
         but the row's is unknown_fixed_representative",
        |json| {
            the_row(json, "pbc_r_ri_gw_corpus/screened.left")["canonical_call"]
                ["external_momentum"] = "not_applicable".into();
        },
    );
    refused(
        "response.static called not_applicable",
        "pbc_r_ri_bse_corpus/response.static: canonical_call.external_momentum \
         not_applicable but the row's is unknown_fixed_representative",
        |json| {
            the_row(json, "pbc_r_ri_bse_corpus/response.static")["canonical_call"]
                ["external_momentum"] = "not_applicable".into();
        },
    );
    refused(
        "a periodic call made once called recorded_site_tag",
        "pbc_r_ri_gdf_hf_corpus/coulomb.matrix: canonical_call.external_momentum \
         recorded_site_tag but the row's is not_applicable",
        |json| {
            the_row(json, "pbc_r_ri_gdf_hf_corpus/coulomb.matrix")["canonical_call"]
                ["external_momentum"] = "recorded_site_tag".into();
        },
    );
    refused(
        "a molecular row's call called recorded_site_tag",
        "complex_ri_ghf_gks_corpus/coulomb.metric: canonical_call.external_momentum \
         recorded_site_tag but the row's is not_applicable",
        |json| {
            the_row(json, "complex_ri_ghf_gks_corpus/coulomb.metric")["canonical_call"]
                ["external_momentum"] = "recorded_site_tag".into();
        },
    );
}

/// The row `corpus/case` of the manifest's JSON, to alter.
fn the_row<'a>(json: &'a mut serde_json::Value, name: &str) -> &'a mut serde_json::Value {
    let index = row(json, name);
    &mut json["rows"][index]
}

/// The index of the bundle file `name` in the manifest's JSON.
fn bundle_file_index(json: &serde_json::Value, name: &str) -> usize {
    json["anchor_bundle"]["files"]
        .as_array()
        .expect("the files")
        .iter()
        .position(|file| file["file"] == name)
        .unwrap_or_else(|| panic!("no bundle file {name}"))
}

/// The bundle file `name` of the manifest's JSON, to alter.
fn bundle_file<'a>(json: &'a mut serde_json::Value, name: &str) -> &'a mut serde_json::Value {
    let index = bundle_file_index(json, name);
    &mut json["anchor_bundle"]["files"][index]
}
