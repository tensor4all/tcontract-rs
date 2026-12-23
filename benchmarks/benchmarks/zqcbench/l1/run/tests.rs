//! The standard run command's manifest-driven timing contract.

use std::path::PathBuf;
use std::process::ExitCode;

use tcontract_bench::seed::manifest::SeedManifest;
use tcontract_exec::Exec;

use super::super::{standard_options, usage, verify, SeedOptions};
use super::{record_successful_census, run};

fn with_exec<R>(f: impl FnOnce(&mut Exec<'_>) -> R) -> R {
    tcontract_bench::threads::BenchThreads::new(1, |_| ()).with_exec(|exec, _| f(exec))
}

fn options(extra: &[&str]) -> SeedOptions {
    let mut args = vec![
        "--reps".to_string(),
        "1".to_string(),
        "--prime-ms".to_string(),
        "0".to_string(),
    ];
    args.extend(extra.iter().map(|s| s.to_string()));
    standard_options(&args, 1)
}

fn output(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "zqcbench-replacement-{}-{}.csv",
        std::process::id(),
        name
    ))
}

#[test]
fn standard_defaults_cover_the_whole_manifest_at_tier_one() {
    let opts = options(&[]);
    assert_eq!(opts.rows, ["all"]);
    assert_eq!(opts.max_gib, 48.0);
    assert_eq!(opts.bench.regime, "zqcbench");
    assert_eq!(opts.bench.reps, 1);
    assert_eq!(opts.bench.prime_ms, 0);
    assert_eq!(opts.bench.n_spec, "1");
    assert_eq!(opts.bench.dtypes, ["c64", "f64"]);
}

#[test]
fn timing_csv_header_is_stable_without_running_a_measurement() {
    let csv = output("header-only");
    let results = crate::report::Results::default();
    let census = crate::report::Census::declared("zqcbench", "1", "1", 1, &[], &[], &[]);
    results
        .write_csv(&csv.to_string_lossy(), &census)
        .expect("header-only CSV");
    let text = std::fs::read_to_string(&csv).unwrap();
    let _ = std::fs::remove_file(csv);
    assert_eq!(text.lines().count(), 1);
    assert_eq!(
        text,
        "case,group,dtype,engine,threads,m,n,k,macs,seconds,spread,prepare_s,gflops,regular_a,regular_b,notes,regime,family,order,batch,row,status,note,total_ms,per_item_us,samples_ms,rayon_threads,vendor_threads,case_m,case_n,case_k,layout,base_case\n"
    );
}

#[test]
fn standard_options_follow_the_timing_v2_recorder_contract() {
    // The recorder's rows, as a binary with this binary's engines takes them.
    let rows = crate::ENGINE_ORDER.join(",");
    let opts = options(&[
        "--rows",
        rows.as_str(),
        "--dtype",
        "c64,f64",
        "--family",
        "pbc_r_ri_gdf_hf_corpus/coulomb.matrix",
    ]);
    assert_eq!(opts.bench.engines, crate::ENGINE_ORDER.to_vec());
    assert_eq!(opts.bench.dtypes, ["c64", "f64"]);
    assert!(opts.bench.case_selected(
        "pbc_r_ri_gdf_hf_corpus/coulomb.matrix",
        "pbc_r_ri_gdf_hf_corpus/coulomb.matrix",
    ));
    assert!(!opts.bench.case_selected(
        "pbc_r_ri_bse_corpus/response.static",
        "pbc_r_ri_bse_corpus/response.static",
    ));
}

#[test]
fn standard_run_times_one_canonical_call_per_row() {
    let manifest = SeedManifest::corpus();
    let csv = output("one-call-per-row");
    let rows = crate::ENGINE_ORDER.join(",");
    let mut opts = options(&[
        "--family",
        "pbc_r_ri_bse_corpus/response.static",
        "--rows",
        rows.as_str(),
        "--csv",
    ]);
    opts.csv = Some(csv.clone());
    let status = with_exec(|exec| run(&opts, manifest, exec));
    assert_eq!(status, ExitCode::SUCCESS);

    let text = std::fs::read_to_string(&csv).expect("the standard run CSV");
    let header = text.lines().next().expect("the campaign CSV header");
    assert_eq!(
        header.split(',').count(),
        33,
        "the 33-column consumer contract"
    );
    assert!(header.starts_with("case,group,dtype,engine,threads,m,n,k,macs,seconds,"));
    assert!(header.ends_with("case_m,case_n,case_k,layout,base_case"));
    let lines: Vec<_> = text.lines().skip(1).collect();
    let engines = crate::ENGINE_ORDER.len();
    assert_eq!(
        lines.len(),
        2 * engines,
        "the declared grid carries the skipped f64 cells"
    );
    assert_eq!(
        lines.iter().filter(|line| line.contains(",ok,")).count(),
        engines,
        "one timed call through each engine, not one per k-point of the call's metadata"
    );
    assert_eq!(
        lines
            .iter()
            .filter(|line| line.contains(",skipped,"))
            .count(),
        engines
    );
    assert!(lines
        .iter()
        .filter(|line| line.contains(",skipped,"))
        .all(|line| line.contains("not the row's storage type (c64)")));
    assert!(lines.iter().all(|line| line.contains("response.static")));
    assert!(lines.iter().all(|line| !line.contains("call002")));
    // The row is not realized, so its call is named by the row alone: no
    // recorded site tag, and no provenance scope.
    assert!(text.contains("call=pbc_r_ri_bse_corpus/response.static; source=seeded"));
    assert!(!text.contains('@'));
    assert!(!text.contains("zqcbench-seed"));
    assert!(text.contains("seeded"));
    assert!(!text.contains("scope="));
    let _ = std::fs::remove_file(csv);
}

#[test]
fn successful_run_census_records_planner_route_by_engine() {
    let manifest = SeedManifest::corpus();
    let opts = options(&[
        "--control",
        "layout=a=nlm;b=m;c=ln",
        "--base",
        "scale=0.25",
        "--family",
        "pbc_r_ri_gw_corpus/sigma.green",
        "--dtype",
        "c64",
    ]);
    with_exec(|exec| {
        let mut selection = verify::Selection::new(manifest, &opts, exec, false);
        let selected = selection.calls[0].clone();
        let route = super::super::call::RouteEvidence {
            base: "base".to_string(),
            selected: "selected".to_string(),
            changed: true,
        };
        let rows: Vec<_> = crate::ENGINE_ORDER
            .iter()
            .map(|engine| ("c64", *engine))
            .collect();
        record_successful_census(&mut selection, &selected, &opts, &rows, Some(&route));
        for &engine in crate::ENGINE_ORDER {
            let (_, note) = selection
                .census
                .note_of(&selected.id(), "c64", engine)
                .expect("a successful census cell");
            if engine == "plan" {
                for field in [
                    "planner_route_base=base",
                    "planner_route_selected=selected",
                    "planner_route_changed=true",
                ] {
                    assert!(note.contains(field), "plan: missing {field}: {note}");
                }
            } else {
                for field in [
                    "planner_route_base=not_applicable",
                    "planner_route_selected=not_applicable",
                    "planner_route_changed=not_applicable",
                ] {
                    assert!(note.contains(field), "{engine}: missing {field}: {note}");
                }
            }
        }
    });
}

#[test]
fn standard_usage_has_no_parallel_normal_verification_command() {
    let text = usage();
    assert!(!text.contains("seed-verify"));
    assert!(!text.contains("seed-run"));
}
