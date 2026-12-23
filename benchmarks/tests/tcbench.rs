//! Small runnable gate for the shared corpus, known values, thread wiring and
//! the `--family` selection of the three benches that share the engines.
use std::process::Command;

/// One bench binary of this package run to the end: its exit code, stdout and
/// stderr.
fn bench(bin: &str, args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(bin).args(args).output().expect("run");
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn tcbench(args: &[&str]) -> (Option<i32>, String, String) {
    bench(env!("CARGO_BIN_EXE_tcbench"), args)
}

/// How many declared cases a `run`/`verify` banner says it is about to do;
/// `None` when there is no banner, so nothing ran.
fn declared_count(stdout: &str) -> Option<usize> {
    let line = stdout.lines().find(|l| l.contains(" declared cases at "))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

/// The trimmed cells of one printed table line.
fn cells(line: &str) -> Vec<&str> {
    line.split('|').map(str::trim).collect()
}

/// The cells of the table line whose first cell is `first`.
fn row_of<'a>(table: &[&'a str], first: &str) -> Vec<&'a str> {
    table
        .iter()
        .map(|l| cells(l))
        .find(|c| c.first() == Some(&first))
        .unwrap_or_else(|| panic!("no {first} row in {table:#?}"))
}

#[test]
fn tcbench_verifies_requested_budgets() {
    for threads in ["1", "4", "8", "12"] {
        let (code, stdout, stderr) = tcbench(&[
            "verify",
            "--threads",
            threads,
            "--size",
            "0.001",
            "--dtype",
            "f64,c64",
        ]);
        assert!(code == Some(0), "{stdout}\n{stderr}");
        assert!(stdout.contains(&format!(
            "requested={threads} pool={threads} budget={threads}"
        )));
        assert!(stdout.contains("all comparisons within tolerance"));
    }
    let (code, _, _) = tcbench(&["verify", "--threads", "0"]);
    assert_eq!(code, Some(2));
}

/// `tcbench run` of one `--family` list on the smallest grid, at one thread
/// and one repetition: the exit code, the count of declared cases the banner
/// reports, and stderr.
fn run_families(extra: &[&str], family: &str) -> (Option<i32>, Option<usize>, String) {
    let mut args: Vec<&str> = [
        "run",
        "--size",
        "0.001",
        "--dtype",
        "f64",
        "--threads",
        "1",
        "--reps",
        "1",
        "--prime-ms",
        "0",
        "--rows",
        "plan",
    ]
    .to_vec();
    args.extend_from_slice(extra);
    args.extend(["--family", family]);
    let (code, stdout, stderr) = tcbench(&args);
    (code, declared_count(&stdout), stderr)
}

#[test]
fn without_the_permute_flag_a_family_entry_is_an_exact_id() {
    // A bare case name is its base cell, a tagged id that one variant, and
    // one tagged entry does not turn the bare names beside it into families.
    let (code, count, stderr) = run_families(&[], "ij-ik-kj");
    assert!(code == Some(0) && count == Some(1), "{stderr}");
    let (code, count, stderr) = run_families(&[], "ij-ik-kj@A=ki;B=jk;C=ji");
    assert!(code == Some(0) && count == Some(1), "{stderr}");
    let (code, count, stderr) = run_families(&[], "ij-ik-kj,ij-ik-kj@A=ki;B=jk;C=ji");
    assert!(code == Some(0) && count == Some(2), "{stderr}");
    // Under a mode the run declares, the bare case name is the whole family.
    let (code, count, stderr) = run_families(&["--permute", "all"], "ij-ik-kj");
    assert!(code == Some(0) && count == Some(8), "{stderr}");
}

#[test]
fn an_explicit_permute_none_is_obeyed() {
    // The flag is the caller's: a tagged entry does not flip `none` to `all`.
    // It names no cell under `none`, so `run` and `verify` refuse it before
    // anything is measured.
    let want = "tcbench: --family names no declared case under permute=none: \
               ij-ik-kj@A=ki;B=jk;C=ji; an explicit --permute none declares the base order \
               only: name a mode that declares the variant, or drop the flag, which a tagged \
               entry sets to all";
    let (code, count, stderr) = run_families(&["--permute", "none"], "ij-ik-kj@A=ki;B=jk;C=ji");
    assert_eq!(code, Some(2));
    assert_eq!(count, None, "nothing ran");
    assert_eq!(stderr.trim(), want);
    let (code, stdout, stderr) = tcbench(&[
        "verify",
        "--size",
        "0.001",
        "--dtype",
        "f64",
        "--threads",
        "1",
        "--rows",
        "plan",
        "--permute",
        "none",
        "--family",
        "ij-ik-kj@A=ki;B=jk;C=ji",
    ]);
    assert_eq!(code, Some(2));
    assert_eq!(declared_count(&stdout), None, "nothing ran: {stdout}");
    assert_eq!(stderr.trim(), want);
}

#[test]
fn an_unmatched_family_stops_run_and_verify_and_names_the_entry() {
    // A mistyped tag beside valid entries: refused, the entry named, and only
    // that entry.
    let family = "ij-ik-kj,ij-ik-kj@A=ik;B=jk;C=ij,ij-ik-kj@A=ik;B=kj;C=xy";
    let want =
        "tcbench: --family names no declared case under permute=all: ij-ik-kj@A=ik;B=kj;C=xy";
    let (code, count, stderr) = run_families(&[], family);
    assert_eq!((code, count), (Some(2), None));
    assert_eq!(stderr.trim(), want);
    let (code, stdout, stderr) = tcbench(&[
        "verify",
        "--size",
        "0.001",
        "--dtype",
        "f64",
        "--threads",
        "1",
        "--rows",
        "plan",
        "--family",
        family,
    ]);
    assert_eq!(code, Some(2));
    assert_eq!(declared_count(&stdout), None, "nothing ran: {stdout}");
    assert_eq!(stderr.trim(), want);
    // `info` selects nothing, so it is not refused.
    let (code, _, _) = tcbench(&["info", "--family", family]);
    assert_eq!(code, Some(0));
}

#[test]
fn the_qc_benches_refuse_a_family_entry_that_names_no_case() {
    for (bin, name, valid) in [
        (env!("CARGO_BIN_EXE_qcbench"), "qcbench", "ov_03/b_tau.A"),
        (
            env!("CARGO_BIN_EXE_zqcbench"),
            "zqcbench",
            "pbc_r_ri_gdf_hf_corpus/exchange.matrix",
        ),
    ] {
        let want = format!("{name}: --family names no declared case: bogus-id");
        for cmd in ["run", "verify"] {
            let family = format!("{valid},bogus-id");
            let (code, stdout, stderr) =
                bench(bin, &[cmd, "--threads", "1", "--family", family.as_str()]);
            assert_eq!(code, Some(2), "{name} {cmd}: {stdout}\n{stderr}");
            assert_eq!(declared_count(&stdout), None, "{name} {cmd}: {stdout}");
            assert_eq!(stderr.trim(), want, "{name} {cmd}");
        }
        // Alone, it is the same refusal, under this binary's own name.
        let (code, _, stderr) = bench(bin, &["verify", "--threads", "1", "--family", "bogus-id"]);
        assert_eq!(code, Some(2));
        assert_eq!(stderr.trim(), want, "{name}");
    }
}

#[test]
fn an_empty_selection_is_refused_before_a_pool_is_built() {
    // `--case` that removes every case, with a pool of two threads to build:
    // each binary refuses before the pool exists and before anything is
    // printed, under its own name, and the QC benches name no flag they do
    // not accept. `--reps 0` is refused the same way.
    for (bin, name) in [
        (env!("CARGO_BIN_EXE_tcbench"), "tcbench"),
        (env!("CARGO_BIN_EXE_qcbench"), "qcbench"),
        (env!("CARGO_BIN_EXE_zqcbench"), "zqcbench"),
    ] {
        let want = format!("{name}: --family/--case selects no declared case");
        for args in [
            vec!["verify", "--threads", "2", "--case", "no-such-case"],
            vec![
                "run",
                "--threads",
                "2",
                "--reps",
                "1",
                "--prime-ms",
                "1",
                "--case",
                "no-such-case",
            ],
        ] {
            let (code, stdout, stderr) = bench(bin, &args);
            assert_eq!(code, Some(2), "{name} {args:?}: {stdout}\n{stderr}");
            assert!(
                stdout.is_empty(),
                "{name} {args:?}: nothing is printed before the refusal, no pool and no \
                 environment: {stdout}"
            );
            assert!(
                stderr.trim().starts_with(&want),
                "{name} {args:?}: {stderr}"
            );
            if name != "tcbench" {
                assert!(
                    !stderr.contains("--permute") && !stderr.contains("case@tag"),
                    "{name} {args:?}: {stderr}"
                );
            }
        }
        let (code, stdout, stderr) = bench(bin, &["run", "--threads", "2", "--reps", "0"]);
        assert_eq!(code, Some(2), "{name}: {stdout}\n{stderr}");
        assert!(stdout.is_empty(), "{name}: {stdout}");
        let want = format!("{name}: --reps 0 leaves nothing to time");
        assert!(stderr.trim().starts_with(&want), "{name}: {stderr}");
    }
}

#[test]
fn zqcbench_engine_aliases_verify_and_empty_diagnostics_are_loud() {
    let bin = env!("CARGO_BIN_EXE_zqcbench");
    let family = "cd_x2camf_ccsd_t_corpus/T.energy.w_v";
    for flag in ["--rows", "--engines"] {
        let (code, stdout, stderr) = bench(
            bin,
            &[
                "verify",
                "--threads",
                "1",
                flag,
                "plan",
                "--dtype",
                "c64",
                "--tiers",
                "2",
                "--control",
                "work=1",
                "--max-gib",
                "2",
                "--family",
                family,
            ],
        );
        assert_eq!(code, Some(0), "{flag}: {stdout}\n{stderr}");
        assert!(stdout.contains("all comparisons within tolerance"));
        assert!(stdout.contains("execution_status=ok"));
    }

    for cmd in ["run", "verify"] {
        let (code, stdout, stderr) = bench(
            bin,
            &[
                cmd,
                "--threads",
                "2",
                "--control",
                "work=1",
                "--family",
                family,
            ],
        );
        assert_eq!(code, Some(2), "{cmd}: {stdout}\n{stderr}");
        assert!(stdout.is_empty(), "{cmd}: refused before pool construction");
        assert!(stderr.contains("outside the selected tiers"), "{stderr}");
    }

    let (code, stdout, stderr) = bench(
        bin,
        &[
            "verify",
            "--threads",
            "1",
            "--engines",
            "plan",
            "--control",
            "layout=base",
            "--dtype",
            "c64",
            "--family",
            "complex_ri_ghf_gks_corpus/coulomb.metric",
        ],
    );
    assert_eq!(code, Some(3), "{stdout}\n{stderr}");
    assert!(!stdout.contains("all comparisons within tolerance"));
    assert!(stdout.contains("1 selected call(s) not run"), "{stdout}");
}

/// One row of a `tcbench verify` invariance table, by column.
#[derive(Debug)]
struct Invariance<'a> {
    case: &'a str,
    dtype: &'a str,
    config: &'a str,
    layout: &'a str,
    err: &'a str,
    status: &'a str,
}

/// The invariance rows of a `tcbench verify` output: the data lines of the
/// tables between the header that has `rel err` and the main table. There is
/// one such table per dtype, f64 then c64.
fn invariance_rows(stdout: &str) -> Vec<Invariance<'_>> {
    stdout
        .lines()
        .skip_while(|l| !l.contains(" rel err "))
        .take_while(|l| !l.contains(" vs ttgt "))
        .filter(|l| l.contains('|') && !l.contains(" rel err "))
        .map(|l| {
            let c = cells(l);
            assert_eq!(c.len(), 6, "one cell per column: {c:?}");
            Invariance {
                case: c[0],
                dtype: c[1],
                config: c[2],
                layout: c[3],
                err: c[4],
                status: c[5],
            }
        })
        .collect()
}

/// The cells of the main table of a `tcbench verify` output, whose header has
/// `vs ttgt`: case, layout, dtype, m, n, k, the planner's algorithm, then the
/// engines' errors and the status.
fn main_rows(stdout: &str) -> Vec<Vec<&str>> {
    stdout
        .lines()
        .skip_while(|l| !l.contains(" vs ttgt "))
        .filter(|l| l.contains('|') && !l.contains(" vs ttgt "))
        .map(cells)
        .collect()
}

/// `tcbench verify --family ij-ik-kj` at the smallest size under `knobs`.
fn verify_under(knobs: &[(&str, &str)]) -> (Option<i32>, String, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tcbench"));
    cmd.args([
        "verify",
        "--size",
        "0.001",
        "--dtype",
        "f64",
        "--threads",
        "1",
        "--rows",
        "plan",
        "--family",
        "ij-ik-kj",
    ])
    .envs(knobs.iter().copied());
    let out = cmd.output().expect("run");
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn a_table_ends_with_its_last_row() {
    // A table is the blank line before it, its header, its rule and its rows:
    // `run` ends with the last row of its last table, and `verify` has one
    // blank line between its last table and the verdict.
    let (code, stdout, stderr) = tcbench(&[
        "run",
        "--size",
        "0.001",
        "--dtype",
        "f64,c64",
        "--threads",
        "1",
        "--reps",
        "1",
        "--prime-ms",
        "0",
        "--rows",
        "plan",
        "--case",
        "ij-ik-kj",
    ]);
    assert!(code == Some(0), "{stdout}\n{stderr}");
    let last = stdout.lines().next_back().expect("the ratio table");
    assert_eq!(cells(last)[0], "MEAN", "{stdout}");
    assert!(
        stdout.ends_with('\n') && !stdout.ends_with("\n\n"),
        "no blank line after the last row: {stdout:?}"
    );
    let (code, stdout, stderr) = verify_under(&[]);
    assert!(code == Some(0), "{stdout}\n{stderr}");
    assert!(
        stdout.ends_with("\n\nall comparisons within tolerance\n"),
        "{stdout:?}"
    );
}

#[test]
fn the_invariance_pass_checks_the_fixture_whatever_the_selection() {
    // One case that is not the fixture is selected; the fixture is still
    // proved at every order of `all`, 13 of them, in f64 and c64, under the
    // planner's configuration and under the packed driver forced.
    let (code, stdout, stderr) = verify_under(&[]);
    assert!(code == Some(0), "{stdout}\n{stderr}");
    let rows = invariance_rows(&stdout);
    assert_eq!(rows.len(), 52, "13 variants x 2 configurations x 2 dtypes");
    let mut cells_seen = std::collections::BTreeSet::new();
    for r in &rows {
        assert_eq!(r.case, "ijkl-imjn-lnkm", "the fixture, and only it: {r:?}");
        assert!(matches!(r.dtype, "f64" | "c64"), "{r:?}");
        assert!(matches!(r.config, "plan" | "packed"), "{r:?}");
        assert!(r.layout.starts_with("A="), "a variant, not the base: {r:?}");
        assert_eq!(r.status, "ok", "{r:?}");
        cells_seen.insert((r.dtype, r.config, r.layout));
    }
    assert_eq!(cells_seen.len(), 52, "no cell twice");
    // The main table holds the selected case only: none of the fixture's
    // variants is in the run's grid.
    let main = main_rows(&stdout);
    assert!(!main.is_empty());
    assert!(
        main.iter().all(|c| c[0] == "ij-ik-kj"),
        "the fixture's variants are in no other table: {main:?}"
    );

    // A pinned partition leaves one configuration, named `plan`.
    let (code, stdout, stderr) = verify_under(&[("TCBENCH_PARTITION", "2x2")]);
    assert!(code == Some(0), "{stdout}\n{stderr}");
    let rows = invariance_rows(&stdout);
    assert_eq!(rows.len(), 26, "13 variants x 1 configuration x 2 dtypes");
    assert!(
        rows.iter().all(|r| r.config == "plan" && r.status == "ok"),
        "{rows:?}"
    );

    // A knob that forces the packed driver without pinning a partition leaves
    // two, and `plan` is itself on the packed driver: the main table names the
    // algorithm the planner took for the selected case.
    let (code, stdout, stderr) = verify_under(&[("TCBENCH_MC", "64")]);
    assert!(code == Some(0), "{stdout}\n{stderr}");
    let rows = invariance_rows(&stdout);
    assert_eq!(rows.len(), 52, "13 variants x 2 configurations x 2 dtypes");
    assert!(rows.iter().all(|r| r.status == "ok"), "{rows:?}");
    let plan = rows.iter().filter(|r| r.config == "plan").count();
    assert_eq!((plan, rows.len() - plan), (26, 26));
    // Every f64 row of the main table, the known-value one and the selected
    // case's, names the algorithm the planner took.
    let main = main_rows(&stdout);
    assert!(!main.is_empty());
    assert!(
        main.iter()
            .filter(|c| c[2] == "f64")
            .all(|c| c[6] == "packed"),
        "{main:?}"
    );
}

#[test]
fn a_cell_that_cannot_be_planned_is_skipped_with_its_reason() {
    // Two knobs the library refuses together: no plan can be built at all, so
    // every invariance cell is a skip that names the reason, and the run still
    // fails, through its own cells in the main table.
    let (code, stdout, stderr) = verify_under(&[("TCBENCH_MC", "64"), ("TCBENCH_MC_PCT", "50")]);
    assert_eq!(code, Some(1), "{stdout}\n{stderr}");
    let rows = invariance_rows(&stdout);
    assert_eq!(
        rows.len(),
        4,
        "the fixture's base layout under two configurations, in two dtypes: {rows:?}"
    );
    for r in &rows {
        assert_eq!(r.layout, "base", "{r:?}");
        assert_eq!(r.err, "-", "nothing was compared: {r:?}");
        assert!(
            r.status
                .starts_with("SKIPPED: the base layout does not plan: "),
            "{r:?}"
        );
    }
    let main = main_rows(&stdout);
    assert_eq!(main.len(), 3, "{main:?}");
    assert!(
        main.iter()
            .all(|c| c.last().is_some_and(|s| s.starts_with("PLAN ERROR: "))),
        "{main:?}"
    );
    assert!(stdout.contains("comparison(s) FAILED"), "{stdout}");
}

#[test]
fn the_ratio_table_mean_row_stays_under_its_engines() {
    let (code, stdout, stderr) = tcbench(&[
        "run",
        "--size",
        "0.001",
        "--dtype",
        "f64,c64",
        "--threads",
        "1",
        "--reps",
        "1",
        "--prime-ms",
        "0",
        "--rows",
        "plan,packed",
        "--case",
        "ij-ik-kj",
    ]);
    assert!(code == Some(0), "{stdout}\n{stderr}");
    let start = stdout
        .lines()
        .position(|l| l.starts_with("=== complex efficiency ratio (c64 GF/s over f64 GF/s"))
        .expect("the c64/f64 ratio table");
    let table: Vec<&str> = stdout.lines().skip(start + 1).collect();
    assert_eq!(
        cells(table[0]),
        ["case", "layout", "plan c64/f64", "packed c64/f64"]
    );
    // One case is selected, so each engine's mean is that case's ratio.
    let case = row_of(&table, "ij-ik-kj");
    let mean = row_of(&table, "MEAN");
    assert_eq!(mean.len(), 4, "a cell per column: {mean:?}");
    assert_eq!(mean[1], "-", "the mean sits under no layout");
    let plan = mean[2].parse::<f64>().expect("plan's mean is a number");
    let packed = mean[3].parse::<f64>().expect("packed's mean is a number");
    assert_eq!(
        plan,
        case[2].parse::<f64>().expect("plan's ratio is a number")
    );
    assert_eq!(
        packed,
        case[3].parse::<f64>().expect("packed's ratio is a number")
    );
}
