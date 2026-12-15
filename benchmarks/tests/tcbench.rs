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
            "ov_03/krccsd.t2.vvvv",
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
fn an_empty_selection_names_its_own_binary() {
    // `--case` that removes every case: each binary reports it under its own
    // name, and the QC benches name no flag they do not accept.
    for (bin, name) in [
        (env!("CARGO_BIN_EXE_tcbench"), "tcbench"),
        (env!("CARGO_BIN_EXE_qcbench"), "qcbench"),
        (env!("CARGO_BIN_EXE_zqcbench"), "zqcbench"),
    ] {
        let (code, stdout, stderr) =
            bench(bin, &["verify", "--threads", "1", "--case", "no-such-case"]);
        assert_eq!(code, Some(2), "{name}: {stdout}\n{stderr}");
        assert_eq!(declared_count(&stdout), None, "{name}: {stdout}");
        let want = format!("{name}: --family/--case selects no declared case");
        assert!(stderr.trim().starts_with(&want), "{name}: {stderr}");
        if name != "tcbench" {
            assert!(
                !stderr.contains("--permute") && !stderr.contains("case@tag"),
                "{name}: {stderr}"
            );
        }
    }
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
