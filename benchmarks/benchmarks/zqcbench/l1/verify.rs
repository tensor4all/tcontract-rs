//! Standard `zqcbench verify` and `seed-accept`: the rows of the manifest
//! through the engines and the port against its artifacts.
//!
//! An engine's output is compared four ways, each where it exists: against
//! the first engine's output of the same call, against the output the
//! application recorded for the call, against the same engine run on the
//! conjugate written out (a row that reads B conjugated), and against the
//! same engine run on B stored row-major (a call that stores it reversed).
//!
//! Two outputs agree when their relative Frobenius error is at most
//! [`TOLERANCE`].  A contraction whose sums cancel cannot be held to a
//! relative error: `complex_ri_ghf_gks_corpus/coulomb.metric` cancels by up
//! to 1e10, and an exactly summed binary64 product is still 1.9e-10 from the
//! exact one.  Outputs further apart than the tolerance are therefore agreed
//! when they lie elementwise within the contraction's rounding allowance
//! ([`Call::with_rounding_bound`]); the report says which of the two held,
//! and how much of the allowance was used.
//!
//! Every call's report ends with the process's peak resident size so far
//! (`VmHWM`; `peak_rss_bytes` in the CSV).  It is the high-water mark of the
//! whole process: one process per call makes it the call's own, and a process
//! that ran several reports the largest of them.

use std::process::ExitCode;

use num_complex::Complex;
use tcontract::api::Op;
use tcontract_bench::seed::bundle::AnchorBundle;
use tcontract_bench::seed::generator::SeedElem;
use tcontract_bench::seed::golden::Golden;
use tcontract_bench::seed::manifest::{
    Realization, RecordingStatus, Row, SeedManifest, Site, SitePlan,
};
use tcontract_exec::Exec;

use super::call::{self, conjugate_view_plans, Call, Source, L2};
use super::{peak_rss_bytes, print_environment, size, SeedOptions, FAILED, INCOMPLETE};
use crate::engines::run::run_operands;
use crate::engines::{distance, problem_with, BenchElem, Distance, Measured};
use crate::report::{Census, Table};
use crate::Options as BenchOptions;

/// The relative Frobenius error two outputs of one call agree to.
const TOLERANCE: f64 = 1e-10;

/// The calls an experimental `seed-*` command takes when `--rows` names none:
/// one of each kind, and what each one shows.
const ACCEPTANCE: [(&str, Source, Option<f64>, &str); 7] = [
    (
        "pbc_r_ri_gdf_hf_corpus/exchange.matrix",
        Source::Recorded,
        None,
        "a real anchor row whose A and B are one array and its conjugate view",
    ),
    (
        "pbc_r_ri_gdf_hf_corpus/energy.coulomb",
        Source::Recorded,
        None,
        "a real anchor row with a scalar output",
    ),
    (
        "complex_ri_ghf_gks_corpus/coulomb.metric",
        Source::Recorded,
        None,
        "a real anchor row that is float64 end to end",
    ),
    (
        "pbc_r_ri_gdf_hf_corpus/coulomb.matrix",
        Source::Seeded,
        None,
        "a row that is not an anchor: generated at the reference extents",
    ),
    (
        "pbc_r_ri_gdf_hf_corpus/coulomb.aux_density",
        Source::OtherExtents,
        Some(0.5),
        "changed extents and memory order, the L2 path's shapes: away from the \
         reference extents, where timing is unverified",
    ),
    (
        "pbc_r_ri_gw_corpus/screened.left",
        Source::Seeded,
        None,
        "a PBC row whose k-points (r = 27) are one call",
    ),
    (
        "complex_ri_ghf_gks_corpus/energy.trace",
        Source::Seeded,
        None,
        "a generated row of declared scope that reads B conjugated",
    ),
];

/// A call the run selected, and where its operands are to come from.
pub(super) struct Entry {
    pub row: String,
    pub source: Source,
    /// The factor of the L2 shapes for an [`Source::OtherExtents`] call.
    pub factor: Option<f64>,
    pub why: String,
}

/// `seed-accept`: the port against its golden fixture, the accepted
/// manifest, and the anchor bundle.
pub fn accept(opts: &SeedOptions, manifest: &SeedManifest, exec: &mut Exec<'_>) -> ExitCode {
    let bundle = match super::anchor_bundle(manifest, opts.anchor_bundle.as_deref()) {
        Ok(bundle) => bundle,
        Err(error) => {
            eprintln!("zqcbench: {error}");
            return ExitCode::from(FAILED);
        }
    };
    print_environment(opts, manifest, bundle.as_ref());
    let mut status = ExitCode::SUCCESS;

    println!("\n== golden fixture: the generator against the package's own bytes");
    let golden = match Golden::vendored() {
        Ok(golden) => golden,
        Err(error) => {
            println!("FAILED: {error}");
            return ExitCode::from(FAILED);
        }
    };
    let cases = match golden.reproduce(exec) {
        Ok(cases) => cases,
        Err(error) => {
            println!("FAILED: {error}");
            return ExitCode::from(FAILED);
        }
    };
    for case in &cases {
        println!(
            "{} {:<24} {:>5} elements  sha256 {}",
            if case.equal { "ok  " } else { "FAIL" },
            case.name,
            case.elements,
            case.sha256
        );
    }
    let equal = cases.iter().filter(|case| case.equal).count();
    println!(
        "{equal} of {} cases reproduced byte for byte on {} thread(s); {} tables",
        cases.len(),
        opts.threads,
        golden.tables.len()
    );
    if equal != cases.len() {
        status = ExitCode::from(FAILED);
    }

    println!("\n== seed manifest: the accepted counts, and what was read");
    match manifest.check_accepted() {
        Ok(()) => println!("accepted: {}", counts(manifest)),
        Err(error) => {
            println!("FAILED: {error}");
            status = ExitCode::from(FAILED);
        }
    }
    println!("  scope floats sha256 {}", manifest.scope_floats_sha256());
    println!("  row integers sha256 {}", manifest.row_integers_sha256());
    println!("  bundle files sha256 {}", manifest.bundle.files_sha256());

    println!("\n== anchor bundle: every file's size and SHA-256 against the manifest's index");
    match &bundle {
        Some(bundle) => {
            let bad = bundle
                .index()
                .files
                .iter()
                .filter(|file| {
                    !bundle
                        .load(file)
                        .is_ok_and(|bytes| bytes.len() as u64 == file.bytes)
                })
                .count();
            println!(
                "{}: {} files, {} bytes, {bad} not as indexed",
                bundle.dir().display(),
                bundle.index().files.len(),
                bundle.index().total_bytes
            );
            if bad > 0 {
                status = ExitCode::from(FAILED);
            }
        }
        None => {
            println!(
                "NOT VERIFIED: no anchor bundle was given (--anchor-bundle DIR, or \
                 ZQCBENCH_ANCHOR_BUNDLE)"
            );
            if status == ExitCode::SUCCESS {
                status = ExitCode::from(INCOMPLETE);
            }
        }
    }
    status
}

/// The manifest's account of itself, in the report's words.
fn counts(manifest: &SeedManifest) -> String {
    let rows = |test: fn(&Row) -> bool| manifest.rows.iter().filter(|row| test(row)).count();
    format!(
        "{} rows ({} tier 1, {} tier 2); {} tensors; rows by scope: {} measured_reference, {} \
         declared; by recording: {} exact_reference, {} other_extents_only, {} none; anchors: {} \
         rows, {} with every operand real",
        manifest.rows.len(),
        rows(|row| row.tier == 1),
        rows(|row| row.tier == 2),
        manifest.tensors.len(),
        rows(|row| row.scope_provenance.name() == "measured_reference"),
        rows(|row| row.scope_provenance.name() == "declared"),
        rows(|row| row.recording.status == RecordingStatus::ExactReference),
        rows(|row| row.recording.status == RecordingStatus::OtherExtentsOnly),
        rows(|row| row.recording.status == RecordingStatus::None),
        manifest.coverage.anchor_rows,
        manifest.coverage.anchor_rows_with_every_operand_real
    )
}

/// What keeps a row from running here.  A row is never shrunk, nor given
/// extents other than the reference, to make it run.
pub(super) enum Blocker {
    /// Tier 2: its size at the reference extents is beyond one host of this
    /// milestone.  `unplanned` says it has no plan there, on top.
    Tier2 {
        bytes: u64,
        unplanned: Option<String>,
    },
    /// Tier 2, with its call sites stated: what one call would read is said,
    /// and checked against the route, and the row is never generated,
    /// allocated or shrunk.
    PlanOnly {
        bytes: u64,
        sites: usize,
        reason: String,
    },
    /// A tensor of the row does not fit its equation at the reference extents.
    NoPlan(String),
    /// Above the caller's `--max-gib`.
    AboveCap { bytes: u64, cap_gib: f64 },
}

impl Blocker {
    /// The registry's cell.
    pub(super) fn short(&self) -> &'static str {
        match self {
            Blocker::Tier2 { .. } => "NOT RUN: tier 2",
            Blocker::PlanOnly { .. } => "NOT RUN: plan only (tier 2)",
            Blocker::NoPlan(_) => "NOT RUN: no plan",
            Blocker::AboveCap { .. } => "NOT RUN: above --max-gib",
        }
    }

    /// Which rule of the registry's list keeps the row out.
    fn kind(&self) -> usize {
        match self {
            Blocker::Tier2 { .. } | Blocker::PlanOnly { .. } => 0,
            Blocker::NoPlan(_) => 1,
            Blocker::AboveCap { .. } => 2,
        }
    }

    /// The row's own part of the reason; a call without a plan names itself.
    pub(super) fn detail(&self) -> String {
        match self {
            Blocker::Tier2 { bytes, unplanned } => format!(
                "A+B+C {}{}",
                size(*bytes),
                unplanned
                    .as_ref()
                    .map_or_else(String::new, |why| format!("; and no plan: {why}"))
            ),
            Blocker::PlanOnly {
                bytes,
                sites,
                reason,
            } => format!(
                "A+B+C {}; {sites} call site(s) stated, plan only: {reason}",
                size(*bytes)
            ),
            Blocker::NoPlan(why) => why.clone(),
            Blocker::AboveCap { bytes, .. } => format!("A+B+C {}", size(*bytes)),
        }
    }

    /// The row's A+B+C at the reference extents; none for a row without a
    /// plan.
    fn bytes(&self) -> u64 {
        match self {
            Blocker::Tier2 { bytes, .. }
            | Blocker::PlanOnly { bytes, .. }
            | Blocker::AboveCap { bytes, .. } => *bytes,
            Blocker::NoPlan(_) => 0,
        }
    }

    fn cap_gib(&self) -> f64 {
        match self {
            Blocker::AboveCap { cap_gib, .. } => *cap_gib,
            _ => 0.0,
        }
    }
}

/// The plan of a row's call at the reference extents, and what keeps the
/// row from running: its tier, its tensors not fitting its equation, or its
/// size.
pub(super) fn plan_and_blocker(
    manifest: &SeedManifest,
    row: &Row,
    site: &Site,
    opts: &SeedOptions,
) -> (Option<SitePlan>, Option<Blocker>) {
    if let Some(Realization::PlanOnly { reason, sites }) = &row.realization {
        return (
            None,
            Some(Blocker::PlanOnly {
                bytes: row.footprint_bytes,
                sites: *sites,
                reason: reason.clone(),
            }),
        );
    }
    let plan = manifest.plan(site);
    if row.tier == 2 {
        let unplanned = match &plan {
            Ok(_) => None,
            Err(problems) => Some(problems[0].clone()),
        };
        return (
            plan.ok(),
            Some(Blocker::Tier2 {
                bytes: row.footprint_bytes,
                unplanned,
            }),
        );
    }
    let plan = match plan {
        Ok(plan) => plan,
        Err(problems) => return (None, Some(Blocker::NoPlan(problems[0].clone()))),
    };
    if row.footprint_bytes as f64 / (1u64 << 30) as f64 > opts.max_gib {
        return (
            Some(plan),
            Some(Blocker::AboveCap {
                bytes: row.footprint_bytes,
                cap_gib: opts.max_gib,
            }),
        );
    }
    (Some(plan), None)
}

/// What the run does with a row it can run: its recorded operands when the
/// bundle holds them, generated operands otherwise.
fn runs_on(row: &Row, bundle: Option<&AnchorBundle>) -> Result<&'static str, String> {
    if !row.anchor.available {
        return Ok("generated at the reference extents");
    }
    match bundle {
        Some(_) => Ok("recorded operands (anchor)"),
        None => Err(
            "the anchor bundle was not given: an anchor row is not regenerated in place of \
             its recorded operands"
                .to_string(),
        ),
    }
}

/// The calls the run selected.
pub(super) fn selection(manifest: &SeedManifest, opts: &SeedOptions) -> Vec<Entry> {
    if opts.rows.is_empty() {
        return ACCEPTANCE
            .iter()
            .map(|&(row, source, factor, why)| Entry {
                row: row.to_string(),
                source,
                factor,
                why: why.to_string(),
            })
            .collect();
    }
    let all = opts.rows.iter().any(|row| row == "all");
    let wanted: Vec<&String> = opts
        .rows
        .iter()
        .filter(|row| row.as_str() != "all")
        .collect();
    let mut entries = Vec::new();
    let named = |row: &Row| wanted.iter().any(|name| name.as_str() == row.name());
    for row in manifest.rows.iter().filter(|row| all || named(row)) {
        if !opts.tiers.contains(&row.tier) {
            continue;
        }
        entries.push(Entry {
            source: match opts.l2 {
                Some(_) => Source::OtherExtents,
                None if opts.seeded || !row.anchor.available => Source::Seeded,
                None => Source::Recorded,
            },
            factor: opts.l2,
            why: String::new(),
            row: row.name(),
        });
    }
    for name in &wanted {
        if !entries.iter().any(|entry| &entry.row == *name) {
            crate::die(&format!(
                "--rows {name:?}: no row of that name in the selected tiers"
            ));
        }
    }
    entries
}

/// Standard `verify`.
pub fn run(opts: &SeedOptions, manifest: &SeedManifest, exec: &mut Exec<'_>) -> ExitCode {
    let bundle = match super::anchor_bundle(manifest, opts.anchor_bundle.as_deref()) {
        Ok(bundle) => bundle,
        Err(error) => {
            eprintln!("zqcbench: {error}");
            return ExitCode::from(FAILED);
        }
    };
    let entries = selection(manifest, opts)
        .into_iter()
        .filter(|entry| opts.bench.case_selected(&entry.row, &entry.row))
        .collect::<Vec<_>>();
    print_environment(opts, manifest, bundle.as_ref());
    let cases = entries
        .iter()
        .filter_map(|entry| {
            manifest
                .rows
                .iter()
                .find(|row| row.name() == entry.row)
                .map(|row| call::declared_for_row(&entry.row, row))
        })
        .collect::<Vec<_>>();
    let mut census = Census::declared(
        &opts.bench.regime,
        &opts.bench.n_spec,
        &opts.bench.batch,
        exec.budget(),
        &cases,
        &opts.bench.dtypes,
        &opts.bench.exec_order(),
    );

    // Every row of the manifest with what this run does with it, tier by
    // tier: a row is never left out.  A row's calls share one status.
    let shapes: Vec<(Option<SitePlan>, Option<Blocker>)> = (0..manifest.rows.len())
        .map(|index| {
            let site = manifest.canonical_site(index);
            plan_and_blocker(manifest, &manifest.rows[index], &site, opts)
        })
        .collect();
    registry(manifest, &shapes, bundle.as_ref(), |row| {
        entries.iter().any(|entry| entry.row == row.name())
    });

    // The selected calls, through the engines.
    let bench = opts.correctness();
    let base_seed = opts.base_seed(manifest);
    let mut outcome = Outcome::default();
    for entry in &entries {
        let Some(index) = manifest.rows.iter().position(|row| row.name() == entry.row) else {
            continue;
        };
        let row = &manifest.rows[index];
        let dtype = shapes[index].0.as_ref().map(|plan| {
            if call::all_real(manifest, plan) {
                "f64"
            } else {
                "c64"
            }
        });
        if let Some(dtype) = dtype {
            if !opts.bench.dtypes.iter().any(|requested| requested == dtype) {
                skip_row(
                    &mut census,
                    row,
                    opts,
                    &format!("not the row's storage type ({dtype})"),
                );
                continue;
            }
        }
        // The call this run exercises: the k-points `--call` names, the
        // Gamma point for a name it does not.
        let metadata = match call::metadata(row, &opts.call) {
            Ok(metadata) => metadata,
            Err(error) => crate::die(&error),
        };
        let mut engines_ok = Vec::new();
        let site = manifest.canonical_site(index);
        {
            println!("\n== {}: {}", site.name(row), entry.why);
            if let Some(blocker) = &shapes[index].1 {
                let why = format!(
                    "{}, {}",
                    blocker.short().trim_start_matches("NOT RUN: "),
                    blocker.detail()
                );
                outcome.not_run(&site.name(row), &why);
                continue;
            }
            if entry.source == Source::Recorded {
                if let Err(why) = runs_on(row, bundle.as_ref()) {
                    outcome.not_run(&site.name(row), &why);
                    continue;
                }
            }
            let plan = shapes[index]
                .0
                .as_ref()
                .expect("a row without a blocker has its plan");
            let args = CallArgs {
                base_seed,
                source: entry.source,
                metadata: metadata.clone(),
                // An L2 call stores B with its axes reversed.
                l2: entry.factor.map(|factor| L2 {
                    factor,
                    reverse_b: true,
                }),
            };
            if call::all_real(manifest, plan) {
                run_call::<f64>(
                    manifest,
                    &bundle,
                    row,
                    &site,
                    plan,
                    args,
                    &bench,
                    exec,
                    &mut outcome,
                    &mut engines_ok,
                );
            } else {
                run_call::<Complex<f64>>(
                    manifest,
                    &bundle,
                    row,
                    &site,
                    plan,
                    args,
                    &bench,
                    exec,
                    &mut outcome,
                    &mut engines_ok,
                );
            }
        }
        if let Some(dtype) = dtype {
            for engine in &engines_ok {
                census.mark_ok(&entry.row, dtype, engine);
            }
            if !engines_ok.is_empty() {
                skip_other_dtypes(&mut census, row, opts, dtype);
            }
            if engines_ok.is_empty() {
                let note = shapes[index]
                    .1
                    .as_ref()
                    .map(|blocker| blocker.detail())
                    .unwrap_or_else(|| "no call went through the engines".to_string());
                skip_row(&mut census, row, opts, &note);
            }
        }
    }
    outcome.report();
    if outcome.mismatches == 0 {
        println!("\nall comparisons within tolerance");
    }
    if let Some(path) = &opts.csv {
        if let Err(error) = census.write_csv(&path.to_string_lossy()) {
            eprintln!("zqcbench: cannot write {}: {error}", path.display());
            return ExitCode::from(FAILED);
        }
        println!("wrote {}", path.display());
    }
    if let Some(path) = &opts.bench.census_csv {
        if let Err(error) = census.write_csv(path) {
            eprintln!("zqcbench: cannot write {path}: {error}");
            return ExitCode::from(FAILED);
        }
        println!("wrote {path}");
    }
    if outcome.mismatches > 0 {
        ExitCode::from(FAILED)
    } else if outcome.not_run > 0 {
        ExitCode::from(INCOMPLETE)
    } else {
        ExitCode::SUCCESS
    }
}

fn skip_row(census: &mut Census, row: &Row, opts: &SeedOptions, note: &str) {
    for dtype in &opts.bench.dtypes {
        for engine in opts.bench.exec_order() {
            census.mark_skipped(&row.name(), dtype, &engine, note);
        }
    }
}

fn skip_other_dtypes(census: &mut Census, row: &Row, opts: &SeedOptions, own: &str) {
    let note = format!("not the row's storage type ({own})");
    for dtype in &opts.bench.dtypes {
        if dtype != own {
            for engine in opts.bench.exec_order() {
                census.mark_skipped(&row.name(), dtype, &engine, &note);
            }
        }
    }
}

/// Every row of the manifest: its scope, what is recorded of it, its size,
/// and what this run does with it; then the reasons of the rows not run.
fn registry(
    manifest: &SeedManifest,
    shapes: &[(Option<SitePlan>, Option<Blocker>)],
    bundle: Option<&AnchorBundle>,
    selected: impl Fn(&Row) -> bool,
) {
    println!(
        "\n== the manifest: {} rows, tier by tier",
        manifest.rows.len()
    );
    let mut table = Table::new(&[
        "row",
        "tier",
        "scope",
        "recording",
        "calls",
        "A+B+C",
        "sel",
        "here",
    ]);
    // Per tier: the rows runnable here, and the rest.
    let mut counted = [[0usize; 2]; 2];
    let mut groups: [Vec<(&Row, &Blocker)>; 3] = Default::default();
    for (row, (_, blocker)) in manifest.rows.iter().zip(shapes) {
        let tier = usize::from(row.tier == 2);
        let here = match blocker {
            Some(blocker) => {
                counted[tier][1] += 1;
                groups[blocker.kind()].push((row, blocker));
                blocker.short().to_string()
            }
            None => match runs_on(row, bundle) {
                Ok(what) => {
                    counted[tier][0] += 1;
                    what.to_string()
                }
                Err(why) => {
                    counted[tier][1] += 1;
                    format!("NOT RUN: {why}")
                }
            },
        };
        table.row(vec![
            row.name(),
            row.tier.to_string(),
            row.scope_provenance.name().to_string(),
            row.recording.status.name().to_string(),
            row.calls.to_string(),
            size(row.footprint_bytes),
            if selected(row) { "yes" } else { "" }.to_string(),
            here,
        ]);
    }
    table.print();
    println!(
        "tier 1: {} row(s) runnable here, {} not; tier 2: {} row(s) runnable, {} not",
        counted[0][0], counted[0][1], counted[1][0], counted[1][1]
    );

    println!("\n== not run here, and why");
    for (kind, rows) in groups.into_iter().enumerate() {
        if rows.is_empty() {
            continue;
        }
        let bytes = |largest: bool| {
            let mut sizes: Vec<u64> = rows.iter().map(|(_, blocker)| blocker.bytes()).collect();
            sizes.sort_unstable();
            size(if largest {
                sizes.pop().unwrap_or(0)
            } else {
                sizes[0]
            })
        };
        let n = rows.len();
        match kind {
            0 => println!(
                "   tier 2 ({n} rows): A+B+C at the reference extents is {} to {}, more than \
                 one host of this milestone holds.  The rows are not shrunk, and timing away \
                 from the reference extents is unverified",
                bytes(false),
                bytes(true)
            ),
            1 => println!(
                "   no plan at the reference extents ({n} rows): a tensor of the row does not \
                 fit its equation there.  The row is not generated, with any extents"
            ),
            _ => println!(
                "   above --max-gib {} ({n} rows): A+B+C at the reference extents, as large as \
                 {}.  Raise --max-gib to run them; they are not shrunk",
                rows[0].1.cap_gib(),
                bytes(true)
            ),
        }
        for (row, blocker) in rows {
            let line = match kind {
                1 => blocker.detail(),
                _ => format!("{}: {}", row.name(), blocker.detail()),
            };
            println!("      {line}");
        }
    }
}

/// Where a call's operands come from, for [`run_call`].
struct CallArgs {
    base_seed: u64,
    source: Source,
    /// The k-points of the call's metadata names.
    metadata: Vec<u64>,
    l2: Option<L2>,
}

/// What the run found.
#[derive(Default)]
struct Outcome {
    calls: usize,
    arms: usize,
    /// Engine arms whose output disagreed with another engine, with the
    /// recorded output, with the written-out conjugate or with the tensor
    /// stored row-major.
    mismatches: usize,
    disagreements: Vec<String>,
    /// Comparisons that held only to the contraction's rounding allowance.
    bounded: Vec<String>,
    /// Engines that did not take the conjugate view of B.
    no_conj_view: Vec<String>,
    not_run: usize,
    not_run_calls: Vec<String>,
    /// The largest peak resident size a call ended at.
    peak: u64,
}

impl Outcome {
    fn not_run(&mut self, call: &str, why: &str) {
        println!("   NOT RUN: {why}");
        self.not_run += 1;
        self.not_run_calls.push(format!("{call}: {why}"));
    }

    fn report(&self) {
        println!(
            "\n== {} call(s) through the engines, {} engine arm(s): {} arm(s) disagreed, {} \
             engine arm(s) did not take a conjugate view, {} selected call(s) not run",
            self.calls,
            self.arms,
            self.mismatches,
            self.no_conj_view.len(),
            self.not_run
        );
        for line in self
            .disagreements
            .iter()
            .chain(&self.no_conj_view)
            .chain(&self.not_run_calls)
        {
            println!("   {line}");
        }
        println!(
            "   {} comparison(s) held only to the contraction's rounding allowance (sums that \
             cancel), not to {TOLERANCE:.0e} relatively",
            self.bounded.len()
        );
        for line in &self.bounded {
            println!("   {line}");
        }
        if self.calls > 0 {
            println!(
                "   peak RSS at the end of the last call: {} (the process's VmHWM, so the \
                 largest call's when one process ran several)",
                size(self.peak)
            );
        }
    }
}

/// How two outputs of a call stand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Agreement {
    /// Within [`TOLERANCE`], relatively.
    Tight,
    /// Beyond that, and elementwise within the contraction's rounding
    /// allowance.
    Bounded,
    /// Neither.
    Apart,
}

fn agreement(apart: Distance) -> Agreement {
    if apart.relative.is_finite() && apart.relative <= TOLERANCE {
        Agreement::Tight
    } else if apart.within(TOLERANCE) {
        Agreement::Bounded
    } else {
        Agreement::Apart
    }
}

/// What was made for the call, or `None` after the reason it was not was
/// recorded.
fn kept<T>(outcome: &mut Outcome, call: &str, made: Result<T, String>) -> Option<T> {
    match made {
        Ok(made) => Some(made),
        Err(error) => {
            outcome.not_run(call, &error);
            None
        }
    }
}

/// One call through every engine, in the engine order, once each.
fn measure<T: BenchElem>(call: &Call<T>, bench: &BenchOptions, exec: &mut Exec<'_>) -> Measured<T> {
    run_operands(&call.sized, bench, exec, &call.inputs(), None, true)
}

/// Run a call and compare what the engines wrote.
fn run_call<T>(
    manifest: &SeedManifest,
    bundle: &Option<AnchorBundle>,
    row: &Row,
    site: &Site,
    plan: &SitePlan,
    args: CallArgs,
    bench: &BenchOptions,
    exec: &mut Exec<'_>,
    outcome: &mut Outcome,
    engines_ok: &mut Vec<String>,
) where
    T: BenchElem + SeedElem,
{
    let made = match args.source {
        Source::Recorded => call::recorded(
            bundle.as_ref().expect("a recorded call has its bundle"),
            row,
            site,
            plan,
        ),
        Source::Seeded | Source::OtherExtents => call::seeded(
            manifest,
            args.base_seed,
            row,
            site,
            plan,
            &args.metadata,
            exec,
            args.l2,
        ),
    };
    let Some(call) = kept(outcome, &site.name(row), made) else {
        return;
    };
    let Some(call) = kept(outcome, &site.name(row), call.with_rounding_bound(exec)) else {
        return;
    };
    let call: Call<T> = call;
    // A call stored with B reversed is read against the same tensor,
    // row-major, by every engine.
    let row_major: Option<Measured<T>> = match args.l2.filter(|l2| l2.reverse_b) {
        Some(l2) => {
            let plain = L2 {
                factor: l2.factor,
                reverse_b: false,
            };
            let made = call::seeded(
                manifest,
                args.base_seed,
                row,
                site,
                plan,
                &args.metadata,
                exec,
                Some(plain),
            )
            .and_then(|plain| plain.with_rounding_bound(exec));
            let Some(plain) = kept(outcome, &site.name(row), made) else {
                return;
            };
            let plain: Call<T> = plain;
            Some(measure(&plain, bench, exec))
        }
        None => None,
    };
    let name = call.name.clone();
    let dtype = if T::NAME == "f64" { "f64" } else { "c64" };
    // The manifest's own sides: at the reference extents they are what its
    // `gemm` says, and scaled with the extents otherwise.
    let gemm = call::gemm(&call.sized);
    let alias = if call.alias() {
        "; A and B are one buffer"
    } else {
        ""
    };
    println!(
        "   {} operands ({}; {} scope): {} x {} x {} batch {}, {} MACs; A+B {}{alias}",
        args.source.name(),
        dtype,
        call.provenance,
        gemm.0,
        gemm.1,
        gemm.2,
        gemm.3,
        call.sized.macs(),
        size(call.bytes)
    );
    if let Some(l2) = args.l2 {
        println!(
            "   extents x{} of the reference, B stored with its axes reversed; \
             away_from_reference_extents: unverified",
            l2.factor
        );
    }
    if let Some(Realization::Realized(realized)) = &row.realization {
        println!(
            "   one call of the row's {} ({}); the corpus gives the binary {}: {}",
            row.calls,
            realized.calls,
            realized.coefficient,
            realized.tag(&args.metadata)
        );
        for (role, read) in [("A", &realized.a), ("B", &realized.b)] {
            println!(
                "      {role} = {}{}: {} elements of {}",
                read.describe(&realized.metadata),
                if read.conj { ", conjugated" } else { "" },
                read.elements,
                size(read.bytes)
            );
        }
    }
    if let Some((secs, elements)) = call.generation {
        println!(
            "   generated   : {secs:.3} s for {elements} elements ({:.1} M elements/s), outside \
             anything timed",
            elements as f64 / secs / 1e6
        );
    }
    let view = if call.conj_b {
        Op::Conjugate
    } else {
        Op::Identity
    };
    if let Err(error) = problem_with::<T>(&call.sized, Op::Identity, view) {
        outcome
            .disagreements
            .push(format!("{name}: the engines cannot take the call: {error}"));
        outcome.mismatches += 1;
        return;
    }
    let mut written_out: Option<Measured<T>> = None;
    if call.conj_b {
        // What the conjugate view is checked against: the conjugate, written
        // out into an array of B's own.
        println!("   B is read conjugated: first the conjugate written out, then the view");
        let materialized = call.materialized();
        let measured = measure(&materialized, bench, exec);
        outcome.arms += measured.rows.len();
        written_out = Some(measured);
        if let Err(reason) = conjugate_view_plans::<T>(&call.sized) {
            outcome.no_conj_view.push(format!(
                "{name}: plan does not take the conjugate view: {reason}"
            ));
        }
    }
    let measured = measure(&call, bench, exec);
    outcome.calls += 1;
    outcome.arms += measured.rows.len();
    let peak = peak_rss_bytes().unwrap_or(0);
    outcome.peak = outcome.peak.max(peak);
    println!(
        "   peak RSS    : {} (VmHWM, the process so far)",
        size(peak)
    );
    for ((engine, output), _) in measured.outputs.iter().zip(&measured.rows) {
        let allowance = call.allowance.as_deref();
        let of = |run: Option<&Measured<T>>| {
            run.and_then(|run| run.outputs.iter().find(|(other, _)| other == engine))
                .map(|(_, output_of)| distance(output, output_of, allowance))
        };
        let first = measured
            .agreement
            .iter()
            .find(|(other, _)| other == engine)
            .map(|(_, apart)| *apart);
        let recorded = call
            .recorded
            .as_ref()
            .map(|recorded| distance(output, recorded, allowance));
        let mut line = format!("   {engine:<6}");
        let mut apart_from_the_others = false;
        for (what, apart) in [
            ("vs the first engine", first),
            ("vs the recorded output", recorded),
            (
                "conjugate view vs the written-out conjugate",
                of(written_out.as_ref()),
            ),
            (
                "reversed B vs the same tensor row-major",
                of(row_major.as_ref()),
            ),
        ] {
            let Some(apart) = apart else {
                continue;
            };
            let use_of = apart
                .excess
                .map_or_else(String::new, |used| format!("{used:.3e}"));
            match agreement(apart) {
                Agreement::Tight => line.push_str(&format!(" {what} {:.1e}", apart.relative)),
                Agreement::Bounded => {
                    let part = apart.excess.unwrap_or(f64::NAN);
                    line.push_str(&format!(
                        " {what} {:.1e}, to the rounding allowance ({part:.3} of it)",
                        apart.relative
                    ));
                    outcome.bounded.push(format!(
                        "{name}: {engine} {what}: {:.1e} relatively, {part:.3} of the allowance",
                        apart.relative
                    ));
                }
                Agreement::Apart => {
                    line.push_str(&format!(
                        " {what} DISAGREES ({:.1e} relatively, {use_of} of the allowance)",
                        apart.relative
                    ));
                    outcome
                        .disagreements
                        .push(format!("{name}: {engine} {what}"));
                    apart_from_the_others = true;
                }
            }
        }
        if apart_from_the_others {
            outcome.mismatches += 1;
        }
        engines_ok.push(engine.clone());
        println!("{line}");
    }
    for (engine, _) in written_out.iter().flat_map(|written| &written.outputs) {
        if !measured.outputs.iter().any(|(other, _)| other == engine) {
            outcome.no_conj_view.push(format!(
                "{name}: {engine} did not run with the conjugate view"
            ));
        }
    }
}

#[cfg(test)]
mod tests;
