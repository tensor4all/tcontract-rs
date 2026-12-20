//! Standard `zqcbench verify` and `seed-accept`: the rows of the manifest
//! through the engines and the port against its artifacts.
//!
//! An engine's output is compared three ways, each where it exists: against
//! the first engine's output of the same call, against the same engine run
//! on the conjugate written out (a row that reads B conjugated), and against
//! the same engine run on B stored row-major (a call that stores it
//! reversed).  Every call runs on the operands the seed generator makes; the
//! outputs the application recorded are evidence the corpus keeps, and this
//! command does not load them.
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
use tcontract_bench::seed::contract;
use tcontract_bench::seed::generator::SeedElem;
use tcontract_bench::seed::golden::Golden;
use tcontract_bench::seed::manifest::{Realization, Row, SeedManifest, SitePlan};
use tcontract_exec::Exec;

use super::call::{self, call_name, conjugate_view_plans, Call, CallSpec, Source, L2};
use super::{peak_rss_bytes, print_environment, size, SeedOptions, FAILED, INCOMPLETE};
use crate::engines::run::run_operands;
use crate::engines::{distance, problem_with, BenchElem, Distance, Measured};
use crate::report::{Census, Table};
use crate::Options as BenchOptions;

/// The relative Frobenius error two outputs of one call agree to.
const TOLERANCE: f64 = 1e-10;

/// `seed-accept`: the port against its golden fixture, the accepted
/// manifest, and the record against the binding of the manifest.
pub fn accept(opts: &SeedOptions, manifest: &SeedManifest, exec: &mut Exec<'_>) -> ExitCode {
    print_environment(opts, manifest);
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
    let parsed = contract::contract();
    println!(
        "  generator contract: {} ({}), read from the vendored bytes",
        parsed.generator.id,
        contract::SCHEMA
    );
    println!(
        "  kconserv       : derived from the mesh {:?}, {} k-points, sha256 {}",
        manifest.momentum.mesh.as_slice(),
        manifest.momentum.nk(),
        manifest
            .momentum
            .mesh
            .digest()
            .unwrap_or_else(|error| format!("refused: {error}"))
    );

    println!("\n== the record of the realizations, against the binding of the manifest");
    let binding = &manifest.momentum.record;
    // The binding is held to the corpus record's pin already: `Golden::vendored`
    // ran `vendored::check_pins`, which fails unless the vendored README pins
    // the record file at the digest the compiled-in corpus binds, so what is
    // left here is the accepted report.  The fixture bytes themselves are a
    // test fixture the normal binary neither embeds nor reads (the `record`
    // module of the lib, tests only).
    println!(
        "accepted: momentum.record binds {} ({}): the corpus's pinned digest, \
         held at sha256 {}, {} realized and {} stated rows as the static corpus's, \
         reference mesh {:?}, kconserv {}",
        binding.file,
        binding.schema,
        binding.sha256,
        manifest.rows.iter().filter(|row| row.is_realized()).count(),
        manifest
            .rows
            .iter()
            .filter(|row| row.is_plan_only())
            .count(),
        manifest.momentum.mesh.as_slice(),
        manifest
            .momentum
            .mesh
            .digest()
            .unwrap_or_else(|error| format!("refused: {error}"))
    );
    status
}

/// The manifest's account of itself in the report's words.
fn counts(manifest: &SeedManifest) -> String {
    let tier = |tier: u8| manifest.rows.iter().filter(|row| row.tier == tier).count();
    format!(
        "{} rows ({} tier 1, {} tier 2); {} tensors; {} realized rows, {} stated as plan only",
        manifest.rows.len(),
        tier(1),
        tier(2),
        manifest.tensors.len(),
        manifest.rows.iter().filter(|row| row.is_realized()).count(),
        manifest
            .rows
            .iter()
            .filter(|row| row.is_plan_only())
            .count()
    )
}

/// What keeps a row from running here.  A row is never shrunk, nor given
/// extents other than the reference, to make it run.
#[derive(Clone)]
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
        reason: &'static str,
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
    index: usize,
    row: &Row,
    opts: &SeedOptions,
) -> (Option<SitePlan>, Option<Blocker>) {
    if let Some(Realization::PlanOnly { reason, sites }) = &row.realization {
        return (
            None,
            Some(Blocker::PlanOnly {
                bytes: row.numbers.footprint,
                sites: *sites,
                reason,
            }),
        );
    }
    let plan = manifest.plan(index);
    if row.tier == 2 {
        let unplanned = match &plan {
            Ok(_) => None,
            Err(problems) => Some(problems[0].clone()),
        };
        return (
            plan.ok(),
            Some(Blocker::Tier2 {
                bytes: row.numbers.footprint,
                unplanned,
            }),
        );
    }
    let plan = match plan {
        Ok(plan) => plan,
        Err(problems) => return (None, Some(Blocker::NoPlan(problems[0].clone()))),
    };
    if row.numbers.footprint as f64 / (1u64 << 30) as f64 > opts.max_gib {
        return (
            Some(plan),
            Some(Blocker::AboveCap {
                bytes: row.numbers.footprint,
                cap_gib: opts.max_gib,
            }),
        );
    }
    (Some(plan), None)
}

/// One selected call, prepared once for `run` and for `verify`.  No metadata
/// and no name: `call()` makes them at the point the loop reaches them, so a
/// bad `--call` is refused at the same place as today (run: before the
/// blocker; verify: only after the dtype filter).
#[derive(Clone)]
pub(super) struct Selected<'a> {
    pub row: &'a Row,
    pub index: usize,
    pub base_seed: u64,
    pub source: Source,
    /// `L2`'s factor; `reverse_b` is always true for an L2 call.
    pub factor: Option<f64>,
    /// The `SitePlan` at the target extents: the reference extents, or the
    /// L2-scaled extents; `None` for a plan-only row or a row without one.
    pub plan: Option<SitePlan>,
    /// Decided from the reference footprint (`plan_and_blocker`), never from
    /// the scaled extents.
    pub blocker: Option<Blocker>,
    /// `"f64"` / `"c64"`; `None` without a plan.
    pub dtype: Option<&'static str>,
}

impl Selected<'_> {
    /// `(metadata, name)`: [`call::metadata`] (a bad `--call` dies here, exit
    /// code 2, at the same place as before) and [`call_name`].
    pub(super) fn call(&self, opts: &SeedOptions) -> (Vec<u64>, String) {
        let metadata = match call::metadata(self.row, &opts.call) {
            Ok(metadata) => metadata,
            Err(error) => crate::die(&error),
        };
        let name = call_name(self.row, &metadata);
        (metadata, name)
    }

    pub(super) fn l2(&self) -> Option<L2> {
        self.factor.map(|factor| L2 {
            factor,
            reverse_b: true,
        })
    }

    pub(super) fn spec<'s>(&'s self, metadata: &'s [u64], name: &'s str) -> CallSpec<'s> {
        CallSpec {
            row: self.row,
            plan: self
                .plan
                .as_ref()
                .expect("a row without a blocker has its plan"),
            metadata,
            name,
        }
    }

    fn declared(&self) -> crate::corpus::Declared {
        call::declared(self.row)
    }
}

/// The selected calls and the census grid they declare, built once for `run`
/// and for `verify`.  `registry = true` (verify) also computes the reference
/// plan and blocker of every manifest row for the registry; `registry =
/// false` (run) computes them for the selected rows only.
pub(super) struct Selection<'a> {
    pub calls: Vec<Selected<'a>>,
    pub census: Census,
    shapes: Vec<(Option<SitePlan>, Option<Blocker>)>,
}

impl<'a> Selection<'a> {
    /// Selects the rows (`--rows`, `--tiers`, `--case`/`--family`), dies on a
    /// `--rows` name that is no row of the selected tiers, and plans each
    /// selected row at the reference extents or the L2-scaled extents.
    pub fn new(
        manifest: &'a SeedManifest,
        opts: &SeedOptions,
        exec: &Exec<'_>,
        registry: bool,
    ) -> Selection<'a> {
        let all = opts.rows.iter().any(|row| row == "all");
        let wanted: Vec<&String> = opts
            .rows
            .iter()
            .filter(|row| row.as_str() != "all")
            .collect();
        let mut picked: Vec<usize> = Vec::new();
        for (index, row) in manifest.rows.iter().enumerate() {
            let named = wanted.iter().any(|name| name.as_str() == row.name());
            if (all || named) && opts.tiers.contains(&row.tier) {
                picked.push(index);
            }
        }
        for name in &wanted {
            if !picked
                .iter()
                .any(|&index| manifest.rows[index].name() == name.as_str())
            {
                crate::die(&format!(
                    "--rows {name:?}: no row of that name in the selected tiers"
                ));
            }
        }
        let shapes: Vec<(Option<SitePlan>, Option<Blocker>)> = if registry {
            (0..manifest.rows.len())
                .map(|index| plan_and_blocker(manifest, index, &manifest.rows[index], opts))
                .collect()
        } else {
            Vec::new()
        };
        let base_seed = opts.base_seed(manifest);
        let calls: Vec<Selected<'a>> = picked
            .into_iter()
            .filter(|&index| {
                let name = manifest.rows[index].name();
                opts.bench.case_selected(name, name)
            })
            .map(|index| {
                let row = &manifest.rows[index];
                let (reference_plan, mut blocker) = if registry {
                    shapes[index].clone()
                } else {
                    plan_and_blocker(manifest, index, row, opts)
                };
                let source = match opts.l2 {
                    Some(_) => Source::OtherExtents,
                    None => Source::Seeded,
                };
                let (plan, dtype) = if row.is_plan_only() {
                    (None, None)
                } else if let Some(factor) = opts.l2 {
                    let l2 = L2 {
                        factor,
                        reverse_b: true,
                    };
                    // One transformation of the reference plan: the labels
                    // and the operands' per-label extents are scaled, the
                    // numbers derived again -- the row is not interpreted a
                    // second time.
                    let transformed = reference_plan
                        .as_ref()
                        .map(|plan| plan.with_extents(|extent| l2.of(extent)));
                    match transformed {
                        Some(Ok(plan)) => {
                            let dtype = if call::all_real(manifest, &plan) {
                                "f64"
                            } else {
                                "c64"
                            };
                            (Some(plan), Some(dtype))
                        }
                        Some(Err(problems)) => {
                            if blocker.is_none() {
                                blocker = Some(Blocker::NoPlan(problems[0].clone()));
                            }
                            (None, None)
                        }
                        // A tier-2 row whose reference plan was refused has
                        // its Tier2 blocker already.
                        None => (None, None),
                    }
                } else {
                    let dtype = reference_plan.as_ref().map(|plan| {
                        if call::all_real(manifest, plan) {
                            "f64"
                        } else {
                            "c64"
                        }
                    });
                    (reference_plan, dtype)
                };
                Selected {
                    row,
                    index,
                    base_seed,
                    source,
                    factor: opts.l2,
                    plan,
                    blocker,
                    dtype,
                }
            })
            .collect();
        let cases: Vec<crate::corpus::Declared> = calls.iter().map(Selected::declared).collect();
        let census = Census::declared(
            &opts.bench.regime,
            &opts.bench.n_spec,
            &opts.bench.batch,
            exec.budget(),
            &cases,
            &opts.bench.dtypes,
            &opts.bench.exec_order(),
        );
        Selection {
            calls,
            census,
            shapes,
        }
    }

    /// Every manifest row's reference plan and blocker, in registry order;
    /// only `registry = true` fills it.
    pub fn shapes(&self) -> &[(Option<SitePlan>, Option<Blocker>)] {
        &self.shapes
    }

    /// Marks every declared cell of `call`'s row skipped with `note`.
    pub fn skip(&mut self, call: &Selected<'_>, opts: &SeedOptions, note: &str) {
        for dtype in &opts.bench.dtypes {
            for engine in opts.bench.exec_order() {
                self.census
                    .mark_skipped(call.row.name(), dtype, &engine, note);
            }
        }
    }

    /// Marks every declared cell of `call`'s row of a dtype other than
    /// `own` skipped: the row runs in one storage type only.
    pub fn skip_other_dtypes(&mut self, call: &Selected<'_>, opts: &SeedOptions, own: &str) {
        let note = format!("not the row's storage type ({own})");
        for dtype in &opts.bench.dtypes {
            if dtype != own {
                for engine in opts.bench.exec_order() {
                    self.census
                        .mark_skipped(call.row.name(), dtype, &engine, &note);
                }
            }
        }
    }

    /// The census of one selected call after its engines ran: `ok` per ran
    /// engine, every failed engine skipped with its own reason, the other
    /// dtypes skipped once a dtype ran, and a generic skip only for a call
    /// whose engines neither ran nor failed (so a specific failure's note
    /// is never overwritten).
    pub fn finish_call_census(
        &mut self,
        call: &Selected<'_>,
        opts: &SeedOptions,
        dtype: Option<&str>,
        engines_ok: &[String],
        engines_failed: &[(String, String)],
    ) {
        let Some(dtype) = dtype else { return };
        for engine in engines_ok {
            self.census.mark_ok(call.row.name(), dtype, engine);
        }
        for (engine, reason) in engines_failed {
            for asked in &opts.bench.dtypes {
                self.census
                    .mark_skipped(call.row.name(), asked, engine, reason);
            }
        }
        if !engines_ok.is_empty() {
            self.skip_other_dtypes(call, opts, dtype);
        }
        if engines_ok.is_empty() && engines_failed.is_empty() {
            self.skip(call, opts, "no call went through the engines");
        }
    }

    /// Whether `row` was selected: the registry's `sel` column.
    pub fn selected(&self, row: &Row) -> bool {
        self.calls.iter().any(|call| call.row.name() == row.name())
    }
}

/// Standard `verify`.
pub fn run(opts: &SeedOptions, manifest: &SeedManifest, exec: &mut Exec<'_>) -> ExitCode {
    print_environment(opts, manifest);
    let mut selection = Selection::new(manifest, opts, exec, true);
    // Every row of the manifest with what this run does with it, tier by
    // tier: a row is never left out.  A row's calls share one status.
    registry(manifest, &selection);

    // The selected calls, through the engines.
    let bench = opts.correctness();
    let mut outcome = Outcome::default();
    for index in 0..selection.calls.len() {
        let selected = selection.calls[index].clone();
        debug_assert_eq!(manifest.rows[selected.index].name(), selected.row.name());
        if let Some(dtype) = selected.dtype {
            if !opts.bench.dtypes.iter().any(|requested| requested == dtype) {
                selection.skip(
                    &selected,
                    opts,
                    &format!("not the row's storage type ({dtype})"),
                );
                continue;
            }
        }
        // The call this run exercises: the k-points `--call` names, the
        // Gamma point for a name it does not.
        let (metadata, name) = selected.call(opts);
        let mut engines_ok = Vec::new();
        let mut engines_failed: Vec<(String, String)> = Vec::new();
        {
            println!("\n== {name}: ");
            if let Some(blocker) = &selected.blocker {
                let why = format!(
                    "{}, {}",
                    blocker.short().trim_start_matches("NOT RUN: "),
                    blocker.detail()
                );
                outcome.not_run(&name, &why);
                // The declared cells: skipped with the blocker's own words,
                // as the run command does.
                selection.skip(&selected, opts, &blocker.detail());
                continue;
            }
            // The row's storage type, decided with its plan in
            // `Selection::new`, dispatches the call's element type.
            if selected.dtype == Some("f64") {
                run_call::<f64>(
                    manifest,
                    &selected,
                    &name,
                    &metadata,
                    &bench,
                    exec,
                    &mut outcome,
                    &mut engines_ok,
                    &mut engines_failed,
                );
            } else {
                run_call::<Complex<f64>>(
                    manifest,
                    &selected,
                    &name,
                    &metadata,
                    &bench,
                    exec,
                    &mut outcome,
                    &mut engines_ok,
                    &mut engines_failed,
                );
            }
        }
        selection.finish_call_census(
            &selected,
            opts,
            selected.dtype,
            &engines_ok,
            &engines_failed,
        );
    }
    outcome.report();
    if outcome.mismatches == 0 {
        println!("\nall comparisons within tolerance");
    }
    if let Some(path) = &opts.csv {
        if let Err(error) = selection.census.write_csv(&path.to_string_lossy()) {
            eprintln!("zqcbench: cannot write {}: {error}", path.display());
            return ExitCode::from(FAILED);
        }
        println!("wrote {}", path.display());
    }
    if let Some(path) = &opts.bench.census_csv {
        if let Err(error) = selection.census.write_csv(path) {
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

/// Every row of the manifest: its size and what this run does with it, tier
/// by tier; then the reasons of the rows not run.
fn registry(manifest: &SeedManifest, selection: &Selection<'_>) {
    println!(
        "\n== the manifest: {} rows, tier by tier",
        manifest.rows.len()
    );
    let mut table = Table::new(&["row", "tier", "A+B+C", "sel", "here"]);
    // Per tier: the rows runnable here, and the rest.
    let mut counted = [[0usize; 2]; 2];
    let mut groups: [Vec<(&Row, &Blocker)>; 3] = Default::default();
    for (row, (_, blocker)) in manifest.rows.iter().zip(selection.shapes()) {
        let tier = usize::from(row.tier == 2);
        let here = match blocker {
            Some(blocker) => {
                counted[tier][1] += 1;
                groups[blocker.kind()].push((row, blocker));
                blocker.short().to_string()
            }
            None => {
                counted[tier][0] += 1;
                "seeded at the reference extents".to_string()
            }
        };
        table.row(vec![
            row.name().to_string(),
            row.tier.to_string(),
            size(row.numbers.footprint),
            if selection.selected(row) { "yes" } else { "" }.to_string(),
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

/// What the run found.
#[derive(Default)]
struct Outcome {
    calls: usize,
    arms: usize,
    /// Engine arms whose output disagreed with another engine, with the
    /// written-out conjugate or with the tensor stored row-major.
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

/// Run a call on the operands the seed generator makes for it, and compare
/// what the engines wrote.
#[allow(clippy::too_many_arguments)]
fn run_call<T>(
    manifest: &SeedManifest,
    selected: &Selected<'_>,
    name: &str,
    metadata: &[u64],
    bench: &BenchOptions,
    exec: &mut Exec<'_>,
    outcome: &mut Outcome,
    engines_ok: &mut Vec<String>,
    engines_failed: &mut Vec<(String, String)>,
) where
    T: BenchElem + SeedElem,
{
    let name = name.to_string();
    let l2 = selected.l2();
    let made = call::seeded(
        manifest,
        selected.base_seed,
        selected.spec(metadata, &name),
        exec,
        l2,
    );
    let Some(call) = kept(outcome, &name, made) else {
        return;
    };
    let Some(call) = kept(outcome, &name, call.with_rounding_bound(exec)) else {
        return;
    };
    let call: Call<T> = call;
    // A call stored with B reversed is read against the same tensor,
    // row-major, by every engine.
    let row_major: Option<Measured<T>> = match l2.filter(|l2| l2.reverse_b) {
        Some(l2) => {
            let plain = L2 {
                factor: l2.factor,
                reverse_b: false,
            };
            let made = call::seeded(
                manifest,
                selected.base_seed,
                selected.spec(metadata, &name),
                exec,
                Some(plain),
            )
            .and_then(|plain| plain.with_rounding_bound(exec));
            let Some(plain) = kept(outcome, &name, made) else {
                return;
            };
            let plain: Call<T> = plain;
            Some(measure(&plain, bench, exec))
        }
        None => None,
    };
    let dtype = if T::NAME == "f64" { "f64" } else { "c64" };
    // The manifest's own sides: at the reference extents they are what its
    // `gemm` says, and scaled with the extents otherwise.
    let gemm = call.sized.gemm();
    let alias = if call.alias() {
        "; A and B are one buffer"
    } else {
        ""
    };
    println!(
        "   {} operands ({}): {} x {} x {} batch {}, {} MACs; A+B {}{alias}",
        selected.source.name(),
        dtype,
        gemm.m,
        gemm.n,
        gemm.k,
        gemm.batch,
        call.sized.macs(),
        size(call.bytes)
    );
    if let Some(l2) = l2 {
        println!(
            "   extents x{} of the reference, B stored with its axes reversed; \
             away_from_reference_extents: unverified",
            l2.factor
        );
    }
    if let Some(Realization::Realized(realized)) = &selected.row.realization {
        println!(
            "   one of the row's calls ({}); the corpus gives the binary {}: {}",
            realized.calls,
            realized.coefficient,
            realized.tag(metadata)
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
    let view_a = if call.conj_a {
        Op::Conjugate
    } else {
        Op::Identity
    };
    let view_b = if call.conj_b {
        Op::Conjugate
    } else {
        Op::Identity
    };
    if let Err(error) = problem_with::<T>(&call.sized, view_a, view_b) {
        outcome
            .disagreements
            .push(format!("{name}: the engines cannot take the call: {error}"));
        outcome.mismatches += 1;
        return;
    }
    let mut written_out: Option<Measured<T>> = None;
    if call.conj_a || call.conj_b {
        // What the conjugate views are checked against: each conjugated
        // role's bytes written out into an array of its own.  Which roles
        // are conjugated is the row's declaration, and the report names it.
        let roles = match (call.conj_a, call.conj_b) {
            (true, true) => "A and B are",
            (true, false) => "A is",
            _ => "B is",
        };
        println!("   {roles} read conjugated: first the conjugate written out, then the view");
        let materialized = call.materialized();
        let measured = measure(&materialized, bench, exec);
        outcome.arms += measured.rows.len();
        for (engine, reason) in &measured.failed {
            outcome
                .disagreements
                .push(format!("{name}: {engine} did not run: {reason}"));
            outcome.mismatches += 1;
            engines_failed.push((engine.clone(), reason.clone()));
        }
        written_out = Some(measured);
        if let Err(reason) = conjugate_view_plans::<T>(&call.sized, call.conj_a, call.conj_b) {
            outcome.no_conj_view.push(format!(
                "{name}: plan does not take the conjugate views: {reason}"
            ));
        }
    }
    let measured = measure(&call, bench, exec);
    outcome.calls += 1;
    outcome.arms += measured.rows.len();
    for (engine, reason) in &measured.failed {
        outcome
            .disagreements
            .push(format!("{name}: {engine} did not run: {reason}"));
        outcome.mismatches += 1;
        engines_failed.push((engine.clone(), reason.clone()));
    }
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
        let mut line = format!("   {engine:<6}");
        let mut apart_from_the_others = false;
        for (what, apart) in [
            ("vs the first engine", first),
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
