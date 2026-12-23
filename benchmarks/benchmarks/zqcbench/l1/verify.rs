//! Standard `zqcbench verify` and `seed-accept`: the rows of the manifest
//! through the engines and the port against its artifacts.
//!
//! An engine's output is compared three ways, each where it exists: against
//! the first engine's output of the same call, against the same engine run
//! with either declared conjugate view written out, and against the same logical
//! tensor in zqcbench's row-major store for every non-base diagnostic layout.
//! Every call runs on the operands the seed generator makes; the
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
//! Every call's stdout report ends with the process's peak resident size so far
//! (`VmHWM`). It is the high-water mark of the whole process: one process per call
//! makes it the call's own, and a process that ran several reports the largest of
//! them. The CSV has no RSS column; the operand footprint guard is not an RSS cap.

use std::borrow::Cow;
use std::process::ExitCode;

use num_complex::Complex;
use tcontract::api::Op;
use tcontract_bench::seed::contract;
use tcontract_bench::seed::generator::SeedElem;
use tcontract_bench::seed::golden::Golden;
use tcontract_bench::seed::manifest::{Numbers, Realization, Row, SeedManifest, SitePlan};
use tcontract_bench::seed::solver::{self, ExtentTarget, Solution, SolveError};
use tcontract_exec::Exec;

use super::call::{self, call_name, conjugate_view_plans, Call, CallSpec, Source};
use super::control::{base_order, Control, ControlError, ControlKind, ZQC_POLICY};
use super::{peak_rss_bytes, print_environment, size, SeedOptions, FAILED, INCOMPLETE};
use crate::engines::run::run_operands;
use crate::engines::{distance, problem_with, BenchElem, Distance, Measured};
use crate::layout::LayoutOrder;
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

/// The execution fact of a diagnostic cell, separate from its scientific verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ExecutionStatus {
    Ok,
    NotApplicable,
    Unsolvable,
    AboveCap,
    RefusedByPolicy,
    Failed,
}

impl ExecutionStatus {
    pub(super) fn name(self) -> &'static str {
        match self {
            ExecutionStatus::Ok => "ok",
            ExecutionStatus::NotApplicable => "not_applicable",
            ExecutionStatus::Unsolvable => "unsolvable",
            ExecutionStatus::AboveCap => "above_cap",
            ExecutionStatus::RefusedByPolicy => "refused_by_policy",
            ExecutionStatus::Failed => "failed",
        }
    }
}

/// What keeps a row's reference plan from running here. Explicit diagnostics
/// transform that plan separately; no reference row is silently shrunk.
#[derive(Clone, Debug)]
pub(super) enum Blocker {
    /// Tier 2 is outside the default run and remains reference-blocked under
    /// a control. `unplanned` says it has no plan at the reference extents.
    Tier2 {
        bytes: u64,
        unplanned: Option<String>,
    },
    /// Tier 2, with its route call sites stated. The reference shape is never
    /// generated, allocated or shrunk; only a separate transformed abstract L2
    /// diagnostic can pass this blocker.
    PlanOnly {
        bytes: u64,
        sites: usize,
        reason: &'static str,
    },
    /// A tensor of the row does not fit its equation at the reference extents.
    NoPlan(String),
    /// Above the caller's `--max-gib` (reference or realized, as the control says).
    AboveCap { bytes: u64, cap_gib: f64 },
    /// An L2 control is unsolvable or not applicable; the text is its typed error.
    Control {
        status: ExecutionStatus,
        reason: String,
    },
}

impl Blocker {
    /// The registry's cell.
    pub(super) fn short(&self) -> &'static str {
        match self {
            Blocker::Tier2 { .. } => "NOT RUN: tier 2",
            Blocker::PlanOnly { .. } => "NOT RUN: plan only (tier 2)",
            Blocker::NoPlan(_) => "NOT RUN: no plan",
            Blocker::AboveCap { .. } => "NOT RUN: above --max-gib",
            Blocker::Control { .. } => "NOT RUN: control not applicable or unsolvable",
        }
    }

    /// Which rule of the registry's list keeps the row out.
    fn kind(&self) -> usize {
        match self {
            Blocker::Tier2 { .. } | Blocker::PlanOnly { .. } => 0,
            Blocker::NoPlan(_) => 1,
            Blocker::AboveCap { .. } => 2,
            Blocker::Control { .. } => 1,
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
            Blocker::Control { reason, .. } => reason.clone(),
        }
    }

    fn execution_status(&self) -> ExecutionStatus {
        match self {
            Blocker::Tier2 { .. } | Blocker::PlanOnly { .. } => ExecutionStatus::RefusedByPolicy,
            Blocker::NoPlan(_) => ExecutionStatus::NotApplicable,
            Blocker::AboveCap { .. } => ExecutionStatus::AboveCap,
            Blocker::Control { status, .. } => *status,
        }
    }

    /// The row's A+B+C at the reference extents; none for a row without a
    /// plan.
    fn bytes(&self) -> u64 {
        match self {
            Blocker::Tier2 { bytes, .. }
            | Blocker::PlanOnly { bytes, .. }
            | Blocker::AboveCap { bytes, .. } => *bytes,
            Blocker::NoPlan(_) | Blocker::Control { .. } => 0,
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
    if row.tier == 2 && (opts.control.is_some() || !opts.tiers.contains(&2)) {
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
/// and no name: `call()` makes them when the loop reaches the selected row,
/// before its blocker or engine execution.
#[derive(Clone)]
pub(super) struct Selected<'a> {
    pub row: &'a Row,
    pub index: usize,
    pub base_seed: u64,
    pub control: Option<Control>,
    pub solution: Option<Solution>,
    /// The diagnostic's plan, or the reference plan for an ordinary L1 call.
    pub plan: Option<SitePlan>,
    /// The reference plan is retained even when the diagnostic plan is smaller.
    pub reference_plan: Option<SitePlan>,
    /// `None` means the diagnostic has no resolved layout; never borrow the base tag.
    pub layout: Option<LayoutOrder>,
    pub reference_blocker: Option<Blocker>,
    /// What actually blocks this selected cell. A new control may clear tier/cap
    /// blockers and admit a transformed plan-only abstract equation, never a
    /// realized route slice or a reference no-plan condition.
    pub blocker: Option<Blocker>,
    pub dtype: Option<&'static str>,
}

impl<'a> Selected<'a> {
    fn at_reference(
        manifest: &SeedManifest,
        row: &'a Row,
        index: usize,
        base_seed: u64,
        reference_plan: Option<SitePlan>,
        reference_blocker: Option<Blocker>,
    ) -> Self {
        let dtype = reference_plan.as_ref().map(|plan| {
            if call::all_real(manifest, plan) {
                "f64"
            } else {
                "c64"
            }
        });
        let layout = base_order(&call::row_case(row));
        Selected {
            row,
            index,
            base_seed,
            control: None,
            solution: None,
            plan: reference_plan.clone(),
            reference_plan,
            layout: Some(layout),
            reference_blocker: reference_blocker.clone(),
            blocker: reference_blocker,
            dtype,
        }
    }

    fn control_error(&mut self, status: ExecutionStatus, error: impl ToString) {
        self.blocker = Some(Blocker::Control {
            status,
            reason: error.to_string(),
        });
    }

    fn solve_error(&mut self, error: SolveError) {
        let status = match error {
            SolveError::NotApplicable { .. }
            | SolveError::UnknownDomain { .. }
            | SolveError::MissingRole { .. } => ExecutionStatus::NotApplicable,
            SolveError::InvalidTarget { .. }
            | SolveError::Unsolvable { .. }
            | SolveError::Overflow { .. }
            | SolveError::Plan { .. } => ExecutionStatus::Unsolvable,
        };
        self.control_error(status, error);
    }

    fn apply_control(&mut self, manifest: &SeedManifest, opts: &SeedOptions, control: Control) {
        self.control = Some(control.clone());
        self.layout = None;
        // Layout resolution depends on the equation alone. Do it before plan,
        // tier or base gates so `not_applicable` means resolution itself failed.
        match control.layout.resolve(&call::row_case(self.row)) {
            Ok(order) => self.layout = Some(order),
            Err(error) => {
                self.plan = None;
                self.solution = None;
                let status = match error {
                    ControlError::NotApplicable { .. } | ControlError::InvalidLayout { .. } => {
                        ExecutionStatus::NotApplicable
                    }
                    ControlError::Invalid(_) => ExecutionStatus::Unsolvable,
                };
                self.control_error(status, error);
                return;
            }
        }
        if self.row.is_plan_only() && control.is_legacy() {
            return;
        }
        if self.row.is_realized() {
            self.control_error(ExecutionStatus::NotApplicable, format!(
                "{}: a realized Rule 2A call has the route's reference shape; L2 controls are not applicable",
                self.row.name()
            ));
            return;
        }
        let reference = if self.row.is_plan_only() {
            let system = &manifest.systems[&self.row.system];
            match self.row.at(|domain| system.get(domain).copied()) {
                Ok(reference) => {
                    self.plan = Some(reference.clone());
                    self.reference_plan = Some(reference.clone());
                    reference
                }
                Err(problems) => {
                    self.plan = None;
                    self.control_error(ExecutionStatus::NotApplicable, problems.join("; "));
                    return;
                }
            }
        } else {
            let Some(reference) = self.reference_plan.clone() else {
                return;
            };
            reference
        };
        // Storage applicability is decided before solving, so footprint targets,
        // caps and evidence all use the same selected width.
        let intrinsic_real = call::all_real(manifest, &reference);
        let intrinsic = if intrinsic_real { "f64" } else { "c64" };
        if control.kind == ControlKind::DType && !intrinsic_real {
            self.control_error(ExecutionStatus::NotApplicable, format!(
                "{}: dtype condition requires exactly-real operands; complex values are never demoted and mixed rows are not promoted",
                self.row.name()
            ));
            return;
        }
        self.dtype = Some(control.dtype_name().unwrap_or(intrinsic));
        let element_bytes = if self.dtype == Some("f64") { 8 } else { 16 };
        if let Some(target) = control.extent_target() {
            let solved = if control.is_legacy() {
                match target {
                    ExtentTarget::Scale(factor) => {
                        solver::solve_legacy_scale(&reference, element_bytes, factor)
                    }
                    _ => solver::solve(
                        &reference,
                        &self.row.labels,
                        &ZQC_POLICY,
                        element_bytes,
                        target,
                    ),
                }
            } else {
                solver::solve(
                    &reference,
                    &self.row.labels,
                    &ZQC_POLICY,
                    element_bytes,
                    target,
                )
            };
            match solved {
                Ok(solution) => {
                    self.plan = Some(solution.plan.clone());
                    self.solution = Some(solution);
                }
                Err(error) => {
                    self.plan = None;
                    self.solution = None;
                    self.solve_error(error);
                    return;
                }
            }
        }

        let Some(plan) = self.plan.clone() else {
            return;
        };
        if control.is_legacy() {
            self.blocker = self.reference_blocker.clone();
            return;
        }
        let unchanged_extents = plan.labels == reference.labels;
        if self.row.is_plan_only() && unchanged_extents {
            self.blocker = self.reference_blocker.clone();
            return;
        }
        if self.row.tier == 2 && control.kind == ControlKind::Scale && unchanged_extents {
            self.blocker = self.reference_blocker.clone();
            return;
        }
        match self.storage_numbers() {
            Some(Ok(numbers)) => {
                if numbers.footprint as f64 / (1u64 << 30) as f64 > opts.max_gib {
                    self.blocker = Some(Blocker::AboveCap {
                        bytes: numbers.footprint,
                        cap_gib: opts.max_gib,
                    });
                } else {
                    self.blocker = None;
                }
            }
            Some(Err(error)) => self.solve_error(error),
            None => self.control_error(
                ExecutionStatus::Unsolvable,
                "the control has no realized plan",
            ),
        }
    }

    /// The byte counts in the selected storage type, with checked conversions.
    pub(super) fn storage_numbers(&self) -> Option<Result<Numbers, solver::SolveError>> {
        let plan = self.plan.as_ref()?;
        let element_bytes = if self.dtype == Some("f64") { 8 } else { 16 };
        Some(solver::storage_numbers(plan, element_bytes))
    }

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

    pub(super) fn id(&self) -> String {
        match &self.control {
            Some(control) => format!(
                "{}@{}",
                self.row.name(),
                control.id(self.layout.as_ref(), &call::row_case(self.row))
            ),
            None => self.row.name().to_string(),
        }
    }

    pub(super) fn evidence(&self, opts: &SeedOptions) -> String {
        let status = self
            .blocker
            .as_ref()
            .map_or(ExecutionStatus::Ok, Blocker::execution_status);
        self.evidence_with_status(opts, status)
    }

    pub(super) fn evidence_with_status(
        &self,
        opts: &SeedOptions,
        status: ExecutionStatus,
    ) -> String {
        let Some(control) = &self.control else {
            return String::new();
        };
        let reference_blocker = self
            .reference_blocker
            .as_ref()
            .map_or_else(|| "none".to_string(), |blocker| blocker.short().to_string());
        let reference_blocker_detail = self
            .reference_blocker
            .as_ref()
            .map_or_else(|| "none".to_string(), |blocker| blocker.detail());
        let layout_evidence =
            control.layout_evidence(self.layout.as_ref(), &call::row_case(self.row));
        let diagnostic_basis = if self.row.is_plan_only() && !control.is_legacy() {
            "abstract_equation_not_route_slice"
        } else if self.row.is_plan_only() {
            "reference_declaration"
        } else if self.row.is_realized() {
            "route_slice"
        } else {
            "whole_tensor"
        };
        let mut fields = vec![
            "l2_evidence=2".to_string(),
            format!("execution_status={}", status.name()),
            format!("diagnostic_basis={diagnostic_basis}"),
            format!("control={}", control.kind.name()),
            format!("target={}", control.target()),
            format!("base_control={}", control.base_evidence()),
            format!("reference_tier={}", self.row.tier),
            format!("reference_blocker={reference_blocker}"),
            format!("reference_blocker_detail={reference_blocker_detail}"),
            format!(
                "cap_policy={}",
                if control.is_legacy() {
                    "reference"
                } else {
                    "realized"
                }
            ),
            format!("max_gib={}", opts.max_gib),
            "cap_basis=operand_footprint_ABC".to_string(),
            format!("layout={layout_evidence}"),
            format!("dtype={}", self.dtype.unwrap_or("unavailable")),
            format!("value_source={}", Source::Seeded.name()),
        ];
        fields.push(format!(
            "layout_relation={}",
            self.layout.as_ref().map_or_else(
                || "unavailable".to_string(),
                |order| control.layout.relation(order, &call::row_case(self.row)),
            )
        ));
        if let Some(reference) = &self.reference_plan {
            fields.push(format!(
                "reference_extents={}",
                reference
                    .labels
                    .iter()
                    .map(|(label, extent)| format!("{label}:{extent}"))
                    .collect::<Vec<_>>()
                    .join(",")
            ));
            fields.push(format!(
                "reference_c64_footprint={}",
                reference.numbers.footprint
            ));
            let away = self.plan.as_ref().map(|plan| {
                if plan.labels != reference.labels {
                    "yes"
                } else {
                    "no"
                }
            });
            fields.push(format!(
                "away_from_reference_extents={}",
                away.unwrap_or("unavailable")
            ));
        } else {
            fields.push("away_from_reference_extents=unavailable".to_string());
        }
        if let Some(solution) = &self.solution {
            fields.push(format!("requested_extents={}", solution.extent_evidence()));
            fields.push(format!(
                "target_difference={}",
                solution.difference_evidence()
            ));
            if let ExtentTarget::Aspect { .. } = solution.target {
                fields.push("naux_policy=fixed".to_string());
            }
        } else {
            fields.push("requested_extents=reference".to_string());
            fields.push("target_difference=not_applicable".to_string());
        }
        if let Some(plan) = &self.plan {
            fields.push(format!(
                "realized_extents={}",
                plan.labels
                    .iter()
                    .map(|(label, extent)| format!("{label}:{extent}"))
                    .collect::<Vec<_>>()
                    .join(",")
            ));
            fields.push(format!("mac={}", plan.numbers.macs));
        }
        match self.storage_numbers() {
            Some(Ok(numbers)) => {
                fields.push(format!("operand_bytes={:?}", numbers.operand_bytes));
                fields.push(format!("footprint={}", numbers.footprint));
                fields.push(format!("peak={}", numbers.peak));
                fields.push(format!(
                    "intensity={}",
                    numbers.macs as f64 / numbers.footprint as f64
                ));
            }
            Some(Err(error)) => fields.push(format!("evidence_error={error}")),
            None => fields.push("realized_extents=unavailable".to_string()),
        }
        fields.join("; ")
    }

    fn declared(&self) -> crate::corpus::Declared {
        match &self.control {
            Some(control) => call::declared_control(self.row, control, self.layout.as_ref()),
            None => call::declared(self.row),
        }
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
                let (reference_plan, reference_blocker) = if registry {
                    shapes[index].clone()
                } else {
                    plan_and_blocker(manifest, index, row, opts)
                };
                let mut selected = Selected::at_reference(
                    manifest,
                    row,
                    index,
                    base_seed,
                    reference_plan,
                    reference_blocker,
                );
                if let Some(control) = opts.control.clone() {
                    selected.apply_control(manifest, opts, control);
                }
                selected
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

    pub(super) fn note_with_status(
        call: &Selected<'_>,
        opts: &SeedOptions,
        status: ExecutionStatus,
        reason: &str,
    ) -> String {
        if call.control.is_some() {
            format!(
                "{}; reason={reason}",
                call.evidence_with_status(opts, status)
            )
        } else {
            reason.to_string()
        }
    }

    /// Marks every declared cell of `call`'s row skipped with `note`.
    pub fn skip(&mut self, call: &Selected<'_>, opts: &SeedOptions, note: &str) {
        let status = call
            .blocker
            .as_ref()
            .map_or(ExecutionStatus::NotApplicable, Blocker::execution_status);
        self.skip_with_status(call, opts, status, note);
    }

    pub(super) fn skip_with_status(
        &mut self,
        call: &Selected<'_>,
        opts: &SeedOptions,
        status: ExecutionStatus,
        reason: &str,
    ) {
        let id = call.id();
        let note = Self::note_with_status(call, opts, status, reason);
        for dtype in &opts.bench.dtypes {
            for engine in opts.bench.exec_order() {
                self.census.mark_skipped(&id, dtype, &engine, &note);
            }
        }
    }

    /// Marks every declared cell of `call`'s row of a dtype other than
    /// `own` skipped: the row runs in one storage type only.
    pub fn skip_other_dtypes(&mut self, call: &Selected<'_>, opts: &SeedOptions, own: &str) {
        let reason = if call
            .control
            .as_ref()
            .is_some_and(|control| control.kind == ControlKind::DType)
        {
            format!("not the dtype control's target ({own})")
        } else {
            format!("not the row's storage type ({own})")
        };
        let id = call.id();
        let note = Self::note_with_status(call, opts, ExecutionStatus::NotApplicable, &reason);
        for dtype in &opts.bench.dtypes {
            if dtype != own {
                for engine in opts.bench.exec_order() {
                    self.census.mark_skipped(&id, dtype, &engine, &note);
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
        route: Option<&call::RouteEvidence>,
        early_error: Option<&str>,
    ) {
        let Some(dtype) = dtype else { return };
        let id = call.id();
        for engine in engines_ok {
            if call.control.is_some() {
                let route = route.expect("a successful diagnostic call has planner route evidence");
                self.census.mark_ok_with_note(
                    &id,
                    dtype,
                    engine,
                    &format!("{}; {}", call.evidence(opts), route.note_for(engine)),
                );
            } else {
                self.census.mark_ok(&id, dtype, engine);
            }
        }
        for (engine, reason) in engines_failed {
            let note = Self::note_with_status(call, opts, ExecutionStatus::Failed, reason);
            for asked in &opts.bench.dtypes {
                self.census.mark_skipped(&id, asked, engine, &note);
            }
        }
        if !engines_ok.is_empty() {
            self.skip_other_dtypes(call, opts, dtype);
        }
        if engines_ok.is_empty() && engines_failed.is_empty() {
            if let Some(reason) = early_error {
                self.skip_with_status(call, opts, ExecutionStatus::Failed, reason);
            } else {
                self.skip(call, opts, "no call went through the engines");
            }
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
        let dtype_requested = selected
            .dtype
            .is_some_and(|dtype| opts.bench.dtypes.iter().any(|requested| requested == dtype));
        if selected.control.is_none() && selected.dtype.is_some() && !dtype_requested {
            let dtype = selected.dtype.unwrap_or("unavailable");
            selection.skip(
                &selected,
                opts,
                &format!("not the row's storage type ({dtype})"),
            );
            continue;
        }
        // The call this run exercises: the k-points `--call` names, the
        // Gamma point for a name it does not.
        let (metadata, name) = selected.call(opts);
        let mut engines_ok = Vec::new();
        let mut engines_failed: Vec<(String, String)> = Vec::new();
        let mut route = None;
        outcome.early_error = None;
        {
            println!("\n== {name}: ");
            if let Some(blocker) = &selected.blocker {
                let why = format!(
                    "{}, {}",
                    blocker.short().trim_start_matches("NOT RUN: "),
                    blocker.detail()
                );
                outcome.not_run(&name, &why);
                if selected.control.is_some() {
                    println!("   {}", selected.evidence(opts));
                }
                // The declared cells: skipped with the blocker's own words,
                // as the run command does.
                selection.skip(&selected, opts, &blocker.detail());
                continue;
            }
            if selected.control.is_some() && selected.dtype.is_some() && !dtype_requested {
                let dtype = selected.dtype.unwrap_or("unavailable");
                let reason = format!("not the control's selected storage type ({dtype})");
                outcome.not_run(&name, &reason);
                selection.skip(&selected, opts, &reason);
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
                    &mut route,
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
                    &mut route,
                    &mut engines_ok,
                    &mut engines_failed,
                );
            }
        }
        if selected.control.is_some() {
            let status = if outcome.early_error.is_some() || !engines_failed.is_empty() {
                ExecutionStatus::Failed
            } else if engines_ok.is_empty() {
                ExecutionStatus::NotApplicable
            } else {
                ExecutionStatus::Ok
            };
            println!("   {}", selected.evidence_with_status(opts, status));
        }
        selection.finish_call_census(
            &selected,
            opts,
            selected.dtype,
            &engines_ok,
            &engines_failed,
            route.as_ref(),
            outcome.early_error.as_deref(),
        );
    }
    outcome.report();
    let no_diagnostic_executed = opts.control.is_some() && outcome.calls == 0;
    if no_diagnostic_executed && outcome.not_run == 0 {
        println!("   no diagnostic cell executed");
    }
    if outcome.mismatches == 0
        && (opts.control.is_none() || (outcome.not_run == 0 && outcome.calls > 0))
    {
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
    } else if outcome.not_run > 0 || no_diagnostic_executed {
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
                "   tier 2 ({n} rows): outside default tier 1, with A+B+C at the reference \
                 extents of {} to {}; ordinary rows may run explicitly with --tiers 2 \
                 without a control where the host --max-gib cap permits, never shrunk",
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
    /// Engines that did not take a declared conjugate view of A or B.
    no_conj_view: Vec<String>,
    not_run: usize,
    not_run_calls: Vec<String>,
    /// The current call's generation/planning error, retained for its census cells.
    early_error: Option<String>,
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
            outcome.early_error = Some(error.to_string());
            outcome.not_run(call, &error);
            None
        }
    }
}

/// One call through every engine, in the engine order, once each.
fn measure<T: BenchElem>(call: &Call<T>, bench: &BenchOptions, exec: &mut Exec<'_>) -> Measured<T> {
    run_operands(&call.sized, bench, exec, &call.inputs(), None, true)
}

fn canonical_output<'a, T: Copy>(
    values: &'a [T],
    plan: &SitePlan,
    order: &LayoutOrder,
) -> Result<Cow<'a, [T]>, String> {
    let base = base_order(&call::plan_case(plan));
    if order.c == base.c || order.c.len() < 2 {
        return Ok(Cow::Borrowed(values));
    }
    let extents = plan.extents(tcontract_bench::seed::manifest::Role::C);
    let slowest: Vec<usize> = order.c.iter().rev().copied().collect();
    let values = tcontract_bench::seed::generator::logical_order(values, &extents, Some(&slowest))
        .map_err(|error| error.to_string())?
        .collect();
    Ok(Cow::Owned(values))
}

/// Compare outputs in logical C order, not in their possibly different stores.
fn layout_distance<T: BenchElem>(
    selected_values: &[T],
    base_values: &[T],
    allowance: Option<&[f64]>,
    plan: &SitePlan,
    selected_order: &LayoutOrder,
    base_order: &LayoutOrder,
) -> Result<Distance, String> {
    let selected = canonical_output(selected_values, plan, selected_order)?;
    let base = canonical_output(base_values, plan, base_order)?;
    let allowance = allowance
        .map(|values| canonical_output(values, plan, selected_order))
        .transpose()?;
    Ok(distance(&selected, &base, allowance.as_deref()))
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
    route_out: &mut Option<call::RouteEvidence>,
    engines_ok: &mut Vec<String>,
    engines_failed: &mut Vec<(String, String)>,
) where
    T: BenchElem + SeedElem,
{
    let name = name.to_string();
    let diagnostic = selected.control.as_ref().map(|control| {
        (
            control,
            selected
                .layout
                .as_ref()
                .expect("a runnable control has a resolved layout"),
        )
    });
    let made = call::seeded(
        manifest,
        selected.base_seed,
        selected.spec(metadata, &name),
        exec,
        diagnostic,
    );
    let Some(call) = kept(outcome, &name, made) else {
        return;
    };
    let Some(call) = kept(outcome, &name, call.with_rounding_bound(exec)) else {
        return;
    };
    let call: Call<T> = call;
    if selected.control.is_some() {
        let route = call::route_evidence::<T>(
            selected
                .plan
                .as_ref()
                .expect("a runnable control has a plan"),
            selected
                .layout
                .as_ref()
                .expect("a runnable control has a resolved layout"),
            call.conj_a,
            call.conj_b,
        );
        let Some(route) = kept(outcome, &name, route) else {
            return;
        };
        println!(
            "   planner route: base={}, selected={}, changed={}",
            route.base, route.selected, route.changed
        );
        *route_out = Some(route);
    }
    // Every non-base layout is checked against the same logical tensor in
    // zqcbench's row-major store, with the transformed extents held fixed.
    let base_layout = base_order(&call::row_case(selected.row));
    let row_major: Option<Measured<T>> =
        if diagnostic.is_some() && selected.layout.as_ref() != Some(&base_layout) {
            let control = selected
                .control
                .as_ref()
                .expect("a layout comparison has its diagnostic");
            let made = call::seeded(
                manifest,
                selected.base_seed,
                selected.spec(metadata, &name),
                exec,
                Some((control, &base_layout)),
            )
            .and_then(|plain| plain.with_rounding_bound(exec));
            let Some(plain) = kept(outcome, &name, made) else {
                return;
            };
            let plain: Call<T> = plain;
            let compared = measure(&plain, bench, exec);
            outcome.arms += compared.rows.len();
            for (engine, reason) in &compared.failed {
                outcome.disagreements.push(format!(
                    "{name}: {engine} row-major comparison arm did not run: {reason}"
                ));
                outcome.mismatches += 1;
                engines_failed.push((engine.clone(), reason.clone()));
            }
            Some(compared)
        } else {
            None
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
        Source::Seeded.name(),
        dtype,
        gemm.m,
        gemm.n,
        gemm.k,
        gemm.batch,
        call.sized.macs(),
        size(call.bytes)
    );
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
        outcome.early_error = Some(error.to_string());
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
        let layout_apart = row_major
            .as_ref()
            .and_then(|run| run.outputs.iter().find(|(other, _)| other == engine))
            .map(|(_, base_output)| {
                layout_distance(
                    output,
                    base_output,
                    allowance,
                    selected.plan.as_ref().expect("a running call has a plan"),
                    selected
                        .layout
                        .as_ref()
                        .expect("a running comparison has a resolved layout"),
                    &base_layout,
                )
            });
        let layout_apart = match layout_apart {
            Some(Ok(apart)) => Some(apart),
            Some(Err(error)) => {
                outcome
                    .disagreements
                    .push(format!("{name}: {engine} layout comparison: {error}"));
                outcome.mismatches += 1;
                None
            }
            None => None,
        };
        let mut line = format!("   {engine:<6}");
        let mut apart_from_the_others = false;
        for (what, apart) in [
            ("vs the first engine", first),
            (
                "conjugate view vs the written-out conjugate",
                of(written_out.as_ref()),
            ),
            ("layout vs the same tensor row-major", layout_apart),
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
