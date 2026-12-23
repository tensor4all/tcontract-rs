//! The standard `zqcbench run` timing path for the seed manifest.
//!
//! One canonical call per row, on the operands the seed generator makes, with
//! the same engine runner as correctness. Operand generation stays outside
//! the timed region.

use std::process::ExitCode;

use num_complex::Complex;
use tcontract_bench::seed::generator::SeedElem;
use tcontract_bench::seed::manifest::SeedManifest;
use tcontract_exec::Exec;

use super::call;
use super::verify;
use super::{SeedOptions, FAILED, INCOMPLETE};
use crate::engines::{gflops, BenchElem};
use crate::report::Results;

#[cfg(test)]
mod tests;

/// Time one canonical call of every selected row.
pub fn run(opts: &SeedOptions, manifest: &SeedManifest, exec: &mut Exec<'_>) -> ExitCode {
    super::print_environment(opts, manifest);
    let mut selection = verify::Selection::new(manifest, opts, exec, false);

    let mut results = Results {
        regime: opts.bench.regime.clone(),
        batch: opts.bench.batch.clone(),
        statistic: opts.bench.statistic,
        n_spec: opts.bench.n_spec.clone(),
        ..Results::default()
    };
    let mut not_run = 0usize;
    let mut mismatches = 0usize;
    for index in 0..selection.calls.len() {
        let selected = selection.calls[index].clone();
        debug_assert_eq!(manifest.rows[selected.index].name(), selected.row.name());
        let (metadata, name) = selected.call(opts);
        if let Some(blocker) = &selected.blocker {
            not_run += 1;
            println!("NOT RUN: {}: {}", name, blocker.detail());
            if selected.control.is_some() {
                println!("L2: {name}: {}", selected.evidence(opts));
            }
            selection.skip(&selected, opts, &blocker.detail());
            continue;
        }
        let dtype = selected
            .dtype
            .expect("a row without a blocker has its dtype");
        if !opts.bench.dtypes.iter().any(|requested| requested == dtype) {
            let reason = format!("not the row's storage type ({dtype})");
            if selected.control.is_some() {
                not_run += 1;
            }
            selection.skip(&selected, opts, &reason);
            continue;
        }
        let measured = if dtype == "f64" {
            measure_row::<f64>(manifest, &selected, &metadata, &name, opts, exec)
        } else {
            measure_row::<Complex<f64>>(manifest, &selected, &metadata, &name, opts, exec)
        };
        match measured {
            Ok((rows, failed, route)) => {
                if selected.control.is_some() {
                    let status = if failed.is_empty() {
                        verify::ExecutionStatus::Ok
                    } else {
                        verify::ExecutionStatus::Failed
                    };
                    println!(
                        "L2: {name}: {}",
                        selected.evidence_with_status(opts, status)
                    );
                }
                let id = selected.id();
                let successful: Vec<_> = rows
                    .iter()
                    .map(|row| (row.dtype.as_str(), row.engine.as_str()))
                    .collect();
                record_successful_census(
                    &mut selection,
                    &selected,
                    opts,
                    &successful,
                    route.as_ref(),
                );
                // An engine that did not run: its cells are skipped with its
                // own reason, and the run is not a success.
                for (engine, reason) in &failed {
                    println!("FAILED: {name}: {engine}: {reason}");
                    mismatches += 1;
                    let note = verify::Selection::note_with_status(
                        &selected,
                        opts,
                        verify::ExecutionStatus::Failed,
                        reason,
                    );
                    for asked in &opts.bench.dtypes {
                        selection.census.mark_skipped(&id, asked, engine, &note);
                    }
                }
                if !rows.is_empty() {
                    selection.skip_other_dtypes(&selected, opts, dtype);
                }
                results.rows.extend(rows);
            }
            Err(why) => {
                not_run += 1;
                println!("NOT RUN: {}: {why}", name);
                if selected.control.is_some() {
                    println!(
                        "L2: {name}: {}",
                        selected.evidence_with_status(opts, verify::ExecutionStatus::Failed)
                    );
                }
                selection.skip_with_status(&selected, opts, verify::ExecutionStatus::Failed, &why);
            }
        }
    }
    if let Some(path) = &opts.csv {
        if let Err(error) = results.write_csv(&path.to_string_lossy(), &selection.census) {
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
    if mismatches > 0 {
        ExitCode::from(FAILED)
    } else if not_run > 0 || (opts.control.is_some() && results.rows.is_empty()) {
        ExitCode::from(INCOMPLETE)
    } else {
        ExitCode::SUCCESS
    }
}

/// One call's timing rows, the `(engine, why)` of every engine that did not
/// run beside them, and the planner context for its diagnostic census cells.
type RowsAndFailures = (
    Vec<crate::report::Row>,
    Vec<(String, String)>,
    Option<call::RouteEvidence>,
);

fn record_successful_census(
    selection: &mut verify::Selection<'_>,
    selected: &verify::Selected<'_>,
    opts: &SeedOptions,
    rows: &[(&str, &str)],
    route: Option<&call::RouteEvidence>,
) {
    let id = selected.id();
    for &(dtype, engine) in rows {
        if selected.control.is_some() {
            let route = route.expect("a successful diagnostic call has planner route evidence");
            selection.census.mark_ok_with_note(
                &id,
                dtype,
                engine,
                &format!("{}; {}", selected.evidence(opts), route.note_for(engine)),
            );
        } else {
            selection.census.mark_ok(selected.row.name(), dtype, engine);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn measure_row<T>(
    manifest: &SeedManifest,
    selected: &verify::Selected<'_>,
    metadata: &[u64],
    name: &str,
    opts: &SeedOptions,
    exec: &mut Exec<'_>,
) -> Result<RowsAndFailures, String>
where
    T: BenchElem + SeedElem,
{
    let diagnostic = selected.control.as_ref().map(|control| {
        (
            control,
            selected
                .layout
                .as_ref()
                .expect("a runnable control has a resolved layout"),
        )
    });
    let made: call::Call<T> = call::seeded(
        manifest,
        selected.base_seed,
        selected.spec(metadata, name),
        exec,
        diagnostic,
    )?;
    let call = made.with_rounding_bound(exec)?;
    let route = if selected.control.is_some() {
        Some(call::route_evidence::<T>(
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
        )?)
    } else {
        None
    };
    // The timing rows and the failures are all this run keeps: no output is
    // held, so the arms keep no output buffers of their own either.
    let measured = crate::engines::run::run_operands(
        &call.sized,
        &opts.bench,
        exec,
        &call.inputs(),
        None,
        false,
    );
    let gemm = call.sized.gemm();
    let mut rows = measured.rows;
    let failed = measured.failed;
    for row_result in &mut rows {
        row_result.case = selected.id();
        row_result.base_case = if selected.control.is_some() {
            selected.row.name().to_string()
        } else {
            name.to_string()
        };
        row_result.m = gemm.m;
        row_result.n = gemm.n;
        row_result.k = gemm.k;
        row_result.macs = call.sized.macs();
        row_result.gflops = gflops::<T>(row_result.macs, row_result.secs);
        row_result.notes = if selected.control.is_some() {
            let route_notes = route
                .as_ref()
                .map(|route| format!("; {}", route.note_for(&row_result.engine)))
                .unwrap_or_default();
            format!(
                "call={}; source={}; {}{}; {}",
                name,
                call.source.name(),
                selected.evidence(opts),
                route_notes,
                row_result.notes
            )
        } else {
            format!(
                "call={}; source={}; {}",
                name,
                call.source.name(),
                row_result.notes
            )
        };
    }
    Ok((rows, failed, route))
}
