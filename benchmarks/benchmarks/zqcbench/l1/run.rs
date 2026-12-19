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
        let row = selected.row;
        let (metadata, name) = selected.call(opts);
        if let Some(blocker) = &selected.blocker {
            not_run += 1;
            println!("NOT RUN: {}: {}", name, blocker.detail());
            selection.skip(&selected, opts, &blocker.detail());
            continue;
        }
        let dtype = selected
            .dtype
            .expect("a row without a blocker has its dtype");
        if !opts.bench.dtypes.iter().any(|requested| requested == dtype) {
            selection.skip(
                &selected,
                opts,
                &format!("not the row's storage type ({dtype})"),
            );
            continue;
        }
        let measured = if dtype == "f64" {
            measure_row::<f64>(manifest, &selected, &metadata, &name, opts, exec)
        } else {
            measure_row::<Complex<f64>>(manifest, &selected, &metadata, &name, opts, exec)
        };
        match measured {
            Ok((rows, failed)) => {
                for row_result in &rows {
                    selection
                        .census
                        .mark_ok(row.name(), &row_result.dtype, &row_result.engine);
                }
                // An engine that did not run: its cells are skipped with its
                // own reason, and the run is not a success.
                for (engine, reason) in &failed {
                    println!("FAILED: {name}: {engine}: {reason}");
                    mismatches += 1;
                    for asked in &opts.bench.dtypes {
                        selection
                            .census
                            .mark_skipped(row.name(), asked, engine, reason);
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
                selection.skip(&selected, opts, &why);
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
    } else if not_run > 0 {
        ExitCode::from(INCOMPLETE)
    } else {
        ExitCode::SUCCESS
    }
}

/// One call's timing rows, and the `(engine, why)` of every engine that
/// did not run beside them.
type RowsAndFailures = (Vec<crate::report::Row>, Vec<(String, String)>);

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
    let l2 = selected.l2();
    let made: call::Call<T> = call::seeded(
        manifest,
        selected.base_seed,
        selected.spec(metadata, name),
        exec,
        l2,
    )?;
    let call = made.with_rounding_bound(exec)?;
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
        row_result.base_case = name.to_string();
        row_result.m = gemm.m;
        row_result.n = gemm.n;
        row_result.k = gemm.k;
        row_result.macs = call.sized.macs();
        row_result.gflops = gflops::<T>(row_result.macs, row_result.secs);
        row_result.notes = format!(
            "call={}; source={}; {}{}",
            name,
            call.source.name(),
            if l2.is_some() {
                "away_from_reference_extents=unverified; "
            } else {
                ""
            },
            row_result.notes
        );
    }
    Ok((rows, failed))
}
