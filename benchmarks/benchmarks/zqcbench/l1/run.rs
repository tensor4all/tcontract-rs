//! The standard `zqcbench run` timing path for the seed manifest.
//!
//! One canonical call per row, using the same operands and engine runner
//! as correctness. Data loading and generation stay outside the timed region.

use std::process::ExitCode;

use num_complex::Complex;
use tcontract_bench::seed::bundle::AnchorBundle;
use tcontract_bench::seed::generator::SeedElem;
use tcontract_bench::seed::manifest::{Row, SeedManifest, Site};
use tcontract_exec::Exec;

use super::call::{self, Source, L2};
use super::verify;
use super::{SeedOptions, FAILED, INCOMPLETE};
use crate::engines::{gflops, BenchElem};
use crate::report::{Census, Results};

#[cfg(test)]
mod tests;

/// Time one canonical call of every selected row.
pub fn run(opts: &SeedOptions, manifest: &SeedManifest, exec: &mut Exec<'_>) -> ExitCode {
    let bundle = match super::anchor_bundle(manifest, opts.anchor_bundle.as_deref()) {
        Ok(bundle) => bundle,
        Err(error) => {
            eprintln!("zqcbench: {error}");
            return ExitCode::from(FAILED);
        }
    };
    let entries = verify::selection(manifest, opts)
        .into_iter()
        .filter(|entry| opts.bench.case_selected(&entry.row, &entry.row))
        .collect::<Vec<_>>();
    super::print_environment(opts, manifest, bundle.as_ref());

    let mut results = Results {
        regime: opts.bench.regime.clone(),
        batch: opts.bench.batch.clone(),
        statistic: opts.bench.statistic,
        n_spec: opts.bench.n_spec.clone(),
        ..Results::default()
    };
    let cases = entries
        .iter()
        .filter_map(|entry| {
            manifest
                .rows
                .iter()
                .find(|row| row.name() == entry.row)
                .map(|row| call::declared_for_row(&entry.row, row))
        })
        .collect::<Vec<crate::corpus::Declared>>();
    let dtypes = opts.bench.dtypes.clone();
    let mut census = Census::declared(
        &opts.bench.regime,
        &opts.bench.n_spec,
        &opts.bench.batch,
        exec.budget(),
        &cases,
        &dtypes,
        &opts.bench.exec_order(),
    );
    let mut not_run = 0usize;
    let mut mismatches = 0usize;
    for entry in &entries {
        let Some(index) = manifest.rows.iter().position(|row| row.name() == entry.row) else {
            continue;
        };
        let row = &manifest.rows[index];
        let site = manifest.canonical_site(index);
        let metadata = match call::metadata(row, &opts.call) {
            Ok(metadata) => metadata,
            Err(error) => crate::die(&error),
        };
        let (plan, blocker) = verify::plan_and_blocker(manifest, row, &site, opts);
        if let Some(blocker) = &blocker {
            not_run += 1;
            println!("NOT RUN: {}: {}", site.name(row), blocker.detail());
            skip_row(&mut census, row, opts, &blocker.detail());
            continue;
        }
        let plan = plan.expect("a row without a blocker has its plan");
        let dtype = if call::all_real(manifest, &plan) {
            "f64"
        } else {
            "c64"
        };
        if !dtypes.iter().any(|requested| requested == dtype) {
            skip_row(
                &mut census,
                row,
                opts,
                &format!("not the row's storage type ({dtype})"),
            );
            continue;
        }
        let source = entry.source;
        if source == Source::Recorded && bundle.is_none() {
            not_run += 1;
            let why = "an anchor row needs its recorded bundle; it is not regenerated";
            println!("NOT RUN: {}: {why}", site.name(row));
            skip_row(&mut census, row, opts, why);
            continue;
        }
        let l2 = entry.factor.map(|factor| L2 {
            factor,
            reverse_b: true,
        });
        let measured = if dtype == "f64" {
            measure_row::<f64>(
                manifest,
                &bundle,
                row,
                &site,
                &plan,
                opts.base_seed(manifest),
                source,
                &metadata,
                l2,
                opts,
                exec,
            )
        } else {
            measure_row::<Complex<f64>>(
                manifest,
                &bundle,
                row,
                &site,
                &plan,
                opts.base_seed(manifest),
                source,
                &metadata,
                l2,
                opts,
                exec,
            )
        };
        match measured {
            Ok(measured) => {
                for row in &measured {
                    census.mark_ok(&row.case, &row.dtype, &row.engine);
                }
                skip_other_dtypes(&mut census, row, opts, dtype);
                mismatches += measured
                    .iter()
                    .filter(|row| row.notes.contains("MISMATCH"))
                    .count();
                results.rows.extend(measured);
            }
            Err(why) => {
                not_run += 1;
                println!("NOT RUN: {}: {why}", site.name(row));
                skip_row(&mut census, row, opts, &why);
            }
        }
    }
    if let Some(path) = &opts.csv {
        if let Err(error) = results.write_csv(&path.to_string_lossy(), &census) {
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
    if mismatches > 0 {
        ExitCode::from(FAILED)
    } else if not_run > 0 {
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

#[allow(clippy::too_many_arguments)]
fn measure_row<T>(
    manifest: &SeedManifest,
    bundle: &Option<AnchorBundle>,
    row: &Row,
    site: &Site,
    plan: &tcontract_bench::seed::manifest::SitePlan,
    base_seed: u64,
    source: Source,
    metadata: &[u64],
    l2: Option<L2>,
    opts: &SeedOptions,
    exec: &mut Exec<'_>,
) -> Result<Vec<crate::report::Row>, String>
where
    T: BenchElem + SeedElem,
{
    let made: call::Call<T> = match source {
        Source::Recorded => call::recorded(
            bundle.as_ref().expect("a recorded call has its bundle"),
            row,
            site,
            plan,
        ),
        Source::Seeded | Source::OtherExtents => {
            call::seeded(manifest, base_seed, row, site, plan, metadata, exec, l2)
        }
    }?;
    let call = made.with_rounding_bound(exec)?;
    let measured = crate::engines::run::run_operands(
        &call.sized,
        &opts.bench,
        exec,
        &call.inputs(),
        None,
        true,
    );
    let gemm = call::gemm(&call.sized);
    let mut rows = measured.rows;
    for row_result in &mut rows {
        row_result.case = row.name().to_string();
        row_result.m = gemm.0;
        row_result.n = gemm.1;
        row_result.k = gemm.2;
        row_result.macs = call.sized.macs();
        row_result.gflops = gflops::<T>(row_result.macs, row_result.secs);
        row_result.notes = format!(
            "call={}; source={}; scope={}; {}{}",
            site.name(row),
            source.name(),
            call.provenance,
            if l2.is_some() {
                "away_from_reference_extents=unverified; "
            } else {
                ""
            },
            row_result.notes
        );
    }
    Ok(rows)
}
