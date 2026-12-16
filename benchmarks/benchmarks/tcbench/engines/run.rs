//! The TCCG corpus run: every case, every requested dtype, every engine.
//!
//! Engines: `plan` (the planner's own choice under the knobs), `packed` (the
//! packed driver, forced), and the external baselines `ttgt` and `tblis`.

use std::process::ExitCode;

use num_complex::Complex;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use tcontract::api::Op;
use tcontract::{Plan, PlanConfig};
use tcontract_exec::Exec;
use tcontract_kernel::Element;

use super::{
    distance, gflops, problem_of, problem_with, rel_error, timed, timed_prepare, BenchElem, Inputs,
    Measured,
};
use crate::corpus::{self, Declared, Sized};
use crate::report::{Results, Row, Table};
#[cfg(feature = "blas")]
use crate::ttgt::{ttgt, TtgtPlan, TtgtScratch};
use crate::Options;

/// Column order for the report tables: this library's engines first, then the
/// external baselines.
// INVARIANT: used by the TCCG binary; the zqcbench seed path dispatches to l1.
#[allow(dead_code)]
pub const ENGINE_ORDER: &[&str] = &[
    "plan",
    "packed",
    #[cfg(feature = "blas")]
    "ttgt",
    // Restored: this arm was retired while the baseline could not name its own
    // revision. It can now - a release tag, its commit, the bundled BLIS revision and
    // an artifact hash, through `benchmarks/scripts/build_tblis.sh` - which is what a
    // recorded ratio against it needs.
    #[cfg(feature = "tblis")]
    "tblis",
];

/// The TCCG corpus run. `main` has already refused what the arguments alone
/// refute — `--reps 0`, a selection that names no case — before a thread pool
/// was built.
// INVARIANT: used by the TCCG binary; the zqcbench seed path dispatches to l1.
#[allow(dead_code)]
pub fn run(opts: &Options, exec: &mut Exec<'_>) -> ExitCode {
    crate::report::print_environment();
    println!();

    let mut results = Results::default();
    let mode = opts.effective_permute();
    let cases = opts.selected_cases();

    // The evidence identity every row carries, and the declared grid the census
    // enumerates. `--rotate-rows` moves execution order only, so the census
    // follows `exec_order` while the human tables keep the selection order. The
    // timed CSV is driven from the same grid, so a skipped cell appears in both.
    results.regime = opts.regime.clone();
    results.batch = opts.batch.clone();
    results.statistic = opts.statistic;
    results.n_spec = opts.n_spec.clone();
    let mut census = (opts.csv.is_some() || opts.census_csv.is_some()).then(|| {
        crate::report::Census::declared(
            &opts.regime,
            &opts.n_spec,
            &opts.batch,
            exec.budget(),
            &cases,
            &opts.dtypes,
            &opts.exec_order(),
        )
    });

    println!(
        "running {} declared cases at {} MiB nominal tensor size, {} reps, {} ms priming, stress={}, permute={}\n",
        cases.len(),
        opts.size_mib,
        opts.reps,
        opts.prime_ms,
        opts.stress.name(),
        mode.name()
    );

    for declared in &cases {
        let s = corpus::size_variant(
            &declared.case,
            opts.tensor_bytes(),
            opts.stress,
            &declared.order,
        );
        if opts.wants("f32") {
            run_case::<f32>(&s, opts, exec, &mut results, census.as_mut());
        }
        if opts.wants("f64") {
            run_case::<f64>(&s, opts, exec, &mut results, census.as_mut());
        }
        if opts.wants("c32") {
            run_case::<Complex<f32>>(&s, opts, exec, &mut results, census.as_mut());
        }
        if opts.wants("c64") {
            run_case::<Complex<f64>>(&s, opts, exec, &mut results, census.as_mut());
        }
    }

    print_tables(&results, opts, &cases);
    if let Some(path) = &opts.csv {
        let census = census
            .as_ref()
            .expect("a timed CSV needs the declared grid");
        match results.write_csv(path, census) {
            Ok(()) => println!("\nwrote {path}"),
            Err(e) => eprintln!("failed to write {path}: {e}"),
        }
    }
    if let (Some(c), Some(path)) = (census.as_ref(), opts.census_csv.as_ref()) {
        match c.write_csv(path) {
            Ok(()) => println!("wrote {path}"),
            Err(e) => eprintln!("failed to write {path}: {e}"),
        }
    }
    if results.rows.iter().any(|r| r.notes.contains("MISMATCH")) {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

/// Measure one case for one element type across all requested engines, in the
/// order [`Options::exec_order`] gives (the declared rows rotated per process
/// start).
// INVARIANT: used by the TCCG run; the zqcbench seed path uses run_operands_into.
#[allow(dead_code)]
pub fn run_case<T>(
    s: &Sized,
    opts: &Options,
    exec: &mut Exec<'_>,
    results: &mut Results,
    mut census: Option<&mut crate::report::Census>,
) where
    T: BenchElem,
{
    let order = opts.exec_order();
    let problem = match problem_of::<T>(s) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{} [{}]: description failed: {e}", s.case_id(), T::NAME);
            if let Some(c) = census.as_deref_mut() {
                for name in &order {
                    c.mark_skipped(&s.case_id(), T::NAME, name, "description failed");
                }
            }
            return;
        }
    };
    let knobs = crate::knobs::get();
    let plan_for = |config: &PlanConfig| match Plan::<T>::new(&problem, config) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!("{} [{}]: planning failed: {e}", s.case_id(), T::NAME);
            None
        }
    };

    let (m, n, k) = s.mnk();
    let macs = s.macs();

    let mut rng = ChaCha8Rng::seed_from_u64(0x5EED);
    let a: Vec<T> = (0..s.elems_a()).map(|_| T::sample(&mut rng)).collect();
    let b: Vec<T> = (0..s.elems_b()).map(|_| T::sample(&mut rng)).collect();
    let mut d: Vec<T> = vec![<T as Element>::zero(); s.elems_c()];

    let mut reference: Option<Vec<T>> = None;
    // The first arm measured for a case becomes the reference the rest are compared
    // against, so a case measured by one arm alone has nothing checking its output;
    // this counts the comparisons that actually happened.
    let mut comparisons = 0usize;
    let mut check = |name: &str, d: &Vec<T>, reference: &mut Option<Vec<T>>| -> String {
        match reference {
            None => {
                *reference = Some(d.clone());
                String::new()
            }
            Some(r) => {
                comparisons += 1;
                let err = rel_error(d, r);
                let tol = if core::mem::size_of::<T::Real>() == 4 {
                    1e-3
                } else {
                    1e-10
                };
                if !err.is_finite() || err > tol {
                    format!("MISMATCH({name}) rel_err={err:.2e}")
                } else {
                    String::new()
                }
            }
        }
    };

    // The budget is fixed for the run; read it once so the row closure below
    // does not hold the (mutably lent) context.
    let threads = exec.budget();
    let push = |engine: &str,
                samples: Vec<f64>,
                spread: f64,
                prepare: f64,
                reg_a: f64,
                reg_b: f64,
                notes: String,
                results: &mut Results,
                census: Option<&mut crate::report::Census>| {
        // The arm's reported time is the requested statistic of its samples, so
        // the evidence's `total_ms` and the human table always agree.
        let secs = opts.statistic.of(&samples);
        results.push(Row {
            case: s.case_id(),
            base_case: s.case.name.to_string(),
            layout: s.layout_name().to_string(),
            dtype: T::NAME.to_string(),
            engine: engine.to_string(),
            threads,
            m,
            n,
            k,
            macs,
            secs,
            spread,
            prepare_s: prepare,
            gflops: gflops::<T>(macs, secs),
            reg_a,
            reg_b,
            notes,
            samples,
        });
        if let Some(c) = census {
            c.mark_ok(&s.case_id(), T::NAME, engine);
        }
    };

    // ---- every engine, in the requested execution order ---------------------
    //
    // Regularity is reported against the orientation the packed engine actually
    // executes in, which is not necessarily `A`-rows / `B`-columns; a strategy
    // that does not use the packed driver reports no regularity (0, 0).
    let mut regularity = (0.0f64, 0.0f64);
    // BenchThreads owns the warm arena/pool outside the timed region.
    for name in &order {
        if !opts.engine(name) {
            continue;
        }
        match name.as_str() {
            // ---- this library: the planner's choice, and the packed driver ---
            "plan" | "packed" => {
                let config = if name == "packed" {
                    knobs.packed_config()
                } else {
                    knobs.config()
                };
                // The plan is the work this arm does before the timed call, and the
                // policy that excludes it is why the harness builds one at all;
                // recording it keeps the exclusion legible, since the reference has
                // no equivalent to hoist.
                let (p, prepare) = timed_prepare(3, || plan_for(&config));
                let Some(p) = p else {
                    if let Some(c) = census.as_deref_mut() {
                        c.mark_skipped(&s.case_id(), T::NAME, name, "planning failed");
                    }
                    continue;
                };
                let report = p.report();
                let (reg_a, reg_b) = report
                    .packed
                    .as_ref()
                    .map_or((0.0, 0.0), |r| (r.regular_rows, r.regular_cols));
                if report.packed.is_some() && regularity == (0.0, 0.0) {
                    regularity = (reg_a, reg_b);
                }
                let (_, spread, samples) = timed(opts.reps, opts.prime_ms, || {
                    // SAFETY: the buffers are sized by the layouts, `D` is exclusive
                    // and `beta = 0` reads no previous value.
                    unsafe {
                        p.execute_raw(
                            exec,
                            <T as Element>::one(),
                            a.as_ptr(),
                            b.as_ptr(),
                            <T as Element>::zero(),
                            std::ptr::null(),
                            d.as_mut_ptr(),
                        )
                    }
                    .expect("a validated plan runs")
                });
                // `MR x NR`, the orientation and the blocking go in the notes because
                // they are not constants per dtype: a CSV without them cannot be
                // re-read later.
                let notes = match &report.packed {
                    Some(r) => format!(
                        "{} {}x{} {} {}x{}x{} {} {}",
                        r.family_id,
                        r.mr,
                        r.nr,
                        if r.swapped { "BA" } else { "AB" },
                        r.mc,
                        r.kc,
                        r.nc,
                        tcontract_bench::partition::describe(r),
                        check(name, &d, &mut reference)
                    ),
                    None => format!(
                        "{} {}",
                        report.algorithm.name(),
                        check(name, &d, &mut reference)
                    ),
                }
                .trim()
                .to_string();
                push(
                    name,
                    samples,
                    spread,
                    prepare,
                    reg_a,
                    reg_b,
                    notes,
                    results,
                    census.as_deref_mut(),
                );
            }

            // ---- TTGT ----------------------------------------------------
            #[cfg(feature = "blas")]
            "ttgt" => {
                let ((tp, mut scratch), prepare) = timed_prepare(3, || {
                    let tp = TtgtPlan::new(&problem);
                    let scratch = TtgtScratch::<T>::new(&tp);
                    (tp, scratch)
                });
                let mut dt: Vec<T> = vec![<T as Element>::zero(); s.elems_c()];
                // `beta = 0` reads no C, so the timed call passes none. This used to
                // pass `&dt.clone()`, to satisfy the borrow checker: one allocation
                // and one full copy of the output *inside* every timed call (up to
                // 37.7 MB at c64), which the timing policy excludes and which the
                // verify path never paid -- it passes an empty slice.
                let (_, spread, samples) = timed(opts.reps, opts.prime_ms, || {
                    ttgt(
                        &tp,
                        <T as Element>::one(),
                        &a,
                        &b,
                        <T as Element>::zero(),
                        &[],
                        &mut dt,
                        &mut scratch,
                    )
                });
                let notes = check("ttgt", &dt, &mut reference);
                push(
                    "ttgt",
                    samples,
                    spread,
                    prepare,
                    regularity.0,
                    regularity.1,
                    notes,
                    results,
                    census.as_deref_mut(),
                );
            }

            // ---- TBLIS ---------------------------------------------------
            #[cfg(feature = "tblis")]
            "tblis" => {
                use crate::tblis as tb;
                let ((mut oa, mut ob, mut oc), prepare) = timed_prepare(3, || {
                    (
                        tb::Operand::new(s.la.extents(), s.la.strides(), &s.labels_a),
                        tb::Operand::new(s.lb.extents(), s.lb.strides(), &s.labels_b),
                        tb::Operand::new(s.lc.extents(), s.lc.strides(), &s.labels_c),
                    )
                });
                // Reuse the plan arm's output buffer: its result is already
                // cloned into `reference`, and `check` compares against that,
                // so a second output-sized allocation here would raise the
                // case peak by one C for nothing.
                let ta = oa.tensor(
                    T::TBLIS_TYPE,
                    T::tblis_scalar(1.0),
                    a.as_ptr() as *mut std::ffi::c_void,
                );
                let tbv = ob.tensor(
                    T::TBLIS_TYPE,
                    T::tblis_scalar(1.0),
                    b.as_ptr() as *mut std::ffi::c_void,
                );
                let (_, spread, samples) = timed(opts.reps, opts.prime_ms, || {
                    let mut tc = oc.tensor(
                        T::TBLIS_TYPE,
                        T::tblis_scalar(0.0),
                        d.as_mut_ptr() as *mut std::ffi::c_void,
                    );
                    unsafe {
                        tb::tblis_tensor_mult(
                            std::ptr::null(),
                            std::ptr::null(),
                            &ta,
                            oa.labels(),
                            &tbv,
                            ob.labels(),
                            &mut tc,
                            oc.labels(),
                        )
                    }
                });
                let notes = check("tblis", &d, &mut reference);
                push(
                    "tblis",
                    samples,
                    spread,
                    prepare,
                    regularity.0,
                    regularity.1,
                    notes,
                    results,
                    census.as_deref_mut(),
                );
            }
            _ => {}
        }
    }

    if comparisons == 0 {
        eprintln!(
            "warning: {} {}: one arm was measured, so nothing cross-checked its output              (the first arm measured is the reference for the others)",
            s.case_id(),
            T::NAME
        );
    }
}

// INVARIANT: used by the TCCG run; the zqcbench seed path has its own report.
#[allow(dead_code)]
fn print_tables(results: &Results, opts: &Options, declared: &[Declared]) {
    // The reported row order is the selection order (`--rows`/`--engines`);
    // `--rotate-rows` moves execution order only, not what is printed.
    let engines: Vec<&str> = opts
        .engines
        .iter()
        .map(String::as_str)
        .filter(|e| results.rows.iter().any(|r| &r.engine == e))
        .collect();

    for dtype in ["f32", "f64", "c32", "c64"] {
        if !opts.wants(dtype) {
            continue;
        }
        let mut headers = vec![
            "case".to_string(),
            "layout".into(),
            "m".into(),
            "n".into(),
            "k".into(),
            "regA".into(),
            "regB".into(),
        ];
        for e in &engines {
            headers.push(format!("{e} GF/s"));
        }
        let hrefs: Vec<&str> = headers.iter().map(|s| s.as_str()).collect();
        let mut t = Table::new(&hrefs);
        let mut any = false;
        for case in declared {
            let id = case.id();
            let Some(first) = results.get(&id, dtype, engines.first().copied().unwrap_or(""))
            else {
                continue;
            };
            any = true;
            let mut cells = vec![
                case.case.name.to_string(),
                case.layout_name().to_string(),
                first.m.to_string(),
                first.n.to_string(),
                first.k.to_string(),
                format!("{:.2}", first.reg_a),
                format!("{:.2}", first.reg_b),
            ];
            for e in &engines {
                cells.push(
                    results
                        .get(&id, dtype, e)
                        .map(|r| format!("{:.1}", r.gflops))
                        .unwrap_or_else(|| "-".into()),
                );
            }
            t.row(cells);
        }
        if any {
            println!("\n=== {dtype} ===");
            t.print();
        }
    }

    print_ratio_table(results, opts, declared, "f64", "c64");
    print_ratio_table(results, opts, declared, "f32", "c32");
}

/// The headline metric: complex GFLOP/s divided by real GFLOP/s for the same
/// contraction. A value of 1.0 means the engine extracts the same fraction of
/// the machine's FMA throughput from complex data as from real data; anything
/// below that is the complex penalty.
// INVARIANT: used by the TCCG run; the zqcbench seed path has its own report.
#[allow(dead_code)]
fn print_ratio_table(
    results: &Results,
    opts: &Options,
    declared: &[Declared],
    real: &str,
    cplx: &str,
) {
    if let Some(t) = ratio_table(results, opts, declared, real, cplx) {
        println!(
            "\n=== complex efficiency ratio ({cplx} GF/s over {real} GF/s; 1.0 = no penalty) ==="
        );
        t.print();
    }
}

/// The complex-efficiency ratio table of `results`: one row per declared case
/// that has a real and a complex time from any engine, then a `MEAN` row with
/// every engine's average ratio. `None` when there is no such row.
///
/// The mean row is laid out like the others, a blank under `layout`, so that
/// each engine's mean stays under that engine's column. `pub(crate)` for the
/// tests in `main.rs`: this module is compiled into the QC benches too, whose
/// engines and corpus differ, so its own tests are the selection's only.
// INVARIANT: used by the TCCG run's tests and report; the zqcbench seed path
// does not call it.
#[allow(dead_code)]
pub(crate) fn ratio_table(
    results: &Results,
    opts: &Options,
    declared: &[Declared],
    real: &str,
    cplx: &str,
) -> Option<Table> {
    let engines: Vec<&str> = opts
        .engines
        .iter()
        .map(String::as_str)
        .filter(|e| results.rows.iter().any(|r| &r.engine == e))
        .collect();
    if engines.is_empty() {
        return None;
    }
    let mut headers = vec!["case".to_string(), "layout".to_string()];
    for e in &engines {
        headers.push(format!("{e} {cplx}/{real}"));
    }
    let hrefs: Vec<&str> = headers.iter().map(String::as_str).collect();
    let mut t = Table::new(&hrefs);
    let mut sums = vec![(0.0f64, 0usize); engines.len()];
    let mut any = false;
    for case in declared {
        let id = case.id();
        let mut cells = vec![case.case.name.to_string(), case.layout_name().to_string()];
        let mut has = false;
        for (i, e) in engines.iter().enumerate() {
            let r = results.get(&id, real, e);
            let c = results.get(&id, cplx, e);
            match (r, c) {
                (Some(r), Some(c)) if r.gflops > 0.0 => {
                    let ratio = c.gflops / r.gflops;
                    sums[i].0 += ratio;
                    sums[i].1 += 1;
                    cells.push(format!("{ratio:.3}"));
                    has = true;
                }
                _ => cells.push("-".into()),
            }
        }
        if has {
            any = true;
            t.row(cells);
        }
    }
    if !any {
        return None;
    }
    let mut mean = vec!["MEAN".to_string(), "-".to_string()];
    for (s, n) in &sums {
        mean.push(if *n > 0 {
            format!("{:.3}", s / *n as f64)
        } else {
            "-".into()
        });
    }
    t.row(mean);
    Some(t)
}
/// [`run_case`] on the caller's operands: every engine of `opts`, in the
/// requested order, on the same buffers.
///
/// The first arm measured is the reference for the rest, so an arm measured
/// alone has nothing checking its output; `recorded`, when the caller has
/// the output the application wrote for the call, is compared against by
/// every arm.  `keep_outputs` returns each arm's output beside its row: one
/// output-sized buffer per arm, the first of them the reference.
// INVARIANT: used by the zqcbench seed path; the fixed-corpus benches do not
// call it.
#[allow(dead_code)]
pub fn run_operands<T>(
    s: &Sized,
    opts: &Options,
    exec: &mut Exec<'_>,
    inputs: &Inputs<'_, T>,
    census: Option<&mut crate::report::Census>,
    keep_outputs: bool,
) -> Measured<T>
where
    T: BenchElem,
{
    let mut d: Vec<T> = vec![<T as Element>::zero(); s.elems_c()];
    let (mut measured, left) = run_engines(s, opts, exec, inputs, census, &mut d, keep_outputs);
    // The last arm measured that wrote `d` keeps `d` itself, not a copy of
    // it: no arm after it writes there.  `run_engines` leaves that output out
    // for the owner of the buffer to put in.  An arm that could not run left
    // nothing there, and an arm with a buffer of its own (TTGT) handed that
    // one back already.
    if let Some(name) = left {
        measured.outputs.push((name, d));
    }
    measured
}

/// [`run_operands`] into an output view the caller keeps.
///
/// Every engine's output is written into `d`, a view of exactly
/// `crate::corpus::Sized::elems_c` elements: a whole buffer, or any part of
/// one, so that where in its memory the output goes is the caller's decision
/// and not the allocator's.  Nothing is moved out of `d`, [`Measured::outputs`]
/// comes back empty, and [`Measured::written`] says where each engine wrote.
/// Nothing here clears `d`: an engine writes it with `beta = 0`, which reads
/// none of what it held, and the first arm's output is copied, outside
/// anything timed, for the rest to be compared with.  The TTGT arm, where it
/// is built, keeps writing the buffer of its own that it always had; the
/// caller reads that from [`Measured::written`].  A view of another size is
/// refused: nothing runs, every arm is skipped in the census, and the rows
/// are empty.
// INVARIANT: used by the zqcbench seed path; the fixed-corpus benches do not
// call it.
#[allow(dead_code)]
pub fn run_operands_into<T>(
    s: &Sized,
    opts: &Options,
    exec: &mut Exec<'_>,
    inputs: &Inputs<'_, T>,
    mut census: Option<&mut crate::report::Census>,
    d: &mut [T],
) -> Measured<T>
where
    T: BenchElem,
{
    if d.len() != s.elems_c() {
        eprintln!(
            "{} [{}]: the output view holds {} elements, the call writes {}",
            s.case.name,
            T::NAME,
            d.len(),
            s.elems_c()
        );
        if let Some(c) = census.as_deref_mut() {
            for name in &opts.exec_order() {
                c.mark_skipped(&s.case_id(), T::NAME, name, "output view of another size");
            }
        }
        return Measured::default();
    }
    // No output is kept, so nothing is left to hand back.
    run_engines(s, opts, exec, inputs, census, d, false).0
}

/// The last engine of the execution order that is selected: no arm after it
/// writes the caller's buffer.
// INVARIANT: used by the zqcbench seed path; the fixed-corpus benches do not
// call it.
#[allow(dead_code)]
fn last_engine<'a>(order: &'a [String], opts: &Options) -> Option<&'a str> {
    order
        .iter()
        .rev()
        .find(|name| opts.engine(name))
        .map(String::as_str)
}

/// An arm's output as it was measured: a view of the caller's buffer, or a
/// buffer of the arm's own.
// INVARIANT: used by the zqcbench seed path; the fixed-corpus benches do not
// call it.
#[allow(dead_code)]
enum Output<'a, T> {
    Borrowed(&'a [T]),
    // Made by the TTGT arm, where it is built.
    #[cfg_attr(not(feature = "blas"), allow(dead_code))]
    Owned(Vec<T>),
}

impl<T: Clone> Output<'_, T> {
    fn as_ptr(&self) -> *const T {
        self.as_slice().as_ptr()
    }

    fn as_slice(&self) -> &[T] {
        match self {
            Output::Borrowed(d) => d,
            Output::Owned(d) => d,
        }
    }

    fn to_vec(&self) -> Vec<T> {
        self.as_slice().to_vec()
    }
}

/// What the two entry points share: every engine, in the requested order,
/// each writing its output into `d`.  Nothing is ever moved out of `d`.  With
/// `keep_outputs`, the last arm measured is not copied: a buffer of the
/// arm's own is handed back here, and a view of the caller's buffer is only
/// named, in what is returned beside the measurement, for [`run_operands`]
/// to hand back itself.  What is returned beside it is the name of that arm,
/// when there is one.
// INVARIANT: used by the zqcbench seed path; the fixed-corpus benches do not
// call it.
#[allow(dead_code)]
fn run_engines<T>(
    s: &Sized,
    opts: &Options,
    exec: &mut Exec<'_>,
    inputs: &Inputs<'_, T>,
    mut census: Option<&mut crate::report::Census>,
    d: &mut [T],
    keep_outputs: bool,
) -> (Measured<T>, Option<String>)
where
    T: BenchElem,
{
    let order = opts.exec_order();
    let op_b = if inputs.conj_b {
        Op::Conjugate
    } else {
        Op::Identity
    };
    let problem = match problem_with::<T>(s, Op::Identity, op_b) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{} [{}]: description failed: {e}", s.case.name, T::NAME);
            if let Some(c) = census.as_deref_mut() {
                for name in &order {
                    c.mark_skipped(&s.case_id(), T::NAME, name, "description failed");
                }
            }
            return (Measured::default(), None);
        }
    };
    let knobs = crate::knobs::get();
    let plan_for = |config: &PlanConfig| match Plan::<T>::new(&problem, config) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!("{} [{}]: planning failed: {e}", s.case.name, T::NAME);
            None
        }
    };

    let (m, n, k) = s.mnk();
    let macs = s.macs();

    let (a, b) = (inputs.a, inputs.b);

    let mut measured = Measured::<T>::default();
    let Measured {
        rows,
        outputs,
        agreement,
        written,
    } = &mut measured;
    // The first arm measured becomes the reference the rest are compared
    // against: a copy of its output here, or, for a caller that keeps the
    // outputs, the copy that is returned to it.
    let mut reference: Option<Vec<T>> = None;
    // A case measured by one arm alone has nothing checking its output; this
    // counts the comparisons that actually happened.
    let mut comparisons = 0usize;
    let tol = if core::mem::size_of::<T::Real>() == 4 {
        1e-3
    } else {
        1e-10
    };
    // The last arm to be measured keeps its buffer itself, not a copy of it:
    // no arm after it writes there.
    let last_arm = last_engine(&order, opts);
    // The last arm measured, when it wrote the caller's buffer: its output is
    // that buffer, left in place for the owner ([`run_operands`]).
    let mut left: Option<String> = None;
    // What an arm's output was found to be, and its copy kept for a caller
    // that compares arms of runs rather than arms of one run.
    let mut record = |name: &str, d: Output<'_, T>, last: bool| -> String {
        let mut notes = Vec::new();
        // Where this arm wrote.
        written.push((name.to_string(), d.as_ptr() as usize));
        // What the application wrote for this call, when it is known.
        if let Some(recorded) = inputs.recorded {
            let apart = distance(d.as_slice(), recorded, inputs.allowance);
            notes.push(if apart.within(tol) {
                format!("recorded={}", apart.agreed())
            } else {
                format!("MISMATCH(recorded) {}", apart.apart())
            });
        }
        // Whether this arm's buffer is kept itself, not copied ([`run_operands`]).
        let hand_back = last && keep_outputs;
        // What the first arm measured left, for the rest to be compared with.
        let first = match (keep_outputs, outputs.is_empty()) {
            (true, true) => None,
            (true, false) => Some(&outputs[0].1),
            (false, _) => reference.as_ref(),
        };
        match first {
            // No arm after the last one compares with it.
            None if hand_back => {}
            None => {
                if keep_outputs {
                    outputs.push((name.to_string(), d.to_vec()));
                } else {
                    reference = Some(d.to_vec());
                }
            }
            Some(first) => {
                comparisons += 1;
                let apart = distance(d.as_slice(), first, inputs.allowance);
                agreement.push((name.to_string(), apart));
                if !apart.within(tol) {
                    notes.push(format!("MISMATCH({name}) {}", apart.apart()));
                }
                if keep_outputs && !hand_back {
                    outputs.push((name.to_string(), d.to_vec()));
                }
            }
        }
        if hand_back {
            match d {
                // Left where it is, for the owner of the buffer.
                Output::Borrowed(_) => left = Some(name.to_string()),
                // A buffer of the arm's own is handed back here.
                Output::Owned(own) => outputs.push((name.to_string(), own)),
            }
        }
        notes.join(" ")
    };

    // The budget is fixed for the run; read it once so the row closure below
    // does not hold the (mutably lent) context.
    let threads = exec.budget();
    let push = |engine: &str,
                samples: Vec<f64>,
                spread: f64,
                prepare: f64,
                reg_a: f64,
                reg_b: f64,
                notes: String,
                rows: &mut Vec<Row>,
                census: Option<&mut crate::report::Census>| {
        // The arm's reported time is the requested statistic of its samples, so
        // the evidence's `total_ms` and the human table always agree.
        let secs = opts.statistic.of(&samples);
        rows.push(Row {
            case: s.case.name.to_string(),
            layout: s.layout_name().to_string(),
            base_case: s.case.name.to_string(),
            dtype: T::NAME.to_string(),
            engine: engine.to_string(),
            threads,
            m,
            n,
            k,
            macs,
            secs,
            spread,
            prepare_s: prepare,
            gflops: gflops::<T>(macs, secs),
            reg_a,
            reg_b,
            notes,
            samples,
        });
        if let Some(c) = census {
            c.mark_ok(&s.case_id(), T::NAME, engine);
        }
    };

    // ---- every engine, in the requested execution order ---------------------
    //
    // Regularity is reported against the orientation the packed engine actually
    // executes in, which is not necessarily `A`-rows / `B`-columns; a strategy
    // that does not use the packed driver reports no regularity (0, 0).
    let mut regularity = (0.0f64, 0.0f64);
    // BenchThreads owns the warm arena/pool outside the timed region.
    for name in &order {
        if !opts.engine(name) {
            continue;
        }
        match name.as_str() {
            // ---- this library: the planner's choice, and the packed driver ---
            "plan" | "packed" => {
                let config = if name == "packed" {
                    knobs.packed_config()
                } else {
                    knobs.config()
                };
                // The plan is the work this arm does before the timed call, and the
                // policy that excludes it is why the harness builds one at all;
                // recording it keeps the exclusion legible, since the reference has
                // no equivalent to hoist.
                let (p, prepare) = timed_prepare(3, || plan_for(&config));
                let Some(p) = p else {
                    if let Some(c) = census.as_deref_mut() {
                        c.mark_skipped(&s.case_id(), T::NAME, name, "planning failed");
                    }
                    continue;
                };
                let report = p.report();
                let (reg_a, reg_b) = report
                    .packed
                    .as_ref()
                    .map_or((0.0, 0.0), |r| (r.regular_rows, r.regular_cols));
                if report.packed.is_some() && regularity == (0.0, 0.0) {
                    regularity = (reg_a, reg_b);
                }
                let (_, spread, samples) = timed(opts.reps, opts.prime_ms, || {
                    // SAFETY: the buffers are sized by the layouts, `D` is exclusive
                    // and `beta = 0` reads no previous value.
                    unsafe {
                        p.execute_raw(
                            exec,
                            <T as Element>::one(),
                            a.as_ptr(),
                            b.as_ptr(),
                            <T as Element>::zero(),
                            std::ptr::null(),
                            d.as_mut_ptr(),
                        )
                    }
                    .expect("a validated plan runs")
                });
                let checked = record(name, Output::Borrowed(&*d), last_arm == Some(name.as_str()));
                // `MR x NR`, the orientation and the blocking go in the notes because
                // they are not constants per dtype: a CSV without them cannot be
                // re-read later.
                let notes = match &report.packed {
                    Some(r) => format!(
                        "{} {}x{} {} {}x{}x{} {} {}",
                        r.family_id,
                        r.mr,
                        r.nr,
                        if r.swapped { "BA" } else { "AB" },
                        r.mc,
                        r.kc,
                        r.nc,
                        tcontract_bench::partition::describe(r),
                        checked
                    ),
                    None => format!("{} {}", report.algorithm.name(), checked),
                }
                .trim()
                .to_string();
                push(
                    name,
                    samples,
                    spread,
                    prepare,
                    reg_a,
                    reg_b,
                    notes,
                    rows,
                    census.as_deref_mut(),
                );
            }

            // ---- TTGT ----------------------------------------------------
            #[cfg(feature = "blas")]
            "ttgt" => {
                let ((tp, mut scratch), prepare) = timed_prepare(3, || {
                    let tp = TtgtPlan::new(&problem);
                    let scratch = TtgtScratch::<T>::new(&tp);
                    (tp, scratch)
                });
                let mut dt: Vec<T> = vec![<T as Element>::zero(); s.elems_c()];
                // `beta = 0` reads no C, so the timed call passes none. This used to
                // pass `&dt.clone()`, to satisfy the borrow checker: one allocation
                // and one full copy of the output *inside* every timed call (up to
                // 37.7 MB at c64), which the timing policy excludes and which the
                // verify path never paid -- it passes an empty slice.
                let (_, spread, samples) = timed(opts.reps, opts.prime_ms, || {
                    ttgt(
                        &tp,
                        <T as Element>::one(),
                        &a,
                        &b,
                        <T as Element>::zero(),
                        &[],
                        &mut dt,
                        &mut scratch,
                    )
                });
                let notes = record("ttgt", Output::Owned(dt), last_arm == Some("ttgt"));
                push(
                    "ttgt",
                    samples,
                    spread,
                    prepare,
                    regularity.0,
                    regularity.1,
                    notes,
                    rows,
                    census.as_deref_mut(),
                );
            }

            // ---- TBLIS ---------------------------------------------------
            #[cfg(feature = "tblis")]
            "tblis" => {
                use crate::tblis as tb;
                let ((mut oa, mut ob, mut oc), prepare) = timed_prepare(3, || {
                    let b = tb::Operand::new(s.lb.extents(), s.lb.strides(), s.case.b);
                    (
                        tb::Operand::new(s.la.extents(), s.la.strides(), s.case.a),
                        // The conjugate is TBLIS's own view of the buffer.
                        if inputs.conj_b { b.conjugate() } else { b },
                        tb::Operand::new(s.lc.extents(), s.lc.strides(), s.case.c),
                    )
                });
                // Reuse the plan arm's output buffer: its result is already
                // kept as the reference the rest are compared against, so a
                // second output-sized allocation here would raise the case
                // peak by one C for nothing.
                let ta = oa.tensor(
                    T::TBLIS_TYPE,
                    T::tblis_scalar(1.0),
                    a.as_ptr() as *mut std::ffi::c_void,
                );
                let tbv = ob.tensor(
                    T::TBLIS_TYPE,
                    T::tblis_scalar(1.0),
                    b.as_ptr() as *mut std::ffi::c_void,
                );
                let (_, spread, samples) = timed(opts.reps, opts.prime_ms, || {
                    let mut tc = oc.tensor(
                        T::TBLIS_TYPE,
                        T::tblis_scalar(0.0),
                        d.as_mut_ptr() as *mut std::ffi::c_void,
                    );
                    unsafe {
                        tb::tblis_tensor_mult(
                            std::ptr::null(),
                            std::ptr::null(),
                            &ta,
                            oa.labels(),
                            &tbv,
                            ob.labels(),
                            &mut tc,
                            oc.labels(),
                        )
                    }
                });
                let notes = record("tblis", Output::Borrowed(&*d), last_arm == Some("tblis"));
                push(
                    "tblis",
                    samples,
                    spread,
                    prepare,
                    regularity.0,
                    regularity.1,
                    notes,
                    rows,
                    census.as_deref_mut(),
                );
            }
            _ => {}
        }
    }

    if comparisons == 0 {
        eprintln!(
            "warning: {} {}: one arm was measured, so nothing cross-checked its output              (the first arm measured is the reference for the others)",
            s.case.name,
            T::NAME
        );
    }
    (measured, left)
}
