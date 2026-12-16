//! Cross-implementation verification at realistic sizes.
//!
//! The exhaustive semantic testing (repeated indices, reductions, batch
//! indices, conjugation, negative strides, every loop-nest edge case) lives in
//! `crates/tcontract` and runs against a brute-force oracle. This
//! subcommand does the complementary job: run the *whole TCCG corpus* at
//! benchmark sizes and confirm that the planner's choice, the packed driver,
//! TTGT and TBLIS all agree. That is what catches blocking and packing bugs that only appear once
//! a problem is bigger than one cache block.

use std::process::ExitCode;

use num_complex::Complex;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use tcontract::{Plan, PlanConfig};
use tcontract_exec::Exec;
use tcontract_kernel::Element;

#[cfg(any(feature = "blas", feature = "tblis"))]
use super::rel_error;
use super::BenchElem;
use crate::corpus::{self, Declared, Sized};
use crate::report::Table;
use crate::Options;

/// The TCCG corpus verify. `main` has already refused a selection that names
/// no case, before a thread pool was built.
// INVARIANT: used by the TCCG binary; the zqcbench seed path has its own
// verify.
#[allow(dead_code)]
pub fn run(opts: &Options, exec: &mut Exec<'_>) -> ExitCode {
    crate::report::print_environment();

    let mode = opts.effective_permute();
    let cases = opts.selected_cases();

    // The census covers `verify` as well as `run`: the same declared grid, in
    // the run's execution order. A cell the check reached is `ok`; a cell it
    // could not build is `skipped` with the reason. The toolkit's verify step
    // passes `--csv`, so that is where its census goes; `--census-csv` works too.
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

    // Small enough that every case is quick, large enough to span several
    // cache blocks in at least one dimension.
    println!(
        "\nverifying {} declared cases at {} MiB nominal size, stress={}, permute={}\n",
        cases.len(),
        opts.size_mib,
        opts.stress.name(),
        mode.name()
    );

    let mut t = Table::new(&[
        "case", "layout", "dtype", "m", "n", "k", "plan", "packed", "vs ttgt", "vs tblis", "status",
    ]);
    let mut failures = 0usize;
    // Known-value GEMM: A=B=1 implies every D element is exactly K. Not a corpus
    // cell, so it is not in the census.
    let known = corpus::size_case(&corpus::corpus()[0], 256.0);
    failures += check::<f64>(&known, exec, &mut t, true, None, &[]);
    failures += check::<Complex<f64>>(&known, exec, &mut t, true, None, &[]);
    // Cross-engine agreement alone does not prove a variant is still the same
    // contraction: a layout/label mismatch is another valid contraction every
    // engine agrees on. The invariance pass moves the same logical tensor into
    // the variant's layout and compares the logical output.
    let mut invariance_printed = false;
    failures += check_layout_invariance::<f64>(exec, &cases, &mut invariance_printed);
    failures += check_layout_invariance::<Complex<f64>>(exec, &cases, &mut invariance_printed);

    for case in &cases {
        let s = corpus::size_variant(&case.case, opts.tensor_bytes(), opts.stress, &case.order);
        if opts.wants("f32") {
            failures += check::<f32>(&s, exec, &mut t, false, census.as_mut(), &opts.engines);
        }
        if opts.wants("f64") {
            failures += check::<f64>(&s, exec, &mut t, false, census.as_mut(), &opts.engines);
        }
        if opts.wants("c32") {
            failures +=
                check::<Complex<f32>>(&s, exec, &mut t, false, census.as_mut(), &opts.engines);
        }
        if opts.wants("c64") {
            failures +=
                check::<Complex<f64>>(&s, exec, &mut t, false, census.as_mut(), &opts.engines);
        }
    }

    // A table ends with its last row; the blank line between two tables is
    // printed by the one that follows.
    if invariance_printed {
        println!();
    }
    t.print();
    for path in [opts.csv.as_ref(), opts.census_csv.as_ref()]
        .into_iter()
        .flatten()
    {
        if let Some(c) = census.as_ref() {
            match c.write_csv(path) {
                Ok(()) => println!("wrote {path}"),
                Err(e) => eprintln!("failed to write {path}: {e}"),
            }
        }
    }
    if failures == 0 {
        println!("\nall comparisons within tolerance");
        ExitCode::SUCCESS
    } else {
        println!("\n{failures} comparison(s) FAILED");
        ExitCode::FAILURE
    }
}

fn tol<T: Element>() -> f64 {
    if core::mem::size_of::<T::Real>() == 4 {
        2e-3
    } else {
        1e-10
    }
}

/// Run `plan` once on fresh data, overwriting `d`.
fn run_plan<T: BenchElem>(plan: &Plan<T>, exec: &mut Exec<'_>, a: &[T], b: &[T], d: &mut [T]) {
    // SAFETY: the buffers are sized by the layouts (`elems_*`), `D` is exclusive,
    // and `beta = 0` so no previous value is read.
    unsafe {
        plan.execute_raw(
            exec,
            <T as Element>::one(),
            a.as_ptr(),
            b.as_ptr(),
            <T as Element>::zero(),
            std::ptr::null(),
            d.as_mut_ptr(),
        )
    }
    .expect("a validated plan runs");
}

/// Which operand a [`relayout`] copy is moving.
#[derive(Clone, Copy)]
enum Tensor {
    A,
    B,
    D,
}

fn tensor(s: &Sized, which: Tensor) -> (&corpus::Layout, &[i64], usize) {
    match which {
        Tensor::A => (&s.la, &s.idx_a, s.elems_a()),
        Tensor::B => (&s.lb, &s.idx_b, s.elems_b()),
        Tensor::D => (&s.lc, &s.idx_c, s.elems_c()),
    }
}

/// Copy the logical tensor `src` from `from`'s layout into `to`'s layout.
/// Both describe the same case with the same extents; only the axis order (and
/// so the stride vector and the label order) differs. This is the bridge the
/// invariance check needs: it moves a value between two layouts of one
/// logical tensor without assuming the axis orders agree.
fn relayout<T: BenchElem>(src: &[T], from: &Sized, to: &Sized, which: Tensor) -> Vec<T> {
    let (lf, idf, nf) = tensor(from, which);
    let (lt, idt, nt) = tensor(to, which);
    assert_eq!(src.len(), nf, "the source slice is the declared storage");
    let mut dst = vec![<T as Element>::zero(); nt];
    let extents = lf.extents();
    let n = extents.len();
    assert_eq!(n, idf.len(), "one label per axis");
    assert_eq!(n, lt.extents().len(), "the variant has the same rank");
    // The layout axis for each label, in the order `from` visits them.
    let pos: Vec<usize> = idf
        .iter()
        .map(|&label| {
            idt.iter()
                .position(|&l| l == label)
                .expect("the variant declares the same labels")
        })
        .collect();
    let total: i64 = extents.iter().product();
    let mut counter = vec![0i64; n];
    for _ in 0..total {
        let mut off_from = 0i64;
        let mut off_to = 0i64;
        for axis in 0..n {
            let i = counter[axis];
            off_from += i * lf.strides()[axis];
            off_to += i * lt.strides()[pos[axis]];
        }
        dst[off_to as usize] = src[off_from as usize];
        // Mixed-radix odometer, `from`'s extents fastest axis first.
        for axis in 0..n {
            counter[axis] += 1;
            if counter[axis] < extents[axis] {
                break;
            }
            counter[axis] = 0;
        }
    }
    dst
}

/// The nominal size the invariance pass runs at: the known-value GEMM's, small
/// enough to repeat for every declared variant of a grid.
const LAYOUT_INVARIANCE_BYTES: f64 = 256.0;

/// The case every `verify` of the TCCG corpus proves whatever its selection:
/// rank 4 on every operand, so the grouped and interleaved families are
/// non-empty (a rank-2 operand has only its transpose, which the reverse
/// family already covers). A default run declares the base order only, so
/// without this fixture the pass would have nothing to check.
const LAYOUT_INVARIANCE_CASE: &str = "ijkl-imjn-lnkm";

/// The row a cell gets when no plan can be built for it at the invariance size.
fn invariance_skip(
    t: &mut Table,
    case: &str,
    dtype: &str,
    config: &str,
    layout: &str,
    what: &str,
    e: &str,
) {
    t.row(vec![
        case.into(),
        dtype.into(),
        config.into(),
        layout.into(),
        "-".into(),
        format!("SKIPPED: {what} does not plan: {e}"),
    ]);
}

/// Move the same logical data of `case` from its base layout into each of
/// `orders`, run the plan each `config` builds on both, and compare the logical
/// outputs. Returns the rows that disagreed.
///
/// A plan that cannot be built at this size leaves nothing to compare, so that
/// row is a skip with its reason and not a failure. It is checked again, at the
/// run's size, in the table that follows only when the run's grid holds that
/// variant: every variant the run declares is there; a fixture variant is only
/// when the selection declares it, and nothing else checks the fixture's base
/// layout when the fixture is not selected. The base order among `orders` is
/// not a variant and is not checked.
fn prove_layout_invariance<'a, T, I>(
    exec: &mut Exec<'_>,
    case: &corpus::Case,
    orders: I,
    configs: &[(&str, PlanConfig)],
    t: &mut Table,
) -> usize
where
    T: BenchElem,
    I: Iterator<Item = &'a crate::layout::LayoutOrder>,
{
    let orders: Vec<&crate::layout::LayoutOrder> =
        orders.filter(|order| !order.is_base(case)).collect();
    if orders.is_empty() {
        return 0;
    }
    let base = corpus::size_case(case, LAYOUT_INVARIANCE_BYTES);
    // Seeded per case, so a variant's data does not depend on which other
    // cases the run selected.
    let mut rng = ChaCha8Rng::seed_from_u64(0x1A_A0_u64);
    let a: Vec<T> = (0..base.elems_a()).map(|_| T::sample(&mut rng)).collect();
    let b: Vec<T> = (0..base.elems_b()).map(|_| T::sample(&mut rng)).collect();
    let build = |s: &Sized, config: &PlanConfig| -> Result<Plan<T>, String> {
        let problem = super::problem_of::<T>(s).map_err(|e| e.to_string())?;
        Plan::<T>::new(&problem, config).map_err(|e| e.to_string())
    };
    let mut failures = 0usize;
    for (name, config) in configs {
        let base_plan = match build(&base, config) {
            Ok(p) => p,
            Err(e) => {
                invariance_skip(t, case.name, T::NAME, name, "base", "the base layout", &e);
                continue;
            }
        };
        let mut d = vec![<T as Element>::zero(); base.elems_c()];
        run_plan(&base_plan, exec, &a, &b, &mut d);
        for order in &orders {
            let variant =
                corpus::size_variant(case, LAYOUT_INVARIANCE_BYTES, corpus::Stress::None, order);
            let plan_v = match build(&variant, config) {
                Ok(p) => p,
                Err(e) => {
                    invariance_skip(
                        t,
                        case.name,
                        T::NAME,
                        name,
                        variant.layout_name(),
                        "the variant",
                        &e,
                    );
                    continue;
                }
            };
            let av = relayout(&a, &base, &variant, Tensor::A);
            let bv = relayout(&b, &base, &variant, Tensor::B);
            let mut dv = vec![<T as Element>::zero(); variant.elems_c()];
            run_plan(&plan_v, exec, &av, &bv, &mut dv);
            let back = relayout(&dv, &variant, &base, Tensor::D);
            let err = super::rel_error(&back, &d);
            let ok = err.is_finite() && err <= tol::<T>();
            if !ok {
                failures += 1;
            }
            t.row(vec![
                case.name.into(),
                T::NAME.into(),
                (*name).into(),
                variant.layout_name().into(),
                format!("{err:.1e}"),
                if ok { "ok".into() } else { "FAIL".into() },
            ]);
        }
    }
    failures
}

/// Prove that every declared layout variant is the **same contraction** as the
/// base, not merely a contraction every engine agrees on.
///
/// Cross-engine agreement cannot see a layout/label mismatch: permuting an
/// operand's strides without permuting its labels is another valid
/// contraction, and the planner, the packed driver, TTGT and TBLIS would all
/// compute it consistently. So the check moves the *same logical tensor* from
/// the base layout into each variant's layout, runs the same plan config on
/// both, and compares the logical output. A failure is a harness bug, not a
/// library result.
///
/// The grid is every order of [`LAYOUT_INVARIANCE_CASE`] plus every non-base
/// variant the run declares, each under the planner's own configuration
/// (`plan`) and under the packed driver forced (`packed`), since the two can
/// take different routes into the same layout.
///
/// The forced configuration is the planner's plus a default grid partition, so
/// the two are one configuration, `plan`, exactly when the knobs already pin a
/// partition (`TCBENCH_PARTITION=<m>x<n>`). A knob that forces the packed
/// driver without pinning one (`TCBENCH_MC`, `TCBENCH_WRITEBACK`, ...) leaves
/// two: both take the packed driver and differ only in the partition, and
/// `plan` is then the planner's configuration as the knobs make it. `printed`
/// is set when a table was written.
fn check_layout_invariance<T: BenchElem>(
    exec: &mut Exec<'_>,
    cases: &[Declared],
    printed: &mut bool,
) -> usize {
    let knobs = crate::knobs::get();
    let planner = knobs.config();
    let packed = knobs.packed_config();
    let mut configs = vec![("plan", planner.clone())];
    if packed != planner {
        configs.push(("packed", packed));
    }

    let mut t = Table::new(&["case", "dtype", "config", "layout", "rel err", "status"]);
    let mut failures = 0usize;
    let mut any = false;
    // The fixture, at every order the families declare.
    if let Some(case) = corpus::corpus()
        .into_iter()
        .find(|c| c.name == LAYOUT_INVARIANCE_CASE)
    {
        let orders = corpus::variants(&case, corpus::Permute::All);
        failures += prove_layout_invariance::<T, _>(exec, &case, orders.iter(), &configs, &mut t);
        any = true;
    }
    // Every other case of this run's grid that declared a variant, at exactly
    // the orders it declared.
    let mut seen: Vec<&str> = Vec::new();
    for declared in cases {
        let name = declared.case.name;
        if name == LAYOUT_INVARIANCE_CASE
            || seen.contains(&name)
            || declared.order.is_base(&declared.case)
        {
            continue;
        }
        seen.push(name);
        let orders = cases
            .iter()
            .filter(|d| d.case.name == name && !d.order.is_base(&d.case))
            .map(|d| &d.order);
        failures += prove_layout_invariance::<T, _>(exec, &declared.case, orders, &configs, &mut t);
        any = true;
    }
    if any {
        // The blank line before the table; the table ends with its last row.
        *printed = true;
        println!();
        t.print();
    }
    failures
}

fn check<T>(
    s: &Sized,
    exec: &mut Exec<'_>,
    t: &mut Table,
    known: bool,
    mut census: Option<&mut crate::report::Census>,
    rows: &[String],
) -> usize
where
    T: BenchElem,
{
    let build = |config: &PlanConfig| -> Result<Plan<T>, String> {
        let problem = super::problem_of::<T>(s).map_err(|e| e.to_string())?;
        Plan::<T>::new(&problem, config).map_err(|e| e.to_string())
    };
    let knobs = crate::knobs::get();
    let (plan, packed) = match (build(&knobs.config()), build(&knobs.packed_config())) {
        (Ok(p), Ok(q)) => (p, q),
        (Err(e), _) | (_, Err(e)) => {
            if let Some(c) = census.as_deref_mut() {
                for row in rows {
                    c.mark_skipped(&s.case_id(), T::NAME, row, "planning failed");
                }
            }
            t.row(vec![
                s.case_id(),
                s.layout_name().into(),
                T::NAME.into(),
                "-".into(),
                "-".into(),
                "-".into(),
                "-".into(),
                "-".into(),
                "-".into(),
                "-".into(),
                format!("PLAN ERROR: {e}"),
            ]);
            return 1;
        }
    };
    let (m, n, k) = s.mnk();

    let mut rng = ChaCha8Rng::seed_from_u64(0xA11CE);
    let mut sample = || {
        if known {
            <T as Element>::one()
        } else {
            T::sample(&mut rng)
        }
    };
    let a: Vec<T> = (0..s.elems_a()).map(|_| sample()).collect();
    let b: Vec<T> = (0..s.elems_b()).map(|_| sample()).collect();
    let mut d: Vec<T> = vec![<T as Element>::zero(); s.elems_c()];
    run_plan(&plan, exec, &a, &b, &mut d);
    // The packed driver, forced, against the planner's own choice.
    let mut dp: Vec<T> = vec![<T as Element>::zero(); s.elems_c()];
    run_plan(&packed, exec, &a, &b, &mut dp);
    let packed_err = super::rel_error(&dp, &d);
    // `dp` has served its one purpose (the forced-packed cross-check); the
    // later arms compare against `d`, so release the output-sized buffer
    // before the next one is allocated. Holding it would raise the verify
    // peak from A+B+2C to A+B+3C, which matters for whole-binary corpora.
    drop(dp);

    let mut fails = usize::from(known && d.iter().any(|&v| v != T::from_f64(k as f64)));

    let ttgt_err: Option<f64> = {
        #[cfg(feature = "blas")]
        {
            let tp = crate::ttgt::TtgtPlan::new(plan.problem());
            let mut scratch = crate::ttgt::TtgtScratch::<T>::new(&tp);
            let mut dt: Vec<T> = vec![<T as Element>::zero(); s.elems_c()];
            let empty: Vec<T> = Vec::new();
            crate::ttgt::ttgt(
                &tp,
                <T as Element>::one(),
                &a,
                &b,
                <T as Element>::zero(),
                &empty,
                &mut dt,
                &mut scratch,
            );
            Some(rel_error(&dt, &d))
        }
        #[cfg(not(feature = "blas"))]
        {
            None
        }
    };

    let tblis_err: Option<f64> = {
        #[cfg(feature = "tblis")]
        {
            use crate::tblis as tb;
            let mut oa = tb::Operand::new(s.la.extents(), s.la.strides(), &s.labels_a);
            let mut ob = tb::Operand::new(s.lb.extents(), s.lb.strides(), &s.labels_b);
            let mut oc = tb::Operand::new(s.lc.extents(), s.lc.strides(), &s.labels_c);
            let mut dt: Vec<T> = vec![<T as Element>::zero(); s.elems_c()];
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
            let mut tc = oc.tensor(
                T::TBLIS_TYPE,
                T::tblis_scalar(0.0),
                dt.as_mut_ptr() as *mut std::ffi::c_void,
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
            };
            Some(rel_error(&dt, &d))
        }
        #[cfg(not(feature = "tblis"))]
        {
            None
        }
    };

    let fmt = |e: Option<f64>| e.map(|v| format!("{v:.1e}")).unwrap_or_else(|| "-".into());
    let limit = tol::<T>();
    let bad = [Some(packed_err), ttgt_err, tblis_err]
        .iter()
        .flatten()
        .any(|&e| !e.is_finite() || e > limit);
    if bad {
        fails += 1;
    }
    let bad = fails != 0;
    t.row(vec![
        s.case_id(),
        s.layout_name().into(),
        T::NAME.into(),
        m.to_string(),
        n.to_string(),
        k.to_string(),
        plan.report().algorithm.name().into(),
        fmt(Some(packed_err)),
        fmt(ttgt_err),
        fmt(tblis_err),
        if bad { "FAIL".into() } else { "ok".into() },
    ]);
    // The check exercised every requested engine row, so each is a measured
    // cell (a FAIL is still measured; the exit status carries the verdict).
    if let Some(c) = census {
        for row in rows {
            c.mark_ok(&s.case_id(), T::NAME, row);
        }
    }
    fails
}
