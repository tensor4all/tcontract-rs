//! The packed rank-k family against the reference kernel (#175 step 2): which
//! shapes are bit-identical, which are within a tolerance, and — in the
//! `#[ignore]`d `timing_table` — how much faster it is.
//!
//! Run the table with
//! `CARGO_BUILD_JOBS=4 taskset -c <cpu> cargo test -p tcontract --release --lib rank_k_tests -- --ignored --nocapture`.

use std::time::Instant;

use num_complex::{Complex32, Complex64};
use strided_view::{StridedView, StridedViewMut};
use tcontract_exec::Exec;
use tcontract_kernel::{Element, Real};
use tcontract_testkit::fixtures::{seeded, small_ints};

use super::RankKPlan;
use crate::api::{LayoutSpec, RankK, RankKOp, RankKProblem, Scalar, Triangle};
use crate::{Plan, PlanConfig};

fn bits<T: Scalar>(x: T) -> (u64, u64) {
    (x.re().to_f64().to_bits(), x.im().to_f64().to_bits())
}

struct Run<T> {
    a: Vec<T>,
    problem: RankKProblem,
    n: usize,
}

impl<T: Scalar> Run<T> {
    fn new(n: usize, k: usize, op: RankKOp, kind: RankK, exact: bool) -> Self {
        let dims = match op {
            RankKOp::NoTrans => [n, k],
            RankKOp::Trans => [k, n],
        };
        // Column-major `A`, the layout an SDP factor has.
        let strides = [1, dims[0] as isize];
        let a = if exact {
            small_ints::<T>(7, n * k)
        } else {
            seeded::<T>(7, n * k)
        };
        let problem = RankKProblem::new(
            T::STORAGE,
            LayoutSpec::new(&dims, &strides, 0).unwrap(),
            op,
            LayoutSpec::new(&[n, n], &[1, n as isize], 0).unwrap(),
            kind,
        )
        .unwrap();
        Self { a, problem, n }
    }

    fn view(&self) -> StridedView<'_, T> {
        let (d, s) = (self.problem.a().dims(), self.problem.a().strides());
        StridedView::new(&self.a, d, s, 0).unwrap()
    }

    /// `C0` with a sentinel in the untouched triangle, real on the diagonal.
    fn c0(&self, hermitian: bool, kind: RankK, exact: bool) -> Vec<T> {
        let n = self.n;
        let fill = if exact {
            small_ints::<T>(3, n * n)
        } else {
            seeded::<T>(11, n * n)
        };
        (0..n * n)
            .map(|p| {
                let (i, j) = (p % n, p / n);
                if !kind.triangle.contains(i, j) {
                    T::from_parts(Real::from_f64(f64::NAN), Real::from_f64(f64::NAN))
                } else if hermitian && i == j {
                    T::from_parts(fill[p].re(), Real::ZERO)
                } else {
                    fill[p]
                }
            })
            .collect()
    }

    fn reference(&self, alpha: T, beta: T, c: &mut [T]) {
        let mut cv = StridedViewMut::new(c, &[self.n, self.n], &[1, self.n as isize], 0).unwrap();
        RankKPlan {
            problem: self.problem.clone(),
        }
        .run(alpha, &self.view(), beta, &mut cv);
    }

    fn packed(&self, plan: &Plan<T>, alpha: T, beta: T, c: &mut [T]) {
        let mut cv = StridedViewMut::new(c, &[self.n, self.n], &[1, self.n as isize], 0).unwrap();
        plan.execute_rank_k(&mut Exec::serial(), alpha, &self.view(), beta, &mut cv)
            .unwrap();
    }
}

/// `(identical elements, max relative deviation)` of the requested triangle,
/// after asserting that the untouched triangle is the same NaN bit pattern.
fn compare<T: Scalar>(n: usize, kind: RankK, got: &[T], want: &[T]) -> (usize, f64) {
    let (mut same, mut worst, mut scale) = (0, 0.0_f64, 1.0_f64);
    for j in 0..n {
        for i in 0..n {
            let (g, w) = (got[i + n * j], want[i + n * j]);
            if kind.triangle.contains(i, j) {
                same += usize::from(bits(g) == bits(w));
                worst = worst.max(g.sub(w).norm());
                scale = scale.max(w.norm());
            } else {
                assert_eq!(bits(g), bits(w), "outside element ({i},{j}) changed");
            }
        }
    }
    (same, worst / scale)
}

fn case<T: Scalar>(n: usize, k: usize, op: RankKOp, tri: Triangle, exact: bool) -> (usize, f64) {
    let hermitian = T::IS_COMPLEX;
    let kind = RankK {
        triangle: tri,
        hermitian,
    };
    let run = Run::<T>::new(n, k, op, kind, exact);
    let plan = Plan::<T>::new_rank_k(&run.problem, &PlanConfig::packed()).unwrap();
    let (alpha, beta) = (
        <T as Element>::one(),
        T::from_parts(Real::from_f64(-0.5), Real::ZERO),
    );
    let (mut want, mut got) = (
        run.c0(hermitian, kind, exact),
        run.c0(hermitian, kind, exact),
    );
    run.reference(alpha, beta, &mut want);
    run.packed(&plan, alpha, beta, &mut got);
    compare(n, kind, &got, &want)
}

const SHAPES: [(usize, usize); 6] = [(5, 3), (33, 8), (64, 40), (90, 255), (70, 300), (130, 520)];

/// Integer-valued `A` and `C` (and `beta = -1/2`) make every product, partial sum
/// and `beta * C` term exact, so the
/// accumulation order cannot matter: the packed family is bit-identical to the
/// reference for every shape, dtype, orientation and triangle.
#[test]
fn exact_data_is_bit_identical() {
    fn all<T: Scalar>() {
        for (n, k) in SHAPES {
            for op in [RankKOp::NoTrans, RankKOp::Trans] {
                for tri in [Triangle::Lower, Triangle::Upper] {
                    let (same, dev) = case::<T>(n, k, op, tri, true);
                    assert_eq!(
                        same,
                        n * (n + 1) / 2,
                        "{} n={n} k={k} {op:?} {tri:?}: max dev {dev}",
                        T::STORAGE.name()
                    );
                }
            }
        }
    }
    all::<f64>();
    all::<f32>();
    all::<Complex64>();
    all::<Complex32>();
}

/// Rounded data: the tiling changes the summation order (a micro-kernel sums
/// each `KC` slab separately and the slab sums are added through `C`, and the
/// kernels may fuse multiply and add), so equality is a tolerance, not bits.
/// The table lists what was observed; the assertion is the stated bound
/// `k * eps` relative to the largest element.
#[test]
fn rounded_data_is_within_the_stated_tolerance() {
    fn all<T: Scalar>(eps: f64) {
        for (n, k) in SHAPES {
            let (same, dev) = case::<T>(n, k, RankKOp::NoTrans, Triangle::Lower, false);
            println!(
                "{:>4} n={n:<4} k={k:<4} identical {same:>6}/{:<6} max rel dev {dev:.2e}",
                T::STORAGE.name(),
                n * (n + 1) / 2
            );
            assert!(
                dev <= 4.0 * (k as f64) * eps,
                "{} n={n} k={k}: {dev}",
                T::STORAGE.name()
            );
        }
    }
    all::<f64>(f64::EPSILON);
    all::<f32>(f32::EPSILON as f64);
    all::<Complex64>(f64::EPSILON);
    all::<Complex32>(f32::EPSILON as f64);
}

fn best<F: FnMut()>(mut f: F, min_runs: usize) -> f64 {
    f();
    let mut times: Vec<f64> = (0..min_runs.max(7))
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn timing_row<T: Scalar>(n: usize, k: usize) {
    let kind = RankK {
        triangle: Triangle::Lower,
        hermitian: T::IS_COMPLEX,
    };
    let run = Run::<T>::new(n, k, RankKOp::NoTrans, kind, false);
    let packed_plan = Plan::<T>::new_rank_k(&run.problem, &PlanConfig::packed()).unwrap();
    let (alpha, beta) = (<T as Element>::one(), <T as Element>::zero());
    let mut c = run.c0(T::IS_COMPLEX, kind, false);
    // The general product the issue says rank-k is expressed as today: the full
    // `n x n` result, one plan, both operands aliased.
    let general = Plan::<T>::new(run.problem.general(), &PlanConfig::default()).unwrap();
    // The same product on the packed driver, so the comparison with the packed
    // rank-k family is kernel against kernel (the default plan may pick faer).
    let general_pk = Plan::<T>::new(run.problem.general(), &PlanConfig::packed()).unwrap();
    let av = run.view();
    let reps = (4e9 / (n * n * k) as f64).clamp(3.0, 40.0) as usize;
    let t_ref = best(|| run.reference(alpha, beta, &mut c), reps.min(5));
    let t_pk = best(|| run.packed(&packed_plan, alpha, beta, &mut c), reps);
    let t_gen = best(
        || {
            let mut cv = StridedViewMut::new(&mut c, &[n, n], &[1, n as isize], 0).unwrap();
            general
                .execute_into(&mut Exec::serial(), alpha, &av, &av, &mut cv)
                .unwrap();
        },
        reps,
    );
    let t_genpk = best(
        || {
            let mut cv = StridedViewMut::new(&mut c, &[n, n], &[1, n as isize], 0).unwrap();
            general_pk
                .execute_into(&mut Exec::serial(), alpha, &av, &av, &mut cv)
                .unwrap();
        },
        reps,
    );
    let macs = (n * (n + 1) / 2 * k) as f64 * if T::IS_COMPLEX { 4.0 } else { 1.0 };
    println!(
        "{:>4} n={n:<4} k={k:<4} reference {:>9.3} ms  packed {:>9.3} ms ({:>6.2} Gmadd/s)  general {:>9.3} ms  general(packed) {:>9.3} ms  ref/packed {:>6.2}x  general/packed {:>5.2}x  general(packed)/packed {:>5.2}x",
        T::STORAGE.name(),
        t_ref * 1e3,
        t_pk * 1e3,
        macs / t_pk * 1e-9,
        t_gen * 1e3,
        t_genpk * 1e3,
        t_ref / t_pk,
        t_gen / t_pk,
        t_genpk / t_pk,
    );
}

/// The measurement: serial, one thread. `#[ignore]`d because it is a benchmark.
#[test]
#[ignore = "benchmark: run with --release -- --ignored --nocapture"]
fn timing_table() {
    for (n, k) in [
        (512, 32),
        (256, 256),
        (512, 512),
        (128, 32),
        (64, 16),
        (48, 16),
        (32, 16),
        (24, 16),
    ] {
        timing_row::<f64>(n, k);
    }
    for (n, k) in [(512, 32), (256, 256)] {
        timing_row::<Complex64>(n, k);
    }
}

/// With the portable reference family (`ref.f64.real.4x4`: separate multiply and
/// add, ascending `k`, no fusion) a single-slab real update matches the
/// reference kernel bit for bit even on rounded data; a second `KC` slab splits
/// the sum and it does not.
#[test]
fn portable_family_is_bit_identical_within_one_slab() {
    use tcontract_kernel::KernelChoice;
    let cfg = PlanConfig {
        kernel: KernelChoice::Id("ref.f64.real.4x4".into()),
        ..PlanConfig::default()
    };
    let kind = RankK {
        triangle: Triangle::Lower,
        hermitian: false,
    };
    for (n, k) in [(5, 3), (33, 8), (64, 40), (90, 255), (70, 300)] {
        let run = Run::<f64>::new(n, k, RankKOp::NoTrans, kind, false);
        let plan = Plan::<f64>::new_rank_k(&run.problem, &cfg).unwrap();
        let (mut want, mut got) = (run.c0(false, kind, false), run.c0(false, kind, false));
        run.reference(1.0, -0.5, &mut want);
        run.packed(&plan, 1.0, -0.5, &mut got);
        let (same, dev) = compare(n, kind, &got, &want);
        let all = n * (n + 1) / 2;
        println!("portable n={n} k={k}: identical {same}/{all} dev {dev:.2e}");
        if k <= 256 {
            assert_eq!(
                same, all,
                "n={n} k={k}: one slab must be bitwise the reference"
            );
        } else {
            assert!(dev <= 4.0 * k as f64 * f64::EPSILON, "n={n} k={k}: {dev}");
        }
    }
}
