//! Public-API execution and rejection tests for `DoubleDouble` (issue #220).
//!
//! Every numerical case is checked against an independent pure-Rust 256-bit
//! (`astro_float::BigFloat`) oracle built from the exact `(hi, lo)` input limbs.
#![cfg(feature = "xprec")]

mod common;
use common::placement::pool;

use astro_float::{BigFloat, RoundingMode};
use num_complex::Complex;
use strided_view::{StridedView, StridedViewMut};
use tcontract::api::{
    AccumulationSource, CSpec, ConfigError, ContractionBackend, DType, DotGeneral,
    DoubleDouble as Dd, Error, Labels, LayoutSpec, OperandSpec, Problem, RankK, RankKOp,
    RankKProblem, Scalar, Triangle, Unsupported,
};
use tcontract::{
    Algorithm, ExecutionRoute, OutputContract, PackedRoute, Plan, PlanConfig, Reason,
    TcontractBackend,
};
use tcontract_exec::{BatchPolicy, BatchStrategy, Exec, Pool};
use tcontract_kernel::{BlockingOverride, KernelChoice, Method, SelectError};

/// Double-double has ~106 significand bits (~1.2e-32 u²); an f64 round-trip
/// anywhere in the route would cap accuracy around 1e-16 and fail this bound.
const DD_REL_TOL: f64 = 1e-26;

fn pow2(e: i32) -> f64 {
    2.0f64.powi(e)
}

fn spec(dims: &[usize], strides: &[isize]) -> OperandSpec {
    OperandSpec::new(LayoutSpec::new(dims, strides, 0).unwrap())
}

fn gemm_problem(m: usize, n: usize, k: usize, c: CSpec) -> Problem {
    let labels = Labels::new(&[0, 1], &[1, 2], &[0, 2]);
    let labels = if matches!(c, CSpec::Separate(_)) {
        labels.with_c(&[0, 2])
    } else {
        labels
    };
    Problem::from_labels(
        DType::F64x2,
        spec(&[m, k], &[1, m as isize]),
        spec(&[k, n], &[1, k as isize]),
        c,
        spec(&[m, n], &[1, m as isize]),
        &labels,
    )
    .unwrap()
}

const PREC: usize = 256;
const RM: RoundingMode = RoundingMode::ToEven;

fn to_bf(v: Dd) -> BigFloat {
    let (hi, lo) = v.as_parts();
    BigFloat::from_f64(hi, PREC).add(&BigFloat::from_f64(lo, PREC), PREC, RM)
}

/// Order-of-magnitude estimate for the diagnostic message; the comparison
/// itself is exact `BigFloat::cmp` at 256 bits.
fn approx_f64(v: &BigFloat) -> f64 {
    if v.is_zero() {
        return 0.0;
    }
    match v.exponent() {
        Some(e) if (-1000..=1000).contains(&e) => 2.0f64.powi(e),
        Some(e) if e < -1000 => 0.0,
        Some(_) => f64::INFINITY,
        None if v.is_zero() => 0.0,
        None => f64::NAN,
    }
}

/// Independent 256-bit oracle for `D = alpha * A * B + beta * C` on
/// column-major `m x k`, `k x n`, `m x n` buffers.
fn oracle_gemm(
    m: usize,
    n: usize,
    k: usize,
    alpha: Dd,
    a: &[Dd],
    b: &[Dd],
    beta: Dd,
    c: &[Dd],
) -> Vec<BigFloat> {
    let alpha = to_bf(alpha);
    let beta = to_bf(beta);
    let mut out = Vec::with_capacity(m * n);
    for j in 0..n {
        for i in 0..m {
            let mut acc = BigFloat::new(PREC);
            if !alpha.is_zero() {
                for p in 0..k {
                    let prod = to_bf(a[i + p * m]).mul(&to_bf(b[p + j * k]), PREC, RM);
                    acc = acc.add(&prod, PREC, RM);
                }
                acc = acc.mul(&alpha, PREC, RM);
            }
            if !beta.is_zero() {
                let bc = beta.mul(&to_bf(c[i + j * m]), PREC, RM);
                acc = acc.add(&bc, PREC, RM);
            }
            out.push(acc);
        }
    }
    out
}

fn assert_against_oracle(got: &[Dd], oracle: &[BigFloat], what: &str) {
    assert_eq!(got.len(), oracle.len(), "{what}: length");
    let one = BigFloat::from_f64(1.0, PREC);
    let tol = BigFloat::from_f64(DD_REL_TOL, PREC);
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    for (g, o) in got.iter().zip(oracle) {
        let diff = to_bf(*g).sub(o, PREC, RM).abs();
        let scale = o.abs().max(&one);
        let rel = diff.div(&scale, PREC, RM);
        max_abs = max_abs.max(approx_f64(&diff));
        max_rel = max_rel.max(approx_f64(&rel));
        assert!(
            rel.cmp(&tol) == Some(-1),
            "{what}: relative residual {rel} exceeds {DD_REL_TOL:.1e} (abs error {diff})"
        );
    }
    eprintln!("{what}: max_abs_err~{max_abs:.3e}, max_rel_err~{max_rel:.3e}");
}

/// Deterministic double-double values whose low limbs carry bits below f64's
/// significand (`2^-56` to `2^-70`). Every fifth entry is built with a zero
/// high limb; normalization moves that value into the high limb with a zero
/// low limb, giving an exact tiny `f64` (`~2^-56` to `~2^-64`). These entries
/// exercise tiny-magnitude mixing: an f64-only path represents the input
/// values themselves exactly, and their contribution can be lost when added
/// to an O(1) accumulation.
fn fill_dd(len: usize, seed: u64) -> Vec<Dd> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let hi = ((s >> 11) % 2001) as f64 / 1000.0 - 1.0;
            let lo = (((s >> 27) % 2001) as f64 / 1000.0 - 1.0) * pow2(-56);
            if i % 5 == 0 {
                // A tiny-magnitude value; an f64 accumulation loses its
                // contribution entirely.
                Dd::new(0.0, lo + pow2(-64))
            } else {
                Dd::new(hi, lo)
            }
        })
        .collect()
}

#[test]
fn constructor_new_renormalizes_either_limb_ordering() {
    let lo = pow2(-60);
    // |lo| < |hi|: the low limb survives a sum f64 would round away.
    assert_eq!(Dd::new(1.0, lo).as_parts(), (1.0, lo));
    // Reversed inputs: the larger limb may sit in the `lo` argument.
    assert_eq!(Dd::new(lo, 1.0).as_parts(), (1.0, lo));
    assert_eq!(Dd::new(1e-30, 1.0).as_parts(), (1.0, 1e-30));
    // Overlapping limbs normalize without losing the residual.
    assert_eq!(Dd::new(1.0, 1.0 + pow2(-52)).as_parts(), (2.0, pow2(-52)));
    assert_eq!(Dd::new(1.0, -1.0).as_parts(), (0.0, 0.0));
    // A zero high limb normalizes the surviving value into the high limb.
    assert_eq!(Dd::new(0.0, 1.5).as_parts(), (1.5, 0.0));
    assert_eq!(Dd::new(0.0, 0.0).as_parts(), (0.0, 0.0));
}

#[test]
fn public_scalar_vocabulary_and_neutral_backend_execute_double_double() {
    fn dtype_name<T: Scalar>() -> &'static str {
        T::STORAGE.name()
    }
    assert_eq!(dtype_name::<f32>(), "f32");
    assert_eq!(dtype_name::<f64>(), "f64");
    assert_eq!(dtype_name::<Complex<f32>>(), "c32");
    assert_eq!(dtype_name::<Complex<f64>>(), "c64");
    assert_eq!(dtype_name::<Dd>(), "f64x2");
    assert_eq!(DType::F64x2.size(), 16);
    assert!(!DType::F64x2.is_complex());

    let (m, n, k) = (3, 2, 4);
    let problem = gemm_problem(m, n, k, CSpec::Absent);
    let backend: Box<dyn ContractionBackend<Dd>> = Box::new(TcontractBackend::default());
    let plan = backend
        .prepare(
            &problem,
            &tcontract::api::Requirements::new(),
            &tcontract::api::PlanningBudget::serial(),
        )
        .expect("double-double must stay in the supported planner vocabulary");
    assert_eq!(plan.diagnostics().algorithm, "packed");

    let a = fill_dd(m * k, 1);
    let b = fill_dd(k * n, 2);
    let alpha = Dd::new(0.75, pow2(-58));
    let oracle = oracle_gemm(m, n, k, alpha, &a, &b, Dd::ZERO, &[]);
    let mut d = vec![Dd::ZERO; m * n];
    plan.execute_into(
        &mut Exec::serial(),
        alpha,
        &StridedView::new(&a, &[m, k], &[1, m as isize], 0).unwrap(),
        &StridedView::new(&b, &[k, n], &[1, k as isize], 0).unwrap(),
        &mut StridedViewMut::new(&mut d, &[m, n], &[1, m as isize], 0).unwrap(),
    )
    .unwrap();
    assert_against_oracle(&d, &oracle, "neutral backend");
}

#[test]
fn low_limbs_and_cancellation_survive_against_256bit_oracle() {
    let (m, n, k) = (2, 2, 3);
    let problem = gemm_problem(m, n, k, CSpec::Absent);
    let plan = Plan::<Dd>::new(&problem, &PlanConfig::default()).unwrap();
    assert_eq!(plan.report().algorithm, Algorithm::Packed);
    let packed = plan.report().packed.as_ref().unwrap();
    assert_eq!(packed.family_id, "ref.f64x2.real.4x4");

    // Column-major A (2x3), B (3x2):
    // Row 0: (1 + 2^-60) * 1 - 1 = 2^-60, plus a pure-low term 2^-65.
    // In f64, (1 + 2^-60) rounds to 1.0 and the product's low bits vanish.
    let a = [
        Dd::new(1.0, pow2(-60)),
        Dd::new(0.0, pow2(-65)),
        Dd::new(-1.0, -pow2(-62)),
        Dd::ONE,
        Dd::ONE,
        Dd::ONE,
    ];
    let b = [
        Dd::ONE,
        Dd::ONE,
        Dd::ZERO,
        Dd::new(1.0, -pow2(-58)),
        Dd::ZERO,
        Dd::new(0.0, pow2(-64)),
    ];
    let mut d = [Dd::ZERO; 4];
    plan.execute_into(
        &mut Exec::serial(),
        Dd::ONE,
        &StridedView::new(&a, &[2, 3], &[1, 2], 0).unwrap(),
        &StridedView::new(&b, &[3, 2], &[1, 3], 0).unwrap(),
        &mut StridedViewMut::new(&mut d, &[2, 2], &[1, 2], 0).unwrap(),
    )
    .unwrap();
    let oracle = oracle_gemm(2, 2, 3, Dd::ONE, &a, &b, Dd::ZERO, &[]);
    assert_against_oracle(&d, &oracle, "cancellation and low limbs");
    assert!(d[0].hi() > 0.0, "expected 2^-60 + 2^-65, got {d:?}");
    assert!(
        d.iter().any(|v| v.lo() != 0.0),
        "expected a nonzero low limb, got {d:?}"
    );
}

#[test]
fn default_plan_re_derives_blocking_forced_id_keeps_descriptor_blocking() {
    // The static descriptor carries MC=64/KC=256/NC=1024. An unforced default
    // (Auto + Legacy) plan re-derives cache blocking from the 16-byte scalar;
    // forcing the family id keeps the descriptor blocking.
    let problem = gemm_problem(7, 5, 300, CSpec::Absent);
    let report = Plan::<Dd>::new(&problem, &PlanConfig::default())
        .unwrap()
        .report()
        .clone();
    let packed = report.packed.as_ref().unwrap();
    assert_eq!(packed.family_id, "ref.f64x2.real.4x4");
    assert_eq!((packed.mc, packed.kc, packed.nc), (128, 256, 768));

    let report = Plan::<Dd>::new(
        &problem,
        &PlanConfig {
            kernel: KernelChoice::Id("ref.f64x2.real.4x4".into()),
            ..PlanConfig::default()
        },
    )
    .unwrap()
    .report()
    .clone();
    let packed = report.packed.as_ref().unwrap();
    assert_eq!(packed.family_id, "ref.f64x2.real.4x4");
    assert_eq!((packed.mc, packed.kc, packed.nc), (64, 256, 1024));
}

#[test]
fn nontrivial_k_blocking_matches_256bit_oracle() {
    let (m, n) = (7, 5);
    for k in [100, 300] {
        for (label, cfg) in [
            (
                "override-kc32",
                PlanConfig {
                    blocking: BlockingOverride {
                        mc: Some(16),
                        nc: Some(16),
                        kc: Some(32),
                        ..BlockingOverride::default()
                    },
                    ..PlanConfig::packed()
                },
            ),
            ("default-kc256", PlanConfig::default()),
            (
                "dynamic-tiles",
                PlanConfig {
                    partition: Some(tcontract::Partition::DynamicTiles { job_m: 4, job_n: 4 }),
                    blocking: BlockingOverride {
                        kc: Some(64),
                        ..BlockingOverride::default()
                    },
                    ..PlanConfig::default()
                },
            ),
        ] {
            let problem = gemm_problem(m, n, k, CSpec::Absent);
            let plan = Plan::<Dd>::new(&problem, &cfg).unwrap();
            assert_eq!(plan.report().algorithm, Algorithm::Packed);
            let a = fill_dd(m * k, 10 + k as u64);
            let b = fill_dd(k * n, 20 + k as u64);
            let alpha = Dd::new(1.25, -pow2(-57));
            let oracle = oracle_gemm(m, n, k, alpha, &a, &b, Dd::ZERO, &[]);
            let mut d = vec![Dd::ZERO; m * n];
            plan.execute_into(
                &mut Exec::serial(),
                alpha,
                &StridedView::new(&a, &[m, k], &[1, m as isize], 0).unwrap(),
                &StridedView::new(&b, &[k, n], &[1, k as isize], 0).unwrap(),
                &mut StridedViewMut::new(&mut d, &[m, n], &[1, m as isize], 0).unwrap(),
            )
            .unwrap();
            assert_against_oracle(&d, &oracle, label);
        }
    }
}

#[test]
fn alpha_beta_and_empty_contraction_stay_double_double() {
    let (m, n, k) = (4, 3, 5);
    let a = fill_dd(m * k, 31);
    let b = fill_dd(k * n, 32);
    let c = fill_dd(m * n, 33);

    // Separate C with nonzero beta.
    let problem_sep = gemm_problem(m, n, k, CSpec::Separate(spec(&[m, n], &[1, m as isize])));
    let plan_sep = Plan::<Dd>::new(&problem_sep, &PlanConfig::default()).unwrap();
    let beta = Dd::new(0.5, pow2(-59));
    let oracle_sep = oracle_gemm(m, n, k, Dd::ONE, &a, &b, beta, &c);
    let mut d = vec![Dd::ZERO; m * n];
    plan_sep
        .execute_into_accum(
            &mut Exec::serial(),
            Dd::ONE,
            &StridedView::new(&a, &[m, k], &[1, m as isize], 0).unwrap(),
            &StridedView::new(&b, &[k, n], &[1, k as isize], 0).unwrap(),
            beta,
            AccumulationSource::Separate(
                &StridedView::new(&c, &[m, n], &[1, m as isize], 0).unwrap(),
            ),
            &mut StridedViewMut::new(&mut d, &[m, n], &[1, m as isize], 0).unwrap(),
        )
        .unwrap();
    assert_against_oracle(&d, &oracle_sep, "separate C, nonzero beta");

    // In-place C == D with nonzero beta, then alpha == 0.
    let problem_out = gemm_problem(m, n, k, CSpec::Output(tcontract::api::Op::Identity));
    let plan_out = Plan::<Dd>::new(&problem_out, &PlanConfig::default()).unwrap();
    let mut d_inplace = c.clone();
    let oracle_inplace = oracle_gemm(m, n, k, Dd::ONE, &a, &b, beta, &c);
    plan_out
        .execute_into_accum(
            &mut Exec::serial(),
            Dd::ONE,
            &StridedView::new(&a, &[m, k], &[1, m as isize], 0).unwrap(),
            &StridedView::new(&b, &[k, n], &[1, k as isize], 0).unwrap(),
            beta,
            AccumulationSource::Output,
            &mut StridedViewMut::new(&mut d_inplace, &[m, n], &[1, m as isize], 0).unwrap(),
        )
        .unwrap();
    assert_against_oracle(&d_inplace, &oracle_inplace, "in-place C, nonzero beta");

    let oracle_alpha0 = oracle_gemm(m, n, k, Dd::ZERO, &[], &[], beta, &c);
    let mut d_alpha0 = vec![Dd::ZERO; m * n];
    let poison = Dd::new(f64::NAN, f64::NAN);
    let a_poison = vec![poison; m * k];
    let b_poison = vec![poison; k * n];
    plan_sep
        .execute_into_accum(
            &mut Exec::serial(),
            Dd::ZERO,
            &StridedView::new(&a_poison, &[m, k], &[1, m as isize], 0).unwrap(),
            &StridedView::new(&b_poison, &[k, n], &[1, k as isize], 0).unwrap(),
            beta,
            AccumulationSource::Separate(
                &StridedView::new(&c, &[m, n], &[1, m as isize], 0).unwrap(),
            ),
            &mut StridedViewMut::new(&mut d_alpha0, &[m, n], &[1, m as isize], 0).unwrap(),
        )
        .unwrap();
    assert_against_oracle(&d_alpha0, &oracle_alpha0, "alpha == 0");

    // beta == 0 must not read a poisoned destination.
    let poison = Dd::new(f64::NAN, f64::NAN);
    let mut d_poison = vec![poison; m * n];
    let oracle_beta0 = oracle_gemm(m, n, k, Dd::ONE, &a, &b, Dd::ZERO, &[]);
    plan_out
        .execute_into_accum(
            &mut Exec::serial(),
            Dd::ONE,
            &StridedView::new(&a, &[m, k], &[1, m as isize], 0).unwrap(),
            &StridedView::new(&b, &[k, n], &[1, k as isize], 0).unwrap(),
            Dd::ZERO,
            AccumulationSource::Output,
            &mut StridedViewMut::new(&mut d_poison, &[m, n], &[1, m as isize], 0).unwrap(),
        )
        .unwrap();
    assert_against_oracle(&d_poison, &oracle_beta0, "beta == 0 ignores poisoned D");

    // Empty contraction K == 0, in-place and separate C, beta == 0 and beta != 0.
    let empty_sep = gemm_problem(3, 2, 0, CSpec::Separate(spec(&[3, 2], &[1, 3])));
    let plan_empty = Plan::<Dd>::new(&empty_sep, &PlanConfig::default()).unwrap();
    let c_small = fill_dd(6, 44);
    let beta_small = Dd::new(0.25, pow2(-61));
    let mut d_empty = vec![Dd::ZERO; 6];
    plan_empty
        .execute_into_accum(
            &mut Exec::serial(),
            Dd::ONE,
            &StridedView::new(&[], &[3, 0], &[1, 3], 0).unwrap(),
            &StridedView::new(&[], &[0, 2], &[1, 0], 0).unwrap(),
            beta_small,
            AccumulationSource::Separate(&StridedView::new(&c_small, &[3, 2], &[1, 3], 0).unwrap()),
            &mut StridedViewMut::new(&mut d_empty, &[3, 2], &[1, 3], 0).unwrap(),
        )
        .unwrap();
    let oracle_empty = oracle_gemm(3, 2, 0, Dd::ONE, &[], &[], beta_small, &c_small);
    assert_against_oracle(&d_empty, &oracle_empty, "empty K, separate C");

    let mut d_empty_zero = vec![poison; 6];
    plan_empty
        .execute_into(
            &mut Exec::serial(),
            Dd::ONE,
            &StridedView::new(&[], &[3, 0], &[1, 3], 0).unwrap(),
            &StridedView::new(&[], &[0, 2], &[1, 0], 0).unwrap(),
            &mut StridedViewMut::new(&mut d_empty_zero, &[3, 2], &[1, 3], 0).unwrap(),
        )
        .unwrap();
    assert_eq!(d_empty_zero, vec![Dd::ZERO; 6]);
}

#[test]
fn serial_and_parallel_packed_runs_are_bitwise_identical() {
    let (m, n, k) = (128, 120, 200);
    let problem = gemm_problem(m, n, k, CSpec::Absent);
    let plan = Plan::<Dd>::new(&problem, &PlanConfig::default()).unwrap();
    let a = fill_dd(m * k, 71);
    let b = fill_dd(k * n, 72);
    let alpha = Dd::new(1.0, pow2(-57));
    let oracle = oracle_gemm(m, n, k, alpha, &a, &b, Dd::ZERO, &[]);

    let mut serial = vec![Dd::ZERO; m * n];
    plan.execute_into(
        &mut Exec::serial(),
        alpha,
        &StridedView::new(&a, &[m, k], &[1, m as isize], 0).unwrap(),
        &StridedView::new(&b, &[k, n], &[1, k as isize], 0).unwrap(),
        &mut StridedViewMut::new(&mut serial, &[m, n], &[1, m as isize], 0).unwrap(),
    )
    .unwrap();

    let sp = pool(4);
    let pool = Pool::borrow(&sp);
    // `Auto` weighs the token's measured dispatch costs and the host work
    // model, so on a slower hosted runner it narrows this shape to a width-1
    // serial route. Forcing `Inner` pins one lane at the whole budget, which
    // makes the reported route — and the parallel leg below — deterministic
    // on any host.
    let mut exec = Exec::new(&pool, 4)
        .unwrap()
        .with_batch_policy(BatchPolicy::new(BatchStrategy::Inner));
    let route = plan
        .execution_route(&exec, alpha, OutputContract::Initialized)
        .unwrap();
    let ExecutionRoute::Packed { kind, width } = route else {
        panic!("a packed plan takes the packed route: {route:?}")
    };
    assert_eq!(width, 4, "the forced Inner route takes the whole budget");
    assert!(
        matches!(kind, PackedRoute::Spmd | PackedRoute::Cells),
        "a width-4 team grid, not {kind:?}"
    );
    let mut parallel = vec![Dd::ZERO; m * n];
    plan.execute_into(
        &mut exec,
        alpha,
        &StridedView::new(&a, &[m, k], &[1, m as isize], 0).unwrap(),
        &StridedView::new(&b, &[k, n], &[1, k as isize], 0).unwrap(),
        &mut StridedViewMut::new(&mut parallel, &[m, n], &[1, m as isize], 0).unwrap(),
    )
    .unwrap();

    assert_eq!(parallel, serial, "1T and 4T must be bitwise identical");
    assert_against_oracle(&parallel, &oracle, "4T packed");
}

#[test]
fn unsupported_routes_and_configs_reject_before_any_write() {
    // A copy-free fusable GEMM and an m = n = 1 inner-product shape would pick
    // faer or the inner-product strategy for f64; both must run packed here.
    for (m, n, k) in [(2, 2, 2), (1, 1, 64)] {
        let plan = Plan::<Dd>::new(
            &gemm_problem(m, n, k, CSpec::Absent),
            &PlanConfig::default(),
        )
        .unwrap();
        assert_eq!(plan.report().algorithm, Algorithm::Packed);
        assert_eq!(plan.report().reason, Reason::NotFusable);
        assert_eq!(
            plan.report().packed.as_ref().unwrap().family_id,
            "ref.f64x2.real.4x4"
        );
    }

    // All-batch (Hadamard) problems are declined at plan construction.
    let all_batch = Problem::from_labels(
        DType::F64x2,
        spec(&[2, 2], &[1, 2]),
        spec(&[2, 2], &[1, 2]),
        CSpec::Absent,
        spec(&[2, 2], &[1, 2]),
        &Labels::new(&[0, 1], &[0, 1], &[0, 1]),
    )
    .unwrap();
    assert!(matches!(
        Plan::<Dd>::new(&all_batch, &PlanConfig::default()),
        Err(Error::Unsupported(Unsupported::Reason(_)))
    ));

    // Rank-k updates are declined before planning.
    let rk = RankKProblem::new(
        DType::F64x2,
        LayoutSpec::new(&[2, 2], &[1, 2], 0).unwrap(),
        RankKOp::NoTrans,
        LayoutSpec::new(&[2, 2], &[1, 2], 0).unwrap(),
        RankK {
            triangle: Triangle::Lower,
            hermitian: false,
        },
    )
    .unwrap();
    assert!(matches!(
        Plan::<Dd>::new_rank_k(&rk, &PlanConfig::default()),
        Err(Error::Unsupported(Unsupported::Reason(_)))
    ));

    // Dtype mismatches on both sides.
    let f64_problem = Problem::from_dot_general(
        DType::F64,
        spec(&[2, 2], &[1, 2]),
        spec(&[2, 2], &[1, 2]),
        spec(&[2, 2], &[1, 2]),
        &DotGeneral::new(&[1], &[0], &[], &[]),
    )
    .unwrap();
    assert!(matches!(
        Plan::<Dd>::new(&f64_problem, &PlanConfig::default()),
        Err(Error::Config(ConfigError::DtypeMismatch { .. }))
    ));
    assert!(matches!(
        Plan::<f64>::new(
            &gemm_problem(2, 2, 2, CSpec::Absent),
            &PlanConfig::default()
        ),
        Err(Error::Config(ConfigError::DtypeMismatch { .. }))
    ));

    // A kernel id of another dtype, or a complex method on a real scalar.
    for cfg in [
        PlanConfig {
            kernel: KernelChoice::Id("ref.f64.real.4x4".into()),
            ..PlanConfig::default()
        },
        PlanConfig {
            method: Some(Method::Native),
            ..PlanConfig::default()
        },
    ] {
        assert!(matches!(
            Plan::<Dd>::new(&gemm_problem(2, 2, 2, CSpec::Absent), &cfg),
            Err(Error::Select(
                SelectError::UnknownId { .. } | SelectError::Incompatible { .. }
            ))
        ));
    }

    // A layout mismatch at execution leaves the output untouched.
    let plan = Plan::<Dd>::new(
        &gemm_problem(2, 2, 2, CSpec::Absent),
        &PlanConfig::default(),
    )
    .unwrap();
    let a = [Dd::ONE; 4];
    let sentinel = Dd::new(7.0, pow2(-60));
    let mut d = [sentinel; 4];
    let wrong = StridedView::new(&a, &[2, 2], &[2, 1], 0).unwrap();
    let res = plan.execute_into(
        &mut Exec::serial(),
        Dd::ONE,
        &wrong,
        &StridedView::new(&a, &[2, 2], &[1, 2], 0).unwrap(),
        &mut StridedViewMut::new(&mut d, &[2, 2], &[1, 2], 0).unwrap(),
    );
    assert!(res.is_err());
    assert_eq!(d, [sentinel; 4]);
}

#[test]
fn rank_k_rejects_double_double_after_dtype_and_config_checks() {
    let rk = |dtype| {
        RankKProblem::new(
            dtype,
            LayoutSpec::new(&[2, 2], &[1, 2], 0).unwrap(),
            RankKOp::NoTrans,
            LayoutSpec::new(&[2, 2], &[1, 2], 0).unwrap(),
            RankK {
                triangle: Triangle::Lower,
                hermitian: false,
            },
        )
        .unwrap()
    };
    let rk_f64 = rk(DType::F64);
    let rk_f64x2 = rk(DType::F64x2);
    let bad_config = PlanConfig {
        blocking: BlockingOverride {
            mc: Some(32),
            mc_pct: Some(50),
            ..Default::default()
        },
        ..PlanConfig::default()
    };

    assert!(matches!(
        Plan::<Dd>::new_rank_k(&rk_f64, &PlanConfig::default()),
        Err(Error::Config(ConfigError::DtypeMismatch {
            plan: "f64x2",
            problem: "f64"
        }))
    ));
    assert!(matches!(
        Plan::<Dd>::new_rank_k(&rk_f64, &bad_config),
        Err(Error::Config(ConfigError::DtypeMismatch {
            plan: "f64x2",
            problem: "f64"
        }))
    ));
    assert!(matches!(
        Plan::<Dd>::new_rank_k(&rk_f64x2, &bad_config),
        Err(Error::Config(ConfigError::BlockingExclusive { dim: "mc" }))
    ));
    assert!(matches!(
        Plan::<Dd>::new_rank_k(&rk_f64x2, &PlanConfig::default()),
        Err(Error::Unsupported(Unsupported::Reason(_)))
    ));

    assert!(Plan::<f64>::new_rank_k(&rk_f64, &PlanConfig::default()).is_ok());
}
