//! Public one-item serial GEMM entry (`Plan::serial_one_item` / `SerialOneItem`,
//! tensor4all/tcontract-rs#297): bitwise agreement with the plan on the same
//! executor, refusal of other plan kinds and parallel-item routes, and
//! short-slice boundaries that write nothing on refusal.

use std::num::NonZeroUsize;

use num_complex::{Complex32, Complex64};
use strided_view::{StridedView, StridedViewMut};
use tcontract::api::{
    CSpec, DType, DotGeneral, Labels, LayoutSpec, Op, OperandSpec, Problem, Scalar,
};
use tcontract::{Algorithm, Plan, PlanConfig, SliceAccumulationSource, SmallGemm};
use tcontract_exec::{BatchPolicy, BatchStrategy, Exec, Pool};
use tcontract_kernel::Element;

mod common;

trait Case: Scalar + core::fmt::Debug {
    fn make(len: usize, seed: u64) -> Vec<Self>;
    fn alphas() -> [Self; 3];
    fn bits(&self) -> (u64, u64);
    fn dtype() -> DType;
    fn max_abs_diff(a: Self, b: Self) -> f64;
    fn tolerance() -> f64;
}

fn lcg(n: usize, mut x: u64) -> Vec<f64> {
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
            u * f64::from_bits(((x >> 3) & 0x3 | 0x3fc) << 52 | (x & 0xfffff) << 20)
        })
        .collect()
}

impl Case for f64 {
    fn make(len: usize, seed: u64) -> Vec<Self> {
        lcg(len, seed)
    }
    fn alphas() -> [Self; 3] {
        [1.0, 0.75, -1.3]
    }
    fn bits(&self) -> (u64, u64) {
        (self.to_bits(), 0)
    }
    fn dtype() -> DType {
        DType::F64
    }
    fn max_abs_diff(a: Self, b: Self) -> f64 {
        (a - b).abs()
    }
    fn tolerance() -> f64 {
        1e-9
    }
}

impl Case for f32 {
    fn make(len: usize, seed: u64) -> Vec<Self> {
        lcg(len, seed).into_iter().map(|x| x as f32).collect()
    }
    fn alphas() -> [Self; 3] {
        [1.0, 0.75, -1.3]
    }
    fn bits(&self) -> (u64, u64) {
        (self.to_bits() as u64, 0)
    }
    fn dtype() -> DType {
        DType::F32
    }
    fn max_abs_diff(a: Self, b: Self) -> f64 {
        (a - b).abs() as f64
    }
    fn tolerance() -> f64 {
        1e-3
    }
}

impl Case for Complex32 {
    fn make(len: usize, seed: u64) -> Vec<Self> {
        lcg(2 * len, seed)
            .chunks_exact(2)
            .map(|c| Complex32::new(c[0] as f32, c[1] as f32))
            .collect()
    }
    fn alphas() -> [Self; 3] {
        [
            Complex32::new(1.0, 0.0),
            Complex32::new(0.75, 0.0),
            Complex32::new(-1.3, 0.4),
        ]
    }
    fn bits(&self) -> (u64, u64) {
        (self.re.to_bits() as u64, self.im.to_bits() as u64)
    }
    fn dtype() -> DType {
        DType::C32
    }
    fn max_abs_diff(a: Self, b: Self) -> f64 {
        (a.re - b.re).abs().max((a.im - b.im).abs()) as f64
    }
    fn tolerance() -> f64 {
        1e-3
    }
}

impl Case for Complex64 {
    fn make(len: usize, seed: u64) -> Vec<Self> {
        lcg(2 * len, seed)
            .chunks_exact(2)
            .map(|c| Complex64::new(c[0], c[1]))
            .collect()
    }
    fn alphas() -> [Self; 3] {
        [
            Complex64::new(1.0, 0.0),
            Complex64::new(0.75, 0.0),
            Complex64::new(-1.3, 0.4),
        ]
    }
    fn bits(&self) -> (u64, u64) {
        (self.re.to_bits(), self.im.to_bits())
    }
    fn dtype() -> DType {
        DType::C64
    }
    fn max_abs_diff(a: Self, b: Self) -> f64 {
        (a.re - b.re).abs().max((a.im - b.im).abs())
    }
    fn tolerance() -> f64 {
        1e-9
    }
}

fn matmul_problem<T: Case>(m: usize, n: usize, k: usize, ca: bool, cb: bool, cd: bool) -> Problem {
    let spec = |dims: &[usize]| {
        OperandSpec::new(LayoutSpec::new(dims, &[1, dims[0] as isize], 0).unwrap())
    };
    Problem::from_labels(
        T::dtype(),
        spec(&[m, k]).with_op(if ca { Op::Conjugate } else { Op::Identity }),
        spec(&[k, n]).with_op(if cb { Op::Conjugate } else { Op::Identity }),
        CSpec::Absent,
        spec(&[m, n]).with_op(if cd { Op::Conjugate } else { Op::Identity }),
        &Labels::new(&[0, 2], &[2, 1], &[0, 1]),
    )
    .unwrap()
}

fn plan_on<T: Case>(
    plan: &Plan<T>,
    exec: &mut Exec<'_>,
    alpha: T,
    a: &[T],
    b: &[T],
    m: usize,
    n: usize,
) -> Vec<T> {
    let k = a.len() / m;
    let mut d = vec![<T as Element>::one(); m * n];
    plan.execute_into(
        exec,
        alpha,
        &StridedView::new(a, &[m, k], &[1, m as isize], 0).unwrap(),
        &StridedView::new(b, &[k, n], &[1, k as isize], 0).unwrap(),
        &mut StridedViewMut::new(&mut d, &[m, n], &[1, m as isize], 0).unwrap(),
    )
    .unwrap();
    d
}

fn bits_of<T: Case>(v: &[T]) -> Vec<(u64, u64)> {
    v.iter().map(Case::bits).collect()
}

fn check_with_mut<T: Case>(plan: &Plan<T>, exec: &mut Exec<'_>, label: &str, require_some: bool) {
    let m = plan.problem().d().layout().dims()[0];
    let n = plan.problem().d().layout().dims()[1];
    let k = plan.problem().a().layout().dims()[1];
    let entry = plan.serial_one_item(exec);
    if require_some
        || matches!(plan.report().small_gemm, SmallGemm::Kernel { .. })
            && !plan.problem().d().op().is_conj()
    {
        assert!(
            entry.is_some(),
            "{label}: compact one-item plan ({m}x{n}x{k}, cd={}) must be serial-direct",
            plan.problem().d().op().is_conj()
        );
    }
    for (ia, &alpha) in T::alphas().iter().enumerate() {
        let a = T::make(m * k, 101 + ia as u64);
        let b = T::make(k * n, 211 + ia as u64);
        let Some(handle) = entry else {
            continue;
        };
        let mut got = vec![<T as Element>::one(); m * n + 3];
        assert!(handle.execute_into(alpha, &a, &b, &mut got));
        let reference = plan_on(plan, exec, alpha, &a, &b, m, n);
        assert_eq!(
            bits_of(&got[..m * n]),
            bits_of(&reference),
            "{label} alpha#{ia}: direct entry differs bitwise from plan on same exec"
        );
        assert_eq!(got[m * n..], [<T as Element>::one(); 3]);
    }
}

fn shapes() -> Vec<(usize, usize, usize)> {
    let mut v: Vec<_> = (2usize..=16).map(|n| (n, n, n)).collect();
    v.extend([
        (1, 7, 5),
        (6, 1, 8),
        (2, 2, 1),
        (6, 5, 1),
        (3, 9, 4),
        (13, 7, 11),
        (17, 12, 6),
    ]);
    v
}

#[test]
fn f64_and_c64_match_plan_bitwise_on_serial_exec() {
    for (m, n, k) in shapes() {
        for (ca, cb, cd) in [
            (false, false, false),
            (true, false, false),
            (false, true, false),
            (false, false, true),
            (true, true, true),
        ] {
            let problem = matmul_problem::<f64>(m, n, k, ca, cb, cd);
            let fplan = Plan::<f64>::new(&problem, &PlanConfig::default()).unwrap();
            assert_eq!(fplan.report().algorithm, Algorithm::Faer, "f64 {m}x{n}x{k}");
            if cd {
                assert!(
                    fplan.serial_one_item(&Exec::serial()).is_none(),
                    "conj_d declined"
                );
            }
            check_with_mut(&fplan, &mut Exec::serial(), "serial-f64", !cd);

            let cproblem = matmul_problem::<Complex64>(m, n, k, ca, cb, cd);
            let cplan = Plan::<Complex64>::new(&cproblem, &PlanConfig::default()).unwrap();
            assert_eq!(cplan.report().algorithm, Algorithm::Faer, "c64 {m}x{n}x{k}");
            if cd {
                assert!(
                    cplan.serial_one_item(&Exec::serial()).is_none(),
                    "c64 conj_d declined"
                );
            }
            check_with_mut(&cplan, &mut Exec::serial(), "serial-c64", !cd);
        }
    }
}

#[test]
fn pool_execs_match_plan_bitwise_across_policies() {
    let sp = common::placement::pool(4);
    let pool = Pool::borrow(&sp);
    for (m, n, k) in [
        (2usize, 2, 2),
        (3, 3, 3),
        (4, 4, 4),
        (5, 5, 5),
        (7, 7, 7),
        (8, 8, 8),
        (13, 13, 13),
        (16, 16, 16),
    ] {
        for (strategy, budget) in [
            (BatchStrategy::Auto, 1),
            (BatchStrategy::Auto, 4),
            (BatchStrategy::Sequential, 4),
            (BatchStrategy::Outer, 4),
            (BatchStrategy::Inner, 4),
            (
                BatchStrategy::Split {
                    lanes: NonZeroUsize::new(2).unwrap(),
                },
                4,
            ),
        ] {
            let policy = BatchPolicy::new(strategy);
            let fplan = Plan::<f64>::new(
                &matmul_problem::<f64>(m, n, k, false, false, false),
                &PlanConfig::default(),
            )
            .unwrap();
            let mut exec = Exec::new(&pool, budget).unwrap().with_batch_policy(policy);
            check_with_mut(&fplan, &mut exec, "pool-plain-f64", false);

            let cplan = Plan::<Complex64>::new(
                &matmul_problem::<Complex64>(m, n, k, false, true, false),
                &PlanConfig::default(),
            )
            .unwrap();
            check_with_mut(&cplan, &mut exec, "pool-plain-c64", false);
        }
    }
}

#[test]
fn team_exec_policy_parity_and_general_inner_decline() {
    let Ok(team) = threadteam::Pool::builder()
        .threads(4)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .expect("pool")
        .into_team(4)
    else {
        // Host could not reserve a team; plain-token routes are covered above.
        return;
    };
    for (m, n, k) in [
        (2usize, 2, 2),
        (4, 4, 4),
        (5, 5, 5),
        (8, 8, 8),
        (16, 16, 16),
    ] {
        let plan = Plan::<f64>::new(
            &matmul_problem::<f64>(m, n, k, false, false, false),
            &PlanConfig::default(),
        )
        .unwrap();
        let small = matches!(plan.report().small_gemm, SmallGemm::Kernel { .. });
        for strategy in [
            BatchStrategy::Auto,
            BatchStrategy::Sequential,
            BatchStrategy::Outer,
            BatchStrategy::Inner,
        ] {
            let token = team.exec(4);
            assert!(token.carries_team());
            let mut exec = Exec::from_token(token, None, BatchPolicy::new(strategy));
            let label = format!("team {strategy:?} n={m}");
            let entry = plan.serial_one_item(&exec);
            if small {
                assert!(entry.is_some(), "{label}: SmallKernel ignores item threads");
            } else if matches!(strategy, BatchStrategy::Inner) {
                // Forced Inner at budget 4 gives item_threads = 4 on a team.
                assert!(
                    entry.is_none(),
                    "{label}: General Inner on team must decline"
                );
            }
            check_with_mut(&plan, &mut exec, &label, small);
        }
    }
}

#[test]
fn another_kind_plans_and_layouts_are_declined() {
    let l = |d: &[usize], s: &[isize]| OperandSpec::new(LayoutSpec::new(d, s, 0).unwrap());
    let packed = Plan::<f64>::new(
        &matmul_problem::<f64>(4, 4, 4, false, false, false),
        &PlanConfig::packed(),
    )
    .unwrap();
    assert!(packed.serial_one_item(&Exec::serial()).is_none());

    let batched_p = Problem::from_dot_general(
        DType::F64,
        l(&[4, 4, 4], &[1, 4, 16]),
        l(&[4, 4, 4], &[1, 4, 16]),
        l(&[4, 4, 4], &[1, 4, 16]),
        &DotGeneral::new(&[1], &[0], &[2], &[2]),
    )
    .unwrap();
    let batched = Plan::<f64>::new(&batched_p, &PlanConfig::default()).unwrap();
    assert!(batched.serial_one_item(&Exec::serial()).is_none());

    let row_major = Problem::from_labels(
        DType::F64,
        l(&[4, 4], &[4, 1]),
        l(&[4, 4], &[1, 4]),
        CSpec::Absent,
        l(&[4, 4], &[1, 4]),
        &Labels::new(&[0, 2], &[2, 1], &[0, 1]),
    )
    .unwrap();
    let rm_plan = Plan::<f64>::new(&row_major, &PlanConfig::default()).unwrap();
    assert!(rm_plan.serial_one_item(&Exec::serial()).is_none());

    let offset_p = Problem::from_labels(
        DType::F64,
        OperandSpec::new(LayoutSpec::new(&[4, 4], &[1, 4], 2).unwrap()),
        l(&[4, 4], &[1, 4]),
        CSpec::Absent,
        l(&[4, 4], &[1, 4]),
        &Labels::new(&[0, 2], &[2, 1], &[0, 1]),
    )
    .unwrap();
    let off_plan = Plan::<f64>::new(&offset_p, &PlanConfig::default()).unwrap();
    assert!(off_plan.serial_one_item(&Exec::serial()).is_none());

    let padded_p = Problem::from_labels(
        DType::F64,
        l(&[4, 4], &[1, 6]),
        l(&[4, 4], &[1, 4]),
        CSpec::Absent,
        l(&[4, 4], &[1, 4]),
        &Labels::new(&[0, 2], &[2, 1], &[0, 1]),
    )
    .unwrap();
    let pad_plan = Plan::<f64>::new(&padded_p, &PlanConfig::default()).unwrap();
    assert!(pad_plan.serial_one_item(&Exec::serial()).is_none());

    let elem_p = Problem::from_labels(
        DType::F64,
        l(&[16], &[1]),
        l(&[16], &[1]),
        CSpec::Absent,
        l(&[16], &[1]),
        &Labels::new(&[0], &[0], &[0]),
    )
    .unwrap();
    let elem_plan = Plan::<f64>::new(&elem_p, &PlanConfig::default()).unwrap();
    assert_eq!(elem_plan.report().algorithm, Algorithm::Elementwise);
    assert!(elem_plan.serial_one_item(&Exec::serial()).is_none());

    // Square role-transpose: A's layout is still compact column-major [4, 4],
    // but its M axis has stride 4 and its K axis stride 1.
    let sq_transp_p = Problem::from_labels(
        DType::F64,
        l(&[4, 4], &[1, 4]),
        l(&[4, 4], &[1, 4]),
        CSpec::Absent,
        l(&[4, 4], &[1, 4]),
        &Labels::new(&[2, 0], &[2, 1], &[0, 1]),
    )
    .unwrap();
    let sq_transp = Plan::<f64>::new(&sq_transp_p, &PlanConfig::default()).unwrap();
    assert_eq!(sq_transp.report().algorithm, Algorithm::Faer);
    assert!(sq_transp.serial_one_item(&Exec::serial()).is_none());

    // Extent-1 axes still require compact strides and offset zero.
    let thin_b_bad_stride = Problem::from_labels(
        DType::F64,
        l(&[6, 8], &[1, 6]),
        l(&[8, 1], &[1, 4]),
        CSpec::Absent,
        l(&[6, 1], &[1, 6]),
        &Labels::new(&[0, 2], &[2, 1], &[0, 1]),
    )
    .unwrap();
    let thin_b = Plan::<f64>::new(&thin_b_bad_stride, &PlanConfig::default()).unwrap();
    assert_eq!(thin_b.report().algorithm, Algorithm::Faer);
    assert!(thin_b.serial_one_item(&Exec::serial()).is_none());

    let inner_111 = matmul_problem::<f64>(1, 1, 1, false, false, false);
    let inner_plan = Plan::<f64>::new(&inner_111, &PlanConfig::default()).unwrap();
    assert_eq!(inner_plan.report().algorithm, Algorithm::InnerProduct);
    assert!(inner_plan.serial_one_item(&Exec::serial()).is_none());
}

#[test]
fn short_slices_write_nothing_and_zero_alpha_scales_product() {
    for n in [2usize, 3, 4, 5, 6, 8, 16] {
        let plan = Plan::<Complex64>::new(
            &matmul_problem::<Complex64>(n, n, n, true, false, false),
            &PlanConfig::default(),
        )
        .unwrap();
        let entry = plan
            .serial_one_item(&Exec::serial())
            .unwrap_or_else(|| panic!("n={n} should have a serial entry"));
        let nn = n * n;
        let a = Complex64::make(nn + 4, 1);
        let b = Complex64::make(nn + 4, 2);
        let sentinel = Complex64::new(9.0, -7.0);
        for alpha in Complex64::alphas() {
            let mut d = vec![sentinel; nn + 4];
            assert!(entry.execute_into(alpha, &a, &b, &mut d), "n={n}");
            assert_eq!(d[nn..], [sentinel; 4]);
        }
        for (la, lb, ld) in [(nn - 1, nn, nn), (nn, nn - 1, nn), (nn, nn, nn - 1)] {
            let mut d = vec![sentinel; ld];
            assert!(!entry.execute_into(Complex64::new(1.0, 0.0), &a[..la], &b[..lb], &mut d));
            assert_eq!(d, vec![sentinel; ld]);
        }
        let mut dz = vec![sentinel; nn];
        assert!(entry.execute_into(Complex64::new(0.0, 0.0), &a, &b, &mut dz));
        assert!(dz.iter().all(|&z| z.re == 0.0 && z.im == 0.0));
    }

    // Extent-1 handle uses the general `m*n`, `m*k`, `k*n` length checks.
    let sentinel = Complex64::new(9.0, -7.0);
    let thin = Plan::<Complex64>::new(
        &matmul_problem::<Complex64>(6, 1, 8, false, false, false),
        &PlanConfig::default(),
    )
    .unwrap()
    .serial_one_item(&Exec::serial())
    .unwrap();
    let a = Complex64::make(48, 3);
    let b = Complex64::make(8, 4);
    let mut d = vec![sentinel; 6];
    assert!(thin.execute_into(Complex64::new(1.0, 0.0), &a, &b, &mut d));
    for (la, lb, ld) in [(47, 8, 6), (48, 7, 6), (48, 8, 5)] {
        let mut d = vec![sentinel; ld];
        assert!(!thin.execute_into(Complex64::new(1.0, 0.0), &a[..la], &b[..lb], &mut d));
        assert_eq!(d, vec![sentinel; ld]);
    }
}

#[test]
fn execute_into_uninit_matches_execute_into_bytes_and_refuses_short_slices() {
    use std::mem::MaybeUninit;

    fn check<T: Case>(
        label: &str,
        m: usize,
        n: usize,
        k: usize,
        ca: bool,
        cb: bool,
        check_bytes: bool,
    ) {
        let plan = Plan::<T>::new(
            &matmul_problem::<T>(m, n, k, ca, cb, false),
            &PlanConfig::default(),
        )
        .unwrap();
        let mut exec = Exec::serial();
        let entry = plan
            .serial_one_item(&exec)
            .unwrap_or_else(|| panic!("{label}: compact one-item plan must have an entry"));
        let trailing = T::make(1, 7)[0];
        let sentinel = T::make(1, 9)[0];
        for &alpha in T::alphas().iter() {
            let a = T::make(m * k, 31);
            let b = T::make(k * n, 47);
            let mut initialized = vec![trailing; m * n + 2];
            assert!(entry.execute_into(alpha, &a, &b, &mut initialized));
            let mut uninit: Vec<MaybeUninit<T>> =
                (0..m * n).map(|_| MaybeUninit::uninit()).collect();
            uninit.extend((0..2).map(|_| MaybeUninit::new(trailing)));
            assert!(entry.execute_into_uninit(alpha, &a, &b, &mut uninit));
            let mut prefilled: Vec<MaybeUninit<T>> =
                (0..m * n).map(|_| MaybeUninit::new(sentinel)).collect();
            prefilled.extend((0..2).map(|_| MaybeUninit::new(trailing)));
            assert!(entry.execute_into_uninit(alpha, &a, &b, &mut prefilled));

            let len = std::mem::size_of::<T>() * m * n;
            // SAFETY: `execute_into` initialized `initialized[..m*n]`, and both
            // `execute_into_uninit` calls returned true so the corresponding
            // prefixes of `uninit` and `prefilled` are initialized; all slices
            // are live for the comparison.
            let (want, got, got2) = unsafe {
                (
                    std::slice::from_raw_parts(initialized.as_ptr().cast::<u8>(), len),
                    std::slice::from_raw_parts(uninit.as_ptr().cast::<u8>(), len),
                    std::slice::from_raw_parts(prefilled.as_ptr().cast::<u8>(), len),
                )
            };
            assert_eq!(
                got, got2,
                "{label} {m}x{n}x{k} alpha: output depends on prior contents"
            );
            if check_bytes {
                assert_eq!(got, want, "{label} {m}x{n}x{k} alpha: output bytes differ");
            } else {
                let mut fresh: Vec<MaybeUninit<T>> =
                    (0..m * n).map(|_| MaybeUninit::uninit()).collect();
                let fresh_out = plan
                    .execute_uninit_slices(
                        &mut exec,
                        alpha,
                        (&a, 0),
                        (&b, 0),
                        <T as Element>::zero(),
                        SliceAccumulationSource::Absent,
                        (&mut fresh, 0),
                    )
                    .unwrap();
                assert_eq!(fresh_out.len(), m * n);
                for i in 0..m * n {
                    // SAFETY: `execute_into_uninit` returned true, so
                    // `uninit[i]` is initialized; `fresh_out` is initialized.
                    let got_v = unsafe { uninit[i].assume_init() };
                    assert_eq!(
                        got_v.bits(),
                        fresh_out[i].bits(),
                        "{label} {m}x{n}x{k} alpha: differs from execute_uninit_slices"
                    );
                    let diff = T::max_abs_diff(initialized[i], got_v);
                    assert!(
                        diff <= T::tolerance(),
                        "{label} {m}x{n}x{k} alpha: differs from execute_into by {diff}"
                    );
                }
            }
            for x in uninit[m * n..].iter().chain(&prefilled[m * n..]) {
                // SAFETY: these trailing elements were initialized above.
                let v = unsafe { x.assume_init() };
                assert_eq!(
                    v.bits(),
                    trailing.bits(),
                    "{label} {m}x{n}x{k}: trailing element written"
                );
            }

            for (la, lb, ld) in [
                (m * k - 1, k * n, m * n),
                (m * k, k * n - 1, m * n),
                (m * k, k * n, m * n - 1),
            ] {
                let mut d0 = vec![sentinel; ld];
                let mut d1: Vec<MaybeUninit<T>> =
                    (0..ld).map(|_| MaybeUninit::new(sentinel)).collect();
                let r0 = entry.execute_into(alpha, &a[..la], &b[..lb], &mut d0);
                let r1 = entry.execute_into_uninit(alpha, &a[..la], &b[..lb], &mut d1);
                assert_eq!(r0, r1, "{label} {m}x{n}x{k}: short-slice refusal differs");
                assert!(!r0 && !r1, "{label} {m}x{n}x{k}: short slice was accepted");
                assert!(d0.iter().all(|v| v.bits() == sentinel.bits()));
                for x in &d1 {
                    // SAFETY: `d1` was initialized with `sentinel` above.
                    assert_eq!(unsafe { x.assume_init() }.bits(), sentinel.bits());
                }
            }
        }
    }

    // Fixed-size small-GEMM shapes, plus general faer shapes above colmat's
    // 16^3 nano-GEMM threshold (where the replace and uninit entries take the
    // same kernel); `check_bytes` compares the output bit for bit.
    for (m, n, k) in [(2usize, 2, 2), (3, 3, 3), (17, 17, 17), (20, 15, 15)] {
        check::<f32>("f32", m, n, k, true, false, true);
        check::<f64>("f64", m, n, k, true, false, true);
        check::<Complex32>("c32", m, n, k, true, false, true);
        check::<Complex64>("c64", m, n, k, true, false, true);
    }
    // General faer shapes below the threshold and extent-1 shapes still never
    // read the prior output and refuse short slices like `execute_into`; they
    // match `execute_uninit_slices` bitwise and `execute_into` numerically.
    // `f64` 5x5x5 takes the fixed-size kernel and matches `execute_into` too.
    for (m, n, k) in [(6usize, 6, 6), (5, 5, 5), (6, 1, 8), (1, 7, 5)] {
        check::<f32>("f32", m, n, k, true, false, false);
        check::<f64>("f64", m, n, k, true, false, (m, n, k) == (5, 5, 5));
        check::<Complex32>("c32", m, n, k, true, false, false);
        check::<Complex64>("c64", m, n, k, true, false, false);
    }
    // Conjugated B on general and extent-1 shapes.
    for (m, n, k) in [(6usize, 6, 6), (5, 5, 5), (1, 7, 5)] {
        check::<f32>("f32", m, n, k, true, true, false);
        check::<f64>("f64", m, n, k, true, true, false);
        check::<Complex32>("c32", m, n, k, true, true, false);
        check::<Complex64>("c64", m, n, k, true, true, false);
    }
}
