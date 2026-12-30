// SPDX-License-Identifier: Apache-2.0
//! tensor4all/tcontract-rs#297: `Plan::serial_one_item` (`tcontract` arm)
//! against the direct-replay route of tenferro-cpu's `src/contraction/l1.rs`
//! (`classify_direct`, `run_direct_faer`, `run_direct_small` and
//! `DirectReplay` at tenferro-rs commit `6fe6ba0`, Apache-2.0), adapted as a
//! close reference translation to `tcontract::Plan` and `tcontract_exec::Exec`
//! for the reference arm only. Source consulted:
//! https://github.com/tensor4all/tenferro-rs/blob/6fe6ba0/crates/tenferro-cpu/src/contraction/l1.rs
//! (lines 86-96 and 304-454). License text: root `LICENSE-APACHE`.
//!
//! Both arms are timed as a warm L1 direct hit on compact column-major
//! slices with `beta == 0, alpha = 1`: route classification is done once
//! outside the timed loop, as tenferro's `Entry` caches `entry.direct`.
//!
//! Modes:
//! - default (`pair`): `copy` vs `tcontract`; `--gate` exits 1 if any row's
//!   median ratio `tcontract / copy` exceeds 1.03 or `tcontract` allocates.
//! - `--aa`: `copy` vs `copy` (noise floor of the same protocol).
//!
//! Timed boundary: one single-item serial GEMM call on `&[T]` / `&mut [T]`
//! slices; excludes plan/handle construction and executor construction.
//! Every arm is primed by wall time (`--prime-ms`, default 1500 ms) and timed
//! in paired, alternating-order rounds over `iters` calls per sample window.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use faer::linalg::matmul::matmul_with_conj;
use faer::{Accum, Conj, MatMut, MatRef, Par};
use num_complex::Complex64;
use strided_view::{StridedView, StridedViewMut};
use tcontract::api::{DType, DotGeneral, LayoutSpec, OperandSpec, Problem, Scalar};
use tcontract::{Algorithm, Plan, PlanConfig, SmallGemm};
use tcontract_exec::{BatchQuery, Exec};
use tcontract_kernel::Element;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

struct Counting;

// SAFETY: forwards to the system allocator unchanged; counter is atomic.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

// --- Reference arm: tenferro-cpu L1 direct replay at 6fe6ba0 (Apache-2.0) ---

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DirectReplay {
    None,
    Faer,
    SmallKernel(usize),
}

trait L1Scalar: Scalar + PartialEq + std::ops::Mul<Output = Self> {
    const MULADD_SCALE: f64;
    fn one_val() -> Self;
    fn conj_val(self) -> Self;
}

impl L1Scalar for f64 {
    const MULADD_SCALE: f64 = 1.0;
    fn one_val() -> Self {
        1.0
    }
    fn conj_val(self) -> Self {
        self
    }
}

impl L1Scalar for Complex64 {
    const MULADD_SCALE: f64 = 4.0;
    fn one_val() -> Self {
        Complex64::new(1.0, 0.0)
    }
    fn conj_val(self) -> Self {
        Element::conj(self)
    }
}

struct Config {
    lhs_contracting_dims: Vec<usize>,
    rhs_contracting_dims: Vec<usize>,
    lhs_batch_dims: Vec<usize>,
    rhs_batch_dims: Vec<usize>,
}

fn config() -> Config {
    Config {
        lhs_contracting_dims: vec![1],
        rhs_contracting_dims: vec![0],
        lhs_batch_dims: Vec::new(),
        rhs_batch_dims: Vec::new(),
    }
}

fn classify_direct<T: L1Scalar>(
    plan: &Plan<T>,
    exec: &Exec<'_>,
    budget: usize,
    has_team: bool,
    dims: &[usize; 6],
    config: &Config,
) -> DirectReplay {
    let [m, k, k2, n, om, on] = *dims;
    let standard = config.lhs_contracting_dims.as_slice() == [1]
        && config.rhs_contracting_dims.as_slice() == [0]
        && config.lhs_batch_dims.is_empty()
        && config.rhs_batch_dims.is_empty()
        && k == k2
        && (om, on) == (m, n)
        && m > 0
        && n > 0
        && k > 0;
    if !standard {
        return DirectReplay::None;
    }
    let report = plan.report();
    if report.algorithm != Algorithm::Faer {
        return DirectReplay::None;
    }
    match report.small_gemm {
        SmallGemm::Kernel { n: kn } if m == kn && n == kn && k == kn && (2..=5).contains(&kn) => {
            DirectReplay::SmallKernel(kn)
        }
        SmallGemm::General => {
            if budget == 1 {
                return DirectReplay::Faer;
            }
            let muladds = m as f64 * n as f64 * k as f64 * T::MULADD_SCALE;
            let query = BatchQuery::new(1, muladds)
                .with_item_parallel(has_team)
                .with_outer_only_when_item_serial(true)
                .with_item_sections(1);
            let decision = exec.batch_decision(&query);
            if decision.lanes == 1 && decision.item_threads == 1 {
                DirectReplay::Faer
            } else {
                DirectReplay::None
            }
        }
        _ => DirectReplay::None,
    }
}

fn run_direct_faer<T: L1Scalar + faer::traits::ComplexField>(
    dims: &[usize; 6],
    conj: (bool, bool),
    alpha: T,
    a: &[T],
    b: &[T],
    d: &mut [T],
) {
    let [m, k, _, n, _, _] = *dims;
    let conj_flag = |flag| if flag { Conj::Yes } else { Conj::No };
    matmul_with_conj(
        MatMut::from_column_major_slice_mut(d, m, n),
        Accum::Replace,
        MatRef::from_column_major_slice(a, m, k),
        conj_flag(conj.0),
        MatRef::from_column_major_slice(b, k, n),
        conj_flag(conj.1),
        alpha,
        Par::Seq,
    );
}

fn run_direct_small<T: L1Scalar, const N: usize>(
    conj: (bool, bool),
    alpha: T,
    a: &[T],
    b: &[T],
    d: &mut [T],
) {
    let nn = N * N;
    let a = &a[..nn];
    let b = &b[..nn];
    let d = &mut d[..nn];
    let load = |src: &[T], do_conj: bool| {
        let mut mat = [[<T as Element>::zero(); N]; N];
        for j in 0..N {
            for i in 0..N {
                let x = src[i + j * N];
                mat[j][i] = if do_conj { x.conj_val() } else { x };
            }
        }
        mat
    };
    let am = load(a, conj.0);
    let bm = load(b, conj.1);
    let scale = alpha != T::one_val();
    for j in 0..N {
        for i in 0..N {
            let mut s = am[0][i] * bm[j][0];
            for k in 1..N {
                s = s + am[k][i] * bm[j][k];
            }
            if scale {
                s = alpha * s;
            }
            d[i + j * N] = s;
        }
    }
}

fn run_direct_small_dispatch<T: L1Scalar>(
    n: usize,
    conj: (bool, bool),
    alpha: T,
    a: &[T],
    b: &[T],
    d: &mut [T],
) {
    match n {
        2 => run_direct_small::<T, 2>(conj, alpha, a, b, d),
        3 => run_direct_small::<T, 3>(conj, alpha, a, b, d),
        4 => run_direct_small::<T, 4>(conj, alpha, a, b, d),
        5 => run_direct_small::<T, 5>(conj, alpha, a, b, d),
        _ => unreachable!("classify_direct admits only fixed-size kernels in 2..=5"),
    }
}

// --- Harness ---

trait BenchScalar: L1Scalar + faer::traits::ComplexField {
    const NAME: &'static str;
    fn make(len: usize, seed: u64) -> Vec<Self>;
    fn bitwise_eq(a: &[Self], b: &[Self]) -> bool;
    fn max_abs_diff(a: &[Self], b: &[Self]) -> f64;
}

impl BenchScalar for f64 {
    const NAME: &'static str = "f64";
    fn make(len: usize, seed: u64) -> Vec<Self> {
        (0..len)
            .map(|i| {
                (i as u64)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(seed)
                    .wrapping_shr(40) as f64
                    / (1u64 << 24) as f64
                    - 0.5
            })
            .collect()
    }
    fn bitwise_eq(a: &[Self], b: &[Self]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }
    fn max_abs_diff(a: &[Self], b: &[Self]) -> f64 {
        a.iter()
            .zip(b)
            .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
    }
}

impl BenchScalar for Complex64 {
    const NAME: &'static str = "c64";
    fn make(len: usize, seed: u64) -> Vec<Self> {
        f64::make(2 * len, seed)
            .chunks_exact(2)
            .map(|c| Complex64::new(c[0], c[1]))
            .collect()
    }
    fn bitwise_eq(a: &[Self], b: &[Self]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits())
    }
    fn max_abs_diff(a: &[Self], b: &[Self]) -> f64 {
        a.iter()
            .zip(b)
            .fold(0.0f64, |m, (x, y)| m.max((x - y).norm()))
    }
}

fn problem(dtype: DType, n: usize) -> Problem {
    let l = |d: &[usize]| OperandSpec::new(LayoutSpec::new(d, &[1, d[0] as isize], 0).unwrap());
    Problem::from_dot_general(
        dtype,
        l(&[n, n]),
        l(&[n, n]),
        l(&[n, n]),
        &DotGeneral::new(&[1], &[0], &[], &[]),
    )
    .unwrap()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn prime(ms: u64, body: &mut impl FnMut()) {
    let start = Instant::now();
    let dur = Duration::from_millis(ms);
    while start.elapsed() < dur {
        for _ in 0..64 {
            body();
        }
    }
}

fn time_window(iters: usize, body: &mut impl FnMut()) -> f64 {
    let start = Instant::now();
    for _ in 0..iters {
        body();
    }
    start.elapsed().as_nanos() as f64 / iters as f64
}

fn allocs_per_call(body: &mut impl FnMut()) -> f64 {
    let before = ALLOCS.load(Relaxed);
    for _ in 0..4096 {
        body();
    }
    (ALLOCS.load(Relaxed) - before) as f64 / 4096.0
}

struct Row {
    dtype: &'static str,
    n: usize,
    kind: String,
    a_ns: f64,
    b_ns: f64,
    ratio_med: f64,
    ratio_min: f64,
    plan_ns: f64,
    a_allocs: f64,
    b_allocs: f64,
}

struct Cell<T: Scalar> {
    plan: Plan<T>,
    dims: [usize; 6],
    a: Vec<T>,
    b: Vec<T>,
    direct: DirectReplay,
}

impl<T: BenchScalar> Cell<T> {
    fn new(n: usize) -> Self {
        let plan = Plan::<T>::new(&problem(T::STORAGE, n), &PlanConfig::default()).unwrap();
        assert_eq!(
            plan.report().algorithm,
            Algorithm::Faer,
            "N={n} must select faer"
        );
        let dims = [n, n, n, n, n, n];
        let serial = Exec::serial();
        let direct = classify_direct(&plan, &serial, 1, false, &dims, &config());
        assert_ne!(
            direct,
            DirectReplay::None,
            "N={n} must be a direct route on 1T"
        );
        assert!(
            plan.serial_one_item(&serial).is_some(),
            "N={n} must have a serial_one_item handle on 1T"
        );
        Self {
            plan,
            dims,
            a: T::make(n * n, 7),
            b: T::make(n * n, 19),
            direct,
        }
    }

    fn kind(&self) -> String {
        match self.plan.report().small_gemm {
            SmallGemm::Kernel { n: k } => format!("small-{k}"),
            SmallGemm::General => "general".to_string(),
            SmallGemm::NotApplicable => "na".to_string(),
            _ => "other".to_string(),
        }
    }

    fn run_copy(&self, alpha: T, d: &mut [T]) {
        let conj = black_box((false, false));
        match self.direct {
            DirectReplay::Faer => run_direct_faer(&self.dims, conj, alpha, &self.a, &self.b, d),
            DirectReplay::SmallKernel(kn) => {
                run_direct_small_dispatch(kn, conj, alpha, &self.a, &self.b, d)
            }
            DirectReplay::None => unreachable!(),
        }
    }

    fn run_new(&self, entry: tcontract::SerialOneItem<T>, alpha: T, d: &mut [T]) {
        black_box(entry.execute_into(alpha, &self.a, &self.b, d));
    }

    fn run_plan(&self, plan_exec: &mut Exec<'_>, alpha: T, d: &mut [T]) {
        let n = self.dims[0] as isize;
        self.plan
            .execute_into(
                plan_exec,
                alpha,
                &StridedView::new(
                    &self.a,
                    &[self.dims[0], self.dims[1]],
                    &[1, self.dims[0] as isize],
                    0,
                )
                .unwrap(),
                &StridedView::new(&self.b, &[self.dims[2], self.dims[3]], &[1, n], 0).unwrap(),
                &mut StridedViewMut::new(d, &[self.dims[4], self.dims[5]], &[1, n], 0).unwrap(),
            )
            .unwrap();
    }
}

/// Correctness preflight over the complete grid: known values first, then
/// bitwise equality of both arms with `plan.execute_into` on `Exec::serial()`
/// for `alpha = 1` and a non-unit `alpha`, returning the largest absolute
/// difference between `copy` and `tcontract` (zero when bitwise equal).
fn verify_all() -> f64 {
    let known_a = [1.0f64, 3.0, 2.0, 4.0];
    let known_b = [5.0f64, 7.0, 6.0, 8.0];
    let mut known_d = [0.0f64; 4];
    let known_plan = Plan::<f64>::new(&problem(DType::F64, 2), &PlanConfig::default()).unwrap();
    let entry = known_plan.serial_one_item(&Exec::serial()).unwrap();
    assert!(entry.execute_into(2.0, &known_a, &known_b, &mut known_d));
    // Column-major A*B*2 for A=[[1,2],[3,4]], B=[[5,6],[7,8]] is [38, 86, 44, 100].
    assert_eq!(known_d, [38.0, 86.0, 44.0, 100.0], "known 2x2 value");

    let mut max_diff = 0.0f64;
    for n in 2usize..=16 {
        let fc = Cell::<f64>::new(n);
        let fe = fc.plan.serial_one_item(&Exec::serial()).unwrap();
        let cc = Cell::<Complex64>::new(n);
        let ce = cc.plan.serial_one_item(&Exec::serial()).unwrap();
        for alpha in [1.0, 0.75] {
            let mut d_copy = vec![0.0f64; n * n];
            let mut d_new = vec![0.0f64; n * n];
            let mut d_plan = vec![0.0f64; n * n];
            fc.run_copy(alpha, &mut d_copy);
            fc.run_new(fe, alpha, &mut d_new);
            fc.run_plan(&mut Exec::serial(), alpha, &mut d_plan);
            assert!(
                f64::bitwise_eq(&d_new, &d_plan),
                "f64 n={n} alpha={alpha} new vs plan"
            );
            assert!(
                f64::bitwise_eq(&d_copy, &d_plan),
                "f64 n={n} alpha={alpha} copy vs plan"
            );
            max_diff = max_diff.max(f64::max_abs_diff(&d_new, &d_copy));

            let ca = Complex64::new(alpha, 0.0);
            let mut cd_copy = vec![Complex64::new(0.0, 0.0); n * n];
            let mut cd_new = vec![Complex64::new(0.0, 0.0); n * n];
            let mut cd_plan = vec![Complex64::new(0.0, 0.0); n * n];
            cc.run_copy(ca, &mut cd_copy);
            cc.run_new(ce, ca, &mut cd_new);
            cc.run_plan(&mut Exec::serial(), ca, &mut cd_plan);
            assert!(
                Complex64::bitwise_eq(&cd_new, &cd_plan),
                "c64 n={n} alpha={alpha} new vs plan"
            );
            assert!(
                Complex64::bitwise_eq(&cd_copy, &cd_plan),
                "c64 n={n} alpha={alpha} copy vs plan"
            );
            max_diff = max_diff.max(Complex64::max_abs_diff(&cd_new, &cd_copy));
        }
    }
    max_diff
}

fn measure_cell<T: BenchScalar>(
    cell: &Cell<T>,
    prime_ms: u64,
    reps: usize,
    aa: bool,
    plan_exec: &mut Exec<'_>,
) -> (Row, f64) {
    let entry = cell.plan.serial_one_item(&Exec::serial()).unwrap();
    let mut d_a = vec![<T as Element>::zero(); cell.dims[0] * cell.dims[4]];
    let mut d_b = vec![<T as Element>::zero(); cell.dims[0] * cell.dims[4]];
    let alpha = <T as Element>::one();

    cell.run_copy(alpha, &mut d_a);
    if aa {
        cell.run_copy(alpha, &mut d_b);
    } else {
        cell.run_new(entry, alpha, &mut d_b);
    }
    let diff = T::max_abs_diff(&d_a, &d_b);
    assert!(
        T::bitwise_eq(&d_a, &d_b),
        "{} n={}: arm output mismatch",
        T::NAME,
        cell.dims[0]
    );
    let max_diff = diff;

    // Both timed arms write the SAME destination slice and run through one
    // shared loop / closure body, so address and code alignment are identical.
    let d_shared = &mut d_a;
    let run_arm = |arm: usize| {
        if arm == 1 && !aa {
            cell.run_new(entry, black_box(alpha), d_shared);
        } else {
            cell.run_copy(black_box(alpha), d_shared);
        }
    };

    for arm in [0usize, 1] {
        prime(prime_ms, &mut || run_arm(arm));
    }
    let est_ns = time_window(5_000, &mut || run_arm(0)).max(1.0);
    // Target ~20 ms per timed sample window.
    let iters = (20_000_000.0 / est_ns).clamp(20_000.0, 50_000_000.0) as usize;

    let mut samples = [Vec::with_capacity(reps), Vec::with_capacity(reps)];
    for r in 0..reps {
        for arm in if r % 2 == 0 { [0usize, 1] } else { [1usize, 0] } {
            samples[arm].push(time_window(iters, &mut || run_arm(arm)));
        }
    }
    let plan_samples: Vec<f64> = (0..reps)
        .map(|_| time_window(iters / 4, &mut || cell.run_plan(plan_exec, alpha, d_shared)))
        .collect();
    let a_min = samples[0].iter().cloned().fold(f64::INFINITY, f64::min);
    let b_min = samples[1].iter().cloned().fold(f64::INFINITY, f64::min);
    let a_med = median(samples[0].clone());
    let b_med = median(samples[1].clone());
    let a_allocs = allocs_per_call(&mut || run_arm(0));
    let b_allocs = allocs_per_call(&mut || run_arm(1));
    (
        Row {
            dtype: T::NAME,
            n: cell.dims[0],
            kind: cell.kind(),
            a_ns: a_med,
            b_ns: b_med,
            ratio_med: b_med / a_med,
            ratio_min: b_min / a_min,
            plan_ns: median(plan_samples),
            a_allocs,
            b_allocs,
        },
        diff,
    )
}

fn arg_val(flag: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}
fn arg_num<T: std::str::FromStr>(flag: &str, default: T) -> T {
    arg_val(flag)
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn main() {
    for var in [
        "RAYON_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ] {
        if let Ok(v) = std::env::var(var) {
            assert_eq!(v, "1", "{var}={v} conflicts with single-thread measurement");
        }
    }
    let aa = std::env::args().any(|a| a == "--aa");
    let gate = std::env::args().any(|a| a == "--gate");
    let prime_ms: u64 = arg_num("--prime-ms", 1500);
    let reps: usize = arg_num("--reps", 9);
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1))
                .map(|s| s.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".into());
    let affinity = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("Cpus_allowed_list:"))
                .map(|l| l["Cpus_allowed_list:".len()..].trim().to_string())
        })
        .unwrap_or_else(|| "unknown".into());
    println!(
        "# mode={} cpu={cpu:?} cpus_allowed={affinity} threads=1 (Exec::serial, Par::Seq) prime_ms={prime_ms} reps={reps} window_target_ms=20 alpha=1.0",
        if aa { "aa" } else { "pair" }
    );

    let max_verify_diff = verify_all();
    println!("# verify ok: known 2x2 exact; all N=2..=16 f64/c64 alpha in {{1.0,0.75}} bitwise equal to plan.execute_into; max_abs_diff(copy,new)={max_verify_diff:.3e}");

    let mut plan_exec = Exec::serial();
    let mut rows = Vec::new();
    for n in 2usize..=16 {
        rows.push(measure_cell(&Cell::<f64>::new(n), prime_ms, reps, aa, &mut plan_exec).0);
        rows.push(
            measure_cell(
                &Cell::<Complex64>::new(n),
                prime_ms,
                reps,
                aa,
                &mut plan_exec,
            )
            .0,
        );
    }

    println!("dtype,n,kind,copy_ns,tcontract_ns,ratio_med,ratio_min,plan_slices_ns,copy_allocs,tcontract_allocs");
    let mut fails = 0usize;
    let mut max_ratio = 0.0f64;
    let mut max_min_ratio = 0.0f64;
    let mut ratios: Vec<f64> = Vec::new();
    for r in &rows {
        let ok = r.ratio_med <= 1.03 && r.b_allocs == 0.0;
        if gate && !aa && !ok {
            fails += 1;
        }
        max_ratio = max_ratio.max(r.ratio_med);
        max_min_ratio = max_min_ratio.max(r.ratio_min);
        ratios.push(r.ratio_med);
        println!(
            "{},{},{},{:.2},{:.2},{:.4},{:.4},{:.2},{:.4},{:.4}",
            r.dtype,
            r.n,
            r.kind,
            r.a_ns,
            r.b_ns,
            r.ratio_med,
            r.ratio_min,
            r.plan_ns,
            r.a_allocs,
            r.b_allocs
        );
    }
    let geomean = (ratios.iter().map(|r| r.ln()).sum::<f64>() / ratios.len() as f64).exp();
    println!(
        "# summary cases={} max_ratio_med={max_ratio:.4} max_ratio_min={max_min_ratio:.4} geomean_ratio_med={geomean:.4} gate_fails={fails} (gate {gate})",
        rows.len()
    );
    if gate && !aa && fails > 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        std::process::exit(1);
    }
}
