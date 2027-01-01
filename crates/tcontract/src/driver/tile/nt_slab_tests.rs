//! The non-temporal slab write-back: the copy itself, and the staged branch of
//! [`compute_block`] against the same call without it.
//!
//! What is bitwise and what is not:
//!
//! * **Slab on against slab off, same kernel, blocking and grid: bitwise.** The slab
//!   changes where a finished tile is emitted, not its arithmetic.
//! * **Packed against faer: a rounding bound only.** The two engines associate the
//!   sums differently, so they may differ in the last bits.
//! * **A Direct family is a case of its own.** With the slab off its kernel writes `D`
//!   itself and applies `alpha` inside the kernel; with the slab on the kernel computes
//!   the plain product into the scratch tile and the emitter applies `alpha`. That is
//!   another code path, not another store instruction. It is bitwise equal for the
//!   registered reference kernels, which scale the finished sum exactly as the emitter
//!   does; a Direct kernel that folds `alpha` into its multiply-adds would not be.
//!
//! The slab needs AVX-512F. Without it the branch must not run: the same tests then
//! assert that no slab was staged, and the on/off comparison is trivially equal.

use super::*;
use crate::api::{CSpec, Labels, LayoutSpec, Op, OperandSpec, Problem, Scalar};
use crate::driver::execute_packed;
use crate::{
    Algorithm, ExecutionRoute, FaerLimit, OutputContract, PackedRoute, Partition, Plan, PlanConfig,
    Reason,
};
use strided_view::{StridedView, StridedViewMut};
use tcontract_exec::{Exec, Pool};
use tcontract_kernel::KernelChoice;

/// Whether this host must take the slab. Asked of the CPU, not of
/// `nt_slab_simd_supported`, so that a broken production check fails the test.
fn host_has_avx512f() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `D[m, n] = op_D(alpha * op_A(A[m, k]) * B[k, n])`, all column-major and compact, with
/// an output of at least `NT_SLAB_MIN_BYTES`.
struct Case<T> {
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: Vec<T>,
    b: Vec<T>,
    problem: Problem,
}

impl<T: Scalar<Re = f64>> Case<T> {
    fn new(m: usize, n: usize, k: usize, alpha: T, op: Op) -> Self {
        assert!((m * n * size_of::<T>()) as u64 >= NT_SLAB_MIN_BYTES);
        let value = |i: usize, p: [usize; 6], r0: f64, i0: f64| {
            T::from_parts(
                ((i * p[0] + p[1]) % p[2]) as f64 * 0.1 - r0,
                ((i * p[3] + p[4]) % p[5]) as f64 * 0.1 - i0,
            )
        };
        let spec = |rows: usize, cols: usize| {
            OperandSpec::new(LayoutSpec::new(&[rows, cols], &[1, rows as isize], 0).unwrap())
        };
        Self {
            m,
            n,
            k,
            alpha,
            a: (0..m * k)
                .map(|i| value(i, [7, 1, 19, 5, 3, 17], 0.9, 0.8))
                .collect(),
            b: (0..k * n)
                .map(|i| value(i, [11, 2, 23, 3, 7, 13], 1.0, 0.6))
                .collect(),
            problem: Problem::from_labels(
                T::STORAGE,
                spec(m, k).with_op(op),
                spec(k, n),
                CSpec::Absent,
                spec(m, n).with_op(op),
                &Labels::new(&[0, 2], &[2, 1], &[0, 1]),
            )
            .unwrap(),
        }
    }

    /// Run `f` on a zeroed output; the output, and the bytes of it written through slabs.
    fn traced(&self, f: impl FnOnce(&mut [T])) -> (Vec<T>, usize) {
        let mut d = vec![T::zero(); self.m * self.n];
        let slabs = nt_slab_trace::record(|| f(&mut d));
        let own = d.as_ptr_range();
        let own = own.start as usize..own.end as usize;
        let mut slabs: Vec<_> = slabs.into_iter().filter(|s| own.contains(&s.0)).collect();
        slabs.sort_unstable();
        assert!(
            slabs.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0),
            "two slabs wrote the same elements"
        );
        (d, slabs.iter().map(|s| s.1).sum())
    }

    /// Execute through the public plan.
    fn run_plan(&self, plan: &Plan<T>, exec: &mut Exec<'_>) -> (Vec<T>, usize) {
        let (m, n, k) = (self.m, self.n, self.k);
        let a = StridedView::new(&self.a, &[m, k], &[1, m as isize], 0).unwrap();
        let b = StridedView::new(&self.b, &[k, n], &[1, k as isize], 0).unwrap();
        self.traced(|d| {
            let mut d = StridedViewMut::new(d, &[m, n], &[1, m as isize], 0).unwrap();
            plan.execute_into(exec, self.alpha, &a, &b, &mut d).unwrap();
        })
    }

    /// Execute the packed driver twice on one plan and one resolved family, with the slab
    /// allowed and with it refused, and check what each run staged and that the results
    /// are bitwise equal. `explicit_packed` is the only difference between the runs, and
    /// past the GEMV and `k == 1` paths, which this shape does not take, the slab's
    /// eligibility is its only reader.
    fn check_slab_on_off(&self, label: &str, cfg: &PlanConfig, exec: &mut Exec<'_>) {
        assert!(self.m > 1 && self.n > 1 && self.k > 1);
        let mut plan = PackedPlan::from_problem(&self.problem, cfg).unwrap();
        let rg = T::resolve_packed(&plan, cfg).unwrap();
        let mut run = |slab: bool| {
            plan.explicit_packed = !slab;
            self.traced(|d| {
                // SAFETY: `a`, `b` and `d` are the whole compact buffers of the problem's
                // layouts, `d` is exclusive, `C` is not read at `beta == 0`, and `rg` was
                // resolved for this plan.
                unsafe {
                    execute_packed::<T>(
                        &plan,
                        &rg,
                        exec,
                        None,
                        self.alpha,
                        self.a.as_ptr(),
                        self.b.as_ptr(),
                        T::zero(),
                        core::ptr::null(),
                        d.as_mut_ptr(),
                    )
                }
                .unwrap();
            })
        };
        let (on, staged_on) = run(true);
        let (off, staged_off) = run(false);
        assert_eq!(staged_off, 0, "{label}: the reference must not stage slabs");
        assert_eq!(staged_on, self.slab_bytes(rg.nr), "{label}: slab coverage");
        assert_bitwise(label, &on, &off);
    }

    /// The bytes of `D` a call that takes the slab writes through it: every full `NR`
    /// column block, or nothing on a host without AVX-512F.
    fn slab_bytes(&self, nr: usize) -> usize {
        match host_has_avx512f() {
            true => self.n / nr * nr * self.m * size_of::<T>(),
            false => 0,
        }
    }
}

/// `t2.occupied` after the orientation swap: an output of 34.56 MB, conjugated `A` and `D`.
fn occupied() -> Case<Complex<f64>> {
    Case::new(54, 40002, 4, Complex::new(-1.1, 0.35), Op::Conjugate)
}

/// Equal bits, signs of zero included. Reports the first difference rather than both
/// multi-megabyte outputs.
fn assert_bitwise<T: Element<Real = f64>>(label: &str, got: &[T], want: &[T]) {
    assert_eq!(got.len(), want.len());
    let bits = |x: &T| (x.re().to_bits(), x.im().to_bits());
    if let Some(i) = (0..got.len()).find(|&i| bits(&got[i]) != bits(&want[i])) {
        panic!(
            "{label}: element {i} differs: {:?} vs {:?}",
            (got[i].re(), got[i].im()),
            (want[i].re(), want[i].im())
        );
    }
}

fn with_four_threads(f: impl FnOnce(&mut Exec<'_>)) {
    let tp = threadteam::Pool::builder().threads(4).build().unwrap();
    let pool = Pool::borrow(&tp);
    f(&mut Exec::new(&pool, 4).unwrap());
}

#[test]
fn stream_copy_nt_matches_exact_across_alignments() {
    let src_c: Vec<Complex<f64>> = (0..328)
        .map(|i| Complex::new(i as f64 * 0.25 - 10.0, -(i as f64) * 0.125 + 5.0))
        .collect();
    for off in 0..4usize {
        let mut dst = vec![Complex::new(-1.0, -1.0); 328];
        let len = 324;
        unsafe {
            let did = stream_copy_nt(src_c.as_ptr().add(off), dst.as_mut_ptr().add(off), len);
            #[cfg(target_arch = "x86_64")]
            if did {
                core::arch::x86_64::_mm_sfence();
            }
            let _ = did;
        }
        assert_eq!(&dst[off..off + len], &src_c[off..off + len]);
    }
    let src_f: Vec<f64> = (0..332).map(|i| i as f64 * 0.5 - 20.0).collect();
    for off in 0..8usize {
        let mut dst = vec![-1.0f64; 332];
        let len = 324;
        unsafe {
            let did = stream_copy_nt(src_f.as_ptr().add(off), dst.as_mut_ptr().add(off), len);
            #[cfg(target_arch = "x86_64")]
            if did {
                core::arch::x86_64::_mm_sfence();
            }
            let _ = did;
        }
        assert_eq!(&dst[off..off + len], &src_f[off..off + len]);
    }
}

/// Through the public plan: a caller-set faer limit sends the fusable problem to the
/// packed driver without making it an explicit packed request, so the slab stays allowed;
/// `PlanConfig::packed()` is explicit and refuses it. Both resolve to the same kernel,
/// blocking and grid, which the test asserts before it asks for equal bits.
#[test]
fn nt_slab_large_shallow_k_c64_bitwise_matches_packed_1t_and_4t() {
    let case = occupied();
    let limited = PlanConfig {
        faer_limit: FaerLimit {
            c64: Some(1),
            ..FaerLimit::NONE
        },
        ..PlanConfig::default()
    };
    let p_slab = Plan::<Complex<f64>>::new(&case.problem, &limited).unwrap();
    let p_ref = Plan::<Complex<f64>>::new(&case.problem, &PlanConfig::packed()).unwrap();
    assert_eq!(p_slab.report().algorithm, Algorithm::Packed);
    assert!(matches!(
        p_slab.report().reason,
        Reason::AboveFaerLimit { .. }
    ));
    assert_eq!(p_slab.report().packed, p_ref.report().packed);
    let nr = p_ref.report().packed.as_ref().unwrap().nr;

    let (d_ref, staged) = case.run_plan(&p_ref, &mut Exec::serial());
    assert_eq!(staged, 0, "an explicit packed plan must not stage slabs");
    let (d_1t, staged) = case.run_plan(&p_slab, &mut Exec::serial());
    assert_eq!(staged, case.slab_bytes(nr), "1T slab coverage");
    assert_bitwise("slab 1T vs packed 1T", &d_1t, &d_ref);

    with_four_threads(|exec| {
        let route = |p: &Plan<Complex<f64>>, exec: &Exec<'_>| {
            p.execution_route(exec, case.alpha, OutputContract::Initialized)
                .unwrap()
        };
        let r = route(&p_slab, exec);
        assert_eq!(r, route(&p_ref, exec));
        let (d_4t, staged) = case.run_plan(&p_slab, exec);
        // The planner picks the 4T grid from the host's kernel and costs, and a grid that
        // splits the rows leaves no cell a whole column to stage. The pinned-grid test
        // below covers the slab at 4T on every AVX-512F host.
        let want = match r {
            ExecutionRoute::Packed {
                kind: PackedRoute::Spmd,
                ..
            } => 0,
            _ => case.slab_bytes(nr),
        };
        assert_eq!(staged, want, "4T slab coverage on {r:?}");
        assert_bitwise("slab 4T vs packed 1T", &d_4t, &d_ref);
    });
}

/// One resolved kernel and a pinned grid of whole columns, slab on against slab off, at
/// 1T and at 4T.
#[test]
fn nt_slab_on_off_is_bitwise_identical_on_one_kernel_and_grid() {
    let case = occupied();
    let pinned = |pn: usize| PlanConfig {
        partition: Some(Partition::StaticGrid {
            pin: Some((1, pn)),
            align_c_lines: false,
        }),
        ..PlanConfig::default()
    };
    case.check_slab_on_off("c64 1x1", &pinned(1), &mut Exec::serial());
    with_four_threads(|exec| case.check_slab_on_off("c64 1x4", &pinned(4), exec));
}

/// The registered Direct families, which the slab takes off their in-place write (see the
/// module documentation). `alpha != 1`, so the scaling does move to the emitter.
#[test]
fn nt_slab_on_off_is_bitwise_identical_for_reference_direct_kernels() {
    let case = Case::<f64>::new(64, 65536, 4, -1.1, Op::Identity);
    for id in ["ref.f64.direct.4x4", "ref.f64.direct-b.4x4"] {
        let cfg = PlanConfig {
            kernel: KernelChoice::Id(id.into()),
            ..PlanConfig::default()
        };
        case.check_slab_on_off(id, &cfg, &mut Exec::serial());
    }
}

/// The default plan sends this fusable problem to faer, so it agrees with the packed
/// driver to rounding and not to the bit.
#[test]
fn default_faer_plan_matches_packed_within_rounding_1t_and_4t() {
    let case = occupied();
    let p_faer = Plan::<Complex<f64>>::new(&case.problem, &PlanConfig::default()).unwrap();
    assert_eq!(p_faer.report().algorithm, Algorithm::Faer);
    let p_ref = Plan::<Complex<f64>>::new(&case.problem, &PlanConfig::packed()).unwrap();
    let (d_ref, _) = case.run_plan(&p_ref, &mut Exec::serial());

    // A priori: each engine rounds at most `k + 5` times on the way to an element (the
    // complex products, the sum over `k` and the scaling by `alpha`), each time by at most
    // `EPSILON / 2` of `|alpha| * sum_k |a| |b|`, with `|z| = |re| + |im|`; two engines.
    let norm1 = |z: &Complex<f64>| z.re.abs() + z.im.abs();
    let max1 = |v: &[Complex<f64>]| v.iter().map(norm1).fold(0.0, f64::max);
    let k = case.k as f64;
    let bound = (k + 5.0) * f64::EPSILON * norm1(&case.alpha) * k * max1(&case.a) * max1(&case.b);
    let check = |label: &str, got: &[Complex<f64>]| {
        assert_eq!(got.len(), d_ref.len(), "{label}: length");
        // Element by element: a NaN error fails `<=`, where a fold by `f64::max` drops it.
        for (i, (x, y)) in got.iter().zip(&d_ref).enumerate() {
            let err = norm1(&(x - y));
            assert!(
                err <= bound,
                "{label}: element {i}: {x} vs {y}, abs error {err:e} not within {bound:e}"
            );
        }
    };
    check("faer 1T", &case.run_plan(&p_faer, &mut Exec::serial()).0);
    with_four_threads(|exec| check("faer 4T", &case.run_plan(&p_faer, exec).0));
}
