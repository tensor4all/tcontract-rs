//! [`Plan::serial_one_item`] and [`SerialOneItem`]: one-item serial execution
//! of a compact column-major faer plan without building views or acquiring an
//! `Exec` token per call (tensor4all/tcontract-rs#297).

use core::mem::MaybeUninit;
use tcontract_exec::Exec;

use super::{Plan, SmallGemm, Strategy};
use crate::api::scalar::sealed::Sealed;
use crate::api::Scalar;
use crate::strategy::small_gemm;

type SmallSerialKernel<T> = fn(&[T], &[T], &mut [MaybeUninit<T>], T);

/// A prepared one-item serial GEMM step for a compact column-major plan.
///
/// Build with [`Plan::serial_one_item`] on the caller's [`Exec`] (once per
/// cached plan, and again when the executor or its batch policy changes). The
/// value is small and `Copy`; [`Self::execute_into`] runs it on plain slices
/// with no pool entry and no runtime SIMD dispatch of its own. The fixed-size
/// kernel path allocates nothing; the general faer path allocates nothing on
/// warm calls on x86_64 AVX2/AVX-512 native kernels (see the `strategy::faer`
/// allocation contract) and keeps faer/`gemm-common`'s packing allocation
/// residual on other targets.
///
/// # Examples
///
/// ```
/// use tcontract::api::{CSpec, DType, Labels, LayoutSpec, OperandSpec, Problem};
/// use tcontract::{Plan, PlanConfig};
/// use tcontract_exec::Exec;
/// let l = |d: &[usize]| OperandSpec::new(LayoutSpec::new(d, &[1, d[0] as isize], 0).unwrap());
/// let p = Problem::from_labels(
///     DType::F64, l(&[2, 2]), l(&[2, 2]), CSpec::Absent, l(&[2, 2]),
///     &Labels::new(&[0, 2], &[2, 1], &[0, 1]),
/// ).unwrap();
/// let plan = Plan::<f64>::new(&p, &PlanConfig::default()).unwrap();
/// let entry = plan.serial_one_item(&Exec::serial()).unwrap();
/// assert!(entry.execute_into(1.0, &[1.0, 2.0, 3.0, 4.0], &[1.0, 0.0, 0.0, 1.0], &mut [0.0; 4]));
/// ```
pub struct SerialOneItem<T: Scalar> {
    small: Option<SmallSerialKernel<T>>,
    m: usize,
    n: usize,
    k: usize,
    ms: isize,
    ks: isize,
    na: usize,
    nb: usize,
    nd: usize,
    conj_a: bool,
    conj_b: bool,
}

impl<T: Scalar> core::fmt::Debug for SerialOneItem<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SerialOneItem")
            .field(
                "kind",
                &if self.small.is_some() {
                    "small-kernel"
                } else {
                    "faer"
                },
            )
            .field("m", &self.m)
            .field("n", &self.n)
            .field("k", &self.k)
            .field("conj_a", &self.conj_a)
            .field("conj_b", &self.conj_b)
            .finish()
    }
}

impl<T: Scalar> Clone for SerialOneItem<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: Scalar> Copy for SerialOneItem<T> {}

#[inline(never)]
fn small_kernel<T: Scalar, const N: usize, const CA: bool, const CB: bool>(
    a: &[T],
    b: &[T],
    d: &mut [MaybeUninit<T>],
    alpha: T,
) {
    // SAFETY: `execute_into` and `execute_into_uninit` checked slice lengths
    // >= N*N for all three; `d` is an exclusive slice borrow disjoint from
    // `a` and `b`, and is only written because `accumulate` is false.
    unsafe { small_gemm::matmul_compact::<T, N>(false, d, a, CA, b, CB, alpha) };
}

/// Reinterpret an initialized mutable slice as `MaybeUninit` for a
/// full-overwrite call: `MaybeUninit<T>` has `T`'s layout and the callee
/// writes every element without reading the old value.
///
/// # Safety
///
/// The caller must ensure that every element of the returned slice is
/// overwritten with an initialized `T` before the borrow ends (never left
/// uninitialized), and that nothing reads the old contents as uninitialized.
/// Otherwise the original slice would contain uninitialized bytes where `T`
/// values are assumed.
#[inline]
unsafe fn as_uninit_mut<T: Copy>(d: &mut [T]) -> &mut [MaybeUninit<T>] {
    // SAFETY: `MaybeUninit<T>` has the same size and alignment as `T`; the
    // exclusive borrow keeps aliasing rules, and the caller overwrites all.
    unsafe { core::slice::from_raw_parts_mut(d.as_mut_ptr().cast(), d.len()) }
}

impl<T: Scalar> Plan<T> {
    /// Classify this plan as a one-item serial GEMM on compact column-major
    /// operands for `exec`, or return `None` when it is of another kind.
    ///
    /// `Some` is returned only when all of the following hold:
    ///
    /// * the plan runs the faer strategy (not packed, elementwise, inner
    ///   product or rank-k) and fuses to exactly one batch item, without
    ///   output conjugation (`op_D` is identity);
    /// * A, B and D are rank-2 compact column-major at offset zero (`[m, k]`
    ///   strides `[1, m]`, `[k, n]` strides `[1, k]`, `[m, n]` strides
    ///   `[1, m]`) with `m, n, k > 0`, and those are the plan's own fused
    ///   strides on axes of extent greater than one (an extent-1 axis only
    ///   indexes element 0);
    /// * on `exec`'s budget and batch policy (narrowed by the same batch
    ///   budget the execution entry applies) the faer plan resolves to one
    ///   lane, and either uses the fixed-size small-GEMM kernel — which
    ///   `strategy::faer` always runs on the calling thread for one item —
    ///   or resolves to item width one without a carried team, so its general
    ///   GEMM is one faer `Par::Seq` call.
    ///
    /// The returned [`SerialOneItem`] computes the `beta == 0` overwrite
    ///
    /// ```text
    /// D = alpha * op_A(A) * op_B(B)
    /// ```
    ///
    /// (no C or previous D value is read, and no output pass runs). `alpha`
    /// goes straight to the kernel: unlike [`Plan::execute_into`], `alpha == 0`
    /// still evaluates the product (`0 * s`, so non-finite A/B can give NaN
    /// where `execute_into` would write exact zeros without reading A/B);
    /// callers relying on that shortcut should pass only nonzero `alpha` or
    /// run the general entry.
    ///
    /// For a fixed-size kernel the operation order is `small_gemm`'s scalar
    /// kernel's: separate multiply and add, never FMA, trailing `alpha * s`
    /// only when `alpha != 1`, matching the plan's single-item execution bit
    /// for bit. For the general faer route it is faer's `matmul_with_conj` with
    /// `Accum::Replace` and `Par::Seq`, also bitwise the plan's single-item
    /// execution on `exec`.
    ///
    /// Returns `None` for a plan of another kind (or one that would run this
    /// item in parallel on `exec`, such as a `SmallGemm::General` plan on a
    /// team under `BatchStrategy::Inner`); nothing is written and the caller
    /// should run the general plan entry. The returned handle stays valid
    /// only while the executor's token, budget and batch policy are unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use tcontract::api::{CSpec, DType, Labels, LayoutSpec, OperandSpec, Problem};
    /// use tcontract::{Plan, PlanConfig, SmallGemm};
    /// use tcontract_exec::Exec;
    ///
    /// let l = |d: &[usize], s: &[isize]| OperandSpec::new(LayoutSpec::new(d, s, 0).unwrap());
    /// let p = Problem::from_labels(
    ///     DType::F64,
    ///     l(&[3, 3], &[1, 3]),
    ///     l(&[3, 3], &[1, 3]),
    ///     CSpec::Absent,
    ///     l(&[3, 3], &[1, 3]),
    ///     &Labels::new(&[0, 2], &[2, 1], &[0, 1]),
    /// )
    /// .unwrap();
    /// let plan = Plan::<f64>::new(&p, &PlanConfig::default()).unwrap();
    /// assert_eq!(plan.report().small_gemm, SmallGemm::Kernel { n: 3 });
    /// let entry = plan.serial_one_item(&Exec::serial()).unwrap();
    /// let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    /// let b = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    /// let mut d = [0.0; 9];
    /// assert!(entry.execute_into(2.0, &a, &b, &mut d));
    /// assert_eq!(d, a.map(|x| 2.0 * x));
    /// ```
    #[must_use]
    pub fn serial_one_item(&self, exec: &Exec<'_>) -> Option<SerialOneItem<T>> {
        let Strategy::Faer(f) = &self.strategy else {
            return None;
        };
        let g = f.one_item_spec();
        if g.items != 1 || g.m == 0 || g.n == 0 || g.k == 0 || g.conj_d {
            return None;
        }
        let (ms, ks) = (isize::try_from(g.m).ok()?, isize::try_from(g.k).ok()?);
        let p = &self.problem;
        let ((ma, ka), (kb, nb), (md, nd)) = (g.as_, g.bs, g.ds);
        // `fuse_axes` skips extent-1 axes and reports stride 1 for them; only
        // index 0 is read along such an axis, so `ms`/`ks` still address it.
        if !p.a().layout().matches(&[g.m, g.k], &[1, ms], 0)
            || !p.b().layout().matches(&[g.k, g.n], &[1, ks], 0)
            || !p.d().layout().matches(&[g.m, g.n], &[1, ms], 0)
            || (g.m > 1 && (ma != 1 || md != 1))
            || (g.k > 1 && (ka != ms || kb != 1))
            || (g.n > 1 && (nb != ks || nd != ms))
        {
            return None;
        }
        let budget = self.batch_budget(exec, exec.budget());
        let decision = f.decision::<T>(exec, budget);
        if decision.lanes != 1 {
            return None;
        }
        macro_rules! pick_small {
            ($n:literal, $ca:ident, $cb:ident) => {
                small_kernel::<T, $n, { $ca }, { $cb }> as SmallSerialKernel<T>
            };
        }
        macro_rules! small_for_conj {
            ($n:literal) => {{
                Some(match (g.conj_a, g.conj_b) {
                    (false, false) => pick_small!($n, false, false),
                    (true, false) => pick_small!($n, true, false),
                    (false, true) => pick_small!($n, false, true),
                    (true, true) => pick_small!($n, true, true),
                })
            }};
        }
        let small = match self.report.small_gemm {
            SmallGemm::Kernel { n: 2 } => small_for_conj!(2),
            SmallGemm::Kernel { n: 3 } => small_for_conj!(3),
            SmallGemm::Kernel { n: 4 } => small_for_conj!(4),
            SmallGemm::Kernel { n: 5 } => small_for_conj!(5),
            SmallGemm::Kernel { .. } | SmallGemm::NotApplicable => return None,
            SmallGemm::General => {
                if exec.token_ref().carries_team() && decision.item_threads != 1 {
                    return None;
                }
                None
            }
        };
        Some(SerialOneItem {
            small,
            m: g.m,
            n: g.n,
            k: g.k,
            ms,
            ks,
            na: g.m.checked_mul(g.k)?,
            nb: g.k.checked_mul(g.n)?,
            nd: g.m.checked_mul(g.n)?,
            conj_a: g.conj_a,
            conj_b: g.conj_b,
        })
    }
}

impl<T: Scalar> SerialOneItem<T> {
    /// Overwrite `d[..m*n]` with `alpha * op_A(A) * op_B(B)` for compact
    /// column-major slices `a` (`m * k`) and `b` (`k * n`), serially on the
    /// calling thread.
    ///
    /// Writes only `d[..m*n]` (any trailing slice elements are left alone).
    /// Returns `false` without writing anything when a slice is shorter than
    /// its operand; the caller should then run the general plan entry.
    /// Enters no thread pool. The fixed-size kernel path allocates nothing;
    /// the general faer path allocates nothing on warm calls on x86_64 AVX2 or
    /// AVX-512 native kernels (as in `strategy::faer`) and otherwise retains
    /// faer/`gemm-common`'s packing allocation residual.
    ///
    /// # Examples
    ///
    /// ```
    /// use tcontract::api::{CSpec, DType, DotGeneral, LayoutSpec, OperandSpec, Problem};
    /// use tcontract::{Plan, PlanConfig};
    /// use tcontract_exec::Exec;
    ///
    /// let l = |d: &[usize], s: &[isize]| OperandSpec::new(LayoutSpec::new(d, s, 0).unwrap());
    /// let p = Problem::from_dot_general(
    ///     DType::F64,
    ///     l(&[6, 6], &[1, 6]),
    ///     l(&[6, 6], &[1, 6]),
    ///     l(&[6, 6], &[1, 6]),
    ///     &DotGeneral::new(&[1], &[0], &[], &[]),
    /// )
    /// .unwrap();
    /// let plan = Plan::<f64>::new(&p, &PlanConfig::default()).unwrap();
    /// assert_eq!(plan.report().small_gemm, tcontract::SmallGemm::General);
    /// let entry = plan.serial_one_item(&Exec::serial()).unwrap();
    /// let a = [1.0; 36];
    /// let b = [1.0; 36];
    /// let mut d = [-1.0; 40];
    /// assert!(entry.execute_into(1.0, &a, &b, &mut d));
    /// assert_eq!(&d[..36], &[6.0; 36]);
    /// assert_eq!(&d[36..], &[-1.0; 4]);
    /// assert!(!entry.execute_into(1.0, &a[..35], &b, &mut d));
    /// assert_eq!(d[0], 6.0);
    /// ```
    #[must_use = "false means nothing was written and the general plan entry should run"]
    #[inline]
    pub fn execute_into(&self, alpha: T, a: &[T], b: &[T], d: &mut [T]) -> bool {
        if a.len() < self.na || b.len() < self.nb || d.len() < self.nd {
            return false;
        }
        if let Some(f) = self.small {
            // SAFETY: `self.small` only names a `small_kernel` that calls
            // `matmul_compact(false, ...)`, which writes an initialized `T`
            // into every element of the output and never reads the old value.
            let out = unsafe { as_uninit_mut(&mut d[..self.nd]) };
            f(&a[..self.na], &b[..self.nb], out, alpha);
            return true;
        }
        // SAFETY: slices above cover every element of the m*n, m*k and k*n
        // matrices; construction checked compact column-major strides
        // `(1, m)`, `(1, k)`, `(1, m)` and `d` is an exclusive borrow, so the
        // caller's slice borrows cannot alias `a` or `b`.
        unsafe {
            <T as Sealed>::matmul(
                false,
                (self.m, self.n, self.k),
                d.as_mut_ptr(),
                (1, self.ms),
                a.as_ptr(),
                (1, self.ms),
                self.conj_a,
                b.as_ptr(),
                (1, self.ks),
                self.conj_b,
                alpha,
                faer::Par::Seq,
            );
        }
        true
    }

    /// Overwrite `d[..m*n]` with `alpha * op_A(A) * op_B(B)` for compact
    /// column-major slices `a` (`m * k`) and `b` (`k * n`), serially on the
    /// calling thread, writing into an uninitialised output slice.
    ///
    /// The output's previous contents are never read: every element of
    /// `d[..m*n]` is initialized before this returns, and any trailing slice
    /// elements are left alone. Length checks and short-slice refusal match
    /// [`execute_into`](Self::execute_into): returns `false` without writing
    /// anything when a slice is shorter than its operand. The result matches
    /// [`Plan::execute_uninit_slices`] bitwise for the same plan and executor;
    /// it can differ in the last bit from `execute_into`, because on x86_64
    /// AVX2/AVX-512 the initialized path takes colmat's nano-GEMM/GEMM for
    /// small sizes (below 16^3) and column-major `n == 1`, while this uninit
    /// path skips those kernels.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::mem::MaybeUninit;
    /// use tcontract::api::{CSpec, DType, Labels, LayoutSpec, OperandSpec, Problem};
    /// use tcontract::{Plan, PlanConfig};
    /// use tcontract_exec::Exec;
    ///
    /// let l = |d: &[usize]| OperandSpec::new(LayoutSpec::new(d, &[1, d[0] as isize], 0).unwrap());
    /// let p = Problem::from_labels(
    ///     DType::F64, l(&[2, 2]), l(&[2, 2]), CSpec::Absent, l(&[2, 2]),
    ///     &Labels::new(&[0, 2], &[2, 1], &[0, 1]),
    /// ).unwrap();
    /// let plan = Plan::<f64>::new(&p, &PlanConfig::default()).unwrap();
    /// let entry = plan.serial_one_item(&Exec::serial()).unwrap();
    /// let mut d = [MaybeUninit::<f64>::uninit(); 4];
    /// assert!(entry.execute_into_uninit(1.0, &[1.0, 2.0, 3.0, 4.0], &[1.0, 0.0, 0.0, 1.0], &mut d));
    /// // SAFETY: `execute_into_uninit` returned true, so `d[..4]` is initialized.
    /// assert_eq!(unsafe { d[0].assume_init() }, 1.0);
    /// ```
    #[must_use = "false means nothing was written and the general plan entry should run"]
    #[inline]
    pub fn execute_into_uninit(
        &self,
        alpha: T,
        a: &[T],
        b: &[T],
        d: &mut [MaybeUninit<T>],
    ) -> bool {
        if a.len() < self.na || b.len() < self.nb || d.len() < self.nd {
            return false;
        }
        if let Some(f) = self.small {
            f(&a[..self.na], &b[..self.nb], &mut d[..self.nd], alpha);
            return true;
        }
        // SAFETY: slices above cover every element of the m*n, m*k and k*n
        // matrices; construction checked compact column-major strides
        // `(1, m)`, `(1, k)`, `(1, m)`, `d` is an exclusive borrow, so the
        // caller's slice borrows cannot alias `a` or `b`, and the callee
        // writes every element of `d[..m*n]` without reading it.
        unsafe {
            <T as Sealed>::matmul_uninit(
                (self.m, self.n, self.k),
                d.as_mut_ptr(),
                (1, self.ms),
                a.as_ptr(),
                (1, self.ms),
                self.conj_a,
                b.as_ptr(),
                (1, self.ks),
                self.conj_b,
                alpha,
                faer::Par::Seq,
            );
        }
        true
    }
}
