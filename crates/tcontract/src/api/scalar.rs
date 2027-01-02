//! The sealed storage-scalar vocabulary.

use core::mem::MaybeUninit;
use faer::linalg::matmul::{matmul_with_conj, matmul_with_conj_uninit};
use faer::{Accum, Conj, MatMut, MatRef, MatUninitMut};
use tcontract_kernel::{Element, ResolvedGemm, SelectError};

use crate::api::DType;

pub(crate) mod sealed {
    use super::*;
    use crate::plan::{PackedPlan, PlanConfig};
    use crate::strategy::elementwise::{CRead, ElementPlan, Expr, Inputs};
    use tcontract_exec::Exec;

    /// The sealed marker, plus the per-dtype hooks that keep the elementwise
    /// strategy, the faer GEMM call and the packed-family resolution
    /// instantiated once, inside this crate, instead of once per consumer of
    /// `Plan<T>` (share-generics is off in release builds, and the elementwise
    /// pass alone monomorphizes dozens of strided-basic kernels).
    pub trait Sealed: Sized + Copy {
        /// The type-level conjugation: `Conj` for a complex type, `Identity`
        /// for a real one (so a real type has a single operand-op instance).
        type Cj: strided_basic::ElementOp<Self>;

        /// Whether this scalar runs only on the portable packed driver
        /// (`false` for the four registered dtypes, `true` for the
        /// feature-gated double-double scalar, issue #220).
        const PACKED_ONLY: bool;

        /// Resolve the packed driver's family, blocking and partition.
        fn resolve_packed(
            plan: &PackedPlan,
            config: &PlanConfig,
        ) -> core::result::Result<ResolvedGemm<<Self as crate::api::Scalar>::Re>, SelectError>
        where
            Self: crate::api::Scalar;

        /// Run an elementwise update; one non-generic instance per dtype.
        /// When the dtype's feature is off in this build, nothing is run and
        /// [`Unsupported::Reason`](crate::api::Unsupported::Reason) naming the
        /// feature is returned before anything is read or written.
        ///
        /// # Safety
        ///
        /// As [`ElementPlan::run`].
        unsafe fn elementwise(
            plan: &ElementPlan,
            exec: &mut Exec<'_>,
            e: Expr<Self>,
            inputs: Inputs<Self>,
            c: CRead<Self>,
            d: *mut Self,
        ) -> crate::api::Result<()>;

        /// `D = alpha * op(A) * op(B)` (`accumulate` adds into `D`, otherwise `D`
        /// is overwritten without being read) on strided matrices.
        ///
        /// # Safety
        ///
        /// The pointers with these strides address valid elements of the stated
        /// extents; `d` is exclusive and does not alias `a` or `b`. Never
        /// called for a scalar with [`Self::PACKED_ONLY`].
        #[allow(clippy::too_many_arguments)]
        unsafe fn matmul(
            accumulate: bool,
            mnk: (usize, usize, usize),
            d: *mut Self,
            d_strides: (isize, isize),
            a: *const Self,
            a_strides: (isize, isize),
            conj_a: bool,
            b: *const Self,
            b_strides: (isize, isize),
            conj_b: bool,
            alpha: Self,
            par: faer::Par<'_>,
        );

        /// `D = alpha * op(A) * op(B)` where `D`'s elements may be uninitialized:
        /// nothing of `D` is read and every element is written before the call
        /// returns.
        ///
        /// # Safety
        ///
        /// As [`Sealed::matmul`] with `accumulate` false, except that `d`'s
        /// elements need not be initialized. Never called for a scalar with
        /// [`Self::PACKED_ONLY`].
        #[allow(clippy::too_many_arguments)] // INVARIANT: the GEMM argument set.
        unsafe fn matmul_uninit(
            mnk: (usize, usize, usize),
            d: *mut Self,
            d_strides: (isize, isize),
            a: *const Self,
            a_strides: (isize, isize),
            conj_a: bool,
            b: *const Self,
            b_strides: (isize, isize),
            conj_b: bool,
            alpha: Self,
            par: faer::Par<'_>,
        );
    }

    macro_rules! impl_sealed {
        ($($t:ty => $cj:ty, $feat:literal;)*) => {$(
            impl Sealed for $t {
                type Cj = $cj;
                const PACKED_ONLY: bool = false;

                fn resolve_packed(
                    plan: &PackedPlan,
                    config: &PlanConfig,
                ) -> core::result::Result<ResolvedGemm<<Self as crate::api::Scalar>::Re>, SelectError>
                {
                    crate::resolve::resolve_registered::<$t>(plan, config)
                }

                #[inline(never)]
                unsafe fn elementwise(
                    plan: &ElementPlan,
                    exec: &mut Exec<'_>,
                    e: Expr<Self>,
                    inputs: Inputs<Self>,
                    c: CRead<Self>,
                    d: *mut Self,
                ) -> crate::api::Result<()> {
                    // The dtype's feature gates the instantiation: a build
                    // without it compiles no elementwise code for `$t`.
                    #[cfg(feature = $feat)]
                    {
                        // SAFETY: the caller's contract.
                        unsafe { plan.run_impl::<$t>(exec, e, inputs, c, d) }
                    }
                    #[cfg(not(feature = $feat))]
                    {
                        // Declined first, before anything is read or written:
                        // that is what `Error::is_unsupported` promises.
                        let _ = (plan, exec, e, inputs, c, d);
                        Err(crate::api::Unsupported::Reason(concat!(
                            "dtype disabled at build time (feature ",
                            $feat,
                            ")"
                        ))
                        .into())
                    }
                }

                #[inline]
                unsafe fn matmul(
                    accumulate: bool,
                    (m, n, k): (usize, usize, usize),
                    d: *mut Self,
                    (drs, dcs): (isize, isize),
                    a: *const Self,
                    (ars, acs): (isize, isize),
                    conj_a: bool,
                    b: *const Self,
                    (brs, bcs): (isize, isize),
                    conj_b: bool,
                    alpha: Self,
                    par: faer::Par<'_>,
                ) {
                    // SAFETY: the caller's contract.
                    let (am, bm, dm) = unsafe {
                        (
                            MatRef::<$t>::from_raw_parts(a, m, k, ars, acs),
                            MatRef::<$t>::from_raw_parts(b, k, n, brs, bcs),
                            MatMut::<$t>::from_raw_parts_mut(d, m, n, drs, dcs),
                        )
                    };
                    let conj = |c: bool| if c { Conj::Yes } else { Conj::No };
                    let accum = if accumulate { Accum::Add } else { Accum::Replace };
                    // Keep the provider body out of the raw-view adapter so
                    // thin LTO can inline the adapter independently (#317).
                    #[inline(never)]
                    #[allow(clippy::too_many_arguments)] // INVARIANT: the provider's GEMM argument set.
                    fn matmul_kernel(
                        dm: MatMut<'_, $t>,
                        accum: Accum,
                        am: MatRef<'_, $t>,
                        conj_a: Conj,
                        bm: MatRef<'_, $t>,
                        conj_b: Conj,
                        alpha: $t,
                        par: faer::Par<'_>,
                    ) {
                        matmul_with_conj(dm, accum, am, conj_a, bm, conj_b, alpha, par);
                    }

                    matmul_kernel(dm, accum, am, conj(conj_a), bm, conj(conj_b), alpha, par);
                }

                unsafe fn matmul_uninit(
                    (m, n, k): (usize, usize, usize),
                    d: *mut Self,
                    (drs, dcs): (isize, isize),
                    a: *const Self,
                    (ars, acs): (isize, isize),
                    conj_a: bool,
                    b: *const Self,
                    (brs, bcs): (isize, isize),
                    conj_b: bool,
                    alpha: Self,
                    par: faer::Par<'_>,
                ) {
                    // SAFETY: the caller's contract; only the destination's element
                    // type changes, to `MaybeUninit`.
                    let (am, bm, dm) = unsafe {
                        (
                            MatRef::<$t>::from_raw_parts(a, m, k, ars, acs),
                            MatRef::<$t>::from_raw_parts(b, k, n, brs, bcs),
                            MatUninitMut::<$t>::from_raw_parts_mut(
                                d as *mut MaybeUninit<$t>,
                                m,
                                n,
                                drs,
                                dcs,
                            ),
                        )
                    };
                    let conj = |c: bool| if c { Conj::Yes } else { Conj::No };
                    matmul_with_conj_uninit(dm, am, conj(conj_a), bm, conj(conj_b), alpha, par);
                }
            }
        )*};
    }
    impl_sealed! {
        f32 => strided_basic::Identity, "dtype-f32";
        f64 => strided_basic::Identity, "dtype-f64";
        num_complex::Complex<f32> => strided_basic::Conj, "dtype-c32";
        num_complex::Complex<f64> => strided_basic::Conj, "dtype-c64";
    }

    #[cfg(feature = "xprec")]
    impl Sealed for crate::api::DoubleDouble {
        type Cj = strided_basic::Identity;
        const PACKED_ONLY: bool = true;

        fn resolve_packed(
            plan: &PackedPlan,
            config: &PlanConfig,
        ) -> core::result::Result<ResolvedGemm<<Self as crate::api::Scalar>::Re>, SelectError>
        {
            crate::resolve::resolve_double_double(plan, config)
        }

        unsafe fn elementwise(
            plan: &ElementPlan,
            exec: &mut Exec<'_>,
            e: Expr<Self>,
            inputs: Inputs<Self>,
            c: CRead<Self>,
            d: *mut Self,
        ) -> crate::api::Result<()> {
            // SAFETY: the caller's contract; strided-basic runs generically in
            // double-double arithmetic.
            unsafe { plan.run_impl::<Self>(exec, e, inputs, c, d) }
        }

        unsafe fn matmul(
            _accumulate: bool,
            _mnk: (usize, usize, usize),
            _d: *mut Self,
            _d_strides: (isize, isize),
            _a: *const Self,
            _a_strides: (isize, isize),
            _conj_a: bool,
            _b: *const Self,
            _b_strides: (isize, isize),
            _conj_b: bool,
            _alpha: Self,
            _par: faer::Par<'_>,
        ) {
            // INVARIANT: `Plan::build` never selects `Strategy::Faer` for
            // `PACKED_ONLY`, and `FaerPlan::run` refuses it before any write.
            unreachable!("double-double never selects the faer strategy");
        }

        unsafe fn matmul_uninit(
            _mnk: (usize, usize, usize),
            _d: *mut Self,
            _d_strides: (isize, isize),
            _a: *const Self,
            _a_strides: (isize, isize),
            _conj_a: bool,
            _b: *const Self,
            _b_strides: (isize, isize),
            _conj_b: bool,
            _alpha: Self,
            _par: faer::Par<'_>,
        ) {
            // INVARIANT: as `matmul` above.
            unreachable!("double-double never selects the faer strategy");
        }
    }
}

/// The storage and accumulation type of a contraction: `f32`, `f64`,
/// `Complex<f32>` or `Complex<f64>` (identical to `faer::c32` / `faer::c64`),
/// plus `DoubleDouble` when the `xprec` feature is enabled.
///
/// Sealed. The supertrait is an implementation hook of this crate; a caller or
/// a second backend only names `T: Scalar`, and the neutral backend trait does
/// not require a kernel family or faer bound of its own.
///
/// # Examples
///
/// ```
/// use tcontract::api::{DType, Scalar};
/// fn dtype_of<T: Scalar>() -> DType { T::STORAGE }
/// assert_eq!(dtype_of::<f64>(), DType::F64);
/// assert_eq!(dtype_of::<num_complex::Complex<f32>>(), DType::C32);
/// ```
pub trait Scalar:
    sealed::Sealed
    + Element<Real = <Self as Scalar>::Re>
    + Copy
    + PartialEq
    + strided_basic::ElementOpApply
    + core::ops::Add<Output = Self>
    + core::ops::Mul<Output = Self>
    + num_traits::One
    + Send
    + Sync
    + 'static
{
    /// The real type of the kernels' arithmetic.
    type Re: tcontract_kernel::Real;
    /// The problem-level name of the type.
    const STORAGE: DType;
}

impl Scalar for f32 {
    type Re = f32;
    const STORAGE: DType = DType::F32;
}
impl Scalar for f64 {
    type Re = f64;
    const STORAGE: DType = DType::F64;
}
impl Scalar for num_complex::Complex<f32> {
    type Re = f32;
    const STORAGE: DType = DType::C32;
}
impl Scalar for num_complex::Complex<f64> {
    type Re = f64;
    const STORAGE: DType = DType::C64;
}

#[cfg(feature = "xprec")]
impl Scalar for crate::api::DoubleDouble {
    type Re = Self;
    const STORAGE: DType = DType::F64x2;
}
