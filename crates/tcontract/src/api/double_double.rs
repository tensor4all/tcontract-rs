//! Homogeneous double-double storage and accumulation scalar (issue #220).

use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use tcontract_kernel::{Element, Real};

/// A real double-double scalar: a `#[repr(transparent)]` newtype over
/// [`xprec::Df64`] (two `f64` limbs, `hi + lo`, with roughly 106 bits of
/// significand).
///
/// # Supported route
///
/// `DoubleDouble` is available with the opt-in `xprec` Cargo feature. A
/// [`Plan::<DoubleDouble>`](crate::Plan) built from a
/// [`Problem`](crate::api::Problem) with
/// [`DType::F64x2`](crate::api::DType::F64x2) runs on the portable packed CPU
/// driver with one static family, `ref.f64x2.real.4x4`, a `4 x 4`
/// scratch-tile kernel whose descriptor blocking is `MC = 64`, `KC = 256`,
/// `NC = 1024`. An unforced default plan (`Auto` family choice with the
/// default Legacy cache model) re-derives that blocking from the 16-byte
/// scalar (currently `MC = 128`, `KC = 256`, `NC = 768`); forcing the family
/// id keeps the descriptor blocking. Serial (`Exec::serial`) and pool
/// execution share the same ascending-K arithmetic and are bitwise identical
/// at a fixed blocking.
///
/// Operands, `alpha` and `beta`, packing, every micro-tile multiply-add, the
/// cross-`KC` accumulation (`D = alpha * AB + 1 * D`), the output-only update
/// (`alpha == 0` or an empty `K`), and the separate-`C` pre-pass all stay in
/// double-double arithmetic; nothing converts an intermediate to `f64`.
///
/// Problems that would select the faer fusion or the batched inner product
/// for `f64` — copy-free fusable GEMMs, `m = n = 1` shapes — fall back to
/// this packed route instead of failing. All-batch (Hadamard) problems and
/// rank-k updates are refused with a typed error at plan construction, before
/// any output write, as are a custom kernel id other than
/// `ref.f64x2.real.4x4`, a complex method, and the C ABI. There is no
/// mixed-precision route, no complex double-double, and no SIMD double-double
/// kernel or performance claim against `f64`.
///
/// # Arithmetic and rounding
///
/// The kernel needs only `+`, `-`, `×`, negation and the exact identities `0`
/// and `1`; it never calls division, `sqrt` or any transcendental function of
/// `xprec::Df64`. Each `+` and `×` rounds to the double-double significand
/// (`xprec` 0.2.4: error bounds `3u²` and `4u²` with `u = 2^-53`, using exact
/// two-products on the `f64` limbs). The limiting step of a long contraction
/// is the accumulation order and the per-`KC`-slab write-back rounding, not
/// the product itself.
///
/// Reading [`DoubleDouble::hi`] (or
/// [`Real::to_f64`](tcontract_kernel::Real::to_f64)) drops the low limb and is
/// for diagnostics only.
///
/// # Examples
///
/// ```
/// use strided_view::{StridedView, StridedViewMut};
/// use tcontract::api::{
///     CSpec, DType, DoubleDouble as Dd, Labels, LayoutSpec, OperandSpec, Problem,
/// };
/// fn pow2(e: i32) -> f64 { 2.0f64.powi(e) }
/// use tcontract::{Algorithm, Plan, PlanConfig};
/// use tcontract_exec::Exec;
///
/// let l = |d: &[usize], s: &[isize]| OperandSpec::new(LayoutSpec::new(d, s, 0).unwrap());
/// let problem = Problem::from_labels(
///     DType::F64x2,
///     l(&[2, 2], &[1, 2]),
///     l(&[2, 2], &[1, 2]),
///     CSpec::Absent,
///     l(&[2, 2], &[1, 2]),
///     &Labels::new(&[0, 1], &[1, 2], &[0, 2]),
/// )?;
/// let plan = Plan::<Dd>::new(&problem, &PlanConfig::default())?;
/// assert_eq!(plan.report().algorithm, Algorithm::Packed);
/// // 1 + 2^-60: the low limb survives a sum that would round to 1.0 in f64.
/// let a = [Dd::new(1.0, pow2(-60)), Dd::ZERO, Dd::ZERO, Dd::ONE];
/// let b = [Dd::ONE; 4];
/// let mut d = [Dd::ZERO; 4];
/// let av = StridedView::new(&a, &[2, 2], &[1, 2], 0)?;
/// let bv = StridedView::new(&b, &[2, 2], &[1, 2], 0)?;
/// let mut dv = StridedViewMut::new(&mut d, &[2, 2], &[1, 2], 0)?;
/// plan.execute_into(&mut Exec::serial(), Dd::ONE, &av, &bv, &mut dv)?;
/// assert_eq!(d[0].lo(), pow2(-60));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct DoubleDouble(pub xprec::Df64);

impl Default for DoubleDouble {
    #[inline(always)]
    fn default() -> Self {
        Self::ZERO
    }
}

impl DoubleDouble {
    /// The additive identity (`0.0 + 0.0`).
    pub const ZERO: Self = Self(xprec::Df64::new(0.0));
    /// The multiplicative identity (`1.0 + 0.0`).
    pub const ONE: Self = Self(xprec::Df64::new(1.0));

    /// Construct from a single `f64` with a zero low limb.
    ///
    /// # Examples
    ///
    /// ```
    /// use tcontract::api::DoubleDouble;
    /// let x = DoubleDouble::from_f64(1.5);
    /// assert_eq!(x.as_parts(), (1.5, 0.0));
    /// ```
    #[inline(always)]
    pub const fn from_f64(v: f64) -> Self {
        Self(xprec::Df64::new(v))
    }

    /// Construct from high and low limbs, renormalized into a valid
    /// non-overlapping double-double pair.
    ///
    /// Uses a full two-sum ([`xprec::arith::add_dd`]), so either limb
    /// ordering is preserved: the `lo` argument may be larger in magnitude
    /// than `hi`, and overlapping limbs collapse into the normalized pair.
    ///
    /// # Examples
    ///
    /// ```
    /// use tcontract::api::DoubleDouble;
    /// let lo = 2.0f64.powi(-60);
    /// let x = DoubleDouble::new(1.0, lo);
    /// assert_eq!((x.hi(), x.lo()), (1.0, lo));
    /// // Overlapping limbs are normalized: 1.0 + (1.0 + 2^-52) = 2.0 + 2^-52
    /// // (2^-52 is one ulp of 1.0, so the sum just rounds in f64).
    /// let y = DoubleDouble::new(1.0, 1.0 + 2.0f64.powi(-52));
    /// assert_eq!(y.as_parts(), (2.0, 2.0f64.powi(-52)));
    /// ```
    #[inline(always)]
    pub fn new(hi: f64, lo: f64) -> Self {
        Self(xprec::arith::add_dd(hi, lo))
    }

    /// Wrap an [`xprec::Df64`] value without conversion.
    ///
    /// # Examples
    ///
    /// ```
    /// use tcontract::api::DoubleDouble;
    /// let raw = xprec::Df64::new(2.0);
    /// assert_eq!(DoubleDouble::from_df64(raw).hi(), 2.0);
    /// ```
    #[inline(always)]
    pub const fn from_df64(v: xprec::Df64) -> Self {
        Self(v)
    }

    /// Unwrap into the underlying [`xprec::Df64`] value.
    ///
    /// # Examples
    ///
    /// ```
    /// use tcontract::api::DoubleDouble;
    /// let x = DoubleDouble::from_f64(3.0);
    /// assert_eq!(x.into_df64(), xprec::Df64::new(3.0));
    /// ```
    #[inline(always)]
    pub const fn into_df64(self) -> xprec::Df64 {
        self.0
    }

    /// The high `f64` limb (the value rounded to `f64`).
    ///
    /// # Examples
    ///
    /// ```
    /// use tcontract::api::DoubleDouble;
    /// assert_eq!(DoubleDouble::new(1.0, 2.0f64.powi(-60)).hi(), 1.0);
    /// ```
    #[inline(always)]
    pub fn hi(self) -> f64 {
        self.0.hi()
    }

    /// The low `f64` compensation limb.
    ///
    /// # Examples
    ///
    /// ```
    /// use tcontract::api::DoubleDouble;
    /// let lo = 2.0f64.powi(-60);
    /// assert_eq!(DoubleDouble::new(1.0, lo).lo(), lo);
    /// ```
    #[inline(always)]
    pub fn lo(self) -> f64 {
        self.0.lo()
    }

    /// Split into the `(hi, lo)` limbs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tcontract::api::DoubleDouble;
    /// let lo = 2.0f64.powi(-60);
    /// assert_eq!(DoubleDouble::new(1.0, lo).as_parts(), (1.0, lo));
    /// ```
    #[inline(always)]
    pub fn as_parts(self) -> (f64, f64) {
        self.0.as_parts()
    }
}

impl From<f64> for DoubleDouble {
    #[inline(always)]
    fn from(v: f64) -> Self {
        Self::from_f64(v)
    }
}

impl From<xprec::Df64> for DoubleDouble {
    #[inline(always)]
    fn from(v: xprec::Df64) -> Self {
        Self(v)
    }
}

impl From<DoubleDouble> for xprec::Df64 {
    #[inline(always)]
    fn from(v: DoubleDouble) -> Self {
        v.0
    }
}

macro_rules! binary_op {
    ($trait:ident, $method:ident, $assign_trait:ident, $assign_method:ident) => {
        impl $trait for DoubleDouble {
            type Output = Self;
            #[inline(always)]
            fn $method(self, rhs: Self) -> Self {
                Self(self.0.$method(rhs.0))
            }
        }
        impl $assign_trait for DoubleDouble {
            #[inline(always)]
            fn $assign_method(&mut self, rhs: Self) {
                self.0.$assign_method(rhs.0);
            }
        }
    };
}
binary_op!(Add, add, AddAssign, add_assign);
binary_op!(Sub, sub, SubAssign, sub_assign);
binary_op!(Mul, mul, MulAssign, mul_assign);

impl Neg for DoubleDouble {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl num_traits::Zero for DoubleDouble {
    #[inline(always)]
    fn zero() -> Self {
        Self::ZERO
    }
    #[inline(always)]
    fn is_zero(&self) -> bool {
        *self == Self::ZERO
    }
}

impl num_traits::One for DoubleDouble {
    #[inline(always)]
    fn one() -> Self {
        Self::ONE
    }
    #[inline(always)]
    fn is_one(&self) -> bool {
        *self == Self::ONE
    }
}

impl strided_basic::ElementOpApply for DoubleDouble {}

impl Real for DoubleDouble {
    const ZERO: Self = Self::ZERO;
    const ONE: Self = Self::ONE;

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        Self::from_f64(v)
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self.hi()
    }
}

impl Element for DoubleDouble {
    type Real = Self;
    const IS_COMPLEX: bool = false;
    const FLOPS_PER_MAC: u64 = 2;

    #[inline(always)]
    fn zero() -> Self {
        Self::ZERO
    }
    #[inline(always)]
    fn one() -> Self {
        Self::ONE
    }
    #[inline(always)]
    fn re(self) -> Self::Real {
        self
    }
    #[inline(always)]
    fn im(self) -> Self::Real {
        Self::ZERO
    }
    #[inline(always)]
    fn from_parts(re: Self::Real, _im: Self::Real) -> Self {
        re
    }
    #[inline(always)]
    fn conj(self) -> Self {
        self
    }
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
}
