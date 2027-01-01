//! Copy-free, output-ordered rank-1 outer-product (`k == 1`) streaming path.
//!
//! Covers rank-1 outer products (`k == 1`, `m > 1 && n > 1`) where five-loop
//! GEMM packing, planar scratch tiles, and Read-For-Ownership (RFO) cache-line
//! fetches on large overwrite-only (`beta == 0`) outputs dominate runtime.
//!
//! Combines `m_axes` and `n_axes` sorted by ascending `|sd|` so the innermost
//! loop streams `D`'s unit-stride axis while holding the other operand scalar
//! constant, splitting outer iterations (or batches) barrier-free across
//! threads. For large overwrite-only (`beta == 0`) outputs (`>= 64 MiB`) that
//! exceed the L3 capacity of the active threads' cores on x86-64 with
//! AVX-512F, emits 64-byte-aligned non-temporal streaming stores
//! (`_mm512_stream_pd`) followed by `_mm_sfence()` per worker to eliminate RFO
//! memory traffic while handling unaligned prefixes/tails with regular stores.
//!
//! Every element is `(src * other) * alpha`, the packed driver's order: `alpha`
//! is never folded into `other`, which could overflow or underflow although the
//! result is representable. Vector bodies and scalar prefixes/tails do the same
//! unfused multiplications and additions.

#[cfg(target_arch = "x86_64")]
use core::any::TypeId;
use core::mem::size_of;

#[cfg(any(target_arch = "x86_64", test))]
use num_complex::Complex;
use tcontract_exec::{BatchStrategy, Exec};
use tcontract_kernel::blocking::CacheHierarchy;
use tcontract_kernel::scatter::{ScatterCursor, ScatterMap};
use tcontract_kernel::Element;

use crate::plan::{PackedPlan, PackedRoute};

/// Maximum combined output rank handled on stack for `k == 1` outer products.
const MAX_OUT_RANK: usize = 32;
/// Minimum contiguous inner axis length to amortize odometer stepping and
/// sustain AVX-512F streaming stores. Measured at 1 MiB f64 / 2 MiB c64:
/// inner extent 16 loses to the packed driver (1.58x / 1.18x slower), while
/// inner extent 32 wins (0.95x / 0.84x).
const MIN_OUTER_INNER: usize = 32;
/// Minimum output volume (bytes) to bypass the packed driver for `k == 1`.
const MIN_OUTER_BYTES: u64 = 1024 * 1024;
/// Minimum output size (bytes) before non-temporal stores are considered.
/// They also require the output to exceed the active threads' L3 capacity:
/// a 32 MiB output fits a 32 MiB L3 domain and is faster with regular stores,
/// while 64 MiB c64 still wins with non-temporal stores.
const NT_STORE_MIN_BYTES: u64 = 64 * 1024 * 1024;
/// Streaming bandwidth policy (bytes/ns per core) for width selection.
const BYTES_PER_NS: f64 = 20.0;

#[cfg(target_arch = "x86_64")]
#[inline]
fn have_avx512f() -> bool {
    use std::sync::OnceLock;
    static YES: OnceLock<bool> = OnceLock::new();
    *YES.get_or_init(|| std::is_x86_feature_detected!("avx512f"))
}

/// Whether non-temporal streaming stores are allowed for an output of
/// `out_bytes` split across `width` active workers. Regular stores are used
/// when the output fits the L3 capacity of the active threads' cores or is
/// below the minimum streaming volume.
fn nt_store_allowed_with(out_bytes: u64, width: usize, h: &CacheHierarchy) -> bool {
    if out_bytes < NT_STORE_MIN_BYTES {
        return false;
    }
    let Some(l3) = h.l3 else {
        return true;
    };
    let capacity = (l3.size as u64).saturating_mul(h.l3_domains(width) as u64);
    out_bytes > capacity
}

#[inline]
fn nt_store_allowed(out_bytes: u64, width: usize) -> bool {
    nt_store_allowed_with(out_bytes, width, &tcontract_kernel::blocking::hierarchy())
}

#[inline]
fn simd_supported<T: Element>() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        have_avx512f()
            && (TypeId::of::<T>() == TypeId::of::<Complex<f64>>()
                || TypeId::of::<T>() == TypeId::of::<f64>())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = core::any::TypeId::of::<T>();
        false
    }
}

#[derive(Clone, Copy)]
struct OuterPtrs<T> {
    a: *const T,
    b: *const T,
    c: *const T,
    d: *mut T,
}

// SAFETY: workers read immutable `a`, `b`, `c` and write disjoint injective
// output slices of `d`.
unsafe impl<T: Send> Send for OuterPtrs<T> {}
unsafe impl<T: Send> Sync for OuterPtrs<T> {}

#[derive(Clone, Copy)]
struct OutAxis {
    extent: usize,
    sa: i64,
    sb: i64,
    sc: i64,
    sd: i64,
    is_m: bool,
}

struct OuterOdometer {
    rank: usize,
    extents: [usize; MAX_OUT_RANK],
    sa: [i64; MAX_OUT_RANK],
    sb: [i64; MAX_OUT_RANK],
    sc: [i64; MAX_OUT_RANK],
    sd: [i64; MAX_OUT_RANK],
    da: [i64; MAX_OUT_RANK],
    db: [i64; MAX_OUT_RANK],
    dc: [i64; MAX_OUT_RANK],
    dd: [i64; MAX_OUT_RANK],
    radix: [usize; MAX_OUT_RANK],
    total: usize,
}

impl OuterOdometer {
    fn new(axes: &[OutAxis]) -> Option<Self> {
        let rank = axes.len();
        if rank == 0 || rank > MAX_OUT_RANK {
            return None;
        }
        let mut o = OuterOdometer {
            rank,
            extents: [1; MAX_OUT_RANK],
            sa: [0; MAX_OUT_RANK],
            sb: [0; MAX_OUT_RANK],
            sc: [0; MAX_OUT_RANK],
            sd: [0; MAX_OUT_RANK],
            da: [0; MAX_OUT_RANK],
            db: [0; MAX_OUT_RANK],
            dc: [0; MAX_OUT_RANK],
            dd: [0; MAX_OUT_RANK],
            radix: [1; MAX_OUT_RANK],
            total: 1,
        };
        let (mut span_a, mut span_b, mut span_c, mut span_d) = (0i64, 0i64, 0i64, 0i64);
        for (i, ax) in axes.iter().enumerate() {
            o.extents[i] = ax.extent;
            o.sa[i] = ax.sa;
            o.sb[i] = ax.sb;
            o.sc[i] = ax.sc;
            o.sd[i] = ax.sd;
            o.da[i] = ax.sa.wrapping_sub(span_a);
            o.db[i] = ax.sb.wrapping_sub(span_b);
            o.dc[i] = ax.sc.wrapping_sub(span_c);
            o.dd[i] = ax.sd.wrapping_sub(span_d);
            o.radix[i] = o.total;
            let em1 = (ax.extent - 1) as i64;
            span_a = span_a.wrapping_add(em1.wrapping_mul(ax.sa));
            span_b = span_b.wrapping_add(em1.wrapping_mul(ax.sb));
            span_c = span_c.wrapping_add(em1.wrapping_mul(ax.sc));
            span_d = span_d.wrapping_add(em1.wrapping_mul(ax.sd));
            o.total = o.total.checked_mul(ax.extent)?;
        }
        Some(o)
    }

    fn init_at(&self, start: usize) -> ([usize; MAX_OUT_RANK], i64, i64, i64, i64) {
        let mut digits = [0usize; MAX_OUT_RANK];
        let (mut oa, mut ob, mut oc, mut od) = (0i64, 0i64, 0i64, 0i64);
        if start != 0 && start < self.total {
            for k in 0..self.rank {
                let d = (start / self.radix[k]) % self.extents[k];
                digits[k] = d;
                let di = d as i64;
                oa = oa.wrapping_add(di.wrapping_mul(self.sa[k]));
                ob = ob.wrapping_add(di.wrapping_mul(self.sb[k]));
                oc = oc.wrapping_add(di.wrapping_mul(self.sc[k]));
                od = od.wrapping_add(di.wrapping_mul(self.sd[k]));
            }
        }
        (digits, oa, ob, oc, od)
    }

    #[inline(always)]
    fn advance(
        &self,
        digits: &mut [usize; MAX_OUT_RANK],
        oa: &mut i64,
        ob: &mut i64,
        oc: &mut i64,
        od: &mut i64,
    ) {
        for k in 0..self.rank {
            digits[k] += 1;
            if digits[k] < self.extents[k] {
                *oa = oa.wrapping_add(self.da[k]);
                *ob = ob.wrapping_add(self.db[k]);
                *oc = oc.wrapping_add(self.dc[k]);
                *od = od.wrapping_add(self.dd[k]);
                return;
            }
            digits[k] = 0;
        }
    }
}

struct OuterDispatch {
    inner: OutAxis,
    outer: OuterOdometer,
    out_bytes: u64,
    kind: PackedRoute,
    lanes: usize,
}

fn plan_dispatch<T: Element>(
    plan: &PackedPlan,
    exec: &Exec<'_>,
    budget: usize,
) -> Option<OuterDispatch> {
    if !simd_supported::<T>() || plan.has_c {
        return None;
    }
    let strategy = exec.batch_policy().strategy;
    if !matches!(strategy, BatchStrategy::Auto | BatchStrategy::Sequential) {
        return None;
    }
    if plan.a_k.len() != 1 || plan.a_m.len() <= 1 || plan.b_n.len() <= 1 {
        return None;
    }
    let total_rank = plan.stats.m_axes.len() + plan.stats.n_axes.len();
    if !(2..=MAX_OUT_RANK).contains(&total_rank) {
        return None;
    }
    let mut axes = [OutAxis {
        extent: 1,
        sa: 0,
        sb: 0,
        sc: 0,
        sd: 0,
        is_m: true,
    }; MAX_OUT_RANK];
    let mut n_ax = 0usize;
    for ax in &plan.stats.m_axes {
        if ax.extent <= 1 {
            continue;
        }
        axes[n_ax] = OutAxis {
            extent: ax.extent as usize,
            sa: ax.sa,
            sb: 0,
            sc: ax.sc,
            sd: ax.sd,
            is_m: true,
        };
        n_ax += 1;
    }
    for ax in &plan.stats.n_axes {
        if ax.extent <= 1 {
            continue;
        }
        axes[n_ax] = OutAxis {
            extent: ax.extent as usize,
            sa: 0,
            sb: ax.sb,
            sc: ax.sc,
            sd: ax.sd,
            is_m: false,
        };
        n_ax += 1;
    }
    if n_ax < 2 {
        return None;
    }
    // Sort by ascending |sd| so axis 0 is D's fastest-varying axis.
    axes[..n_ax].sort_by_key(|ax| ax.sd.unsigned_abs());
    let inner = axes[0];
    let src_stride = if inner.is_m { inner.sa } else { inner.sb };
    if inner.sd != 1 || src_stride != 1 || inner.extent < MIN_OUTER_INNER {
        return None;
    }
    let outer = OuterOdometer::new(&axes[1..n_ax])?;

    let batch = plan.stats.batch;
    let out_elems = (batch as u64)
        .saturating_mul(plan.stats.m as u64)
        .saturating_mul(plan.stats.n as u64);
    let out_bytes = out_elems.saturating_mul(size_of::<T>() as u64);
    if out_bytes < MIN_OUTER_BYTES {
        return None;
    }

    let width = if matches!(strategy, BatchStrategy::Sequential) {
        1
    } else {
        let serial_ns = (out_bytes as f64) / BYTES_PER_NS;
        exec.width_for(serial_ns, 1).min(budget.max(1))
    };
    if width > 1 && batch < width && outer.total < width {
        return None;
    }

    let (kind, lanes) = if width <= 1 {
        (PackedRoute::Serial, 1)
    } else if batch >= width {
        (PackedRoute::BatchLanes, width.min(batch))
    } else {
        let lanes = width.min(outer.total);
        if lanes <= 1 {
            (PackedRoute::Serial, 1)
        } else {
            (PackedRoute::Cells, lanes)
        }
    };

    Some(OuterDispatch {
        inner,
        outer,
        out_bytes,
        kind,
        lanes,
    })
}

/// Pure route query mirroring [`try_execute_outer_k1`] at `budget` slots of `exec`.
pub(crate) fn route<T: Element>(
    plan: &PackedPlan,
    exec: &Exec<'_>,
    budget: usize,
) -> Option<(PackedRoute, usize)> {
    let disp = plan_dispatch::<T>(plan, exec, budget)?;
    Some((disp.kind, disp.lanes))
}

/// Try to execute a `k == 1` rank-1 outer product via output-ordered streaming.
///
/// Returns `true` if handled, `false` if the caller should fall back to the
/// five-loop packed driver.
///
/// # Safety
/// Same pointer validity, non-aliasing, and `beta == 0` contracts as
/// [`super::execute_packed`].
pub(crate) unsafe fn try_execute_outer_k1<T: Element>(
    plan: &PackedPlan,
    exec: &mut Exec<'_>,
    alpha: T,
    a: *const T,
    b: *const T,
    beta: T,
    _c: *const T,
    d: *mut T,
) -> bool {
    if beta != T::zero() {
        return false;
    }
    let Some(disp) = plan_dispatch::<T>(plan, exec, exec.budget()) else {
        return false;
    };

    let (c_ptr, hc) = (d.cast_const(), &plan.h_d);
    let batch = plan.stats.batch;
    let use_nt = disp.inner.sd == 1 && nt_store_allowed(disp.out_bytes, disp.lanes);
    let ptrs = OuterPtrs { a, b, c: c_ptr, d };
    let inner = disp.inner;
    let outer = &disp.outer;

    let run_worker = |batches: core::ops::Range<usize>, outer_range: core::ops::Range<usize>| {
        // SAFETY: disjoint batch or outer ranges over validated layouts.
        unsafe {
            run_outer_k1_worker(
                plan,
                hc,
                inner,
                outer,
                ptrs,
                alpha,
                beta,
                use_nt,
                batches,
                outer_range,
            );
        }
    };

    match disp.kind {
        PackedRoute::Serial => {
            run_worker(0..batch, 0..outer.total);
        }
        PackedRoute::BatchLanes => {
            let lanes = disp.lanes;
            let ototal = outer.total;
            exec.token().fork(lanes, |lane, _| {
                let b0 = lane * batch / lanes;
                let b1 = (lane + 1) * batch / lanes;
                if b0 < b1 {
                    run_worker(b0..b1, 0..ototal);
                }
            });
        }
        PackedRoute::Cells => {
            let lanes = disp.lanes;
            let ototal = outer.total;
            exec.token().fork(lanes, |lane, _| {
                let o0 = lane * ototal / lanes;
                let o1 = (lane + 1) * ototal / lanes;
                if o0 < o1 {
                    run_worker(0..batch, o0..o1);
                }
            });
        }
        PackedRoute::Spmd => unreachable!("outer_k1 never selects barrier-bearing Spmd"),
    }
    true
}

unsafe fn run_outer_k1_worker<T: Element>(
    plan: &PackedPlan,
    hc: &ScatterMap,
    inner: OutAxis,
    outer: &OuterOdometer,
    ptrs: OuterPtrs<T>,
    alpha: T,
    beta: T,
    use_nt: bool,
    batches: core::ops::Range<usize>,
    outer_range: core::ops::Range<usize>,
) {
    let beta_zero = beta == T::zero();
    let conj_a = plan.conj_a && T::IS_COMPLEX;
    let conj_b = plan.conj_b && T::IS_COMPLEX;
    let conj_c = plan.conj_c && T::IS_COMPLEX && !beta_zero;
    let conj_d = plan.conj_d && T::IS_COMPLEX;
    let inner_is_m = inner.is_m;
    let src_stride = if inner_is_m { inner.sa } else { inner.sb };
    let conj_src = if inner_is_m { conj_a } else { conj_b };
    let conj_other = if inner_is_m { conj_b } else { conj_a };
    let inner_len = inner.extent;
    let fast_contig = beta_zero && inner.sd == 1 && src_stride == 1;
    let mut did_nt = false;

    let run_one_batch =
        |ah: *const T, bh: *const T, ch: *const T, dh: *mut T, did_nt: &mut bool| {
            let (mut digits, mut oa, mut ob, mut oc, mut od) = outer.init_at(outer_range.start);
            for _ in outer_range.start..outer_range.end {
                let other_raw = if inner_is_m {
                    *bh.offset(ob as isize)
                } else {
                    *ah.offset(oa as isize)
                };
                let other = if conj_other {
                    other_raw.conj()
                } else {
                    other_raw
                };
                let src_ptr = if inner_is_m {
                    ah.offset(oa as isize)
                } else {
                    bh.offset(ob as isize)
                };
                let dst_ptr = dh.offset(od as isize);

                if fast_contig {
                    let used = scale_contig_store::<T>(
                        src_ptr, dst_ptr, inner_len, other, alpha, conj_src, conj_d, use_nt,
                    );
                    *did_nt |= used;
                } else {
                    let c_ptr = ch.offset(oc as isize);
                    for j in 0..inner_len {
                        let ji = j as isize;
                        let mut sv = *src_ptr.offset(ji * (src_stride as isize));
                        if conj_src {
                            sv = sv.conj();
                        }
                        let mut val = sv.mul(other).mul(alpha);
                        if !beta_zero {
                            let mut cv = *c_ptr.offset(ji * (inner.sc as isize));
                            if conj_c {
                                cv = cv.conj();
                            }
                            val = val.add(cv.mul(beta));
                        }
                        if conj_d {
                            val = val.conj();
                        }
                        *dst_ptr.offset(ji * (inner.sd as isize)) = val;
                    }
                }
                outer.advance(&mut digits, &mut oa, &mut ob, &mut oc, &mut od);
            }
        };

    if plan.stats.batch <= 1 {
        run_one_batch(ptrs.a, ptrs.b, ptrs.c, ptrs.d, &mut did_nt);
    } else {
        let mut cur_a: ScatterCursor<'_> = plan.h_a.cursor(batches.start);
        let mut cur_b: ScatterCursor<'_> = plan.h_b.cursor(batches.start);
        let mut cur_c: ScatterCursor<'_> = hc.cursor(batches.start);
        let mut cur_d: ScatterCursor<'_> = plan.h_d.cursor(batches.start);
        for _ in batches {
            run_one_batch(
                ptrs.a.offset(cur_a.offset() as isize),
                ptrs.b.offset(cur_b.offset() as isize),
                ptrs.c.offset(cur_c.offset() as isize),
                ptrs.d.offset(cur_d.offset() as isize),
                &mut did_nt,
            );
            cur_a.advance();
            cur_b.advance();
            cur_c.advance();
            cur_d.advance();
        }
    }

    #[cfg(target_arch = "x86_64")]
    if did_nt {
        // INVARIANT: every non-temporal store issued by this worker is ordered
        // globally before returning or joining `fork`.
        core::arch::x86_64::_mm_sfence();
    }
    let _ = did_nt;
}

/// Write `dst[j] = op_d((op_src(src[j]) * other) * alpha)` for contiguous
/// `src`/`dst`. Returns `true` if any non-temporal store was issued.
#[inline(always)]
unsafe fn scale_contig_store<T: Element>(
    src: *const T,
    dst: *mut T,
    len: usize,
    other: T,
    alpha: T,
    conj_src: bool,
    conj_d: bool,
    use_nt: bool,
) -> bool {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_nt;
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() && have_avx512f() {
        return scale_contig_c64_avx512(
            src as *const Complex<f64>,
            dst as *mut Complex<f64>,
            len,
            *(&other as *const T as *const Complex<f64>),
            *(&alpha as *const T as *const Complex<f64>),
            conj_src,
            conj_d,
            use_nt,
        );
    }
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<f64>() && have_avx512f() {
        return scale_contig_f64_avx512(
            src as *const f64,
            dst as *mut f64,
            len,
            *(&other as *const T as *const f64),
            *(&alpha as *const T as *const f64),
            use_nt,
        );
    }

    let (eff_conj_src, other, alpha) = if conj_d {
        (!conj_src, other.conj(), alpha.conj())
    } else {
        (conj_src, other, alpha)
    };
    if eff_conj_src {
        for j in 0..len {
            *dst.add(j) = (*src.add(j)).conj().mul(other).mul(alpha);
        }
    } else {
        for j in 0..len {
            *dst.add(j) = (*src.add(j)).mul(other).mul(alpha);
        }
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scale_contig_c64_avx512(
    src: *const Complex<f64>,
    dst: *mut Complex<f64>,
    len: usize,
    other: Complex<f64>,
    alpha: Complex<f64>,
    conj_src: bool,
    conj_d: bool,
    use_nt: bool,
) -> bool {
    use core::arch::x86_64::*;

    // Fold conj_d: conj((op_src(x) * o) * a) == (op_src'(x) * conj(o)) * conj(a).
    let (eff_conj, o, a) = if conj_d {
        (!conj_src, other.conj(), alpha.conj())
    } else {
        (conj_src, other, alpha)
    };
    // `x * s` is `x * v_r + swap(x) * v_i`, without FMA so that it is the same
    // arithmetic as the scalar `Complex` product of the prefix and tail.
    let (v_or, v_oi) = if eff_conj {
        (
            _mm512_set_pd(-o.re, o.re, -o.re, o.re, -o.re, o.re, -o.re, o.re),
            _mm512_set1_pd(o.im),
        )
    } else {
        (
            _mm512_set1_pd(o.re),
            _mm512_set_pd(o.im, -o.im, o.im, -o.im, o.im, -o.im, o.im, -o.im),
        )
    };
    let v_ar = _mm512_set1_pd(a.re);
    let v_ai = _mm512_set_pd(a.im, -a.im, a.im, -a.im, a.im, -a.im, a.im, -a.im);
    let cmul = |x: __m512d, v_r: __m512d, v_i: __m512d| {
        let xs = _mm512_permute_pd::<0b01010101>(x);
        _mm512_add_pd(_mm512_mul_pd(x, v_r), _mm512_mul_pd(xs, v_i))
    };
    let vector = |x: __m512d| cmul(cmul(x, v_or, v_oi), v_ar, v_ai);
    let scalar = |x: Complex<f64>| (if eff_conj { x.conj() } else { x }) * o * a;

    let ps = src as *const f64;
    let pd = dst as *mut f64;
    let mut j = 0usize;
    let mut issued_nt = false;

    // Non-temporal stores require 64-byte alignment; Complex<f64> is 16 bytes,
    // so if `dst` is 16-byte aligned at least one of the first 4 elements is
    // 64-byte aligned.
    if use_nt && ((dst as usize) & 15 == 0) && len >= 8 {
        while j < len && ((dst.add(j) as usize) & 63 != 0) {
            *dst.add(j) = scalar(*src.add(j));
            j += 1;
        }
        while j + 4 <= len {
            let off = 2 * j;
            // INVARIANT: `(pd + off)` is 64-byte aligned by the prefix loop above.
            _mm512_stream_pd(pd.add(off), vector(_mm512_loadu_pd(ps.add(off))));
            issued_nt = true;
            j += 4;
        }
    }
    while j + 4 <= len {
        let off = 2 * j;
        _mm512_storeu_pd(pd.add(off), vector(_mm512_loadu_pd(ps.add(off))));
        j += 4;
    }
    while j < len {
        *dst.add(j) = scalar(*src.add(j));
        j += 1;
    }
    issued_nt
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scale_contig_f64_avx512(
    src: *const f64,
    dst: *mut f64,
    len: usize,
    other: f64,
    alpha: f64,
    use_nt: bool,
) -> bool {
    use core::arch::x86_64::*;

    let (vo, va) = (_mm512_set1_pd(other), _mm512_set1_pd(alpha));
    let vector = |x: __m512d| _mm512_mul_pd(_mm512_mul_pd(x, vo), va);
    let mut j = 0usize;
    let mut issued_nt = false;
    if use_nt && ((dst as usize) & 7 == 0) && len >= 16 {
        while j < len && ((dst.add(j) as usize) & 63 != 0) {
            *dst.add(j) = *src.add(j) * other * alpha;
            j += 1;
        }
        while j + 8 <= len {
            // INVARIANT: `dst + j` is 64-byte aligned by the prefix loop above.
            _mm512_stream_pd(dst.add(j), vector(_mm512_loadu_pd(src.add(j))));
            issued_nt = true;
            j += 8;
        }
    }
    while j + 8 <= len {
        _mm512_storeu_pd(dst.add(j), vector(_mm512_loadu_pd(src.add(j))));
        j += 8;
    }
    while j < len {
        *dst.add(j) = *src.add(j) * other * alpha;
        j += 1;
    }
    issued_nt
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{CSpec, DType, Labels, LayoutSpec, Op, OperandSpec, Problem};
    use crate::{Plan, PlanConfig};
    use strided_view::{StridedView, StridedViewMut};
    use tcontract_exec::{Exec, Pool};

    fn check_c64(
        dims_a: &[usize],
        strides_a: &[isize],
        op_a: Op,
        dims_b: &[usize],
        strides_b: &[isize],
        op_b: Op,
        dims_d: &[usize],
        strides_d: &[isize],
        op_d: Op,
        la: &[i64],
        lb: &[i64],
        ld: &[i64],
        alpha: Complex<f64>,
        beta: Complex<f64>,
        with_c: bool,
    ) {
        let opa = OperandSpec::new(LayoutSpec::new(dims_a, strides_a, 0).unwrap()).with_op(op_a);
        let opb = OperandSpec::new(LayoutSpec::new(dims_b, strides_b, 0).unwrap()).with_op(op_b);
        let opd = OperandSpec::new(LayoutSpec::new(dims_d, strides_d, 0).unwrap()).with_op(op_d);
        let cspec = if with_c {
            CSpec::Output(Op::Identity)
        } else {
            CSpec::Absent
        };
        let prob = Problem::from_labels(DType::C64, opa, opb, cspec, opd, &Labels::new(la, lb, ld))
            .unwrap();

        let na: usize = dims_a.iter().product();
        let nb: usize = dims_b.iter().product();
        let nd: usize = dims_d.iter().product();
        let a: Vec<Complex<f64>> = (0..na)
            .map(|i| {
                Complex::new(
                    ((i * 7 + 1) % 19) as f64 * 0.1 - 0.9,
                    ((i * 5 + 3) % 17) as f64 * 0.1 - 0.8,
                )
            })
            .collect();
        let b: Vec<Complex<f64>> = (0..nb)
            .map(|i| {
                Complex::new(
                    ((i * 11 + 2) % 23) as f64 * 0.1 - 1.0,
                    ((i * 3 + 7) % 13) as f64 * 0.1 - 0.6,
                )
            })
            .collect();
        let d_init: Vec<Complex<f64>> = (0..nd)
            .map(|i| {
                Complex::new(
                    ((i * 13 + 5) % 11) as f64 * 0.2 - 1.0,
                    ((i * 9 + 1) % 7) as f64 * 0.2 - 0.5,
                )
            })
            .collect();

        let plan_ref = Plan::<Complex<f64>>::new(&prob, &PlanConfig::packed()).unwrap();
        let plan_cand = Plan::<Complex<f64>>::new(&prob, &PlanConfig::default()).unwrap();

        let av = StridedView::new(&a, dims_a, strides_a, 0).unwrap();
        let bv = StridedView::new(&b, dims_b, strides_b, 0).unwrap();

        let mut d_ref = d_init.clone();
        let mut d_1t = d_init.clone();
        let mut d_4t = d_init.clone();

        let run_plan =
            |plan: &Plan<Complex<f64>>, exec: &mut Exec<'_>, dst: &mut [Complex<f64>]| {
                let mut dv = StridedViewMut::new(dst, dims_d, strides_d, 0).unwrap();
                if with_c {
                    plan.execute_into_accum(
                        exec,
                        alpha,
                        &av,
                        &bv,
                        beta,
                        crate::api::AccumulationSource::Output,
                        &mut dv,
                    )
                    .unwrap();
                } else {
                    plan.execute_into(exec, alpha, &av, &bv, &mut dv).unwrap();
                }
            };

        run_plan(&plan_ref, &mut Exec::serial(), &mut d_ref);
        run_plan(&plan_cand, &mut Exec::serial(), &mut d_1t);
        let tp = threadteam::Pool::builder().threads(4).build().unwrap();
        let pool = Pool::borrow(&tp);
        let mut exec = Exec::new(&pool, 4).unwrap();
        run_plan(&plan_cand, &mut exec, &mut d_4t);

        assert_eq!(d_1t, d_4t, "4T must match 1T bitwise");
        let max_err = d_1t
            .iter()
            .zip(&d_ref)
            .map(|(x, y)| (*x - *y).norm())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-11, "outer_k1 mismatch vs packed: {max_err}");
    }

    #[test]
    fn outer_k1_c64_matches_packed_ref_all_flags_and_batched() {
        for &(ca, cb, cd) in &[
            (Op::Identity, Op::Identity, Op::Identity),
            (Op::Conjugate, Op::Identity, Op::Identity),
            (Op::Identity, Op::Conjugate, Op::Identity),
            (Op::Conjugate, Op::Conjugate, Op::Identity),
            (Op::Identity, Op::Conjugate, Op::Conjugate),
        ] {
            // Interleaved outer product >= 1 MiB (`64 * 32 * 4 * 8 = 65536` c64 = 1.0 MiB)
            // genuinely exercises `outer.rs` across every conjugation combo.
            check_c64(
                &[64, 8],
                &[1, 64],
                ca,
                &[32, 4],
                &[1, 32],
                cb,
                &[64, 32, 4, 8],
                &[1, 64, 64 * 32, 64 * 32 * 4],
                cd,
                &[0, 1],
                &[2, 3],
                &[0, 2, 3, 1],
                Complex::new(1.1, -0.3),
                Complex::new(0.0, 0.0),
                false,
            );
            // Batched outer product >= 1 MiB (`64 * 32 * 4 * 2 * 8 = 131072` c64 = 2.0 MiB,
            // batch = 8) genuinely exercises the `batch > 1` cursor loop and BatchLanes fork.
            check_c64(
                &[64, 4, 8],
                &[1, 64, 256],
                ca,
                &[32, 2, 8],
                &[1, 32, 64],
                cb,
                &[64, 32, 4, 2, 8],
                &[1, 64, 64 * 32, 64 * 32 * 4, 64 * 32 * 8],
                cd,
                &[0, 1, 9],
                &[2, 3, 9],
                &[0, 2, 1, 3, 9],
                Complex::new(0.8, 0.25),
                Complex::new(0.0, 0.0),
                false,
            );
        }
        // `CSpec::Output` with `beta != 0` declines `outer_k1` (`has_c == true`)
        // and falls back cleanly to the packed driver.
        check_c64(
            &[19, 7],
            &[1, 19],
            Op::Conjugate,
            &[17, 5],
            &[1, 17],
            Op::Identity,
            &[19, 17, 5, 7],
            &[1, 19, 19 * 17, 19 * 17 * 5],
            Op::Conjugate,
            &[0, 1],
            &[2, 3],
            &[0, 2, 3, 1],
            Complex::new(1.1, -0.3),
            Complex::new(-0.4, 0.6),
            true,
        );
    }

    #[test]
    fn outer_k1_f64_and_nt_streaming_match_packed_ref() {
        let mut cfg = PlanConfig::default();
        cfg.faer_limit.f64 = Some(1);
        cfg.faer_limit.c64 = Some(1);

        // 1) f64 1 MiB outer product (`256 * 512 * 8 B = 1.0 MiB`) exercising
        // `scale_contig_f64_avx512` at 1T and 4T against packed reference.
        let (m, n) = (256usize, 512usize);
        let a: Vec<f64> = (0..m).map(|i| (i as f64) * 0.013 - 1.5).collect();
        let b: Vec<f64> = (0..n).map(|i| (i as f64) * -0.007 + 2.0).collect();
        let prob_f64 = Problem::from_labels(
            DType::F64,
            OperandSpec::new(LayoutSpec::new(&[m], &[1], 0).unwrap()),
            OperandSpec::new(LayoutSpec::new(&[n], &[1], 0).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&[m, n], &[1, m as isize], 0).unwrap()),
            &Labels::new(&[0], &[1], &[0, 1]),
        )
        .unwrap();
        let p_ref = Plan::<f64>::new(&prob_f64, &PlanConfig::packed()).unwrap();
        let p_cand = Plan::<f64>::new(&prob_f64, &cfg).unwrap();
        assert_eq!(p_cand.report().algorithm, crate::Algorithm::Packed);

        let av = StridedView::new(&a, &[m], &[1], 0).unwrap();
        let bv = StridedView::new(&b, &[n], &[1], 0).unwrap();
        let mut d_ref = vec![0.0f64; m * n];
        let mut d_1t = vec![0.0f64; m * n];
        let mut d_4t = vec![0.0f64; m * n];
        p_ref
            .execute_into(
                &mut Exec::serial(),
                1.35,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_ref, &[m, n], &[1, m as isize], 0).unwrap(),
            )
            .unwrap();
        p_cand
            .execute_into(
                &mut Exec::serial(),
                1.35,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_1t, &[m, n], &[1, m as isize], 0).unwrap(),
            )
            .unwrap();
        let tp = threadteam::Pool::builder().threads(4).build().unwrap();
        let pool = Pool::borrow(&tp);
        let mut exec = Exec::new(&pool, 4).unwrap();
        p_cand
            .execute_into(
                &mut exec,
                1.35,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_4t, &[m, n], &[1, m as isize], 0).unwrap(),
            )
            .unwrap();
        assert_eq!(d_1t, d_4t, "f64 outer_k1 4T must match 1T bitwise");
        let max_err = d_1t
            .iter()
            .zip(&d_ref)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-11, "f64 outer_k1 mismatch: {max_err}");

        // 2) End-to-end >= 64 MiB NT streaming (c64 and f64) with an unaligned
        // +1 element destination offset at 4T.
        let (mc, nc) = (512usize, 8192usize); // 4,194,304 c64 = 64 MiB
        let ac: Vec<Complex<f64>> = (0..mc)
            .map(|i| Complex::new((i as f64) * 0.01 - 1.0, (i as f64) * -0.02 + 0.5))
            .collect();
        let bc: Vec<Complex<f64>> = (0..nc)
            .map(|j| {
                Complex::new(
                    ((j % 97) as f64) * 0.03 - 1.2,
                    ((j % 53) as f64) * 0.04 - 0.8,
                )
            })
            .collect();
        let prob_c64_nt = Problem::from_labels(
            DType::C64,
            OperandSpec::new(LayoutSpec::new(&[mc], &[1], 0).unwrap()).with_op(Op::Conjugate),
            OperandSpec::new(LayoutSpec::new(&[nc], &[1], 0).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&[mc, nc], &[1, mc as isize], 1).unwrap()),
            &Labels::new(&[0], &[1], &[0, 1]),
        )
        .unwrap();
        let pc_nt = Plan::<Complex<f64>>::new(&prob_c64_nt, &cfg).unwrap();
        let sentinel = Complex::new(-77.0, 88.0);
        let mut dc_buf = vec![sentinel; mc * nc + 1];
        let alpha_c = Complex::new(0.75, -0.5);
        pc_nt
            .execute_into(
                &mut exec,
                alpha_c,
                &StridedView::new(&ac, &[mc], &[1], 0).unwrap(),
                &StridedView::new(&bc, &[nc], &[1], 0).unwrap(),
                &mut StridedViewMut::new(&mut dc_buf, &[mc, nc], &[1, mc as isize], 1).unwrap(),
            )
            .unwrap();
        assert_eq!(dc_buf[0], sentinel, "offset sentinel must remain untouched");
        for &j in &[0usize, 1, 17, 4095, nc - 1] {
            for &i in &[0usize, 1, 3, 127, mc - 1] {
                let got = dc_buf[1 + i + j * mc];
                let exp = alpha_c * ac[i].conj() * bc[j];
                assert!(
                    (got - exp).norm() < 1e-12,
                    "c64 NT outer mismatch at ({i},{j}): got={got} exp={exp}"
                );
            }
        }

        let (mf, nf) = (1024usize, 8192usize); // 8,388,608 f64 = 64 MiB
        let af: Vec<f64> = (0..mf).map(|i| (i as f64) * 0.005 - 1.1).collect();
        let bf: Vec<f64> = (0..nf).map(|j| ((j % 89) as f64) * 0.02 - 0.9).collect();
        let prob_f64_nt = Problem::from_labels(
            DType::F64,
            OperandSpec::new(LayoutSpec::new(&[mf], &[1], 0).unwrap()),
            OperandSpec::new(LayoutSpec::new(&[nf], &[1], 0).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&[mf, nf], &[1, mf as isize], 1).unwrap()),
            &Labels::new(&[0], &[1], &[0, 1]),
        )
        .unwrap();
        let pf_nt = Plan::<f64>::new(&prob_f64_nt, &cfg).unwrap();
        let mut df_buf = vec![-99.0f64; mf * nf + 1];
        pf_nt
            .execute_into(
                &mut exec,
                -1.25,
                &StridedView::new(&af, &[mf], &[1], 0).unwrap(),
                &StridedView::new(&bf, &[nf], &[1], 0).unwrap(),
                &mut StridedViewMut::new(&mut df_buf, &[mf, nf], &[1, mf as isize], 1).unwrap(),
            )
            .unwrap();
        assert_eq!(
            df_buf[0], -99.0,
            "f64 offset sentinel must remain untouched"
        );
        for &j in &[0usize, 1, 13, 4095, nf - 1] {
            for &i in &[0usize, 1, 7, 255, mf - 1] {
                let got = df_buf[1 + i + j * mf];
                let exp = -1.25 * af[i] * bf[j];
                assert!(
                    (got - exp).abs() < 1e-12,
                    "f64 NT outer mismatch at ({i},{j}): got={got} exp={exp}"
                );
            }
        }
    }

    /// Runs the constant-filled `m x n` outer product at 1T and 4T and asserts
    /// every output element equals `want` exactly.
    fn check_constant_fill<T>(n: usize, dtype: DType, a: T, b: T, alpha: T, want: T)
    where
        T: crate::api::Scalar + PartialEq + core::fmt::Debug,
    {
        let m = 256usize;
        let strides_d = [1isize, m as isize];
        let prob = Problem::from_labels(
            dtype,
            OperandSpec::new(LayoutSpec::new(&[m], &[1], 0).unwrap()),
            OperandSpec::new(LayoutSpec::new(&[n], &[1], 0).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&[m, n], &strides_d, 0).unwrap()),
            &Labels::new(&[0], &[1], &[0, 1]),
        )
        .unwrap();
        let mut cfg = PlanConfig::default();
        cfg.faer_limit.f64 = Some(1);
        cfg.faer_limit.c64 = Some(1);
        let plan = Plan::<T>::new(&prob, &cfg).unwrap();
        assert_eq!(plan.report().algorithm, crate::Algorithm::Packed);
        if simd_supported::<T>() {
            let pp = PackedPlan::from_problem(&prob, &cfg).unwrap();
            assert!(
                route::<T>(&pp, &Exec::serial(), 1).is_some(),
                "fixture must take the outer_k1 fast path"
            );
        }

        let (av, bv) = (vec![a; m], vec![b; n]);
        let av = StridedView::new(&av, &[m], &[1], 0).unwrap();
        let bv = StridedView::new(&bv, &[n], &[1], 0).unwrap();
        let tp = threadteam::Pool::builder().threads(4).build().unwrap();
        let pool = Pool::borrow(&tp);
        for mut exec in [Exec::serial(), Exec::new(&pool, 4).unwrap()] {
            let mut d = vec![T::zero(); m * n];
            let mut dv = StridedViewMut::new(&mut d, &[m, n], &strides_d, 0).unwrap();
            plan.execute_into(&mut exec, alpha, &av, &bv, &mut dv)
                .unwrap();
            let bad = d.iter().position(|x| *x != want);
            assert_eq!(bad.map(|i| (i, d[i])), None, "expected {want:?} everywhere");
        }
    }

    /// `other * alpha` overflows (or underflows) here, `src * other` does not.
    #[test]
    fn outer_k1_applies_alpha_after_the_product() {
        let tiny = f64::MIN_POSITIVE; // 2^-1022
        let huge = 2.0f64.powi(1023);
        let small = 2.0f64.powi(-60);
        check_constant_fill(512, DType::F64, tiny, huge, 2.0, 4.0);
        check_constant_fill(512, DType::F64, huge, tiny, small, 2.0 * small);

        let c = Complex::new;
        check_constant_fill(
            256,
            DType::C64,
            c(0.0, tiny),
            c(huge, 0.0),
            c(0.0, 2.0),
            c(-4.0, 0.0),
        );
        check_constant_fill(
            256,
            DType::C64,
            c(0.0, huge),
            c(tiny, 0.0),
            c(0.0, small),
            c(-2.0 * small, 0.0),
        );
    }

    #[test]
    fn outer_k1_isa_scalar_pin_matches_explicit_packed_scalar_bitwise() {
        let (m, n) = (256usize, 512usize);
        let a: Vec<f64> = (0..m).map(|i| (i as f64) * 0.013 - 1.5).collect();
        let b: Vec<f64> = (0..n).map(|i| (i as f64) * -0.007 + 2.0).collect();
        let prob = Problem::from_labels(
            DType::F64,
            OperandSpec::new(LayoutSpec::new(&[m], &[1], 0).unwrap()),
            OperandSpec::new(LayoutSpec::new(&[n], &[1], 0).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&[m, n], &[1, m as isize], 0).unwrap()),
            &Labels::new(&[0], &[1], &[0, 1]),
        )
        .unwrap();

        let mut cfg_scalar = PlanConfig {
            isa: tcontract_kernel::KernelForce::Scalar,
            ..PlanConfig::default()
        };
        cfg_scalar.faer_limit.f64 = Some(1);
        let mut cfg_packed_scalar = PlanConfig::packed();
        cfg_packed_scalar.isa = tcontract_kernel::KernelForce::Scalar;

        let p_scalar = Plan::<f64>::new(&prob, &cfg_scalar).unwrap();
        let p_packed_scalar = Plan::<f64>::new(&prob, &cfg_packed_scalar).unwrap();
        assert_eq!(p_scalar.report().algorithm, crate::Algorithm::Packed);

        let av = StridedView::new(&a, &[m], &[1], 0).unwrap();
        let bv = StridedView::new(&b, &[n], &[1], 0).unwrap();
        let mut d_scalar = vec![0.0f64; m * n];
        let mut d_packed = vec![0.0f64; m * n];
        p_scalar
            .execute_into(
                &mut Exec::serial(),
                1.35,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_scalar, &[m, n], &[1, m as isize], 0).unwrap(),
            )
            .unwrap();
        p_packed_scalar
            .execute_into(
                &mut Exec::serial(),
                1.35,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_packed, &[m, n], &[1, m as isize], 0).unwrap(),
            )
            .unwrap();
        assert_eq!(
            d_scalar, d_packed,
            "isa=Scalar must bypass AVX-512 outer_k1 and match explicit-packed Scalar bitwise"
        );
    }

    #[test]
    fn outer_k1_execution_route_and_width_match_fast_path() {
        let tp = threadteam::Pool::builder().threads(4).build().unwrap();
        let pool = Pool::borrow(&tp);
        let exec = Exec::new(&pool, 4).unwrap();

        // 1) 1 MiB f64 outer (`256 x 512`): `execution_route` / `execution_width`
        // must match `outer::route` at the plan's narrowed Auto batch budget on
        // every host (on AVX-512F hosts the Auto budget narrows to 1 -> `Serial`;
        // an unnarrowed budget 4 routes to `(Cells, w > 1)`).
        let (m, n) = (256usize, 512usize);
        let prob = Problem::from_labels(
            DType::F64,
            OperandSpec::new(LayoutSpec::new(&[m], &[1], 0).unwrap()),
            OperandSpec::new(LayoutSpec::new(&[n], &[1], 0).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&[m, n], &[1, m as isize], 0).unwrap()),
            &Labels::new(&[0], &[1], &[0, 1]),
        )
        .unwrap();
        let mut cfg = PlanConfig::default();
        cfg.faer_limit.f64 = Some(1);
        let plan = Plan::<f64>::new(&prob, &cfg).unwrap();
        assert_eq!(plan.report().algorithm, crate::Algorithm::Packed);

        let r4 = plan
            .execution_route(&exec, 1.0, crate::OutputContract::Fresh)
            .unwrap();
        let w4 = plan
            .execution_width(&exec, 4, 1.0, crate::OutputContract::Fresh)
            .unwrap()
            .unwrap()
            .get();
        let w1 = plan
            .execution_width(&exec, 1, 1.0, crate::OutputContract::Fresh)
            .unwrap()
            .unwrap()
            .get();
        assert_eq!(w1, 1);

        if simd_supported::<f64>() {
            let pp = PackedPlan::from_problem(&prob, &cfg).unwrap();
            let narrowed = plan.batch_budget(&exec, 4);
            let (exp_kind, exp_w4) = route::<f64>(&pp, &exec, narrowed).unwrap();
            assert_eq!(
                r4,
                crate::ExecutionRoute::Packed {
                    kind: exp_kind,
                    width: exp_w4
                }
            );
            assert_eq!(w4, exp_w4);
            let (un_kind, un_w4) = route::<f64>(&pp, &exec, 4).unwrap();
            assert_eq!(un_kind, PackedRoute::Cells);
            assert!(un_w4 > 1);
        }

        // 2) Large 32 MiB c64 outer (`256 x 8192`, 2.1M c64 MACs = 8.4M real MACs):
        // Auto batch budget stays > 1 even on AVX-512F hosts, exercising the
        // multi-lane `(Cells, w > 1)` route/width parity without allocating data.
        let (mc, nc) = (256usize, 8192usize);
        let prob_big = Problem::from_labels(
            DType::C64,
            OperandSpec::new(LayoutSpec::new(&[mc], &[1], 0).unwrap()),
            OperandSpec::new(LayoutSpec::new(&[nc], &[1], 0).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&[mc, nc], &[1, mc as isize], 0).unwrap()),
            &Labels::new(&[0], &[1], &[0, 1]),
        )
        .unwrap();
        let mut cfg_c64 = PlanConfig::default();
        cfg_c64.faer_limit.c64 = Some(1);
        let plan_big = Plan::<Complex<f64>>::new(&prob_big, &cfg_c64).unwrap();
        assert_eq!(plan_big.report().algorithm, crate::Algorithm::Packed);

        let alpha_c = Complex::new(1.0, 0.0);
        let rb4 = plan_big
            .execution_route(&exec, alpha_c, crate::OutputContract::Fresh)
            .unwrap();
        let wb4 = plan_big
            .execution_width(&exec, 4, alpha_c, crate::OutputContract::Fresh)
            .unwrap()
            .unwrap()
            .get();
        if simd_supported::<Complex<f64>>() {
            let pp_big = PackedPlan::from_problem(&prob_big, &cfg_c64).unwrap();
            let narrowed_big = plan_big.batch_budget(&exec, 4);
            let (exp_kind, exp_w4) = route::<Complex<f64>>(&pp_big, &exec, narrowed_big).unwrap();
            assert_eq!(
                rb4,
                crate::ExecutionRoute::Packed {
                    kind: exp_kind,
                    width: exp_w4
                }
            );
            assert_eq!(wb4, exp_w4);
            if narrowed_big > 1 {
                assert_eq!(exp_kind, PackedRoute::Cells);
                assert!(exp_w4 > 1);
            }
        }
    }

    /// Prefix, vector body and tail all equal the scalar `(src * other) * alpha`
    /// bitwise, for regular and non-temporal stores at every output alignment.
    fn check_scale_contig<T>(src: &[T], other: T, alpha: T, conjs: &[bool])
    where
        T: Element + PartialEq + core::fmt::Debug,
    {
        for offset in 0..8usize {
            for &conj_src in conjs {
                for &conj_d in conjs {
                    for use_nt in [false, true] {
                        let src = &src[offset..];
                        let mut dst = vec![T::zero(); src.len() + offset];
                        // SAFETY: `dst[offset..]` and `src` both hold `src.len()` elements.
                        unsafe {
                            let _used = scale_contig_store(
                                src.as_ptr(),
                                dst.as_mut_ptr().add(offset),
                                src.len(),
                                other,
                                alpha,
                                conj_src,
                                conj_d,
                                use_nt,
                            );
                            #[cfg(target_arch = "x86_64")]
                            if _used {
                                core::arch::x86_64::_mm_sfence();
                            }
                        }
                        for (x, got) in src.iter().zip(&dst[offset..]) {
                            let x = if conj_src { x.conj() } else { *x };
                            let val = x.mul(other).mul(alpha);
                            let want = if conj_d { val.conj() } else { val };
                            assert_eq!(*got, want, "offset {offset}, nt {use_nt}");
                        }
                    }
                }
            }
        }
    }

    /// Inner-axis extent is the fast-path guard: one element below
    /// `MIN_OUTER_INNER` stays on the packed driver (bitwise equal to
    /// `PlanConfig::packed`), while the threshold itself takes `outer_k1`
    /// and agrees with the packed reference.
    #[test]
    fn outer_k1_inner_extent_guard_border() {
        fn check_f64(m: usize, fast: bool) {
            let n = (MIN_OUTER_BYTES as usize).div_ceil(m * size_of::<f64>());
            let a: Vec<f64> = (0..m).map(|i| (i as f64) * 0.013 - 1.5).collect();
            let b: Vec<f64> = (0..n).map(|i| (i as f64) * -0.007 + 2.0).collect();
            let prob = Problem::from_labels(
                DType::F64,
                OperandSpec::new(LayoutSpec::new(&[m], &[1], 0).unwrap()),
                OperandSpec::new(LayoutSpec::new(&[n], &[1], 0).unwrap()),
                CSpec::Absent,
                OperandSpec::new(LayoutSpec::new(&[m, n], &[1, m as isize], 0).unwrap()),
                &Labels::new(&[0], &[1], &[0, 1]),
            )
            .unwrap();
            let mut cfg = PlanConfig::default();
            cfg.faer_limit.f64 = Some(1);
            if simd_supported::<f64>() {
                let pp = PackedPlan::from_problem(&prob, &cfg).unwrap();
                assert_eq!(
                    route::<f64>(&pp, &Exec::serial(), 1).is_some(),
                    fast,
                    "f64 inner extent {m}: route eligibility"
                );
            }
            let p_ref = Plan::<f64>::new(&prob, &PlanConfig::packed()).unwrap();
            let p_def = Plan::<f64>::new(&prob, &cfg).unwrap();
            let av = StridedView::new(&a, &[m], &[1], 0).unwrap();
            let bv = StridedView::new(&b, &[n], &[1], 0).unwrap();
            let mut d_ref = vec![0.0f64; m * n];
            let mut d_def = vec![0.0f64; m * n];
            p_ref
                .execute_into(
                    &mut Exec::serial(),
                    1.35,
                    &av,
                    &bv,
                    &mut StridedViewMut::new(&mut d_ref, &[m, n], &[1, m as isize], 0).unwrap(),
                )
                .unwrap();
            p_def
                .execute_into(
                    &mut Exec::serial(),
                    1.35,
                    &av,
                    &bv,
                    &mut StridedViewMut::new(&mut d_def, &[m, n], &[1, m as isize], 0).unwrap(),
                )
                .unwrap();
            if fast {
                let max_err = d_def
                    .iter()
                    .zip(&d_ref)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f64, f64::max);
                assert!(max_err < 1e-11, "f64 inner extent {m}: {max_err}");
            } else {
                assert_eq!(
                    d_def, d_ref,
                    "f64 inner extent {m} must match packed bitwise"
                );
            }
        }

        fn check_c64(m: usize, fast: bool) {
            let n = (MIN_OUTER_BYTES as usize).div_ceil(m * size_of::<Complex<f64>>());
            let a: Vec<Complex<f64>> = (0..m)
                .map(|i| Complex::new((i as f64) * 0.013 - 1.5, (i as f64) * 0.007 + 0.5))
                .collect();
            let b: Vec<Complex<f64>> = (0..n)
                .map(|i| Complex::new((i as f64) * -0.007 + 2.0, (i as f64) * 0.005 - 0.4))
                .collect();
            let prob = Problem::from_labels(
                DType::C64,
                OperandSpec::new(LayoutSpec::new(&[m], &[1], 0).unwrap()),
                OperandSpec::new(LayoutSpec::new(&[n], &[1], 0).unwrap()),
                CSpec::Absent,
                OperandSpec::new(LayoutSpec::new(&[m, n], &[1, m as isize], 0).unwrap()),
                &Labels::new(&[0], &[1], &[0, 1]),
            )
            .unwrap();
            let mut cfg = PlanConfig::default();
            cfg.faer_limit.c64 = Some(1);
            if simd_supported::<Complex<f64>>() {
                let pp = PackedPlan::from_problem(&prob, &cfg).unwrap();
                assert_eq!(
                    route::<Complex<f64>>(&pp, &Exec::serial(), 1).is_some(),
                    fast,
                    "c64 inner extent {m}: route eligibility"
                );
            }
            let p_ref = Plan::<Complex<f64>>::new(&prob, &PlanConfig::packed()).unwrap();
            let p_def = Plan::<Complex<f64>>::new(&prob, &cfg).unwrap();
            let av = StridedView::new(&a, &[m], &[1], 0).unwrap();
            let bv = StridedView::new(&b, &[n], &[1], 0).unwrap();
            let alpha = Complex::new(1.1, -0.3);
            let mut d_ref = vec![Complex::new(0.0, 0.0); m * n];
            let mut d_def = vec![Complex::new(0.0, 0.0); m * n];
            p_ref
                .execute_into(
                    &mut Exec::serial(),
                    alpha,
                    &av,
                    &bv,
                    &mut StridedViewMut::new(&mut d_ref, &[m, n], &[1, m as isize], 0).unwrap(),
                )
                .unwrap();
            p_def
                .execute_into(
                    &mut Exec::serial(),
                    alpha,
                    &av,
                    &bv,
                    &mut StridedViewMut::new(&mut d_def, &[m, n], &[1, m as isize], 0).unwrap(),
                )
                .unwrap();
            if fast {
                let max_err = d_def
                    .iter()
                    .zip(&d_ref)
                    .map(|(x, y)| (*x - *y).norm())
                    .fold(0.0f64, f64::max);
                assert!(max_err < 1e-11, "c64 inner extent {m}: {max_err}");
            } else {
                assert_eq!(
                    d_def, d_ref,
                    "c64 inner extent {m} must match packed bitwise"
                );
            }
        }

        check_f64(MIN_OUTER_INNER - 1, false);
        check_f64(MIN_OUTER_INNER, true);
        check_c64(MIN_OUTER_INNER - 1, false);
        check_c64(MIN_OUTER_INNER, true);
    }

    /// Non-temporal stores are chosen only above the minimum streaming volume
    /// and above the L3 capacity of the active threads' cores. Both sides of
    /// the border produce the same values.
    #[test]
    fn outer_k1_nt_store_rule_border() {
        let mut h = tcontract_kernel::blocking::BUILTIN;
        h.l3 = Some(tcontract_kernel::blocking::CacheLevel {
            level: 3,
            size: 32 * 1024 * 1024,
            line: 64,
            ways: 16,
            sets: 32 * 1024 * 1024 / (64 * 16),
            shared_by: 8,
        });
        // 8 workers in one 32 MiB L3 domain: 32 MiB fits, 64 MiB exceeds it.
        assert!(!nt_store_allowed_with(32 * 1024 * 1024, 8, &h));
        assert!(nt_store_allowed_with(NT_STORE_MIN_BYTES, 8, &h));

        // Small L3: the minimum streaming volume is the border.
        let mut small = h;
        small.l3.as_mut().unwrap().size = 8 * 1024 * 1024;
        assert!(!nt_store_allowed_with(NT_STORE_MIN_BYTES - 1, 8, &small));
        assert!(nt_store_allowed_with(NT_STORE_MIN_BYTES, 8, &small));

        // Equal to the L3 capacity fits; one byte over streams.
        let mut exact = h;
        exact.l3.as_mut().unwrap().size = NT_STORE_MIN_BYTES as usize;
        assert!(!nt_store_allowed_with(NT_STORE_MIN_BYTES, 8, &exact));
        assert!(nt_store_allowed_with(NT_STORE_MIN_BYTES + 1, 8, &exact));

        // Spanning two 32 MiB domains counts both domains' capacity.
        let mut chiplet = h;
        chiplet.l3.as_mut().unwrap().shared_by = 4;
        assert!(!nt_store_allowed_with(NT_STORE_MIN_BYTES, 8, &chiplet));
        assert!(nt_store_allowed_with(NT_STORE_MIN_BYTES + 1, 8, &chiplet));

        // The border decision drives the store body; both sides match scalar.
        let src: Vec<f64> = (0..45).map(|i| (i as f64) * 0.13 - 2.0).collect();
        let want: Vec<f64> = src.iter().map(|x| *x * 0.8 * -1.3).collect();
        for (bytes, expected_nt) in [(NT_STORE_MIN_BYTES - 1, false), (NT_STORE_MIN_BYTES, true)] {
            let use_nt = nt_store_allowed_with(bytes, 8, &small);
            assert_eq!(use_nt, expected_nt);
            let mut dst = vec![0.0f64; src.len()];
            // SAFETY: `src` and `dst` hold `src.len()` elements.
            let used = unsafe {
                let used = scale_contig_store(
                    src.as_ptr(),
                    dst.as_mut_ptr(),
                    src.len(),
                    0.8,
                    -1.3,
                    false,
                    false,
                    use_nt,
                );
                #[cfg(target_arch = "x86_64")]
                if used {
                    core::arch::x86_64::_mm_sfence();
                }
                used
            };
            assert_eq!(used, expected_nt && simd_supported::<f64>());
            assert_eq!(dst, want);
        }
    }

    #[test]
    fn scale_contig_prefix_body_and_tail_exact() {
        let c = Complex::new;
        let re: Vec<f64> = (0..45).map(|i| (i as f64) * 0.13 - 2.0).collect();
        let src: Vec<Complex<f64>> = re.iter().map(|&x| c(x, 1.0 - 0.7 * x)).collect();
        check_scale_contig(&re, 0.8, -1.3, &[false]);
        check_scale_contig(&src, c(0.8, -1.3), c(-0.7, 0.45), &[false, true]);

        // `other * alpha` is not representable, the results are.
        let (tiny, huge) = (f64::MIN_POSITIVE, 2.0f64.powi(1023));
        check_scale_contig(&[tiny; 45], huge, 2.0, &[false]);
        check_scale_contig(
            &[c(0.0, tiny); 45],
            c(huge, 0.0),
            c(0.0, 2.0),
            &[false, true],
        );
    }
}
