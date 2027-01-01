//! Copy-free direct Tensor-GEMV execution path for `(m == 1) ^ (n == 1)` contractions.
//!
//! When one free index group has extent 1 and the other has extent `M > 1`, the
//! five-loop packed GEMM driver packs the entire `M x K` 2D operand into `Ap`
//! (splitting complex storage into planar format and rewriting hundreds of MiB)
//! only to consume it once against a single vector (`N = 1`), and synchronizes
//! across K-slab barriers on multi-threaded runs.
//!
//! This module bypasses 2D packing completely:
//! - Orient the operands so `X` is the `M x K` matrix (`M > 1`) and `y` is the
//!   length-`K` vector.
//! - If `X` has unit stride along its leading `M` run (`x_m.run_structure()`),
//!   run an L1-blocked 4-way `k`-unrolled **AXPY** traversal streaming `X` once.
//! - Else if `X` has unit stride along its leading `K` run (`x_k.run_structure()`),
//!   gather only a stack-resident `K` slab of the 1D vector `y` (borrowing `y`
//!   directly when unit-stride and unconjugated) and run a 4-row **DOT**
//!   traversal streaming `X` once.
//! - Otherwise run a stack-buffered general scatter GEMV.
//! - Parallelize barrier-free via `exec.token().fork(...)` over `batch` or `M`.
//!   Every output element is summed in the exact serial `k` order, so multi-threaded
//!   execution is bitwise identical to single-threaded execution and allocates zero
//!   heap memory in steady state.

#[cfg(target_arch = "x86_64")]
use core::any::TypeId;
use core::mem::size_of;

#[cfg(any(target_arch = "x86_64", test))]
use num_complex::Complex;
use tcontract_exec::{BatchStrategy, Exec};
use tcontract_kernel::scatter::{ScatterCursor, ScatterMap};
use tcontract_kernel::Element;

use crate::plan::{PackedPlan, PackedRoute};

/// L1 block length along `M` for AXPY mode (`256 * 16 B = 4 KiB` for `c64`).
const M_AXPY_BLK: usize = 256;
/// Stack slab length along `K` for AXPY mode.
const K_AXPY_BLK: usize = 256;
/// L1 panel length along `M` for DOT mode (`256 * 16 B = 4 KiB` for `c64`).
const M_DOT_BLK: usize = 256;
/// Stack slab length along `K` for DOT mode (`1024 * 16 B = 16 KiB` for `c64`,
/// fits comfortably in L1d alongside 4 streaming rows of `X`).
const K_DOT_BLK: usize = 1024;
/// Minimum contiguous unit-stride run length along `M` (AXPY) or `K` (DOT)
/// required to amortize scatter fills and sustain AVX-512F throughput.
const MIN_UNIT_RUN: usize = 16;
/// Streaming rate policy (bytes/ns per core) used to choose thread width via
/// `exec.width_for`, matching `strategy::inner_product`.
const BYTES_PER_NS: f64 = 24.0;

#[cfg(target_arch = "x86_64")]
#[inline]
fn have_avx512f() -> bool {
    use std::sync::OnceLock;
    static YES: OnceLock<bool> = OnceLock::new();
    *YES.get_or_init(|| std::is_x86_feature_detected!("avx512f"))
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

/// Shared raw pointers for barrier-free parallel GEMV lanes.
#[derive(Clone, Copy)]
struct GemvPtrs<T> {
    x: *const T,
    y: *const T,
    c: *const T,
    d: *mut T,
}

// SAFETY: lanes read immutable `x`, `y`, `c` and write disjoint injective output
// regions of `d` (partitioned either by batch item or by output index `m`).
unsafe impl<T: Send> Send for GemvPtrs<T> {}
unsafe impl<T: Send> Sync for GemvPtrs<T> {}

/// Normalized GEMV view: `X` is `m x k` (`m > 1`), `y` is `k`, `D` is `m`.
struct GemvView<'a, T: Element> {
    m: usize,
    k: usize,
    batch: usize,
    xm: &'a ScatterMap,
    xk: &'a ScatterMap,
    yk: &'a ScatterMap,
    cm: &'a ScatterMap,
    dm: &'a ScatterMap,
    hx: &'a ScatterMap,
    hy: &'a ScatterMap,
    hc: &'a ScatterMap,
    hd: &'a ScatterMap,
    conj_x: bool,
    conj_y: bool,
    conj_c: bool,
    conj_d: bool,
    alpha: T,
    beta: T,
    xm_run: Option<(usize, i64)>,
    xk_run: Option<(usize, i64)>,
    yk_run: Option<(usize, i64)>,
    dm_run: Option<(usize, i64)>,
}

struct GemvDispatch {
    swap: bool,
    use_axpy: bool,
    kind: PackedRoute,
    lanes: usize,
    chunk: usize,
}

fn plan_dispatch<T: Element>(
    plan: &PackedPlan,
    exec: &Exec<'_>,
    budget: usize,
) -> Option<GemvDispatch> {
    if !simd_supported::<T>() {
        return None;
    }
    let strategy = exec.batch_policy().strategy;
    if !matches!(strategy, BatchStrategy::Auto | BatchStrategy::Sequential) {
        return None;
    }
    let m_a = plan.a_m.len();
    let n_b = plan.b_n.len();
    if !((m_a == 1) ^ (n_b == 1)) {
        return None;
    }
    let swap = m_a == 1;
    let (xm, xk) = if swap {
        (&plan.b_n, &plan.b_k)
    } else {
        (&plan.a_m, &plan.a_k)
    };
    let m = xm.len();
    let k = xk.len();
    let xm_run = xm.run_structure();
    let xk_run = xk.run_structure();
    // Require a contiguous SIMD-friendly unit run along `M` (AXPY) or `K` (DOT).
    // Decline fragmented short `M` runs on deep `K` (which would repeatedly
    // re-gather `y` and refill scatter windows) and decline fully strided shapes
    // (which the packed driver handles with AVX-512 micro-kernels).
    let use_axpy = xm_run.is_some_and(|(len, s)| {
        s == 1 && len >= MIN_UNIT_RUN && !(len < 32 && k > 512 && m > len.saturating_mul(64))
    });
    let use_dot = !use_axpy && xk_run.is_some_and(|(len, s)| s == 1 && len >= MIN_UNIT_RUN);
    if !use_axpy && !use_dot {
        return None;
    }

    let batch = plan.stats.batch;
    let width = if matches!(strategy, BatchStrategy::Sequential) {
        1
    } else {
        let bytes = (batch as f64) * (m as f64) * (k as f64) * (size_of::<T>() as f64);
        let serial_ns = bytes / BYTES_PER_NS;
        exec.width_for(serial_ns, 1).min(budget.max(1))
    };

    let (kind, lanes, chunk) = if width <= 1 {
        (PackedRoute::Serial, 1, m)
    } else if batch >= width {
        (PackedRoute::BatchLanes, width.min(batch), m)
    } else {
        // Align thread chunks along `M` to 64-byte cache-line multiples to
        // eliminate false sharing at thread boundaries on `D`.
        let align = (64 / size_of::<T>()).max(1);
        let chunk = m.div_ceil(width).next_multiple_of(align);
        let lanes = m.div_ceil(chunk);
        if lanes <= 1 {
            (PackedRoute::Serial, 1, m)
        } else {
            (PackedRoute::Cells, lanes, chunk)
        }
    };

    Some(GemvDispatch {
        swap,
        use_axpy,
        kind,
        lanes,
        chunk,
    })
}

/// Pure route query mirroring [`try_execute_gemv`] at `budget` slots of `exec`.
pub(crate) fn route<T: Element>(
    plan: &PackedPlan,
    exec: &Exec<'_>,
    budget: usize,
) -> Option<(PackedRoute, usize)> {
    let disp = plan_dispatch::<T>(plan, exec, budget)?;
    Some((disp.kind, disp.lanes))
}

/// Try to execute a validated `(m == 1) ^ (n == 1)` contraction directly
/// without 2D packing.
///
/// Returns `true` when SIMD and contiguity preconditions hold and the
/// contraction was executed; returns `false` so the caller falls back cleanly
/// to the five-loop packed driver (avoiding scalar hijacks on unsupported
/// dtypes, strided operands, or fragmented short runs).
///
/// # Safety
/// Same pointer validity, non-aliasing, and `beta == 0` contracts as
/// [`super::execute_packed`].
pub(crate) unsafe fn try_execute_gemv<T: Element>(
    plan: &PackedPlan,
    exec: &mut Exec<'_>,
    alpha: T,
    a: *const T,
    b: *const T,
    beta: T,
    c: *const T,
    d: *mut T,
) -> bool {
    let Some(disp) = plan_dispatch::<T>(plan, exec, exec.budget()) else {
        return false;
    };

    let (x_ptr, y_ptr, xm, xk, yk, cm, dm, hx, hy, conj_x, conj_y) = if disp.swap {
        (
            b,
            a,
            &plan.b_n,
            &plan.b_k,
            &plan.a_k,
            &plan.c_n,
            &plan.d_n,
            &plan.h_b,
            &plan.h_a,
            plan.conj_b,
            plan.conj_a,
        )
    } else {
        (
            a,
            b,
            &plan.a_m,
            &plan.a_k,
            &plan.b_k,
            &plan.c_m,
            &plan.d_m,
            &plan.h_a,
            &plan.h_b,
            plan.conj_a,
            plan.conj_b,
        )
    };
    let m = xm.len();
    let k = xk.len();
    let use_axpy = disp.use_axpy;

    let (c_ptr, hc) = if beta == T::zero() {
        (d.cast_const(), &plan.h_d)
    } else {
        (c, &plan.h_c)
    };

    let view = GemvView {
        m,
        k,
        batch: plan.stats.batch,
        xm,
        xk,
        yk,
        cm,
        dm,
        hx,
        hy,
        hc,
        hd: &plan.h_d,
        conj_x,
        conj_y,
        conj_c: plan.conj_c,
        conj_d: plan.conj_d,
        alpha,
        beta,
        xm_run: xm.run_structure(),
        xk_run: xk.run_structure(),
        yk_run: yk.run_structure(),
        dm_run: dm.run_structure(),
    };
    let ptrs = GemvPtrs {
        x: x_ptr,
        y: y_ptr,
        c: c_ptr,
        d,
    };

    match disp.kind {
        PackedRoute::Serial => {
            // SAFETY: validated bounds and exclusive `d`.
            unsafe { run_batches(&view, ptrs, 0..view.batch, 0..view.m, use_axpy) };
        }
        PackedRoute::BatchLanes => {
            let lanes = disp.lanes;
            let batch = view.batch;
            let m = view.m;
            let vref = &view;
            exec.token().fork(lanes, |lane, _| {
                let b0 = lane * batch / lanes;
                let b1 = (lane + 1) * batch / lanes;
                // SAFETY: disjoint batch items write disjoint regions of `d`.
                unsafe { run_batches(vref, ptrs, b0..b1, 0..m, use_axpy) };
            });
        }
        PackedRoute::Cells => {
            let lanes = disp.lanes;
            let chunk = disp.chunk;
            let batch = view.batch;
            let m = view.m;
            let vref = &view;
            exec.token().fork(lanes, |lane, _| {
                let m0 = lane * chunk;
                let m1 = (m0 + chunk).min(m);
                if m0 < m1 {
                    // SAFETY: disjoint output index ranges `m0..m1` on injective `d`.
                    unsafe { run_batches(vref, ptrs, 0..batch, m0..m1, use_axpy) };
                }
            });
        }
        PackedRoute::Spmd => unreachable!("gemv never selects barrier-bearing Spmd"),
    }
    true
}

/// Run batch items `batches` on output indices `m_range`.
unsafe fn run_batches<T: Element>(
    v: &GemvView<'_, T>,
    ptrs: GemvPtrs<T>,
    batches: core::ops::Range<usize>,
    m_range: core::ops::Range<usize>,
    use_axpy: bool,
) {
    if batches.is_empty() || m_range.is_empty() {
        return;
    }

    if v.batch <= 1 {
        if use_axpy {
            // SAFETY: caller validated pointers, non-aliasing, and `m_range` bounds.
            unsafe { run_axpy(v, ptrs.x, ptrs.y, ptrs.c, ptrs.d, m_range) };
        } else {
            // SAFETY: caller validated pointers, non-aliasing, and `m_range` bounds.
            unsafe { run_dot(v, ptrs.x, ptrs.y, ptrs.c, ptrs.d, m_range) };
        }
        return;
    }

    let mut cur_x: ScatterCursor<'_> = v.hx.cursor(batches.start);
    let mut cur_y: ScatterCursor<'_> = v.hy.cursor(batches.start);
    let mut cur_c: ScatterCursor<'_> = v.hc.cursor(batches.start);
    let mut cur_d: ScatterCursor<'_> = v.hd.cursor(batches.start);
    for _ in batches {
        let xh = ptrs.x.offset(cur_x.offset() as isize);
        let yh = ptrs.y.offset(cur_y.offset() as isize);
        let ch = ptrs.c.offset(cur_c.offset() as isize);
        let dh = ptrs.d.offset(cur_d.offset() as isize);
        if use_axpy {
            // SAFETY: each batch item `(xh, yh, ch, dh)` lies within validated operand spans.
            unsafe { run_axpy(v, xh, yh, ch, dh, m_range.clone()) };
        } else {
            // SAFETY: each batch item `(xh, yh, ch, dh)` lies within validated operand spans.
            unsafe { run_dot(v, xh, yh, ch, dh, m_range.clone()) };
        }
        cur_x.advance();
        cur_y.advance();
        cur_c.advance();
        cur_d.advance();
    }
}

/// Write finished accumulators `acc[0..mlen]` into `D[m0..m0+mlen]` applying
/// `alpha`, `beta`, `conj_c`, `conj_d`.
#[inline]
unsafe fn emit_slice<T: Element>(
    v: &GemvView<'_, T>,
    c_base: *const T,
    d_base: *mut T,
    m0: usize,
    acc: &[T],
) {
    let mlen = acc.len();
    let beta_zero = v.beta == T::zero();
    let alpha_one = v.alpha == T::one();
    let conj_d = v.conj_d && T::IS_COMPLEX;
    let conj_c = v.conj_c && T::IS_COMPLEX && !beta_zero;

    let d_contig = v
        .dm_run
        .is_some_and(|(rl, ds)| ds == 1 && (m0 / rl) == ((m0 + mlen - 1) / rl));

    if beta_zero && d_contig {
        let d_ptr = d_base.offset(v.dm.at(m0) as isize);
        let dst = core::slice::from_raw_parts_mut(d_ptr, mlen);
        if alpha_one && !conj_d {
            dst.copy_from_slice(acc);
        } else if alpha_one {
            for (o, &s) in dst.iter_mut().zip(acc) {
                *o = s.conj();
            }
        } else if !conj_d {
            let a = v.alpha;
            for (o, &s) in dst.iter_mut().zip(acc) {
                *o = s.mul(a);
            }
        } else {
            let a = v.alpha;
            for (o, &s) in dst.iter_mut().zip(acc) {
                *o = s.mul(a).conj();
            }
        }
        return;
    }

    let mut dm_off = [0i64; M_AXPY_BLK];
    let mut cm_off = [0i64; M_AXPY_BLK];
    v.dm.fill(m0, &mut dm_off[..mlen]);
    if !beta_zero {
        v.cm.fill(m0, &mut cm_off[..mlen]);
    }
    let alpha = v.alpha;
    let beta = v.beta;
    for j in 0..mlen {
        let mut val = if alpha_one { acc[j] } else { acc[j].mul(alpha) };
        if !beta_zero {
            let mut cv = *c_base.offset(cm_off[j] as isize);
            if conj_c {
                cv = cv.conj();
            }
            val = val.add(cv.mul(beta));
        }
        if conj_d {
            val = val.conj();
        }
        *d_base.offset(dm_off[j] as isize) = val;
    }
}

/// AXPY traversal: `X` has unit stride along `M` in runs of `run_len`.
unsafe fn run_axpy<T: Element>(
    v: &GemvView<'_, T>,
    x_base: *const T,
    y_base: *const T,
    c_base: *const T,
    d_base: *mut T,
    m_range: core::ops::Range<usize>,
) {
    let (run_len, _) = v.xm_run.expect("AXPY requires unit-stride xm_run");
    let conj_x = v.conj_x && T::IS_COMPLEX;
    let conj_y = v.conj_y && T::IS_COMPLEX;
    let k = v.k;

    let mut acc_buf = [T::zero(); M_AXPY_BLK];
    let mut xk_buf = [0i64; K_AXPY_BLK];
    let mut yk_buf = [0i64; K_AXPY_BLK];
    let mut yp_buf = [T::zero(); K_AXPY_BLK];

    let mut m0 = m_range.start;
    while m0 < m_range.end {
        let next_run = (m0 / run_len + 1) * run_len;
        let mlen = M_AXPY_BLK.min(m_range.end - m0).min(next_run - m0);
        let acc = &mut acc_buf[..mlen];
        acc.fill(T::zero());
        let x_m0 = x_base.offset(v.xm.at(m0) as isize);

        let mut k0 = 0usize;
        while k0 < k {
            let klen = K_AXPY_BLK.min(k - k0);
            let xk = &mut xk_buf[..klen];
            let yk = &mut yk_buf[..klen];
            let yp = &mut yp_buf[..klen];
            v.xk.fill(k0, xk);
            v.yk.fill(k0, yk);
            if conj_y {
                for p in 0..klen {
                    yp[p] = (*y_base.offset(yk[p] as isize)).conj();
                }
            } else {
                for p in 0..klen {
                    yp[p] = *y_base.offset(yk[p] as isize);
                }
            }

            let mut p = 0usize;
            while p + 4 <= klen {
                let x0 = x_m0.offset(xk[p] as isize);
                let x1 = x_m0.offset(xk[p + 1] as isize);
                let x2 = x_m0.offset(xk[p + 2] as isize);
                let x3 = x_m0.offset(xk[p + 3] as isize);
                axpy4::<T>(
                    acc,
                    x0,
                    x1,
                    x2,
                    x3,
                    [yp[p], yp[p + 1], yp[p + 2], yp[p + 3]],
                    conj_x,
                );
                p += 4;
            }
            while p < klen {
                let xp = x_m0.offset(xk[p] as isize);
                axpy1::<T>(acc, xp, yp[p], conj_x);
                p += 1;
            }
            k0 += klen;
        }
        emit_slice(v, c_base, d_base, m0, acc);
        m0 += mlen;
    }
}

/// 4-row blocked DOT traversal: `X` has unit stride along `K` in runs of `k_run_len`.
unsafe fn run_dot<T: Element>(
    v: &GemvView<'_, T>,
    x_base: *const T,
    y_base: *const T,
    c_base: *const T,
    d_base: *mut T,
    m_range: core::ops::Range<usize>,
) {
    let (k_run_len, _) = v.xk_run.expect("DOT requires unit-stride xk_run");
    let conj_x = v.conj_x && T::IS_COMPLEX;
    let conj_y = v.conj_y && T::IS_COMPLEX;
    let k = v.k;

    let mut acc_buf = [T::zero(); M_DOT_BLK];
    let mut xm_buf = [0i64; M_DOT_BLK];
    let mut yk_buf = [0i64; K_DOT_BLK];
    let mut yp_buf = [T::zero(); K_DOT_BLK];

    let mut m0 = m_range.start;
    while m0 < m_range.end {
        let mlen = M_DOT_BLK.min(m_range.end - m0);
        let acc = &mut acc_buf[..mlen];
        acc.fill(T::zero());
        let xm = &mut xm_buf[..mlen];
        v.xm.fill(m0, xm);

        let mut k0 = 0usize;
        while k0 < k {
            let next_krun = (k0 / k_run_len + 1) * k_run_len;
            let klen = K_DOT_BLK.min(k - k0).min(next_krun - k0);
            let xk0 = v.xk.at(k0);

            let y_direct = !conj_y
                && v.yk_run
                    .is_some_and(|(yl, ys)| ys == 1 && (k0 / yl) == ((k0 + klen - 1) / yl));
            let y_slice: &[T] = if y_direct {
                let yp = y_base.offset(v.yk.at(k0) as isize);
                core::slice::from_raw_parts(yp, klen)
            } else {
                let yk = &mut yk_buf[..klen];
                let yp = &mut yp_buf[..klen];
                v.yk.fill(k0, yk);
                if conj_y {
                    for j in 0..klen {
                        yp[j] = (*y_base.offset(yk[j] as isize)).conj();
                    }
                } else {
                    for j in 0..klen {
                        yp[j] = *y_base.offset(yk[j] as isize);
                    }
                }
                yp
            };

            let mut r = 0usize;
            while r + 4 <= mlen {
                let r0 = x_base.offset((xm[r] + xk0) as isize);
                let r1 = x_base.offset((xm[r + 1] + xk0) as isize);
                let r2 = x_base.offset((xm[r + 2] + xk0) as isize);
                let r3 = x_base.offset((xm[r + 3] + xk0) as isize);
                let [s0, s1, s2, s3] = dot4::<T>(r0, r1, r2, r3, y_slice, conj_x);
                acc[r] = acc[r].add(s0);
                acc[r + 1] = acc[r + 1].add(s1);
                acc[r + 2] = acc[r + 2].add(s2);
                acc[r + 3] = acc[r + 3].add(s3);
                r += 4;
            }
            while r < mlen {
                let rr = x_base.offset((xm[r] + xk0) as isize);
                let sr = dot1::<T>(rr, y_slice, conj_x);
                acc[r] = acc[r].add(sr);
                r += 1;
            }
            k0 += klen;
        }
        emit_slice(v, c_base, d_base, m0, acc);
        m0 += mlen;
    }
}

// ---------------------------------------------------------------------------
// Inner kernels (generic + AVX-512F specializations for Complex<f64> and f64)
// ---------------------------------------------------------------------------

#[inline(always)]
unsafe fn axpy4<T: Element>(
    acc: &mut [T],
    x0: *const T,
    x1: *const T,
    x2: *const T,
    x3: *const T,
    ys: [T; 4],
    conj_x: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() && have_avx512f() {
        // INVARIANT: `TypeId` proves `T == Complex<f64>`; `have_avx512f()` checked AVX-512F.
        let acc_c =
            core::slice::from_raw_parts_mut(acc.as_mut_ptr() as *mut Complex<f64>, acc.len());
        let ys_c = [
            *(&ys[0] as *const T as *const Complex<f64>),
            *(&ys[1] as *const T as *const Complex<f64>),
            *(&ys[2] as *const T as *const Complex<f64>),
            *(&ys[3] as *const T as *const Complex<f64>),
        ];
        axpy4_c64_avx512(
            acc_c,
            x0 as *const Complex<f64>,
            x1 as *const Complex<f64>,
            x2 as *const Complex<f64>,
            x3 as *const Complex<f64>,
            ys_c,
            conj_x,
        );
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<f64>() && have_avx512f() {
        let acc_f = core::slice::from_raw_parts_mut(acc.as_mut_ptr() as *mut f64, acc.len());
        let ys_f = [
            *(&ys[0] as *const T as *const f64),
            *(&ys[1] as *const T as *const f64),
            *(&ys[2] as *const T as *const f64),
            *(&ys[3] as *const T as *const f64),
        ];
        axpy4_f64_avx512(
            acc_f,
            x0 as *const f64,
            x1 as *const f64,
            x2 as *const f64,
            x3 as *const f64,
            ys_f,
        );
        return;
    }

    let n = acc.len();
    let s0 = core::slice::from_raw_parts(x0, n);
    let s1 = core::slice::from_raw_parts(x1, n);
    let s2 = core::slice::from_raw_parts(x2, n);
    let s3 = core::slice::from_raw_parts(x3, n);
    let [y0, y1, y2, y3] = ys;
    if conj_x {
        for j in 0..n {
            let mut a = acc[j];
            a = a.add(s0[j].conj().mul(y0));
            a = a.add(s1[j].conj().mul(y1));
            a = a.add(s2[j].conj().mul(y2));
            a = a.add(s3[j].conj().mul(y3));
            acc[j] = a;
        }
    } else {
        for j in 0..n {
            let mut a = acc[j];
            a = a.add(s0[j].mul(y0));
            a = a.add(s1[j].mul(y1));
            a = a.add(s2[j].mul(y2));
            a = a.add(s3[j].mul(y3));
            acc[j] = a;
        }
    }
}

#[inline(always)]
unsafe fn axpy1<T: Element>(acc: &mut [T], xp: *const T, y: T, conj_x: bool) {
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() && have_avx512f() {
        let acc_c =
            core::slice::from_raw_parts_mut(acc.as_mut_ptr() as *mut Complex<f64>, acc.len());
        let y_c = *(&y as *const T as *const Complex<f64>);
        axpy1_c64_avx512(acc_c, xp as *const Complex<f64>, y_c, conj_x);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<f64>() && have_avx512f() {
        let acc_f = core::slice::from_raw_parts_mut(acc.as_mut_ptr() as *mut f64, acc.len());
        let y_f = *(&y as *const T as *const f64);
        axpy1_f64_avx512(acc_f, xp as *const f64, y_f);
        return;
    }
    let n = acc.len();
    let sx = core::slice::from_raw_parts(xp, n);
    if conj_x {
        for j in 0..n {
            acc[j] = acc[j].add(sx[j].conj().mul(y));
        }
    } else {
        for j in 0..n {
            acc[j] = acc[j].add(sx[j].mul(y));
        }
    }
}

#[inline(always)]
unsafe fn dot4<T: Element>(
    r0: *const T,
    r1: *const T,
    r2: *const T,
    r3: *const T,
    y: &[T],
    conj_x: bool,
) -> [T; 4] {
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() && have_avx512f() {
        let y_c = core::slice::from_raw_parts(y.as_ptr() as *const Complex<f64>, y.len());
        let out = dot4_c64_avx512(
            r0 as *const Complex<f64>,
            r1 as *const Complex<f64>,
            r2 as *const Complex<f64>,
            r3 as *const Complex<f64>,
            y_c,
            conj_x,
        );
        return [
            *(&out[0] as *const Complex<f64> as *const T),
            *(&out[1] as *const Complex<f64> as *const T),
            *(&out[2] as *const Complex<f64> as *const T),
            *(&out[3] as *const Complex<f64> as *const T),
        ];
    }
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<f64>() && have_avx512f() {
        let y_f = core::slice::from_raw_parts(y.as_ptr() as *const f64, y.len());
        let out = dot4_f64_avx512(
            r0 as *const f64,
            r1 as *const f64,
            r2 as *const f64,
            r3 as *const f64,
            y_f,
        );
        return [
            *(&out[0] as *const f64 as *const T),
            *(&out[1] as *const f64 as *const T),
            *(&out[2] as *const f64 as *const T),
            *(&out[3] as *const f64 as *const T),
        ];
    }

    let n = y.len();
    let s0 = core::slice::from_raw_parts(r0, n);
    let s1 = core::slice::from_raw_parts(r1, n);
    let s2 = core::slice::from_raw_parts(r2, n);
    let s3 = core::slice::from_raw_parts(r3, n);
    let (mut a0, mut a1, mut a2, mut a3) = (T::zero(), T::zero(), T::zero(), T::zero());
    if conj_x {
        for j in 0..n {
            let yj = y[j];
            a0 = a0.add(s0[j].conj().mul(yj));
            a1 = a1.add(s1[j].conj().mul(yj));
            a2 = a2.add(s2[j].conj().mul(yj));
            a3 = a3.add(s3[j].conj().mul(yj));
        }
    } else {
        for j in 0..n {
            let yj = y[j];
            a0 = a0.add(s0[j].mul(yj));
            a1 = a1.add(s1[j].mul(yj));
            a2 = a2.add(s2[j].mul(yj));
            a3 = a3.add(s3[j].mul(yj));
        }
    }
    [a0, a1, a2, a3]
}

#[inline(always)]
unsafe fn dot1<T: Element>(rr: *const T, y: &[T], conj_x: bool) -> T {
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() && have_avx512f() {
        let y_c = core::slice::from_raw_parts(y.as_ptr() as *const Complex<f64>, y.len());
        let out = dot1_c64_avx512(rr as *const Complex<f64>, y_c, conj_x);
        return *(&out as *const Complex<f64> as *const T);
    }
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<f64>() && have_avx512f() {
        let y_f = core::slice::from_raw_parts(y.as_ptr() as *const f64, y.len());
        let out = dot1_f64_avx512(rr as *const f64, y_f);
        return *(&out as *const f64 as *const T);
    }
    let n = y.len();
    let sr = core::slice::from_raw_parts(rr, n);
    let mut a = T::zero();
    if conj_x {
        for j in 0..n {
            a = a.add(sr[j].conj().mul(y[j]));
        }
    } else {
        for j in 0..n {
            a = a.add(sr[j].mul(y[j]));
        }
    }
    a
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn axpy4_c64_avx512(
    acc: &mut [Complex<f64>],
    x0: *const Complex<f64>,
    x1: *const Complex<f64>,
    x2: *const Complex<f64>,
    x3: *const Complex<f64>,
    ys: [Complex<f64>; 4],
    conj_x: bool,
) {
    use core::arch::x86_64::*;

    let make_pair = |y: Complex<f64>| -> (__m512d, __m512d) {
        if conj_x {
            (
                _mm512_set_pd(-y.re, y.re, -y.re, y.re, -y.re, y.re, -y.re, y.re),
                _mm512_set1_pd(y.im),
            )
        } else {
            (
                _mm512_set1_pd(y.re),
                _mm512_set_pd(y.im, -y.im, y.im, -y.im, y.im, -y.im, y.im, -y.im),
            )
        }
    };
    let (yr0, yi0) = make_pair(ys[0]);
    let (yr1, yi1) = make_pair(ys[1]);
    let (yr2, yi2) = make_pair(ys[2]);
    let (yr3, yi3) = make_pair(ys[3]);

    let n = acc.len();
    let ap = acc.as_mut_ptr() as *mut f64;
    let p0 = x0 as *const f64;
    let p1 = x1 as *const f64;
    let p2 = x2 as *const f64;
    let p3 = x3 as *const f64;

    let mut j = 0usize;
    while j + 4 <= n {
        let off = 2 * j;
        let mut a = _mm512_loadu_pd(ap.add(off));

        let v0 = _mm512_loadu_pd(p0.add(off));
        let s0 = _mm512_permute_pd::<0b01010101>(v0);
        a = _mm512_fmadd_pd(v0, yr0, a);
        a = _mm512_fmadd_pd(s0, yi0, a);

        let v1 = _mm512_loadu_pd(p1.add(off));
        let s1 = _mm512_permute_pd::<0b01010101>(v1);
        a = _mm512_fmadd_pd(v1, yr1, a);
        a = _mm512_fmadd_pd(s1, yi1, a);

        let v2 = _mm512_loadu_pd(p2.add(off));
        let s2 = _mm512_permute_pd::<0b01010101>(v2);
        a = _mm512_fmadd_pd(v2, yr2, a);
        a = _mm512_fmadd_pd(s2, yi2, a);

        let v3 = _mm512_loadu_pd(p3.add(off));
        let s3 = _mm512_permute_pd::<0b01010101>(v3);
        a = _mm512_fmadd_pd(v3, yr3, a);
        a = _mm512_fmadd_pd(s3, yi3, a);

        _mm512_storeu_pd(ap.add(off), a);
        j += 4;
    }
    // Masked AVX-512F tail executes the exact same lane-wise FMA sequence as
    // the full vector loop, so worker cuts inside an odd-length input run stay
    // bitwise identical to single-threaded execution.
    let rem = n - j;
    if rem > 0 {
        let off = 2 * j;
        let mask: __mmask8 = (1u8 << (2 * rem)) - 1;
        let mut a = _mm512_maskz_loadu_pd(mask, ap.add(off));

        let v0 = _mm512_maskz_loadu_pd(mask, p0.add(off));
        let s0 = _mm512_permute_pd::<0b01010101>(v0);
        a = _mm512_fmadd_pd(v0, yr0, a);
        a = _mm512_fmadd_pd(s0, yi0, a);

        let v1 = _mm512_maskz_loadu_pd(mask, p1.add(off));
        let s1 = _mm512_permute_pd::<0b01010101>(v1);
        a = _mm512_fmadd_pd(v1, yr1, a);
        a = _mm512_fmadd_pd(s1, yi1, a);

        let v2 = _mm512_maskz_loadu_pd(mask, p2.add(off));
        let s2 = _mm512_permute_pd::<0b01010101>(v2);
        a = _mm512_fmadd_pd(v2, yr2, a);
        a = _mm512_fmadd_pd(s2, yi2, a);

        let v3 = _mm512_maskz_loadu_pd(mask, p3.add(off));
        let s3 = _mm512_permute_pd::<0b01010101>(v3);
        a = _mm512_fmadd_pd(v3, yr3, a);
        a = _mm512_fmadd_pd(s3, yi3, a);

        _mm512_mask_storeu_pd(ap.add(off), mask, a);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn axpy1_c64_avx512(
    acc: &mut [Complex<f64>],
    xp: *const Complex<f64>,
    y: Complex<f64>,
    conj_x: bool,
) {
    use core::arch::x86_64::*;

    let (yr, yi) = if conj_x {
        (
            _mm512_set_pd(-y.re, y.re, -y.re, y.re, -y.re, y.re, -y.re, y.re),
            _mm512_set1_pd(y.im),
        )
    } else {
        (
            _mm512_set1_pd(y.re),
            _mm512_set_pd(y.im, -y.im, y.im, -y.im, y.im, -y.im, y.im, -y.im),
        )
    };
    let n = acc.len();
    let ap = acc.as_mut_ptr() as *mut f64;
    let px = xp as *const f64;
    let mut j = 0usize;
    while j + 4 <= n {
        let off = 2 * j;
        let mut a = _mm512_loadu_pd(ap.add(off));
        let v = _mm512_loadu_pd(px.add(off));
        let s = _mm512_permute_pd::<0b01010101>(v);
        a = _mm512_fmadd_pd(v, yr, a);
        a = _mm512_fmadd_pd(s, yi, a);
        _mm512_storeu_pd(ap.add(off), a);
        j += 4;
    }
    let rem = n - j;
    if rem > 0 {
        let off = 2 * j;
        let mask: __mmask8 = (1u8 << (2 * rem)) - 1;
        let mut a = _mm512_maskz_loadu_pd(mask, ap.add(off));
        let v = _mm512_maskz_loadu_pd(mask, px.add(off));
        let s = _mm512_permute_pd::<0b01010101>(v);
        a = _mm512_fmadd_pd(v, yr, a);
        a = _mm512_fmadd_pd(s, yi, a);
        _mm512_mask_storeu_pd(ap.add(off), mask, a);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn axpy4_f64_avx512(
    acc: &mut [f64],
    x0: *const f64,
    x1: *const f64,
    x2: *const f64,
    x3: *const f64,
    ys: [f64; 4],
) {
    use core::arch::x86_64::*;

    let y0 = _mm512_set1_pd(ys[0]);
    let y1 = _mm512_set1_pd(ys[1]);
    let y2 = _mm512_set1_pd(ys[2]);
    let y3 = _mm512_set1_pd(ys[3]);
    let n = acc.len();
    let ap = acc.as_mut_ptr();
    let mut j = 0usize;
    while j + 8 <= n {
        let mut a = _mm512_loadu_pd(ap.add(j));
        a = _mm512_fmadd_pd(_mm512_loadu_pd(x0.add(j)), y0, a);
        a = _mm512_fmadd_pd(_mm512_loadu_pd(x1.add(j)), y1, a);
        a = _mm512_fmadd_pd(_mm512_loadu_pd(x2.add(j)), y2, a);
        a = _mm512_fmadd_pd(_mm512_loadu_pd(x3.add(j)), y3, a);
        _mm512_storeu_pd(ap.add(j), a);
        j += 8;
    }
    // Masked AVX-512F tail executes the exact same lane-wise FMA sequence as
    // the full vector loop, so worker cuts inside an odd-length input run stay
    // bitwise identical to single-threaded execution.
    let rem = n - j;
    if rem > 0 {
        let mask: __mmask8 = (1u8 << rem) - 1;
        let mut a = _mm512_maskz_loadu_pd(mask, ap.add(j));
        a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, x0.add(j)), y0, a);
        a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, x1.add(j)), y1, a);
        a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, x2.add(j)), y2, a);
        a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, x3.add(j)), y3, a);
        _mm512_mask_storeu_pd(ap.add(j), mask, a);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn hsum_complex_pair(
    a_re: core::arch::x86_64::__m512d,
    a_im: core::arch::x86_64::__m512d,
    conj_x: bool,
) -> Complex<f64> {
    use core::arch::x86_64::*;

    // `a_re` holds [xr*yr, xi*yr, ...], `a_im` holds [xi*yi, xr*yi, ...].
    let mut b0 = [0.0f64; 8];
    let mut b1 = [0.0f64; 8];
    _mm512_storeu_pd(b0.as_mut_ptr(), a_re);
    _mm512_storeu_pd(b1.as_mut_ptr(), a_im);
    let r0 = (b0[0] + b0[2]) + (b0[4] + b0[6]); // sum(xr * yr)
    let i0 = (b0[1] + b0[3]) + (b0[5] + b0[7]); // sum(xi * yr)
    let r1 = (b1[0] + b1[2]) + (b1[4] + b1[6]); // sum(xi * yi)
    let i1 = (b1[1] + b1[3]) + (b1[5] + b1[7]); // sum(xr * yi)
    if conj_x {
        Complex::new(r0 + r1, i1 - i0)
    } else {
        Complex::new(r0 - r1, i0 + i1)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot4_c64_avx512(
    r0: *const Complex<f64>,
    r1: *const Complex<f64>,
    r2: *const Complex<f64>,
    r3: *const Complex<f64>,
    y: &[Complex<f64>],
    conj_x: bool,
) -> [Complex<f64>; 4] {
    use core::arch::x86_64::*;

    let mut a0_r = _mm512_setzero_pd();
    let mut a0_i = _mm512_setzero_pd();
    let mut a1_r = _mm512_setzero_pd();
    let mut a1_i = _mm512_setzero_pd();
    let mut a2_r = _mm512_setzero_pd();
    let mut a2_i = _mm512_setzero_pd();
    let mut a3_r = _mm512_setzero_pd();
    let mut a3_i = _mm512_setzero_pd();

    let n = y.len();
    let py = y.as_ptr() as *const f64;
    let p0 = r0 as *const f64;
    let p1 = r1 as *const f64;
    let p2 = r2 as *const f64;
    let p3 = r3 as *const f64;

    let mut j = 0usize;
    while j + 4 <= n {
        let off = 2 * j;
        let yv = _mm512_loadu_pd(py.add(off));
        let y_re = _mm512_movedup_pd(yv);
        let y_im = _mm512_permute_pd::<0b11111111>(yv);

        let v0 = _mm512_loadu_pd(p0.add(off));
        let s0 = _mm512_permute_pd::<0b01010101>(v0);
        a0_r = _mm512_fmadd_pd(v0, y_re, a0_r);
        a0_i = _mm512_fmadd_pd(s0, y_im, a0_i);

        let v1 = _mm512_loadu_pd(p1.add(off));
        let s1 = _mm512_permute_pd::<0b01010101>(v1);
        a1_r = _mm512_fmadd_pd(v1, y_re, a1_r);
        a1_i = _mm512_fmadd_pd(s1, y_im, a1_i);

        let v2 = _mm512_loadu_pd(p2.add(off));
        let s2 = _mm512_permute_pd::<0b01010101>(v2);
        a2_r = _mm512_fmadd_pd(v2, y_re, a2_r);
        a2_i = _mm512_fmadd_pd(s2, y_im, a2_i);

        let v3 = _mm512_loadu_pd(p3.add(off));
        let s3 = _mm512_permute_pd::<0b01010101>(v3);
        a3_r = _mm512_fmadd_pd(v3, y_re, a3_r);
        a3_i = _mm512_fmadd_pd(s3, y_im, a3_i);

        j += 4;
    }

    let mut out = [
        hsum_complex_pair(a0_r, a0_i, conj_x),
        hsum_complex_pair(a1_r, a1_i, conj_x),
        hsum_complex_pair(a2_r, a2_i, conj_x),
        hsum_complex_pair(a3_r, a3_i, conj_x),
    ];
    while j < n {
        let yj = y[j];
        let u0 = *r0.add(j);
        let u1 = *r1.add(j);
        let u2 = *r2.add(j);
        let u3 = *r3.add(j);
        if conj_x {
            out[0] += u0.conj() * yj;
            out[1] += u1.conj() * yj;
            out[2] += u2.conj() * yj;
            out[3] += u3.conj() * yj;
        } else {
            out[0] += u0 * yj;
            out[1] += u1 * yj;
            out[2] += u2 * yj;
            out[3] += u3 * yj;
        }
        j += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot1_c64_avx512(
    rr: *const Complex<f64>,
    y: &[Complex<f64>],
    conj_x: bool,
) -> Complex<f64> {
    use core::arch::x86_64::*;

    let mut a_r = _mm512_setzero_pd();
    let mut a_i = _mm512_setzero_pd();
    let n = y.len();
    let py = y.as_ptr() as *const f64;
    let pr = rr as *const f64;
    let mut j = 0usize;
    while j + 4 <= n {
        let off = 2 * j;
        let yv = _mm512_loadu_pd(py.add(off));
        let y_re = _mm512_movedup_pd(yv);
        let y_im = _mm512_permute_pd::<0b11111111>(yv);
        let vr = _mm512_loadu_pd(pr.add(off));
        let sr = _mm512_permute_pd::<0b01010101>(vr);
        a_r = _mm512_fmadd_pd(vr, y_re, a_r);
        a_i = _mm512_fmadd_pd(sr, y_im, a_i);
        j += 4;
    }
    let mut out = hsum_complex_pair(a_r, a_i, conj_x);
    while j < n {
        let u = *rr.add(j);
        out += if conj_x { u.conj() * y[j] } else { u * y[j] };
        j += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot4_f64_avx512(
    r0: *const f64,
    r1: *const f64,
    r2: *const f64,
    r3: *const f64,
    y: &[f64],
) -> [f64; 4] {
    use core::arch::x86_64::*;

    let mut a0 = _mm512_setzero_pd();
    let mut a1 = _mm512_setzero_pd();
    let mut a2 = _mm512_setzero_pd();
    let mut a3 = _mm512_setzero_pd();
    let n = y.len();
    let py = y.as_ptr();
    let mut j = 0usize;
    while j + 8 <= n {
        let yv = _mm512_loadu_pd(py.add(j));
        a0 = _mm512_fmadd_pd(_mm512_loadu_pd(r0.add(j)), yv, a0);
        a1 = _mm512_fmadd_pd(_mm512_loadu_pd(r1.add(j)), yv, a1);
        a2 = _mm512_fmadd_pd(_mm512_loadu_pd(r2.add(j)), yv, a2);
        a3 = _mm512_fmadd_pd(_mm512_loadu_pd(r3.add(j)), yv, a3);
        j += 8;
    }
    let hsum = |v: __m512d| -> f64 {
        let mut b = [0.0f64; 8];
        _mm512_storeu_pd(b.as_mut_ptr(), v);
        ((b[0] + b[1]) + (b[2] + b[3])) + ((b[4] + b[5]) + (b[6] + b[7]))
    };
    let mut out = [hsum(a0), hsum(a1), hsum(a2), hsum(a3)];
    while j < n {
        let yj = y[j];
        out[0] += *r0.add(j) * yj;
        out[1] += *r1.add(j) * yj;
        out[2] += *r2.add(j) * yj;
        out[3] += *r3.add(j) * yj;
        j += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn axpy1_f64_avx512(acc: &mut [f64], xp: *const f64, y: f64) {
    use core::arch::x86_64::*;

    let yv = _mm512_set1_pd(y);
    let n = acc.len();
    let ap = acc.as_mut_ptr();
    let mut j = 0usize;
    while j + 8 <= n {
        let a = _mm512_fmadd_pd(_mm512_loadu_pd(xp.add(j)), yv, _mm512_loadu_pd(ap.add(j)));
        _mm512_storeu_pd(ap.add(j), a);
        j += 8;
    }
    let rem = n - j;
    if rem > 0 {
        let mask: __mmask8 = (1u8 << rem) - 1;
        let a = _mm512_fmadd_pd(
            _mm512_maskz_loadu_pd(mask, xp.add(j)),
            yv,
            _mm512_maskz_loadu_pd(mask, ap.add(j)),
        );
        _mm512_mask_storeu_pd(ap.add(j), mask, a);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot1_f64_avx512(rr: *const f64, y: &[f64]) -> f64 {
    use core::arch::x86_64::*;

    let mut a = _mm512_setzero_pd();
    let n = y.len();
    let py = y.as_ptr();
    let mut j = 0usize;
    while j + 8 <= n {
        a = _mm512_fmadd_pd(_mm512_loadu_pd(rr.add(j)), _mm512_loadu_pd(py.add(j)), a);
        j += 8;
    }
    let mut b = [0.0f64; 8];
    _mm512_storeu_pd(b.as_mut_ptr(), a);
    let mut out = ((b[0] + b[1]) + (b[2] + b[3])) + ((b[4] + b[5]) + (b[6] + b[7]));
    while j < n {
        out += *rr.add(j) * y[j];
        j += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{CSpec, DType, Labels, LayoutSpec, Op, OperandSpec, Problem};
    use crate::{Plan, PlanConfig};
    use strided_view::{StridedView, StridedViewMut};
    use tcontract_exec::{Exec, Pool};

    fn run_and_compare_c64(
        dims_a: &[usize],
        strides_a: &[isize],
        op_a: Op,
        dims_b: &[usize],
        strides_b: &[isize],
        op_b: Op,
        dims_d: &[usize],
        strides_d: &[isize],
        la: &[i64],
        lb: &[i64],
        ld: &[i64],
        alpha: Complex<f64>,
        beta: Complex<f64>,
        with_c: bool,
    ) {
        let opa = OperandSpec::new(LayoutSpec::new(dims_a, strides_a, 0).unwrap()).with_op(op_a);
        let opb = OperandSpec::new(LayoutSpec::new(dims_b, strides_b, 0).unwrap()).with_op(op_b);
        let opd = OperandSpec::new(LayoutSpec::new(dims_d, strides_d, 0).unwrap());
        let cspec = if with_c {
            CSpec::Output(Op::Identity)
        } else {
            CSpec::Absent
        };
        let prob = Problem::from_labels(DType::C64, opa, opb, cspec, opd, &Labels::new(la, lb, ld))
            .unwrap();

        let span_of = |dims: &[usize], strides: &[isize]| -> usize {
            dims.iter()
                .zip(strides)
                .map(|(&d, &s)| {
                    if d == 0 {
                        0
                    } else {
                        (d - 1) * (s.unsigned_abs())
                    }
                })
                .sum::<usize>()
                + 1
        };
        let na = span_of(dims_a, strides_a);
        let nb = span_of(dims_b, strides_b);
        let nd = span_of(dims_d, strides_d);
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

        // Reference via explicit packed driver (`explicit_packed = true`).
        let plan_ref = Plan::<Complex<f64>>::new(&prob, &PlanConfig::packed()).unwrap();
        // Candidate via default config (takes direct GEMV fast path).
        let plan_cand = Plan::<Complex<f64>>::new(&prob, &PlanConfig::default()).unwrap();

        let av = StridedView::new(&a, dims_a, strides_a, 0).unwrap();
        let bv = StridedView::new(&b, dims_b, strides_b, 0).unwrap();

        let mut d_ref = d_init.clone();
        let mut d_cand_1t = d_init.clone();
        let mut d_cand_4t = d_init.clone();

        {
            let mut dv = StridedViewMut::new(&mut d_ref, dims_d, strides_d, 0).unwrap();
            if with_c {
                plan_ref
                    .execute_into_accum(
                        &mut Exec::serial(),
                        alpha,
                        &av,
                        &bv,
                        beta,
                        crate::api::AccumulationSource::Output,
                        &mut dv,
                    )
                    .unwrap();
            } else {
                plan_ref
                    .execute_into(&mut Exec::serial(), alpha, &av, &bv, &mut dv)
                    .unwrap();
            }
        }
        {
            let mut dv = StridedViewMut::new(&mut d_cand_1t, dims_d, strides_d, 0).unwrap();
            if with_c {
                plan_cand
                    .execute_into_accum(
                        &mut Exec::serial(),
                        alpha,
                        &av,
                        &bv,
                        beta,
                        crate::api::AccumulationSource::Output,
                        &mut dv,
                    )
                    .unwrap();
            } else {
                plan_cand
                    .execute_into(&mut Exec::serial(), alpha, &av, &bv, &mut dv)
                    .unwrap();
            }
        }
        {
            let tp = threadteam::Pool::builder().threads(4).build().unwrap();
            let pool = Pool::borrow(&tp);
            let mut exec = Exec::new(&pool, 4).unwrap();
            let mut dv = StridedViewMut::new(&mut d_cand_4t, dims_d, strides_d, 0).unwrap();
            if with_c {
                plan_cand
                    .execute_into_accum(
                        &mut exec,
                        alpha,
                        &av,
                        &bv,
                        beta,
                        crate::api::AccumulationSource::Output,
                        &mut dv,
                    )
                    .unwrap();
            } else {
                plan_cand
                    .execute_into(&mut exec, alpha, &av, &bv, &mut dv)
                    .unwrap();
            }
        }

        // 4T must be bitwise identical to 1T.
        assert_eq!(d_cand_1t, d_cand_4t, "4T must match 1T bitwise");
        // Candidate must match packed reference within FP rounding tolerance.
        let mut max_err = 0.0f64;
        for (got, want) in d_cand_1t.iter().zip(&d_ref) {
            let e = (*got - *want).norm();
            if e > max_err {
                max_err = e;
            }
        }
        assert!(
            max_err < 1e-11,
            "GEMV mismatch vs packed ref: max_err={max_err}"
        );
    }

    #[test]
    fn gemv_axpy_dot_and_conjugations_match_packed_ref() {
        // AXPY-like (`coulomb.matrix` shape: P, rPuv -> ruv)
        for &(ca, cb) in &[
            (Op::Identity, Op::Identity),
            (Op::Conjugate, Op::Identity),
            (Op::Identity, Op::Conjugate),
            (Op::Conjugate, Op::Conjugate),
        ] {
            run_and_compare_c64(
                &[17],
                &[1],
                ca,
                &[19, 17, 5],
                &[1, 19, 19 * 17],
                cb,
                &[19, 5],
                &[1, 19],
                &[0],
                &[1, 0, 2],
                &[1, 2],
                Complex::new(1.3, -0.4),
                Complex::new(0.0, 0.0),
                false,
            );
            // DOT-like (`coulomb.aux_density` shape: rPuv, rvu -> P) with non-zero beta
            run_and_compare_c64(
                &[11, 13, 21, 3],
                &[1, 11, 143, 143 * 21],
                ca,
                &[13, 11, 3],
                &[1, 13, 143],
                cb,
                &[21],
                &[1],
                &[1, 2, 0, 3],
                &[2, 1, 3],
                &[0],
                Complex::new(0.7, 0.25),
                Complex::new(-0.5, 0.8),
                true,
            );
            // Non-unit-stride GEMV (must decline fast path cleanly and match packed).
            run_and_compare_c64(
                &[9],
                &[1],
                ca,
                &[3, 9, 5],
                &[2, 6, 54],
                cb,
                &[3, 5],
                &[1, 3],
                &[0],
                &[1, 0, 2],
                &[1, 2],
                Complex::new(0.9, -0.2),
                Complex::new(0.0, 0.0),
                false,
            );
        }
    }

    #[test]
    fn gemv_f64_axpy_and_dot_match_packed_ref() {
        let mut cfg_packed_auto = PlanConfig::default();
        cfg_packed_auto.faer_limit.f64 = Some(1);

        // 1) AXPY mode: unit stride along M (35 >= MIN_UNIT_RUN).
        let (m, k) = (35usize, 21usize);
        let a: Vec<f64> = (0..k).map(|i| (i as f64) * 0.13 - 1.2).collect();
        let b: Vec<f64> = (0..m * k)
            .map(|i| ((i * 7) % 37) as f64 * 0.07 - 1.0)
            .collect();
        let prob_axpy = Problem::from_labels(
            DType::F64,
            OperandSpec::new(LayoutSpec::new(&[k], &[1], 0).unwrap()),
            OperandSpec::new(LayoutSpec::new(&[m, k], &[1, m as isize], 0).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&[m], &[1], 0).unwrap()),
            &Labels::new(&[0], &[1, 0], &[1]),
        )
        .unwrap();
        let p_ref = Plan::<f64>::new(&prob_axpy, &PlanConfig::packed()).unwrap();
        let p_cand = Plan::<f64>::new(&prob_axpy, &cfg_packed_auto).unwrap();
        assert_eq!(
            p_cand.report().algorithm,
            crate::Algorithm::Packed,
            "f64 AXPY test must route through Packed, not Faer"
        );
        let av = StridedView::new(&a, &[k], &[1], 0).unwrap();
        let bv = StridedView::new(&b, &[m, k], &[1, m as isize], 0).unwrap();
        let mut d_ref = vec![0.0f64; m];
        let mut d_1t = vec![0.0f64; m];
        let mut d_4t = vec![0.0f64; m];
        p_ref
            .execute_into(
                &mut Exec::serial(),
                1.5,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_ref, &[m], &[1], 0).unwrap(),
            )
            .unwrap();
        p_cand
            .execute_into(
                &mut Exec::serial(),
                1.5,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_1t, &[m], &[1], 0).unwrap(),
            )
            .unwrap();
        let tp = threadteam::Pool::builder().threads(4).build().unwrap();
        let pool = Pool::borrow(&tp);
        let mut exec = Exec::new(&pool, 4).unwrap();
        p_cand
            .execute_into(
                &mut exec,
                1.5,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_4t, &[m], &[1], 0).unwrap(),
            )
            .unwrap();
        assert_eq!(d_1t, d_4t, "f64 AXPY 4T must match 1T bitwise");
        let max_err = d_1t
            .iter()
            .zip(&d_ref)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-11, "f64 GEMV AXPY mismatch: {max_err}");

        // 2) DOT mode: unit stride along K (40 >= MIN_UNIT_RUN), non-unit along M.
        let (md, kd) = (25usize, 40usize);
        let xd: Vec<f64> = (0..kd * md)
            .map(|i| ((i * 11 + 3) % 41) as f64 * 0.05 - 0.9)
            .collect();
        let yd: Vec<f64> = (0..kd).map(|i| (i as f64) * -0.09 + 1.1).collect();
        let prob_dot = Problem::from_labels(
            DType::F64,
            OperandSpec::new(LayoutSpec::new(&[kd, md], &[1, kd as isize], 0).unwrap()),
            OperandSpec::new(LayoutSpec::new(&[kd], &[1], 0).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&[md], &[1], 0).unwrap()),
            &Labels::new(&[0, 1], &[0], &[1]),
        )
        .unwrap();
        let pd_ref = Plan::<f64>::new(&prob_dot, &PlanConfig::packed()).unwrap();
        let pd_cand = Plan::<f64>::new(&prob_dot, &cfg_packed_auto).unwrap();
        assert_eq!(
            pd_cand.report().algorithm,
            crate::Algorithm::Packed,
            "f64 DOT test must route through Packed, not Faer"
        );
        let xdv = StridedView::new(&xd, &[kd, md], &[1, kd as isize], 0).unwrap();
        let ydv = StridedView::new(&yd, &[kd], &[1], 0).unwrap();
        let mut dd_ref = vec![0.0f64; md];
        let mut dd_1t = vec![0.0f64; md];
        let mut dd_4t = vec![0.0f64; md];
        pd_ref
            .execute_into(
                &mut Exec::serial(),
                -0.75,
                &xdv,
                &ydv,
                &mut StridedViewMut::new(&mut dd_ref, &[md], &[1], 0).unwrap(),
            )
            .unwrap();
        pd_cand
            .execute_into(
                &mut Exec::serial(),
                -0.75,
                &xdv,
                &ydv,
                &mut StridedViewMut::new(&mut dd_1t, &[md], &[1], 0).unwrap(),
            )
            .unwrap();
        pd_cand
            .execute_into(
                &mut exec,
                -0.75,
                &xdv,
                &ydv,
                &mut StridedViewMut::new(&mut dd_4t, &[md], &[1], 0).unwrap(),
            )
            .unwrap();
        assert_eq!(dd_1t, dd_4t, "f64 DOT 4T must match 1T bitwise");
        let max_err_dot = dd_1t
            .iter()
            .zip(&dd_ref)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err_dot < 1e-11, "f64 GEMV DOT mismatch: {max_err_dot}");
    }

    #[test]
    fn gemv_isa_scalar_pin_matches_explicit_packed_scalar_bitwise() {
        // DOT-like c64 shape: pinning `isa = Scalar` without an explicit partition
        // must bypass the AVX-512 GEMV fast path and match explicit-packed Scalar bitwise.
        let dims_a = [11usize, 13, 21, 3];
        let strides_a = [1isize, 11, 143, 143 * 21];
        let dims_b = [13usize, 11, 3];
        let strides_b = [1isize, 13, 143];
        let dims_d = [21usize];
        let strides_d = [1isize];
        let a: Vec<Complex<f64>> = (0..11 * 13 * 21 * 3)
            .map(|i| {
                Complex::new(
                    ((i * 7 + 1) % 19) as f64 * 0.1 - 0.9,
                    ((i * 5 + 3) % 17) as f64 * 0.1 - 0.8,
                )
            })
            .collect();
        let b: Vec<Complex<f64>> = (0..13 * 11 * 3)
            .map(|i| {
                Complex::new(
                    ((i * 11 + 2) % 23) as f64 * 0.1 - 1.0,
                    ((i * 3 + 7) % 13) as f64 * 0.1 - 0.6,
                )
            })
            .collect();
        let prob = Problem::from_labels(
            DType::C64,
            OperandSpec::new(LayoutSpec::new(&dims_a, &strides_a, 0).unwrap()),
            OperandSpec::new(LayoutSpec::new(&dims_b, &strides_b, 0).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&dims_d, &strides_d, 0).unwrap()),
            &Labels::new(&[1, 2, 0, 3], &[2, 1, 3], &[0]),
        )
        .unwrap();

        let mut cfg_scalar = PlanConfig {
            isa: tcontract_kernel::KernelForce::Scalar,
            ..PlanConfig::default()
        };
        cfg_scalar.faer_limit.c64 = Some(1);
        let mut cfg_packed_scalar = PlanConfig::packed();
        cfg_packed_scalar.isa = tcontract_kernel::KernelForce::Scalar;

        let p_scalar = Plan::<Complex<f64>>::new(&prob, &cfg_scalar).unwrap();
        let p_packed_scalar = Plan::<Complex<f64>>::new(&prob, &cfg_packed_scalar).unwrap();
        assert_eq!(p_scalar.report().algorithm, crate::Algorithm::Packed);

        let av = StridedView::new(&a, &dims_a, &strides_a, 0).unwrap();
        let bv = StridedView::new(&b, &dims_b, &strides_b, 0).unwrap();
        let mut d_scalar = vec![Complex::new(0.0, 0.0); 21];
        let mut d_packed = vec![Complex::new(0.0, 0.0); 21];
        p_scalar
            .execute_into(
                &mut Exec::serial(),
                Complex::new(0.7, 0.25),
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_scalar, &dims_d, &strides_d, 0).unwrap(),
            )
            .unwrap();
        p_packed_scalar
            .execute_into(
                &mut Exec::serial(),
                Complex::new(0.7, 0.25),
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_packed, &dims_d, &strides_d, 0).unwrap(),
            )
            .unwrap();
        assert_eq!(
            d_scalar, d_packed,
            "isa=Scalar must bypass AVX-512 GEMV and match explicit-packed Scalar bitwise"
        );
    }

    #[test]
    fn gemv_execution_route_and_width_match_fast_path() {
        // Large c64 AXPY (`m = 4096, k = 128`, 8 MiB): on AVX-512F hosts, gemv
        // forks 4 barrier-free Cells lanes at 4T; `execution_route` and
        // `execution_width` must report the exact same `(kind, width)`.
        let (m, k) = (4096usize, 128usize);
        let prob = Problem::from_labels(
            DType::C64,
            OperandSpec::new(LayoutSpec::new(&[k], &[1], 0).unwrap()),
            OperandSpec::new(LayoutSpec::new(&[m, k], &[1, m as isize], 0).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&[m], &[1], 0).unwrap()),
            &Labels::new(&[0], &[1, 0], &[1]),
        )
        .unwrap();
        let mut cfg = PlanConfig::default();
        cfg.faer_limit.c64 = Some(1);
        let plan = Plan::<Complex<f64>>::new(&prob, &cfg).unwrap();
        assert_eq!(plan.report().algorithm, crate::Algorithm::Packed);

        let tp = threadteam::Pool::builder().threads(4).build().unwrap();
        let pool = Pool::borrow(&tp);
        let exec = Exec::new(&pool, 4).unwrap();
        let alpha = Complex::new(1.0, 0.0);

        let r4 = plan
            .execution_route(&exec, alpha, crate::OutputContract::Fresh)
            .unwrap();
        let w4 = plan
            .execution_width(&exec, 4, alpha, crate::OutputContract::Fresh)
            .unwrap()
            .unwrap()
            .get();
        let w1 = plan
            .execution_width(&exec, 1, alpha, crate::OutputContract::Fresh)
            .unwrap()
            .unwrap()
            .get();
        assert_eq!(w1, 1);

        if simd_supported::<Complex<f64>>() {
            let pp = PackedPlan::from_problem(&prob, &cfg).unwrap();
            let narrowed = plan.batch_budget(&exec, 4);
            let (exp_kind, exp_w4) = route::<Complex<f64>>(&pp, &exec, narrowed).unwrap();
            assert_eq!(
                r4,
                crate::ExecutionRoute::Packed {
                    kind: exp_kind,
                    width: exp_w4
                }
            );
            assert_eq!(w4, exp_w4);
            if narrowed > 1 {
                assert_eq!(exp_kind, PackedRoute::Cells);
                assert!(exp_w4 > 1);
            }
        }
    }

    #[test]
    fn gemv_multi_lane_cells_and_batch_lanes_match_packed_ref() {
        let tp = threadteam::Pool::builder().threads(4).build().unwrap();
        let pool = Pool::borrow(&tp);
        let mut exec = Exec::new(&pool, 4).unwrap();
        let mut cfg = PlanConfig::default();
        cfg.faer_limit.c64 = Some(1);
        let alpha = Complex::new(1.1, -0.35);

        // 1) Multi-lane `PackedRoute::Cells` (M-split): c64 AXPY `m=8192, k=128`
        // (`16 MiB`, 4.19M real MACs -> Auto budget > 1 on every shipped host class).
        let (m, k) = (8192usize, 128usize);
        let a_cells: Vec<Complex<f64>> = (0..k)
            .map(|i| {
                Complex::new(
                    ((i * 7 + 1) % 19) as f64 * 0.05 - 0.4,
                    (i % 7) as f64 * 0.05,
                )
            })
            .collect();
        let b_cells: Vec<Complex<f64>> = (0..m * k)
            .map(|i| {
                Complex::new(
                    ((i * 11 + 3) % 23) as f64 * 0.05 - 0.5,
                    ((i * 5 + 2) % 17) as f64 * 0.05 - 0.4,
                )
            })
            .collect();
        let prob_cells = Problem::from_labels(
            DType::C64,
            OperandSpec::new(LayoutSpec::new(&[k], &[1], 0).unwrap()).with_op(Op::Conjugate),
            OperandSpec::new(LayoutSpec::new(&[m, k], &[1, m as isize], 0).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&[m], &[1], 0).unwrap()),
            &Labels::new(&[0], &[1, 0], &[1]),
        )
        .unwrap();
        let p_cells_ref = Plan::<Complex<f64>>::new(&prob_cells, &PlanConfig::packed()).unwrap();
        let p_cells = Plan::<Complex<f64>>::new(&prob_cells, &cfg).unwrap();
        assert_eq!(p_cells.report().algorithm, crate::Algorithm::Packed);

        let r_cells = p_cells
            .execution_route(&exec, alpha, crate::OutputContract::Fresh)
            .unwrap();
        let w_cells = p_cells
            .execution_width(&exec, 4, alpha, crate::OutputContract::Fresh)
            .unwrap()
            .unwrap()
            .get();
        assert!(
            w_cells > 1,
            "expected multi-lane Cells width > 1, got {w_cells}"
        );
        if simd_supported::<Complex<f64>>() {
            let pp = PackedPlan::from_problem(&prob_cells, &cfg).unwrap();
            let narrowed = p_cells.batch_budget(&exec, 4);
            assert_eq!(
                route::<Complex<f64>>(&pp, &exec, narrowed),
                Some((PackedRoute::Cells, w_cells))
            );
            assert_eq!(
                r_cells,
                crate::ExecutionRoute::Packed {
                    kind: PackedRoute::Cells,
                    width: w_cells
                }
            );
        }

        let av = StridedView::new(&a_cells, &[k], &[1], 0).unwrap();
        let bv = StridedView::new(&b_cells, &[m, k], &[1, m as isize], 0).unwrap();
        let mut d_ref = vec![Complex::new(0.0, 0.0); m];
        let mut d_1t = vec![Complex::new(0.0, 0.0); m];
        let mut d_4t = vec![Complex::new(0.0, 0.0); m];
        p_cells_ref
            .execute_into(
                &mut Exec::serial(),
                alpha,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_ref, &[m], &[1], 0).unwrap(),
            )
            .unwrap();
        p_cells
            .execute_into(
                &mut Exec::serial(),
                alpha,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_1t, &[m], &[1], 0).unwrap(),
            )
            .unwrap();
        p_cells
            .execute_into(
                &mut exec,
                alpha,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_4t, &[m], &[1], 0).unwrap(),
            )
            .unwrap();
        assert_eq!(d_1t, d_4t, "gemv multi-lane Cells 4T must match 1T bitwise");
        let err_cells = d_1t
            .iter()
            .zip(&d_ref)
            .map(|(x, y)| (*x - *y).norm())
            .fold(0.0f64, f64::max);
        assert!(
            err_cells < 1e-11,
            "gemv multi-lane Cells mismatch: {err_cells}"
        );

        // 2) Multi-lane `PackedRoute::BatchLanes` (batch-split): batched c64 AXPY
        // `h=8, m=1024, k=128` (`16 MiB`, 4.19M real MACs, `batch >= width`).
        let (hb, mb, kb) = (8usize, 1024usize, 128usize);
        let dims_ab = [mb, hb, kb];
        let strides_ab = [1isize, mb as isize, (mb * hb) as isize];
        let dims_bb = [hb, kb];
        let strides_bb = [1isize, hb as isize];
        let dims_db = [mb, hb];
        let strides_db = [1isize, mb as isize];
        let a_bat: Vec<Complex<f64>> = (0..mb * hb * kb)
            .map(|i| {
                Complex::new(
                    ((i * 7 + 3) % 19) as f64 * 0.05 - 0.45,
                    ((i * 3 + 5) % 13) as f64 * 0.05 - 0.3,
                )
            })
            .collect();
        let b_bat: Vec<Complex<f64>> = (0..hb * kb)
            .map(|i| {
                Complex::new(
                    ((i * 5 + 1) % 17) as f64 * 0.05 - 0.4,
                    ((i * 9 + 2) % 11) as f64 * 0.05 - 0.25,
                )
            })
            .collect();
        let prob_bat = Problem::from_labels(
            DType::C64,
            OperandSpec::new(LayoutSpec::new(&dims_ab, &strides_ab, 0).unwrap()),
            OperandSpec::new(LayoutSpec::new(&dims_bb, &strides_bb, 0).unwrap())
                .with_op(Op::Conjugate),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&dims_db, &strides_db, 0).unwrap()),
            &Labels::new(&[1, 9, 0], &[9, 0], &[1, 9]),
        )
        .unwrap();
        let p_bat_ref = Plan::<Complex<f64>>::new(&prob_bat, &PlanConfig::packed()).unwrap();
        let p_bat = Plan::<Complex<f64>>::new(&prob_bat, &cfg).unwrap();
        assert_eq!(p_bat.report().algorithm, crate::Algorithm::Packed);

        let r_bat = p_bat
            .execution_route(&exec, alpha, crate::OutputContract::Fresh)
            .unwrap();
        let w_bat = p_bat
            .execution_width(&exec, 4, alpha, crate::OutputContract::Fresh)
            .unwrap()
            .unwrap()
            .get();
        assert!(
            w_bat > 1,
            "expected multi-lane BatchLanes width > 1, got {w_bat}"
        );
        if simd_supported::<Complex<f64>>() {
            let pp = PackedPlan::from_problem(&prob_bat, &cfg).unwrap();
            let narrowed = p_bat.batch_budget(&exec, 4);
            assert_eq!(
                route::<Complex<f64>>(&pp, &exec, narrowed),
                Some((PackedRoute::BatchLanes, w_bat))
            );
            assert_eq!(
                r_bat,
                crate::ExecutionRoute::Packed {
                    kind: PackedRoute::BatchLanes,
                    width: w_bat
                }
            );
        }

        let avb = StridedView::new(&a_bat, &dims_ab, &strides_ab, 0).unwrap();
        let bvb = StridedView::new(&b_bat, &dims_bb, &strides_bb, 0).unwrap();
        let mut db_ref = vec![Complex::new(0.0, 0.0); mb * hb];
        let mut db_1t = vec![Complex::new(0.0, 0.0); mb * hb];
        let mut db_4t = vec![Complex::new(0.0, 0.0); mb * hb];
        p_bat_ref
            .execute_into(
                &mut Exec::serial(),
                alpha,
                &avb,
                &bvb,
                &mut StridedViewMut::new(&mut db_ref, &dims_db, &strides_db, 0).unwrap(),
            )
            .unwrap();
        p_bat
            .execute_into(
                &mut Exec::serial(),
                alpha,
                &avb,
                &bvb,
                &mut StridedViewMut::new(&mut db_1t, &dims_db, &strides_db, 0).unwrap(),
            )
            .unwrap();
        p_bat
            .execute_into(
                &mut exec,
                alpha,
                &avb,
                &bvb,
                &mut StridedViewMut::new(&mut db_4t, &dims_db, &strides_db, 0).unwrap(),
            )
            .unwrap();
        assert_eq!(
            db_1t, db_4t,
            "gemv multi-lane BatchLanes 4T must match 1T bitwise"
        );
        let err_bat = db_1t
            .iter()
            .zip(&db_ref)
            .map(|(x, y)| (*x - *y).norm())
            .fold(0.0f64, f64::max);
        assert!(
            err_bat < 1e-11,
            "gemv multi-lane BatchLanes mismatch: {err_bat}"
        );
    }

    #[test]
    fn gemv_axpy_odd_run_multi_lane_cells_matches_serial_bitwise() {
        // Regression for #299: 17-row contiguous input runs along `M` with a
        // multi-lane `Cells` worker cut at row 24 (`m = 17 * 5 = 85`, `chunk = 24`,
        // `lanes = 4`). Lane 0 processes rows 17..24 as a 7-element tail of the
        // second 17-row run while serial processes rows 17..25 as a full vector;
        // masked AVX-512F tails keep every lane bitwise identical across thread counts.
        let mut cfg = PlanConfig::default();
        cfg.faer_limit.f64 = Some(1);
        cfg.faer_limit.c64 = Some(1);

        let tp = threadteam::Pool::builder().threads(4).build().unwrap();
        let pool = Pool::borrow(&tp);

        // 1) f64: 5 contiguous runs of 17 rows (`m = 85`), `k = 50003` (`k % 4 == 3`
        // so both `axpy4_f64_avx512` and `axpy1_f64_avx512` run; > 4.2M real MACs
        // so Auto budget is 4 on every host class).
        let (run_len, n_runs, k_f64) = (17usize, 5usize, 50_003usize);
        let m = run_len * n_runs;
        let dims_a = [k_f64];
        let strides_a = [1isize];
        let dims_b = [run_len, k_f64, n_runs];
        let strides_b = [1isize, run_len as isize, (run_len * k_f64) as isize];
        let dims_d = [run_len, n_runs];
        let strides_d = [1isize, run_len as isize];

        let a_f64: Vec<f64> = (0..k_f64)
            .map(|i| (((i * 13 + 7) % 89) as f64) / 37.0 - 1.15)
            .collect();
        let b_f64: Vec<f64> = (0..m * k_f64)
            .map(|i| (((i * 17 + 3) % 97) as f64) / 41.0 - 1.2)
            .collect();

        let prob_f64 = Problem::from_labels(
            DType::F64,
            OperandSpec::new(LayoutSpec::new(&dims_a, &strides_a, 0).unwrap()),
            OperandSpec::new(LayoutSpec::new(&dims_b, &strides_b, 0).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&dims_d, &strides_d, 0).unwrap()),
            &Labels::new(&[0], &[1, 0, 2], &[1, 2]),
        )
        .unwrap();
        let p_ref = Plan::<f64>::new(&prob_f64, &PlanConfig::packed()).unwrap();
        let p_cand = Plan::<f64>::new(&prob_f64, &cfg).unwrap();
        assert_eq!(p_cand.report().algorithm, crate::Algorithm::Packed);

        let pp_f64 = PackedPlan::from_problem(&prob_f64, &cfg).unwrap();
        assert_eq!(pp_f64.b_n.run_structure(), Some((17, 1)));
        let exec4_check = Exec::new(&pool, 4).unwrap();
        let narrowed_f64 = p_cand.batch_budget(&exec4_check, 4);
        assert_eq!(
            narrowed_f64, 4,
            "expected full 4-lane Auto budget for odd-run f64 GEMV regression"
        );
        if simd_supported::<f64>() {
            let disp = plan_dispatch::<f64>(&pp_f64, &exec4_check, narrowed_f64)
                .expect("f64 17-row AXPY must dispatch to direct GEMV on AVX-512F");
            assert!(disp.use_axpy, "expected AXPY mode for 17-row unit M runs");
            assert_eq!(disp.kind, PackedRoute::Cells);
            assert_eq!(disp.lanes, 4);
            assert_eq!(
                disp.chunk, 24,
                "expected f64 worker cut at row 24 inside second 17-row run"
            );
        }

        let av = StridedView::new(&a_f64, &dims_a, &strides_a, 0).unwrap();
        let bv = StridedView::new(&b_f64, &dims_b, &strides_b, 0).unwrap();
        let alpha_f64 = 1.375;
        let mut d_ref = vec![0.0f64; m];
        let mut d_1t = vec![0.0f64; m];
        p_ref
            .execute_into(
                &mut Exec::serial(),
                alpha_f64,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_ref, &dims_d, &strides_d, 0).unwrap(),
            )
            .unwrap();
        p_cand
            .execute_into(
                &mut Exec::serial(),
                alpha_f64,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_1t, &dims_d, &strides_d, 0).unwrap(),
            )
            .unwrap();
        let bits_1t: Vec<u64> = d_1t.iter().map(|x| x.to_bits()).collect();
        for threads in [2usize, 3, 4] {
            let mut exec = Exec::new(&pool, threads).unwrap();
            let mut d_pt = vec![0.0f64; m];
            p_cand
                .execute_into(
                    &mut exec,
                    alpha_f64,
                    &av,
                    &bv,
                    &mut StridedViewMut::new(&mut d_pt, &dims_d, &strides_d, 0).unwrap(),
                )
                .unwrap();
            let bits_pt: Vec<u64> = d_pt.iter().map(|x| x.to_bits()).collect();
            assert_eq!(
                bits_1t, bits_pt,
                "f64 17-row AXPY {threads}T must match 1T bitwise"
            );
        }
        let max_err_f64 = d_1t
            .iter()
            .zip(&d_ref)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err_f64 < 1e-9,
            "f64 17-row AXPY mismatch vs packed ref: {max_err_f64}"
        );

        // 2) c64: 5 contiguous runs of 17 rows (`m = 85`), `k = 16387` (`k % 4 == 3`
        // so both `axpy4_c64_avx512` and `axpy1_c64_avx512` run; > 5.5M real MACs),
        // exercising both unconjugated and conjugated `X`.
        let k_c64 = 16_387usize;
        let dims_ac = [k_c64];
        let dims_bc = [run_len, k_c64, n_runs];
        let strides_bc = [1isize, run_len as isize, (run_len * k_c64) as isize];
        let a_c64: Vec<Complex<f64>> = (0..k_c64)
            .map(|i| {
                Complex::new(
                    (((i * 11 + 5) % 83) as f64) / 37.0 - 1.1,
                    (((i * 7 + 2) % 79) as f64) / 41.0 - 0.95,
                )
            })
            .collect();
        let b_c64: Vec<Complex<f64>> = (0..m * k_c64)
            .map(|i| {
                Complex::new(
                    (((i * 17 + 3) % 97) as f64) / 43.0 - 1.1,
                    (((i * 13 + 1) % 89) as f64) / 47.0 - 0.9,
                )
            })
            .collect();
        let avc = StridedView::new(&a_c64, &dims_ac, &[1], 0).unwrap();
        let bvc = StridedView::new(&b_c64, &dims_bc, &strides_bc, 0).unwrap();
        let alpha_c64 = Complex::new(0.85, -0.35);

        for op_x in [Op::Identity, Op::Conjugate] {
            let prob_c64 = Problem::from_labels(
                DType::C64,
                OperandSpec::new(LayoutSpec::new(&dims_ac, &[1], 0).unwrap()),
                OperandSpec::new(LayoutSpec::new(&dims_bc, &strides_bc, 0).unwrap()).with_op(op_x),
                CSpec::Absent,
                OperandSpec::new(LayoutSpec::new(&dims_d, &strides_d, 0).unwrap()),
                &Labels::new(&[0], &[1, 0, 2], &[1, 2]),
            )
            .unwrap();
            let pc_ref = Plan::<Complex<f64>>::new(&prob_c64, &PlanConfig::packed()).unwrap();
            let pc_cand = Plan::<Complex<f64>>::new(&prob_c64, &cfg).unwrap();
            assert_eq!(pc_cand.report().algorithm, crate::Algorithm::Packed);

            let pp_c64 = PackedPlan::from_problem(&prob_c64, &cfg).unwrap();
            assert_eq!(pp_c64.b_n.run_structure(), Some((17, 1)));
            let narrowed_c64 = pc_cand.batch_budget(&exec4_check, 4);
            assert_eq!(narrowed_c64, 4);
            if simd_supported::<Complex<f64>>() {
                let disp = plan_dispatch::<Complex<f64>>(&pp_c64, &exec4_check, narrowed_c64)
                    .expect("c64 17-row AXPY must dispatch to direct GEMV on AVX-512F");
                assert!(disp.use_axpy);
                assert_eq!(disp.kind, PackedRoute::Cells);
                assert_eq!(disp.lanes, 4);
                assert_eq!(disp.chunk, 24);
            }

            let mut dc_ref = vec![Complex::new(0.0, 0.0); m];
            let mut dc_1t = vec![Complex::new(0.0, 0.0); m];
            pc_ref
                .execute_into(
                    &mut Exec::serial(),
                    alpha_c64,
                    &avc,
                    &bvc,
                    &mut StridedViewMut::new(&mut dc_ref, &dims_d, &strides_d, 0).unwrap(),
                )
                .unwrap();
            pc_cand
                .execute_into(
                    &mut Exec::serial(),
                    alpha_c64,
                    &avc,
                    &bvc,
                    &mut StridedViewMut::new(&mut dc_1t, &dims_d, &strides_d, 0).unwrap(),
                )
                .unwrap();
            let bits_1t: Vec<(u64, u64)> = dc_1t
                .iter()
                .map(|z| (z.re.to_bits(), z.im.to_bits()))
                .collect();
            for threads in [2usize, 3, 4] {
                let mut exec = Exec::new(&pool, threads).unwrap();
                let mut dc_pt = vec![Complex::new(0.0, 0.0); m];
                pc_cand
                    .execute_into(
                        &mut exec,
                        alpha_c64,
                        &avc,
                        &bvc,
                        &mut StridedViewMut::new(&mut dc_pt, &dims_d, &strides_d, 0).unwrap(),
                    )
                    .unwrap();
                let bits_pt: Vec<(u64, u64)> = dc_pt
                    .iter()
                    .map(|z| (z.re.to_bits(), z.im.to_bits()))
                    .collect();
                assert_eq!(
                    bits_1t, bits_pt,
                    "c64 17-row AXPY ({op_x:?}) {threads}T must match 1T bitwise"
                );
            }
            let max_err_c64 = dc_1t
                .iter()
                .zip(&dc_ref)
                .map(|(x, y)| (*x - *y).norm())
                .fold(0.0f64, f64::max);
            assert!(
                max_err_c64 < 1e-9,
                "c64 17-row AXPY ({op_x:?}) mismatch vs packed ref: {max_err_c64}"
            );
        }
    }
}
