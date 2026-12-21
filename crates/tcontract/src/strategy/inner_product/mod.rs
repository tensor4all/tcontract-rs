//! The batched-inner-product strategy: a batch of dot products, not a GEMM.
//!
//! `Plan::build` selects this strategy when the contraction has no matrix
//! multiply left — the M and N groups both fuse to extent one — and the batch
//! group H and the contracted group K fuse copy-free. The step is then
//!
//! ```text
//! D[h] = sum_k op_A(A[h, k]) op_B(B[h, k])
//! ```
//!
//! which the faer route served as one degenerate `1 x 1 x k` GEMM per batch
//! item. That per-item call is what cost: measured on an M5 Max at one
//! thread, `einsum("pi,pi->p")` (tenferro-rs#2293) spent 6.2 ns per contracted
//! element at `h = k = 4096`, 40x the host's streaming rate.
//!
//! The step is one fused pass over both inputs: it reads every element of A
//! and B once and writes D once, without materializing the product. This
//! module owns that loop (issue #186). The first version (#179) issued one
//! strided-basic call per contracted element or per batch item, and those
//! calls were the cost wherever the other extent was short (`ip,ip->p` at
//! `i = 4`: ~27 ns per item; `pi,pi->p` at `p = 64`: one 64-element call per
//! `i`), and they could not be split across threads.
//!
//! One traversal, chosen from the layouts at planning and never from a size
//! threshold:
//!
//! * **batch-inner** — the batch axis has unit stride in A and B (`pi,pi->p`
//!   column-major): items are taken in blocks of [`H_BLOCK`] (four contracted
//!   indices per sweep of the block's accumulators), and for each
//!   contracted element one contiguous, vectorizable pass adds the products
//!   into the block's accumulators. Every output accumulates in ascending k;
//! * **contracted-inner** — otherwise (`ip,ip->p`, or any other layout): one
//!   dot per item over the contracted axis, with [`DOT_LANES`] independent
//!   accumulators when K has unit stride in A and B (so the sum is reassociated
//!   into that many partial sums, combined pairwise), or four over a strided
//!   gather.
//!
//! Both differ from the previous faer route in summation order, and
//! `alpha` multiplies the finished sum (`alpha * sum`, not `sum alpha * x * y`),
//! which the tests bound against the captured faer output and the packed route.
//!
//! **Threads.** The width is the token's rule ([`tcontract_exec::Exec::width_for`])
//! over a streaming-rate estimate of the pass ([`BYTES_PER_NS`]), not the GEMM
//! rate the planner uses for the other strategies: the pass moves two operand
//! elements per multiply-add. With enough items the items are split into
//! contiguous ranges, one per lane, each writing its own part of D. With few
//! items (fewer than [`SMALL_BLOCK`] per lane in the batch-inner traversal, or
//! fewer than the width in the other) the contracted axis is split instead:
//! each lane sums its range of k for every item into a per-call scratch row,
//! and the rows are added in lane order on the calling thread, so a given width
//! always gives the same result.

use core::mem::size_of;

use strided_basic::{ElementOp, Identity};
use tcontract_exec::Exec;
use tcontract_kernel::Element;

use crate::api::scalar::sealed::Sealed;
use crate::api::{OperandId, Problem, Result, Scalar};
use crate::strategy::fuse::{fuse_group, Fused};

type Done = Result<()>;

/// What the destination holds when the product starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Write {
    /// Nothing: every element is written and no previous value is read, so an
    /// uninitialized (fresh) destination is allowed.
    Overwrite,
    /// The whole C term, `op_D(beta * op_C(C))`, established by the caller's
    /// output pass.
    Accumulate,
}

/// Items per block of the batch-inner traversal: the accumulators of one block
/// live in a stack array and stay in L1 across the whole contracted range, and
/// each contracted index is one contiguous read of the block's items. 512 f64
/// are 4 KiB per operand row. Measured on the M5 Max at one thread (#186,
/// `pi,pi->p`, f64): `4096 x 4096` took 14.6 ms with 64-item blocks, 7.2 ms
/// with 256 and 5.6 ms with 512 (short rows defeat the prefetcher at a 32 KiB
/// row stride), with the other cells within noise.
const H_BLOCK: usize = 512;

/// The block of a range of at most this many items, and the fewest items a lane
/// of the batch-inner traversal is given: 64 f64 are eight 64-byte lines, so two
/// lanes never share a line of an operand row.
const SMALL_BLOCK: usize = 64;

/// Independent partial sums of a dot over a unit-stride contracted axis: enough
/// to cover the add latency at two vector ports for f64 on the targeted hosts,
/// short enough that `k = 4` still takes only the scalar tail.
const DOT_LANES: usize = 8;

/// Bytes per nanosecond one thread streams through the pass, the serial-time
/// estimate the thread width is chosen from. A policy value: about one core's
/// streaming rate on the benchmark hosts (the M5 Max measured 105 GB/s for
/// `mul` + `reduce_sum` at one thread, tenferro-rs#2293; an x86 core sustains
/// 20-40 GB/s). Lower than a host's real rate makes the estimate longer and the
/// width wider, which costs at most one dispatch on a call that is too short.
const BYTES_PER_NS: f64 = 32.0;

/// A planned batched inner product: the two fused groups and the traversal.
#[derive(Clone, Debug)]
pub(crate) struct InnerProductPlan {
    /// The batch group: extent and the `[A, B, D]` element strides.
    h: Fused,
    /// The contracted group: extent and the `[A, B]` element strides.
    k: Fused,
    conj_a: bool,
    conj_b: bool,
    /// The batch-inner traversal: the batch axis has unit stride in A and B
    /// and more than one item, which makes the pass per contracted element
    /// contiguous.
    h_inner: bool,
}

/// Fuse the role groups of `p` into a batched inner product, or `None` when
/// the problem is not one or this strategy cannot carry its full semantics.
///
/// The checks are structural, not size based: a matrix multiply left
/// (`m * n > 1`), an unfusable group, a broadcast axis, a conjugated output
/// (whose sign fold has its own rule in the faer strategy), or an empty
/// contracted group all decline, and the plan then takes the faer or packed
/// route exactly as before.
pub(crate) fn plan(p: &Problem) -> Option<InnerProductPlan> {
    let r = p.roles();
    if r.k().is_empty() {
        return None;
    }
    // A reduction over an axis only one input carries needs a broadcast copy.
    if r.k().iter().any(|x| !(x.in_a() && x.in_b())) {
        return None;
    }
    if p.d().op().is_conj() {
        return None;
    }
    use OperandId::{A, B, D};
    let m = fuse_group(r.m(), &[A, D])?;
    let n = fuse_group(r.n(), &[B, D])?;
    let k = fuse_group(r.k(), &[A, B])?;
    let h = fuse_group(r.h(), &[A, B, D])?;
    // A step whose M and N are both one carries no matrix: it is `h` dots of
    // length `k`. A larger one is a real GEMM and stays with the faer route.
    if m.extent != 1 || n.extent != 1 {
        return None;
    }
    // A zero stride is a broadcast; the traversals here address every element
    // once, so such a problem keeps its existing route.
    let broadcast = [k.a, k.b, h.a, h.b, h.d].contains(&0);
    if k.extent == 0 || h.extent == 0 || broadcast {
        return None;
    }
    let h_inner = h.extent > 1 && h.a == 1 && h.b == 1;
    Some(InnerProductPlan {
        h,
        k,
        conj_a: p.a().op().is_conj(),
        conj_b: p.b().op().is_conj(),
        h_inner,
    })
}

/// The operand and destination origins, shared by the lanes of one call.
#[derive(Clone, Copy)]
struct Origins<T> {
    a: *const T,
    b: *const T,
    d: *mut T,
}

// SAFETY: the lanes read A and B and write disjoint elements of D (or of their
// own scratch row); `run`'s contract makes the pointers valid for the call.
unsafe impl<T: Sync> Sync for Origins<T> {}

impl<T> Origins<T> {
    /// The destination origin. A method, so that a closure captures the whole
    /// (`Sync`) bundle rather than the bare pointer field.
    fn dst(self) -> *mut T {
        self.d
    }
}

/// A per-call scratch row pointer shared by the lanes of a contracted split.
#[derive(Clone, Copy)]
struct Rows<T>(*mut T);

// SAFETY: lane `l` writes only row `l`; the rows are read after the join.
unsafe impl<T: Send> Sync for Rows<T> {}

impl<T> Rows<T> {
    /// Element `at` of the scratch (a method for the same capture reason as
    /// [`Origins::dst`]).
    fn at(self, at: usize) -> *mut T {
        self.0.wrapping_add(at)
    }
}

/// How the work of one call is split across lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Split {
    /// One lane on the calling thread.
    Serial,
    /// `lanes` contiguous item ranges of `chunk` items.
    Items { lanes: usize, chunk: usize },
    /// `lanes` contiguous contracted ranges of `chunk` elements.
    Contracted { lanes: usize, chunk: usize },
}

impl InnerProductPlan {
    /// Which traversal was planned. Test support: the traversal is a layout
    /// choice, and the tests pin it directly.
    #[cfg(test)]
    pub(crate) fn h_inner_for_test(&self) -> bool {
        self.h_inner
    }

    /// The lane split for a call at `width` participants.
    fn split(&self, width: usize) -> Split {
        let (h, k) = (self.h.extent, self.k.extent);
        if width <= 1 {
            return Split::Serial;
        }
        // An item range of the batch-inner traversal is worth a lane only when
        // it fills a block; below that the lanes would share every line.
        let min_items = if self.h_inner { SMALL_BLOCK } else { 1 };
        if h >= width * min_items {
            let chunk = h.div_ceil(width).next_multiple_of(min_items);
            return Split::Items {
                lanes: h.div_ceil(chunk),
                chunk,
            };
        }
        let lanes = width.min(k);
        if lanes <= 1 {
            return Split::Serial;
        }
        let chunk = k.div_ceil(lanes);
        Split::Contracted {
            lanes: k.div_ceil(chunk),
            chunk,
        }
    }

    /// Run `D = alpha * op_A(A) * op_B(B)` into `write`'s destination.
    ///
    /// # Safety
    ///
    /// `a` and `b` are the elements at logical index zero of non-empty layouts
    /// matching the plan's problem, `d` likewise; `d` is exclusive, injective
    /// and does not alias `a` or `b`. With [`Write::Overwrite`] the previous
    /// value of `d` is never read, so its elements may be uninitialized; with
    /// [`Write::Accumulate`] `d` already holds the whole C term.
    pub(crate) unsafe fn run<T: Scalar>(
        &self,
        exec: &mut Exec<'_>,
        alpha: T,
        a: *const T,
        b: *const T,
        d: *mut T,
        write: Write,
    ) -> Done {
        let (h, k) = (self.h.extent, self.k.extent);
        let serial_ns = (h * k) as f64 * (2 * size_of::<T>()) as f64 / BYTES_PER_NS;
        let width = exec.width_for(serial_ns, 1);
        // SAFETY: the caller's contract.
        unsafe { self.run_at_width(exec, width, alpha, Origins { a, b, d }, write) }
    }

    /// [`run`](Self::run) at a given lane width. Test support: the tests pin
    /// every split, whatever width the host's dispatch costs would choose.
    ///
    /// # Safety
    ///
    /// As [`run`](Self::run).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn run_width_for_test<T: Scalar>(
        &self,
        exec: &mut Exec<'_>,
        width: usize,
        alpha: T,
        a: *const T,
        b: *const T,
        d: *mut T,
        write: Write,
    ) -> Done {
        // SAFETY: the caller's contract.
        unsafe { self.run_at_width(exec, width, alpha, Origins { a, b, d }, write) }
    }

    /// The conjugation flags lifted to the operand types.
    ///
    /// # Safety
    ///
    /// As [`run`](Self::run).
    unsafe fn run_at_width<T: Scalar>(
        &self,
        exec: &mut Exec<'_>,
        width: usize,
        alpha: T,
        o: Origins<T>,
        write: Write,
    ) -> Done {
        match (self.conj_a, self.conj_b) {
            // `Cj` is the identity for a real type, so its arms collapse.
            (false, false) => unsafe {
                self.run_ops::<T, Identity, Identity>(exec, width, alpha, o, write)
            },
            (true, false) => unsafe {
                self.run_ops::<T, <T as Sealed>::Cj, Identity>(exec, width, alpha, o, write)
            },
            (false, true) => unsafe {
                self.run_ops::<T, Identity, <T as Sealed>::Cj>(exec, width, alpha, o, write)
            },
            (true, true) => unsafe {
                self.run_ops::<T, <T as Sealed>::Cj, <T as Sealed>::Cj>(
                    exec, width, alpha, o, write,
                )
            },
        }
    }

    /// The split and the lanes.
    ///
    /// # Safety
    ///
    /// As [`run`](Self::run).
    unsafe fn run_ops<T: Scalar, OA: ElementOp<T>, OB: ElementOp<T>>(
        &self,
        exec: &mut Exec<'_>,
        width: usize,
        alpha: T,
        o: Origins<T>,
        write: Write,
    ) -> Done {
        let (h, k) = (self.h.extent, self.k.extent);
        // Writes one finished sum into D under the call's update contract.
        // SAFETY (of each call): `i < h`, so the slot is one element of the
        // validated injective D, written by exactly one lane.
        let emit = move |i: usize, s: T| unsafe {
            let slot = o.dst().offset(i as isize * self.h.d);
            match write {
                Write::Overwrite => slot.write(alpha * s),
                Write::Accumulate => *slot = *slot + alpha * s,
            }
        };
        match self.split(width) {
            Split::Serial => unsafe { self.sums::<T, OA, OB>(o, 0..h, 0..k, emit) },
            Split::Items { lanes, chunk } => {
                exec.token().fork(lanes, |lane, _| {
                    let lo = lane * chunk;
                    let hi = (lo + chunk).min(h);
                    // SAFETY: the caller's contract; the item ranges are
                    // disjoint, so every D element is written by one lane.
                    unsafe { self.sums::<T, OA, OB>(o, lo..hi, 0..k, emit) };
                });
            }
            Split::Contracted { lanes, chunk } => {
                // INVARIANT: one row of `h` partial sums per lane, allocated once
                // per call; this split is taken only when `h` is below the width
                // times one small block, so the scratch is below `width * width * SMALL_BLOCK`
                // elements per lane row set.
                let mut scratch = vec![<T as Element>::zero(); lanes * h];
                let rows = Rows(scratch.as_mut_ptr());
                exec.token().fork(lanes, |lane, _| {
                    let lo = lane * chunk;
                    let hi = (lo + chunk).min(k);
                    // SAFETY: the caller's contract for A and B; lane `lane`
                    // writes only its own row, `i < h`.
                    unsafe {
                        self.sums::<T, OA, OB>(o, 0..h, lo..hi, |i, s| {
                            rows.at(lane * h + i).write(s)
                        })
                    };
                });
                for i in 0..h {
                    let mut s = scratch[i];
                    for l in 1..lanes {
                        s = s + scratch[l * h + i];
                    }
                    emit(i, s);
                }
            }
        }
        Ok(())
    }

    /// `emit(i, sum_{k in ks} op_A(A[i, k]) op_B(B[i, k]))` for every `i` in
    /// `items`, in ascending `i` within each block.
    ///
    /// # Safety
    ///
    /// As [`run`](Self::run) for A and B; `items` and `ks` lie inside the
    /// plan's extents and are non-empty or empty ranges of them.
    unsafe fn sums<T: Scalar, OA: ElementOp<T>, OB: ElementOp<T>>(
        &self,
        o: Origins<T>,
        items: core::ops::Range<usize>,
        ks: core::ops::Range<usize>,
        mut emit: impl FnMut(usize, T),
    ) {
        let zero = <T as Element>::zero();
        let (ka, kb) = (self.k.a, self.k.b);
        let len = ks.end - ks.start;
        if self.h_inner {
            // A short item range takes the small block: initializing the
            // large accumulator array would cost more than the call's work.
            if items.end - items.start <= SMALL_BLOCK {
                unsafe { self.h_inner_sums::<T, OA, OB, SMALL_BLOCK>(o, items, ks, emit) };
            } else {
                unsafe { self.h_inner_sums::<T, OA, OB, H_BLOCK>(o, items, ks, emit) };
            }
            return;
        }
        let contiguous = ka == 1 && kb == 1;
        for i in items {
            let pa =
                o.a.wrapping_offset(i as isize * self.h.a + ks.start as isize * ka);
            let pb =
                o.b.wrapping_offset(i as isize * self.h.b + ks.start as isize * kb);
            let s = if contiguous {
                // SAFETY: unit contracted stride; `len` elements of item `i`.
                unsafe {
                    dot_contiguous::<T, OA, OB>(
                        core::slice::from_raw_parts(pa, len),
                        core::slice::from_raw_parts(pb, len),
                    )
                }
            } else {
                // SAFETY: `len` elements of item `i` at the validated strides.
                unsafe { dot_strided::<T, OA, OB>(pa, ka, pb, kb, len) }
            };
            emit(i, s);
        }
    }

    /// The batch-inner traversal of [`sums`](Self::sums) in blocks of `B` items.
    ///
    /// # Safety
    ///
    /// As [`sums`](Self::sums), on an `h_inner` plan.
    unsafe fn h_inner_sums<T: Scalar, OA: ElementOp<T>, OB: ElementOp<T>, const B: usize>(
        &self,
        o: Origins<T>,
        items: core::ops::Range<usize>,
        ks: core::ops::Range<usize>,
        mut emit: impl FnMut(usize, T),
    ) {
        let zero = <T as Element>::zero();
        let (ka, kb) = (self.k.a, self.k.b);
        let len = ks.end - ks.start;
        let mut acc = [zero; B];
        let mut i0 = items.start;
        while i0 < items.end {
            let n = B.min(items.end - i0);
            let acc = &mut acc[..n];
            acc.fill(zero);
            // INVARIANT: unit batch stride in A and B (`h_inner`), so the
            // `n` items at one contracted index are contiguous in each.
            let mut pa = o.a.wrapping_offset(i0 as isize + ks.start as isize * ka);
            let mut pb = o.b.wrapping_offset(i0 as isize + ks.start as isize * kb);
            // SAFETY (of every slice below): `pa`/`pb` plus `r` contracted
            // steps, `r < len - kk`, address items `i0..i0 + n` at one
            // contracted index inside the validated layouts.
            let row = |p: *const T, r: isize, s: isize| unsafe {
                core::slice::from_raw_parts(p.wrapping_offset(r * s), n)
            };
            let mut kk = 0;
            // Four contracted indices per sweep of the accumulators: each
            // item still adds its products in ascending k, one rounding per
            // add, but the accumulators are loaded and stored a quarter as
            // often.
            while kk + 4 <= len {
                let (a0, a1, a2, a3) = (
                    row(pa, 0, ka),
                    row(pa, 1, ka),
                    row(pa, 2, ka),
                    row(pa, 3, ka),
                );
                let (b0, b1, b2, b3) = (
                    row(pb, 0, kb),
                    row(pb, 1, kb),
                    row(pb, 2, kb),
                    row(pb, 3, kb),
                );
                for j in 0..n {
                    let mut v = acc[j];
                    v = v + OA::apply(a0[j]) * OB::apply(b0[j]);
                    v = v + OA::apply(a1[j]) * OB::apply(b1[j]);
                    v = v + OA::apply(a2[j]) * OB::apply(b2[j]);
                    v = v + OA::apply(a3[j]) * OB::apply(b3[j]);
                    acc[j] = v;
                }
                pa = pa.wrapping_offset(4 * ka);
                pb = pb.wrapping_offset(4 * kb);
                kk += 4;
            }
            while kk < len {
                let (xa, xb) = (row(pa, 0, ka), row(pb, 0, kb));
                for ((s, &x), &y) in acc.iter_mut().zip(xa).zip(xb) {
                    *s = *s + OA::apply(x) * OB::apply(y);
                }
                pa = pa.wrapping_offset(ka);
                pb = pb.wrapping_offset(kb);
                kk += 1;
            }
            for (j, &s) in acc.iter().enumerate() {
                emit(i0 + j, s);
            }
            i0 += n;
        }
    }
}

/// A dot over two unit-stride slices of equal length, in [`DOT_LANES`]
/// independent partial sums combined pairwise, then the tail.
#[inline]
fn dot_contiguous<T: Scalar, OA: ElementOp<T>, OB: ElementOp<T>>(a: &[T], b: &[T]) -> T {
    let zero = <T as Element>::zero();
    let mut acc = [zero; DOT_LANES];
    let ca = a.chunks_exact(DOT_LANES);
    let cb = b.chunks_exact(DOT_LANES);
    let (ta, tb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for l in 0..DOT_LANES {
            acc[l] = acc[l] + OA::apply(x[l]) * OB::apply(y[l]);
        }
    }
    let mut tail = zero;
    for (&x, &y) in ta.iter().zip(tb) {
        tail = tail + OA::apply(x) * OB::apply(y);
    }
    let mut w = DOT_LANES;
    while w > 1 {
        w /= 2;
        for l in 0..w {
            acc[l] = acc[l] + acc[l + w];
        }
    }
    acc[0] + tail
}

/// A dot over `len` elements at strides `sa` and `sb`, in four partial sums.
///
/// # Safety
///
/// `a + j * sa` and `b + j * sb` are readable for every `j < len`.
#[inline]
unsafe fn dot_strided<T: Scalar, OA: ElementOp<T>, OB: ElementOp<T>>(
    a: *const T,
    sa: isize,
    b: *const T,
    sb: isize,
    len: usize,
) -> T {
    let zero = <T as Element>::zero();
    let mut acc = [zero; 4];
    let (mut pa, mut pb) = (a, b);
    let mut j = 0;
    // SAFETY (every read below): `j < len`, the caller's contract.
    while j + 4 <= len {
        for s in acc.iter_mut() {
            *s = *s + unsafe { OA::apply(*pa) * OB::apply(*pb) };
            pa = pa.wrapping_offset(sa);
            pb = pb.wrapping_offset(sb);
        }
        j += 4;
    }
    let mut tail = zero;
    while j < len {
        tail = tail + unsafe { OA::apply(*pa) * OB::apply(*pb) };
        pa = pa.wrapping_offset(sa);
        pb = pb.wrapping_offset(sb);
        j += 1;
    }
    (acc[0] + acc[2]) + (acc[1] + acc[3]) + tail
}

#[cfg(test)]
mod tests;
