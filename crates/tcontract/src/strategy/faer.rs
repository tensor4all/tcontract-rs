//! The faer strategy: copy-free fusion to one strided batched GEMM.
//!
//! The index groups M (A, D), N (B, D), K (A, B) and H (A, B, D) are each put
//! in one order and fused per operand. When every group fuses in every operand
//! that carries it, the contraction is one strided batched GEMM over the
//! caller's memory and faer computes it. Anything else is declined and runs on
//! the packed driver: this strategy never copies an operand.
//!
//! The approach follows tenferro-rs's CPU `dot_general`
//! (`tenferro-cpu/src/{dot_runtime.rs, gemm/mod.rs}` at `5a4e7fd`),
//! reimplemented on the validated [`Problem`] roles. The batched loop, with
//! its outer or inner parallel schedule, moved here from the former BLAS crate.
//!
//! # Semantics
//!
//! `D = op_D(alpha * op_A(A) * op_B(B) + beta * op_C(C))` with a C mode of
//! overwrite, in-place accumulation, or a separately described C. faer adds
//! into D with coefficient one, so the update is reduced to that form without
//! copying an operand:
//!
//! * an output conjugation distributes over the sum, flipping the conjugation
//!   of A, B and C and conjugating `alpha` and `beta`;
//! * a nonzero `beta` and the previous-D term (in-place) are applied to D by
//!   the executor's output-update pass (`D = op_D(beta * op_C(D))`, parallel,
//!   skipped when it is the identity), then faer accumulates the product;
//! * a separate C that is not D itself is first written into D by the
//!   executor's output-update pass (`D = op_D(beta * op_C(C))`, one strided
//!   pass over the output through strided-basic, see
//!   [`super::elementwise`]); faer then accumulates `op_D(alpha * op_A(A) *
//!   op_B(B))`. That pass is output-sized, not an operand normalization: A, B
//!   and C are never copied or packed and `PlanReport::materialized` stays
//!   all false. With `beta == 0` C is not read. A separate C that is D itself
//!   (same mapping, same origin) is the in-place case above.
//! * a fresh (uninitialized) destination is served by faer's overwrite-only
//!   entry ([`FaerWrite::Fresh`]) instead of a zero-fill followed by the
//!   replace path, so no separate initialization pass over D is needed.
//!
//! # Tiny square products
//!
//! A batch whose fused `m = n = k` is 2 or 3 (also 4 or 5 for `f64`) skips
//! the general GEMM for the fixed-size kernels of [`super::small_gemm`]
//! (tenferro-rs#2745): the general call's per-item setup dominates the 8 to 125
//! multiply-adds. For `f64` and `c64` those kernels run several items per SIMD
//! register.
//!
//! # Allocation
//!
//! What a call allocates on the product path is faer's, not this crate's, and
//! it depends on which kernel the target gets (tcontract-rs#162):
//!
//! * **x86_64 with AVX2 or AVX-512, the four storage types**: colmat's
//!   native kernels (`t4a-private-gemm-x86`) pack into a per-thread slab reused
//!   across calls, so a warm execute allocates nothing.
//!   `tests/faer_alloc_upper_bound.rs` pins that with a counting allocator.
//! * **Every other target, and every other scalar type**: faer falls back to
//!   `gemm-common`'s `gemm`, which allocates one RHS packing buffer per call
//!   once the product is large enough to pack (40-78 KB observed on aarch64
//!   macOS; 8 bytes more for `gemm`'s GEMV form). The buffer lives inside
//!   `gemm_basic_generic`, so it cannot be moved into an `Exec` workspace
//!   without forking `gemm-common`, which would mean owning a numerical path
//!   upstream does not test. That fallback residual is accepted as a known
//!   limitation of the non-SIMD targets rather than worked around here.

#[cfg(target_arch = "x86_64")]
use core::any::TypeId;
use core::mem::size_of;
#[cfg(any(target_arch = "x86_64", test))]
use num_complex::Complex;
use std::num::NonZeroUsize;
use tcontract_exec::{
    batch::batch_decision_within, with_faer_par, BatchDecision, BatchQuery, BatchStrategy, Exec,
    ExecError,
};
use tcontract_kernel::Element;

use crate::api::scalar::sealed::Sealed;
use crate::api::{CSpec, OperandId, Problem, Scalar};
use crate::strategy::faer_time;
use crate::strategy::fuse::{fuse_group, Fused};
use crate::strategy::small_gemm;

/// What the product may assume about the destination when it starts, decided
/// by the executor from the caller's output contract and the C mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FaerWrite {
    /// The destination already holds the whole C term, `op_D(beta * op_C(C))`;
    /// the product is added into it.
    Accumulate,
    /// The destination is initialized and its prior contents may be discarded.
    Replace,
    /// The destination's elements may be uninitialized: nothing of them is read
    /// and every element is written before the call returns.
    Fresh,
}

/// The fused batched GEMM: `[M, K]`, `[K, N]`, `[M, N]` matrices over `count`
/// items.
#[derive(Clone, Debug)]
pub(crate) struct FaerPlan {
    m: Fused,
    n: Fused,
    k: Fused,
    h: Fused,
    conj_a: bool,
    conj_b: bool,
    conj_d: bool,
}

/// Output elements up to which a separate C's output pass stays in cache and
/// is cheap whatever the K.
const SEPARATE_C_MAX_OUT: usize = 1 << 16;
/// Contracted extent from which the GEMM amortizes a separate C's output pass,
/// for operands in faer's native orientation (A unit stride along M).
const SEPARATE_C_MIN_K: usize = 512;

/// Whether faer serves a separately described C at all, where D takes one
/// extra output-sized pass at `beta != 0` before the product is accumulated.
///
/// Fitted on the measured TAPP-style rows (`separate_b1` and `separate_same`,
/// 4T/8T, `tenferro-p1-gemm` and `large-batched-gemm`; results under
/// `benchmarks/benchmarks/tcontract/contract/results/2026-10-03-phase2-w2b/`);
/// no admitted case measured below 0.92 of the packed driver. The clean
/// confirmation
/// (`benchmarks/benchmarks/tcontract/contract/results/2026-10-04-phase2-w2b-clean/`)
/// shows the declined cases lose at `beta == 0` too, where there is no pass, so
/// the gate applies to every `beta` and the packed driver serves them wholly.
/// It admits:
/// * a cache-resident output (at most 2^16 elements);
/// * a K of at least 512 with A unit-stride along M (a transposed A loses to
///   packed even without the pass);
/// * a matrix-vector shape (M or N equal to 1), where packed is far slower.
fn separate_c_pays(f: &FaerPlan, p: &Problem) -> bool {
    let r = p.roles();
    let out = r
        .m()
        .iter()
        .chain(r.n())
        .chain(r.h())
        .map(|x| x.extent())
        .fold(1usize, |a, e| a.saturating_mul(e));
    out <= SEPARATE_C_MAX_OUT
        || (f.k.extent >= SEPARATE_C_MIN_K && f.m.a == 1)
        || f.m.extent == 1
        || f.n.extent == 1
}

/// The fusion of `p`, or `None` when this strategy cannot run it copy-free with
/// full semantics, or when a separate C's output pass makes faer lose to the
/// packed driver at every `beta`.
pub(crate) fn plan(p: &Problem) -> Option<FaerPlan> {
    let r = p.roles();
    // A reduction over an axis only one input carries has no matrix to hand
    // to faer without a broadcast copy.
    if r.k().iter().any(|x| !(x.in_a() && x.in_b())) {
        return None;
    }
    use OperandId::{A, B, D};
    let plan = FaerPlan {
        m: fuse_group(r.m(), &[A, D])?,
        n: fuse_group(r.n(), &[B, D])?,
        k: fuse_group(r.k(), &[A, B])?,
        h: fuse_group(r.h(), &[A, B, D])?,
        conj_a: p.a().op().is_conj(),
        conj_b: p.b().op().is_conj(),
        conj_d: p.d().op().is_conj(),
    };
    // A separate C costs an output pass whenever `beta != 0`. Where that pass
    // makes faer lose to the packed driver, the packed driver serves every
    // `beta`; declining here is what `Plan`'s strategy choice acts on.
    if matches!(p.c_spec(), CSpec::Separate(_)) && !separate_c_pays(&plan, p) {
        return None;
    }
    Some(plan)
}

impl FaerPlan {
    /// The fixed-size kernel selection the execution makes for `T`: the same
    /// `small_gemm::supports` test `execute` applies.
    pub(crate) fn small_gemm<T: Scalar>(&self) -> crate::plan::SmallGemm {
        let (m, n, k) = (self.m.extent, self.n.extent, self.k.extent);
        if small_gemm::supports::<T>(m, n, k) {
            crate::plan::SmallGemm::Kernel { n: m }
        } else {
            crate::plan::SmallGemm::General
        }
    }

    /// The GEMM volume `m * n * k` of one batch item, saturating.
    pub(crate) fn volume(&self) -> u64 {
        [self.m.extent, self.n.extent, self.k.extent]
            .iter()
            .fold(1u64, |v, &e| v.saturating_mul(e as u64))
    }

    /// Multiply-adds of one batch item, the faer route's `item_muladds` in the
    /// shared batch vocabulary: `m * n * k`, four times for complex (faer runs
    /// four real GEMMs).
    fn item_muladds<T: Scalar>(&self) -> f64 {
        self.m.extent as f64
            * self.n.extent as f64
            * self.k.extent as f64
            * if T::IS_COMPLEX { 4.0 } else { 1.0 }
    }

    /// The batch query this plan presents to the shared decision: the plan's own
    /// per-item estimate, the faer capability's inner route, the one section
    /// a GEMM dispatches and, on a host class with a fitted row, faer's time at a
    /// width ([`super::faer_time`]; without one, ideal division). Only a team gives faer internal parallelism; a
    /// token without one runs every item `Par::Seq`, which the query says.
    fn query<T: Scalar>(&self, exec: &Exec<'_>, row: Option<faer_time::Row>) -> BatchQuery {
        let muladds = self.item_muladds::<T>();
        let query = BatchQuery::new(self.h.extent, muladds)
            .with_item_parallel(exec.token_ref().carries_team())
            .with_outer_only_when_item_serial(true)
            .with_item_sections(FAER_GEMM_SECTIONS);
        match row {
            Some(row) => query.with_item_time(faer_time::item_time(
                row,
                T::STORAGE,
                (self.m.extent, self.n.extent, self.k.extent),
                muladds,
            )),
            None => query,
        }
    }

    /// The one decision [`FaerPlan::run`] resolves, on `budget` slots of `exec`.
    pub(crate) fn decision<T: Scalar>(&self, exec: &Exec<'_>, budget: usize) -> BatchDecision {
        self.decision_with_lookup::<T>(exec, budget, || faer_time::host_row(T::STORAGE))
    }

    /// The geometry and fused strides `Plan::serial_one_item` reads to run
    /// one item directly on compact column-major slices without building views.
    pub(crate) fn one_item_spec(&self) -> OneItemSpec {
        OneItemSpec {
            items: self.h.extent,
            m: self.m.extent,
            n: self.n.extent,
            k: self.k.extent,
            ds: (self.m.d, self.n.d),
            as_: (self.m.a, self.k.a),
            bs: (self.k.b, self.n.b),
            conj_a: self.conj_a,
            conj_b: self.conj_b,
            conj_d: self.conj_d,
        }
    }

    /// [`FaerPlan::decision`] with the fitted-row lookup supplied by the caller;
    /// the lookup runs only where [`faer_time::uses_fitted_row`] says the row is
    /// read.
    pub(crate) fn decision_with_lookup<T: Scalar>(
        &self,
        exec: &Exec<'_>,
        budget: usize,
        lookup: impl FnOnce() -> Option<faer_time::Row>,
    ) -> BatchDecision {
        let row = faer_time::row_if_used(exec, budget, lookup);
        self.decision_with_row::<T>(exec, budget, row)
    }

    /// [`FaerPlan::decision`] under a given fitted row instead of this host's,
    /// so a test runs the same path on any host.
    pub(crate) fn decision_with_row<T: Scalar>(
        &self,
        exec: &Exec<'_>,
        budget: usize,
        row: Option<faer_time::Row>,
    ) -> BatchDecision {
        let query = self.query::<T>(exec, row);
        batch_decision_within(exec.batch_policy(), exec, budget, &query)
    }

    /// Participants one execution occupies on `budget` slots of `exec`: the
    /// lanes and the item threads faer actually receives ([`FaerPlan::run`]'s
    /// `item_threads` gate and unit-stride-`H` batch-inner GEMV included), for
    /// [`crate::Plan::execution_width`].
    pub(crate) fn width_within<T: Scalar>(&self, exec: &Exec<'_>, budget: usize) -> usize {
        if let Some(lanes) = self.batch_inner_gemv_lanes::<T>(exec, budget) {
            return lanes;
        }
        Self::participants(exec, self.decision::<T>(exec, budget))
    }

    /// [`FaerPlan::width_within`] under a given fitted row.
    #[cfg(test)]
    pub(crate) fn width_within_row<T: Scalar>(
        &self,
        exec: &Exec<'_>,
        budget: usize,
        row: faer_time::Row,
    ) -> usize {
        Self::participants(exec, self.decision_with_row::<T>(exec, budget, Some(row)))
    }

    /// Participants `decision` occupies on `exec`.
    fn participants(exec: &Exec<'_>, decision: BatchDecision) -> usize {
        // Without a team every item runs `Par::Seq`, so its item threads would
        // only reserve slots nothing uses.
        let item_threads = if exec.token_ref().carries_team() {
            decision.item_threads
        } else {
            1
        };
        // INVARIANT: a decision never has zero lanes or zero item threads
        // (`run` relies on the same one), and `run` occupies exactly the lanes
        // times the item threads it forks or hands to faer.
        decision.lanes * item_threads
    }

    /// Run the batched GEMM.
    ///
    /// # Safety
    ///
    /// `a`, `b` and `d` are the elements at logical index zero of non-empty
    /// layouts matching the plan's problem (K non-empty); `d` is exclusive and
    /// injective and does not alias `a` or `b`. `write` is what may be assumed
    /// about `d`: with [`FaerWrite::Accumulate`] `d` already holds the whole C
    /// term, `op_D(beta * op_C(C))` (the caller's output pass), and only
    /// `op_D(alpha * op_A(A) * op_B(B))` is added; with
    /// [`FaerWrite::Replace`] `d` is initialized and overwritten; with
    /// [`FaerWrite::Fresh`] `d`'s elements may be uninitialized and are all
    /// written without being read first.
    pub(crate) unsafe fn run<T: Scalar>(
        &self,
        exec: &mut Exec<'_>,
        alpha: T,
        a: *const T,
        b: *const T,
        write: FaerWrite,
        d: *mut T,
    ) -> Result<(), ExecError> {
        if T::PACKED_ONLY {
            return Err(ExecError::StrategyUnavailable {
                strategy: exec.batch_policy().strategy,
            });
        }
        let (mut ca, mut cb) = (self.conj_a, self.conj_b);
        let mut alpha = alpha;
        if self.conj_d {
            // conj(alpha*A*B + beta*C) = conj(alpha)*conj(A)*conj(B) + conj(beta)*conj(C);
            // the C term is already in D, conjugated by the caller's pass.
            (ca, cb) = (!ca, !cb);
            alpha = Element::conj(alpha);
        }
        let count = self.h.extent;
        // Unit-stride-H batch-inner GEMV fast path (`h.extent > 1`, `h.a == 1`,
        // `h.b == 1`, `(m == 1) ^ (n == 1)`): looping over the batch axis inside
        // turns stride-H cache-line thrashing into contiguous unit-stride SIMD
        // loads across both operands (e.g., `mf,Pmf->fP`), guarded so unsupported
        // dtypes, `[h, l, k]` strided-K layouts, tiny H/K, or thread-starved
        // shapes fall back cleanly to `faer`.
        if self.batch_inner_gemv_eligible::<T>(exec) {
            // SAFETY: validated operand pointers, non-aliasing, and `write` contract;
            // `conj_d` has already been folded into `(ca, cb, alpha)` above.
            unsafe {
                self.run_batch_inner_gemv::<T>(exec, alpha, a, ca, b, cb, write, d);
            }
            return Ok(());
        }
        // The one batch decision, resolved before any item runs. The faer
        // capability keeps the inner (team) route unless one item alone is too
        // small for a team, or the items on lanes are predicted to finish sooner
        // (#308); a forced strategy is honoured as-is. [`FaerPlan::width_within`]
        // answers from this same decision for a lane narrower than the context
        // (#176).
        let team = exec.token_ref().carries_team();
        let decision = self.decision::<T>(exec, exec.budget());
        let (ap, bp, dp) = (SendConst(a), SendConst(b), SendMut(d));
        let item = |i: usize, par: faer::Par<'_>| {
            let i = i as isize;
            // SAFETY: offsets `i * stride` stay inside the validated layouts
            // (i < count); output items are disjoint (D is injective).
            unsafe {
                self.item(
                    alpha,
                    ap.get().offset(i * self.h.a),
                    ca,
                    bp.get().offset(i * self.h.b),
                    cb,
                    write,
                    dp.get().offset(i * self.h.d),
                    par,
                )
            }
        };
        // Tiny square products skip the general GEMM (tenferro-rs#2745). The
        // strides and flags are hoisted into locals so the item loop keeps them
        // in registers across the output stores.
        let small = small_gemm::supports::<T>(self.m.extent, self.n.extent, self.k.extent);
        let small_items = |items: core::ops::Range<usize>| {
            let (m, h) = (&self.m, &self.h);
            let (ds, as_, bs) = ((m.d, self.n.d), (m.a, self.k.a), (self.k.b, self.n.b));
            let (ha, hb, hd) = (h.a, h.b, h.d);
            let accumulate = matches!(write, FaerWrite::Accumulate);
            let (ap, bp, dp) = (ap.get(), bp.get(), dp.get());
            // SAFETY: as `item`: offsets `i * stride` stay inside the validated
            // layouts and output items are disjoint.
            unsafe {
                macro_rules! run {
                    ($n:literal) => {
                        small_gemm::batch::<T, $n>(
                            items,
                            accumulate,
                            (dp, hd, ds),
                            (ap, ha, as_, ca),
                            (bp, hb, bs, cb),
                            alpha,
                        )
                    };
                }
                match m.extent {
                    2 => run!(2),
                    3 => run!(3),
                    4 => run!(4),
                    5 => run!(5),
                    // INVARIANT: `small_gemm::supports` admits only 2..=5.
                    _ => unreachable!("no fixed-size kernel for extent {}", m.extent),
                }
            }
        };
        // INVARIANT: a decision never has zero lanes or zero item threads.
        let nz = |n: usize| NonZeroUsize::new(n).unwrap_or(NonZeroUsize::MIN);
        // Without a team every item runs `Par::Seq`, so a forced split's item
        // threads would only reserve slots nothing uses.
        let item_threads = if team { decision.item_threads } else { 1 };
        if decision.lanes > 1 {
            // Each lane runs its items on the granted `item_threads`, taken from
            // the context and never chosen here (`BatchDecision`'s route contract).
            // INVARIANT: `batch_decision` keeps `lanes * item_threads <= budget`
            // (`Split` shares what is left, and `Auto` reports item threads only
            // with one lane), so splitting a token of `lanes * item_threads`
            // slots into `lanes` jobs gives every lane exactly its share, and
            // the library receives that share as a plain width through
            // `external`.
            let total = nz(decision.lanes.saturating_mul(item_threads));
            let lanes = decision.lanes;
            exec.reborrow()
                .limit(total)
                .into_token()
                .fork(lanes, |lane, mut child| {
                    // Contiguous items per lane, as the batch partition always was.
                    let items = lane * count / lanes..(lane + 1) * count / lanes;
                    if small {
                        small_items(items);
                    } else {
                        with_faer_par(child.reborrow(), |mut par| {
                            for i in items {
                                item(i, par.reborrow());
                            }
                        });
                    }
                });
        } else {
            // One pool entry (or one team section sequence) for the whole batch.
            if small {
                small_items(0..count);
            } else {
                with_faer_par(exec.token().limit(nz(item_threads)), |mut par| {
                    for i in 0..count {
                        item(i, par.reborrow());
                    }
                });
            }
        }
        Ok(())
    }

    /// One GEMM of the batch.
    ///
    /// # Safety
    ///
    /// As [`FaerPlan::run`], for one item's origins.
    #[allow(clippy::too_many_arguments)] // INVARIANT: the GEMM argument set.
    unsafe fn item<T: Scalar>(
        &self,
        alpha: T,
        a: *const T,
        ca: bool,
        b: *const T,
        cb: bool,
        write: FaerWrite,
        d: *mut T,
        par: faer::Par,
    ) {
        let (m, n, k) = (self.m.extent, self.n.extent, self.k.extent);
        // SAFETY: the caller's contract; views are read-only / exclusive as faer requires.
        unsafe {
            let (d_strides, a_strides, b_strides) = (
                (self.m.d, self.n.d),
                (self.m.a, self.k.a),
                (self.k.b, self.n.b),
            );
            match write {
                // The overwrite-only entry: faer's kernel writes every element
                // of the destination in its first depth block and never loads
                // the old value, so an uninitialized `d` needs no fill here. On
                // targets and element types without that kernel it zero-fills
                // internally and multiplies as `Replace` would.
                FaerWrite::Fresh => <T as Sealed>::matmul_uninit(
                    (m, n, k),
                    d.cast(),
                    d_strides,
                    a,
                    a_strides,
                    ca,
                    b,
                    b_strides,
                    cb,
                    alpha,
                    par,
                ),
                FaerWrite::Replace => <T as Sealed>::matmul(
                    false,
                    (m, n, k),
                    d,
                    d_strides,
                    a,
                    a_strides,
                    ca,
                    b,
                    b_strides,
                    cb,
                    alpha,
                    par,
                ),
                FaerWrite::Accumulate => <T as Sealed>::matmul(
                    true,
                    (m, n, k),
                    d,
                    d_strides,
                    a,
                    a_strides,
                    ca,
                    b,
                    b_strides,
                    cb,
                    alpha,
                    par,
                ),
            }
        };
    }
}

/// Fused extents, strides and conjugation flags of a faer plan, for
/// [`crate::Plan::serial_one_item`].
pub(crate) struct OneItemSpec {
    pub(crate) items: usize,
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) ds: (isize, isize),
    pub(crate) as_: (isize, isize),
    pub(crate) bs: (isize, isize),
    pub(crate) conj_a: bool,
    pub(crate) conj_b: bool,
    pub(crate) conj_d: bool,
}

/// Dispatches one faer GEMM performs, declared to the token's width rule: one parallel
/// region per product (the team route publishes it once).
const FAER_GEMM_SECTIONS: u32 = 1;

/// L1 block along the unit-stride batch axis `H` (`64 * 16 B = 1 KiB` per
/// accumulator array; 4 column accumulators = 4 KiB in L1).
const H_GEMV_BLK: usize = 64;
/// Streaming rate policy (bytes/ns per core) for batch-inner GEMV width selection.
const GEMV_BYTES_PER_NS: f64 = 24.0;

#[cfg(target_arch = "x86_64")]
#[inline]
fn have_avx512f() -> bool {
    use std::sync::OnceLock;
    static YES: OnceLock<bool> = OnceLock::new();
    *YES.get_or_init(|| std::is_x86_feature_detected!("avx512f"))
}

#[inline]
fn batch_inner_simd_supported<T: Scalar>() -> bool {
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

impl FaerPlan {
    /// Whether the unit-stride-`H` batch-inner GEMV fast path is strictly
    /// beneficial and SIMD-backed for this plan at `budget` slots of `exec`.
    fn batch_inner_gemv_eligible_within<T: Scalar>(&self, exec: &Exec<'_>, budget: usize) -> bool {
        if !batch_inner_simd_supported::<T>() {
            return false;
        }
        if !matches!(
            exec.batch_policy().strategy,
            BatchStrategy::Auto | BatchStrategy::Sequential
        ) {
            return false;
        }
        let h_len = self.h.extent;
        if h_len <= 1 || self.h.a != 1 || self.h.b != 1 {
            return false;
        }
        // Require at least two cache lines (128 B = 2 ZMM vectors) along `H`
        // so stride-`H` access genuinely wastes cache lines in `faer` and
        // `bi_fma4` amortizes its call boundary.
        if h_len.saturating_mul(size_of::<T>()) < 128 {
            return false;
        }
        let k_len = self.k.extent;
        if k_len < 4 {
            return false;
        }
        let (l_len, m_k, m_l) = if self.m.extent == 1 && self.n.extent > 1 {
            (self.n.extent, self.k.b, self.n.b)
        } else if self.n.extent == 1 && self.m.extent > 1 {
            (self.m.extent, self.k.a, self.m.a)
        } else {
            return false;
        };
        // Only run the `l`-outer / `kk`-inner streaming order when `k` is the
        // inner matrix stride (`|m_k| <= |m_l|`, e.g. `[h, k, l]` layout).
        // When `|m_k| > |m_l|` (`[h, l, k]`), stepping `kk` innermost jumps by
        // megabytes per iteration and thrashes TLB/DRAM.
        if m_k.unsigned_abs() > m_l.unsigned_abs() {
            return false;
        }
        // Ensure multi-threaded runs can saturate `lanes` without starving
        // cores (either along `L` or along `H`).
        let budget = budget.max(1);
        if budget > 1 && !matches!(exec.batch_policy().strategy, BatchStrategy::Sequential) {
            let align = (64 / size_of::<T>()).max(1);
            if l_len < 4 * budget && h_len < align * budget {
                return false;
            }
        }
        true
    }

    fn batch_inner_gemv_eligible<T: Scalar>(&self, exec: &Exec<'_>) -> bool {
        self.batch_inner_gemv_eligible_within::<T>(exec, exec.budget())
    }

    /// Exact active participant count for [`run_batch_inner_gemv`] at `budget`
    /// slots of `exec`, or `None` when the fast path is declined.
    fn batch_inner_gemv_lanes<T: Scalar>(&self, exec: &Exec<'_>, budget: usize) -> Option<usize> {
        if !self.batch_inner_gemv_eligible_within::<T>(exec, budget) {
            return None;
        }
        let h_len = self.h.extent;
        let k_len = self.k.extent;
        let l_len = if self.m.extent == 1 {
            self.n.extent
        } else {
            self.m.extent
        };
        let bytes = (h_len as f64) * (l_len as f64) * (k_len as f64) * (size_of::<T>() as f64);
        let serial_ns = bytes / GEMV_BYTES_PER_NS;
        let budget = budget.max(1);
        let lanes = if matches!(exec.batch_policy().strategy, BatchStrategy::Sequential) {
            1
        } else {
            exec.width_for(serial_ns, 1).min(budget)
        };
        let actual = if lanes <= 1 {
            1
        } else if l_len >= 4 * lanes {
            let chunk = l_len.div_ceil(lanes).next_multiple_of(4);
            l_len.div_ceil(chunk).max(1)
        } else {
            let align = (64 / size_of::<T>()).max(1);
            let h_chunk = h_len.div_ceil(lanes).next_multiple_of(align);
            h_len.div_ceil(h_chunk).max(1)
        };
        Some(actual)
    }

    /// Unit-stride-`H` batch-inner GEMV for `h > 1, h.a == 1, h.b == 1` and
    /// `(m == 1) ^ (n == 1)`.
    ///
    /// # Safety
    /// Same contract as [`FaerPlan::run`], with `conj_d` already absorbed into
    /// `(ca, cb, alpha)`.
    unsafe fn run_batch_inner_gemv<T: Scalar>(
        &self,
        exec: &mut Exec<'_>,
        alpha: T,
        a: *const T,
        ca: bool,
        b: *const T,
        cb: bool,
        write: FaerWrite,
        d: *mut T,
    ) {
        let h_len = self.h.extent;
        let k_len = self.k.extent;
        let (l_len, v_ptr, v_k, cv, m_ptr, m_k, m_l, cm, d_h, d_l) = if self.m.extent == 1 {
            (
                self.n.extent,
                a,
                self.k.a,
                ca,
                b,
                self.k.b,
                self.n.b,
                cb,
                self.h.d,
                self.n.d,
            )
        } else {
            (
                self.m.extent,
                b,
                self.k.b,
                cb,
                a,
                self.k.a,
                self.m.a,
                ca,
                self.h.d,
                self.m.d,
            )
        };
        let cv = cv && T::IS_COMPLEX;
        let cm = cm && T::IS_COMPLEX;

        let bytes = (h_len as f64) * (l_len as f64) * (k_len as f64) * (size_of::<T>() as f64);
        let serial_ns = bytes / GEMV_BYTES_PER_NS;
        let budget = exec.budget().max(1);
        let lanes = if matches!(exec.batch_policy().strategy, BatchStrategy::Sequential) {
            1
        } else {
            exec.width_for(serial_ns, 1).min(budget)
        };

        let (vp, mp, dp) = (SendConst(v_ptr), SendConst(m_ptr), SendMut(d));
        let run_range = move |h_lo: usize, h_hi: usize, l_lo: usize, l_hi: usize| {
            // SAFETY: caller's contract; `(h_lo..h_hi) x (l_lo..l_hi)` partitions
            // output elements disjointly.
            unsafe {
                batch_inner_gemv_range::<T>(
                    vp.get(),
                    v_k,
                    cv,
                    mp.get(),
                    m_k,
                    m_l,
                    cm,
                    dp.get(),
                    d_h,
                    d_l,
                    h_lo..h_hi,
                    k_len,
                    l_lo..l_hi,
                    alpha,
                    write,
                );
            }
        };

        if lanes <= 1 {
            run_range(0, h_len, 0, l_len);
        } else if l_len >= 4 * lanes {
            // Align chunk size to 4 elements (64 B for c64) to minimize cache-line
            // sharing on `D` when `d_l == 1`, without starving any lane.
            let chunk = l_len.div_ceil(lanes).next_multiple_of(4);
            let actual_lanes = l_len.div_ceil(chunk);
            if actual_lanes <= 1 {
                run_range(0, h_len, 0, l_len);
            } else {
                exec.token().fork(actual_lanes, |lane, _| {
                    let l_lo = lane * chunk;
                    let l_hi = (l_lo + chunk).min(l_len);
                    if l_lo < l_hi {
                        run_range(0, h_len, l_lo, l_hi);
                    }
                });
            }
        } else {
            // When `L` is narrow (`l_len < 4 * lanes`), split `H` on 64-byte
            // boundaries instead so every lane stays active with zero false sharing.
            let align = (64 / size_of::<T>()).max(1);
            let h_chunk = h_len.div_ceil(lanes).next_multiple_of(align);
            let actual_lanes = h_len.div_ceil(h_chunk);
            if actual_lanes <= 1 {
                run_range(0, h_len, 0, l_len);
            } else {
                exec.token().fork(actual_lanes, |lane, _| {
                    let h_lo = lane * h_chunk;
                    let h_hi = (h_lo + h_chunk).min(h_len);
                    if h_lo < h_hi {
                        run_range(h_lo, h_hi, 0, l_len);
                    }
                });
            }
        }
    }
}

unsafe fn batch_inner_gemv_range<T: Scalar>(
    v_ptr: *const T,
    v_k: isize,
    cv: bool,
    m_ptr: *const T,
    m_k: isize,
    m_l: isize,
    cm: bool,
    d_ptr: *mut T,
    d_h: isize,
    d_l: isize,
    h_range: core::ops::Range<usize>,
    k_len: usize,
    l_range: core::ops::Range<usize>,
    alpha: T,
    write: FaerWrite,
) {
    let zero = <T as Element>::zero();
    let one = <T as Element>::one();
    let alpha_one = alpha == one;
    let accumulate = matches!(write, FaerWrite::Accumulate);

    let mut acc0 = [zero; H_GEMV_BLK];
    let mut acc1 = [zero; H_GEMV_BLK];
    let mut acc2 = [zero; H_GEMV_BLK];
    let mut acc3 = [zero; H_GEMV_BLK];

    let mut l0 = l_range.start;
    while l0 + 4 <= l_range.end {
        let mut h0 = h_range.start;
        while h0 < h_range.end {
            let hb = H_GEMV_BLK.min(h_range.end - h0);
            let (a0, a1, a2, a3) = (
                &mut acc0[..hb],
                &mut acc1[..hb],
                &mut acc2[..hb],
                &mut acc3[..hb],
            );
            a0.fill(zero);
            a1.fill(zero);
            a2.fill(zero);
            a3.fill(zero);

            let v_base = v_ptr.add(h0);
            let m0_base = m_ptr.offset(h0 as isize + (l0 as isize) * m_l);
            let m1_base = m_ptr.offset(h0 as isize + ((l0 + 1) as isize) * m_l);
            let m2_base = m_ptr.offset(h0 as isize + ((l0 + 2) as isize) * m_l);
            let m3_base = m_ptr.offset(h0 as isize + ((l0 + 3) as isize) * m_l);

            for kk in 0..k_len {
                let kk_i = kk as isize;
                let vk = v_base.offset(kk_i * v_k);
                let mk_off = kk_i * m_k;
                bi_fma4::<T>(
                    a0,
                    a1,
                    a2,
                    a3,
                    vk,
                    m0_base.offset(mk_off),
                    m1_base.offset(mk_off),
                    m2_base.offset(mk_off),
                    m3_base.offset(mk_off),
                    cv,
                    cm,
                );
            }

            let d_l0 = (l0 as isize) * d_l;
            for j in 0..hb {
                let row_off = ((h0 + j) as isize) * d_h + d_l0;
                let vals = if alpha_one {
                    [a0[j], a1[j], a2[j], a3[j]]
                } else {
                    [a0[j] * alpha, a1[j] * alpha, a2[j] * alpha, a3[j] * alpha]
                };
                if accumulate {
                    for (r, &v) in vals.iter().enumerate() {
                        let slot = d_ptr.offset(row_off + (r as isize) * d_l);
                        *slot = *slot + v;
                    }
                } else {
                    for (r, &v) in vals.iter().enumerate() {
                        let slot = d_ptr.offset(row_off + (r as isize) * d_l);
                        slot.write(v);
                    }
                }
            }
            h0 += hb;
        }
        l0 += 4;
    }

    while l0 < l_range.end {
        let mut h0 = h_range.start;
        while h0 < h_range.end {
            let hb = H_GEMV_BLK.min(h_range.end - h0);
            let a0 = &mut acc0[..hb];
            a0.fill(zero);

            let v_base = v_ptr.add(h0);
            let m0_base = m_ptr.offset(h0 as isize + (l0 as isize) * m_l);

            for kk in 0..k_len {
                let kk_i = kk as isize;
                bi_fma1::<T>(
                    a0,
                    v_base.offset(kk_i * v_k),
                    m0_base.offset(kk_i * m_k),
                    cv,
                    cm,
                );
            }

            let d_l0 = (l0 as isize) * d_l;
            for j in 0..hb {
                let val = if alpha_one { a0[j] } else { a0[j] * alpha };
                let slot = d_ptr.offset(((h0 + j) as isize) * d_h + d_l0);
                if accumulate {
                    *slot = *slot + val;
                } else {
                    slot.write(val);
                }
            }
            h0 += hb;
        }
        l0 += 1;
    }
}

#[inline(always)]
unsafe fn bi_fma4<T: Scalar>(
    a0: &mut [T],
    a1: &mut [T],
    a2: &mut [T],
    a3: &mut [T],
    vp: *const T,
    m0: *const T,
    m1: *const T,
    m2: *const T,
    m3: *const T,
    cv: bool,
    cm: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() && have_avx512f() {
        let len = a0.len();
        bi_fma4_c64_avx512(
            core::slice::from_raw_parts_mut(a0.as_mut_ptr() as *mut Complex<f64>, len),
            core::slice::from_raw_parts_mut(a1.as_mut_ptr() as *mut Complex<f64>, len),
            core::slice::from_raw_parts_mut(a2.as_mut_ptr() as *mut Complex<f64>, len),
            core::slice::from_raw_parts_mut(a3.as_mut_ptr() as *mut Complex<f64>, len),
            vp as *const Complex<f64>,
            m0 as *const Complex<f64>,
            m1 as *const Complex<f64>,
            m2 as *const Complex<f64>,
            m3 as *const Complex<f64>,
            cv,
            cm,
        );
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<f64>() && have_avx512f() {
        let len = a0.len();
        bi_fma4_f64_avx512(
            core::slice::from_raw_parts_mut(a0.as_mut_ptr() as *mut f64, len),
            core::slice::from_raw_parts_mut(a1.as_mut_ptr() as *mut f64, len),
            core::slice::from_raw_parts_mut(a2.as_mut_ptr() as *mut f64, len),
            core::slice::from_raw_parts_mut(a3.as_mut_ptr() as *mut f64, len),
            vp as *const f64,
            m0 as *const f64,
            m1 as *const f64,
            m2 as *const f64,
            m3 as *const f64,
        );
        return;
    }
    let n = a0.len();
    for j in 0..n {
        let mut vj = *vp.add(j);
        if cv {
            vj = Element::conj(vj);
        }
        let mut u0 = *m0.add(j);
        let mut u1 = *m1.add(j);
        let mut u2 = *m2.add(j);
        let mut u3 = *m3.add(j);
        if cm {
            u0 = Element::conj(u0);
            u1 = Element::conj(u1);
            u2 = Element::conj(u2);
            u3 = Element::conj(u3);
        }
        a0[j] = a0[j] + vj * u0;
        a1[j] = a1[j] + vj * u1;
        a2[j] = a2[j] + vj * u2;
        a3[j] = a3[j] + vj * u3;
    }
}

#[inline(always)]
unsafe fn bi_fma1<T: Scalar>(a0: &mut [T], vp: *const T, m0: *const T, cv: bool, cm: bool) {
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() && have_avx512f() {
        let len = a0.len();
        bi_fma1_c64_avx512(
            core::slice::from_raw_parts_mut(a0.as_mut_ptr() as *mut Complex<f64>, len),
            vp as *const Complex<f64>,
            m0 as *const Complex<f64>,
            cv,
            cm,
        );
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<f64>() && have_avx512f() {
        let len = a0.len();
        bi_fma1_f64_avx512(
            core::slice::from_raw_parts_mut(a0.as_mut_ptr() as *mut f64, len),
            vp as *const f64,
            m0 as *const f64,
        );
        return;
    }
    let n = a0.len();
    for j in 0..n {
        let mut vj = *vp.add(j);
        if cv {
            vj = Element::conj(vj);
        }
        let mut u0 = *m0.add(j);
        if cm {
            u0 = Element::conj(u0);
        }
        a0[j] = a0[j] + vj * u0;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn bi_fma4_c64_avx512(
    a0: &mut [Complex<f64>],
    a1: &mut [Complex<f64>],
    a2: &mut [Complex<f64>],
    a3: &mut [Complex<f64>],
    vp: *const Complex<f64>,
    m0: *const Complex<f64>,
    m1: *const Complex<f64>,
    m2: *const Complex<f64>,
    m3: *const Complex<f64>,
    cv: bool,
    cm: bool,
) {
    use core::arch::x86_64::*;

    let sign_even = _mm512_set_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
    let sign_odd = _mm512_set_pd(-0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0);
    let sign_all = _mm512_set1_pd(-0.0);
    let zero = _mm512_setzero_pd();

    let mask_re = if cm { sign_odd } else { zero };
    let mask_im = match (cv, cm) {
        (false, false) => sign_even,
        (true, false) => sign_odd,
        (false, true) => zero,
        (true, true) => sign_all,
    };

    let n = a0.len();
    let pv = vp as *const f64;
    let pm0 = m0 as *const f64;
    let pm1 = m1 as *const f64;
    let pm2 = m2 as *const f64;
    let pm3 = m3 as *const f64;
    let pa0 = a0.as_mut_ptr() as *mut f64;
    let pa1 = a1.as_mut_ptr() as *mut f64;
    let pa2 = a2.as_mut_ptr() as *mut f64;
    let pa3 = a3.as_mut_ptr() as *mut f64;

    let mut j = 0usize;
    while j + 4 <= n {
        let off = 2 * j;
        let vv = _mm512_loadu_pd(pv.add(off));
        let vre = _mm512_xor_pd(_mm512_movedup_pd(vv), mask_re);
        let vim = _mm512_xor_pd(_mm512_permute_pd::<0b11111111>(vv), mask_im);

        let u0 = _mm512_loadu_pd(pm0.add(off));
        let s0 = _mm512_permute_pd::<0b01010101>(u0);
        let mut r0 = _mm512_loadu_pd(pa0.add(off));
        r0 = _mm512_fmadd_pd(u0, vre, r0);
        r0 = _mm512_fmadd_pd(s0, vim, r0);
        _mm512_storeu_pd(pa0.add(off), r0);

        let u1 = _mm512_loadu_pd(pm1.add(off));
        let s1 = _mm512_permute_pd::<0b01010101>(u1);
        let mut r1 = _mm512_loadu_pd(pa1.add(off));
        r1 = _mm512_fmadd_pd(u1, vre, r1);
        r1 = _mm512_fmadd_pd(s1, vim, r1);
        _mm512_storeu_pd(pa1.add(off), r1);

        let u2 = _mm512_loadu_pd(pm2.add(off));
        let s2 = _mm512_permute_pd::<0b01010101>(u2);
        let mut r2 = _mm512_loadu_pd(pa2.add(off));
        r2 = _mm512_fmadd_pd(u2, vre, r2);
        r2 = _mm512_fmadd_pd(s2, vim, r2);
        _mm512_storeu_pd(pa2.add(off), r2);

        let u3 = _mm512_loadu_pd(pm3.add(off));
        let s3 = _mm512_permute_pd::<0b01010101>(u3);
        let mut r3 = _mm512_loadu_pd(pa3.add(off));
        r3 = _mm512_fmadd_pd(u3, vre, r3);
        r3 = _mm512_fmadd_pd(s3, vim, r3);
        _mm512_storeu_pd(pa3.add(off), r3);

        j += 4;
    }
    while j < n {
        let vj = if cv { (*vp.add(j)).conj() } else { *vp.add(j) };
        let u0 = if cm { (*m0.add(j)).conj() } else { *m0.add(j) };
        let u1 = if cm { (*m1.add(j)).conj() } else { *m1.add(j) };
        let u2 = if cm { (*m2.add(j)).conj() } else { *m2.add(j) };
        let u3 = if cm { (*m3.add(j)).conj() } else { *m3.add(j) };
        a0[j] += vj * u0;
        a1[j] += vj * u1;
        a2[j] += vj * u2;
        a3[j] += vj * u3;
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn bi_fma1_c64_avx512(
    a0: &mut [Complex<f64>],
    vp: *const Complex<f64>,
    m0: *const Complex<f64>,
    cv: bool,
    cm: bool,
) {
    use core::arch::x86_64::*;

    let sign_even = _mm512_set_pd(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
    let sign_odd = _mm512_set_pd(-0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0);
    let sign_all = _mm512_set1_pd(-0.0);
    let zero = _mm512_setzero_pd();

    let mask_re = if cm { sign_odd } else { zero };
    let mask_im = match (cv, cm) {
        (false, false) => sign_even,
        (true, false) => sign_odd,
        (false, true) => zero,
        (true, true) => sign_all,
    };

    let n = a0.len();
    let pv = vp as *const f64;
    let pm0 = m0 as *const f64;
    let pa0 = a0.as_mut_ptr() as *mut f64;
    let mut j = 0usize;
    while j + 4 <= n {
        let off = 2 * j;
        let vv = _mm512_loadu_pd(pv.add(off));
        let vre = _mm512_xor_pd(_mm512_movedup_pd(vv), mask_re);
        let vim = _mm512_xor_pd(_mm512_permute_pd::<0b11111111>(vv), mask_im);
        let u0 = _mm512_loadu_pd(pm0.add(off));
        let s0 = _mm512_permute_pd::<0b01010101>(u0);
        let mut r0 = _mm512_loadu_pd(pa0.add(off));
        r0 = _mm512_fmadd_pd(u0, vre, r0);
        r0 = _mm512_fmadd_pd(s0, vim, r0);
        _mm512_storeu_pd(pa0.add(off), r0);
        j += 4;
    }
    while j < n {
        let vj = if cv { (*vp.add(j)).conj() } else { *vp.add(j) };
        let u0 = if cm { (*m0.add(j)).conj() } else { *m0.add(j) };
        a0[j] += vj * u0;
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn bi_fma4_f64_avx512(
    a0: &mut [f64],
    a1: &mut [f64],
    a2: &mut [f64],
    a3: &mut [f64],
    vp: *const f64,
    m0: *const f64,
    m1: *const f64,
    m2: *const f64,
    m3: *const f64,
) {
    use core::arch::x86_64::*;

    let n = a0.len();
    let pa0 = a0.as_mut_ptr();
    let pa1 = a1.as_mut_ptr();
    let pa2 = a2.as_mut_ptr();
    let pa3 = a3.as_mut_ptr();
    let mut j = 0usize;
    while j + 8 <= n {
        let vv = _mm512_loadu_pd(vp.add(j));
        let r0 = _mm512_fmadd_pd(_mm512_loadu_pd(m0.add(j)), vv, _mm512_loadu_pd(pa0.add(j)));
        _mm512_storeu_pd(pa0.add(j), r0);
        let r1 = _mm512_fmadd_pd(_mm512_loadu_pd(m1.add(j)), vv, _mm512_loadu_pd(pa1.add(j)));
        _mm512_storeu_pd(pa1.add(j), r1);
        let r2 = _mm512_fmadd_pd(_mm512_loadu_pd(m2.add(j)), vv, _mm512_loadu_pd(pa2.add(j)));
        _mm512_storeu_pd(pa2.add(j), r2);
        let r3 = _mm512_fmadd_pd(_mm512_loadu_pd(m3.add(j)), vv, _mm512_loadu_pd(pa3.add(j)));
        _mm512_storeu_pd(pa3.add(j), r3);
        j += 8;
    }
    while j < n {
        let vj = *vp.add(j);
        a0[j] += vj * *m0.add(j);
        a1[j] += vj * *m1.add(j);
        a2[j] += vj * *m2.add(j);
        a3[j] += vj * *m3.add(j);
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn bi_fma1_f64_avx512(a0: &mut [f64], vp: *const f64, m0: *const f64) {
    use core::arch::x86_64::*;

    let n = a0.len();
    let pa0 = a0.as_mut_ptr();
    let mut j = 0usize;
    while j + 8 <= n {
        let vv = _mm512_loadu_pd(vp.add(j));
        let r0 = _mm512_fmadd_pd(_mm512_loadu_pd(m0.add(j)), vv, _mm512_loadu_pd(pa0.add(j)));
        _mm512_storeu_pd(pa0.add(j), r0);
        j += 8;
    }
    while j < n {
        a0[j] += *vp.add(j) * *m0.add(j);
        j += 1;
    }
}

/// Raw pointers moved into a pool closure.
#[derive(Clone, Copy)]
struct SendConst<T>(*const T);
impl<T> SendConst<T> {
    fn get(self) -> *const T {
        self.0
    }
}
// SAFETY: only dereferenced under the validated contracts documented at use.
unsafe impl<T> core::marker::Send for SendConst<T> {}
unsafe impl<T> Sync for SendConst<T> {}

#[derive(Clone, Copy)]
struct SendMut<T>(*mut T);
impl<T> SendMut<T> {
    fn get(self) -> *mut T {
        self.0
    }
}
// SAFETY: as `Send`; writes are to disjoint, injective regions.
unsafe impl<T> core::marker::Send for SendMut<T> {}
unsafe impl<T> Sync for SendMut<T> {}

#[cfg(test)]
mod batch_inner_gemv_tests {
    use super::*;
    use crate::api::{CSpec, DType, Labels, LayoutSpec, Op, OperandSpec, Problem};
    use crate::{Plan, PlanConfig};
    use strided_view::{StridedView, StridedViewMut};
    use tcontract_exec::{Exec, Pool};

    #[test]
    fn batch_inner_gemv_matches_packed_across_conjugations() {
        // `mf,Pmf->fP` shape (`fae.cd_inner_v` layout, smaller extents)
        let (h, k, l) = (37usize, 13usize, 19usize);
        let dims_a = [h, k];
        let strides_a = [1isize, h as isize];
        let dims_b = [h, k, l];
        let strides_b = [1isize, h as isize, (h * k) as isize];
        let dims_d = [l, h];
        let strides_d = [1isize, l as isize];

        let a: Vec<Complex<f64>> = (0..h * k)
            .map(|i| {
                Complex::new(
                    ((i * 3 + 1) % 13) as f64 * 0.1 - 0.6,
                    ((i * 7 + 2) % 11) as f64 * 0.1 - 0.5,
                )
            })
            .collect();
        let b: Vec<Complex<f64>> = (0..h * k * l)
            .map(|i| {
                Complex::new(
                    ((i * 5 + 3) % 17) as f64 * 0.1 - 0.8,
                    ((i * 11 + 1) % 19) as f64 * 0.1 - 0.9,
                )
            })
            .collect();

        for &(ca, cb, cd) in &[
            (Op::Identity, Op::Identity, Op::Identity),
            (Op::Conjugate, Op::Identity, Op::Identity),
            (Op::Identity, Op::Conjugate, Op::Identity),
            (Op::Conjugate, Op::Conjugate, Op::Identity),
            (Op::Identity, Op::Conjugate, Op::Conjugate),
        ] {
            let prob = Problem::from_labels(
                DType::C64,
                OperandSpec::new(LayoutSpec::new(&dims_a, &strides_a, 0).unwrap()).with_op(ca),
                OperandSpec::new(LayoutSpec::new(&dims_b, &strides_b, 0).unwrap()).with_op(cb),
                CSpec::Absent,
                OperandSpec::new(LayoutSpec::new(&dims_d, &strides_d, 0).unwrap()).with_op(cd),
                &Labels::new(&[0, 1], &[0, 1, 2], &[2, 0]),
            )
            .unwrap();
            let plan_ref = Plan::<Complex<f64>>::new(&prob, &PlanConfig::packed()).unwrap();
            let plan_cand = Plan::<Complex<f64>>::new(&prob, &PlanConfig::default()).unwrap();

            let av = StridedView::new(&a, &dims_a, &strides_a, 0).unwrap();
            let bv = StridedView::new(&b, &dims_b, &strides_b, 0).unwrap();
            let alpha = Complex::new(1.2, -0.3);

            let mut d_ref = vec![Complex::new(0.0, 0.0); h * l];
            let mut d_1t = vec![Complex::new(0.0, 0.0); h * l];
            let mut d_4t = vec![Complex::new(0.0, 0.0); h * l];

            plan_ref
                .execute_into(
                    &mut Exec::serial(),
                    alpha,
                    &av,
                    &bv,
                    &mut StridedViewMut::new(&mut d_ref, &dims_d, &strides_d, 0).unwrap(),
                )
                .unwrap();
            plan_cand
                .execute_into(
                    &mut Exec::serial(),
                    alpha,
                    &av,
                    &bv,
                    &mut StridedViewMut::new(&mut d_1t, &dims_d, &strides_d, 0).unwrap(),
                )
                .unwrap();
            let tp = threadteam::Pool::builder().threads(4).build().unwrap();
            let pool = Pool::borrow(&tp);
            let mut exec = Exec::new(&pool, 4).unwrap();
            plan_cand
                .execute_into(
                    &mut exec,
                    alpha,
                    &av,
                    &bv,
                    &mut StridedViewMut::new(&mut d_4t, &dims_d, &strides_d, 0).unwrap(),
                )
                .unwrap();

            assert_eq!(d_1t, d_4t, "4T must match 1T bitwise");
            let max_err = d_1t
                .iter()
                .zip(&d_ref)
                .map(|(x, y)| (*x - *y).norm())
                .fold(0.0f64, f64::max);
            assert!(max_err < 1e-11, "batch_inner_gemv mismatch: {max_err}");
        }
    }

    #[test]
    fn batch_inner_gemv_f64_and_narrow_l_4t_h_split_match_packed() {
        // Real f64 with narrow `l = 5 < 4 * lanes` and `H = 16384, K = 55`
        // (4.51M MACs, so Auto `batch_budget` stays > 1 on every shipped host
        // class including both 15.6 and 27.0 MAC/ns rows), exercising
        // `bi_fma4_f64_avx512`, `bi_fma1_f64_avx512`, and multi-lane `h_range`
        // splitting at `execution_width > 1`.
        let (h, k, l) = (16_384usize, 55usize, 5usize);
        let dims_a = [h, k];
        let strides_a = [1isize, h as isize];
        let dims_b = [h, k, l];
        let strides_b = [1isize, h as isize, (h * k) as isize];
        let dims_d = [l, h];
        let strides_d = [1isize, l as isize];

        let a: Vec<f64> = (0..h * k)
            .map(|i| ((i * 7 + 3) % 29) as f64 * 0.1 - 1.4)
            .collect();
        let b: Vec<f64> = (0..h * k * l)
            .map(|i| ((i * 11 + 5) % 31) as f64 * 0.1 - 1.5)
            .collect();

        let prob = Problem::from_labels(
            DType::F64,
            OperandSpec::new(LayoutSpec::new(&dims_a, &strides_a, 0).unwrap()),
            OperandSpec::new(LayoutSpec::new(&dims_b, &strides_b, 0).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&dims_d, &strides_d, 0).unwrap()),
            &Labels::new(&[0, 1], &[0, 1, 2], &[2, 0]),
        )
        .unwrap();
        let fp = super::plan(&prob).unwrap();
        let plan_ref = Plan::<f64>::new(&prob, &PlanConfig::packed()).unwrap();
        let plan_cand = Plan::<f64>::new(&prob, &PlanConfig::default()).unwrap();
        assert_eq!(plan_cand.report().algorithm, crate::Algorithm::Faer);

        let av = StridedView::new(&a, &dims_a, &strides_a, 0).unwrap();
        let bv = StridedView::new(&b, &dims_b, &strides_b, 0).unwrap();
        let mut d_ref = vec![0.0f64; h * l];
        let mut d_1t = vec![0.0f64; h * l];
        let mut d_4t = vec![0.0f64; h * l];

        plan_ref
            .execute_into(
                &mut Exec::serial(),
                1.25,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_ref, &dims_d, &strides_d, 0).unwrap(),
            )
            .unwrap();
        plan_cand
            .execute_into(
                &mut Exec::serial(),
                1.25,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_1t, &dims_d, &strides_d, 0).unwrap(),
            )
            .unwrap();
        let tp = threadteam::Pool::builder().threads(4).build().unwrap();
        let pool = Pool::borrow(&tp);
        let mut exec = Exec::new(&pool, 4).unwrap();
        let w4 = plan_cand
            .execution_width(&exec, 4, 1.25, crate::OutputContract::Fresh)
            .unwrap()
            .unwrap()
            .get();
        assert!(w4 > 1, "expected multi-lane execution_width > 1, got {w4}");
        assert!(l < 4 * w4, "narrow l must select the H-split branch");
        if batch_inner_simd_supported::<f64>() {
            let narrowed = plan_cand.batch_budget(&exec, 4);
            assert_eq!(fp.batch_inner_gemv_lanes::<f64>(&exec, narrowed), Some(w4));
        }
        plan_cand
            .execute_into(
                &mut exec,
                1.25,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_4t, &dims_d, &strides_d, 0).unwrap(),
            )
            .unwrap();
        assert_eq!(d_1t, d_4t, "4T h-split must match 1T bitwise");
        let max_err = d_1t
            .iter()
            .zip(&d_ref)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-11, "f64 batch_inner_gemv mismatch: {max_err}");

        // Guard checks: `[h, l, k]` layout (`|m_k| > |m_l|`) and tiny `h` must be declined.
        let prob_hlk = Problem::from_labels(
            DType::C64,
            OperandSpec::new(LayoutSpec::new(&[32, 16], &[1, 32], 0).unwrap()),
            OperandSpec::new(LayoutSpec::new(&[32, 16, 16], &[1, 32 * 16, 32], 0).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&[16, 32], &[1, 16], 0).unwrap()),
            &Labels::new(&[0, 1], &[0, 1, 2], &[2, 0]),
        )
        .unwrap();
        let fp_hlk = super::plan(&prob_hlk).unwrap();
        assert!(
            !fp_hlk.batch_inner_gemv_eligible::<Complex<f64>>(&Exec::serial()),
            "|m_k| > |m_l| must decline batch_inner_gemv"
        );
        assert!(
            !fp_hlk.batch_inner_gemv_eligible::<f32>(&Exec::serial()),
            "f32 must decline batch_inner_gemv"
        );
    }

    #[test]
    fn batch_inner_gemv_n1_branch_and_accumulate_match_packed() {
        // Swapped role (`m > 1, n == 1`, `A` is 3D `[h, k, l]` and `B` is 2D `[h, k]`)
        // plus `FaerWrite::Accumulate` via `execute_into_accum` (`beta = 1` and
        // non-unit `beta`, with and without `conj_d`) and `execution_width` parity.
        let (h, k, l) = (37usize, 13usize, 19usize);
        let dims_a = [h, k, l];
        let strides_a = [1isize, h as isize, (h * k) as isize];
        let dims_b = [h, k];
        let strides_b = [1isize, h as isize];
        let dims_d = [l, h];
        let strides_d = [1isize, l as isize];

        let a: Vec<Complex<f64>> = (0..h * k * l)
            .map(|i| {
                Complex::new(
                    ((i * 5 + 3) % 17) as f64 * 0.1 - 0.8,
                    ((i * 11 + 1) % 19) as f64 * 0.1 - 0.9,
                )
            })
            .collect();
        let b: Vec<Complex<f64>> = (0..h * k)
            .map(|i| {
                Complex::new(
                    ((i * 3 + 1) % 13) as f64 * 0.1 - 0.6,
                    ((i * 7 + 2) % 11) as f64 * 0.1 - 0.5,
                )
            })
            .collect();
        let d_init: Vec<Complex<f64>> = (0..h * l)
            .map(|i| {
                Complex::new(
                    ((i * 13 + 7) % 23) as f64 * 0.05 - 0.5,
                    ((i * 9 + 4) % 17) as f64 * 0.05 - 0.4,
                )
            })
            .collect();

        for &(ca, cb, cd, beta) in &[
            (
                Op::Identity,
                Op::Conjugate,
                Op::Identity,
                Complex::new(1.0, 0.0),
            ),
            (
                Op::Conjugate,
                Op::Identity,
                Op::Conjugate,
                Complex::new(-0.4, 0.7),
            ),
        ] {
            let prob = Problem::from_labels(
                DType::C64,
                OperandSpec::new(LayoutSpec::new(&dims_a, &strides_a, 0).unwrap()).with_op(ca),
                OperandSpec::new(LayoutSpec::new(&dims_b, &strides_b, 0).unwrap()).with_op(cb),
                CSpec::Output(Op::Identity),
                OperandSpec::new(LayoutSpec::new(&dims_d, &strides_d, 0).unwrap()).with_op(cd),
                &Labels::new(&[0, 1, 2], &[0, 1], &[2, 0]),
            )
            .unwrap();
            let fp = super::plan(&prob).unwrap();
            assert_eq!(fp.n.extent, 1);
            assert_eq!(fp.m.extent, l);
            if batch_inner_simd_supported::<Complex<f64>>() {
                assert!(
                    fp.batch_inner_gemv_eligible::<Complex<f64>>(&Exec::serial()),
                    "n==1 unit-stride-H shape must enter batch_inner_gemv on AVX-512F"
                );
            }

            let plan_ref = Plan::<Complex<f64>>::new(&prob, &PlanConfig::packed()).unwrap();
            let plan_cand = Plan::<Complex<f64>>::new(&prob, &PlanConfig::default()).unwrap();
            assert_eq!(plan_cand.report().algorithm, crate::Algorithm::Faer);

            let av = StridedView::new(&a, &dims_a, &strides_a, 0).unwrap();
            let bv = StridedView::new(&b, &dims_b, &strides_b, 0).unwrap();
            let alpha = Complex::new(1.2, -0.3);

            let mut d_ref = d_init.clone();
            let mut d_1t = d_init.clone();
            let mut d_4t = d_init.clone();

            plan_ref
                .execute_into_accum(
                    &mut Exec::serial(),
                    alpha,
                    &av,
                    &bv,
                    beta,
                    crate::api::AccumulationSource::Output,
                    &mut StridedViewMut::new(&mut d_ref, &dims_d, &strides_d, 0).unwrap(),
                )
                .unwrap();
            plan_cand
                .execute_into_accum(
                    &mut Exec::serial(),
                    alpha,
                    &av,
                    &bv,
                    beta,
                    crate::api::AccumulationSource::Output,
                    &mut StridedViewMut::new(&mut d_1t, &dims_d, &strides_d, 0).unwrap(),
                )
                .unwrap();
            let tp = threadteam::Pool::builder().threads(4).build().unwrap();
            let pool = Pool::borrow(&tp);
            let mut exec = Exec::new(&pool, 4).unwrap();
            let reported_w = plan_cand
                .execution_width(&exec, 4, alpha, crate::OutputContract::Initialized)
                .unwrap()
                .unwrap()
                .get();
            let narrowed = plan_cand.batch_budget(&exec, 4);
            if let Some(expected_w) = fp.batch_inner_gemv_lanes::<Complex<f64>>(&exec, narrowed) {
                assert_eq!(reported_w, expected_w);
            }
            plan_cand
                .execute_into_accum(
                    &mut exec,
                    alpha,
                    &av,
                    &bv,
                    beta,
                    crate::api::AccumulationSource::Output,
                    &mut StridedViewMut::new(&mut d_4t, &dims_d, &strides_d, 0).unwrap(),
                )
                .unwrap();

            assert_eq!(d_1t, d_4t, "n==1 Accumulate 4T must match 1T bitwise");
            let max_err = d_1t
                .iter()
                .zip(&d_ref)
                .map(|(x, y)| (*x - *y).norm())
                .fold(0.0f64, f64::max);
            assert!(
                max_err < 1e-11,
                "n==1 Accumulate batch_inner_gemv mismatch: {max_err}"
            );
        }
    }

    #[test]
    fn batch_inner_gemv_declines_forced_outer_and_split_strategies() {
        // Reviewer reproducer: `h=37, k=13, l=19`, `CSpec::Output(Identity)`,
        // `Algorithm::Faer`, 4-thread `Exec` (budget 4). Forced `Outer` and
        // `Split { lanes: 2 }` must bypass `batch_inner_gemv` so `execution_width`
        // and execution honour the forced `BatchDecision` verbatim.
        let (h, k, l) = (37usize, 13usize, 19usize);
        let dims_a = [h, k, l];
        let strides_a = [1isize, h as isize, (h * k) as isize];
        let dims_b = [h, k];
        let strides_b = [1isize, h as isize];
        let dims_d = [l, h];
        let strides_d = [1isize, l as isize];
        let prob = Problem::from_labels(
            DType::C64,
            OperandSpec::new(LayoutSpec::new(&dims_a, &strides_a, 0).unwrap()),
            OperandSpec::new(LayoutSpec::new(&dims_b, &strides_b, 0).unwrap()),
            CSpec::Output(Op::Identity),
            OperandSpec::new(LayoutSpec::new(&dims_d, &strides_d, 0).unwrap()),
            &Labels::new(&[0, 1, 2], &[0, 1], &[2, 0]),
        )
        .unwrap();
        let fp = super::plan(&prob).unwrap();
        let plan_ref = Plan::<Complex<f64>>::new(&prob, &PlanConfig::packed()).unwrap();
        let plan_faer = Plan::<Complex<f64>>::new(&prob, &PlanConfig::default()).unwrap();
        assert_eq!(plan_faer.report().algorithm, crate::Algorithm::Faer);

        let a: Vec<Complex<f64>> = (0..h * k * l)
            .map(|i| {
                Complex::new(
                    ((i * 5 + 3) % 17) as f64 * 0.1,
                    ((i * 3) % 11) as f64 * -0.1,
                )
            })
            .collect();
        let b: Vec<Complex<f64>> = (0..h * k)
            .map(|i| Complex::new(((i * 7 + 1) % 13) as f64 * 0.1, ((i * 2) % 9) as f64 * 0.1))
            .collect();
        let d_init: Vec<Complex<f64>> = (0..h * l)
            .map(|i| Complex::new((i % 7) as f64 * 0.05, -0.1))
            .collect();
        let av = StridedView::new(&a, &dims_a, &strides_a, 0).unwrap();
        let bv = StridedView::new(&b, &dims_b, &strides_b, 0).unwrap();
        let alpha = Complex::new(1.1, -0.2);
        let beta = Complex::new(0.5, 0.25);

        let mut d_ref = d_init.clone();
        plan_ref
            .execute_into_accum(
                &mut Exec::serial(),
                alpha,
                &av,
                &bv,
                beta,
                crate::api::AccumulationSource::Output,
                &mut StridedViewMut::new(&mut d_ref, &dims_d, &strides_d, 0).unwrap(),
            )
            .unwrap();

        let tp = threadteam::Pool::builder().threads(4).build().unwrap();
        let pool = Pool::borrow(&tp);

        // Forced `BatchStrategy::Outer`: must decline `batch_inner_gemv` and
        // report `lanes = min(4, 37) = 4`.
        let mut exec_outer = Exec::new(&pool, 4)
            .unwrap()
            .with_batch_policy(tcontract_exec::BatchPolicy::new(BatchStrategy::Outer));
        assert!(!fp.batch_inner_gemv_eligible_within::<Complex<f64>>(&exec_outer, 4));
        let w_outer = plan_faer
            .execution_width(&exec_outer, 4, alpha, crate::OutputContract::Initialized)
            .unwrap()
            .unwrap()
            .get();
        assert_eq!(w_outer, 4);
        let mut d_outer = d_init.clone();
        plan_faer
            .execute_into_accum(
                &mut exec_outer,
                alpha,
                &av,
                &bv,
                beta,
                crate::api::AccumulationSource::Output,
                &mut StridedViewMut::new(&mut d_outer, &dims_d, &strides_d, 0).unwrap(),
            )
            .unwrap();
        let err_outer = d_outer
            .iter()
            .zip(&d_ref)
            .map(|(x, y)| (*x - *y).norm())
            .fold(0.0f64, f64::max);
        assert!(err_outer < 1e-11, "forced Outer mismatch: {err_outer}");

        // Forced `BatchStrategy::Split { lanes: 2 }`: must decline
        // `batch_inner_gemv` and honour the faer `BatchDecision` width (2 without
        // a team, 4 with a team; never overridden to 1).
        let mut exec_split =
            Exec::new(&pool, 4)
                .unwrap()
                .with_batch_policy(tcontract_exec::BatchPolicy::new(BatchStrategy::Split {
                    lanes: NonZeroUsize::new(2).unwrap(),
                }));
        assert!(!fp.batch_inner_gemv_eligible_within::<Complex<f64>>(&exec_split, 4));
        let expected_split_w =
            FaerPlan::participants(&exec_split, fp.decision::<Complex<f64>>(&exec_split, 4));
        assert!(expected_split_w >= 2);
        let w_split = plan_faer
            .execution_width(&exec_split, 4, alpha, crate::OutputContract::Initialized)
            .unwrap()
            .unwrap()
            .get();
        assert_eq!(w_split, expected_split_w);
        let mut d_split = d_init.clone();
        plan_faer
            .execute_into_accum(
                &mut exec_split,
                alpha,
                &av,
                &bv,
                beta,
                crate::api::AccumulationSource::Output,
                &mut StridedViewMut::new(&mut d_split, &dims_d, &strides_d, 0).unwrap(),
            )
            .unwrap();
        let err_split = d_split
            .iter()
            .zip(&d_ref)
            .map(|(x, y)| (*x - *y).norm())
            .fold(0.0f64, f64::max);
        assert!(err_split < 1e-11, "forced Split mismatch: {err_split}");

        // Forced `BatchStrategy::Sequential` stays width 1.
        let exec_seq = Exec::new(&pool, 4)
            .unwrap()
            .with_batch_policy(tcontract_exec::BatchPolicy::new(BatchStrategy::Sequential));
        let w_seq = plan_faer
            .execution_width(&exec_seq, 4, alpha, crate::OutputContract::Initialized)
            .unwrap()
            .unwrap()
            .get();
        assert_eq!(w_seq, 1);
    }

    #[test]
    fn batch_inner_gemv_multi_lane_l_split_and_accumulate_match_packed() {
        // Large enough (`37 * 160 * 160 * 4 = 3.79M` real MACs) that Auto
        // `batch_budget` stays > 1 on every shipped cost row (including AVX-512F),
        // exercising the multi-lane L-split fork (`l >= 4 * lanes`) together with
        // `FaerWrite::Accumulate` and `conj_d`.
        let (h, k, l) = (37usize, 160usize, 160usize);
        let dims_a = [h, k];
        let strides_a = [1isize, h as isize];
        let dims_b = [h, k, l];
        let strides_b = [1isize, h as isize, (h * k) as isize];
        let dims_d = [l, h];
        let strides_d = [1isize, l as isize];

        let a: Vec<Complex<f64>> = (0..h * k)
            .map(|i| {
                Complex::new(
                    ((i * 3 + 1) % 13) as f64 * 0.05 - 0.3,
                    ((i * 7 + 2) % 11) as f64 * 0.05 - 0.25,
                )
            })
            .collect();
        let b: Vec<Complex<f64>> = (0..h * k * l)
            .map(|i| {
                Complex::new(
                    ((i * 5 + 3) % 17) as f64 * 0.05 - 0.4,
                    ((i * 11 + 1) % 19) as f64 * 0.05 - 0.45,
                )
            })
            .collect();
        let d_init: Vec<Complex<f64>> = (0..h * l)
            .map(|i| {
                Complex::new(
                    ((i * 13 + 7) % 23) as f64 * 0.05 - 0.5,
                    ((i * 9 + 4) % 17) as f64 * 0.05 - 0.4,
                )
            })
            .collect();

        let prob = Problem::from_labels(
            DType::C64,
            OperandSpec::new(LayoutSpec::new(&dims_a, &strides_a, 0).unwrap())
                .with_op(Op::Conjugate),
            OperandSpec::new(LayoutSpec::new(&dims_b, &strides_b, 0).unwrap()),
            CSpec::Output(Op::Identity),
            OperandSpec::new(LayoutSpec::new(&dims_d, &strides_d, 0).unwrap())
                .with_op(Op::Conjugate),
            &Labels::new(&[0, 1], &[0, 1, 2], &[2, 0]),
        )
        .unwrap();
        let fp = super::plan(&prob).unwrap();
        let plan_ref = Plan::<Complex<f64>>::new(&prob, &PlanConfig::packed()).unwrap();
        let plan_cand = Plan::<Complex<f64>>::new(&prob, &PlanConfig::default()).unwrap();
        assert_eq!(plan_cand.report().algorithm, crate::Algorithm::Faer);

        let av = StridedView::new(&a, &dims_a, &strides_a, 0).unwrap();
        let bv = StridedView::new(&b, &dims_b, &strides_b, 0).unwrap();
        let alpha = Complex::new(0.9, -0.2);
        let beta = Complex::new(-0.3, 0.4);

        let tp = threadteam::Pool::builder().threads(4).build().unwrap();
        let pool = Pool::borrow(&tp);
        let mut exec = Exec::new(&pool, 4).unwrap();
        let w4 = plan_cand
            .execution_width(&exec, 4, alpha, crate::OutputContract::Initialized)
            .unwrap()
            .unwrap()
            .get();
        assert!(w4 > 1, "expected multi-lane L-split width > 1, got {w4}");
        assert!(l >= 4 * w4, "wide l must select the L-split branch");
        if batch_inner_simd_supported::<Complex<f64>>() {
            let narrowed = plan_cand.batch_budget(&exec, 4);
            assert_eq!(
                fp.batch_inner_gemv_lanes::<Complex<f64>>(&exec, narrowed),
                Some(w4)
            );
        }

        let mut d_ref = d_init.clone();
        let mut d_1t = d_init.clone();
        let mut d_4t = d_init.clone();
        plan_ref
            .execute_into_accum(
                &mut Exec::serial(),
                alpha,
                &av,
                &bv,
                beta,
                crate::api::AccumulationSource::Output,
                &mut StridedViewMut::new(&mut d_ref, &dims_d, &strides_d, 0).unwrap(),
            )
            .unwrap();
        plan_cand
            .execute_into_accum(
                &mut Exec::serial(),
                alpha,
                &av,
                &bv,
                beta,
                crate::api::AccumulationSource::Output,
                &mut StridedViewMut::new(&mut d_1t, &dims_d, &strides_d, 0).unwrap(),
            )
            .unwrap();
        plan_cand
            .execute_into_accum(
                &mut exec,
                alpha,
                &av,
                &bv,
                beta,
                crate::api::AccumulationSource::Output,
                &mut StridedViewMut::new(&mut d_4t, &dims_d, &strides_d, 0).unwrap(),
            )
            .unwrap();
        assert_eq!(d_1t, d_4t, "4T L-split Accumulate must match 1T bitwise");
        let max_err = d_1t
            .iter()
            .zip(&d_ref)
            .map(|(x, y)| (*x - *y).norm())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1e-11,
            "multi-lane L-split Accumulate mismatch: {max_err}"
        );
    }
}
