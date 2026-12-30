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

use std::num::NonZeroUsize;
use tcontract_exec::{
    batch::batch_decision_within, with_faer_par, BatchDecision, BatchQuery, Exec, ExecError,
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
    /// `item_threads` gate included), for [`crate::Plan::execution_width`].
    pub(crate) fn width_within<T: Scalar>(&self, exec: &Exec<'_>, budget: usize) -> usize {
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
        // The one batch decision, resolved before any item runs. The faer
        // capability keeps the inner route unless one item alone is too small
        // for a team, at which point the items take the lanes. `Auto` reproduces
        // the pre-#123 `inner`/`total` widths exactly, and a forced strategy is
        // honoured as-is. [`FaerPlan::width_within`] answers from this same
        // decision for a lane narrower than the context (#176).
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
