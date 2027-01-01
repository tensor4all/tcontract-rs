//! [`PlanReport`]: what a plan decided, fixed when it is built.

use tcontract_kernel::{ComplexScheme, Origin, PartitionPolicy, TuningClass};

use super::PlanStats;
use crate::driver::DynamicReport;

/// Which implementation a plan runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Algorithm {
    /// The packed BLIS/TBLIS-style driver: general strides are packed straight
    /// into micro-kernel panels, so no operand is transposed in memory.
    Packed,
    /// faer on a copy-free fusion to one strided batched GEMM.
    Faer,
    /// One strided elementwise pass over an all-batch (Hadamard) problem.
    Elementwise,
    /// A batched inner product: no matrix multiply is left (`m = n = 1`), so
    /// the step is a fused pass over the batch axis or one reduction per item.
    InnerProduct,
    /// The serial reference rank-k kernel (`herk`/`syrk`, #175): no packing,
    /// no blocking, no workspace. Chosen below the size where packing pays.
    RankKReference,
    /// The packed rank-k family (#175): the packed driver restricted to the
    /// requested triangle, so the mirrored half's multiply-adds are never
    /// done. See [`PackedReport`] for its family and blocking.
    RankKPacked,
}

impl Algorithm {
    /// The stable algorithm name.
    pub const fn name(self) -> &'static str {
        match self {
            Algorithm::Packed => "packed",
            Algorithm::Faer => "faer",
            Algorithm::Elementwise => "elementwise",
            Algorithm::InnerProduct => "inner_product",
            Algorithm::RankKReference => "rank_k_reference",
            Algorithm::RankKPacked => "rank_k_packed",
        }
    }
}

/// Why the planner chose a plan's [`Algorithm`]: the rule of
/// [`Plan`](super::Plan) that applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Reason {
    /// Rule 1: the configuration or a selector requires the packed driver.
    Forced,
    /// Rule 2: an all-batch problem.
    AllBatch,
    /// Rule 3: a copy-free fusion to one strided batched GEMM, within any
    /// caller-set [`FaerLimit`](super::FaerLimit) (the default bounds no dtype).
    Fused,
    /// A copy-free fusion whose GEMM volume exceeds a caller-set
    /// [`FaerLimit`](super::FaerLimit), so the packed driver runs.
    AboveFaerLimit {
        /// The fused `m * n * k` per batch item.
        volume: u64,
        /// The bound it exceeds.
        limit: u64,
    },
    /// Rule 4: no copy-free fusion exists.
    NotFusable,
    /// Rule 5: a copy-free batched inner product — the M and N groups both fuse
    /// to extent one, so the step is `h` dot products of length `k` rather than
    /// a GEMM. Served by [`Algorithm::InnerProduct`].
    InnerProduct,
    /// The plan was built as a rank-k update
    /// ([`Plan::new_rank_k`](super::Plan::new_rank_k)); no general-product rule
    /// applies.
    RankK,
}

/// Whether a plan's batched product runs a fixed-size small-GEMM kernel.
///
/// Distinct from [`Algorithm::Faer`]: a faer plan runs either the fixed-size
/// kernel for its `N x N x N` item or faer's general GEMM, and the algorithm
/// alone does not say which.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SmallGemm {
    /// The plan is not a faer plan, so the kernel table does not apply.
    NotApplicable,
    /// Every batch item runs the fixed-size `n x n x n` kernel.
    Kernel {
        /// The kernel's extent.
        n: usize,
    },
    /// A faer plan whose item has no fixed-size kernel for its dtype and
    /// shape: faer's general GEMM runs.
    General,
}

/// What the packed strategy resolved to: the family, its geometry and the grid.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct PackedReport {
    /// The resolved kernel family's stable identifier.
    pub family_id: &'static str,
    /// The host tuning class the default menu was ordered by: the selected
    /// family's `ISA` does not say how wide the datapath under it is, and
    /// AVX-512 on a 256-bit datapath (Zen 4, Zen 5 mobile) is a different
    /// register-block row from AVX-512 on a full-width one
    /// (`tcontract_kernel::TuningClass`, issue #156). [`TuningClass::Other`]
    /// means no class-specific ordering applied.
    pub tuning_class: TuningClass,
    /// Provenance of the family.
    pub origin: Origin,
    /// The family's complex scheme, or none for real storage.
    pub complex: Option<ComplexScheme>,
    /// Logical register tile rows.
    pub mr: usize,
    /// Logical register tile columns.
    pub nr: usize,
    /// Cache block rows at the serial width.
    pub mc: usize,
    /// Cache block columns at the serial width.
    pub nc: usize,
    /// Cache block depth.
    pub kc: usize,
    /// The grid policy the plan froze.
    pub partition: PartitionPolicy,
    /// Round strip boundaries to 64-byte lines of `C`.
    pub align_c_lines: bool,
    /// The dynamic assignment, when the policy is `DynamicTiles`. The active
    /// width reported is the job-count cap: a plan is built before an executor
    /// is chosen.
    pub dynamic: Option<DynamicReport>,
    /// The matrix shape and folded axes the index analysis reached.
    pub stats: PlanStats,
    /// Whether execution computes `D^T = B^T A^T`: the planner exchanged the
    /// row and column operands to make the micro-tile's rows a run of `D`.
    pub swapped: bool,
    /// Fraction of the row operand's `MR` blocks that are one regular run
    /// (1.0 is a plain strided panel, 0.0 is entirely the gather path), at the
    /// oriented register block. The observed regularity any awkward-stride claim
    /// must quote.
    pub regular_rows: f64,
    /// As [`regular_rows`](Self::regular_rows), for the column operand at `NR`.
    pub regular_cols: f64,
    /// Estimated serial scratch in bytes: one packed `A` block and one packed
    /// `B` panel, at the serial blocking.
    pub scratch_bytes: usize,
}

/// What a plan decided, immutable once built.
///
/// A non-packed plan reports no family.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct PlanReport {
    /// Which implementation runs.
    pub algorithm: Algorithm,
    /// Which selection rule chose it.
    pub reason: Reason,
    /// Which of A, B, C are copied into compact buffers on every execution.
    /// Always false here: no strategy of this crate copies a whole operand
    /// (bounded packing inside the packed driver is not a materialization).
    pub materialized: [bool; 3],
    /// The packed resolution, for the packed strategy.
    pub packed: Option<PackedReport>,
    /// The fixed-size small-GEMM selection of a faer plan.
    pub small_gemm: SmallGemm,
}
