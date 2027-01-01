//! The five-loop driver.
//!
//! tcontract: threads come only from a [`tcontract_exec::Exec`] (not upstream); this
//! crate spawns none, and without an `Exec` the driver runs serially.
//!
//! Structurally identical to BLIS's GEMM: two levels of cache blocking with a
//! packing step at each, wrapped around a register-blocked micro-kernel. The
//! only tensor-specific part is that every matrix access goes through a
//! scatter vector.
//!
//! ```text
//! for each Hadamard (batch) index h          -- offsets all four operands
//!   loop 5: for jc in 0..N step NC
//!     loop 4: for pc in 0..K step KC
//!               pack B[pc:pc+KC, jc:jc+NC] -> Bp    (NR slivers)
//!       loop 3: for ic in 0..M step MC
//!                 pack A[ic:ic+MC, pc:pc+KC] -> Ap  (MR slivers)
//!         loop 2: for jr in 0..NC step NR
//!           loop 1: for ir in 0..MC step MR
//!                     micro-kernel -> MR x NR tile
//!                     write back to C/D through the scatter vectors
//! ```
//!
//! The loop nest is identical for real and for all three complex methods. What
//! the complex method changes is captured entirely by the selected
//! [`Ukr`](crate::kernel::Ukr): its `a_pack`/`b_pack` formats, its per-k sliver
//! widths, its tile size and its `tile_fmt`. Nothing here branches on the
//! method, which is what makes the three genuinely comparable — they share
//! every line of index analysis, packing traversal, loop arithmetic and
//! write-back scatter.
//!
//! `beta` and the `C` operand are consumed on the first `pc` iteration only;
//! later iterations accumulate into `D`.
//!
//! # Threading
//!
//! BLIS-style, and two-dimensional: the output is cut into a `pm x pn` grid of
//! contiguous row strips of whole `MR` panels by column groups of whole `NR`
//! blocks, one thread each. [`Plan::partition`] decides `(pm, pn)` and is the
//! single definition of it; `pn > 1` only when `ceil(M / MR) < p`, so on all but
//! four of the 49 corpus cases this is still a 1-D partition of `M` and behaves
//! exactly as the first version did.
//!
//! The two axes are cut in different places, and deliberately:
//!
//! * The **row strips** are cut once, outside everything, and each thread runs
//!   loops 3, 2 and 1 over its own strip with its own packed-`A` block.
//! * The **column groups** are cut *inside* loop 5, per `NC` block: every thread
//!   iterates the same `(h, jc, pc)` sequence over the whole of `N` and `K`, and
//!   within each `jc` block takes its group's contiguous range of `NR` slivers.
//!
//! Cutting `N` inside loop 5 rather than over the whole range is what keeps the
//! packed-`B` panel single and shared. It stays exactly the L3-sized panel the
//! `NC` budget is derived for — a top-level split of `N` would need `pn` panels
//! and `pn` times the L3 — and it keeps loops 5 and 4 identical across all `p`
//! threads, which is what makes the barrier counts agree without anyone tracking
//! them (see `run_strip`).
//!
//! `B` is packed cooperatively: within a column group, the `pm` threads that
//! share it split its slivers, so each thread packs slivers it will itself read
//! and no thread packs anything it will not. Two barriers per `(jc, pc)` bracket
//! the packing — one so nobody is still reading the previous panel, one so the
//! new one is complete — and they are **per column group**, of `pm` threads,
//! because a group's slice of the panel is written and read only by its own
//! threads. A one-thread column group therefore needs no barrier at all, which
//! is the case a pure `N` split (`pm == 1`) degenerates to: no synchronisation
//! anywhere in the loop nest.
//!
//! The packed `A` block is per thread and so is **duplicated `pn` times**: the
//! `pn` threads of one row strip each pack that strip for themselves. That is
//! deliberate rather than merely convenient. It costs `ceil(panels/pm) * MR * K`
//! element moves per thread against `ceil(panels/pm) * ceil(blocks/pn) * MR * NR
//! * K` lane-FMAs, i.e. one packed element per `NR * ceil(blocks/pn)` FMA slots,
//! and it buys back the alternative's cost: a single packer per row strip needs a
//! barrier *inside* loop 3, at `M/MC` times the frequency of the ones above it,
//! and leaves the block in one thread's L2 for the others to pull across L3
//! instead of each having it in its own. `Plan::partition` prices the duplication
//! explicitly and will not split `N` when a thread would be left with too few
//! `NR` blocks to amortise it over.
//!
//! Four properties this buys, all of them deliberate:
//!
//! * **No reduction.** Loop 4 (`pc`) accumulates into `D` in place, so
//!   parallelising it would need either a temporary per thread or atomics.
//!   Partitioning the *output* instead gives every element a single owning
//!   thread, which accumulates over the full `K` in the original order. Both
//!   axes have this property; `K` is the one that does not, and it is left
//!   serial.
//! * **Bitwise identical to serial**, therefore, for any thread count and any
//!   `(pm, pn)` — the floating-point operations per output element are the same
//!   operations in the same order. That is a strong enough invariant to test
//!   directly, and the `threaded_matches_serial_*` tests do.
//! * **Blocks stay aligned with the block scatter.** Strips are whole `MR`
//!   panels and groups whole `NR` slivers, so every thread's micro-tiles are the
//!   ones the serial driver would have used. The write-back fast path, the
//!   row-block rule and the orientation rule are untouched by threading.
//! * **The serial path is unchanged.** With `pm == pn == 1` the only difference
//!   from the pre-threading driver is two `Option` checks and a handful of
//!   integer divisions per `(jc, pc)` iteration, nowhere near the hot loops.
//!   Every measurement committed in `docs/archive/tensorprimitives/notebook/` was taken single-threaded and
//!   stays comparable.
//!
//! # Batch-axis claiming
//!
//! Everything above cuts *one* entry of the in-plan batch (the Hadamard modes)
//! across the team, and the team runs the entries one after another with its
//! barriers per entry. For tiny entries, or at least as many entries as workers,
//! that is the wrong cut: on the default partition the driver instead gives each
//! of a few lanes a contiguous share of the entries, each run serially with the
//! serial blocking and the lane's own buffers, with no barrier and no shared `B`
//! panel. The result is bitwise the serial one. The width rule is
//! [`Exec::batch_decision`](tcontract_exec::Exec::batch_decision) with a
//! balanced-lanes query; see `driver/route.rs`.
//!
//! Known limits, in the order they will bite (see the Phase 4 report):
//! parallelism is capped at `ceil(M / MR) * ceil(N / NR)`, and a column group can
//! only be as wide as the `jc` block it is cut from, so a tail `NC` block with
//! fewer slivers than groups leaves some threads idle for that block; and `NC`'s
//! L3 budget is still charged as if one core owned the cache.
//!
//! The per-call spawn cost that used to head that list — `std::thread::scope`
//! rather than a pool, ~20–36 µs per thread and the whole story below a megabyte
//! (A43, D46) — is gone: the threads of one call are the workers of the host's
//! [`tcontract_exec::Pool`], co-scheduled by the token's `broadcast`. For
//! many small contractions, [`crate::batch`] parallelises over a *batch*
//! instead of inside each contraction.

use std::num::NonZeroUsize;
use std::sync::Barrier;

use tcontract_exec::{Exec, ExecError, WorkspaceProvider, WorkspaceReq};

use crate::buffer::Panel;
mod block;
mod route;
pub(crate) use route::call_workspace_req;
pub(crate) use route::execution_geometry;
mod dynamic;
pub(crate) mod fused;
mod gemv;
mod outer;
mod static_grid;
#[cfg(test)]
mod tests;
mod tile;
use crate::plan::PackedPlan;
pub(crate) use dynamic::dynamic_report;
pub use dynamic::{Assignment, DynSnapshot, DynStats, DynamicReport};
use static_grid::{run_strip, BPart};
use tcontract_kernel::pack::panel_len;
use tcontract_kernel::scatter::{ScatterCursor, ScatterMap};
use tcontract_kernel::writeback::scale_only;
use tcontract_kernel::UkrFn;
use tcontract_kernel::{Axis, BAccess, Blocking, DriverFamily, Element};
pub(crate) use tile::Windows;

/// Window entries (`i64`) a bare call keeps on the stack instead of the heap: 4 KiB.
const SMALL_WINDOWS: usize = 512;
use tile::{compute_block, pack_a_rows, pack_b_slivers, Bufs, Epoch};

/// Operand-dependent decisions the driver makes once per execute, kept
/// separate from the plan-level resolution so tests can pin the real rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedCall {
    /// The shared B panel must be packed this call.
    pub pack_b_needed: bool,
    /// Eligible tiles may be updated directly, without a scratch tile.
    pub direct_c_allowed: bool,
}

/// The same two decisions the driver takes, for a given plan, resolution and
/// operand pair.
#[cfg(test)]
pub(crate) fn driver_decisions<T>(
    plan: &PackedPlan,
    rg: &tcontract_kernel::ResolvedGemm<T::Real>,
    c: *const T,
    d: *mut T,
    beta: T,
) -> ResolvedCall
where
    T: Element,
{
    // Which user operand plays the kernel's column role, exactly as
    // `execute_capped` decides it.
    let swap = plan.transposes_gemm(rg.mr);
    let (bk, bn) = if swap {
        (&plan.a_k, &plan.a_m)
    } else {
        (&plan.b_k, &plan.b_n)
    };
    ResolvedCall {
        pack_b_needed: pack_b_needed(rg.family().b_access, bk, bn, rg.nr),
        direct_c_allowed: direct_c_allowed(plan, c, d, beta),
    }
}

/// Whether the family must pack this call's column operand: it must accept an
/// in-place B, B's k stride must be one, and every `NR` block's column offsets
/// must be an arithmetic progression, so one stride expresses the tile.
///
/// This reads the operand's own scatter rather than its block scatter, so it
/// can decide before any scratch buffer exists.
pub(crate) fn pack_b_needed(
    b_access: BAccess,
    bk: &ScatterMap,
    bn: &ScatterMap,
    nr: usize,
) -> bool {
    if !matches!(
        b_access,
        BAccess::Direct {
            unit_stride: Axis::Col
        }
    ) {
        return true;
    }
    if !bk.is_unit_ramp() {
        return true;
    }
    !bn.block_scatter_regular(nr)
}

/// Whether the Direct kernel may write D in place. Real storage only, no C or D
/// conjugation, and either C is not read at all or C *is* D — because the
/// kernel has a single output pointer it scales as `alpha_d*D + beta_ab*A*B`.
fn direct_c_allowed<T: Element>(plan: &PackedPlan, c: *const T, d: *mut T, beta: T) -> bool {
    !T::IS_COMPLEX
        && !plan.conj_c
        && !plan.conj_d
        && (beta == T::zero()
            || (core::ptr::eq(c, d as *const T)
                && plan.c_m == plan.d_m
                && plan.c_n == plan.d_n
                && plan.h_c == plan.h_d))
}

/// Where the five block-scatter vectors sit inside one reused scatter buffer.
///
/// They are built together into the team's buffer so a steady-state execute
/// allocates nothing; these offsets are what keeps them separate slices.
#[derive(Clone, Copy, Debug, Default)]
struct ScatterRuns {
    a: (usize, usize),
    b: (usize, usize),
    dm: (usize, usize),
    dn: (usize, usize),
    cm: (usize, usize),
}

impl ScatterRuns {
    fn slice<'a>(&self, buf: &'a [i64], run: (usize, usize)) -> &'a [i64] {
        &buf[run.0..run.1]
    }
}

/// A raw pointer shared across the threads of one [`execute`] call.
///
/// Rust will not send a bare pointer between threads, and rightly, so the
/// promise is made explicitly here rather than silently at each use: the
/// operands are read-only for the duration, and every thread writes only the
/// output elements of its own `(row strip, column group)` cell. The cells
/// partition the output's `(i, j)` index space by construction, so no two
/// threads write the same element — and no two write the same *byte*, because
/// `D`'s scatter is injective, which the serial write-back's read-modify-write
/// on every `pc` block past the first already requires.
#[derive(Clone, Copy)]
struct Shared<T>(*mut T);

// SAFETY: see the type's documentation. The disjointness is a property of the
// strip partition in `execute`, which is the only place `Shared` is created.
//
// `T: Send` on both, and it is `Send` rather than `Sync` that is wanted even for
// the `Sync` impl: `Shared` is written through from several threads at once, so
// it is morally a split `&mut T` rather than a shared `&T`, and the obligation
// it discharges is that values of `T` may be produced and dropped on a thread
// other than the one that created them. Every instantiation is `T: Element`,
// which is already `Copy + Send + Sync + 'static`, so the bound costs nothing
// here -- it is there so the impls cannot silently start covering a `T` that
// does not deserve them. `buffer::Panel` bounds its `Send` the same way.
unsafe impl<T: Send> Send for Shared<T> {}
unsafe impl<T: Send> Sync for Shared<T> {}

/// Everything one thread of the loop nest needs that does not vary with its
/// row strip. Exists so that the nest can be written once and run either
/// serially or on `p` threads, rather than duplicated.
/// Where a block's tile grid starts inside a worker's tile region: after the tile and
/// the induced scratch, and the second grid after the first. Null when the blocked path
/// does not apply, which is what `Bufs::grid` being null means downstream.
fn grid_base<R>(tile: *mut R, grid_off: usize, grid_elems: usize, second: bool) -> *mut R {
    if grid_elems == 0 {
        core::ptr::null_mut()
    } else {
        // SAFETY: the workspace was sized for both grids when it is not null.
        unsafe { tile.add(grid_off + if second { grid_elems } else { 0 }) }
    }
}

/// Rows a blocked outer traversal will hold in one panel. Two thirds of the legacy
/// `MC` for f64 (256) is not enough for a whole line of the operand's fastest axis
/// times the output's fastest axis, so the blocked path buys its own budget and the
/// eligibility shrinks the block to fit it. See
/// `docs/design/blocked-outer-traversal.md`.
const BLOCK_MC_BUDGET: usize = 480;

struct Ctx<'a, T: Element> {
    plan: &'a PackedPlan,
    fam: DriverFamily<T::Real>,
    packers: (tcontract_kernel::PackFn<T>, tcontract_kernel::PackFn<T>),
    emitter: tcontract_kernel::EmitFn<T>,
    /// This call's operand-dependent decisions.
    call: ResolvedCall,
    /// Whether the kernel's column role takes B in place this call.
    direct_b: bool,
    mr: usize,
    nr: usize,
    mc: usize,
    kc: usize,
    nc: usize,
    m: usize,
    n: usize,
    k: usize,
    /// Reals between one column group's slice of the packed `B` panel and the
    /// next. See `execute` for why the panel is cut per group and not per sliver.
    b_group: usize,
    am: &'a ScatterMap,
    ak: &'a ScatterMap,
    bk: &'a ScatterMap,
    bn: &'a ScatterMap,
    cm: &'a ScatterMap,
    cn: &'a ScatterMap,
    dm: &'a ScatterMap,
    dn: &'a ScatterMap,
    ha: &'a ScatterMap,
    hb: &'a ScatterMap,
    hc: &'a ScatterMap,
    /// Every block-scatter vector this call needs, laid out by `runs`.
    scatter: &'a [i64],
    runs: ScatterRuns,
    /// Whether the blocked outer traversal applies to this call, and with which block
    /// shape. `None` keeps today's consecutive-slice traversal; see
    /// `docs/design/blocked-outer-traversal.md`.
    blocked: Option<block::BlockShape>,
    /// Reals from the tile base to the collect grid, and one grid's length.
    grid_off: usize,
    grid_elems: usize,
    conj_a: bool,
    conj_b: bool,
    /// The rank-k triangle in the driver's own `(row, column)` coordinates,
    /// which are the problem's `(i, j)` exchanged when the call is oriented
    /// transposed; `None` for a general product.
    tri: Option<tile::TileTri>,
    /// Whether overwrite-only (`beta == 0`) shallow-`K` multi-column tiles may
    /// stage in L1 and stream to `D` via 64B-aligned non-temporal stores.
    nt_slab_eligible: bool,
    alpha: T,
    beta: T,
    a: Shared<T>,
    b: Shared<T>,
    c: Shared<T>,
    d: Shared<T>,
    /// The shared packed-`B` panel: written cooperatively, read by everyone.
    bp: Shared<T::Real>,
}

// A beta-zero call may have no C storage. Even an unused `offset` must stay
// within its allocation: use D's live origin and batch offsets, never C's gaps.
fn c_for_call<T: Element>(
    plan: &PackedPlan,
    beta: T,
    c: *const T,
    d: *mut T,
) -> (*const T, &ScatterMap) {
    if beta == T::zero() {
        (d.cast_const(), &plan.h_d)
    } else {
        (c, &plan.h_c)
    }
}

/// The plan's scatters in the kernel's roles: with `swap`, `(A, M)` and
/// `(B, N)` are exchanged (and `C`/`D` read transposed), so from here on `am`,
/// `ak` and `conj_a` *are* the row operand, whichever tensor that is.
struct Oriented<'a> {
    am: &'a ScatterMap,
    ak: &'a ScatterMap,
    conj_a: bool,
    bk: &'a ScatterMap,
    bn: &'a ScatterMap,
    conj_b: bool,
    cm: &'a ScatterMap,
    cn: &'a ScatterMap,
    dm: &'a ScatterMap,
    dn: &'a ScatterMap,
    ha: &'a ScatterMap,
    hb: &'a ScatterMap,
}

impl<'a> Oriented<'a> {
    fn new(plan: &'a PackedPlan, swap: bool) -> Self {
        if swap {
            Self {
                am: &plan.b_n,
                ak: &plan.b_k,
                conj_a: plan.conj_b,
                bk: &plan.a_k,
                bn: &plan.a_m,
                conj_b: plan.conj_a,
                cm: &plan.c_n,
                cn: &plan.c_m,
                dm: &plan.d_n,
                dn: &plan.d_m,
                ha: &plan.h_b,
                hb: &plan.h_a,
            }
        } else {
            Self {
                am: &plan.a_m,
                ak: &plan.a_k,
                conj_a: plan.conj_a,
                bk: &plan.b_k,
                bn: &plan.b_n,
                conj_b: plan.conj_b,
                cm: &plan.c_m,
                cn: &plan.c_n,
                dm: &plan.d_m,
                dn: &plan.d_n,
                ha: &plan.h_a,
                hb: &plan.h_b,
            }
        }
    }
}

/// The batch entry's element offsets in `A`, `B`, `C` and `D`, walked in order.
///
/// A batch loop visits consecutive entries, so each offset is carried forward by
/// the scatter map's carry deltas instead of being looked up in a table or
/// recomputed by division.
struct BatchCursor<'a> {
    // `None` for a call without batch axes: every batch offset is then 0 and
    // there is nothing to build or advance (four cursors are about 1 KiB of
    // inline digits, which a small call would pay for on every execution).
    cur: Option<BatchCursors<'a>>,
}

struct BatchCursors<'a> {
    a: ScatterCursor<'a>,
    b: ScatterCursor<'a>,
    c: ScatterCursor<'a>,
    d: ScatterCursor<'a>,
}

impl<'a> BatchCursor<'a> {
    /// At batch entry `start`.
    fn new<T: Element>(cx: &Ctx<'a, T>, start: usize) -> Self {
        if cx.plan.stats.batch <= 1 {
            debug_assert_eq!(start, 0);
            return Self { cur: None };
        }
        Self {
            cur: Some(BatchCursors {
                a: cx.ha.cursor(start),
                b: cx.hb.cursor(start),
                c: cx.hc.cursor(start),
                d: cx.plan.h_d.cursor(start),
            }),
        }
    }
    fn a(&self) -> i64 {
        self.cur.as_ref().map_or(0, |c| c.a.offset())
    }
    fn b(&self) -> i64 {
        self.cur.as_ref().map_or(0, |c| c.b.offset())
    }
    fn c(&self) -> i64 {
        self.cur.as_ref().map_or(0, |c| c.c.offset())
    }
    fn d(&self) -> i64 {
        self.cur.as_ref().map_or(0, |c| c.d.offset())
    }
    fn advance(&mut self) {
        if let Some(c) = self.cur.as_mut() {
            c.a.advance();
            c.b.advance();
            c.c.advance();
            c.d.advance();
        }
    }
}

fn lcm(a: usize, b: usize) -> usize {
    fn gcd(mut a: usize, mut b: usize) -> usize {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    }
    a / gcd(a, b) * b
}

/// Execute a packed plan with a resolved family on `exec`, with `workspace`
/// (or, when `None`, the one `exec` lends). The width is `exec.budget()`;
/// effective blocking uses the active grid width, not the plan's requested
/// width.
///
/// The route is fixed before anything is allocated or written. A plan whose
/// partition needs a barrier-bearing team asks the token, narrowed to the
/// team's width, whether it can co-schedule one (`can_broadcast`); a token that
/// cannot (one produced by `fork`, or a caller that is a worker of the pool)
/// takes the barrier-free route directly, before any workspace is leased or
/// scatter built: one row strip per column group, computed with the same
/// arithmetic as the team.
///
/// Resolve the exact `(PackedRoute, width)` when a packed fast path (`gemv` or
/// `k == 1` `outer`) handles `plan` at `budget` slots of `exec`, or `None` when
/// execution falls through to the five-loop packed driver.
///
/// Shared by [`crate::Plan::execution_route`] / [`crate::Plan::execution_width`]
/// and [`execute_once`] so reported and executed widths cannot diverge.
pub(crate) fn fast_path_route<T: Element>(
    plan: &PackedPlan,
    rg: &tcontract_kernel::ResolvedGemm<T::Real>,
    exec: &Exec<'_>,
    budget: usize,
) -> Option<(crate::plan::PackedRoute, usize)> {
    if plan.explicit_packed
        || plan.tri.is_some()
        || !matches!(
            rg.partition,
            tcontract_kernel::PartitionPolicy::StaticGrid { pm: 0, pn: 0 }
        )
    {
        return None;
    }
    let m = plan.a_m.len();
    let n = plan.b_n.len();
    let k = plan.a_k.len();
    if k == 0 {
        return None;
    }
    if (m == 1) ^ (n == 1) {
        return gemv::route::<T>(plan, exec, budget);
    }
    if k == 1 && m > 1 && n > 1 && !plan.has_c {
        return outer::route::<T>(plan, exec, budget);
    }
    None
}

/// # Safety
/// * `a`, `b`, `d` must be valid for all offsets generated by the plan's
///   scatter vectors (reads for `a`/`b`, reads and writes for `d`).
/// * `c` must likewise be valid for reads unless `beta` is zero, in which case
///   it is never dereferenced and may be dangling.
/// * `d` must not alias `a` or `b`.
/// * `rg` must be validated for `T`, the plan's conjugations, scratch ABI and
///   every active width; the owning `Plan` does this when it is built.
#[allow(clippy::too_many_arguments)] // INVARIANT: the contraction argument set plus the seam.
pub(crate) unsafe fn execute_packed<T: Element>(
    plan: &PackedPlan,
    rg: &tcontract_kernel::ResolvedGemm<T::Real>,
    exec: &mut Exec<'_>,
    workspace: Option<&dyn WorkspaceProvider>,
    alpha: T,
    a: *const T,
    b: *const T,
    beta: T,
    c: *const T,
    d: *mut T,
) -> Result<(), ExecError> {
    // SAFETY: raw pointer and descriptor obligations forwarded unchanged.
    unsafe { execute_capped(plan, alpha, a, b, beta, c, d, exec, workspace, rg, None) }
}

/// [`execute_packed`] with opt-in [`DynStats`] counters, for tests and
/// benchmarks of `Partition::DynamicTiles`. Ordinary execution carries no
/// counters.
///
/// # Safety
/// As [`execute_packed`].
#[cfg(test)]
#[allow(clippy::too_many_arguments)] // INVARIANT: as `execute_packed`.
pub(crate) unsafe fn execute_packed_instrumented<T: Element>(
    plan: &PackedPlan,
    rg: &tcontract_kernel::ResolvedGemm<T::Real>,
    exec: &mut Exec<'_>,
    workspace: Option<&dyn WorkspaceProvider>,
    stats: &DynStats,
    alpha: T,
    a: *const T,
    b: *const T,
    beta: T,
    c: *const T,
    d: *mut T,
) -> Result<(), ExecError> {
    // SAFETY: raw pointer and descriptor obligations forwarded unchanged.
    unsafe {
        execute_capped(
            plan,
            alpha,
            a,
            b,
            beta,
            c,
            d,
            exec,
            workspace,
            rg,
            Some(stats),
        )
    }
}

/// Whether `exec`'s token, narrowed to `width`, can co-schedule a team.
fn team_allowed(exec: &mut Exec<'_>, width: usize) -> bool {
    let width = NonZeroUsize::new(width).unwrap_or(NonZeroUsize::MIN);
    exec.token().limit(width).can_broadcast()
}

/// The loop nest on `exec`: its budget is the width this call may use, and its
/// workspace (or `workspace`, when given) is where the call's buffers live.
///
/// # Safety
///
/// As [`execute_packed`].
// Eight arguments, against clippy's seven: seven of them are the contraction
// itself -- `alpha`, four operands, `beta` and the plan -- and bundling them into a
// struct to satisfy a count would put a layer between the ABI-facing entry points
// and the loop nest for no reader's benefit.
#[allow(clippy::too_many_arguments)]
unsafe fn execute_capped<T>(
    plan: &PackedPlan,
    alpha: T,
    a: *const T,
    b: *const T,
    beta: T,
    c: *const T,
    d: *mut T,
    exec: &mut Exec<'_>,
    workspace: Option<&dyn WorkspaceProvider>,
    resolution: &tcontract_kernel::ResolvedGemm<T::Real>,
    stats: Option<&dynamic::DynStats>,
) -> Result<(), ExecError>
where
    T: Element,
{
    // SAFETY: forwarded unchanged.
    unsafe {
        execute_once(
            plan, alpha, a, b, beta, c, d, exec, workspace, resolution, stats,
        )
    }
}

/// The call, planned once: the geometry asks for a barrier-bearing team only
/// when the token can co-schedule it (`Exec::can_broadcast`), and is resolved
/// again without one otherwise, before any workspace is leased.
///
/// # Safety
///
/// As [`execute_packed`].
#[allow(clippy::too_many_arguments)] // INVARIANT: as `execute_capped`.
unsafe fn execute_once<T>(
    plan: &PackedPlan,
    alpha: T,
    a: *const T,
    b: *const T,
    beta: T,
    c: *const T,
    d: *mut T,
    exec: &mut Exec<'_>,
    workspace: Option<&dyn WorkspaceProvider>,
    resolution: &tcontract_kernel::ResolvedGemm<T::Real>,
    stats: Option<&dynamic::DynStats>,
) -> Result<(), ExecError>
where
    T: Element,
{
    let rg = *resolution;
    if plan.is_empty() {
        return Ok(());
    }
    let fam = rg
        .family()
        .driver_family()
        .expect("validated family ABI for this scheme");
    let (mr, nr) = (fam.mr, fam.nr);

    // Row/column orientation. Exchanging `(A, M)` with `(B, N)` computes
    // `D^T = B^T A^T`, which is the same contraction seen through the
    // transposed matrix view of `C` and `D`. Nothing below branches on it
    // again: from here on `am`/`ak`/`ptr_a` *are* the row operand, whichever
    // tensor that is. See `Plan::transposes_gemm` for why it is worth doing.
    //
    // Packing formats remain fixed to kernel roles: row-A uses 1e and
    // column-B uses 1r under 1m, whichever user tensor fills that role.
    let swap = plan.transposes_gemm(mr);
    let (ptr_a, ptr_b) = if swap { (b, a) } else { (a, b) };
    let Oriented {
        am,
        ak,
        conj_a,
        bk,
        bn,
        conj_b,
        cm,
        cn,
        dm,
        dn,
        ha,
        hb,
    } = Oriented::new(plan, swap);

    let (c, hc) = c_for_call(plan, beta, c, d);
    let workspace = workspace.or_else(|| exec.workspace());
    let m = am.len();
    let n = bn.len();
    let k = ak.len();

    // Empty contraction dimension: D = op_D(beta * op_C(C)).
    if plan.has_empty_contraction() {
        scale_only_blocks::<T>(plan, beta, c, hc, cm, cn, dm, dn, d);
        return Ok(());
    }

    // Direct Tensor-GEMV fast path: when one free group has extent 1 and the
    // other has extent > 1 (not rank-k, not an explicit packed/partition request),
    // bypass 2D packing and five-loop micro-tiles when SIMD/contiguity guards hold.
    if !plan.explicit_packed
        && plan.tri.is_none()
        && stats.is_none()
        && matches!(
            rg.partition,
            tcontract_kernel::PartitionPolicy::StaticGrid { pm: 0, pn: 0 }
        )
        && ((m == 1) ^ (n == 1))
        // SAFETY: `execute_once`'s pointer, layout, and non-aliasing contract.
        && unsafe { gemv::try_execute_gemv::<T>(plan, exec, alpha, a, b, beta, c, d) }
    {
        return Ok(());
    }

    // Output-ordered rank-1 outer-product streaming path (`k == 1`, `m > 1 && n > 1`,
    // `CSpec::Absent` so `beta == 0` is guaranteed at plan/route time):
    // avoids 2D packing and eliminates RFO DRAM traffic via aligned NT stores
    // on large outputs.
    if !plan.explicit_packed
        && !plan.has_c
        && plan.tri.is_none()
        && stats.is_none()
        && matches!(
            rg.partition,
            tcontract_kernel::PartitionPolicy::StaticGrid { pm: 0, pn: 0 }
        )
        && k == 1
        && m > 1
        && n > 1
        // SAFETY: `execute_once`'s pointer, layout, and non-aliasing contract.
        && unsafe { outer::try_execute_outer_k1::<T>(plan, exec, alpha, a, b, beta, c, d) }
    {
        return Ok(());
    }

    // Operand-dependent decisions, made once for the whole call: the family's
    // B access, this B's strides, and whether D can be updated in place. Both
    // are allocation-free, because the partition below depends on them and the
    // team's buffer is only borrowed once the shape is known.
    let mut geometry =
        execution_geometry::<T>(plan, &rg, exec, exec.budget(), exec.batch_policy(), true)?;
    // A team needs the token narrowed to its width to co-schedule; `fork`
    // children and callers that are workers of the pool cannot. That is known
    // here, before a lease or a scatter is built, so the call takes the
    // barrier-free geometry directly instead of being refused later.
    if geometry.pm > 1 && !team_allowed(exec, geometry.p) {
        geometry =
            execution_geometry::<T>(plan, &rg, exec, exec.budget(), exec.batch_policy(), false)?;
    }
    let call = ResolvedCall {
        pack_b_needed: !geometry.direct_b,
        direct_c_allowed: direct_c_allowed(plan, c, d, beta),
    };
    let route::Geometry {
        lanes,
        pm,
        pn,
        p,
        dyn_jobs,
        direct_b,
    } = geometry;

    // NOTE (Phase 4): `cfg.blk` is still the untouched Phase 2 heuristic, and
    // `MC`/`NC` in it are sized for a `KC`-deep panel. On a third of the corpus
    // the contraction is far shallower than `KC` (`k = 24` against 256), so the
    // packed `A` block uses a tenth of its budget and `B` is re-streamed
    // `M/MC` times for nothing. Re-deriving against `min(k, KC)` was tried and
    // is *not* a win: it swings individual cases by +13% and −18% with no rule
    // visible, because `MC` has a second constraint this model omits — the
    // strip of `D` that one `jr` pass revisits. See the Phase 4 report; this is
    // what the `MC`/`KC`/`NC` sweep has to settle.
    // Row strips are whole `MR` panels and column groups whole `NR` slivers, so
    // every thread's micro-tiles line up with the block scatter and with the
    // write-back's fast path. `Plan::partition` owns the choice of how many of
    // each; it caps them at the panel and block counts, so a contraction with
    // three row panels and two column blocks uses six threads at most however
    // many were asked for and however much work it contains.
    // Reporting and execution share geometry resolution; unavailable worker
    // routes were rejected before taking a workspace or writing anything.
    let spmd = pm > 1;
    // INVARIANT: the plan validated serial's maximal NC, and p >= 1.
    //
    // At one participant the blocking is already the one the plan resolved:
    // `resolve::resolve` retargets to the serial width (`with_threads(1)`) when the
    // plan is built, so re-deriving it here would recompute the same `(mc, kc, nc)`
    // on every serial call. Only a wider call re-derives.
    let at_width = match p {
        1 => rg,
        _ => rg
            .with_threads(p)
            .expect("validated effective-width blocking"),
    };
    let CallShape {
        mc,
        kc,
        nc,
        blocked,
        grid_elems,
        grid_off,
        kd,
        ap_len,
    } = call_shape::<T>(plan, &fam, &at_width, swap, (m, n, k), (pm, pn));
    // C-line aligned strips, when asked for: one line of `C` is 64 bytes, so
    // the boundary is a multiple of both the panel and the line.
    let align = match rg.opts.align_c_lines {
        true => lcm(mr, (64 / core::mem::size_of::<T>()).max(1)),
        false => 0,
    };

    // Panel sizes come from the kernel's declared per-k sliver widths, so a
    // method that packs more reals per element (1m's "1e", 3m's sum plane)
    // automatically gets a correspondingly larger buffer. `A` is per thread and
    // allocated inside it, so it is first-touched on the node that will use it;
    // `B` is shared and allocated here.
    //
    // The `B` panel is cut into one slice per *column group*, not indexed by
    // absolute sliver, and the two differ: a group's sliver range moves between
    // `jc` blocks, because a tail block has fewer slivers to divide, so with
    // absolute indexing one group's next block would land on top of another
    // group's current one. There is nothing to order them — the barriers are per
    // group by design, and at `pm == 1` there are none at all — so it has to be
    // structural. It costs at most one sliver of padding per group, and it is
    // also a small win: a group's slice is contiguous, so groups do not share
    // cache lines at their boundaries.
    //
    // The stride between slices is the *worst-case* sliver size, `kd` deep and
    // not `pc_len` deep, precisely so that two groups sitting on different `pc`
    // blocks at the same moment still cannot overlap.
    //
    // `kd` is `min(kc, k)`, for the reason `mc` and `nc` above are clamped to the
    // problem: a packed panel holds **one K slab**, and `pack_a_rows` /
    // `pack_b_slivers` are handed `pc_len <= min(kc, k)` columns of it
    // (`b_sliver` is `b_per_k * pc_len` in `static_grid`/`dynamic`). Sizing by the
    // cache block alone over-allocates by `kc / k` on a shallow contraction (8x at
    // `k = 32`, `kc = 256`), which for a call without a workspace is the difference
    // between a small heap block and a fresh `mmap` plus page faults on every call;
    // measured, that was most of the small-shape per-call floor of tcontract-rs#156.
    // The persistent-Team route (tcontract-rs#239, numa-workspace-v1 section 7):
    // a token minted by a `threadteam::Team` keeps the worker buffers in the
    // team's per-member slots and the packed `B` panel in its per-domain
    // storage, and runs every cell inside one reserved team section. A plain
    // `Pool` token has no team workspace (`reserve` would answer
    // `NoWorkspace`), so it keeps the provider route below unchanged.
    let team_width = if lanes > 1 { lanes } else { p };
    let on_team = exec.token_ref().carries_team();
    let team = on_team.then(|| TeamMap::read(exec, team_width));
    // INVARIANT: `execution_geometry` keeps lanes and `p` within the budget,
    // so the narrowed token has exactly one participant per cell.
    assert!(
        team.as_ref().is_none_or(|t| t.width == team_width),
        "team of {team_width} exceeds budget {}",
        exec.budget()
    );
    // The barrier-bearing team route normally cuts the rows into one strip per
    // participant of each domain. When a domain has more participants than
    // whole `MR` panels, the extra strips are empty; that is the case in which
    // the planner picked `pn > 1` precisely because `panels < p`. Keep the
    // planner's `pm x pn` grid on the team route instead of collapsing it to a
    // `p x 1` domain grid (and instead of falling back to provider slots). A
    // one-domain dynamic call uses the dynamic scheduler and has no row
    // strips; a multi-domain dynamic call has no dynamic team route and uses
    // the static domain grid, so it is checked here too.
    let strips = m.div_ceil(mr).max(1);
    let domain_dynamic = dyn_jobs.is_some() && team.as_ref().is_some_and(|t| t.domains == 1);
    let planner_grid = team.as_ref().is_some_and(|map| {
        lanes == 1 && p > 1 && pm > 1 && !domain_dynamic && map.max_width > strips
    });
    // On the team route a barrier-bearing call's column groups are the L3
    // domains (BLIS's `jc` split): domain `g` of `D` packs its own panel and
    // its members are that group's row strips. At one domain that is `p x 1`
    // when the row panels can fill it; an underfilled grid keeps the planner's
    // `pm x pn` shape (`planner_grid` above). The arithmetic of every output
    // element is unchanged (the partition only decides who computes it). The
    // dynamic route keeps its shape at one domain and becomes the domain grid
    // at more.
    let team_spmd = match &team {
        Some(_) => lanes == 1 && p > 1 && (pm > 1 || dyn_jobs.is_some()) && !planner_grid,
        None => false,
    };
    let team_dyn = team_spmd && dyn_jobs.is_some() && team.as_ref().is_some_and(|t| t.domains == 1);
    let group_pn = match (&team, team_spmd && !team_dyn) {
        (Some(map), true) => map.domains,
        _ => pn,
    };
    let group_cap = nc.div_ceil(nr).div_ceil(group_pn);
    let b_group = panel_len(group_cap * nr, nr, kd, fam.b_pack);
    // Under batch-axis claiming every lane packs its own `B` into one slice of
    // the buffer, so the slices are cache-line aligned to keep lanes apart.
    let (panels, b_group) = match lanes > 1 {
        true => (
            lanes,
            b_group.next_multiple_of(64 / core::mem::size_of::<T::Real>()),
        ),
        false => (pn, b_group),
    };
    // What this call needs from the owner, if it has one. Everything is in
    // bytes except the element counts of the scratch vectors.
    let element = core::mem::size_of::<T::Real>();
    let req = WorkspaceReq {
        a_bytes: ap_len * element,
        tile_bytes: (fam.tile + fam.induced_scratch(kc)) * element + 2 * grid_elems * element,
        worker_scatter: Windows::elems(mc, nc, kd),
        // A direct-B call never touches the panel, so it asks for none.
        b_bytes: if direct_b {
            0
        } else {
            panels * b_group * element
        },
        team_scatter: am.len().div_ceil(mr)
            + bn.len().div_ceil(nr)
            + dm.len().div_ceil(mr)
            + dn.len().div_ceil(nr)
            + if beta == T::zero() {
                0
            } else {
                cm.len().div_ceil(mr)
            },
        barriers: if pm > 1 { pn } else { 0 },
    };
    // A planner-grid call spanning domains cannot share one domain's panel;
    // its column-group slices live in the lease's shared panel instead.
    let team_panel_in_lease = planner_grid && team.as_ref().is_some_and(|t| t.domains > 1);
    // The team route's storage: one per-member slot holding this participant's
    // `A` block, tile and scatter windows, and one panel per domain. A
    // barrier-free cell (lanes, `pm == 1`, serial) packs into slice
    // `domain_rank` of its domain's panel; a barrier-bearing domain shares one
    // slice; the dynamic route's one domain shares the whole panel; a
    // one-domain planner grid packs `pn` slices, one per column group.
    let member = req.member_layout();
    let team_req = team.as_ref().map(|map| {
        let slices = match planner_grid {
            true if map.domains == 1 => pn,
            true => 1,
            false => match team_spmd {
                true => 1,
                false => map.max_width,
            },
        };
        threadteam::WorkspaceReq {
            per_member: member.layout,
            per_domain: (!direct_b && !team_panel_in_lease).then(|| {
                std::alloc::Layout::from_size_align(
                    (slices * b_group * element).max(1),
                    TEAM_PANEL_ALIGN,
                )
                .expect("domain panel layout")
            }),
        }
    });
    // The call is counted where it is dispatched.
    let note_call = || {
        if let Some(st) = stats {
            st.note_call(p, req.b_bytes);
        }
    };
    if let (Some(st), true, None) = (stats, pm > 1, &team) {
        st.note_team_setup();
    }
    // On the domain-shaped team route the lease holds the shared scatter
    // vectors, one barrier per domain and the participants' domains, and its
    // panel is unused. A planner-grid team call takes a grid-shaped lease for
    // its `pn` barriers (and its panel when the grid spans domains). Without
    // an owner the set is call-local, as the provider route's is.
    let local_arena;
    let mut lease = match &team {
        Some(map) => {
            let owner = match workspace {
                Some(ws) => ws,
                None => {
                    local_arena = tcontract_exec::ArenaProvider::new();
                    &local_arena as &dyn WorkspaceProvider
                }
            };
            if planner_grid {
                Some(owner.take_team(&req, pm, pn))
            } else {
                let tok = exec
                    .token()
                    .limit(NonZeroUsize::new(map.width).unwrap_or(NonZeroUsize::MIN));
                Some(owner.take_team_domains(&req, tok.places(), tok.domains()))
            }
        }
        None => workspace.map(|ws| ws.take_team(&req, pm, pn)),
    };
    // The panel lives in the lease when there is one, and in a call-local
    // allocation otherwise; a direct-B call sizes it to zero either way. The
    // pointer is taken before the scatter borrow, which is held to the end.
    // The team route's panels are its domains' and are taken per participant,
    // except when a planner grid spanning domains uses the lease's panel.
    let has_lease = lease.is_some();
    let mut local_bp = match has_lease || direct_b {
        true => None,
        false => Some(Panel::<T::Real>::new(panels * b_group)),
    };
    let bp_ptr = match lease.as_mut() {
        Some(_) if team.is_some() && !team_panel_in_lease => {
            std::ptr::NonNull::<T::Real>::dangling().as_ptr()
        }
        Some(l) => l.panel(req.b_bytes) as *mut T::Real,
        None => match local_bp.as_mut() {
            Some(p) => p.as_mut_ptr(),
            // A direct-B call reads B in place, so it has no panel at all.
            None => std::ptr::NonNull::<T::Real>::dangling().as_ptr(),
        },
    };
    // A leased team set also carries the scatter vectors and the barriers, so a
    // steady-state call reuses their capacity instead of allocating five
    // vectors and a barrier list. Both are taken as shared slices once the
    // filling is done, so they can be borrowed together.
    let mut local_scatter = Vec::new();
    let local_bars: Vec<Barrier>;
    let runs = {
        let buf = match lease.as_mut() {
            Some(l) => l.scatter_mut(),
            None => &mut local_scatter,
        };
        buf.clear();
        buf.reserve(req.team_scatter);
        ScatterRuns {
            a: am.append_block_scatter(buf, mr),
            b: bn.append_block_scatter(buf, nr),
            dm: dm.append_block_scatter(buf, mr),
            dn: dn.append_block_scatter(buf, nr),
            cm: match beta == T::zero() {
                true => (buf.len(), buf.len()),
                false => cm.append_block_scatter(buf, mr),
            },
        }
    };
    let (scatter_buf, bars) = match lease.as_ref() {
        Some(l) => (l.scatter(), l.barriers()),
        None => {
            // INVARIANT: a barrier is only ever read under `pm > 1` - `run_strip`
            // takes `&bars[g]` only then, and `run_dynamic` (the only other reader)
            // needs `dyn_jobs`, which `execution_geometry` grants at `pm > 1` and
            // only for the barrier-bearing route. A serial call therefore builds
            // none.
            local_bars = match pm {
                0 | 1 => Vec::new(),
                _ => (0..pn).map(|_| Barrier::new(pm)).collect(),
            };
            (local_scatter.as_slice(), local_bars.as_slice())
        }
    };

    let cx = Ctx::<T> {
        plan,
        fam,
        packers: rg.packers::<T>(),
        emitter: rg.emitter::<T>(),
        call,
        direct_b,
        mr,
        nr,
        mc,
        kc,
        nc,
        m,
        n,
        k,
        b_group,
        am,
        ak,
        bk,
        bn,
        cm,
        cn,
        dm,
        dn,
        ha,
        hb,
        hc,
        scatter: scatter_buf,
        runs,
        blocked,
        grid_off,
        grid_elems,
        conj_a,
        conj_b,
        tri: tile::TileTri::of(plan, swap),
        nt_slab_eligible: tile::nt_slab_eligible::<T>(
            plan,
            beta,
            m,
            n,
            k,
            mc,
            kc,
            nr,
            dm,
            blocked.is_none(),
        ),
        alpha,
        beta,
        a: Shared(ptr_a as *mut T),
        b: Shared(ptr_b as *mut T),
        c: Shared(c as *mut T),
        d: Shared(d),
        bp: Shared(bp_ptr),
    };

    // Worker buffers come from the owner when there is one, and from a fresh
    // per-call panel otherwise; either way they are the caller-of-`f`'s for the
    // duration of `f`, and the 4m scratch is carved out of the tile.
    let win_elems = Windows::elems(mc, nc, kd);
    let with_buffers = |f: &mut dyn FnMut(*mut T::Real, *mut T::Real, Windows)| match workspace {
        Some(ws) => {
            ws.with_worker(&req, &mut |a, tile, sc| {
                // Every entry is written before it is read, so growing without
                // clearing is enough, and a steady-state call does not touch it.
                if sc.len() < win_elems {
                    sc.resize(win_elems, 0);
                }
                f(
                    a as *mut T::Real,
                    tile as *mut T::Real,
                    Windows::new(sc.as_mut_ptr(), mc, nc, kd),
                )
            });
        }
        None => {
            let mut ap = Panel::<T::Real>::new(ap_len);
            // The same region the workspace request asks for: tile, induced scratch and
            // the blocked path's two tile grids.
            let mut tile =
                Panel::<T::Real>::new(fam.tile + fam.induced_scratch(kc) + 2 * grid_elems);
            // Small calls keep their windows on the stack: a bare 8^3 call must not
            // pay a heap allocation for scratch of a few hundred bytes
            // (`benches/overhead_smoke`, T6 counts exactly this).
            let mut small = [0i64; SMALL_WINDOWS];
            let mut large;
            let sc: &mut [i64] = if win_elems <= SMALL_WINDOWS {
                &mut small[..win_elems]
            } else {
                large = vec![0i64; win_elems];
                &mut large
            };
            f(
                ap.as_mut_ptr(),
                tile.as_mut_ptr(),
                Windows::new(sc.as_mut_ptr(), mc, nc, kd),
            );
        }
    };
    let scratch_off = fam.tile;

    if let (Some(map), Some(team_req), Some(lease)) = (&team, team_req, lease.as_ref()) {
        let shape = TeamCells {
            lanes,
            p,
            pm,
            pn,
            spmd: team_spmd,
            grid: planner_grid,
            dyn_jobs: dyn_jobs.filter(|_| team_dyn || planner_grid),
            align,
        };
        note_call();
        if let (Some(st), true) = (stats, team_spmd || planner_grid) {
            st.note_team_setup();
        }
        // SAFETY: `execute`'s contract covers the accesses; the cells partition
        // the output as on the provider route, and every buffer a cell uses is
        // its participant's slot or its domain's panel.
        return unsafe {
            run_team::<T>(
                exec,
                map,
                team_req,
                member,
                lease,
                &cx,
                shape,
                win_elems,
                scratch_off,
                stats,
            )
        };
    }

    if lanes > 1 {
        // Barrier-free: lane `i` runs a contiguous share of the batch entries,
        // each with the serial blocking and its own `A`, `B` and tile, so every
        // entry's arithmetic is the serial path's.
        let items = plan.stats.batch;
        let lane = |i: usize| {
            let bpart = BPart {
                panel: i,
                ..BPart::SERIAL
            };
            with_buffers(&mut |ap, tile, win| {
                // SAFETY: `execute`'s contract covers the accesses; the lanes'
                // item ranges are disjoint, so they write disjoint entries of
                // `D`, and each lane's buffers and `B` slice are its own.
                unsafe {
                    run_strip::<T>(
                        &cx,
                        i * items / lanes..(i + 1) * items / lanes,
                        0,
                        m,
                        0,
                        n,
                        ap,
                        tile,
                        tile.add(scratch_off),
                        win,
                        bpart,
                    )
                }
            });
        };
        // Barrier-free lanes: the token starts at most `budget` tasks, and each
        // lane runs serially, so its child token is not needed.
        note_call();
        exec.token().fork(lanes, |i, _| lane(i));
        return Ok(());
    }

    if p == 1 {
        note_call();
        // A one-participant call keeps its packed `B` panel and block scatter in
        // the calling thread's worker slot (the lease above came from that slot),
        // so no provider-wide lock is taken on a warm call. The rest of the setup
        // (geometry, blocking, panel sizing, `Ctx`) is rebuilt once per call; see
        // the tcontract-rs#156 report.
        with_buffers(&mut |ap, tile, win| {
            // SAFETY: `execute`'s contract, and these buffers are exclusive to
            // this call for its duration.
            unsafe {
                run_strip::<T>(
                    &cx,
                    0..plan.stats.batch,
                    0,
                    m,
                    0,
                    n,
                    ap,
                    tile,
                    tile.add(scratch_off),
                    win,
                    BPart::SERIAL,
                )
            }
        });
        return Ok(());
    }

    // One barrier per column group, each shared by exactly the `pm` threads
    // that write and read that group's slice of the packed `B` panel. Groups
    // never need to synchronise with each other, so they do not: the barrier is
    // `pm`-way, not `p`-way. At `pm == 1` there is nothing to synchronise and
    // the threads take no barrier at all — which `bars` being empty expresses.

    // One thread's whole job, as a function of its index in the `pm x pn` grid.
    // Written once; the broadcast below runs it on the `Exec`'s workers. The
    // partition, the strips and therefore the arithmetic are the same at every
    // width, which is why the result stays bitwise identical to serial.
    let claim = std::sync::atomic::AtomicUsize::new(0);
    let cell = |t: usize| {
        let cx = &cx;
        if let Some((job_m, job_n, _)) = dyn_jobs {
            with_buffers(&mut |ap, tile, win| {
                let bufs = Bufs {
                    win,
                    ap,
                    tile,
                    scratch: tile.add(scratch_off),
                    grid: grid_base(tile, grid_off, grid_elems, false),
                    grid2: grid_base(tile, grid_off, grid_elems, true),
                    ntiles: (n.div_ceil(nr)).max(1),
                };
                // SAFETY: `execute`'s contract covers the accesses; the claim
                // counter hands each job to one worker, and jobs partition the
                // output within an epoch. The barrier has `p` participants.
                unsafe {
                    dynamic::run_dynamic::<T>(
                        cx, t, p, job_m, job_n, &claim, &bars[0], bufs, stats, cx.bp.0,
                    )
                };
            });
            return;
        }
        let (r, g) = (t / pn, t % pn);
        let bpart = BPart {
            g,
            panel: g,
            pn,
            r,
            pm,
            bar: (pm > 1).then(|| &bars[g]),
            base: core::ptr::null_mut(),
        };
        let (lo, hi) = tcontract_kernel::partition::strip(r, pm, cx.m, mr, align);
        with_buffers(&mut |ap, tile, win| {
            // SAFETY: `execute`'s contract covers the accesses; the strips and
            // column groups partition the output, so this thread's writes are
            // disjoint from every other thread's.
            unsafe {
                run_strip::<T>(
                    cx,
                    0..plan.stats.batch,
                    lo,
                    hi,
                    0,
                    n,
                    ap,
                    tile,
                    tile.add(scratch_off),
                    win,
                    bpart,
                )
            };
        });
    };

    if !spmd {
        // `pm == 1`: every column group has exactly one thread and writes and
        // reads only its own slice of the panel, so no barrier is taken and the
        // cells are an ordinary barrier-free partition. The arithmetic and the
        // active-width blocking are the same as the team's.
        note_call();
        exec.token().fork(p, |t, _| cell(t));
        return Ok(());
    }
    // The team: `p = pm * pn` participants, the barrier counts above. A narrower
    // token would run fewer participants than the barriers wait for, so the
    // width is checked, not clamped.
    // INVARIANT: `execution_geometry` keeps `p <= budget` (the grid is clamped to
    // the width the decision allows, which never exceeds the budget).
    assert!(
        p <= exec.budget(),
        "team of {p} exceeds budget {}",
        exec.budget()
    );
    // INVARIANT: `p >= 2` here (`pm > 1`).
    let width = NonZeroUsize::new(p).unwrap_or(NonZeroUsize::MIN);
    // `broadcast` runs nothing when it declines, so a refusal is a real
    // either/or and never a partial execution.
    note_call();
    // INVARIANT: `team_allowed` asked the same token the same question and
    // `can_broadcast` agrees with `broadcast`'s refusal, so this cannot refuse.
    exec.token()
        .limit(width)
        .broadcast(cell)
        .expect("can_broadcast agreed with broadcast");
    Ok(())
}

/// Alignment of a domain panel: a page, which is what threadteam hands out
/// anyway; stated so a layout never asks for more.
const TEAM_PANEL_ALIGN: usize = 4096;

/// What the team route reads of a region's domain map before its section:
/// the number of domains and the widest one. The participants' own places
/// come with their workspace inside the section.
struct TeamMap {
    /// Participants of the section.
    width: usize,
    /// Distinct L3 domains among them.
    domains: usize,
    /// Members of the widest domain.
    max_width: usize,
}

impl TeamMap {
    /// The map of `exec`'s token narrowed to `width`: the map the team section
    /// at that width reports (threadteam resolves both from the team's
    /// placement, and caches it, so reading it allocates nothing when warm).
    fn read(exec: &mut Exec<'_>, width: usize) -> Self {
        let tok = exec
            .token()
            .limit(NonZeroUsize::new(width).unwrap_or(NonZeroUsize::MIN));
        let width = tok.budget().get();
        TeamMap {
            width,
            domains: tok.domains().len().max(1),
            max_width: tok
                .places()
                .iter()
                .map(|p| p.domain_width)
                .max()
                .unwrap_or(1)
                .max(1),
        }
    }
}

/// The cell shape of a team-route call.
#[derive(Clone, Copy)]
struct TeamCells {
    /// Batch lanes (> 1: barrier-free, one per participant).
    lanes: usize,
    /// Participants of an in-item call.
    p: usize,
    /// The planner's row strips.
    pm: usize,
    /// The planner's column groups.
    pn: usize,
    /// Barrier-bearing: domains are the column groups.
    spmd: bool,
    /// Barrier-bearing: the planner's `pm x pn` grid on the team.
    grid: bool,
    /// The dynamic route at one domain.
    dyn_jobs: Option<(usize, usize, usize)>,
    /// C-line alignment of the row strips.
    align: usize,
}

/// The team route: reserve the participants' slots and the domains' panels on
/// the persistent team and run every cell in one section (tcontract-rs#239).
///
/// A warm call (same request on the same team) grows nothing: threadteam's
/// `run_with` skips its grow phase, the lease reuses its scatter capacity and
/// barriers, and no provider worker slot is checked out or created.
///
/// # Safety
///
/// As [`execute_packed`]; `cx` and `lease` describe this call.
#[allow(clippy::too_many_arguments)] // INVARIANT: the call's prepared state.
unsafe fn run_team<T: Element>(
    exec: &mut Exec<'_>,
    map: &TeamMap,
    team_req: threadteam::WorkspaceReq,
    member: tcontract_exec::MemberLayout,
    lease: &tcontract_exec::TeamLease<'_>,
    cx: &Ctx<'_, T>,
    shape: TeamCells,
    win_elems: usize,
    scratch_off: usize,
    stats: Option<&dynamic::DynStats>,
) -> Result<(), ExecError> {
    let (mc, nc, kd) = (cx.mc, cx.nc, cx.kc.min(cx.k));
    let (bars, ordinals) = (lease.barriers(), lease.domain_ordinals());
    let claim = std::sync::atomic::AtomicUsize::new(0);
    let items = cx.plan.stats.batch;
    let cell = |t: usize,
                place: threadteam::ParticipantPlace,
                base: *mut u8,
                panel_len: usize,
                slot: *mut u8| {
        #[cfg(not(test))]
        let _ = panel_len;
        // SAFETY: the slot is this participant's alone and laid out by `member`.
        let (ap, tile, sc) = unsafe {
            (
                slot.add(member.a).cast::<T::Real>(),
                slot.add(member.tile).cast::<T::Real>(),
                slot.add(member.scatter).cast::<i64>(),
            )
        };
        // The slot is uninitialised; the windows are read as `i64` slices, so
        // they are given a value first (every entry is written before the
        // driver reads it, as on the provider route).
        // SAFETY: the slot holds `win_elems` scatter entries.
        unsafe { core::ptr::write_bytes(sc, 0, win_elems) };
        let win = Windows::new(sc, mc, nc, kd);
        // SAFETY: inside `tile`'s region, as on the provider route.
        let scratch = unsafe { tile.add(scratch_off) };
        let ord = ordinals.get(t).copied().unwrap_or(0);
        #[cfg(test)]
        team_trace::cell(t, ord, place, base as usize, panel_len);
        if let Some((job_m, job_n, _)) = shape.dyn_jobs {
            let bufs = Bufs {
                win,
                ap,
                tile,
                scratch,
                grid: grid_base(tile, cx.grid_off, cx.grid_elems, false),
                grid2: grid_base(tile, cx.grid_off, cx.grid_elems, true),
                ntiles: (cx.n.div_ceil(cx.nr)).max(1),
            };
            // One domain: its domain-shaped barrier has all `p` participants
            // and its panel is the whole call's. A multi-domain planner grid
            // has no domain barrier; its grid-shaped lease has one `p`-wide
            // barrier and the shared panel.
            let bar = if shape.grid { &bars[0] } else { &bars[ord] };
            let panel = if shape.grid && map.domains > 1 {
                cx.bp.0
            } else {
                base.cast()
            };
            // SAFETY: as the provider route's dynamic cell; `bar` has all `p`
            // participants and `panel` is the whole call's panel.
            unsafe {
                dynamic::run_dynamic::<T>(
                    cx, t, shape.p, job_m, job_n, &claim, bar, bufs, stats, panel,
                )
            };
            return;
        }
        let (range, lo, hi, bpart) = if shape.lanes > 1 {
            // Lane `t` packs into slice `domain_rank` of its domain's panel.
            let part = BPart {
                panel: place.domain_rank,
                base,
                ..BPart::SERIAL
            };
            (
                t * items / shape.lanes..(t + 1) * items / shape.lanes,
                0,
                cx.m,
                part,
            )
        } else if shape.grid {
            // Planner `pm x pn` grid on the team: column group `g`, row strip
            // `r`. One domain packs `pn` slices in its per-domain panel; a grid
            // spanning domains shares the lease panel (`base` null selects it).
            let (g, r) = (t % shape.pn, t / shape.pn);
            let base = match map.domains {
                1 => base,
                _ => core::ptr::null_mut(),
            };
            let part = BPart {
                g,
                panel: g,
                pn: shape.pn,
                r,
                pm: shape.pm,
                bar: (shape.pm > 1).then(|| &bars[g]),
                base,
            };
            let (lo, hi) =
                tcontract_kernel::partition::strip(r, shape.pm, cx.m, cx.mr, shape.align);
            (0..items, lo, hi, part)
        } else if shape.spmd {
            // Column group = domain; row strip = rank in the domain.
            let w = place.domain_width;
            let part = BPart {
                g: ord,
                panel: 0,
                pn: bars.len(),
                r: place.domain_rank,
                pm: w,
                bar: (w > 1).then(|| &bars[ord]),
                base,
            };
            let (lo, hi) =
                tcontract_kernel::partition::strip(place.domain_rank, w, cx.m, cx.mr, shape.align);
            (0..items, lo, hi, part)
        } else {
            // Barrier-free grid (`pm == 1`, or serial): group `t` of `pn`.
            let part = BPart {
                g: t,
                panel: place.domain_rank,
                pn: shape.pn,
                base,
                ..BPart::SERIAL
            };
            (0..items, 0, cx.m, part)
        };
        // SAFETY: `execute`'s contract; the cells partition the output, and
        // `ap`, `tile` and the windows are this participant's slot.
        unsafe { run_strip::<T>(cx, range, lo, hi, 0, cx.n, ap, tile, scratch, win, bpart) };
    };
    let width = NonZeroUsize::new(map.width).unwrap_or(NonZeroUsize::MIN);
    let run = exec.token().limit(width).team(|mut t| {
        // The lease's barriers were sized from the token's map; the section's
        // is the same placement (threadteam resolves both from the team's).
        assert_eq!(t.size().get(), map.width, "team section width");
        if !shape.grid {
            for i in 0..map.width {
                assert_eq!(
                    t.domain_index(i),
                    ordinals.get(i).copied(),
                    "the section's domain map is the token's"
                );
            }
        } else if map.domains == 1 {
            for i in 0..map.width {
                assert_eq!(
                    t.domain_index(i),
                    Some(0),
                    "a one-domain planner grid stays on one domain"
                );
            }
        }
        let mut r = t.reserve(&team_req)?;
        r.run_with(|p, ws| {
            let place = ws.place();
            let panel = ws.domain_panel();
            let slot = ws.member_scratch().as_mut_ptr().cast::<u8>();
            cell(p.index(), place, panel.as_ptr(), panel.len(), slot);
        })
    });
    // INVARIANT: a token that carries a team hands its (sub)team over at once
    // and never refuses (`threadteam::Exec::team`).
    run.expect("a team token's scope is never refused")
        .map_err(ExecError::from)
}

/// `D = op_D(beta * op_C(C))` for an empty contraction, one cache block of the
/// output at a time: the scatter entries of a block are gathered into a small
/// stack buffer rather than expanded for the whole role.
///
/// # Safety
/// As [`execute_packed`]: `c` (unless `beta` is zero) and `d` are valid for the
/// offsets of the plan's scatters.
#[allow(clippy::too_many_arguments)] // INVARIANT: the call's operand and scatter set.
unsafe fn scale_only_blocks<T: Element>(
    plan: &PackedPlan,
    beta: T,
    c: *const T,
    hc: &ScatterMap,
    cm: &ScatterMap,
    cn: &ScatterMap,
    dm: &ScatterMap,
    dn: &ScatterMap,
    d: *mut T,
) {
    const BLOCK: usize = 256;
    let (m, n) = (cm.len(), cn.len());
    let mut buf = [[0i64; BLOCK]; 4];
    let mut batch_c = hc.cursor(0);
    let mut batch_d = plan.h_d.cursor(0);
    for _ in 0..plan.stats.batch {
        let (ch, dh) = (
            c.offset(batch_c.offset() as isize),
            d.offset(batch_d.offset() as isize),
        );
        batch_c.advance();
        batch_d.advance();
        let mut i0 = 0;
        while i0 < m {
            let rows = BLOCK.min(m - i0);
            cm.fill(i0, &mut buf[0][..rows]);
            dm.fill(i0, &mut buf[1][..rows]);
            let mut j0 = 0;
            while j0 < n {
                let cols = BLOCK.min(n - j0);
                cn.fill(j0, &mut buf[2][..cols]);
                dn.fill(j0, &mut buf[3][..cols]);
                scale_only::<T>(
                    beta,
                    ch,
                    &buf[0][..rows],
                    &buf[2][..cols],
                    plan.conj_c,
                    dh,
                    &buf[1][..rows],
                    &buf[3][..cols],
                    plan.conj_d,
                );
                j0 += cols;
            }
            i0 += rows;
        }
    }
}

/// The blocking and buffer geometry of one call at its active width: the
/// cache blocks clamped to the problem, whether the blocked outer traversal
/// applies, its tile grids, and the packed `A` block. Shared by the packed
/// driver and the fused grouped-GEMM route (`fused`), so both size and walk
/// their buffers with one copy of the rule.
#[derive(Clone, Copy)]
pub(crate) struct CallShape {
    pub(crate) mc: usize,
    pub(crate) kc: usize,
    pub(crate) nc: usize,
    blocked: Option<block::BlockShape>,
    /// One tile grid of the blocked path, in reals (zero when it does not apply).
    pub(crate) grid_elems: usize,
    /// Reals from a worker's tile base to its first tile grid.
    grid_off: usize,
    /// Depth of one packed K slab, `min(kc, k)`.
    pub(crate) kd: usize,
    /// Reals of one worker's packed `A` block.
    pub(crate) ap_len: usize,
}

/// [`CallShape`] for `plan` on family `fam`, with `at_width` the resolution at
/// the call's active width and `(pm, pn)` its grid.
fn call_shape<T: Element>(
    plan: &PackedPlan,
    fam: &DriverFamily<T::Real>,
    at_width: &tcontract_kernel::ResolvedGemm<T::Real>,
    swap: bool,
    (m, n, k): (usize, usize, usize),
    (pm, pn): (usize, usize),
) -> CallShape {
    let (mr, nr) = (fam.mr, fam.nr);
    let blocking = Blocking {
        mc: at_width.mc,
        kc: at_width.kc,
        nc: at_width.nc,
    };
    let Blocking { mc, kc, nc } = blocking;
    let mc = mc.min(m.next_multiple_of(mr));
    let nc = nc.min(n.next_multiple_of(nr));
    // Whether the blocked outer traversal applies, computed here because this is
    // where the plan's oriented role axes and the resolved blocking meet. It needs
    // the role's fastest axes to disagree *and* the contraction to fit one K slab and
    // one NC panel - which is what keeps a block's accumulator complete without
    // cross-slab work, ownership or barrier changes.
    // The block buys a contiguous pack and pays for it with a per-block permutation and
    // metadata (measured at about 9 ms a call on the campaign's shapes). How much the pack
    // is worth is the operand's element count against the output's - `m*k` against `m*n`,
    // i.e. roughly `k` against `n`. Over the 98 tcbench rows at 1T, with the path on and
    // off measured alternately in one session, `n <= 64 and k > n` is the only class that
    // wins without losing: 4 wins, 0 losses, 2 neutral, median x1.14, the individual cases
    // up to x1.74 (`abjc-cbka-kj` f64 42.0 -> 24.1 ms). A thin output against a deeper
    // contraction is also exactly the domain TBLIS's own advantage lives in
    // (`docs/design/blocked-outer-traversal.md`, section 9).
    let blocked = block::blocked_eligibility(
        &plan.stats,
        swap,
        k,
        n,
        kc,
        nc,
        (64 / core::mem::size_of::<T>()).max(1),
        BLOCK_MC_BUDGET,
        mr,
    )
    // **Serial only**, and not with a family that writes `D` itself:
    //
    // * The blocked path enumerates every block of the role, which is only a worker's own
    //   work when its strip is the whole `m` range - so `pm == 1`. It also fills only its
    //   own column tiles, while the grid permutation reads every column tile of the grid,
    //   so `pn == 1` as well; with a column-group worker the permutation would read grid
    //   slots nobody initialized. Partitioning the block itself is a separate change.
    // * A Direct family writes `D` inside the tile call instead of the tile, so a
    //   collected tile would never be written and the emission below would read scratch
    //   that no kernel touched. `direct_tile` also tests `collect` now, which is the
    //   invariant itself; this filter keeps such a call off the path entirely.
    .filter(|_| pm == 1 && pn == 1)
    .filter(|_| !matches!(fam.kernel, UkrFn::Direct(_)))
    // A rank-k triangle is enforced per micro-tile in `compute_block`; the
    // blocked path emits whole grids of tiles and has no such mask.
    .filter(|_| plan.tri.is_none());
    // Two whole grids when it applies: the block's own row order and the output's.
    // The block is the span axis whole times a line's worth along the operand's fastest
    // axis; every other axis contributes one value, exactly as `block::rows` builds it. It
    // sizes both the packed panel and the tile grid.
    let block_rows = match blocked {
        None => 0,
        Some(shape) => {
            let mut axes_buf = [block::Role::EMPTY; block::MAX_AXES];
            let axes = block::role_into(&plan.stats, swap, &mut axes_buf);
            axes[shape.span].extent * shape.line_len
        }
    };
    let grid_elems = match blocked {
        None => 0,
        // One slot per (row tile, column tile) of a block.
        Some(_) => {
            tcontract_kernel::tile_planes(fam.tile_fmt)
                * mr
                * nr
                * block_rows.div_ceil(mr)
                * n.div_ceil(nr)
        }
    };
    // The blocked path sizes `MC` by the block rather than the other way round - the
    // eligibility already made the block fit `BLOCK_MC_BUDGET`.
    let mc = match blocked {
        None => mc,
        Some(_) => block_rows.next_multiple_of(mr),
    };
    // The blocked path hands the packer a *raw* panel pointer and asks it to write
    // `block_rows` rows, and hands the emitter a raw tile pointer into a grid it also
    // sized. `pack_a_rows`'s contract - "the caller supplies a sufficiently sized
    // output" - is discharged here or nowhere, and a mistake in this geometry would
    // corrupt the heap rather than fail. Check it once per call, where all four
    // numbers are in hand; the hot loops keep their `debug_assert`s.
    if blocked.is_some() {
        assert!(
            block_rows <= mc,
            "blocked path: {block_rows} block rows exceed the {mc}-row A panel"
        );
        assert!(
            k <= kc && n <= nc,
            "blocked path: one K slab and one NC panel are the condition for a single \
             emission; k={k} kc={kc} n={n} nc={nc}"
        );
        let slots = block_rows.div_ceil(mr).max(1) * n.div_ceil(nr).max(1);
        assert!(
            grid_elems >= slots * tcontract_kernel::tile_planes(fam.tile_fmt) * mr * nr,
            "blocked path: {grid_elems} grid reals cannot hold {slots} tiles"
        );
    }
    // The grids live after the tile and the induced scratch in the worker's region.
    let grid_off = fam.tile + fam.induced_scratch(kc);
    #[cfg(feature = "phase-timing")]
    if std::env::var_os("TCONTRACT_PHASE").is_some() {
        eprintln!("BLOCKED {blocked:?} grid_elems={grid_elems}");
        if blocked.is_some() {
            // Which strides the role actually has, not just how long its axes are: two
            // shapes with the same `BlockShape` and different strides behave very
            // differently under this traversal, and that is what this prints.
            let mut axes_buf = [block::Role::EMPTY; block::MAX_AXES];
            let axes = block::role_into(&plan.stats, swap, &mut axes_buf);
            eprintln!("BLOCKED-AXES {axes:?}");
        }
    }
    let kd = kc.min(k);
    let ap_len = panel_len(mc, mr, kd, fam.a_pack);
    CallShape {
        mc,
        kc,
        nc,
        blocked,
        grid_elems,
        grid_off,
        kd,
        ap_len,
    }
}

/// Test-only record of the team route: which thread ran which cell, in which
/// domain and on which panel, and every panel slice a thread packed into.
#[cfg(test)]
pub(crate) mod team_trace {
    use std::sync::Mutex;
    use std::thread::ThreadId;

    /// `(thread, participant, domain ordinal, place, panel base, panel bytes)`.
    pub(crate) type Cell = (
        ThreadId,
        usize,
        usize,
        threadteam::ParticipantPlace,
        usize,
        usize,
    );

    /// `(thread, start of the packed slice)`.
    pub(crate) type Pack = (ThreadId, usize);
    type Record = (Vec<Cell>, Vec<Pack>);

    static ON: Mutex<Option<Record>> = Mutex::new(None);

    fn with(f: impl FnOnce(&mut Record)) {
        let mut g = ON.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = g.as_mut() {
            f(rec);
        }
    }

    pub(crate) fn cell(
        t: usize,
        ord: usize,
        place: threadteam::ParticipantPlace,
        base: usize,
        len: usize,
    ) {
        let me = std::thread::current().id();
        with(|r| r.0.push((me, t, ord, place, base, len)));
    }

    pub(crate) fn pack(ptr: usize) {
        let me = std::thread::current().id();
        with(|r| r.1.push((me, ptr)));
    }

    /// Run `f` with recording on and return what it recorded. Serialised:
    /// one recording at a time.
    pub(crate) fn record(f: impl FnOnce()) -> Record {
        static ONE: Mutex<()> = Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        *ON.lock().unwrap_or_else(|e| e.into_inner()) = Some(Default::default());
        f();
        ON.lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default()
    }
}
