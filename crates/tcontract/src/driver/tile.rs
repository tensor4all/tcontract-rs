//! The micro-tile half of the loop nest: packing of one epoch's panels, the two
//! innermost loops with their direct-path branches and first-slab rule, and the
//! write-back call. Shared by the static and the dynamic scheduler so there is one
//! copy of the arithmetic.

#[cfg(target_arch = "x86_64")]
use core::any::TypeId;
use core::mem::{size_of, MaybeUninit};

#[cfg(any(target_arch = "x86_64", test))]
use num_complex::Complex;
use tcontract_kernel::scatter::{ScatterMap, IRREGULAR};
use tcontract_kernel::{Element, Real, UkrAux, UkrFn};

use super::Ctx;
use crate::plan::{PackedPlan, Tri};
use tcontract_kernel::writeback::{writeback_masked, TileMask};

/// Maximum `m * nr` elements staged in L1 for 64B-aligned non-temporal
/// multi-column write-back (`1024 * 16 B = 16 KiB` for `Complex<f64>`).
const NT_SLAB_MAX_ELEMS: usize = 1024;
/// Maximum `m` rows for the stack row-index array.
const NT_SLAB_MAX_M: usize = 256;
/// Maximum `nr` columns for the stack column-index array.
const NT_SLAB_MAX_NR: usize = 32;
/// Maximum shallow `k` depth where output RFO traffic dominates over kernel compute.
const NT_SLAB_MAX_K: usize = 16;
/// Minimum total output volume (bytes) to bypass cache-allocate RFO via NT stores.
const NT_SLAB_MIN_BYTES: u64 = 32 * 1024 * 1024;

#[cfg(target_arch = "x86_64")]
#[inline]
fn have_avx512f() -> bool {
    use std::sync::OnceLock;
    static YES: OnceLock<bool> = OnceLock::new();
    *YES.get_or_init(|| std::is_x86_feature_detected!("avx512f"))
}

#[inline]
fn nt_slab_simd_supported<T: Element>() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        have_avx512f()
            && (TypeId::of::<T>() == TypeId::of::<Complex<f64>>()
                || TypeId::of::<T>() == TypeId::of::<f64>())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Decide once per call whether full `m x nr` contiguous output column-slabs
/// qualify for L1-staged 64-byte-aligned non-temporal streaming stores.
pub(super) fn nt_slab_eligible<T: Element>(
    plan: &PackedPlan,
    beta: T,
    m: usize,
    n: usize,
    k: usize,
    mc: usize,
    kc: usize,
    nr: usize,
    dm: &ScatterMap,
    unblocked: bool,
) -> bool {
    if plan.explicit_packed || !unblocked || plan.tri.is_some() || !nt_slab_simd_supported::<T>() {
        return false;
    }
    if beta != T::zero() || k == 0 || k > NT_SLAB_MAX_K || k > kc {
        return false;
    }
    if m == 0 || m > mc || m > NT_SLAB_MAX_M || nr == 0 || nr > NT_SLAB_MAX_NR {
        return false;
    }
    let Some(slab_elems) = m.checked_mul(nr) else {
        return false;
    };
    if slab_elems > NT_SLAB_MAX_ELEMS || !(slab_elems * size_of::<T>()).is_multiple_of(64) {
        return false;
    }
    if dm.run_structure() != Some((m, 1)) {
        return false;
    }
    let out_bytes = (plan.stats.batch as u64)
        .saturating_mul(m as u64)
        .saturating_mul(n as u64)
        .saturating_mul(size_of::<T>() as u64);
    out_bytes >= NT_SLAB_MIN_BYTES
}

/// Copy `len` contiguous elements from L1-resident `src` to `dst` using
/// 64-byte-aligned non-temporal streaming stores (`_mm512_stream_pd`), falling
/// back to regular stores only on unaligned prefixes/tails. Returns `true` if
/// any non-temporal store was issued (caller must execute `_mm_sfence()`).
#[inline(always)]
unsafe fn stream_copy_nt<T: Element>(src: *const T, dst: *mut T, len: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() && have_avx512f() {
        return stream_copy_nt_c64_avx512(
            src as *const Complex<f64>,
            dst as *mut Complex<f64>,
            len,
        );
    }
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<f64>() && have_avx512f() {
        return stream_copy_nt_f64_avx512(src as *const f64, dst as *mut f64, len);
    }
    core::ptr::copy_nonoverlapping(src, dst, len);
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn stream_copy_nt_c64_avx512(
    src: *const Complex<f64>,
    dst: *mut Complex<f64>,
    len: usize,
) -> bool {
    use core::arch::x86_64::*;

    if ((dst as usize) & 15 != 0) || len < 8 {
        core::ptr::copy_nonoverlapping(src, dst, len);
        return false;
    }
    let ps = src as *const f64;
    let pd = dst as *mut f64;
    let mut j = 0usize;
    while j < len && ((dst.add(j) as usize) & 63 != 0) {
        *dst.add(j) = *src.add(j);
        j += 1;
    }
    let mut issued = false;
    while j + 4 <= len {
        let off = 2 * j;
        // INVARIANT: `(pd + off)` is 64-byte aligned after the prefix loop.
        _mm512_stream_pd(pd.add(off), _mm512_loadu_pd(ps.add(off)));
        issued = true;
        j += 4;
    }
    while j < len {
        *dst.add(j) = *src.add(j);
        j += 1;
    }
    issued
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn stream_copy_nt_f64_avx512(src: *const f64, dst: *mut f64, len: usize) -> bool {
    use core::arch::x86_64::*;

    if ((dst as usize) & 7 != 0) || len < 16 {
        core::ptr::copy_nonoverlapping(src, dst, len);
        return false;
    }
    let mut j = 0usize;
    while j < len && ((dst.add(j) as usize) & 63 != 0) {
        *dst.add(j) = *src.add(j);
        j += 1;
    }
    let mut issued = false;
    while j + 8 <= len {
        _mm512_stream_pd(dst.add(j), _mm512_loadu_pd(src.add(j)));
        issued = true;
        j += 8;
    }
    while j < len {
        *dst.add(j) = *src.add(j);
        j += 1;
    }
    issued
}

/// A rank-k triangle in the driver's `(row, column)` coordinates.
#[derive(Clone, Copy, Debug)]
pub(super) struct TileTri {
    /// Keep elements with `row >= column` (otherwise `row <= column`).
    lower: bool,
    real_diag: bool,
}

impl TileTri {
    /// The plan's triangle as the driver sees it: an oriented-transposed call
    /// computes `D^T`, so its rows are the problem's columns and the triangle
    /// flips.
    pub(super) fn of(plan: &crate::plan::PackedPlan, swap: bool) -> Option<Self> {
        plan.tri.map(|Tri { lower, real_diag }| Self {
            lower: lower != swap,
            real_diag,
        })
    }

    /// Whether the rows `[r0, r1)` and columns `[c0, c1)` (absolute, half-open,
    /// nonempty) contain any element of the triangle.
    #[inline]
    fn touches(self, r0: usize, r1: usize, c0: usize, c1: usize) -> bool {
        if self.lower {
            r1 > c0 // the last row reaches the first column
        } else {
            c1 > r0
        }
    }

    /// Whether the block holds an element of the diagonal (`row == column`).
    #[inline]
    fn on_diagonal(self, r0: usize, r1: usize, c0: usize, c1: usize) -> bool {
        r0 < c1 && c0 < r1
    }

    /// Whether every element of the block is in the triangle.
    #[inline]
    fn covers(self, r0: usize, r1: usize, c0: usize, c1: usize) -> bool {
        if self.lower {
            r0 + 1 >= c1 // the first row is at or past the last column
        } else {
            c0 + 1 >= r1 // the first column is at or past the last row
        }
    }
}

/// Whether a block of `ic_len` rows from absolute row `ic` against the
/// absolute columns `[c0, c1)` holds any element of the rank-k triangle; a
/// block that holds none needs neither packing nor micro-tiles.
#[inline]
pub(super) fn block_live<T: Element>(
    cx: &Ctx<'_, T>,
    ic: usize,
    ic_len: usize,
    c0: usize,
    c1: usize,
) -> bool {
    match cx.tri {
        None => true,
        Some(t) => c0 >= c1 || t.touches(ic, ic + ic_len, c0, c1),
    }
}

// Common write-back call for the first-K and accumulation paths. Numerical
// loops stay in the kernel layer; foreign types retain the legacy entry.
unsafe fn emit_tile<T: Element>(
    cx: &Ctx<'_, T>,
    ab: *const T::Real,
    mrem: usize,
    nrem: usize,
    beta: T,
    c: *const T,
    cr: &[i64],
    cc: &[i64],
    crs: i64,
    conj_c: bool,
    d: *mut T,
    dr: &[i64],
    dc: &[i64],
    drs: i64,
    conj_d: bool,
) {
    // SAFETY: run_strip supplies the same checked live tile/scatters and
    // initialized accumulator that the former writeback calls used.
    unsafe {
        (cx.emitter)(
            ab, cx.mr, cx.nr, mrem, nrem, cx.alpha, beta, c, cr, cc, crs, conj_c, d, dr, dc, drs,
            conj_d,
        )
    }
}

/// Everything the micro-tile loops need that is fixed for one
/// `(batch, NC panel, KC slab)` epoch: the batch-offset operand bases, the K
/// slab, the NC block and where the packed `B` sliver for a column lives.
/// Shared by the static and the dynamic scheduler so there is one copy of the
/// arithmetic and of the direct-path branches.
#[derive(Clone, Copy)]
pub(super) struct Epoch<T: Element> {
    pub(super) ah: *mut T,
    pub(super) bh: *mut T,
    pub(super) ch: *const T,
    pub(super) dh: *mut T,
    pub(super) pc_len: usize,
    pub(super) first_k_block: bool,
    pub(super) jc: usize,
    pub(super) jc_len: usize,
    pub(super) b_sliver: usize,
    /// Packed `B` for sliver `q0` of this NC block (the first of the group).
    pub(super) bp: *mut T::Real,
    pub(super) q0: usize,
    /// The block's scatter entries, gathered by this worker for this epoch: the
    /// columns `jc .. jc + jc_len` of `B`/`C`/`D` and the K slab `pc .. pc + pc_len`
    /// of `A` and `B`, each indexed from the window's own start.
    pub(super) win: EpochWindows,
}

/// Where an epoch's gathered scatter entries live: windows of the worker's
/// scratch ([`Windows`]) filled by [`Windows::fill_epoch`].
#[derive(Clone, Copy)]
pub(super) struct EpochWindows {
    bn: *const i64,
    cn: *const i64,
    dn: *const i64,
    ak: *const i64,
    bk: *const i64,
}

impl<T: Element> Epoch<T> {
    /// `B`'s column offsets of absolute columns `[c0, c1)` of the NC block.
    ///
    /// # Safety
    /// `jc <= c0 <= c1 <= jc + jc_len`, and the epoch's windows are live.
    unsafe fn bn_cols(&self, c0: usize, c1: usize) -> &[i64] {
        core::slice::from_raw_parts(self.win.bn.add(c0 - self.jc), c1 - c0)
    }
    /// `C`'s column offsets of absolute columns `[c0, c1)`; as [`Self::bn_cols`].
    unsafe fn cn_cols(&self, c0: usize, c1: usize) -> &[i64] {
        core::slice::from_raw_parts(self.win.cn.add(c0 - self.jc), c1 - c0)
    }
    /// `D`'s column offsets of absolute columns `[c0, c1)`; as [`Self::bn_cols`].
    unsafe fn dn_cols(&self, c0: usize, c1: usize) -> &[i64] {
        core::slice::from_raw_parts(self.win.dn.add(c0 - self.jc), c1 - c0)
    }
    /// `A`'s offsets along the epoch's K slab.
    unsafe fn ak_slab(&self) -> &[i64] {
        core::slice::from_raw_parts(self.win.ak, self.pc_len)
    }
    /// `B`'s offsets along the epoch's K slab.
    unsafe fn bk_slab(&self) -> &[i64] {
        core::slice::from_raw_parts(self.win.bk, self.pc_len)
    }
}

/// One worker's scratch for the scatter entries it is using right now: the
/// plan keeps scatters as `ScatterMap`s (`O(rank)`), and a worker gathers the
/// window a cache block needs -- `MC` rows, an `NC` panel of columns, a `KC`
/// slab -- into this, so the memory is `O(MC + NC + KC)` per worker instead of
/// `O(elements)` per plan.
#[derive(Clone, Copy)]
pub(crate) struct Windows {
    base: *mut i64,
    mc: usize,
    nc: usize,
    kc: usize,
}

impl Windows {
    /// Entries of scratch a call with these cache blocks needs: three row
    /// windows (`A`, `C`, `D`), three column windows and two K windows.
    pub(crate) const fn elems(mc: usize, nc: usize, kc: usize) -> usize {
        3 * mc + 3 * nc + 2 * kc
    }

    /// Windows over `base`, which must hold [`Windows::elems`] entries.
    pub(crate) fn new(base: *mut i64, mc: usize, nc: usize, kc: usize) -> Windows {
        Windows { base, mc, nc, kc }
    }

    unsafe fn slot(self, which: usize) -> *mut i64 {
        let (mc, nc, kc) = (self.mc, self.nc, self.kc);
        let off = match which {
            0 => 0,                    // a_m
            1 => mc,                   // c_m
            2 => 2 * mc,               // d_m
            3 => 3 * mc,               // b_n
            4 => 3 * mc + nc,          // c_n
            5 => 3 * mc + 2 * nc,      // d_n
            6 => 3 * mc + 3 * nc,      // a_k
            _ => 3 * mc + 3 * nc + kc, // b_k
        };
        self.base.add(off)
    }

    /// Gather rows `[ic, ic + len)` of `A`, `C` and `D`.
    ///
    /// # Safety
    /// `len <= mc`, `ic + len` within the role, and the returned slices are the
    /// worker's alone until the next call.
    pub(super) unsafe fn fill_rows<'w, T: Element>(
        self,
        cx: &Ctx<'_, T>,
        ic: usize,
        len: usize,
    ) -> (&'w [i64], &'w [i64], &'w [i64]) {
        debug_assert!(len <= self.mc);
        let win = |which: usize| core::slice::from_raw_parts_mut(self.slot(which), len);
        let (a, c, d) = (win(0), win(1), win(2));
        cx.am.fill(ic, a);
        cx.cm.fill(ic, c);
        cx.dm.fill(ic, d);
        (a, c, d)
    }

    /// Gather the columns `[jc, jc + jc_len)` of `B`, `C` and `D`.
    ///
    /// # Safety
    /// `jc_len <= nc`; the columns lie within the role.
    pub(super) unsafe fn fill_cols<T: Element>(self, cx: &Ctx<'_, T>, jc: usize, jc_len: usize) {
        debug_assert!(jc_len <= self.nc);
        let win = |which: usize| core::slice::from_raw_parts_mut(self.slot(which), jc_len);
        cx.bn.fill(jc, win(3));
        cx.cn.fill(jc, win(4));
        cx.dn.fill(jc, win(5));
    }

    /// Gather the K slab `[pc, pc + pc_len)` of `A` and `B`, and describe the
    /// epoch's windows (the column windows must already be filled).
    ///
    /// # Safety
    /// `pc_len <= kc`; the slab lies within `K`.
    pub(super) unsafe fn fill_slab<T: Element>(
        self,
        cx: &Ctx<'_, T>,
        pc: usize,
        pc_len: usize,
    ) -> EpochWindows {
        debug_assert!(pc_len <= self.kc);
        let win = |which: usize| core::slice::from_raw_parts_mut(self.slot(which), pc_len);
        cx.ak.fill(pc, win(6));
        cx.bk.fill(pc, win(7));
        EpochWindows {
            bn: self.slot(3),
            cn: self.slot(4),
            dn: self.slot(5),
            ak: self.slot(6),
            bk: self.slot(7),
        }
    }
}

/// Rows a blocked outer traversal holds in one block: the driver's eligibility shrinks
/// the block to `BLOCK_MC_BUDGET`, and `run_block` keeps its local metadata on the
/// stack because a steady-state execute must not allocate.
const BLOCK_ROWS_MAX: usize = super::BLOCK_MC_BUDGET;

/// One worker's private buffers.
#[derive(Clone, Copy)]
pub(super) struct Bufs<R> {
    /// The worker's scatter windows.
    pub(super) win: Windows,
    pub(super) ap: *mut R,
    pub(super) tile: *mut R,
    pub(super) scratch: *mut R,
    /// When not null, finished tiles are **collected** into this tile grid instead of
    /// being emitted: slot `(ir / mr) * ntiles + (jr / nr)`, each
    /// `tile_planes(fam.tile) * mr * nr` values. The blocked path emits them later,
    /// after permuting whole rows into the output's order - which is why it needs the
    /// tiles to survive past the micro-tile that produced them.
    pub(super) grid: *mut R,
    /// The permute destination, one whole grid as well; `grid` holds the block's tiles
    /// in its own row order and `grid2` the same rows in the output's.
    pub(super) grid2: *mut R,
    /// Column tiles per row tile in `grid`.
    pub(super) ntiles: usize,
}

/// Pack `B` slivers `[w0, w1)` of the epoch's NC block into the shared panel.
///
/// # Safety
/// As [`run_strip`]; `w0..w1` are slivers of the block owned by the caller
/// alone, and the panel slice has room for them.
pub(super) unsafe fn pack_b_slivers<T>(cx: &Ctx<'_, T>, ep: &Epoch<T>, w0: usize, w1: usize)
where
    T: Element,
{
    let (nr, conj_b) = (cx.nr, cx.conj_b);
    let b_n_bs = cx.runs.slice(cx.scatter, cx.runs.b);
    let b_sliver = ep.b_sliver;
    let c0 = ep.jc + w0 * nr;
    let c1 = (ep.jc + w1 * nr).min(ep.jc + ep.jc_len);
    let out = ep.bp.add((w0 - ep.q0) * b_sliver);
    let (_, pack_b) = cx.packers;
    // SAFETY: the validated scatters and capacity of this epoch.
    unsafe {
        pack_b(
            ep.bh,
            ep.bn_cols(c0, c1),
            &b_n_bs[c0 / nr..c1.div_ceil(nr)],
            ep.bk_slab(),
            nr,
            conj_b,
            out,
        )
    }
}

/// Pack rows `[ic, ic + ic_len)` of the epoch's K slab into `ap`.
///
/// # Safety
/// As [`run_strip`]; `ap` is the caller's private panel with room for `ic_len`
/// rows of the slab.
pub(super) unsafe fn pack_a_rows<T>(
    cx: &Ctx<'_, T>,
    ep: &Epoch<T>,
    a_m: &[i64],
    a_m_bs: &[i64],
    live: usize,
    ap: *mut T::Real,
) where
    T: Element,
{
    let (mr, conj_a) = (cx.mr, cx.conj_a);
    let (pack_a, _) = cx.packers;
    debug_assert_eq!(a_m.len(), live, "one row scatter entry per live row");
    #[cfg(feature = "phase-timing")]
    let _phase = crate::phase::scope(0);
    // SAFETY: the validated scatters and capacity of this epoch. `a_m` covers the
    // rows this call packs - the epoch's own interval today, a gathered block-local
    // list on the blocked path - and `a_m_bs` is its block-scatter twin.
    unsafe { pack_a(ep.ah, a_m, a_m_bs, ep.ak_slab(), mr, conj_a, ap) }
}

/// Loops 2 and 1: every micro-tile of the packed `A` rows `[ic, ic + ic_len)`
/// against the columns `[jr_lo, jr_hi)` of the epoch's NC block, with the
/// write-back. The one copy of the tile arithmetic, the direct-C/direct-B
/// branches and the first-slab/accumulate rule.
///
/// # Safety
/// As [`run_strip`]; `bufs.ap` holds the packed rows, the packed `B` panel (or
/// the in-place operand) covers the columns, and the caller owns the output
/// tiles of the covered block.
#[inline(always)]
#[allow(clippy::too_many_arguments)] // INVARIANT: the block's row views and its geometry.
pub(super) unsafe fn compute_block<T>(
    cx: &Ctx<'_, T>,
    ep: &Epoch<T>,
    bufs: Bufs<T::Real>,
    cm_rows: &[i64],
    dm_rows: &[i64],
    c_m_bs: &[i64],
    d_m_bs: &[i64],
    live: usize,
    row0: usize,
    jr_lo: usize,
    jr_hi: usize,
) where
    T: Element,
{
    debug_assert_eq!(cm_rows.len(), live, "one C row per live row");
    debug_assert_eq!(dm_rows.len(), live, "one D row per live row");
    let Ctx {
        plan,
        fam,
        mr,
        nr,
        alpha,
        beta,
        direct_b,
        ..
    } = *cx;
    let Epoch {
        bh,
        ch,
        dh,
        pc_len,
        first_k_block,
        jc,
        jc_len,
        b_sliver,
        bp: bp_ptr,
        q0,
        ..
    } = *ep;
    let (ap_ptr, scratch_ptr) = (bufs.ap, bufs.scratch);
    let collect = !bufs.grid.is_null();
    let tile_len = tcontract_kernel::tile_planes(fam.tile_fmt) * mr * nr;
    let runs = cx.runs;
    let scatter = cx.scatter;
    let b_n_bs = runs.slice(scatter, runs.b);
    let d_n_bs = runs.slice(scatter, runs.dn);
    let one = T::one();
    let a_sliver = fam.a_per_k * pc_len;

    // L1-staged multi-column non-temporal write-back: when the whole `m x nr`
    // column slab is contiguous in `D` and an exact multiple of 64 bytes, emit
    // all `ir` tiles into a tiny L1 stack slab via `cx.emitter` and stream the
    // full slab once to `D` with `_mm512_stream_pd`, eliminating RFO traffic
    // without touching any micro-kernel or `TileFormat` logic.
    let use_nt_slab = cx.nt_slab_eligible && live == cx.m && row0 == 0 && !collect && first_k_block;
    let mut slab = MaybeUninit::<[T; NT_SLAB_MAX_ELEMS]>::uninit();
    let mut slab_r = [0i64; NT_SLAB_MAX_M];
    let mut slab_c = [0i64; NT_SLAB_MAX_NR];
    if use_nt_slab {
        for i in 0..live {
            slab_r[i] = i as i64;
        }
        for c in 0..nr {
            slab_c[c] = (c * live) as i64;
        }
    }
    let mut did_nt = false;

    let mut jr = jr_lo;
    while jr < jr_hi {
        let nrem = nr.min(jc_len - jr);
        let j0 = jc + jr;
        let slab_for_jr =
            use_nt_slab && nrem == nr && *d_n_bs.get_unchecked(j0 / nr) == live as i64;
        // Only the packed path offsets the panel: a direct-B call has none, and
        // `add` requires a zero offset on a dangling pointer. The direct-B arms
        // below read `b_base` instead, so the value is never used as a panel.
        let bpan = if direct_b {
            bp_ptr
        } else {
            bp_ptr.add((jr / nr - q0) * b_sliver)
        };
        // B's k steps are one apart and its columns one constant
        // stride apart, both checked by `pack_b_needed`; otherwise
        // the tile reads the packed panel (k stride `NR`, columns
        // adjacent).
        let (b_base, b_rs, b_cs) = if direct_b {
            // The base carries this k block's and this column
            // block's offsets, so the kernel's own k stride is one.
            (
                bh.offset((ep.bn_cols(j0, j0 + 1)[0] + ep.bk_slab()[0]) as isize) as *const T::Real,
                1,
                b_n_bs[j0 / nr] as isize,
            )
        } else {
            (bpan as *const T::Real, nr as isize, 1)
        };

        // ---- loop 1: MR -----------------------------------
        // A rank-k call walks only the micro-tiles the triangle touches: the
        // ones wholly outside it are never visited, so their multiply-adds are
        // never done (not computed and discarded). The row tiles are whole
        // `MR` panels from `row0`, which is a multiple of `MR`.
        let (mut ir, ir_end) = match cx.tri {
            None => (0, live),
            Some(t) => {
                let (c0, c1) = (j0, j0 + nrem);
                // Lower: tile row `r` reaches column `c0` once `row0 + ir + mrem > c0`,
                // so the first live tile starts at the one holding row `c0`.
                // Upper: the last live tile holds row `c1 - 1`.
                if t.lower {
                    ((c0.saturating_sub(row0) / mr) * mr, live)
                } else {
                    (0, (c1.saturating_sub(row0).div_ceil(mr) * mr).min(live))
                }
            }
        };
        while ir < ir_end {
            let mrem = mr.min(live - ir);
            let apan = ap_ptr.add((ir / mr) * a_sliver);
            // Collecting: this micro-tile's home is its slot in the block's grid.
            let tile_ptr = if collect {
                bufs.grid
                    .add(((ir / mr) * bufs.ntiles + jr / nr) * tile_len)
            } else {
                bufs.tile
            };
            let d_rs = *d_m_bs.get_unchecked(ir / mr);
            // A Direct family writes D itself only where D's own
            // strides make that expressible: the guard was decided
            // once for the call, and both scatters must be regular.
            // Collecting: the kernel must write the *tile*, never `D` itself, or the
            // emission below would read a grid slot that no kernel touched.
            // A tile the rank-k diagonal cuts is computed whole into the scratch tile
            // and written through the mask below, so it must never be written in
            // place: that would store the half outside the triangle.
            let mask = match cx.tri {
                // A tile wholly inside the triangle is written plainly, except that a
                // Hermitian one holding a diagonal element stores it real.
                Some(t)
                    if !t.covers(row0 + ir, row0 + ir + mrem, j0, j0 + nrem)
                        || (t.real_diag
                            && t.on_diagonal(row0 + ir, row0 + ir + mrem, j0, j0 + nrem)) =>
                {
                    Some(TileMask {
                        lower: t.lower,
                        diag: (row0 + ir) as isize - j0 as isize,
                        real_diag: t.real_diag,
                    })
                }
                _ => None,
            };
            let direct_tile = !collect
                && !slab_for_jr
                && mask.is_none()
                && matches!(fam.kernel, UkrFn::Direct(_))
                && cx.call.direct_c_allowed
                && d_rs != IRREGULAR
                && *d_n_bs.get_unchecked(j0 / nr) != IRREGULAR;

            #[cfg(feature = "phase-timing")]
            let _phase = crate::phase::scope(2);
            match fam.kernel {
                UkrFn::Tile(_) => {
                    // A partial micro-tile - the last row block or the last
                    // column block of a panel - runs the family's live-extent
                    // entry when it has one, so it does not pay for a whole
                    // register block: same packed panels, same declared tile,
                    // dead slots zeroed by the kernel. The entry is `None` for
                    // the induced 1m/4m wrappers, the native 1m/3m methods and
                    // the interleaved complex kernel, which keep the full-tile
                    // call below; a Direct family is a different arm entirely.
                    match fam.edge {
                        Some(edge) if mrem < mr || nrem < nr => {
                            // SAFETY: the packed panels and the declared
                            // `mr x nr` tile are the ones the family contract
                            // covers, and `mrem`/`nrem` are the live extent of
                            // this tile (`1..=mr`, `1..=nr`).
                            unsafe { edge(pc_len, apan, bpan, tile_ptr, mrem, nrem) }
                        }
                        _ => {
                            // SAFETY: full packed panels and tile per
                            // family contract; an induced family
                            // scales the inner kernel's k itself.
                            unsafe {
                                tcontract_kernel::induced::tile_call(
                                    &fam,
                                    pc_len,
                                    apan,
                                    bpan,
                                    tile_ptr,
                                    scratch_ptr,
                                )
                            }
                        }
                    }
                }
                UkrFn::Direct(func) => {
                    // A direct tile overlaps the accumulator it
                    // scales; a fallback tile is overwritten
                    // (`alpha_d = 0`), and the write-back below
                    // then applies alpha/beta exactly as the
                    // scratch path does.
                    let (d_base, rs_d, cs_d, alpha_d, beta_ab) = if direct_tile {
                        (
                            dh.offset((dm_rows[ir] + ep.dn_cols(j0, j0 + 1)[0]) as isize)
                                as *mut T::Real,
                            d_rs as isize,
                            *d_n_bs.get_unchecked(j0 / nr) as isize,
                            if first_k_block {
                                if beta == T::zero() {
                                    T::Real::ZERO
                                } else {
                                    beta.re()
                                }
                            } else {
                                T::Real::ONE
                            },
                            alpha.re(),
                        )
                    } else {
                        (tile_ptr, 1, mr as isize, T::Real::ZERO, T::Real::ONE)
                    };
                    let aux = UkrAux {
                        a_next: if ir + mr < live {
                            apan.add(a_sliver)
                        } else {
                            apan
                        },
                        // In-place B has no panel to point past.
                        b_next: match (direct_b, jr + nr < jc_len) {
                            (true, _) => b_base,
                            (false, true) => bpan.add(b_sliver),
                            (false, false) => bpan,
                        },
                        inner: None,
                        opaque: fam.opaque,
                    };
                    // SAFETY: A is the packed panel with unit row
                    // stride; B and D follow the strides derived
                    // above, and `d_out` is the live tile extent.
                    unsafe {
                        (func)(
                            mrem,
                            nrem,
                            pc_len,
                            d_base,
                            rs_d,
                            cs_d,
                            apan as *const T::Real,
                            fam.a_per_k as isize,
                            b_base,
                            b_rs,
                            b_cs,
                            alpha_d,
                            beta_ab,
                            &aux,
                        )
                    };
                }
            }

            if direct_tile {
                ir += mr;
                continue;
            }
            #[cfg(feature = "phase-timing")]
            let _phase = crate::phase::scope(3);
            // A collected tile is emitted by the blocked path, once, after its rows
            // have been permuted into the output's order.
            if collect {
                ir += mr;
                continue;
            }
            if let Some(mask) = mask {
                // The diagonal tile: the same arithmetic per kept element as
                // `emit_tile`, restricted to the triangle (first slab reads `C`,
                // later slabs accumulate into `D`).
                let (src, src_r, src_c, src_beta, src_conj) = if first_k_block {
                    (
                        ch,
                        &cm_rows[ir..ir + mrem],
                        ep.cn_cols(j0, j0 + nrem),
                        beta,
                        plan.conj_c,
                    )
                } else {
                    (
                        dh as *const T,
                        &dm_rows[ir..ir + mrem],
                        ep.dn_cols(j0, j0 + nrem),
                        one,
                        plan.conj_d,
                    )
                };
                // SAFETY: the same live tile and scatters `emit_tile` is given;
                // the mask only removes elements.
                unsafe {
                    writeback_masked::<T>(
                        tile_ptr,
                        fam.tile_fmt,
                        mr,
                        nr,
                        mrem,
                        nrem,
                        alpha,
                        src_beta,
                        src,
                        src_r,
                        src_c,
                        src_conj,
                        dh,
                        &dm_rows[ir..ir + mrem],
                        ep.dn_cols(j0, j0 + nrem),
                        plan.conj_d,
                        mask,
                    )
                };
            } else if slab_for_jr {
                // Stage this `mrem x nrem` tile into the contiguous `live x nr`
                // L1 stack slab using the exact `cx.emitter` (`beta == 0`,
                // unit row stride), then stream the entire slab once after all
                // `ir` panels finish.
                let slab_ptr = slab.as_mut_ptr() as *mut T;
                emit_tile::<T>(
                    cx,
                    tile_ptr,
                    mrem,
                    nrem,
                    T::zero(),
                    slab_ptr as *const T,
                    &slab_r[ir..ir + mrem],
                    &slab_c[..nrem],
                    1,
                    false,
                    slab_ptr,
                    &slab_r[ir..ir + mrem],
                    &slab_c[..nrem],
                    1,
                    plan.conj_d,
                );
            } else if first_k_block {
                let c_rs = c_m_bs.get(ir / mr).copied().unwrap_or(IRREGULAR);
                emit_tile::<T>(
                    cx,
                    tile_ptr,
                    mrem,
                    nrem,
                    beta,
                    ch,
                    &cm_rows[ir..ir + mrem],
                    ep.cn_cols(j0, j0 + nrem),
                    c_rs,
                    plan.conj_c,
                    dh,
                    &dm_rows[ir..ir + mrem],
                    ep.dn_cols(j0, j0 + nrem),
                    d_rs,
                    plan.conj_d,
                );
            } else {
                // Accumulate: C := D, beta := 1, and conjugate
                // the readback exactly when op_D conjugates.
                emit_tile::<T>(
                    cx,
                    tile_ptr,
                    mrem,
                    nrem,
                    one,
                    dh as *const T,
                    &dm_rows[ir..ir + mrem],
                    ep.dn_cols(j0, j0 + nrem),
                    d_rs,
                    plan.conj_d,
                    dh,
                    &dm_rows[ir..ir + mrem],
                    ep.dn_cols(j0, j0 + nrem),
                    d_rs,
                    plan.conj_d,
                );
            }
            ir += mr;
        }
        if slab_for_jr {
            // SAFETY: every `(ir..ir+mrem, 0..nr)` element in `0..live*nr` was
            // initialized by `emit_tile` above, and `dm_rows` (unit stride `live`)
            // plus `d_n_bs[j0 / nr] == live` guarantee `live * nr` contiguous
            // destination elements starting at `dst`.
            let dst = dh.offset((dm_rows[0] + ep.dn_cols(j0, j0 + 1)[0]) as isize);
            did_nt |= stream_copy_nt::<T>(slab.as_ptr() as *const T, dst, live * nrem);
        }
        jr += nr;
    }
    #[cfg(target_arch = "x86_64")]
    if did_nt {
        // INVARIANT: every non-temporal store issued in this block is ordered
        // globally before returning or joining any thread synchronization.
        core::arch::x86_64::_mm_sfence();
    }
    let _ = did_nt;
}

/// One axis-aware block of the blocked outer traversal.
///
/// Gathers the block's rows into local scatters, packs the operand in the block's own
/// row order (the order that keeps its reads contiguous), computes its micro-tiles
/// into the tile grid, permutes whole rows into the output's order, and emits from
/// there - so the stores to `D` stay consecutive even though the block's rows are not.
///
/// # Safety
///
/// As [`run_strip`], plus: `bufs.grid` and `bufs.grid2` each cover a whole block's
/// tile grid (one slot per row tile and column tile), `grid` describes the block's global
/// row indices of this epoch's scatters, and the contraction fits one K slab and one
/// NC panel - which is what makes the single emission below correct.
pub(super) unsafe fn run_block<T>(
    cx: &Ctx<'_, T>,
    ep: &Epoch<T>,
    bufs: Bufs<T::Real>,
    grid: &super::block::Grid,
    jr_lo: usize,
    jr_hi: usize,
) where
    T: Element,
{
    let (mr, nr, cm, dm, beta) = (cx.mr, cx.nr, cx.cm, cx.dm, cx.beta);
    let live = grid.live(BLOCK_ROWS_MAX);
    // Everything below is bounded by the block's row budget, so the local metadata is
    // on the stack: a steady-state execute must not allocate
    // (`tests/packed_workspace_alloc`), and the per-block `Vec`s this used to build
    // cost more than the blocked path saved (about 9 ms of a 23 ms call).
    assert!(
        live <= BLOCK_ROWS_MAX,
        "blocked path: {live} rows exceed the {BLOCK_ROWS_MAX}-row scratch"
    );
    let mtiles = live.div_ceil(mr).max(1);
    assert!(
        mtiles * mr <= BLOCK_ROWS_MAX,
        "blocked path: the row map does not fit the scratch"
    );
    let ntiles = bufs.ntiles;
    // The traversal's own per-block work, measured once per call rather than per block:
    // per-block `Instant::now()` calls are expensive enough on this host to swamp what
    // they are measuring.
    let mut a_m_buf = [0i64; BLOCK_ROWS_MAX];
    let mut dm_buf = [0i64; BLOCK_ROWS_MAX];
    let mut cm_buf = [0i64; BLOCK_ROWS_MAX];
    let mut a_bs_buf = [0i64; BLOCK_ROWS_MAX];
    let mut d_bs_buf = [0i64; BLOCK_ROWS_MAX];
    let mut c_bs_buf = [0i64; BLOCK_ROWS_MAX];
    let mut order_buf = [0u32; BLOCK_ROWS_MAX];
    let mut dm_out_buf = [0i64; BLOCK_ROWS_MAX];
    let mut cm_out_buf = [0i64; BLOCK_ROWS_MAX];
    let mut d_bs_out_buf = [0i64; BLOCK_ROWS_MAX];
    let mut c_bs_out_buf = [0i64; BLOCK_ROWS_MAX];
    // The block's own row order: the operand's runs together, the output's not.
    let (a_m, dm_rows) = (&mut a_m_buf[..live], &mut dm_buf[..live]);
    let (outer, inner) = (
        (grid.span_place, grid.span_len),
        (grid.line_place, grid.line_len),
    );
    cx.am.fill_grid(grid.base, outer, inner, a_m);
    dm.fill_grid(grid.base, outer, inner, dm_rows);
    let has_c = !cm.is_empty();
    let cm_rows = &mut cm_buf[..if has_c { live } else { 0 }];
    if has_c {
        cm.fill_grid(grid.base, outer, inner, cm_rows);
    }
    let n = tcontract_kernel::scatter::build_block_scatter_into(a_m, mr, &mut a_bs_buf);
    let a_m_bs = &a_bs_buf[..n];
    let n = tcontract_kernel::scatter::build_block_scatter_into(dm_rows, mr, &mut d_bs_buf);
    let d_m_bs = &d_bs_buf[..n];
    let n = if has_c {
        tcontract_kernel::scatter::build_block_scatter_into(cm_rows, mr, &mut c_bs_buf)
    } else {
        0
    };
    let c_m_bs = &c_bs_buf[..n];
    pack_a_rows::<T>(cx, ep, a_m, a_m_bs, live, bufs.ap);
    // INVARIANT: the blocked path never runs a rank-k call (`call_shape`), so the
    // block's row origin, which only a triangle reads, is unused here.
    compute_block::<T>(
        cx, ep, bufs, cm_rows, dm_rows, c_m_bs, d_m_bs, live, 0, jr_lo, jr_hi,
    );

    // Whole rows into the output's order, then emit from the permuted grid. The permutation
    // covers `mtiles * mr` rows because the grid holds a whole number of tiles; the lanes
    // past `live` are never emitted (`mrem` clips them) and only need the map to be in
    // bounds.
    let order = &mut order_buf[..mtiles * mr];
    super::block::output_order_into(&dm_rows[..live], &mut order[..live]);
    order[live..].fill(0);
    let planes = tcontract_kernel::tile_planes(cx.fam.tile_fmt);
    let tile_len = planes * mr * nr;
    // SAFETY: the caller sized both grids for a whole block; `order` is a permutation of
    // the block's rows.
    unsafe {
        tcontract_kernel::pack::permute::permute_grid_rows(
            bufs.grid,
            bufs.grid2,
            mr,
            nr,
            cx.fam.tile_fmt,
            mtiles,
            ntiles,
            order,
        )
    };
    let dm_out = &mut dm_out_buf[..live];
    for (o, &r) in dm_out.iter_mut().zip(&order[..live]) {
        *o = dm_rows[r as usize];
    }
    let n = tcontract_kernel::scatter::build_block_scatter_into(dm_out, mr, &mut d_bs_out_buf);
    let d_m_bs_out = &d_bs_out_buf[..n];
    let cm_out = &mut cm_out_buf[..if has_c { live } else { 0 }];
    if has_c {
        for (o, &r) in cm_out.iter_mut().zip(&order[..live]) {
            *o = cm_rows[r as usize];
        }
    }
    let n = if has_c {
        tcontract_kernel::scatter::build_block_scatter_into(cm_out, mr, &mut c_bs_out_buf)
    } else {
        0
    };
    let c_m_bs_out = &c_bs_out_buf[..n];
    let Epoch {
        ch, dh, jc, jc_len, ..
    } = *ep;
    // The blocked path's write-back: the stores are `emit_tile`'s, and there is no scope on
    // the unblocked path's call site that would cover them.
    #[cfg(feature = "phase-timing")]
    let _wb = crate::phase::scope(3);
    for t in 0..mtiles {
        let mrem = mr.min(live.saturating_sub(t * mr));
        if mrem == 0 {
            break;
        }
        for jt in 0..ntiles {
            let jr = jr_lo + jt * nr;
            if jr >= jr_hi {
                break;
            }
            let nrem = nr.min(jc_len.saturating_sub(jr));
            if nrem == 0 {
                break;
            }
            let j0 = jc + jr;
            let c_rs = c_m_bs_out.get(t).copied().unwrap_or(IRREGULAR);
            // SAFETY: the permuted grid holds this tile, the scatters are the block's own
            // rows, and `D`'s write-back obligations are `emit_tile`'s.
            unsafe {
                emit_tile::<T>(
                    cx,
                    bufs.grid2.add((t * ntiles + jr / nr) * tile_len),
                    mrem,
                    nrem,
                    beta,
                    ch,
                    &cm_out[t * mr..t * mr + mrem],
                    ep.cn_cols(j0, j0 + nrem),
                    c_rs,
                    cx.plan.conj_c,
                    dh,
                    &dm_out[t * mr..t * mr + mrem],
                    ep.dn_cols(j0, j0 + nrem),
                    d_m_bs_out[t],
                    cx.plan.conj_d,
                )
            };
        }
    }
}

#[cfg(test)]
mod nt_slab_tests {
    use super::*;
    use crate::api::{CSpec, DType, Labels, LayoutSpec, Op, OperandSpec, Problem};
    use crate::{Plan, PlanConfig};
    use strided_view::{StridedView, StridedViewMut};
    use tcontract_exec::{Exec, Pool};

    #[test]
    fn stream_copy_nt_matches_exact_across_alignments() {
        let src_c: Vec<Complex<f64>> = (0..328)
            .map(|i| Complex::new(i as f64 * 0.25 - 10.0, -(i as f64) * 0.125 + 5.0))
            .collect();
        for off in 0..4usize {
            let mut dst = vec![Complex::new(-1.0, -1.0); 328];
            let len = 324;
            unsafe {
                let did = stream_copy_nt(src_c.as_ptr().add(off), dst.as_mut_ptr().add(off), len);
                #[cfg(target_arch = "x86_64")]
                if did {
                    core::arch::x86_64::_mm_sfence();
                }
                let _ = did;
            }
            assert_eq!(&dst[off..off + len], &src_c[off..off + len]);
        }
        let src_f: Vec<f64> = (0..332).map(|i| i as f64 * 0.5 - 20.0).collect();
        for off in 0..8usize {
            let mut dst = vec![-1.0f64; 332];
            let len = 324;
            unsafe {
                let did = stream_copy_nt(src_f.as_ptr().add(off), dst.as_mut_ptr().add(off), len);
                #[cfg(target_arch = "x86_64")]
                if did {
                    core::arch::x86_64::_mm_sfence();
                }
                let _ = did;
            }
            assert_eq!(&dst[off..off + len], &src_f[off..off + len]);
        }
    }

    #[test]
    fn nt_slab_large_shallow_k_c64_bitwise_matches_packed_1t_and_4t() {
        // Mirrors `t2.occupied`: after orientation swap, M' = 54, N' = 40002 (divisible by NR=6),
        // K = 4 -> output = 54 * 40002 * 16 B = 34.56 MiB >= 32 MiB, exercising the live NT slab path!
        let (m, n, k) = (54usize, 40002usize, 4usize);
        let dims_a = [m, k];
        let strides_a = [1isize, m as isize];
        let dims_b = [k, n];
        let strides_b = [1isize, k as isize];
        let dims_d = [m, n];
        let strides_d = [1isize, m as isize];

        let a: Vec<Complex<f64>> = (0..m * k)
            .map(|i| {
                Complex::new(
                    ((i * 7 + 1) % 19) as f64 * 0.1 - 0.9,
                    ((i * 5 + 3) % 17) as f64 * 0.1 - 0.8,
                )
            })
            .collect();
        let b: Vec<Complex<f64>> = (0..k * n)
            .map(|i| {
                Complex::new(
                    ((i * 11 + 2) % 23) as f64 * 0.1 - 1.0,
                    ((i * 3 + 7) % 13) as f64 * 0.1 - 0.6,
                )
            })
            .collect();

        let prob = Problem::from_labels(
            DType::C64,
            OperandSpec::new(LayoutSpec::new(&dims_a, &strides_a, 0).unwrap())
                .with_op(Op::Conjugate),
            OperandSpec::new(LayoutSpec::new(&dims_b, &strides_b, 0).unwrap())
                .with_op(Op::Identity),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&dims_d, &strides_d, 0).unwrap())
                .with_op(Op::Conjugate),
            &Labels::new(&[0, 2], &[2, 1], &[0, 1]),
        )
        .unwrap();

        let p_ref = Plan::<Complex<f64>>::new(&prob, &PlanConfig::packed()).unwrap();
        let p_cand = Plan::<Complex<f64>>::new(&prob, &PlanConfig::default()).unwrap();
        let av = StridedView::new(&a, &dims_a, &strides_a, 0).unwrap();
        let bv = StridedView::new(&b, &dims_b, &strides_b, 0).unwrap();
        let alpha = Complex::new(-1.1, 0.35);

        let mut d_ref = vec![Complex::new(0.0, 0.0); m * n];
        let mut d_1t = vec![Complex::new(0.0, 0.0); m * n];
        let mut d_4t = vec![Complex::new(0.0, 0.0); m * n];

        p_ref
            .execute_into(
                &mut Exec::serial(),
                alpha,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_ref, &dims_d, &strides_d, 0).unwrap(),
            )
            .unwrap();
        p_cand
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
        p_cand
            .execute_into(
                &mut exec,
                alpha,
                &av,
                &bv,
                &mut StridedViewMut::new(&mut d_4t, &dims_d, &strides_d, 0).unwrap(),
            )
            .unwrap();

        assert_eq!(
            d_1t, d_ref,
            "NT slab 1T must be bitwise identical to packed ref"
        );
        assert_eq!(
            d_4t, d_ref,
            "NT slab 4T must be bitwise identical to packed ref"
        );
    }
}
