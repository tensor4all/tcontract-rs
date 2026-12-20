//! Planning-time family resolution for the packed driver.
//!
//! A plan resolves its kernel family, blocking and partition once, when it is
//! built; execution never selects again. No workspace or executor lives here.

use tcontract_kernel::blocking::BlockModel;
use tcontract_kernel::{
    Blocking, Families, KernelChoice, KernelHandle, Method, Real, ResolvedGemm, SelectError, Tuning,
};
#[cfg(feature = "xprec")]
use tcontract_kernel::{CpuFeatures, KernelFamily};

use crate::plan::{PackedPlan, PlanConfig, RowBlock};

/// The complex scheme the default menu uses when the config names none.
const DEFAULT_METHOD: Method = Method::Native;

/// The default family menu: the Lukas Devos built-in kernel families of the
/// preferred ISA and the requested complex scheme, default first. Its `(MR, NR)`
/// shapes are what [`PackedPlan::row_block`] chooses among.
///
/// The list is cached per element type and `(ISA, complex method)` inside
/// `tcontract-kernel`: it contains only the immutable built-ins, so registration
/// stays live and a provider is reached by explicit id. This is why the menu
/// cannot change under a running process.
fn default_menu<T: Families>(
    cfg: &PlanConfig,
) -> &'static [&'static tcontract_kernel::KernelFamily<T::Real>] {
    let method = cfg.method.unwrap_or(DEFAULT_METHOD);
    let isa = tcontract_kernel::menu_isa(cfg.isa);
    // Real types ignore the complex method, so one cache entry serves them.
    tcontract_kernel::builtin_menu::<T>(isa, T::IS_COMPLEX.then_some(method))
}

/// The same menu in its compiled order. An explicit row-block request
/// (`base`, `mr=`, `idx=`) names a compiled entry, so it must not see the
/// tuning class's permutation of the menu (issue #156).
fn default_compiled_menu<T: Families>(
    cfg: &PlanConfig,
) -> &'static [&'static tcontract_kernel::KernelFamily<T::Real>] {
    let method = cfg.method.unwrap_or(DEFAULT_METHOD);
    let isa = tcontract_kernel::menu_isa(cfg.isa);
    tcontract_kernel::builtin_compiled_menu::<T>(isa, T::IS_COMPLEX.then_some(method))
}

/// Which menu a row-block request reads: `Auto` picks among the tuning class's
/// ordered menu, while every explicit request addresses the compiled menu by
/// position or `MR`. The class order therefore changes only Auto's default and
/// its tie-break, never what `idx=0`/`base`/`mr=` mean.
fn menu_for_row_block<'a, M>(mode: RowBlock, ordered: &'a [M], compiled: &'a [M]) -> &'a [M] {
    match mode {
        RowBlock::Auto => ordered,
        RowBlock::Base | RowBlock::Pin(_) | RowBlock::Index(_) => compiled,
    }
}

/// Resolve a registered built-in family (the four sealed registry dtypes).
pub(crate) fn resolve_registered<T: Families>(
    p: &PackedPlan,
    cfg: &PlanConfig,
) -> Result<ResolvedGemm<T::Real>, SelectError> {
    let tuning = cfg.tuning();
    let auto = matches!(cfg.kernel, KernelChoice::Auto);
    let chosen;
    let choice = if auto {
        let ordered = default_menu::<T>(cfg);
        let compiled = default_compiled_menu::<T>(cfg);
        let menu = menu_for_row_block(p.row_block_mode, ordered, compiled);
        let shapes: Vec<(usize, usize)> = menu.iter().map(|f| (f.mr, f.nr)).collect();
        let shape = p.row_block(&shapes).map(|i| shapes[i]);
        let family = menu
            .iter()
            .find(|f| shape.is_none_or(|s| (f.mr, f.nr) == s))
            .or_else(|| menu.first())
            .ok_or(SelectError::Incompatible {
                id: "Auto".into(),
                reason: "the default family menu is unavailable for this ISA and complex scheme",
            })?;
        chosen = KernelChoice::Id(family.id.into());
        &chosen
    } else {
        &cfg.kernel
    };
    let mut rg = ResolvedGemm::<T::Real>::resolve::<T>(choice, 1)?.with_tuning(&tuning)?;
    check_family(T::IS_COMPLEX, p, cfg, &rg)?;
    if auto && tuning.block_model == BlockModel::Legacy {
        rg = apply_legacy_blocking(rg, &tuning)?;
    }
    apply_partition(p, cfg, rg)
}

/// Resolve a caller-minted handle from [`Plan::new_with_selector`](crate::Plan::new_with_selector).
pub(crate) fn resolve_handle<T: Families>(
    p: &PackedPlan,
    cfg: &PlanConfig,
    handle: &KernelHandle<T>,
) -> Result<ResolvedGemm<T::Real>, SelectError> {
    let rg = ResolvedGemm::<T::Real>::resolve_handle::<T>(
        handle,
        1,
        Default::default(),
        Default::default(),
    )?
    .with_tuning(&cfg.tuning())?;
    check_family(T::IS_COMPLEX, p, cfg, &rg)?;
    apply_partition(p, cfg, rg)
}

/// The portable double-double descriptor: a `4 x 4` scratch-tile real kernel
/// (`xprec` feature, issue #220). Only portable scalar arithmetic is provided;
/// no SIMD family is registered for `DoubleDouble`.
#[cfg(feature = "xprec")]
static FAMILY_F64X2: KernelFamily<crate::api::DoubleDouble> = KernelFamily {
    id: "ref.f64x2.real.4x4",
    origin: tcontract_kernel::Origin::Portable,
    isa: tcontract_kernel::Isa::Portable,
    required: CpuFeatures::NONE,
    imp: tcontract_kernel::KernelImpl::Reference,
    priority: 0,
    complex: None,
    mr: 4,
    nr: 4,
    a_per_k: 4,
    b_per_k: 4,
    tile_bound: 16,
    c_pref: tcontract_kernel::CPref::Any,
    ukr: tcontract_kernel::UkrFn::Tile(
        tcontract_kernel::portable::real_tile::<crate::api::DoubleDouble, 4, 4>,
    ),
    edge: None,
    b_access: tcontract_kernel::BAccess::Packed,
    c_update: tcontract_kernel::CUpdate::ScratchTile,
    blocks: tcontract_kernel::Blocksizes {
        mc: (64, 64),
        kc: (256, 256),
        nc: (1024, 1024),
    },
    caps: tcontract_kernel::Caps {
        scatter_pack: true,
        conj_a: true,
        conj_b: true,
    },
    opaque: core::ptr::null(),
    inner: None,
    allow_auto: true,
};

/// Resolve the portable packed route for `DoubleDouble`: `Auto` or the exact
/// `ref.f64x2.real.4x4` id, never another dtype's family or a complex method.
#[cfg(feature = "xprec")]
pub(crate) fn resolve_double_double(
    p: &PackedPlan,
    cfg: &PlanConfig,
) -> Result<ResolvedGemm<crate::api::DoubleDouble>, SelectError> {
    let auto = matches!(cfg.kernel, KernelChoice::Auto);
    if !auto {
        let KernelChoice::Id(id) = &cfg.kernel else {
            return Err(SelectError::UnknownId {
                id: "non-exhaustive KernelChoice".into(),
            });
        };
        if id != FAMILY_F64X2.id {
            return Err(SelectError::UnknownId { id: id.clone() });
        }
    }
    if cfg.method.is_some() {
        return Err(SelectError::Incompatible {
            id: FAMILY_F64X2.id.into(),
            reason: "double-double is a real scalar and has no complex method",
        });
    }
    let tuning = cfg.tuning();
    // SAFETY: `FAMILY_F64X2` is a static descriptor over this crate's own
    // `portable::real_tile` instantiation for `DoubleDouble` (which cannot
    // unwind: `xprec`'s `+` and `×` are total on finite limbs), with exact
    // `4x4` real footprints and `CpuFeatures::NONE`.
    let mut rg =
        unsafe { ResolvedGemm::from_static_family::<crate::api::DoubleDouble>(&FAMILY_F64X2, 1) }?
            .with_tuning(&tuning)?;
    check_family(false, p, cfg, &rg)?;
    if auto && tuning.block_model == BlockModel::Legacy {
        rg = apply_legacy_blocking(rg, &tuning)?;
    }
    apply_partition(p, cfg, rg)
}

/// The default menu's legacy blocking: derived from the packed footprint,
/// overrides applied before register rounding.
fn apply_legacy_blocking<R: Real>(
    rg: ResolvedGemm<R>,
    tuning: &Tuning,
) -> Result<ResolvedGemm<R>, SelectError> {
    let f = rg.family();
    let (a_reals, b_reals) = (f.a_per_k / f.mr, f.b_per_k / f.nr);
    let real_bytes = core::mem::size_of::<R>();
    let mut blk = match tuning.kc_couple {
        Some(kc) => Blocking::derive_at_depth(real_bytes, a_reals, b_reals, kc),
        None => Blocking::derive(real_bytes, a_reals, b_reals),
    };
    if tuning.blocking.is_set() {
        blk = tuning
            .blocking
            .apply_checked(blk)
            .ok_or(SelectError::Incompatible {
                id: f.id.into(),
                reason: "blocking arithmetic overflow",
            })?;
    }
    rg.with_blocking(blk)
}

/// Apply the config's partition request to a resolution: validate it against
/// the family, and for `DynamicTiles` prove the job counts and the claim
/// counter's bound fit in `usize` for this shape (in either orientation), so
/// nothing can overflow once execution starts.
fn apply_partition<R: Real>(
    p: &PackedPlan,
    cfg: &PlanConfig,
    rg: ResolvedGemm<R>,
) -> Result<ResolvedGemm<R>, SelectError> {
    let Some(partition) = cfg.partition else {
        return Ok(rg);
    };
    let (policy, opts) = partition.policy();
    let rg = rg.with_partition(policy, opts)?;
    if let tcontract_kernel::PartitionPolicy::DynamicTiles { job_m, job_n } = policy {
        let (m, n) = (p.a_m.len(), p.b_n.len());
        let jobs = |m: usize, n: usize| {
            m.div_ceil(job_m)
                .checked_mul(n.div_ceil(job_n))
                // Every worker's terminal claim, with generous slack.
                .and_then(|j| j.checked_add(1 << 16))
                .filter(|&j| j < usize::MAX / 2)
        };
        if jobs(m, n).is_none() || jobs(n, m).is_none() {
            return Err(SelectError::Incompatible {
                id: rg.family().id.into(),
                reason: "DynamicTiles job count overflows for this shape",
            });
        }
    }
    Ok(rg)
}

/// The checks every resolved family passes before it may execute this plan.
fn check_family<R: Real>(
    is_complex: bool,
    p: &PackedPlan,
    cfg: &PlanConfig,
    rg: &ResolvedGemm<R>,
) -> Result<(), SelectError> {
    let family = rg.family();
    if is_complex
        && cfg
            .method
            .is_some_and(|m| family.complex.is_none_or(|s| s.method != m))
    {
        return Err(SelectError::Incompatible {
            id: family.id.into(),
            reason: "family implements a different complex method",
        });
    }
    // A family whose kernel arm the driver cannot express (unsupported complex
    // scheme) must never reach execution; validation rejects it the same way
    // unsupported descriptors are rejected at registration.
    if family.driver_family().is_none() {
        return Err(SelectError::Incompatible {
            id: family.id.into(),
            reason: "family has no driver-expressible kernel",
        });
    }
    if (p.conj_a && !family.caps.conj_a) || (p.conj_b && !family.caps.conj_b) {
        return Err(SelectError::Incompatible {
            id: family.id.into(),
            reason: "operand conjugation unsupported",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
