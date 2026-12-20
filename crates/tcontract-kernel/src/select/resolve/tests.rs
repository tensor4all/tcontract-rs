use super::*;

// The body resolves an f32 family, so it needs the f32 kernels.
#[cfg(feature = "dtype-f32")]
#[test]
fn synthetic_shared_l3_retargets_nc_to_effective_width() {
    let mut rg = ResolvedGemm::<f32>::resolve::<f32>(&KernelChoice::Auto, 1).unwrap();
    rg.policy = BlockingPolicy {
        model: BlockModel::Analytical,
        hierarchy: cache::BUILTIN,
        overrides: None,
        explicit: None,
        kc_couple: None,
    };
    let budget = rg.with_threads(8).unwrap();
    let serial = budget.with_threads(1).unwrap();
    assert!(
        serial.nc > budget.nc,
        "serial NC={} budget NC={}",
        serial.nc,
        budget.nc
    );
    assert_eq!((serial.mc, serial.kc), (budget.mc, budget.kc));
    assert_eq!(serial.effective_threads, 1);
}

// The body forces an f64 family, so it needs the f64 kernels.
#[cfg(feature = "dtype-f64")]
#[test]
fn from_static_family_enforces_storage_kind_both_directions() {
    // The catalog path (`KernelCatalog::from_static_families`) rejects a
    // descriptor whose real/complex kind is not the storage type's; the direct
    // static constructor must apply the same check.
    let real = crate::portable::families_f64()[0];
    let complex = crate::portable::families_f64()[1];
    assert!(real.complex.is_none() && complex.complex.is_some());

    // Real storage against a complex-interleaved descriptor.
    assert!(matches!(
        unsafe { ResolvedGemm::<f64>::from_static_family::<f64>(complex, 1) },
        Err(SelectError::DtypeMismatch { .. })
    ));
    // Complex storage against a real descriptor.
    assert!(matches!(
        unsafe { ResolvedGemm::<f64>::from_static_family::<num_complex::Complex<f64>>(real, 1) },
        Err(SelectError::DtypeMismatch { .. })
    ));

    // Matching kinds still bind, in both directions.
    let rg = unsafe { ResolvedGemm::<f64>::from_static_family::<f64>(real, 1) }.unwrap();
    assert_eq!(rg.family().id, "ref.f64.real.4x4");
    let rg =
        unsafe { ResolvedGemm::<f64>::from_static_family::<num_complex::Complex<f64>>(complex, 1) }
            .unwrap();
    assert_eq!(rg.family().id, "ref.c64.native.4x4");
}

// The body forces an f64 family, so it needs the f64 kernels.
#[cfg(feature = "dtype-f64")]
#[test]
fn percentage_overrides_apply_once_and_overflow_is_typed() {
    // Forced: the built-in menus are always present, so Auto is the widest
    // ISA's family and its blocking is machine-dependent.
    let mut rg =
        ResolvedGemm::<f64>::resolve::<f64>(&KernelChoice::Id("ref.f64.real.4x4".into()), 1)
            .unwrap();
    rg.policy = BlockingPolicy {
        model: BlockModel::Legacy,
        hierarchy: cache::BUILTIN,
        explicit: None,
        kc_couple: None,
        overrides: Some(BlockingOverride {
            mc: None,
            kc: None,
            nc: None,
            mc_pct: Some(50),
            nc_pct: Some(50),
        }),
    };
    let scaled = rg.with_threads(8).unwrap();
    assert_eq!((scaled.mc, scaled.kc, scaled.nc), (32, 256, 512));
    assert_eq!(scaled.with_threads(1).unwrap().mc, 32);
    assert_eq!(scaled.with_threads(1).unwrap().nc, 512);
    rg.policy.overrides = Some(BlockingOverride {
        mc: None,
        kc: None,
        nc: None,
        mc_pct: Some(usize::MAX),
        nc_pct: Some(100),
    });
    assert!(matches!(
        rg.with_threads(1),
        Err(SelectError::Incompatible {
            reason: "blocking arithmetic overflow",
            ..
        })
    ));
}
