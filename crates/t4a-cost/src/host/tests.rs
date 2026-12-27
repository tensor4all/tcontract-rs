use super::*;

const XEON: &str = "processor\t: 0\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 85\n\
model name\t: Intel(R) Xeon(R) Platinum 9242 CPU @ 2.30GHz\n\nprocessor\t: 1\n\
vendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 85\n";

#[test]
fn cpuinfo_gives_vendor_family_model_and_cpu_count() {
    let class = parse_cpuinfo(XEON).unwrap();
    assert_eq!(
        class,
        CpuClass {
            vendor: "GenuineIntel".into(),
            family: 6,
            model: 85,
            cpus: 2
        }
    );
    assert_eq!(parse_cpuinfo("processor : 0\n"), None);
}

#[test]
fn online_cpu_list_counts_ranges_and_sparse_entries() {
    assert_eq!(parse_online_cpus("0-23\n"), Some(24));
    assert_eq!(parse_online_cpus("0-3,8-11"), Some(8));
    assert_eq!(parse_online_cpus("0,2,4-5"), Some(4));
    assert_eq!(parse_online_cpus("0-0"), Some(1));
    assert_eq!(parse_online_cpus(" 0-1 , 4 "), Some(3));
    for bad in ["", "  ", "3-1", "0-", "-1", "a", "0-3,", "0-3,,4"] {
        assert_eq!(parse_online_cpus(bad), None, "{bad:?}");
    }
}

/// CPUID leaf 1 EAX values of the known hosts, decoded by the Intel SDM rule:
/// the extended model replaces the base model for families 6 and 15, and the
/// extended family is added to family 15.
#[test]
fn family_and_model_decode_the_known_hosts() {
    // 2 x Xeon Platinum 9242: GenuineIntel family 6 model 85 (0x55).
    assert_eq!(decode_family_model(0x0005_0655), (6, 85));
    // i9-13900HX: GenuineIntel family 6 model 183 (0xB7).
    assert_eq!(decode_family_model(0x000B_0671), (6, 183));
    // Ryzen AI 9 HX 470 (Strix Point): AuthenticAMD family 0x1A model 0x24.
    assert_eq!(decode_family_model(0x00B2_0F40), (0x1A, 0x24));
    // Extended family is only added to base family 0xF; the extended model is
    // only used for base families 0x6 and 0xF.
    assert_eq!(
        decode_family_model((3 << 20) | (0xA << 16) | (0xF << 8) | (4 << 4)),
        (0x12, 0xA4)
    );
    assert_eq!(
        decode_family_model((3 << 20) | (0xA << 16) | (0x7 << 8) | (4 << 4)),
        (7, 4)
    );
}

/// The fast path uses both CPUID identity and the online list; when either is
/// missing or invalid it falls back without trying to combine the two.
#[test]
fn fast_sources_fall_back_only_when_one_is_unavailable() {
    use std::cell::Cell;

    let fallback_class = CpuClass {
        vendor: "FallbackVendor".into(),
        family: 1,
        model: 2,
        cpus: 3,
    };
    let identity = || ("GenuineIntel".to_owned(), 6, 183);
    let fast = read_cpu_class_with(Some(identity()), Some("0-3,8-11\n"), || {
        panic!("fallback must not be called when both fast sources are valid")
    });
    assert_eq!(
        fast,
        Some(CpuClass {
            vendor: "GenuineIntel".into(),
            family: 6,
            model: 183,
            cpus: 8,
        })
    );

    for (id, online) in [
        (None, Some("0-3")),
        (Some(identity()), None),
        (Some(identity()), Some("0-3,")),
        (Some(identity()), Some("3-1")),
    ] {
        let called = Cell::new(false);
        let got = read_cpu_class_with(id, online, || {
            called.set(true);
            Some(fallback_class.clone())
        });
        assert!(called.get(), "{online:?}");
        assert_eq!(got, Some(fallback_class.clone()));
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn detect_matches_proc_cpuinfo_on_x86_linux() {
    let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") else {
        return;
    };
    let Some(want) = parse_cpuinfo(&text) else {
        return;
    };
    assert_eq!(CpuClass::detect(), Some(&want));
}
