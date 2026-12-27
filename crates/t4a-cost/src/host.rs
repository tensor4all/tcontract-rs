//! The CPU class a provider's offline-fitted rows are keyed by.
//!
//! The class is the vendor, family and model of the first CPU and the number of
//! logical CPUs: on x86_64 Linux from CPUID leaves 0 and 1 and
//! `/sys/devices/system/cpu/online`, with `/proc/cpuinfo` as the fallback when
//! either source is unavailable. Two SKUs of one microarchitecture with
//! different core counts are different classes, so a provider's rows stay honest
//! about which machine they were fitted on.

/// A CPU class: the vendor, family and model of the first CPU and the number of
/// logical CPUs.
///
/// On x86_64 Linux the identity comes from CPUID and the logical CPU count from
/// `/sys/devices/system/cpu/online`; `/proc/cpuinfo` is only the fallback when
/// one of them is unavailable. Other platforms keep the `/proc/cpuinfo` parse
/// (Linux) or `None` (elsewhere).
///
/// Unlike the kernel dispatch a machine takes, this is the key a provider's
/// offline-fitted rows are recorded under: two SKUs of one microarchitecture
/// with different core counts are different classes. A provider compares it
/// against the classes its rows were fitted on (see [`crate::ItemFit`]).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CpuClass {
    /// `vendor_id`, e.g. `GenuineIntel`.
    pub vendor: String,
    /// `cpu family`.
    pub family: u32,
    /// `model`.
    pub model: u32,
    /// Logical CPUs: the number of `processor` entries, or the online CPUs.
    pub cpus: usize,
}

impl CpuClass {
    /// This host's class, read once per process; `None` off Linux or when the
    /// available sources cannot be read or parsed.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_cost::host::CpuClass;
    ///
    /// // The same answer on every call.
    /// assert_eq!(CpuClass::detect(), CpuClass::detect());
    /// ```
    pub fn detect() -> Option<&'static CpuClass> {
        static CLASS: std::sync::OnceLock<Option<CpuClass>> = std::sync::OnceLock::new();
        CLASS.get_or_init(read_cpu_class).as_ref()
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn read_cpu_class() -> Option<CpuClass> {
    let online = std::fs::read_to_string("/sys/devices/system/cpu/online").ok();
    read_cpu_class_with(cpuid_identity(), online.as_deref(), read_cpuinfo_class)
}

/// The fast path from CPUID identity and the text of
/// `/sys/devices/system/cpu/online`; `fallback` is called only when either is
/// unavailable or invalid.
#[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
fn read_cpu_class_with(
    identity: Option<(String, u32, u32)>,
    online: Option<&str>,
    fallback: impl FnOnce() -> Option<CpuClass>,
) -> Option<CpuClass> {
    match (identity, online.and_then(parse_online_cpus)) {
        (Some((vendor, family, model)), Some(cpus)) => Some(CpuClass {
            vendor,
            family,
            model,
            cpus,
        }),
        _ => fallback(),
    }
}

#[cfg(all(target_os = "linux", not(target_arch = "x86_64")))]
fn read_cpu_class() -> Option<CpuClass> {
    read_cpuinfo_class()
}

#[cfg(not(target_os = "linux"))]
fn read_cpu_class() -> Option<CpuClass> {
    None
}

#[cfg(target_os = "linux")]
fn read_cpuinfo_class() -> Option<CpuClass> {
    parse_cpuinfo(&std::fs::read_to_string("/proc/cpuinfo").ok()?)
}

/// The vendor string and decoded `(family, model)` from CPUID leaves 0 and 1.
///
/// Newer toolchains declare `__cpuid` safe; the MSRV (1.89) still declares it
/// `unsafe`, hence the `unsafe` blocks that are unused on the newer ones.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(unused_unsafe)]
fn cpuid_identity() -> Option<(String, u32, u32)> {
    use core::arch::x86_64::__cpuid;

    // SAFETY: CPUID leaf 0 exists on every x86-64 CPU.
    let leaf0 = unsafe { __cpuid(0) };
    let mut vendor = [0u8; 12];
    // CPUID returns the vendor in EBX, EDX, ECX order, each little-endian.
    vendor[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
    vendor[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
    vendor[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
    let vendor = core::str::from_utf8(&vendor).ok()?.to_owned();

    // SAFETY: as for leaf 0; leaf 1 is reported by every x86-64 CPU.
    let eax = unsafe { __cpuid(1) }.eax;
    let (family, model) = decode_family_model(eax);
    Some((vendor, family, model))
}

/// Decode CPUID leaf 1 EAX into `(family, model)`: the Intel SDM *CPUID*
/// chapter's extended family and model rule, adapted from
/// `tcontract-kernel/src/select/host.rs::x86::cpuid_identity`.
#[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
fn decode_family_model(eax: u32) -> (u32, u32) {
    let base_family = (eax >> 8) & 0xF;
    let ext_family = (eax >> 20) & 0xFF;
    let base_model = (eax >> 4) & 0xF;
    let ext_model = (eax >> 16) & 0xF;
    let family = if base_family == 0xF {
        base_family + ext_family
    } else {
        base_family
    };
    let model = if base_family == 0x6 || base_family == 0xF {
        (ext_model << 4) | base_model
    } else {
        base_model
    };
    (family, model)
}

/// Count the CPUs in `/sys/devices/system/cpu/online`: a comma-separated list of
/// single CPUs and inclusive ranges (`0-23`, `0-3,8-11`).
#[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
fn parse_online_cpus(text: &str) -> Option<usize> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let mut total = 0usize;
    for part in text.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return None;
        }
        let (lo, hi) = match part.split_once('-') {
            Some((lo, hi)) => (
                lo.trim().parse::<usize>().ok()?,
                hi.trim().parse::<usize>().ok()?,
            ),
            None => {
                let cpu = part.parse::<usize>().ok()?;
                (cpu, cpu)
            }
        };
        if lo > hi {
            return None;
        }
        total = total.checked_add(hi.checked_sub(lo)?.checked_add(1)?)?;
    }
    Some(total)
}

/// The class from the text of `/proc/cpuinfo`: the first CPU's vendor, family
/// and model, and the number of `processor` entries.
#[cfg(any(target_os = "linux", test))]
fn parse_cpuinfo(text: &str) -> Option<CpuClass> {
    let field = |name: &str| {
        text.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            (key.trim() == name).then(|| value.trim())
        })
    };
    let cpus = text
        .lines()
        .filter(|line| {
            line.split_once(':')
                .is_some_and(|(k, _)| k.trim() == "processor")
        })
        .count();
    Some(CpuClass {
        vendor: field("vendor_id")?.to_owned(),
        family: field("cpu family")?.parse().ok()?,
        model: field("model")?.parse().ok()?,
        cpus,
    })
}

#[cfg(test)]
mod tests;
