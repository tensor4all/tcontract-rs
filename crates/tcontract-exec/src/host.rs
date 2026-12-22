//! Host class and the serial GEMM rate of each class.
//!
//! The rate the width and batch rules use is keyed by the kernel dispatch the
//! machine takes, not by the CPU model. The class is `threadteam::HostClass`,
//! re-exported here: one enum and one detection for the dispatch costs and the
//! rates below.
//!
//! | class | ns per flop | multiply-adds per ns | bytes per ns | source |
//! | --- | --- | --- | --- | --- |
//! | `x86_64-avx512` | 0.032 | 15.6 | 22.0 | AMD Ryzen AI 9 HX 470 at 2.0 GHz (boost off): GEMM f64 0.0641 ns per MAC (`faer-benchmark` `data/probes/20261026-awake-team-linux/tables-consts-exec3.md`, `gemm_per_mac`; the `tc_matmul` seq times of `tables-confirm-exec3.md` agree: 0.0678, 0.0657, 0.0644 ns per MAC at n = 48, 64, 96), halved to a flop (a MAC is two flops), then 1 / (2 * 0.032) = 15.6; `bytes_per_ns` from 2 × Xeon Platinum 9242 tall `k <= 2` f64 measurements (tensor4all/tcontract-rs#276: 21.3–24.3 and 21.6 B/ns) |
//! | `aarch64-apple` | 0.0185 | 27 | 100.0 | Apple M5 Max, the serial GEMM rate (about 54 GFLOP/s, threadteam `docs/design/thresholds.md` section 3.2); `bytes_per_ns` from M5 Max single-thread streaming (~105 GB/s, tenferro-rs#2293) |
//! | every other class | 0.0185 | 27 | 100.0 | the `generic` row: the fastest known value of each column (the minimum of the ns per flop, the maximum of the multiply-adds per ns and bytes per ns over the measured classes); it keeps work serial |
//!
//! The rate of a class and the dispatch costs of the same class in `threadteam`
//! come from the same machine in the same clock state: boost on or off moves both
//! by about 1.66x and leaves their ratio stable within a few percent
//! (`raw-exec3-boost`, `tables-*-exec3-boost.md`).

pub use threadteam::HostClass;
// The CPU class of fitted rows moved to `t4a-cost` (#205); re-exported so the
// `host::CpuClass` path of the 0.13 API keeps resolving.
pub use t4a_cost::host::CpuClass;

/// Estimated serial time per real flop of a GEMM item on a host class (the
/// table in the module documentation).
pub const fn ns_per_flop_of(class: HostClass) -> f64 {
    match class {
        HostClass::X86_64Avx512 => 0.032,
        HostClass::Aarch64Apple
        | HostClass::X86_64Avx2
        | HostClass::X86_64Scalar
        | HostClass::Aarch64
        | HostClass::Generic => 0.0185,
    }
}

/// Serial multiply-adds per nanosecond of one GEMM item on a host class: the
/// same rate as [`ns_per_flop_of`] (`1 / ns_per_flop / 2`), rounded as the
/// table in the module documentation states it.
pub const fn muladds_per_ns_of(class: HostClass) -> f64 {
    match class {
        HostClass::X86_64Avx512 => 15.6,
        HostClass::Aarch64Apple
        | HostClass::X86_64Avx2
        | HostClass::X86_64Scalar
        | HostClass::Aarch64
        | HostClass::Generic => 27.0,
    }
}

/// Estimated serial time per real flop on this host (`ns_per_flop_of` of
/// [`HostClass::detect`]); the one default the width choice uses everywhere. The
/// width itself is the token's decision (`Exec::width_for` over this estimate).
pub fn ns_per_flop() -> f64 {
    ns_per_flop_of(HostClass::detect())
}

/// Serial multiply-adds per nanosecond on this host (`muladds_per_ns_of` of
/// [`HostClass::detect`]).
pub fn muladds_per_ns() -> f64 {
    muladds_per_ns_of(HostClass::detect())
}

/// Serial memory-traffic rate in bytes per nanosecond (GB/s) of one thread on a
/// host class, used to price bandwidth-bound contractions whose operand and
/// output traffic dominates multiply-adds (tensor4all/tcontract-rs#276).
///
/// Shape-blind scalar rate, mirroring [`muladds_per_ns_of`]:
///
/// * `x86_64-avx512`: `22.0` B/ns (measured on 2 × Xeon Platinum 9242 for tall
///   `k <= 2` f64 products in #276: `21.3–24.3` B/ns on `23810 x 12 x 1` and
///   `21.6` B/ns on `16499 x 7 x 2`);
/// * `aarch64-apple` and every other class (`generic` conservative upper bound):
///   `100.0` B/ns (M5 Max measured ~105 GB/s single-thread streaming in
///   tenferro-rs#2293; keeping `generic` at the fastest known class keeps work
///   serial unless traffic clearly dominates).
pub const fn bytes_per_ns_of(class: HostClass) -> f64 {
    match class {
        HostClass::X86_64Avx512 => 22.0,
        HostClass::Aarch64Apple
        | HostClass::X86_64Avx2
        | HostClass::X86_64Scalar
        | HostClass::Aarch64
        | HostClass::Generic => 100.0,
    }
}

/// Serial memory-traffic rate in bytes per nanosecond on this host
/// (`bytes_per_ns_of` of [`HostClass::detect`]).
pub fn bytes_per_ns() -> f64 {
    bytes_per_ns_of(HostClass::detect())
}

#[cfg(test)]
mod tests;
