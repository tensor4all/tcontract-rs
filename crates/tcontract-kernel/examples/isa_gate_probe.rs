//! ISA-gate probe (issue #224): reference every x86 kernel tier so its symbols
//! land in the binary; `scripts/isa_gate.py` then disassembles the AVX2 tier
//! and fails on any AVX-512 instruction in it.
//!
//! Nothing here executes a kernel: building a `KernelConfig` only takes the
//! kernels' addresses, so the probe runs on any x86-64 CPU, AVX-512 or not.
//! `black_box` keeps the function pointers opaque so LLVM cannot fold the
//! references away. Not a benchmark; not part of the public API.
//!
//! The gate is x86-only; on any other target this example is an empty `main`
//! so `--all-targets` builds stay green.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod probe {
    use std::hint::black_box;
    use tcontract_kernel::kernels::x86::{isa_configs_f32, isa_configs_f64, Isa};
    use tcontract_kernel::ComplexMethod;

    const METHODS: [ComplexMethod; 3] = [
        ComplexMethod::Planar,
        ComplexMethod::OneM,
        ComplexMethod::ThreeM,
    ];

    pub fn run() {
        // The tensorcontract menus, every row block and every edge variant, per
        // element type per ISA: the full set of kernel monomorphisations
        // dispatch can reach.
        for isa in [Isa::Avx2, Isa::Avx512] {
            let f64s = isa_configs_f64(isa);
            black_box((f64s.real)());
            for method in METHODS {
                black_box((f64s.cplx)(method));
                for &(mr, _) in (f64s.row_blocks)(true, method) {
                    black_box((f64s.config_at)(true, method, mr));
                    black_box((f64s.edge_at)(true, method, mr));
                }
            }
            for &(mr, _) in (f64s.row_blocks)(false, ComplexMethod::Planar) {
                black_box((f64s.config_at)(false, ComplexMethod::Planar, mr));
                black_box((f64s.edge_at)(false, ComplexMethod::Planar, mr));
            }
            let f32s = isa_configs_f32(isa);
            black_box((f32s.real)());
            for method in METHODS {
                black_box((f32s.cplx)(method));
                for &(mr, _) in (f32s.row_blocks)(true, method) {
                    black_box((f32s.config_at)(true, method, mr));
                    black_box((f32s.edge_at)(true, method, mr));
                }
            }
            for &(mr, _) in (f32s.row_blocks)(false, ComplexMethod::Planar) {
                black_box((f32s.config_at)(false, ComplexMethod::Planar, mr));
                black_box((f32s.edge_at)(false, ComplexMethod::Planar, mr));
            }
        }
        // The native interleaved-complex AVX2 tiles hang off the registry's
        // builtin families, not off the menus above; listing the families takes
        // their addresses.
        black_box(tcontract_kernel::list_kernels::<f64>());
        black_box(tcontract_kernel::list_kernels::<f32>());
    }
}

fn main() {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    probe::run();
}
