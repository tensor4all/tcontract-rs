//! ISA-gate probe (issue #224): reference every x86 kernel tier so its symbols
//! land in the binary; `scripts/isa_gate.py` then disassembles the AVX2 tier
//! and fails on any AVX-512 instruction in it.
//!
//! Nothing here executes a kernel: building a `KernelConfig` only takes the
//! kernels' addresses, and the packer/write-back binding only returns function
//! pointers, so the probe runs on any x86-64 CPU, AVX-512 or not. `black_box`
//! keeps the function pointers opaque so LLVM cannot fold the references away.
//! Not a benchmark; not part of the public API.
//!
//! The gate is x86-only; on any other target this example is an empty `main`
//! so `--all-targets` builds stay green.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod probe {
    use std::hint::black_box;
    use tcontract_kernel::kernels::x86::{isa_configs_f32, isa_configs_f64, Isa};
    use tcontract_kernel::{ComplexMethod, KernelChoice, ResolvedGemm, Tuning, C32, C64};

    pub fn run() {
        // The tensorcontract menus, every row block and every edge variant, per
        // element type per ISA: the full set of kernel monomorphisations
        // dispatch can reach. `config_at`/`edge_at` take the menu POSITION
        // (`configs!` in kernels/macros.rs), not an MR; `edge_at` is `None`
        // past the end and for a method without edge kernels, which black_box
        // preserves without unwrapping.
        for isa in [Isa::Avx2, Isa::Avx512] {
            let f64s = isa_configs_f64(isa);
            black_box((f64s.real)());
            for method in ComplexMethod::ALL {
                black_box((f64s.cplx)(method));
                for (i, _) in (f64s.row_blocks)(true, method).iter().enumerate() {
                    black_box((f64s.config_at)(true, method, i));
                    black_box((f64s.edge_at)(true, method, i));
                }
            }
            for (i, _) in (f64s.row_blocks)(false, ComplexMethod::Planar)
                .iter()
                .enumerate()
            {
                black_box((f64s.config_at)(false, ComplexMethod::Planar, i));
                black_box((f64s.edge_at)(false, ComplexMethod::Planar, i));
            }
            let f32s = isa_configs_f32(isa);
            black_box((f32s.real)());
            for method in ComplexMethod::ALL {
                black_box((f32s.cplx)(method));
                for (i, _) in (f32s.row_blocks)(true, method).iter().enumerate() {
                    black_box((f32s.config_at)(true, method, i));
                    black_box((f32s.edge_at)(true, method, i));
                }
            }
            for (i, _) in (f32s.row_blocks)(false, ComplexMethod::Planar)
                .iter()
                .enumerate()
            {
                black_box((f32s.config_at)(false, ComplexMethod::Planar, i));
                black_box((f32s.edge_at)(false, ComplexMethod::Planar, i));
            }
        }
        // The native interleaved-complex AVX2 tiles hang off the registry's
        // builtin families, not off the menus above; listing the families takes
        // their addresses.
        black_box(tcontract_kernel::list_kernels::<f64>());
        black_box(tcontract_kernel::list_kernels::<f32>());
        // The AVX2-compiled pack and write-back variants (`pack_fmt_avx2`,
        // `emit_fmt_avx2`) are bound by the public resolution API: `pack_fn` /
        // `emit_fn` reference every format monomorphisation for the storage
        // type, so one binding per (real, storage) pair retains them all.
        // Resolving `Auto` succeeds on any CPU; the bound pointers are never
        // called. The write-back has a second variant per format, the general
        // scatter loop chosen by `Tuning::writeback_gather`; it is bound
        // through the same public API (`with_tuning`), so both the gather and
        // the non-gather `emit_fmt_avx2` bodies land in the binary.
        let rg64 = ResolvedGemm::<f64>::resolve::<f64>(&KernelChoice::Auto, 1)
            .expect("Auto resolves on every host");
        black_box(rg64.packers::<f64>());
        black_box(rg64.packers::<C64>());
        black_box(rg64.emitter::<f64>());
        black_box(rg64.emitter::<C64>());
        let rg32 = ResolvedGemm::<f32>::resolve::<f32>(&KernelChoice::Auto, 1)
            .expect("Auto resolves on every host");
        black_box(rg32.packers::<f32>());
        black_box(rg32.packers::<C32>());
        black_box(rg32.emitter::<f32>());
        black_box(rg32.emitter::<C32>());
        let gather = Tuning {
            writeback_gather: true,
            ..Tuning::default()
        };
        let rg64 = rg64
            .with_tuning(&gather)
            .expect("tuning keeps the resolution");
        black_box(rg64.emitter::<f64>());
        black_box(rg64.emitter::<C64>());
        let rg32 = rg32
            .with_tuning(&gather)
            .expect("tuning keeps the resolution");
        black_box(rg32.emitter::<f32>());
        black_box(rg32.emitter::<C32>());
    }
}

fn main() {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    probe::run();
}
