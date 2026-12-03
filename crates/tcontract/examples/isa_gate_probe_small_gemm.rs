//! ISA-gate probe for the small-GEMM tier (issue #224): reference the
//! pulp-V3-vectorised `small_gemm` bodies through the public `Plan` API so
//! their symbols land in the binary; `scripts/isa_gate.py` (profile
//! `small-gemm`) then disassembles them and fails on any AVX-512 instruction.
//!
//! The 2x2 plans below monomorphise the whole execution chain
//! (`Plan::run_storage_in` -> the faer strategy leaf -> `small_gemm::batch`
//! for every fixed size 2..=5 -> pulp `V3`); which strategy runs is a runtime
//! choice and irrelevant here — the gate only disassembles the binary, and the
//! execution exists so the probe is an honest, runnable program on any host.
//! Not a benchmark; not part of the public API.

use num_complex::Complex64;
use std::hint::black_box;
use strided_view::{StridedView, StridedViewMut};
use tcontract::api::{DotGeneral, LayoutSpec, OperandSpec, Problem, Scalar};
use tcontract::{Plan, PlanConfig, Result};
use tcontract_exec::Exec;

/// `D = A * B` for 2x2 column-major operands through the public plan API.
fn small<D: Scalar>(a: &[D], b: &[D], d: &mut [D], one: D) -> Result<()> {
    let layout = |dims: &[usize], strides: &[isize]| -> Result<OperandSpec> {
        Ok(OperandSpec::new(LayoutSpec::new(dims, strides, 0)?))
    };
    let dot = DotGeneral::new(&[1], &[0], &[], &[]);
    let problem = Problem::from_dot_general(
        D::STORAGE,
        layout(&[2, 2], &[1, 2])?,
        layout(&[2, 2], &[1, 2])?,
        layout(&[2, 2], &[1, 2])?,
        &dot,
    )?;
    let plan = Plan::<D>::new(&problem, &PlanConfig::default())?;
    let av = StridedView::new(a, &[2, 2], &[1, 2], 0).map_err(tcontract::Error::backend)?;
    let bv = StridedView::new(b, &[2, 2], &[1, 2], 0).map_err(tcontract::Error::backend)?;
    let mut dv = StridedViewMut::new(d, &[2, 2], &[1, 2], 0).map_err(tcontract::Error::backend)?;
    plan.execute_into(&mut Exec::serial(), one, &av, &bv, &mut dv)
}

fn main() -> Result<()> {
    // `black_box` keeps the inputs, the plan and the result opaque to LLVM:
    // with fully constant data the whole run could in principle be folded
    // away at compile time, taking the very symbols the gate scans with it.
    let a64 = black_box([1.0, 2.0, 3.0, 4.0]);
    let b64 = black_box([0.0, 1.0, 1.0, 0.0]);
    let mut d64 = [0.0; 4];
    small(&a64, &b64, &mut d64, black_box(1.0))?;
    assert_eq!(black_box(d64), [3.0, 4.0, 1.0, 2.0]);
    let one = black_box(Complex64::new(1.0, 0.0));
    let mut dc64 = [Complex64::new(0.0, 0.0); 4];
    small(&[one; 4], &[one; 4], &mut dc64, one)?;
    println!(
        "small-gemm probe ran: f64 {d64:?}, c64 {:?}",
        black_box(dc64)
    );
    Ok(())
}
