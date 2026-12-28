//! Streamed contraction over a tiled reduction axis (`ijcd,acbd->ijab`).
//!
//! `D[i,j,a,b] = sum_{c,d} A[i,j,c,d] B[a,c,b,d]` with the `c` axis of extent
//! 5 streamed in tiles of width 2: two full tiles, then a width-1 remainder.
//! The first operand is read in place from one existing strided buffer at a
//! per-tile origin; only the current second-operand tile is generated into
//! one reused buffer. The destination starts filled with a sentinel. Tile one
//! overwrites it (`beta = 0`), and the later tiles accumulate into it with
//! `beta = 1` and `SliceAccumulationSource::Output`, so the destination is its
//! own accumulator and there is no extra output-sized buffer.
//!
//! ```text
//! cargo run --release -p tcontract --example streamed_tiles
//! ```
//!
//! This is documentation that compiles, not a measurement.
//!
//! **Plan reuse.** A [`Plan`] is bound to the extents and strides of every
//! operand (plus the labels and C mode). The two full width-2 tiles have the
//! same layouts and share one plan; their `c` origin differs, but tile origins
//! are per-call arguments to [`Plan::execute_slices_accum`] (the planned
//! layouts are at offset zero), not part of the plan.
//! The width-1 remainder changes the `c` extent of both A and B, so it needs a
//! second plan. In general, tiles can share a plan exactly while their operand
//! dims and strides are identical; a different extent or stride needs its own
//! plan (built once, not once per tile).
//!
//! **Temporary operand storage.** The full first operand stays in the
//! caller's strided buffer (`2*2*5*2 = 40` f64 here), and the destination is
//! the only output buffer (`2*2*2*2 = 16` f64). The streamed path adds one
//! reused second-operand tile buffer of `a*b*d*tile_width` elements
//! (`2*2*2*2 = 16` f64 = 128 bytes). No full second-operand tensor and no
//! output accumulator are allocated.

use tcontract::api::{CSpec, DType, Labels, LayoutSpec, Op, OperandSpec, Problem};
use tcontract::{Plan, PlanConfig, Result, SliceAccumulationSource};
use tcontract_exec::Exec;

const NI: usize = 2;
const NJ: usize = 2;
const NA: usize = 2;
const NB: usize = 2;
const NC: usize = 5;
const ND: usize = 2;
const TILE_WIDTH: usize = 2;

/// Deterministic synthetic A[i,j,c,d].
fn a_value(i: usize, j: usize, c: usize, d: usize) -> f64 {
    ((i * 3 + j * 5 + c * 7 + d * 11) % 13) as f64 - 6.0
}

/// Deterministic synthetic B[a,c,b,d], evaluated only for the current tile.
fn b_value(a: usize, c: usize, b: usize, d: usize) -> f64 {
    ((a * 2 + c * 4 + b * 6 + d * 8 + 1) % 11) as f64 - 5.0
}

fn col_strides(dims: &[usize]) -> Vec<isize> {
    let mut strides = Vec::with_capacity(dims.len());
    let mut acc = 1isize;
    for &extent in dims {
        strides.push(acc);
        acc *= extent as isize;
    }
    strides
}

fn spec(dims: &[usize], strides: &[isize]) -> Result<OperandSpec> {
    Ok(OperandSpec::new(LayoutSpec::new(dims, strides, 0)?))
}

/// The problem for one `c`-tile of extent `width`. A keeps the full A strides
/// so each tile addresses the existing buffer through a per-call origin.
fn tile_problem(width: usize, a_strides: &[isize], d_strides: &[isize]) -> Result<Problem> {
    let a_dims = [NI, NJ, width, ND];
    let b_dims = [NA, width, NB, ND];
    let b_strides = col_strides(&b_dims);
    let d_dims = [NI, NJ, NA, NB];
    let (li, lj, la, lb) = (b'i' as i64, b'j' as i64, b'a' as i64, b'b' as i64);
    let (lc, ld) = (b'c' as i64, b'd' as i64);
    Problem::from_labels(
        DType::F64,
        spec(&a_dims, a_strides)?,
        spec(&b_dims, &b_strides)?,
        CSpec::Output(Op::Identity),
        spec(&d_dims, d_strides)?,
        &Labels::new(&[li, lj, lc, ld], &[la, lc, lb, ld], &[li, lj, la, lb]),
    )
}

/// Small independent scalar reference: direct sum over `c` and `d` for every
/// output entry, with no plan, slice origin or tiling involved.
fn reference() -> Vec<f64> {
    let mut d = vec![0.0; NI * NJ * NA * NB];
    for b in 0..NB {
        for a in 0..NA {
            for j in 0..NJ {
                for i in 0..NI {
                    let mut sum = 0.0;
                    for c in 0..NC {
                        for d_axis in 0..ND {
                            sum += a_value(i, j, c, d_axis) * b_value(a, c, b, d_axis);
                        }
                    }
                    d[i + NI * (j + NJ * (a + NA * b))] = sum;
                }
            }
        }
    }
    d
}

pub fn run() -> Result<()> {
    let a_dims = [NI, NJ, NC, ND];
    let a_strides = col_strides(&a_dims);
    let d_dims = [NI, NJ, NA, NB];
    let d_strides = col_strides(&d_dims);

    // Existing full first operand, column-major in (i,j,c,d).
    let mut a_buf = vec![0.0; NI * NJ * NC * ND];
    for d in 0..ND {
        for c in 0..NC {
            for j in 0..NJ {
                for i in 0..NI {
                    a_buf[i + NI * (j + NJ * (c + NC * d))] = a_value(i, j, c, d);
                }
            }
        }
    }

    // The two full tiles share this plan; the short remainder has its own.
    let config = PlanConfig::default();
    let full_plan = Plan::<f64>::new(&tile_problem(TILE_WIDTH, &a_strides, &d_strides)?, &config)?;
    let remainder_width = NC % TILE_WIDTH;
    let remainder_plan = Plan::<f64>::new(
        &tile_problem(remainder_width, &a_strides, &d_strides)?,
        &config,
    )?;

    // One reused second-operand tile buffer, sized for the widest tile.
    let mut b_tile = vec![0.0; NA * TILE_WIDTH * NB * ND];
    // Sentinel-filled destination: tile one must overwrite it without reading.
    let mut d_buf = vec![f64::NAN; NI * NJ * NA * NB];
    let mut exec = Exec::serial();

    let mut c0 = 0;
    let mut tile_index = 0;
    while c0 < NC {
        let width = TILE_WIDTH.min(NC - c0);
        let plan = if width == TILE_WIDTH {
            &full_plan
        } else {
            &remainder_plan
        };

        // Generate only this tile of B into the reused packed buffer, in the
        // column-major order of dims [a, local_c, b, d] used by `tile_problem`.
        for d in 0..ND {
            for b in 0..NB {
                for local_c in 0..width {
                    for a in 0..NA {
                        let idx = a + NA * (local_c + width * (b + NB * d));
                        b_tile[idx] = b_value(a, c0 + local_c, b, d);
                    }
                }
            }
        }

        let a_origin = c0 as isize * a_strides[2];
        let (beta, source) = if tile_index == 0 {
            (0.0, SliceAccumulationSource::Absent)
        } else {
            (1.0, SliceAccumulationSource::Output)
        };
        plan.execute_slices_accum(
            &mut exec,
            1.0,
            (&a_buf, a_origin),
            (&b_tile, 0),
            beta,
            source,
            (&mut d_buf, 0),
        )?;
        println!(
            "tile {tile_index}: c = {c0}..{}, width {width}, A origin {a_origin}, beta {beta}",
            c0 + width
        );

        c0 += width;
        tile_index += 1;
    }

    let expected = reference();
    for (index, (got, want)) in d_buf.iter().zip(&expected).enumerate() {
        assert!(got.is_finite(), "sentinel survived at output {index}");
        assert!(
            (got - want).abs() <= 1e-12,
            "output {index}: got {got}, want {want}"
        );
    }
    println!(
        "all {} outputs match the reference (full plan {:?}, remainder plan {:?})",
        d_buf.len(),
        full_plan.report().algorithm,
        remainder_plan.report().algorithm,
    );
    Ok(())
}

#[cfg(not(test))]
fn main() -> Result<()> {
    run()
}
