//! `zqcbench seed-gen`: one tensor at caller extents, with what generating
//! it cost.
//!
//! This is the generator on its own, no contraction: the time reported is
//! the generation, and the peak memory is the process's high-water mark
//! before and after it.  The extents are the tensor's reference ones unless
//! `--extents` names others; a tensor generated away from the reference
//! extents is the L2 path's data, and the report says so.

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use num_complex::Complex;
use tcontract_bench::seed::generator::{
    to_le_bytes, DType, SeedElem, TensorRequest, DEFAULT_CHUNK_ELEMS,
};
use tcontract_bench::seed::manifest::SeedManifest;
use tcontract_bench::seed::{sha256, SeedError};
use tcontract_exec::Exec;

use super::{peak_rss_bytes, size, SeedOptions, FAILED};
use crate::die;

/// What making the tensor found besides its bytes.
struct Made {
    /// SHA-256 of the stored bytes, in stored order.
    digest: String,
    /// The elements that are exactly zero, both parts.
    zeros: u64,
    /// `||Im x|| / ||x||` over the tensor.
    imag_ratio: f64,
}

/// `seed-gen`.
pub fn run(opts: &SeedOptions, manifest: &SeedManifest, exec: &mut Exec<'_>) -> ExitCode {
    let Some(id) = opts.tensor.as_deref() else {
        die("seed-gen needs --tensor ID: a tensor of the manifest")
    };
    let Some(tensor) = manifest.tensors.get(id) else {
        die(&format!(
            "--tensor {id:?}: no tensor of that id in the manifest"
        ))
    };
    let axes = tensor.labels.chars().count();
    let extents: Vec<u64> = match opts.extents.as_slice() {
        // The reference extents: the manifest's own, never a guess.
        [] => tensor.extents.clone(),
        extents => {
            if extents.len() != axes {
                die(&format!(
                    "--extents: {id} has {axes} axes ({}), {} were named",
                    tensor.labels,
                    extents.len()
                ));
            }
            extents.to_vec()
        }
    };
    // The memory order: row-major in the canonical axes unless a layout is
    // given, as the axes slowest first.
    let layout: Vec<usize> = match opts.layout.as_slice() {
        [] => (0..axes).collect(),
        layout => layout.to_vec(),
    };
    let spec = tensor
        .scope_spec()
        .unwrap_or_else(|error| die(&format!("{id}: {error}")));
    let request = TensorRequest::new(id, &extents, &spec).with_layout(&layout);
    let total = match request.total() {
        Ok(total) => total,
        Err(error) => die(&format!("{id}: {error}")),
    };
    // The byte count is checked: a huge tensor is refused with its extents
    // named, never wrapped into a small `bytes` that sneaks past --max-gib.
    let bytes = checked_bytes(total, opts.dtype).unwrap_or_else(|| {
        die(&format!(
            "{id}: the tensor's bytes overflow the address space at extents {extents:?}"
        ))
    });
    if bytes as f64 / (1u64 << 30) as f64 > opts.max_gib {
        die(&format!(
            "{id} at {extents:?} is {} in {}; --max-gib is {}",
            size(bytes as u64),
            opts.dtype.name(),
            opts.max_gib
        ));
    }
    let at_reference = extents == tensor.extents;
    let base_seed = opts.base_seed(manifest);

    println!(
        "tensor       : {id} ({}), system {}",
        tensor.labels, tensor.system
    );
    println!(
        "extents      : {:?}, {}",
        extents,
        if at_reference {
            "the reference extents"
        } else {
            "away from the reference extents: the L2 path's shapes, where timing is unverified"
        }
    );
    println!(
        "storage      : {}, {} elements ({}), axes slowest first {:?}",
        opts.dtype.name(),
        total,
        size(bytes as u64),
        layout
    );
    println!(
        "run          : {}, {} thread(s), base seed {base_seed:#x}",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        opts.threads
    );

    let rss_before = peak_rss_bytes();
    let start = Instant::now();
    let made = match opts.dtype {
        DType::C128 => make::<Complex<f64>>(request, base_seed, exec),
        DType::F64 => make::<f64>(request, base_seed, exec),
    };
    let secs = start.elapsed().as_secs_f64();
    let rss_after = peak_rss_bytes();
    let made = match made {
        Ok(made) => made,
        Err(error) => {
            eprintln!("zqcbench: {id}: {error}");
            return ExitCode::from(FAILED);
        }
    };

    // The bytes generated per second, in units of `unit` bytes; an empty
    // tensor (a zero extent) has no rate to report.
    let per_second = |unit: f64| {
        if total > 0 && secs > 0.0 {
            bytes as f64 / secs / unit
        } else {
            0.0
        }
    };
    let element = opts.dtype.size() as f64;
    // The rates of the report line and of the CSV row, computed once.
    let (m_elements_s, mib_s) = (per_second(1e6 * element), per_second(1048576.0));
    println!("generated in : {secs:.3} s");
    println!("throughput   : {m_elements_s:.2} M elements/s, {mib_s:.1} MiB/s");
    println!(
        "peak RSS     : {} before, {} after (VmHWM)",
        size(rss_before.unwrap_or(0)),
        size(rss_after.unwrap_or(0))
    );
    println!(
        "sha256       : {} ({} bytes, stored order)",
        made.digest, bytes
    );
    println!(
        "what it holds: {:.4} exact zeros (table {:.4}), |Im|/|x| {:.4} (table {:.4})",
        made.zeros as f64 / total.max(1) as f64,
        tensor.table.zero_frac,
        made.imag_ratio,
        tensor.table.im_frac
    );
    if let Some(path) = &opts.csv {
        let head = "tensor,dtype,extents,layout,elements,bytes,seconds,elements_per_s,mib_per_s,\
                    peak_rss_before_bytes,peak_rss_after_bytes,sha256_stored_order,\
                    reference_extents,threads,profile";
        let row = [
            id.to_string(),
            opts.dtype.name().to_string(),
            format!("{extents:?}"),
            format!("{layout:?}"),
            total.to_string(),
            bytes.to_string(),
            format!("{:.6}", secs),
            format!("{:.1}", m_elements_s),
            format!("{:.1}", mib_s),
            rss_before.unwrap_or(0).to_string(),
            rss_after.unwrap_or(0).to_string(),
            made.digest,
            if at_reference { "yes" } else { "no" }.to_string(),
            opts.threads.to_string(),
            if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            }
            .to_string(),
        ];
        let cells: Vec<String> = row.iter().map(crate::report::csv_field).collect();
        if let Err(error) = write(path, &format!("{head}\n{}\n", cells.join(","))) {
            eprintln!(
                "zqcbench: seed-gen: cannot write {}: {error}",
                path.display()
            );
            return ExitCode::from(FAILED);
        }
    }
    ExitCode::SUCCESS
}

/// The tensor generated, its stored bytes hashed in chunks (no second array),
/// and two counts the scope table describes.
fn make<T: SeedElem>(
    request: TensorRequest<'_>,
    base_seed: u64,
    exec: &mut Exec<'_>,
) -> Result<Made, SeedError> {
    let values = request.generate::<T>(base_seed, exec, DEFAULT_CHUNK_ELEMS)?;
    let mut hash = sha256::Sha256::new();
    let (mut zeros, mut num, mut den) = (0u64, 0.0f64, 0.0f64);
    for chunk in values.chunks(1 << 16) {
        hash.update(&to_le_bytes(chunk));
        for &value in chunk {
            let (re, im) = value.as_parts();
            zeros += u64::from(re == 0.0 && im == 0.0);
            num += im * im;
            den += re * re + im * im;
        }
    }
    Ok(Made {
        digest: sha256::hex(&hash.finish()),
        zeros,
        imag_ratio: (num / den).sqrt(),
    })
}

/// The bytes of `total` elements of `dtype`, or `None` when the product
/// overflows the address space.
fn checked_bytes(total: usize, dtype: DType) -> Option<u64> {
    let bytes = total.checked_mul(dtype.size())?;
    Some(bytes as u64)
}

fn write(path: &Path, text: &str) -> std::io::Result<()> {
    std::fs::write(path, text)?;
    println!("\nwrote {}", path.display());
    Ok(())
}

/// The CSV write refuses an unwritable path (here: a regular file where a
/// directory is needed), and the command reports FAILED for it -- no
/// privilege required to test.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unwritable_csv_path_is_an_error() {
        let blocker = std::env::temp_dir().join(format!("seedgen-csv-{}", std::process::id()));
        std::fs::write(&blocker, "a regular file, not a directory").expect("write the blocker");
        let error = write(&blocker.join("out.csv"), "tensor,dtype\n")
            .expect_err("the parent is a regular file");
        std::fs::remove_file(&blocker).expect("remove the blocker");
        assert!(error.to_string().contains("Not a directory"), "{error}");
    }

    /// The byte count is checked before the max-gib comparison: an overflow
    /// is `None` (the command refuses the tensor and names its extents), and
    /// a large valid tensor still computes its true byte size.
    #[test]
    fn checked_bytes_refuses_overflow_and_counts_large_values() {
        let overflow = checked_bytes(usize::MAX, DType::C128);
        assert_eq!(overflow, None, "usize::MAX elements cannot fit usize bytes");
        // One gibibyte of complex128 elements: 2^28 elements x 16 bytes.
        let large = checked_bytes(1 << 28, DType::C128);
        assert_eq!(large, Some(1 << 32), "4 GiB, held in u64 without wrapping");
    }
}
