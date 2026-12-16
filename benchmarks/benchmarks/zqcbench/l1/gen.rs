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
use tcontract_bench::seed::provenance::Provenance;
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
pub fn run(
    opts: &SeedOptions,
    manifest: &SeedManifest,
    provenance: &Provenance,
    exec: &mut Exec<'_>,
) -> ExitCode {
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
    let request = TensorRequest::new(id, &extents, &tensor.spec).with_layout(&layout);
    let total = match request.total() {
        Ok(total) => total,
        Err(error) => die(&format!("{id}: {error}")),
    };
    let bytes = total * opts.dtype.size();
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
    let scope = scope_of(provenance, id);

    println!(
        "tensor       : {id} ({}), {scope} scope, system {}",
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
                    peak_rss_before_bytes,peak_rss_after_bytes,sha256_stored_order,scope,\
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
            scope,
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
        write(path, &format!("{head}\n{}\n", cells.join(",")));
    }
    ExitCode::SUCCESS
}

/// The scope provenance of a tensor as the evidence records it: the kind,
/// and for a declared scope its basis and confidence.
fn scope_of(provenance: &Provenance, id: &str) -> String {
    let record = provenance
        .tensor(id)
        .unwrap_or_else(|| panic!("the artifact holds no record of tensor {id}"));
    let scope = &record.provenance;
    match (&scope.basis_kind, &scope.confidence) {
        (Some(basis), Some(confidence)) => format!("{} ({basis}, {confidence})", scope.kind),
        (Some(basis), None) => format!("{} ({basis})", scope.kind),
        _ => scope.kind.clone(),
    }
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

fn write(path: &Path, text: &str) {
    match std::fs::write(path, text) {
        Ok(()) => println!("\nwrote {}", path.display()),
        Err(error) => eprintln!("zqcbench: cannot write {}: {error}", path.display()),
    }
}
