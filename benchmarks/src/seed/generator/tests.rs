//! The generator: its values, the independence it promises, the requests it
//! refuses, and the normative package's own digests of every tensor when
//! `ZQCBENCH_REFERENCE_VECTORS` names the file that
//! `benchmarks/scripts/zqcbench_reference_vectors.py` writes.

use num_complex::Complex;
use tcontract_exec::Exec;

use super::*;
use crate::seed::exp2::exp2;
use crate::seed::golden::Golden;
use crate::seed::manifest::SeedManifest;
use crate::seed::scope::{qlev, ScopeTable};
use crate::seed::{sha256, vendored, SeedError};

type C = Complex<f64>;

/// Runs `f` with an `Exec` of `threads` threads.
fn with_exec<R>(threads: usize, f: impl FnOnce(&mut Exec<'_>) -> R) -> R {
    crate::threads::BenchThreads::new(threads, |_| ()).with_exec(|exec, _| f(exec))
}

/// A table of the golden fixture, prepared.
fn golden(name: &str) -> ScopeSpec {
    ScopeSpec::new(&Golden::vendored().expect("the vendored fixture").tables[name]).expect(name)
}

/// The scope, the reference extents and the storage type of a tensor of the
/// vendored manifest.
fn tensor(id: &str) -> (ScopeSpec, Vec<u64>, Option<DType>) {
    let manifest = SeedManifest::corpus();
    let tensor = &manifest.tensors[id];
    (
        tensor.scope_spec().expect("a scope"),
        tensor.extents.clone(),
        tensor.storage_dtype,
    )
}

fn base_seed() -> u64 {
    SeedManifest::corpus().base_seed_default
}

/// A table whose quantiles run evenly from `low` to `high`.
fn table(zero_frac: f64, im_frac: f64, exactly_real: bool, low: f64, high: f64) -> ScopeTable {
    ScopeTable {
        elements: None,
        zero_frac,
        denormal_frac: None,
        nonfinite: None,
        max_abs: None,
        rms: None,
        im_frac,
        exactly_real,
        abs_quantiles: None,
        abs_quantiles_log2: Some(
            (0..21)
                .map(|i| low + (high - low) * i as f64 / 20.0)
                .collect(),
        ),
    }
}

fn digest(bytes: &[u8]) -> String {
    sha256::hex(&sha256::sha256(bytes))
}

#[test]
fn an_element_is_the_range_it_lies_in() {
    let (spec, _, _) = tensor("periodic:p_iu@k0");
    let base = base_seed();
    let (j0, count) = (12345u64, 64usize);
    let range: Vec<C> = generate_range("periodic:p_iu@k0", &spec, base, j0, count).unwrap();
    for (k, value) in range.iter().enumerate() {
        let one: C = element("periodic:p_iu@k0", &spec, base, j0 + k as u64).unwrap();
        assert_eq!(one, *value, "element {}", j0 + k as u64);
    }
    let mut into = [C::new(1.0, 1.0); 65];
    fill_range(&mut into[..count], "periodic:p_iu@k0", &spec, base, j0).unwrap();
    assert_eq!(&into[..count], range.as_slice());

    // The whole tensor holds the same values at the same indices, in the
    // caller's storage too.
    let extents = [40u64, 400];
    with_exec(1, |exec| {
        let request = TensorRequest::new("periodic:p_iu@k0", &extents, &spec);
        let whole: Vec<C> = request.generate(base, exec, DEFAULT_CHUNK_ELEMS).unwrap();
        assert_eq!(whole.len(), 40 * 400);
        assert_eq!(&whole[j0 as usize..j0 as usize + count], range.as_slice());
        let mut storage = vec![C::new(0.0, 0.0); 40 * 400];
        request.generate_into(&mut storage, base, exec, 37).unwrap();
        assert_eq!(storage, whole);
        assert_eq!(
            whole[..],
            generate_range::<C>("periodic:p_iu@k0", &spec, base, 0, whole.len()).unwrap()[..]
        );
    });

    // The index wraps at 2**64, as the package's unsigned counters do.
    let top: Vec<C> = generate_range("periodic:p_iu@k0", &spec, base, u64::MAX - 1, 3).unwrap();
    for (k, value) in top.iter().enumerate() {
        let j = (u64::MAX - 1).wrapping_add(k as u64);
        assert_eq!(
            *value,
            element::<C>("periodic:p_iu@k0", &spec, base, j).unwrap()
        );
    }
}

#[test]
fn the_same_request_gives_the_same_tensor_and_another_seed_another() {
    let (spec, _, _) = tensor("ghf:v_inv");
    let run =
        |id: &str, base: u64| -> Vec<f64> { generate_range(id, &spec, base, 0, 512).unwrap() };
    let reference = run("ghf:v_inv", base_seed());
    assert_eq!(run("ghf:v_inv", base_seed()), reference);
    assert_ne!(run("ghf:v_inv", base_seed() + 1), reference);
    assert_ne!(run("ghf:v_half_inv", base_seed()), reference);
    // Two tensors of one scope table share the table, never the stream.
    let (t2, _, _) = tensor("x2camf:t2");
    let (r2, _, _) = tensor("x2camf:eom.r2");
    assert_eq!(t2, r2, "x2camf:t2 and x2camf:eom.r2 hold one scope table");
    let stream = |id: &str| -> Vec<f64> { generate_range(id, &t2, base_seed(), 0, 512).unwrap() };
    assert_ne!(stream("x2camf:t2"), stream("x2camf:eom.r2"));
}

#[test]
fn the_values_depend_on_neither_slab_layout_nor_threads() {
    let spec = golden("wide");
    let extents = [5u64, 7, 3];
    let base = base_seed();
    let run = |threads: usize, chunk: usize, layout: Option<&[usize]>| {
        with_exec(threads, |exec| {
            let budget = exec.budget();
            let request = TensorRequest::new("t", &extents, &spec);
            let request = match layout {
                Some(layout) => request.with_layout(layout),
                None => request,
            };
            (budget, request.generate::<C>(base, exec, chunk).unwrap())
        })
    };
    let (serial, baseline) = run(1, DEFAULT_CHUNK_ELEMS, None);
    assert_eq!(serial, 1);
    for chunk in [1, 7, 64, 105, 106, DEFAULT_CHUNK_ELEMS] {
        assert_eq!(run(1, chunk, None).1, baseline, "slab of {chunk}");
    }
    for threads in [2, 4, 8] {
        let (budget, got) = run(threads, 7, None);
        assert!(budget >= 2, "{threads} threads ran on a budget of {budget}");
        assert_eq!(got, baseline, "{threads} threads");
    }
    // Another memory order is another array with the same logical tensor.
    let logical = [0usize, 1, 2];
    assert_eq!(run(2, 13, Some(&logical)).1, baseline);
    for layout in [[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        let (budget, stored) = run(3, 11, Some(&layout));
        assert!(budget >= 2);
        assert_ne!(
            stored, baseline,
            "layout {layout:?} stores in another order"
        );
        let gathered: Vec<C> = logical_order(&stored, &extents, Some(&layout))
            .unwrap()
            .collect();
        assert_eq!(gathered, baseline, "layout {layout:?}");
    }
}

#[test]
fn float64_of_an_exactly_real_scope_is_the_real_part() {
    let base = base_seed();
    let extents = [9u64, 8];
    for name in ["real", "flat", "sparse_unit", "all_zero"] {
        let spec = golden(name);
        with_exec(2, |exec| {
            let c: Vec<C> = TensorRequest::new("t", &extents, &spec)
                .generate(base, exec, 13)
                .unwrap();
            let f: Vec<f64> = TensorRequest::new("t", &extents, &spec)
                .generate(base, exec, 100)
                .unwrap();
            let range_c: Vec<C> = generate_range("t", &spec, base, 30, 40).unwrap();
            let range_f: Vec<f64> = generate_range("t", &spec, base, 30, 40).unwrap();
            for (c, f) in c.iter().zip(&f).chain(range_c.iter().zip(&range_f)) {
                assert_eq!(c.im, 0.0, "{name}: {c}");
                assert_eq!(c.re.to_bits(), f.to_bits(), "{name}: {c} and {f}");
            }
            // Storage: the float64 file is the real halves of the complex one.
            let wide = to_le_bytes(&c);
            let narrow = to_le_bytes(&f);
            for k in 0..c.len() {
                assert_eq!(
                    wide[16 * k..16 * k + 8],
                    narrow[8 * k..8 * k + 8],
                    "{name}: {k}"
                );
            }
        });
    }
}

#[test]
fn float64_of_a_complex_scope_keeps_the_moduli_and_the_zeros() {
    let base = base_seed();
    for name in ["wide", "narrow"] {
        let spec = golden(name);
        let (c, f) = with_exec(1, |exec| {
            let c: Vec<C> = TensorRequest::new("t", &[128, 128], &spec)
                .generate(base, exec, 1000)
                .unwrap();
            let f: Vec<f64> = TensorRequest::new("t", &[128, 128], &spec)
                .generate(base, exec, 1000)
                .unwrap();
            (c, f)
        });
        let mut signs = [0usize; 2];
        for (c, &f) in c.iter().zip(&f) {
            if *c == C::new(0.0, 0.0) {
                assert_eq!(f.to_bits(), 0, "{name}: a zero stays a zero");
            } else {
                let ratio = c.norm() / f.abs();
                assert!(
                    (ratio - 1.0).abs() < 4.0 * f64::EPSILON,
                    "{name}: {c} against {f}"
                );
                signs[usize::from(f < 0.0)] += 1;
            }
        }
        assert!(
            signs.iter().all(|&n| n > 0),
            "{name}: the sign rule gives both signs"
        );
    }
}

#[test]
fn a_tensor_has_the_scope_of_its_table() {
    for zero_frac in [0.0, 0.6] {
        // A moderate dynamic range: the im_frac estimate is a weighted mean,
        // and a heavy tail makes it noisy.
        let spec = ScopeSpec::new(&table(zero_frac, 0.5, false, -5.0, 5.0)).unwrap();
        let n = 1 << 18;
        let values: Vec<C> = generate_range("t", &spec, 7, 0, n).unwrap();
        // Zero fraction, with the floor's zeros.
        let zeros = values.iter().filter(|v| **v == C::new(0.0, 0.0)).count();
        let expected = spec.effective_zero_frac();
        let sigma = (expected * (1.0 - expected) / n as f64).sqrt();
        assert!(
            (zeros as f64 / n as f64 - expected).abs() < 6.0 * sigma + 1.0 / n as f64,
            "zero_frac {zero_frac}: {zeros} zeros of {n}, expected {expected}"
        );
        // The quantiles of |x| among the nonzero elements: `2**y` at each
        // level of the table is the largest modulus below that level.
        let mut moduli: Vec<f64> = values
            .iter()
            .filter(|v| v.norm_sqr() > 0.0)
            .map(|v| v.norm())
            .collect();
        moduli.sort_by(|a, b| a.partial_cmp(b).expect("finite moduli"));
        for (i, &level) in qlev().iter().enumerate() {
            let quantile = spec.quantile_log2().unwrap()[i];
            let below =
                moduli.partition_point(|&m| m <= exp2(quantile)) as f64 / moduli.len() as f64;
            assert!(
                (below - level).abs() < 0.01,
                "zero_frac {zero_frac}: level {level} holds {below}"
            );
        }
        // ||Im x|| / ||x|| is the table's im_frac in expectation.
        let (im, all) = values.iter().fold((0.0, 0.0), |(im, all), v| {
            (im + v.im * v.im, all + v.norm_sqr())
        });
        assert!(
            ((im / all).sqrt() - 0.5).abs() < 0.01,
            "zero_frac {zero_frac}"
        );
        // Zero or normal, never denormal, inf or NaN; a nonzero modulus is
        // at least the floor.
        for v in &values {
            for part in [v.re, v.im] {
                assert!(part == 0.0 || part.is_normal(), "{v}");
            }
            assert!(*v == C::new(0.0, 0.0) || v.norm() >= 2f64.powi(-511), "{v}");
        }
    }
}

#[test]
fn a_drawn_modulus_below_the_floor_is_an_exact_zero() {
    // A table entirely below the floor: every element is an exact +0.
    let spec = ScopeSpec::new(&table(0.0, 0.5, false, -600.0, -520.0)).unwrap();
    assert_eq!(spec.floor_zero_mass, 1.0);
    assert_eq!(spec.effective_zero_frac(), 1.0);
    let values: Vec<C> = generate_range("t", &spec, 1, 0, 256).unwrap();
    assert!(values
        .iter()
        .all(|v| v.re.to_bits() == 0 && v.im.to_bits() == 0));

    // Half of the table below the floor (its eleventh level is -511): half
    // of the nonzero draws are zeros, and `effective_zero_frac` says so.
    let spec = ScopeSpec::new(&table(0.25, 0.0, true, -531.0, -491.0)).unwrap();
    assert!(
        (spec.floor_zero_mass - qlev()[10]).abs() < 1e-15,
        "{}",
        spec.floor_zero_mass
    );
    assert_eq!(
        spec.effective_zero_frac(),
        0.25 + 0.75 * spec.floor_zero_mass
    );
    let n = 8192;
    let values: Vec<f64> = generate_range("t", &spec, 1, 0, n).unwrap();
    let zeros = values.iter().filter(|&&x| x == 0.0).count();
    assert!(
        zeros > 0 && (zeros as f64 / n as f64 - 0.625).abs() < 0.05,
        "{zeros} of {n}"
    );
    let kept = n - zeros;
    let negative = values.iter().filter(|&&x| x < 0.0).count();
    assert!(
        negative > 0 && negative < kept,
        "the sign rule: {negative} of {kept}"
    );
    for &x in values.iter().filter(|&&x| x != 0.0) {
        assert!(
            x.is_normal() && x.abs() >= 2f64.powi(-511) && x.abs() <= 2f64.powi(-491),
            "{x}"
        );
    }
}

#[test]
fn operands_that_name_one_tensor_share_one_array() {
    let spec = golden("wide");
    let extents = [4u64, 6];
    let layout = [1usize, 0];
    with_exec(2, |exec| {
        let same = TensorRequest::new("t", &extents, &spec);
        let requests = [
            same,
            // A and B of an alias row: the conjugate is the caller's view.
            TensorRequest::new("t", &extents, &spec),
            TensorRequest::new("t", &[6, 4], &spec),
            TensorRequest::new("t", &extents, &spec).with_layout(&layout),
            TensorRequest::new("u", &extents, &spec),
        ];
        let operands: Operands<C> = generate_operands(&requests, 3, exec, 1 << 12).unwrap();
        assert_eq!(operands.arrays().len(), 4);
        assert_eq!(operands.array_index(0), operands.array_index(1));
        assert_eq!(operands.array(0).as_ptr(), operands.array(1).as_ptr());
        let others = [2, 3, 4].map(|request| operands.array_index(request));
        assert_ne!(others[0], others[1]);
        assert_ne!(others[0], others[2]);
        assert_ne!(others[1], others[2]);
        for request in [3, 4] {
            assert_ne!(operands.array(0).as_ptr(), operands.array(request).as_ptr());
            assert_ne!(
                operands.array(0),
                operands.array(request),
                "request {request}"
            );
        }
        // The same tensor at other extents is another array with the same
        // values: the stream is a function of the tensor id and the index.
        assert_ne!(operands.array(0).as_ptr(), operands.array(2).as_ptr());
        assert_eq!(
            operands.array(0),
            operands.array(2),
            "the same tensor at other extents"
        );
        // The layout only moves the values: logically it is the same tensor.
        let laid: Vec<C> = logical_order(operands.array(3), &extents, Some(&layout))
            .unwrap()
            .collect();
        assert_eq!(laid, operands.array(2));
        assert!(same.same_tensor(&requests[1]));
        assert!(!same.same_tensor(&requests[3]));
    });
}

#[test]
fn bad_requests_are_refused() {
    let spec = golden("wide");
    let extents = [4u64, 6];
    let refused: [(&str, TensorRequest<'_>, &str); 5] = [
        (
            "no tensor id",
            TensorRequest::new("", &extents, &spec),
            "tensor_id must be the non-empty",
        ),
        (
            "no axes",
            TensorRequest::new("t", &[], &spec),
            "extents are empty",
        ),
        (
            "a repeated axis",
            TensorRequest::new("t", &extents, &spec).with_layout(&[0, 0]),
            "is not a permutation",
        ),
        (
            "an axis out of range",
            TensorRequest::new("t", &extents, &spec).with_layout(&[0, 2]),
            "is not a permutation",
        ),
        (
            "too few axes",
            TensorRequest::new("t", &extents, &spec).with_layout(&[1]),
            "is not a permutation",
        ),
    ];
    let mut out = [C::new(0.0, 0.0); 24];
    with_exec(1, |exec| {
        for (what, request, expected) in refused {
            let error = request
                .generate::<C>(1, exec, 1024)
                .expect_err(what)
                .to_string();
            assert!(error.contains(expected), "{what}: {error}");
            let error = request
                .generate_into(&mut out, 1, exec, 1024)
                .expect_err(what)
                .to_string();
            assert!(error.contains(expected), "{what}: {error}");
        }
        let request = TensorRequest::new("t", &extents, &spec);
        let error = request.generate::<C>(1, exec, 0).expect_err("slab of 0");
        assert!(
            error.to_string().contains("chunk_elems must be at least 1"),
            "{error}"
        );
        let error = request
            .generate_into(&mut out[..23], 1, exec, 1024)
            .expect_err("a shorter output");
        assert!(
            error
                .to_string()
                .contains("out holds 23 elements but the tensor has 24"),
            "{error}"
        );
        let error = TensorRequest::new("t", &[u64::MAX, 2], &spec)
            .generate::<C>(1, exec, 1024)
            .expect_err("beyond the address space");
        assert!(
            error.to_string().contains("do not fit the address space"),
            "{error}"
        );
        assert!(matches!(error, SeedError::Generate(_)));

        // An empty axis is an empty tensor, not an error.
        let empty = TensorRequest::new("t", &[4, 0, 6], &spec);
        assert_eq!(empty.total().unwrap(), 0);
        assert!(empty.generate::<C>(1, exec, 1024).unwrap().is_empty());

        assert!(element::<C>("", &spec, 1, 0).is_err());
        assert!(generate_range::<C>("", &spec, 1, 0, 4).is_err());
    });
}

#[test]
fn logical_offsets_visit_every_stored_element_once() {
    let extents = [2u64, 3, 4];
    for layout in [[0usize, 1, 2], [2, 1, 0], [1, 2, 0]] {
        let offsets: Vec<usize> = logical_offsets(&extents, &layout).unwrap().collect();
        let mut sorted = offsets.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..24).collect::<Vec<_>>(), "layout {layout:?}");
        let mut strides = [0usize; 3];
        let mut stride = 1;
        for &axis in layout.iter().rev() {
            strides[axis] = stride;
            stride *= extents[axis] as usize;
        }
        for (j, &offset) in offsets.iter().enumerate() {
            let (i0, i1, i2) = (j / 12, j / 4 % 3, j % 4);
            assert_eq!(offset, i0 * strides[0] + i1 * strides[1] + i2 * strides[2]);
        }
    }
    for layout in [&[0usize, 1][..], &[0, 1, 3], &[]] {
        assert!(
            logical_offsets(&extents, layout).is_err(),
            "layout {layout:?}"
        );
    }
    assert!(logical_offsets(&[], &[]).is_err(), "a tensor has an axis");
}

#[test]
fn storage_bytes_round_trip() {
    let values: Vec<C> = generate_range("t", &golden("wide"), 1, 0, 9).unwrap();
    let wide = to_le_bytes(&values);
    assert_eq!(wide.len(), 9 * 16);
    assert_eq!(from_le_bytes::<C>(&wide, DType::C128, 9).unwrap(), values);
    let reals: Vec<f64> = (0..9)
        .map(|k| f64::from_le_bytes(wide[16 * k..16 * k + 8].try_into().unwrap()))
        .collect();
    let narrow = to_le_bytes(&reals);
    assert_eq!(narrow.len(), 9 * 8);
    // A float64 file gives real elements of the complex type, as a row that
    // mixes the two storages needs.
    let mixed: Vec<C> = from_le_bytes::<C>(&narrow, DType::F64, 9).unwrap();
    for (c, &r) in mixed.iter().zip(&reals) {
        assert_eq!(c.im, 0.0);
        assert_eq!(c.re.to_bits(), r.to_bits());
    }
    assert_eq!(from_le_bytes::<f64>(&wide, DType::C128, 9).unwrap(), reals);
    for (bytes, dtype, count) in [
        (&wide[..], DType::F64, 9usize),
        (&wide[..], DType::C128, 8),
        (&narrow[..], DType::C128, 9),
    ] {
        assert!(from_le_bytes::<C>(bytes, dtype, count).is_err());
    }
    for (name, dtype, canonical, size) in [
        ("complex128", DType::C128, "complex128", 16),
        ("c64", DType::C128, "complex128", 16),
        ("float64", DType::F64, "float64", 8),
        ("f64", DType::F64, "float64", 8),
    ] {
        assert_eq!(DType::parse(name), Some(dtype));
        assert_eq!(dtype.name(), canonical);
        assert_eq!(dtype.size(), size);
    }
    assert_eq!(DType::parse("complex64"), None);
    assert_eq!(DType::parse("float32"), None);
}

/// The file `benchmarks/scripts/zqcbench_reference_vectors.py` writes.
#[derive(serde::Deserialize)]
struct Vectors {
    package: Package,
    windows: Vec<WindowTensor>,
    full: Vec<FullTensor>,
    l2: Vec<L2Tensor>,
}

/// The package the vectors were made from.
#[derive(serde::Deserialize)]
struct Package {
    manifest_sha256: String,
    golden_sha256: String,
    base_seed: String,
}

#[derive(serde::Deserialize)]
struct WindowTensor {
    tid: String,
    extents: Vec<u64>,
    windows: Vec<Window>,
}

#[derive(serde::Deserialize)]
struct Window {
    j0: u64,
    take: usize,
    complex128: String,
    float64: String,
}

/// One tensor at deterministic non-reference extents (the L2 shapes).
#[derive(serde::Deserialize)]
struct L2Tensor {
    tid: String,
    extents: Vec<u64>,
    complex128: String,
    float64: String,
}

#[derive(serde::Deserialize)]
struct FullTensor {
    tid: String,
    extents: Vec<u64>,
    complex128: String,
    float64: String,
    rev_layout_logical: String,
    rev_layout_memory: String,
}

/// The package's vectors, when the environment names them.
fn vectors() -> Option<Vectors> {
    let path = std::env::var("ZQCBENCH_REFERENCE_VECTORS").ok()?;
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("ZQCBENCH_REFERENCE_VECTORS={path}: {error}"));
    let vectors: Vectors = serde_json::from_str(&text).expect("the reference vectors");
    // The package's bytes are this port's reference only for the package
    // vendored here: a vectors file of another revision compares nothing.
    assert_eq!(
        vectors.package.manifest_sha256,
        crate::seed::static_corpus::CORPUS_SOURCE_SHA256,
        "the vectors were made from another manifest than the vendored one"
    );
    assert_eq!(
        vectors.package.golden_sha256,
        sha256::hex(&sha256::sha256(vendored::GOLDEN.as_bytes())),
        "the vectors were made from another golden fixture than the vendored one"
    );
    assert_eq!(
        vectors.package.base_seed,
        SeedManifest::corpus().base_seed_default.to_string(),
        "the vectors were made with another base seed than the manifest's default"
    );
    Some(vectors)
}

#[test]
fn every_tensor_window_is_the_package_s() {
    let Some(vectors) = vectors() else {
        eprintln!("ZQCBENCH_REFERENCE_VECTORS is not set: not compared with the package");
        return;
    };
    let manifest = SeedManifest::corpus();
    let base = manifest.base_seed_default;
    let mut compared = 0;
    for window in &vectors.windows {
        let tensor = &manifest.tensors[&window.tid];
        assert_eq!(
            Some(tensor.extents.as_slice()),
            Some(window.extents.as_slice())
        );
        let spec = tensor.scope_spec().expect("a scope");
        for at in &window.windows {
            let c: Vec<C> = generate_range(&window.tid, &spec, base, at.j0, at.take).unwrap();
            let f: Vec<f64> = generate_range(&window.tid, &spec, base, at.j0, at.take).unwrap();
            assert_eq!(
                digest(&to_le_bytes(&c)),
                at.complex128,
                "{} at {}",
                window.tid,
                at.j0
            );
            assert_eq!(
                digest(&to_le_bytes(&f)),
                at.float64,
                "{} at {}",
                window.tid,
                at.j0
            );
            compared += 1;
        }
    }
    assert_eq!(vectors.windows.len(), 121);
    assert_eq!(compared, 121 * 3);
}

/// Every registered tensor, at deterministic non-reference extents (the L2
/// shapes the vectors file records): the port reproduces the package's bytes
/// for arbitrary solver-chosen shapes, not only the reference ones.
#[test]
fn every_tensor_at_l2_extents_is_the_package_s() {
    let Some(vectors) = vectors() else {
        eprintln!("ZQCBENCH_REFERENCE_VECTORS is not set: not compared with the package");
        return;
    };
    let manifest = SeedManifest::corpus();
    let base = manifest.base_seed_default;
    let tids: std::collections::BTreeSet<&str> =
        manifest.tensors.keys().map(String::as_str).collect();
    let l2_tids: std::collections::BTreeSet<&str> =
        vectors.l2.iter().map(|l2| l2.tid.as_str()).collect();
    assert_eq!(l2_tids, tids, "the L2 vectors name every registered tensor");
    assert_eq!(vectors.l2.len(), 121);
    for l2 in &vectors.l2 {
        let spec = manifest.tensors[&l2.tid].scope_spec().expect("a scope");
        let reference = &manifest.tensors[&l2.tid].extents;
        assert_ne!(
            l2.extents.as_slice(),
            reference.as_slice(),
            "{}: the L2 extents are the reference ones",
            l2.tid
        );
        with_exec(4, |exec| {
            let c: Vec<C> = TensorRequest::new(&l2.tid, &l2.extents, &spec)
                .generate(base, exec, DEFAULT_CHUNK_ELEMS)
                .unwrap();
            assert_eq!(digest(&to_le_bytes(&c)), l2.complex128, "{}", l2.tid);
            let f: Vec<f64> = TensorRequest::new(&l2.tid, &l2.extents, &spec)
                .generate(base, exec, DEFAULT_CHUNK_ELEMS)
                .unwrap();
            assert_eq!(digest(&to_le_bytes(&f)), l2.float64, "{}", l2.tid);
        });
    }
}

#[test]
fn every_small_tensor_is_the_package_s() {
    let Some(vectors) = vectors() else {
        eprintln!("ZQCBENCH_REFERENCE_VECTORS is not set: not compared with the package");
        return;
    };
    if cfg!(debug_assertions) {
        eprintln!(
            "skipped in a debug build: `cargo test --release -p tcontract-bench --lib \
             seed::generator` compares the whole tensors"
        );
        return;
    }
    let manifest = SeedManifest::corpus();
    let base = manifest.base_seed_default;
    assert_eq!(vectors.full.len(), 69);
    for full in &vectors.full {
        let spec = manifest.tensors[&full.tid].scope_spec().expect("a scope");
        let extents = &full.extents;
        with_exec(4, |exec| {
            let c: Vec<C> = TensorRequest::new(&full.tid, extents, &spec)
                .generate(base, exec, DEFAULT_CHUNK_ELEMS)
                .unwrap();
            assert_eq!(digest(&to_le_bytes(&c)), full.complex128, "{}", full.tid);
            let f: Vec<f64> = TensorRequest::new(&full.tid, extents, &spec)
                .generate(base, exec, DEFAULT_CHUNK_ELEMS)
                .unwrap();
            assert_eq!(digest(&to_le_bytes(&f)), full.float64, "{}", full.tid);
            // The axes stored slowest first, generated through a small slab:
            // another memory order of the same tensor.
            let layout: Vec<usize> = (0..extents.len()).rev().collect();
            let rev: Vec<C> = TensorRequest::new(&full.tid, extents, &spec)
                .with_layout(&layout)
                .generate(base, exec, 1009)
                .unwrap();
            assert_eq!(
                digest(&to_le_bytes(&rev)),
                full.rev_layout_memory,
                "{}",
                full.tid
            );
            let logical: Vec<C> = logical_order(&rev, extents, Some(&layout))
                .unwrap()
                .collect();
            assert_eq!(
                digest(&to_le_bytes(&logical)),
                full.rev_layout_logical,
                "{}",
                full.tid
            );
            assert_eq!(logical, c, "{}", full.tid);
        });
    }
}

/// Zero extents make an empty walk (no offsets, no division by a zero
/// axis), an overflow is refused with the generator's own error, the empty
/// tuple is refused like `TensorRequest` refuses it, and the normal
/// column-major order is unchanged.
#[test]
fn logical_offsets_handles_zero_extents_and_overflow() {
    let empty: Vec<usize> = logical_offsets(&[4, 0, 3], &[0, 1, 2])
        .expect("an empty tensor")
        .collect();
    assert!(empty.is_empty(), "a zero extent holds no elements");

    let error = match logical_offsets(&[u64::MAX, 2], &[0, 1]) {
        Err(error) => error,
        Ok(_) => panic!("the extents overflow the element count"),
    };
    assert!(error.to_string().contains("overflow"), "{error}");

    let error = match logical_offsets(&[], &[]) {
        Err(error) => error,
        Ok(_) => panic!("the empty tuple is refused"),
    };
    assert!(error.to_string().contains("empty"), "{error}");

    let row_major: Vec<usize> = logical_offsets(&[2, 3], &[0, 1])
        .expect("row-major storage")
        .collect();
    assert_eq!(row_major, [0, 1, 2, 3, 4, 5], "the storage order itself");
    let column_major: Vec<usize> = logical_offsets(&[2, 3], &[1, 0])
        .expect("column-major storage")
        .collect();
    assert_eq!(
        column_major,
        [0, 2, 4, 1, 3, 5],
        "the offsets in canonical order"
    );
}
