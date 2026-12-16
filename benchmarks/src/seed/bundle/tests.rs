//! The anchor bundle: a directory is admitted only as the manifest indexes
//! it, and an admitted file is loaded, never regenerated.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use num_complex::Complex;

use super::*;
use crate::seed::generator::{to_le_bytes, DType};
use crate::seed::manifest::{self, Role, View};
use crate::seed::sha256::hex;
use crate::seed::vendored;

type C = Complex<f64>;

/// A directory of one test, removed however the test ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "zqcbench-seed-{}-{tag}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        Scratch(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// An index of one call (A, B and C of `corpus/case@k0`) and the bytes of
/// its three files.
struct Fixture {
    index: BundleIndex,
    contents: Vec<Vec<u8>>,
    manifest_sha256: String,
}

impl Fixture {
    fn new() -> Fixture {
        let a = to_le_bytes(&[
            C::new(1.5, -2.25),
            C::new(0.0, 3.0),
            C::new(-4.0, 0.5),
            C::new(-0.125, 0.0625),
        ]);
        let b = to_le_bytes(&[0.25f64, -0.75]);
        let c = to_le_bytes(&[C::new(6.0, 7.0); 4]);
        let file =
            |role, tensor: Option<&str>, view, file: &str, shape: &[u64], dtype, bytes: &[u8]| {
                BundleFile {
                    row: "corpus/case".to_string(),
                    site: "k0".to_string(),
                    role,
                    tensor: tensor.map(str::to_string),
                    recording: "rec@case.001".to_string(),
                    view,
                    file: file.to_string(),
                    shape: shape.to_vec(),
                    dtype,
                    bytes: bytes.len() as u64,
                    sha256: hex(&sha256(bytes)),
                    derived: None,
                }
            };
        let files = vec![
            file(
                Role::A,
                Some("t:a"),
                None,
                "case__k0__A.c128",
                &[2, 2],
                DType::C128,
                &a,
            ),
            file(
                Role::B,
                Some("t:b"),
                Some(View::Conj),
                "case__k0__B.f64",
                &[2],
                DType::F64,
                &b,
            ),
            file(
                Role::C,
                None,
                None,
                "case__call__C.c128",
                &[2, 2],
                DType::C128,
                &c,
            ),
        ];
        let index = BundleIndex {
            name: "test-bundle".to_string(),
            rule: "footprint A+B+C <= 64 MiB".to_string(),
            total_bytes: files.iter().map(|file| file.bytes).sum(),
            files,
        };
        Fixture {
            index,
            contents: vec![a, b, c],
            manifest_sha256: hex(&sha256(b"a manifest")),
        }
    }

    /// The file of `role`.
    fn file(&self, role: Role) -> &BundleFile {
        self.index
            .files
            .iter()
            .find(|file| file.role == role)
            .expect("a file of the role")
    }

    /// Writes the operands and `bundle.json` into `dir`, as the package's
    /// builder does (the index's own `files` are left out: the harness
    /// reads the manifest's).
    fn write(&self, dir: &Path) {
        std::fs::create_dir_all(dir).expect("the bundle directory");
        for (file, bytes) in self.index.files.iter().zip(&self.contents) {
            std::fs::write(dir.join(&file.file), bytes).expect("an operand file");
        }
        let index = serde_json::json!({
            "schema": BUNDLE_SCHEMA,
            "name": self.index.name,
            "rule": self.index.rule,
            "layout": manifest::BUNDLE_LAYOUT,
            "manifest": "zqcbench_seed_manifest.json",
            "manifest_sha256": self.manifest_sha256,
            "files": [],
            "total_bytes": self.index.total_bytes,
        });
        std::fs::write(dir.join("bundle.json"), format!("{index}\n")).expect("bundle.json");
    }

    fn verify(&self, dir: &Path) -> Result<AnchorBundle, SeedError> {
        AnchorBundle::verify(dir, &self.index, &self.manifest_sha256)
    }
}

/// Writes a bundle into a fresh directory, runs `tamper` on it, and returns
/// its refusal: a bundle error, for whatever was done to the directory.
fn refusal(tag: &str, tamper: impl FnOnce(&Fixture, &Path)) -> SeedError {
    let fixture = Fixture::new();
    let scratch = Scratch::new(tag);
    fixture.write(scratch.path());
    tamper(&fixture, scratch.path());
    let error = fixture.verify(scratch.path()).expect_err(tag);
    assert!(matches!(error, SeedError::Bundle(_)), "{error}");
    error
}

#[test]
fn the_indexed_directory_is_admitted_and_its_files_load() {
    let fixture = Fixture::new();
    let scratch = Scratch::new("admitted");
    fixture.write(scratch.path());
    // The builder's other companion is allowed beside the operands.
    std::fs::write(scratch.file("validation.json"), "{\"passed\": true}").expect("validation.json");
    let bundle = fixture.verify(scratch.path()).expect("the bundle");
    assert_eq!(bundle.dir(), scratch.path());
    assert_eq!(bundle.index().files.len(), 3);
    assert_eq!(bundle.index().total_bytes, 64 + 16 + 64);
    for (file, bytes) in fixture.index.files.iter().zip(&fixture.contents) {
        assert_eq!(bundle.load(file).expect("the file loads"), *bytes);
    }
    let a = bundle
        .load_values::<C>(fixture.file(Role::A))
        .expect("complex128");
    assert_eq!(to_le_bytes(&a), fixture.contents[0]);
    // A float64 file gives real elements of the complex type: a row that
    // mixes the two storages reads one element type.
    let b = bundle
        .load_values::<C>(fixture.file(Role::B))
        .expect("float64");
    assert_eq!(b, [C::new(0.25, 0.0), C::new(-0.75, 0.0)]);
    assert_eq!(
        bundle.load_values::<f64>(fixture.file(Role::B)).unwrap(),
        [0.25, -0.75]
    );
}

#[test]
fn every_problem_of_a_directory_is_named() {
    let fixture = Fixture::new();
    let scratch = Scratch::new("problems");
    fixture.write(scratch.path());
    let a = fixture.file(Role::A).file.clone();
    let b = fixture.file(Role::B).file.clone();
    let pinned = fixture.file(Role::A).sha256.clone();
    std::fs::remove_file(scratch.file(&b)).unwrap();
    let mut altered = fixture.contents[0].clone();
    altered[7] ^= 0x80;
    std::fs::write(scratch.file(&a), &altered).unwrap();
    std::fs::write(scratch.file("extra.bin"), [0u8; 4]).unwrap();
    let error = fixture
        .verify(scratch.path())
        .expect_err("three problems")
        .to_string();
    assert!(
        error.contains(&format!(
            "{} is not the anchor bundle:",
            scratch.path().display()
        )),
        "{error}"
    );
    for expected in [
        format!("{b} is missing"),
        format!("{a} hashes to {}, not {pinned}", hex(&sha256(&altered))),
        "extra.bin is not in the manifest's index".to_string(),
    ] {
        assert!(error.contains(&expected), "{error}");
    }
}

#[test]
fn a_file_of_another_size_is_refused() {
    for (tag, len, expected) in [
        (
            "truncated",
            63usize,
            "case__k0__A.c128 holds 63 bytes, not 64",
        ),
        ("longer", 72, "case__k0__A.c128 holds 72 bytes, not 64"),
    ] {
        let error = refusal(tag, |fixture, dir| {
            let mut bytes = fixture.contents[0].clone();
            bytes.resize(len, 0);
            std::fs::write(dir.join(&fixture.file(Role::A).file), bytes).unwrap();
        });
        assert!(error.to_string().contains(expected), "{error}");
    }
}

#[test]
fn a_file_that_is_altered_is_refused() {
    let pinned = Fixture::new().file(Role::A).sha256.clone();
    let mut altered = String::new();
    let error = refusal("altered", |fixture, dir| {
        let mut bytes = fixture.contents[0].clone();
        // The sign bit of the first element's real part.
        bytes[7] ^= 0x80;
        std::fs::write(dir.join(&fixture.file(Role::A).file), &bytes).unwrap();
        altered.clone_from(&hex(&sha256(&bytes)));
    });
    assert!(
        error.to_string().contains(&format!(
            "case__k0__A.c128 hashes to {altered}, not {pinned}"
        )),
        "{error}"
    );
}

#[test]
fn a_missing_swapped_or_non_file_entry_is_refused() {
    let error = refusal("missing", |fixture, dir| {
        std::fs::remove_file(dir.join(&fixture.file(Role::B).file)).unwrap();
    });
    assert!(
        error.to_string().contains("case__k0__B.f64 is missing"),
        "{error}"
    );

    let error = refusal("extra", |_, dir| {
        std::fs::write(dir.join("extra.bin"), [0u8; 4]).unwrap();
    });
    assert!(
        error
            .to_string()
            .contains("extra.bin is not in the manifest's index"),
        "{error}"
    );

    let error = refusal("directory", |fixture, dir| {
        let path = dir.join(&fixture.file(Role::B).file);
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
    });
    assert!(
        error.to_string().contains("case__k0__B.f64 is not a file"),
        "{error}"
    );

    // B's bytes under A's name.
    let error = refusal("swapped", |fixture, dir| {
        std::fs::rename(dir.join(&fixture.file(Role::A).file), dir.join("aside")).unwrap();
        std::fs::rename(
            dir.join(&fixture.file(Role::B).file),
            dir.join(&fixture.file(Role::A).file),
        )
        .unwrap();
    });
    let text = error.to_string();
    for expected in [
        "case__k0__B.f64 is missing",
        "case__k0__A.c128 holds 16 bytes, not 64",
        "aside is not in the manifest's index",
    ] {
        assert!(text.contains(expected), "{text}");
    }
}

#[test]
fn an_index_of_another_manifest_or_bundle_is_refused() {
    let fixture = Fixture::new();
    let scratch = Scratch::new("index");
    fixture.write(scratch.path());
    let other_manifest = hex(&sha256(b"another manifest"));
    let error = AnchorBundle::verify(scratch.path(), &fixture.index, &other_manifest)
        .expect_err("another manifest")
        .to_string();
    assert!(
        error.contains(&format!(
            "bundle.json names the manifest {}, but the index was read from {other_manifest}",
            fixture.manifest_sha256
        )),
        "{error}"
    );
    let index = BundleIndex {
        name: "another-bundle".to_string(),
        ..fixture.index.clone()
    };
    let error = AnchorBundle::verify(scratch.path(), &index, &fixture.manifest_sha256)
        .expect_err("another bundle")
        .to_string();
    assert!(
        error.contains(
            "bundle.json is the index of bundle test-bundle, but the manifest's is another-bundle"
        ),
        "{error}"
    );
}

#[test]
fn a_directory_without_the_bundle_index_is_refused() {
    for (tag, index, expected) in [
        ("no-index", None, "bundle.json cannot be read"),
        ("not-json", Some("{"), "bundle.json is not a bundle index"),
        (
            "no-schema",
            Some("{\"schema\": \"other\"}"),
            "bundle.json is not a bundle index",
        ),
    ] {
        let error = refusal(tag, |_, dir| {
            std::fs::remove_file(dir.join("bundle.json")).unwrap();
            if let Some(index) = index {
                std::fs::write(dir.join("bundle.json"), index).unwrap();
            }
        });
        assert!(error.to_string().contains(expected), "{tag}: {error}");
    }
    let error = refusal("schema", |_, dir| {
        let text = std::fs::read_to_string(dir.join("bundle.json")).unwrap();
        std::fs::write(
            dir.join("bundle.json"),
            text.replace(BUNDLE_SCHEMA, "zqcbench-anchor-bundle/2"),
        )
        .unwrap();
    });
    assert!(
        error.to_string().contains(
            "bundle.json has schema zqcbench-anchor-bundle/2, not zqcbench-anchor-bundle/1"
        ),
        "{error}"
    );
}

#[test]
fn a_missing_directory_is_refused() {
    let fixture = Fixture::new();
    let absent = Scratch::new("absent");
    std::fs::remove_dir(absent.path()).unwrap();
    let error = fixture.verify(absent.path()).expect_err("no directory");
    assert!(
        error.to_string().contains(&format!(
            "{} is not the anchor bundle",
            absent.path().display()
        )),
        "{error}"
    );
    assert!(error.to_string().contains("cannot be read"), "{error}");
}

#[test]
fn a_file_changed_after_verification_is_not_loaded() {
    let fixture = Fixture::new();
    let scratch = Scratch::new("changed");
    fixture.write(scratch.path());
    let bundle = fixture.verify(scratch.path()).expect("the bundle");
    let a = fixture.file(Role::A);
    assert!(bundle.load(a).is_ok());
    let mut bytes = fixture.contents[0].clone();
    bytes[7] ^= 0x80;
    std::fs::write(scratch.file(&a.file), &bytes).unwrap();
    let error = bundle.load(a).expect_err("altered since").to_string();
    assert!(
        error.contains("case__k0__A.c128 does not hold the indexed operand"),
        "{error}"
    );
    std::fs::write(scratch.file(&a.file), &bytes[..32]).unwrap();
    assert!(bundle.load(a).is_err());
}

/// The real anchor bundle, when `ZQCBENCH_ANCHOR_BUNDLE` names its
/// directory.
fn real_bundle() -> Option<AnchorBundle> {
    let dir = PathBuf::from(std::env::var_os("ZQCBENCH_ANCHOR_BUNDLE")?);
    let manifest = manifest::SeedManifest::vendored().expect("the vendored manifest");
    let manifest_sha256 = hex(&sha256(vendored::MANIFEST.as_bytes()));
    Some(
        AnchorBundle::verify(&dir, &manifest.bundle, &manifest_sha256)
            .unwrap_or_else(|error| panic!("{}: {error}", dir.display())),
    )
}

#[test]
fn the_anchor_bundle_is_the_manifest_s() {
    let Some(bundle) = real_bundle() else {
        eprintln!("ZQCBENCH_ANCHOR_BUNDLE is not set: the real bundle was not verified");
        return;
    };
    let index = bundle.index();
    assert_eq!(index.name, "zqcbench-seed-v1");
    assert_eq!(index.files.len(), 37);
    assert_eq!(index.total_bytes, 159_054_256);
    let mut bytes = 0;
    for file in &index.files {
        let loaded = bundle.load(file).expect("every indexed file loads");
        assert_eq!(loaded.len() as u64, file.bytes);
        bytes += file.bytes;
    }
    assert_eq!(bytes, index.total_bytes);

    // The alias row: A and B are one array and its conjugate view, so the
    // two files hold the same bytes. The row's canonical call is `k0`; its
    // recorded `k1` site is retired and owns no anchor file.
    let row = "pbc_r_ri_gdf_hf_corpus/exchange.matrix";
    let files: Vec<&BundleFile> = index.files_of(row, Some("k0")).collect();
    assert_eq!(files.len(), 3);
    let a = files.iter().find(|file| file.role == Role::A).expect("A");
    let b = files.iter().find(|file| file.role == Role::B).expect("B");
    assert_eq!(b.view, Some(View::Conj));
    assert_eq!(a.tensor, b.tensor);
    assert_eq!(bundle.load(a).unwrap(), bundle.load(b).unwrap());
    // A recorded complex tensor: the conjugate is another array.
    let values: Vec<C> = bundle.load_values(a).unwrap();
    assert_eq!(values.len(), a.shape.iter().product::<u64>() as usize);
    assert!(values.iter().any(|value| value.im != 0.0));
    assert_eq!(
        index.files_of(row, Some("k1")).count(),
        0,
        "a retired site owns no anchor file"
    );
}
