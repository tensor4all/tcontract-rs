//! The anchor bundle: the real operands of the anchor rows, kept outside
//! git.
//!
//! The manifest indexes the bundle ([`crate::seed::manifest::BundleIndex`]):
//! one file per real operand of one call of an anchor row, in the bundle's
//! canonical layout.  [`AnchorBundle::verify`] admits a directory only when
//! every indexed file is present with its indexed size and SHA-256 and
//! nothing else is in it; a file is then loaded, never regenerated
//! ([`AnchorBundle::load`]), and hashed again on the way in.
//!
//! A file holds its operand's *tensor*: when an application recorded an
//! operand as the conjugate of a tensor it also recorded elsewhere, the
//! bundle stores the tensor, and the row's `view: "conj"` says that the
//! harness takes the conjugate as a view.  An alias row therefore hands the
//! engine one array for both operands.

use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::seed::generator::{from_le_bytes, SeedElem};
use crate::seed::manifest::{BundleFile, BundleIndex};
use crate::seed::sha256::{hex, sha256, Sha256};
use crate::seed::SeedError;

/// The files the bundle's builder writes beside the operands.
pub const COMPANIONS: [&str; 2] = ["bundle.json", "validation.json"];

/// The schema line of the bundle's `bundle.json`.
pub const BUNDLE_SCHEMA: &str = "zqcbench-anchor-bundle/1";

/// An anchor bundle whose directory was verified against a manifest's
/// index.
#[derive(Debug)]
pub struct AnchorBundle {
    dir: PathBuf,
    index: BundleIndex,
}

/// The head of `bundle.json`.
#[derive(Deserialize)]
struct BundleHeader {
    schema: String,
    name: String,
    manifest_sha256: String,
}

impl AnchorBundle {
    /// Verifies `dir` against `index` and the SHA-256 of the manifest the
    /// index was read from.
    ///
    /// Every indexed file must be there with its size and its SHA-256; no
    /// other file may be ([`COMPANIONS`] excepted), and `bundle.json` must
    /// name the same manifest.  A refusal names every problem.
    pub fn verify(
        dir: &Path,
        index: &BundleIndex,
        manifest_sha256: &str,
    ) -> Result<AnchorBundle, SeedError> {
        let entries = std::fs::read_dir(dir)
            .map_err(|error| refusal(dir, &[format!("cannot be read: {error}")]))?;
        let present: BTreeSet<String> = entries
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        let mut problems = Vec::new();
        let mut expected: BTreeSet<String> = BTreeSet::new();
        for file in &index.files {
            expected.insert(file.file.clone());
            let path = dir.join(&file.file);
            let Ok(meta) = std::fs::metadata(&path) else {
                problems.push(format!("{} is missing", file.file));
                continue;
            };
            if !meta.is_file() {
                problems.push(format!("{} is not a file", file.file));
            } else if meta.len() != file.bytes {
                problems.push(format!(
                    "{} holds {} bytes, not {}",
                    file.file,
                    meta.len(),
                    file.bytes
                ));
            }
            match sha256_of(&path) {
                Ok(digest) if digest == file.sha256 => {}
                Ok(digest) => problems.push(format!(
                    "{} hashes to {digest}, not {}",
                    file.file, file.sha256
                )),
                Err(error) => problems.push(format!("{} cannot be read: {error}", file.file)),
            }
        }
        for name in present.difference(&expected) {
            if !COMPANIONS.contains(&name.as_str()) {
                problems.push(format!("{name} is not in the manifest's index"));
            }
        }
        match std::fs::read_to_string(dir.join(COMPANIONS[0])).map_err(|error| error.to_string()) {
            Err(error) => problems.push(format!("{} cannot be read: {error}", COMPANIONS[0])),
            Ok(text) => match serde_json::from_str::<BundleHeader>(&text) {
                Ok(header) => {
                    if header.schema != BUNDLE_SCHEMA {
                        problems.push(format!(
                            "{} has schema {}, not {BUNDLE_SCHEMA}",
                            COMPANIONS[0], header.schema
                        ));
                    }
                    if header.name != index.name {
                        problems.push(format!(
                            "{} is the index of bundle {}, but the manifest's is {}",
                            COMPANIONS[0], header.name, index.name
                        ));
                    }
                    if header.manifest_sha256 != manifest_sha256 {
                        problems.push(format!(
                            "{} names the manifest {}, but the index was read from {}",
                            COMPANIONS[0], header.manifest_sha256, manifest_sha256
                        ));
                    }
                }
                Err(error) => {
                    problems.push(format!("{} is not a bundle index: {error}", COMPANIONS[0]))
                }
            },
        }
        if !problems.is_empty() {
            return Err(refusal(dir, &problems));
        }
        Ok(AnchorBundle {
            dir: dir.to_path_buf(),
            index: BundleIndex {
                name: index.name.clone(),
                rule: index.rule.clone(),
                total_bytes: index.total_bytes,
                files: index.files.clone(),
            },
        })
    }

    /// The bundle's directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Its index, as verified.
    pub fn index(&self) -> &BundleIndex {
        &self.index
    }

    /// The operand bytes of an indexed file, hashed again as they are read.
    pub fn load(&self, file: &BundleFile) -> Result<Vec<u8>, SeedError> {
        let bytes = std::fs::read(self.dir.join(&file.file))
            .map_err(|error| SeedError::Bundle(format!("{} cannot be read: {error}", file.file)))?;
        let digest = hex(&sha256(&bytes));
        if bytes.len() as u64 != file.bytes || digest != file.sha256 {
            return Err(SeedError::Bundle(format!(
                "{} does not hold the indexed operand: {} bytes, hash {digest}",
                file.file,
                bytes.len()
            )));
        }
        Ok(bytes)
    }

    /// The operand of an indexed file as elements: a float64 file gives
    /// real elements of `T`, as a row that mixes the two storages needs.
    pub fn load_values<T: SeedElem>(&self, file: &BundleFile) -> Result<Vec<T>, SeedError> {
        let bytes = self.load(file)?;
        let elements: u64 = file.shape.iter().product();
        from_le_bytes(&bytes, file.dtype, elements as usize)
    }
}

/// The refusal of a directory that is not the bundle.
fn refusal(dir: &Path, problems: &[String]) -> SeedError {
    SeedError::Bundle(format!(
        "{} is not the anchor bundle:\n  {}",
        dir.display(),
        problems.join("\n  ")
    ))
}

/// The SHA-256 of a file, read in pieces.
fn sha256_of(path: &Path) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            return Ok(hex(&hash.finish()));
        }
        hash.update(&buffer[..read]);
    }
}

#[cfg(test)]
mod tests;
