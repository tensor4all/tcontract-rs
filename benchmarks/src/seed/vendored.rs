//! The seed package's files, vendored verbatim.
//!
//! [`SEED_DIR`] holds byte-for-byte copies of four files of the corpus
//! repository at one recorded commit: the runtime manifest, the golden
//! fixture, the call realizations and the generator contract (the anchor
//! bundle and the provenance evidence are not among them: they are external
//! evidence the corpus repository owns, and stay outside git).  The
//! directory's README is the single record of that commit and of each file's
//! SHA-256; [`pins`] reads it, so no hash or commit is repeated in code.
//! `benchmarks/scripts/zqcbench_seed_sync.py` checks a corpus checkout
//! against the README and refreshes the copies.
//!
//! Nothing edits the files or rewrites their values by hand: a change to
//! the seed package is a new commit there and a refreshed copy here.

use crate::seed::sha256::{hex, sha256};

/// The directory of the vendored files, from the repository root.
pub const SEED_DIR: &str = "benchmarks/benchmarks/zqcbench/seed";

/// `zqcbench_seed_manifest.json`: the runtime contract -- the extents of
/// every system, every tensor's index domains and generator inputs, every
/// row's concrete operands and Rule 2A realization, and the reference mesh.
pub const MANIFEST: &str =
    include_str!("../../benchmarks/zqcbench/seed/zqcbench_seed_manifest.json");

/// `golden_generator.json`: the bytes the normative generator writes for
/// thirteen tensors.
pub const GOLDEN: &str = include_str!("../../benchmarks/zqcbench/seed/golden_generator.json");

/// `call_realizations.json`: what running the application's own routes said
/// of the realizations of the periodic CCSD and (T) rows -- the checks, the
/// reference mesh and the digest of the k-point table derived from it, and a
/// fixture of parents and calls.  The manifest's `momentum.record` binds the
/// bytes: their schema and SHA-256.
pub const RECORD: &str = include_str!("../../benchmarks/zqcbench/seed/call_realizations.json");

/// The file `call_realizations.json` is vendored as, which the manifest's
/// `momentum.record` names.
pub const RECORD_FILE: &str = "call_realizations.json";

/// `generator_contract.json`: the generator's normative constants -- the
/// quantile levels, the denormal floor, the Philox constants, the stream
/// label and the generator's id.
pub const CONTRACT: &str = include_str!("../../benchmarks/zqcbench/seed/generator_contract.json");

/// The README of the vendored directory.
pub const README: &str = include_str!("../../benchmarks/zqcbench/seed/README.md");

/// The vendored files by name.
const CONTENTS: [(&str, &str); 4] = [
    ("zqcbench_seed_manifest.json", MANIFEST),
    (RECORD_FILE, RECORD),
    ("golden_generator.json", GOLDEN),
    ("generator_contract.json", CONTRACT),
];

/// The `sha256  file` lines of a README, in its order.
pub fn pins_of(readme: &str) -> Vec<(&str, &str)> {
    readme
        .lines()
        .filter_map(|line| {
            let (digest, file) = line.split_once("  ")?;
            (digest.len() == 64 && digest.chars().all(|c| c.is_ascii_hexdigit()))
                .then_some((file, digest))
        })
        .collect()
}

/// The corpus commit a README names after "at commit".
pub fn source_commit_of(readme: &str) -> Result<&str, String> {
    readme
        .split("at commit `")
        .nth(1)
        .and_then(|rest| rest.split('`').next())
        .filter(|commit| commit.len() == 40 && commit.chars().all(|c| c.is_ascii_hexdigit()))
        .ok_or_else(|| "the README does not name a 40-digit source commit".to_string())
}

/// Whether the `files` are exactly the ones a README pins: each present
/// with the pinned SHA-256, none unpinned, none pinned but absent; names
/// every file that is not.  The README must name its source commit.
pub fn check_pins_of(readme: &str, files: &[(&str, &str)]) -> Result<(), String> {
    let mut problems: Vec<String> = source_commit_of(readme).err().into_iter().collect();
    let pinned = pins_of(readme);
    for &(file, text) in files {
        let actual = hex(&sha256(text.as_bytes()));
        match pinned.iter().find(|&&(name, _)| name == file) {
            Some(&(_, digest)) if digest == actual => {}
            Some(&(_, digest)) => problems.push(format!("{file} hashes to {actual}, not {digest}")),
            None => problems.push(format!("{file} is vendored but not pinned in the README")),
        }
    }
    for &(file, _) in &pinned {
        if !files.iter().any(|&(name, _)| name == file) {
            problems.push(format!("{file} is pinned but not vendored"));
        }
    }
    match problems.is_empty() {
        true => Ok(()),
        false => Err(problems.join("; ")),
    }
}

/// The `sha256  file` lines of the vendored README.
pub fn pins() -> Vec<(&'static str, &'static str)> {
    pins_of(README)
}

/// The corpus commit the vendored README names.
pub fn source_commit() -> Result<&'static str, String> {
    source_commit_of(README)
}

/// Whether the vendored files are the ones the vendored README pins.
pub fn check_pins() -> Result<(), String> {
    check_pins_of(README, &CONTENTS)
}

#[cfg(test)]
mod tests;
