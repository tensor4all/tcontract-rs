//! The seed package's files, vendored verbatim.
//!
//! Two files of the corpus repository at one recorded commit are copied byte
//! for byte: the golden fixture and the generator contract.  The call
//! realizations are bound by pin and kept by the corpus repository (the tests
//! read them from a checkout of that commit; the harness vendors no copy).
//! The anchor bundle and the provenance evidence are not among them: they
//! are external evidence the corpus repository owns, and stay outside git;
//! the runtime manifest is not vendored at all -- [`crate::seed::static_corpus`]
//! is generated Rust from it.  The directory's README is the single record of
//! that commit and of each file's SHA-256; [`pins`] reads it, so no hash or
//! commit is repeated in code.  `benchmarks/scripts/zqcbench_seed_sync.py`
//! checks a corpus checkout against the README, refreshes the copies and
//! regenerates the static corpus.
//!
//! Nothing edits the files or rewrites their values by hand: a change to
//! the seed package is a new commit there and a refreshed copy here.

use crate::seed::sha256::{hex, sha256};
use crate::seed::static_corpus as statics;

/// `golden_generator.json`: the bytes the normative generator writes for
/// thirteen tensors.
pub const GOLDEN: &str = include_str!("../../benchmarks/zqcbench/seed/golden_generator.json");

/// The name `call_realizations.json` has in the corpus, which the manifest's
/// `momentum.record` binds.  Its bytes are a test fixture the corpus keeps
/// (the `record` module, `#[cfg(test)]`), not runtime data and not vendored.
pub const RECORD_FILE: &str = "call_realizations.json";

/// `generator_contract.json`: the generator's normative constants -- the
/// quantile levels, the denormal floor, the Philox constants, the stream
/// label and the generator's id.
pub const CONTRACT: &str = include_str!("../../benchmarks/zqcbench/seed/generator_contract.json");

/// The README of the vendored directory.
pub const README: &str = include_str!("../../benchmarks/zqcbench/seed/README.md");

/// The file the golden fixture is vendored as.
pub const GOLDEN_FILE: &str = "golden_generator.json";
/// The file the generator contract is vendored as.
pub const CONTRACT_FILE: &str = "generator_contract.json";

/// The embedded files by name, with their bytes.  The call realizations are
/// NOT here: they are a test fixture the normal binary neither embeds nor
/// reads (the `record` module, `#[cfg(test)]`); their pin is checked
/// against the static binding only ([`check_pins`]).
fn embedded() -> [(&'static str, &'static str); 2] {
    [(GOLDEN_FILE, GOLDEN), (CONTRACT_FILE, CONTRACT)]
}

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
/// every file that is not.  The README must name its source commit.  The
/// strict full check; the normal binary uses [`check_pins`], which never
/// opens the record fixture.
#[cfg(test)]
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

/// Whether the vendored files are the ones the vendored README pins, as far
/// as the normal binary can check without the record fixture: the two
/// embedded files byte for byte, the source commit, the pin set exactly the
/// three names, and the record's pin the digest the corpus's
/// `momentum.record` binds.  The fixture bytes themselves are checked by the
/// tests (`check_pins_full`, `#[cfg(test)]`).
pub fn check_pins() -> Result<(), String> {
    check_pins_without_record(README, statics::MOMENTUM_RECORD.sha256)
}

/// The check of [`check_pins`], over a given README and a given binding
/// digest, so the negative directions are testable.
fn check_pins_without_record(readme: &str, record_binding_sha256: &str) -> Result<(), String> {
    let mut problems: Vec<String> = source_commit_of(readme).err().into_iter().collect();
    let pinned = pins_of(readme);
    let expected = {
        let mut names = [RECORD_FILE, GOLDEN_FILE, CONTRACT_FILE];
        names.sort_unstable();
        names
    };
    let mut pinned_names: Vec<&str> = pinned.iter().map(|(file, _)| *file).collect();
    pinned_names.sort_unstable();
    if pinned_names != expected {
        problems.push(format!(
            "the README pins {pinned_names:?}, not {expected:?}"
        ));
    }
    for (name, text) in embedded() {
        let actual = hex(&sha256(text.as_bytes()));
        match pinned.iter().find(|(file, _)| *file == name) {
            Some((_, digest)) if *digest == actual => {}
            Some((_, digest)) => problems.push(format!("{name} hashes to {actual}, not {digest}")),
            None => problems.push(format!("{name} is vendored but not pinned in the README")),
        }
    }
    match pinned.iter().find(|(file, _)| *file == RECORD_FILE) {
        Some((_, digest)) if *digest == record_binding_sha256 => {}
        Some((_, digest)) => problems.push(format!(
            "{RECORD_FILE} is pinned as {digest}, not the digest the corpus binds \
             ({record_binding_sha256})"
        )),
        None => problems.push(format!(
            "{RECORD_FILE} is not pinned; the corpus binds its bytes at \
             {record_binding_sha256}"
        )),
    }
    match problems.is_empty() {
        true => Ok(()),
        false => Err(problems.join("; ")),
    }
}

/// The strict full check for the tests: all three bound files byte for
/// byte, the record fixture read from the corpus checkout (`record_text`).
#[cfg(test)]
pub(crate) fn check_pins_full() -> Result<(), String> {
    check_pins_of(
        README,
        &[
            (RECORD_FILE, crate::seed::record::record_text()),
            (GOLDEN_FILE, GOLDEN),
            (CONTRACT_FILE, CONTRACT),
        ],
    )
}

#[cfg(test)]
mod tests;
