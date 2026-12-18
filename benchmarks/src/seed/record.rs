//! The lib's reader of the Rule 2A record (`call_realizations.json`), a test
//! fixture the corpus repository keeps: the harness does not vendor a copy.
//! The tests read it from the checkout of the bound corpus commit that
//! `ZQCBENCH_CALL_REALIZATIONS` names, held to the manifest's
//! `momentum.record` binding and whole before any test looks at it.
//!
//! The reader itself is single-owned in `tcontract-testkit::zqcbench`, and
//! this module is compiled only under the lib's `fixture` feature, which
//! the package's test targets enable through the self dev-dependency;
//! nothing of it is in a release build.  This module is the thin
//! bench-side glue: it
//! re-exports the reader's types, builds the explicit [`RecordContext`] from
//! the manifest and the compiled-in corpus, and passes the sha256/kconserv
//! callbacks through.  The `zqcbench` binary's tests re-export the same
//! reader (`benchmarks/benchmarks/zqcbench/record.rs`); there is no second
//! copy of it.

use crate::seed;
use crate::seed::manifest::SeedManifest;
use crate::seed::momentum::Mesh;
use crate::seed::static_corpus as statics;
use crate::seed::SeedError;
use tcontract_testkit::zqcbench;

pub use zqcbench::{
    Call, Calls, Fixture, Fork, Parent, Record, ReferenceMesh, Stated, System, CORPUS_REPOSITORY,
    FIXTURE_ENV, SCHEMA,
};

#[cfg(test)]
mod tests;

/// The explicit inputs the reader takes, from the manifest and the
/// compiled-in corpus.
fn context_of(manifest: &SeedManifest) -> zqcbench::RecordContext {
    let momentum = &manifest.momentum;
    zqcbench::RecordContext {
        file: momentum.record.file.clone(),
        schema: momentum.record.schema.clone(),
        record_sha256: momentum.record.sha256.clone(),
        corpus_commit: statics::CORPUS_SOURCE_COMMIT.to_string(),
        reference_mesh: momentum.mesh.as_slice().to_vec(),
        reference_nk: momentum.nk(),
        reference_gamma_index: momentum.gamma_index,
        realized_rows: manifest
            .rows
            .iter()
            .filter(|row| row.is_realized())
            .map(|row| row.name().to_string())
            .collect(),
        plan_only_rows: manifest
            .rows
            .iter()
            .filter(|row| row.is_plan_only())
            .map(|row| row.name().to_string())
            .collect(),
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    seed::sha256::hex(&seed::sha256::sha256(bytes))
}

fn kconserv_digest(mesh: &[usize]) -> Result<String, String> {
    Mesh::new(mesh)
        .map_err(|error| error.to_string())?
        .digest()
        .map_err(|error| error.to_string())
}

/// Whether `text` is the record the manifest's `momentum.record` binds, and
/// the record the manifest's mesh and rows name.  The reader's own words.
pub fn check_record(manifest: &SeedManifest, text: &str) -> Result<Record, String> {
    zqcbench::check_record(&context_of(manifest), text, sha256_hex, kconserv_digest)
}

/// The fixture, read once per process from where [`FIXTURE_ENV`] names it,
/// held to the manifest's binding and whole.
pub fn external() -> &'static Fixture {
    zqcbench::external_with(
        &context_of(SeedManifest::corpus()),
        sha256_hex,
        kconserv_digest,
    )
}

/// The record's bytes, as the corpus wrote them.
pub fn record_text() -> &'static str {
    zqcbench::record_text_with(
        &context_of(SeedManifest::corpus()),
        sha256_hex,
        kconserv_digest,
    )
}

/// [`zqcbench::Fixture::open`] with the manifest's context: the digest,
/// schema, passed flag, reference mesh, kconserv digest, realized and stated
/// row sets and call table, and the fixture whole; every refusal names how to
/// get the record.
pub fn open_fixture(
    path: Option<&std::path::Path>,
    manifest: &SeedManifest,
) -> Result<Fixture, SeedError> {
    zqcbench::Fixture::open(path, &context_of(manifest), sha256_hex, kconserv_digest)
        .map_err(SeedError::Manifest)
}

/// A fixture system's mesh, as the bench's k-point module holds one: derived
/// from the reader's checked extents.  (The reader validates three positive
/// extents and the k-point count; `Mesh::new` adds its own overflow bound.)
pub fn system_mesh(system: &System) -> Result<Mesh, SeedError> {
    let spec = system.mesh().map_err(SeedError::Manifest)?;
    Mesh::new(&spec.extents).map_err(|error| SeedError::Manifest(error.to_string()))
}
