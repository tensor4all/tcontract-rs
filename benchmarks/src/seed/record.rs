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
//! bench-side glue: it re-exports the reader's types the tests use, builds
//! the explicit [`RecordContext`] from the manifest and the compiled-in
//! corpus -- the mesh's kconserv digest is derived here, with the bench's
//! own k-point module -- and passes the SHA-256 callback through.  The
//! `zqcbench` binary's tests read the same fixture through this module;
//! there is no second copy of the reader.

use crate::seed;
use crate::seed::manifest::SeedManifest;
use crate::seed::momentum::Mesh;
use crate::seed::static_corpus as statics;
use crate::seed::SeedError;
use tcontract_testkit::zqcbench;

pub use zqcbench::{Call, Fixture, Record, System, CORPUS_REPOSITORY, FIXTURE_ENV, SCHEMA};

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
        // The digest of the k-point table the manifest's mesh gives, derived
        // here rather than copied from the record: the reader holds the
        // record's pinned digest to this independent derivation.
        reference_kconserv_sha256: momentum.mesh.digest().map_err(|error| error.to_string()),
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

/// Whether `text` is the record the manifest's `momentum.record` binds, and
/// the record the manifest's mesh and rows name.  The reader's own words.
pub fn check_record(manifest: &SeedManifest, text: &str) -> Result<Record, String> {
    zqcbench::check_record(&context_of(manifest), text, sha256_hex)
}

/// The fixture, read once per process from where [`FIXTURE_ENV`] names it,
/// held to the manifest's binding and whole.
pub fn external() -> &'static Fixture {
    zqcbench::external_with(&context_of(SeedManifest::corpus()), sha256_hex)
}

/// The record's bytes, as the corpus wrote them.
pub fn record_text() -> &'static str {
    &external().text
}

/// [`zqcbench::Fixture::open`] with the manifest's context: the digest,
/// schema, passed flag, reference mesh with the kconserv digest derived
/// from it, realized and stated row sets and call table, and the fixture
/// whole; every refusal names how to get the record.
pub fn open_fixture(
    path: Option<&std::path::Path>,
    manifest: &SeedManifest,
) -> Result<Fixture, SeedError> {
    zqcbench::Fixture::open(path, &context_of(manifest), sha256_hex).map_err(SeedError::Manifest)
}

/// A fixture system's mesh, as the bench's k-point module holds one.  This
/// is where a fixture system's mesh is checked: [`Mesh::new`] refuses one
/// that is not three positive extents or whose k-point count does not fit a
/// `usize`, and the mesh must hold the `nk` k-points the system names.
/// Every refusal names the system; the size mismatch names its actual and
/// expected k-point counts.
///
/// # Errors
///
/// [`SeedError::Manifest`] with the message above.
pub fn system_mesh(system: &System) -> Result<Mesh, SeedError> {
    let mesh = Mesh::new(&system.mesh).map_err(|error| {
        SeedError::Manifest(format!("{}: mesh {:?} {error}", system.name, system.mesh))
    })?;
    if mesh.nk() != system.nk {
        return Err(SeedError::Manifest(format!(
            "{}: mesh {:?} has {} k-points, not {}",
            system.name,
            system.mesh,
            mesh.nk(),
            system.nk
        )));
    }
    Ok(mesh)
}
