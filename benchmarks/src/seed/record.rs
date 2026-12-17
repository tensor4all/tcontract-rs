//! `call_realizations.json`: what running the application's own routes said
//! of the realizations of the periodic CCSD and (T) rows.
//!
//! The corpus package's `verify_call_realizations.py` runs the fork's routes
//! on small systems with every binary call captured and writes this record:
//! whether every check passed, the commit of the fork it ran, the reference
//! mesh (and the digest of the k-point table derived from it), how many calls
//! the route makes of each row there, and a fixture.  The fixture holds, for
//! two of the systems, their meshes, the parent tensors as the routes formed
//! them and, for every captured call, its metadata and the SHA-256 of the
//! route's two operands; of some calls it holds the operands and the output
//! as well.  No k-point table is stored: each system names its mesh, and
//! kconserv is derived from it ([`crate::seed::momentum`]).
//!
//! The fixture is what the port of a realization is read against.  The
//! routes are not here, so a realization is checked by building each
//! captured call's operands again from the fixture's parents
//! ([`crate::seed::realize`]) and finding the route's own: equal element for
//! element where the record holds them, and of one SHA-256 where it holds
//! the digest alone.
//!
//! This module is a test fixture: the fixture's bytes (`RECORD`) are what
//! the corpus's `momentum.record` binds (file, schema, SHA-256), and the
//! corpus's `SeedManifest::check_record` (the tests) holds
//! them to that binding, its mesh and its rows.  The normal release binary
//! embeds none of the fixture: the runtime states the binding and checks it
//! against the vendored README's pin.
//!
//! [`Record::parse`] reads a record and refuses one that did not pass.
//! [`Record::vendored`] reads the vendored bytes.

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::seed::momentum::Mesh;
use crate::seed::SeedError;

/// The vendored bytes of `call_realizations.json`, the record the corpus's
/// `momentum.record` binds -- read from the vendored file where it is
/// checked out, never embedded in a binary.  A test fixture: nothing in the
/// normal binary reads it.
pub fn record_text() -> &'static str {
    use std::path::Path;
    use std::sync::OnceLock;
    static TEXT: OnceLock<String> = OnceLock::new();
    TEXT.get_or_init(|| {
        std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("benchmarks/zqcbench/seed/call_realizations.json"),
        )
        .expect("the vendored call_realizations.json")
    })
    .as_str()
}

/// The schema line of a record.
pub const SCHEMA: &str = "zqcbench-call-realizations/2";

/// The record, as the verifier wrote it.
#[derive(Debug, Deserialize)]
pub struct Record {
    pub schema: String,
    pub fork: Fork,
    pub pyscf: String,
    pub passed: bool,
    pub reference_mesh: ReferenceMesh,
    pub calls: Calls,
    /// `corpus/case` of every row the registry realizes, in its order.
    pub realized: Vec<String>,
    /// The rows the registry only states.
    pub plan_only: Vec<Stated>,
    pub fixture: Vec<System>,
}

/// The repository of the routes that were run.
#[derive(Debug, Deserialize)]
pub struct Fork {
    pub commit: String,
    pub branch: String,
}

/// The reference mesh: its extents, its size, the Gamma point, and the
/// digest of the k-point table the mesh gives.
#[derive(Debug, Deserialize)]
pub struct ReferenceMesh {
    pub nk: usize,
    pub mesh: Vec<usize>,
    pub gamma_index: usize,
    pub kconserv_sha256: String,
}

/// How many calls the route makes of each row at the reference mesh, as the
/// selection counts them.
#[derive(Debug, Deserialize)]
pub struct Calls {
    /// The calls of each realized and stated row of `pbc_rccsd_corpus`.
    pub ccsd: BTreeMap<String, u64>,
    /// The calls of each realized row of `pbc_rccsd_t_corpus`.
    pub triples: BTreeMap<String, u64>,
}

/// A row the registry only states.
#[derive(Debug, Deserialize)]
pub struct Stated {
    pub row: String,
    pub metadata: Vec<String>,
    pub reason: String,
}

/// One system the routes were run on.
#[derive(Debug, Deserialize)]
pub struct System {
    pub name: String,
    /// The mesh the system's routes ran on; kconserv is derived from it.
    pub mesh: Vec<usize>,
    pub nk: usize,
    pub o: u64,
    pub v: u64,
    /// The parents, as the routes formed them.
    pub tensors: BTreeMap<String, Parent>,
    /// Every call of a realized row the route made, in its order.
    pub calls: Vec<Call>,
}

/// A parent tensor of a fixture system: its axes, and its values as
/// `[re, im, re, im, ...]` in row-major order.
#[derive(Debug, Deserialize)]
pub struct Parent {
    pub labels: String,
    pub extents: Vec<u64>,
    pub values: Vec<f64>,
}

/// One captured call.
#[derive(Debug, Deserialize)]
pub struct Call {
    /// `corpus/case`.
    pub row: String,
    /// The k-points of the row's metadata names, in their order.
    pub metadata: Vec<u64>,
    pub equation: String,
    /// SHA-256 of the route's operand as stored: per element the real part,
    /// then the imaginary part, both little-endian binary64.
    #[serde(rename = "A_sha256")]
    pub a_sha256: String,
    #[serde(rename = "B_sha256")]
    pub b_sha256: String,
    /// The operands and the output, `[re, im, ...]`, where the record holds
    /// them.
    #[serde(rename = "A", default)]
    pub a: Option<Vec<f64>>,
    #[serde(rename = "B", default)]
    pub b: Option<Vec<f64>>,
    #[serde(rename = "C", default)]
    pub c: Option<Vec<f64>>,
}

impl Record {
    /// A record from its JSON text.
    ///
    /// # Errors
    ///
    /// [`SeedError::Manifest`] when the text is not a record of the schema
    /// this reader knows, or is one that did not pass.
    pub fn parse(text: &str) -> Result<Record, SeedError> {
        let record: Record = serde_json::from_str(text).map_err(|error| {
            SeedError::Manifest(format!("not a record of schema {SCHEMA}: {error}"))
        })?;
        if record.schema != SCHEMA {
            return Err(SeedError::Manifest(format!(
                "call_realizations.json is schema {}, not {SCHEMA}",
                record.schema
            )));
        }
        if !record.passed {
            return Err(SeedError::Manifest(
                "call_realizations.json did not pass: the realizations were not found equal to \
                 the routes' calls"
                    .to_string(),
            ));
        }
        Ok(record)
    }

    /// The vendored record: the strict full pin check (all three vendored
    /// files byte for byte, fixture included), then the bytes parsed.
    pub fn vendored() -> Result<Record, SeedError> {
        crate::seed::vendored::check_pins_full().map_err(SeedError::Manifest)?;
        Self::parse(record_text())
    }

    /// The fixture system `name`.
    pub fn system(&self, name: &str) -> Option<&System> {
        self.fixture.iter().find(|system| system.name == name)
    }
}

impl System {
    /// The mesh the system ran on, checked: three positive extents of
    /// `nk` k-points, the Gamma point at 0.
    ///
    /// # Errors
    ///
    /// [`SeedError::Manifest`] when the mesh is not three positive extents,
    /// has more k-points than a `usize` holds, or does not have `nk`
    /// k-points.
    pub fn mesh(&self) -> Result<Mesh, SeedError> {
        let mesh = Mesh::new(&self.mesh).map_err(|error| {
            SeedError::Manifest(format!("{}: mesh {:?} {error}", self.name, self.mesh))
        })?;
        if mesh.nk() != self.nk {
            return Err(SeedError::Manifest(format!(
                "{}: mesh {:?} has {} k-points, not {}",
                self.name,
                self.mesh,
                mesh.nk(),
                self.nk
            )));
        }
        Ok(mesh)
    }

    /// The calls of the row `corpus/case`, in their order.
    pub fn calls_of<'a>(&'a self, row: &'a str) -> impl Iterator<Item = &'a Call> + 'a {
        self.calls.iter().filter(move |call| call.row == row)
    }
}

#[cfg(test)]
mod tests;
