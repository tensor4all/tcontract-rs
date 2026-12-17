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
//! This module is a test fixture: the corpus repository keeps the record
//! (`call_realizations.json`), and the harness does not vendor a copy.  The
//! fixture's bytes are what the corpus's `momentum.record` binds (file,
//! schema, SHA-256); the tests read them from the checkout of the bound
//! corpus commit that [`FIXTURE_ENV`] names, held to that binding, its mesh
//! and its rows before any test looks at them.  The normal release binary
//! embeds none of the fixture: the runtime states the binding and checks it
//! against the README's pin.
//!
//! [`Record::parse`] reads a record and refuses one that did not pass.
//! [`Fixture::open`] reads the record the binding names, checking it whole.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::Deserialize;

use super::seed::manifest::SeedManifest;
use super::seed::momentum::Mesh;
use super::seed::sha256::{hex, sha256};
use super::seed::static_corpus as statics;
use super::seed::{vendored, SeedError};

/// The environment variable naming the record: `corpus/seed_generator/call_realizations.json`
/// of a checkout of [`CORPUS_REPOSITORY`] at the commit the harness binds.
pub const FIXTURE_ENV: &str = "ZQCBENCH_CALL_REALIZATIONS";

/// The repository that keeps the record.
pub const CORPUS_REPOSITORY: &str = "https://github.com/chenningyuan/tcontract-qcbench";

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

/// The fixture systems, in the record's order: the captured calls each holds,
/// the calls of them that hold their operands and output, and the parents.
pub const SYSTEMS: [(&str, usize, usize, usize); 2] =
    [("ccsd-nk2", 17, 17, 12), ("he2-112", 528, 3, 5)];

/// The record's bytes and the record, held to the binding of the corpus the
/// harness compiles in.
#[derive(Debug)]
pub struct Fixture {
    pub text: String,
    pub record: Record,
}

impl Fixture {
    /// The record at `path`, held to the binding of `manifest`: its digest,
    /// schema, passed flag, reference mesh, kconserv digest, realized and
    /// stated row sets and call table, and its fixture whole.
    ///
    /// # Errors
    ///
    /// [`SeedError::Manifest`], saying how to get the record, when `path` is
    /// `None`, cannot be read, or is not the bound, whole record.
    pub fn open(path: Option<&Path>, manifest: &SeedManifest) -> Result<Fixture, SeedError> {
        let Some(path) = path else {
            return Err(remedy(format!("{FIXTURE_ENV} is not set")));
        };
        let text = std::fs::read_to_string(path)
            .map_err(|error| remedy(format!("{}: {error}", path.display())))?;
        let record = check_record(manifest, &text)
            .map_err(|problem| remedy(format!("{}: {problem}", path.display())))?;
        complete(&record).map_err(SeedError::Manifest)?;
        Ok(Fixture { text, record })
    }
}

/// Whether `text` is the record the manifest's `momentum.record` binds, and
/// the record the manifest's mesh and rows name: it is the bytes of the
/// digest the binding names, of the schema the binding names;
/// [`Record::parse`] reads it only if it passed; its reference mesh is the
/// manifest's, with the manifest's k-point count and Gamma point, and its
/// pinned kconserv digest is what the mesh gives; and it realizes and states
/// exactly the manifest's rows, every realized row of the two CCSD corpora
/// counted by the record's own call table.  The record, on success.
///
/// # Errors
///
/// A word of what the binding or the record contradicts.
pub fn check_record(manifest: &SeedManifest, text: &str) -> Result<Record, String> {
    let binding = &manifest.momentum.record;
    let prefix = |problem: String| format!("momentum.record {}: {problem}", binding.file);
    if binding.file != vendored::RECORD_FILE {
        return Err(prefix(format!(
            "names {:?}, not the corpus's {:?}",
            binding.file,
            vendored::RECORD_FILE
        )));
    }
    let digest = hex(&sha256(text.as_bytes()));
    if digest != binding.sha256 {
        return Err(prefix(format!(
            "the record hashes to {digest}, not {}",
            binding.sha256
        )));
    }
    let record = Record::parse(text).map_err(|error| prefix(error.to_string()))?;
    let momentum = &manifest.momentum;
    // The table the mesh gives, hashed: the record pins it, the manifest
    // derives it.  A mesh whose table cannot be enumerated checks nothing.
    let kconserv = match momentum.mesh.digest() {
        Ok(kconserv) => kconserv,
        Err(error) => return Err(prefix(format!("the manifest's mesh {error}"))),
    };
    let problems: Vec<String> = [
        (record.schema != binding.schema)
            .then(|| format!("its schema is {}, not {}", record.schema, binding.schema)),
        (record.reference_mesh.mesh != momentum.mesh.as_slice()
            || record.reference_mesh.nk != momentum.nk()
            || record.reference_mesh.gamma_index != momentum.gamma_index)
            .then(|| "its reference mesh is not the manifest's".to_string()),
        (record.reference_mesh.kconserv_sha256 != kconserv).then(|| {
            format!(
                "it pins kconserv of the reference mesh as {}, where the mesh gives \
                 {kconserv}",
                record.reference_mesh.kconserv_sha256
            )
        }),
    ]
    .into_iter()
    .flatten()
    .collect();
    if !problems.is_empty() {
        return Err(prefix(problems.join("; ")));
    }
    // As sets: the record lists the rows by name, the manifest in the
    // registry's order.
    let sorted = |mut names: Vec<String>| {
        names.sort();
        names
    };
    let with_status = |realized: bool| {
        let mut names: Vec<String> = manifest
            .rows
            .iter()
            .filter(|row| {
                if realized {
                    row.is_realized()
                } else {
                    row.is_plan_only()
                }
            })
            .map(|row| row.name().to_string())
            .collect();
        names.sort();
        names
    };
    let mut problems = Vec::new();
    let realized = with_status(true);
    if realized != sorted(record.realized.clone()) {
        problems.push(format!(
            "it realizes {:?}, the manifest {:?}",
            record.realized, realized
        ));
    }
    let stated = with_status(false);
    let record_stated: Vec<String> =
        sorted(record.plan_only.iter().map(|row| row.row.clone()).collect());
    if stated != record_stated {
        problems.push(format!(
            "it states {:?}, the manifest {:?}",
            record_stated, stated
        ));
    }
    // The route's outer-call counts are the record's own words: the manifest
    // asks only that every realized row of the two CCSD corpora is counted
    // by them.
    for row in manifest.rows.iter().filter(|row| row.is_realized()) {
        let name = row.name();
        let (corpus, case) = name.split_once('/').expect("`corpus/case`");
        let counted = match corpus {
            "pbc_rccsd_corpus" => record.calls.ccsd.get(case),
            "pbc_rccsd_t_corpus" => record.calls.triples.get(case),
            _ => continue,
        };
        if counted.is_none() {
            problems.push(format!("its call table does not count {corpus}/{case}"));
        }
    }
    match problems.is_empty() {
        true => Ok(record),
        false => Err(prefix(problems.join("\n"))),
    }
}

/// Whether the record's fixture is whole: [`SYSTEMS`], in the record's order,
/// each with its captured calls, with the calls that hold their operands and
/// output (and none that hold part of them), and with parents whose values
/// are their extents' elements.
fn complete(record: &Record) -> Result<(), String> {
    let mut problems = Vec::new();
    if record.fixture.len() != SYSTEMS.len() {
        problems.push(format!(
            "its fixture holds {} system(s), not {}",
            record.fixture.len(),
            SYSTEMS.len()
        ));
    }
    for (system, &(name, calls, held, parents)) in record.fixture.iter().zip(&SYSTEMS) {
        if system.name != name {
            problems.push(format!(
                "its fixture system is {:?}, not {name:?}",
                system.name
            ));
        }
        let all = system
            .calls
            .iter()
            .filter(|c| c.a.is_some() && c.b.is_some() && c.c.is_some())
            .count();
        let any = system
            .calls
            .iter()
            .filter(|c| c.a.is_some() || c.b.is_some() || c.c.is_some())
            .count();
        let whole = system
            .tensors
            .values()
            .filter(|p| p.values.len() == 2 * p.extents.iter().product::<u64>() as usize)
            .count();
        for (what, is, wanted) in [
            ("captured calls", system.calls.len(), calls),
            ("calls with their operands and output", all, held),
            ("calls with part of them", any - all, 0),
            ("whole parents", whole, parents),
        ] {
            if is != wanted {
                problems.push(format!("{name}: {is} {what}, not {wanted}"));
            }
        }
    }
    match problems.is_empty() {
        true => Ok(()),
        false => Err(format!("its fixture is not whole: {}", problems.join("; "))),
    }
}

/// `problem`, and how to get the record.
fn remedy(problem: impl std::fmt::Display) -> SeedError {
    let binding = &statics::MOMENTUM_RECORD;
    SeedError::Manifest(format!(
        "{problem}\n\
         the Rule 2A conformance tests read {file} of {repository} at commit {commit} -- the corpus \
         this harness binds it by (SHA-256 {digest}): nothing is skipped without it. To get it:\n\
         \x20 git clone {repository} && git -C tcontract-qcbench checkout {commit}\n\
         \x20 {env}=$PWD/tcontract-qcbench/corpus/seed_generator/{file} cargo test -p tcontract-bench",
        file = binding.file,
        repository = CORPUS_REPOSITORY,
        commit = statics::CORPUS_SOURCE_COMMIT,
        digest = binding.sha256,
        env = FIXTURE_ENV,
    ))
}

/// The fixture, read once per process from where [`FIXTURE_ENV`] names it.
///
/// # Panics
///
/// When the fixture is not available: the conformance tests cannot run, and
/// this says how to get it.  Nothing is skipped.
pub fn external() -> &'static Fixture {
    static FIXTURE: OnceLock<Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let path = std::env::var_os(FIXTURE_ENV)
            .filter(|path| !path.is_empty())
            .map(PathBuf::from);
        Fixture::open(path.as_deref(), SeedManifest::corpus())
            .unwrap_or_else(|problem| panic!("{problem}"))
    })
}

/// The record's bytes, as the corpus wrote them.
pub fn record_text() -> &'static str {
    &external().text
}
