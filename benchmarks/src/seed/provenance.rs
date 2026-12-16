//! The provenance artifact (`zqcbench_seed_provenance.json`): the evidence
//! of the seed package, which a run reads for its reports only.
//!
//! The corpus's builder writes it beside the runtime manifest from one build:
//! the policies, the recordings, every tensor's full scope table and scope
//! provenance, every row's selection numbers, recording status, canonical
//! call and outer momentum, the anchor records and the coverage block.  The
//! runtime manifest is the contract the generator and the engines run on
//! ([`crate::seed::manifest`]); this reader takes from the artifact only what
//! the harness reports -- a row's recorded site (the `@tag` of a call's
//! name), its scope provenance and recording status, how many calls the
//! route makes of it, a tensor's scope provenance -- and what it checks: the
//! artifact is bound to the vendored runtime manifest by the manifest's
//! SHA-256, its rows are the manifest's, and the record of the realizations
//! is the one it names.
//!
//! Data generation reads none of this: a call's operands come from the
//! runtime manifest and the generator contract alone.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

use crate::seed::manifest::SeedManifest;
use crate::seed::record::Record;
use crate::seed::sha256::{hex, sha256};
use crate::seed::{vendored, SeedError};

/// The schema line of the provenance artifact.
pub const SCHEMA: &str = "zqcbench-seed-provenance/1";

/// The artifact, read.
#[derive(Debug, Deserialize)]
pub struct Provenance {
    pub schema: String,
    pub runtime_manifest: Binding,
    /// `corpus/case` -> what the evidence says of the row.
    pub rows: BTreeMap<String, RowRecord>,
    /// tensor id -> what the evidence says of the tensor's scope.
    pub tensors: BTreeMap<String, TensorRecord>,
    pub momentum: MomentumRecord,
    pub coverage: Coverage,
    pub anchor_bundle: AnchorSummary,
}

/// The runtime manifest the artifact is the evidence of.
#[derive(Debug, Deserialize)]
pub struct Binding {
    pub file: String,
    pub schema: String,
    pub sha256: String,
}

/// What the evidence says of one row; the numbers the runtime derives are
/// the selection's here.
#[derive(Debug, Deserialize)]
pub struct RowRecord {
    pub entry_reason: String,
    pub calls: u64,
    pub footprint_bytes: u64,
    pub peak_bytes: u64,
    pub operand_bytes: Bytes,
    pub gemm: Sides,
    pub scope_provenance: String,
    pub recording: Recording,
    pub canonical_call: CanonicalCall,
    #[serde(default)]
    pub retired_sites: Vec<serde_json::Value>,
    pub anchor: Anchor,
}

/// The bytes of A, B and C as the selection counts them.
#[derive(Debug, Deserialize)]
pub struct Bytes {
    #[serde(rename = "A")]
    pub a: u64,
    #[serde(rename = "B")]
    pub b: u64,
    #[serde(rename = "C")]
    pub c: u64,
}

/// The GEMM sides as the selection counts them.
#[derive(Debug, Deserialize)]
pub struct Sides {
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub batch: u64,
}

/// What is recorded of a row.
#[derive(Debug, Deserialize)]
pub struct Recording {
    pub status: String,
    #[serde(default)]
    pub sites: Vec<Site>,
}

/// One recorded call of a row.
#[derive(Debug, Deserialize)]
pub struct Site {
    pub tag: String,
    #[serde(default)]
    pub recording: Option<String>,
}

/// The one executable call of a row, and how its site was chosen.
#[derive(Debug, Deserialize)]
pub struct CanonicalCall {
    pub site: Option<String>,
    pub selection: String,
    pub external_momentum: String,
}

/// Whether a row is an anchor of the external bundle.
#[derive(Debug, Deserialize)]
pub struct Anchor {
    pub eligible: bool,
    pub available: bool,
    pub reason: Option<String>,
}

/// What the evidence says of one tensor's scope.
#[derive(Debug, Deserialize)]
pub struct TensorRecord {
    pub provenance: ProvenanceKind,
}

/// The grounding of a scope table.
#[derive(Debug, Deserialize)]
pub struct ProvenanceKind {
    pub kind: String,
    #[serde(default)]
    pub basis_kind: Option<String>,
    #[serde(default)]
    pub confidence: Option<String>,
}

/// The reference mesh's evidence: the record it was checked by.
#[derive(Debug, Deserialize)]
pub struct MomentumRecord {
    pub nk: usize,
    pub mesh: Vec<usize>,
    pub kconserv_sha256: String,
    pub provenance: RecordProvenance,
}

/// What the record of the realizations says of itself.
#[derive(Debug, Deserialize)]
pub struct RecordProvenance {
    pub file: String,
    pub schema: String,
    pub sha256: String,
    pub fork_commit: String,
    pub fork_branch: String,
    pub pyscf: String,
}

/// The coverage block the corpus's builder derives from its rows and
/// tensors.
#[derive(Debug, Deserialize)]
pub struct Coverage {
    pub rows: usize,
    pub rows_by_provenance: BTreeMap<String, usize>,
    pub rows_by_recording: BTreeMap<String, usize>,
    pub tensors: usize,
    pub anchor_rows: usize,
    pub anchor_rows_with_every_operand_real: usize,
    pub canonical_call_selection: BTreeMap<String, usize>,
    pub canonical_call_external_momentum: BTreeMap<String, usize>,
    pub retired_sites: usize,
}

/// The external anchor index's summary.
#[derive(Debug, Deserialize)]
pub struct AnchorSummary {
    pub index: String,
    pub files: usize,
    pub total_bytes: u64,
    pub index_sha256: String,
}

impl RowRecord {
    /// The row's canonical call tag: `k0`, `call001`, or `None` for a
    /// site-less row.
    pub fn site(&self) -> Option<&str> {
        self.canonical_call.site.as_deref()
    }
}

impl Provenance {
    /// An artifact from its JSON text.
    pub fn parse(text: &str) -> Result<Provenance, String> {
        let provenance: Provenance = serde_json::from_str(text)
            .map_err(|error| format!("not a provenance artifact of schema {SCHEMA}: {error}"))?;
        if provenance.schema != SCHEMA {
            return Err(format!(
                "the artifact is schema {}, not {SCHEMA}",
                provenance.schema
            ));
        }
        Ok(provenance)
    }

    /// Whether `manifest_text` is the runtime manifest the artifact is the
    /// evidence of: the artifact names its SHA-256.
    pub fn check_binding(&self, manifest_text: &str) -> Result<(), String> {
        let digest = hex(&sha256(manifest_text.as_bytes()));
        if digest != self.runtime_manifest.sha256 {
            return Err(format!(
                "the runtime manifest hashes to {digest}, not {}",
                self.runtime_manifest.sha256
            ));
        }
        Ok(())
    }

    /// The vendored artifact: its pin is checked, it is bound to the vendored
    /// runtime manifest, and it names the manifest's rows and tensors.
    pub fn vendored(manifest: &SeedManifest) -> Result<Provenance, SeedError> {
        vendored::check_pins().map_err(SeedError::Provenance)?;
        let provenance = Self::parse(vendored::PROVENANCE).map_err(SeedError::Provenance)?;
        provenance
            .check_binding(vendored::MANIFEST)
            .map_err(SeedError::Provenance)?;
        let names: Vec<String> = manifest.rows.iter().map(|row| row.name()).collect();
        if names.iter().cloned().collect::<BTreeSet<_>>()
            != provenance.rows.keys().cloned().collect::<BTreeSet<_>>()
        {
            return Err(SeedError::Provenance(
                "the artifact's rows are not the manifest's rows".to_string(),
            ));
        }
        if manifest.tensors.keys().ne(provenance.tensors.keys()) {
            return Err(SeedError::Provenance(
                "the artifact's tensors are not the manifest's tensors".to_string(),
            ));
        }
        Ok(provenance)
    }

    /// What the evidence says of the row `corpus/case`.
    pub fn row(&self, name: &str) -> Option<&RowRecord> {
        self.rows.get(name)
    }

    /// What the evidence says of the tensor's scope.
    pub fn tensor(&self, id: &str) -> Option<&TensorRecord> {
        self.tensors.get(id)
    }

    /// The accepted counts of the evidence: 70 rows (30 measured at the
    /// reference extents, 40 declared; 30 recorded there, 15 at other extents
    /// only, 25 not recorded), 121 tensors, 13 anchor rows with 12 complete,
    /// 40 site-less, 27 sole recorded and 3 lexicographically chosen calls,
    /// 45 `not_applicable`, 14 `realization_metadata`, 7 `recorded_site_tag`,
    /// 2 `recorded_kptij` and 2 `unknown_fixed_representative` outer momenta,
    /// and 3 retired sites; the selection's numbers of every row equal the
    /// numbers the runtime manifest derived.
    pub fn check_accepted(&self, manifest: &SeedManifest) -> Result<(), String> {
        let counts = [
            ("rows", self.coverage.rows, 70),
            ("tensors", self.coverage.tensors, 121),
            ("anchor rows", self.coverage.anchor_rows, 13),
            (
                "anchor rows with every operand real",
                self.coverage.anchor_rows_with_every_operand_real,
                12,
            ),
            ("retired sites", self.coverage.retired_sites, 3),
        ];
        let mut problems: Vec<String> = counts
            .iter()
            .filter(|(_, got, want)| got != want)
            .map(|(what, got, want)| format!("{what}: {got}, not {want}"))
            .collect();
        let mut check_map = |what: &str, got: &BTreeMap<String, usize>, want: &[(&str, usize)]| {
            for (key, wanted) in want {
                if got.get(*key) != Some(wanted) {
                    problems.push(format!("{what}.{key}: {:?}, not {wanted}", got.get(*key)));
                }
            }
            if got.len() != want.len() {
                problems.push(format!("{what}: {} keys, not {}", got.len(), want.len()));
            }
        };
        check_map(
            "rows by provenance",
            &self.coverage.rows_by_provenance,
            &[("declared", 40), ("measured_reference", 30)],
        );
        check_map(
            "rows by recording",
            &self.coverage.rows_by_recording,
            &[
                ("exact_reference", 30),
                ("none", 25),
                ("other_extents_only", 15),
            ],
        );
        check_map(
            "canonical call selection",
            &self.coverage.canonical_call_selection,
            &[
                ("lexicographically_smallest_recorded_site_tag", 3),
                ("site_less_holder", 40),
                ("sole_recorded_site", 27),
            ],
        );
        check_map(
            "canonical call external momentum",
            &self.coverage.canonical_call_external_momentum,
            &[
                ("not_applicable", 45),
                ("realization_metadata", 14),
                ("recorded_kptij", 2),
                ("recorded_site_tag", 7),
                ("unknown_fixed_representative", 2),
            ],
        );
        for row in &manifest.rows {
            let Some(record) = self.row(&row.name()) else {
                problems.push(format!(
                    "{}: the artifact holds no record of the row",
                    row.name()
                ));
                continue;
            };
            for (what, derived, stated) in [
                ("footprint", row.footprint_bytes, record.footprint_bytes),
                ("peak", row.peak_bytes, record.peak_bytes),
                ("A bytes", row.operand_bytes[0], record.operand_bytes.a),
                ("B bytes", row.operand_bytes[1], record.operand_bytes.b),
                ("C bytes", row.operand_bytes[2], record.operand_bytes.c),
                ("m", row.gemm.m, record.gemm.m),
                ("n", row.gemm.n, record.gemm.n),
                ("k", row.gemm.k, record.gemm.k),
                ("batch", row.gemm.batch, record.gemm.batch),
            ] {
                if derived != stated {
                    problems.push(format!(
                        "{}: {what} derived {derived}, the selection {stated}",
                        row.name()
                    ));
                }
            }
        }
        match problems.is_empty() {
            true => Ok(()),
            false => Err(problems.join("; ")),
        }
    }

    /// Whether `record` is the one the artifact names: it parses, it is the
    /// bytes of the digest the artifact names, it ran the routes at the same
    /// commit of the fork, its reference mesh is the manifest's and its
    /// pinned table digest is what the mesh gives, and it realizes and
    /// states exactly the manifest's rows, each with as many calls as the
    /// selection counts.
    pub fn check_record(&self, record: &str, manifest: &SeedManifest) -> Result<(), String> {
        let provenance = &self.momentum.provenance;
        let prefix =
            |problem: String| format!("{} {}: {problem}", provenance.file, provenance.schema);
        let digest = hex(&sha256(record.as_bytes()));
        if digest != provenance.sha256 {
            return Err(prefix(format!(
                "the record hashes to {digest}, not {}",
                provenance.sha256
            )));
        }
        let record = &Record::parse(record).map_err(|error| prefix(error.to_string()))?;
        let momentum = &manifest.momentum;
        // The table the mesh gives, hashed: the record and the artifact both
        // pin it.  A mesh whose table cannot be enumerated checks nothing.
        let kconserv = match momentum.mesh.digest() {
            Ok(kconserv) => kconserv,
            Err(error) => return Err(prefix(format!("the manifest's mesh {error}"))),
        };
        let problems: Vec<String> = [
            (record.schema != provenance.schema)
                .then(|| format!("its schema is {}, not {}", record.schema, provenance.schema)),
            (record.fork.commit != provenance.fork_commit).then(|| {
                format!(
                    "it ran the routes at commit {}, not {}",
                    record.fork.commit, provenance.fork_commit
                )
            }),
            (record.pyscf != provenance.pyscf)
                .then(|| format!("it ran PySCF {}, not {}", record.pyscf, provenance.pyscf)),
            (record.reference_mesh.mesh != momentum.mesh.as_slice()
                || record.reference_mesh.nk != momentum.nk()
                || record.reference_mesh.gamma_index != momentum.gamma_index)
                .then(|| "its reference mesh is not the manifest's".to_string()),
            (record.reference_mesh.kconserv_sha256 != kconserv).then(|| {
                format!(
                    "it pins kconserv of the reference mesh as {}, where the mesh gives {kconserv}",
                    record.reference_mesh.kconserv_sha256
                )
            }),
            (self.momentum.kconserv_sha256 != kconserv).then(|| {
                "the artifact's kconserv digest is not what the manifest's mesh gives".to_string()
            }),
            (self.momentum.mesh != momentum.mesh.as_slice() || self.momentum.nk != momentum.nk())
                .then(|| "the artifact's reference mesh is not the manifest's".to_string()),
        ]
        .into_iter()
        .flatten()
        .collect();
        if !problems.is_empty() {
            return Err(prefix(problems.join("; ")));
        }
        let mut problems = Vec::new();
        // As sets: the record lists the rows by name, the manifest in the
        // registry's order.
        let sorted = |names: Vec<String>| {
            let mut names = names;
            names.sort();
            names
        };
        let with_status = |status: &'static str| -> Vec<String> {
            sorted(
                manifest
                    .rows
                    .iter()
                    .filter(|row| row.realization.as_ref().is_some_and(|r| r.name() == status))
                    .map(|row| row.name())
                    .collect(),
            )
        };
        let realized = with_status("realized");
        if realized != sorted(record.realized.clone()) {
            problems.push(format!(
                "it realizes {:?}, the manifest {:?}",
                record.realized, realized
            ));
        }
        let stated = with_status("plan_only");
        let record_stated: Vec<String> =
            sorted(record.plan_only.iter().map(|row| row.row.clone()).collect());
        if stated != record_stated {
            problems.push(format!(
                "it states {:?}, the manifest {:?}",
                record_stated, stated
            ));
        }
        // The calls the route makes of each realized row at the reference
        // mesh, as the selection counts them (the evidence's number).
        for row in manifest.rows.iter().filter(|row| {
            row.realization
                .as_ref()
                .is_some_and(|r| r.name() == "realized")
        }) {
            let name = row.name();
            let (corpus, case) = name.split_once('/').expect("`corpus/case`");
            let counted = match corpus {
                "pbc_rccsd_corpus" => record.calls.ccsd.get(case),
                "pbc_rccsd_t_corpus" => record.calls.triples.get(case),
                _ => None,
            };
            let selection = self.row(&name).map_or(0, |record| record.calls);
            if counted != Some(&selection) {
                problems.push(format!(
                    "the routes made {} calls of {}, the selection {}",
                    counted.map_or_else(|| "no".to_string(), |n| n.to_string()),
                    name,
                    selection
                ));
            }
        }
        match problems.is_empty() {
            true => Ok(()),
            false => Err(prefix(problems.join("\n"))),
        }
    }
}

#[cfg(test)]
mod tests;
