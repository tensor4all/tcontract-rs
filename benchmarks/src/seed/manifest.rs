//! The ZQCBench seed manifest (`zqcbench_seed_manifest.json`): the rows of
//! the suite, their tensors, scope tables and provenance, and the index of
//! the anchor bundle.
//!
//! One row is one binary contraction of a corpus: its equation, the tensor
//! each operand names (a template, for a family with one tensor per call
//! site), the footprint and the GEMM shape at the reference extents, and
//! what is known about its values:
//!
//! - `scope_provenance`: `measured_reference` when every operand tensor of
//!   a recorded site was measured at the reference extents, `declared`
//!   otherwise (a table carried over from other extents, a related tensor
//!   or a side file; the table says which, and how confidently).
//! - `recording.status`: `exact_reference`, `other_extents_only` or `none`.
//! - `away_from_reference_extents`: always `unverified`: seeded-versus-real
//!   timing was measured at the reference extents only.
//!
//! A periodic CCSD or (T) row has no recording at any extent of its
//! equation: a call of it is made from *parent* tensors, and
//! `realization` says how ([`Realization`], [`Read`]) -- which k-points of
//! which parent the call's metadata selects, a block gathered through
//! `kconserv` of the reference mesh ([`Momentum`]), and whether the route
//! conjugates it.  The calls the route makes around one are the row's
//! `calls`, never an axis of a tensor.
//!
//! [`SeedManifest::parse`] accepts a manifest when it is consistent with
//! itself, check for check as the package's
//! `verify_generator.check_manifest` does; [`SeedManifest::check_accepted`]
//! adds the counts of the accepted manifest.  [`SeedManifest::plan`]
//! resolves a call of a row into the tensors and extents an engine runs, or
//! says why it cannot; for a realized row the operands are what its reads
//! build at the reference extents.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

use crate::seed::generator::DType;
use crate::seed::philox::{PHILOX_M, PHILOX_ROUNDS, PHILOX_W, STREAM_LABEL};
use crate::seed::record::Record;
use crate::seed::scope::{scope_floats_sha256, ScopeSpec, ScopeTable, FLOOR_EXP, QLEV};
use crate::seed::sha256::{hex, sha256, Sha256};
use crate::seed::{vendored, SeedError};

/// The schema line of a seed manifest.
pub const SCHEMA: &str = "zqcbench-seed-manifest/1";

/// The generator a seed manifest is written for.
pub const GENERATOR_ID: &str = "zqcbench-philox-scope/1";

/// An anchor row's A+B+C footprint at the reference extents is at most this.
pub const ANCHOR_MAX_BYTES: u64 = 64 << 20;

/// The storage layout of every file of the anchor bundle.
pub const BUNDLE_LAYOUT: &str = "C (row-major, label order), little-endian";

/// A seed manifest, checked.
#[derive(Debug)]
pub struct SeedManifest {
    pub base_seed_default: u64,
    /// The extent of every index domain, per reference system.
    pub systems: BTreeMap<String, BTreeMap<String, u64>>,
    pub tensors: BTreeMap<String, Tensor>,
    pub rows: Vec<Row>,
    pub bundle: BundleIndex,
    pub coverage: Coverage,
    /// The k-points of the reference mesh.
    pub momentum: Momentum,
}

/// `kconserv[a, b, c]`: the k-point of `a - b + c` on a mesh of `nk`
/// k-points, row-major over `(a, b, c)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KConserv {
    nk: usize,
    entries: Vec<usize>,
}

impl KConserv {
    /// The table of a mesh of `nk` k-points from its `nk**3` entries.
    ///
    /// # Errors
    ///
    /// Every problem: no k-points, a number of entries other than `nk**3`,
    /// or an entry that is not a k-point of the mesh.
    pub fn new(nk: usize, entries: Vec<usize>) -> Result<KConserv, String> {
        let mut problems = Vec::new();
        if nk == 0 {
            problems.push("a mesh of no k-points".to_string());
        }
        match nk.checked_pow(3) {
            Some(wanted) if wanted == entries.len() => {}
            _ => problems.push(format!(
                "{nk} k-points give {} entries of kconserv, not {}",
                nk.checked_pow(3).unwrap_or(0),
                entries.len()
            )),
        }
        if entries.iter().any(|&entry| entry >= nk) {
            problems.push("an entry of kconserv is not a k-point of the mesh".to_string());
        }
        match problems.is_empty() {
            true => Ok(KConserv { nk, entries }),
            false => Err(problems.join("; ")),
        }
    }

    /// The number of k-points of the mesh.
    pub fn nk(&self) -> usize {
        self.nk
    }

    /// `kconserv[a, b, c]`: the k-point of `a - b + c`.
    ///
    /// # Panics
    ///
    /// When `a`, `b` or `c` is not a k-point of the mesh: a table was
    /// refused whose entry is not, so a coordinate that is not came from
    /// outside the table.
    pub fn get(&self, a: usize, b: usize, c: usize) -> usize {
        debug_assert!(a < self.nk && b < self.nk && c < self.nk);
        self.entries[(a * self.nk + b) * self.nk + c]
    }

    /// The entries, row-major: `nk**3` of them.
    pub fn as_slice(&self) -> &[usize] {
        &self.entries
    }

    /// How many entries: `nk**3`.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Never: a table has at least one k-point cubed entries.
    pub fn is_empty(&self) -> bool {
        false
    }
}

/// The momentum axes of the periodic rows: the reference mesh and its
/// k-point table.
#[derive(Debug)]
pub struct Momentum {
    /// The index domain of a momentum axis, `nk`.
    pub domain: String,
    /// The number of k-points of the mesh.
    pub nk: usize,
    /// The mesh: its extent in each direction.
    pub mesh: Vec<usize>,
    /// The index of the Gamma point: 0, as every realization writes it.
    pub gamma_index: usize,
    /// What the table is, in the manifest's words.
    pub table: String,
    pub kconserv: KConserv,
    /// The record the table and the realizations were checked by.
    pub provenance: MomentumProvenance,
}

/// What the record of the realizations says of itself.
#[derive(Debug)]
pub struct MomentumProvenance {
    /// The record's file name.
    pub file: String,
    pub schema: String,
    /// SHA-256 of the record's bytes.
    pub sha256: String,
    /// The commit of the repository of the routes that were run.
    pub fork_commit: String,
    pub fork_branch: String,
    pub pyscf: String,
    pub checked: Checked,
}

/// What running the routes checked.
#[derive(Debug)]
pub struct Checked {
    /// The systems the routes were run on.
    pub systems: Vec<String>,
    /// Every binary call the routes made on them, realized rows and other
    /// binaries alike.
    pub calls_of_routes: u64,
    /// The calls of the realized rows among them.
    pub realized_calls: u64,
    /// The call sites of the plan-only rows among them.
    pub stated_sites_checked: usize,
    pub stated_calls: u64,
    /// The largest distance of a built operand from the route's (0: equal
    /// element for element).
    pub operands_apart: f64,
    /// The largest relative difference of a hand-summed output element.
    pub hand_relative: f64,
}

/// One tensor: its scope table, its provenance and its reference shape.
#[derive(Debug)]
pub struct Tensor {
    pub system: String,
    /// Its stored axes, as the recording names them.
    pub labels: String,
    pub index_domains: Option<String>,
    /// `None` for a tensor the manifest declares without a reference shape.
    pub reference_extents: Option<Vec<u64>>,
    pub structure: Structure,
    pub table: ScopeTable,
    pub spec: ScopeSpec,
    pub provenance: Provenance,
    /// A family with one tensor per call site (`id@site`).
    pub per_site: bool,
    /// The dtype the recording stores; `None` for a declared tensor.
    pub storage_dtype: Option<DType>,
    pub recorded_shape: Option<Vec<u64>>,
    pub note: Option<String>,
}

/// Whether every imaginary part of the tensor is exactly zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Structure {
    ExactlyReal,
    Complex,
}

/// What a scope table is grounded in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProvenanceKind {
    /// Measured at the reference extents.
    MeasuredReference,
    /// Carried over: stated with its basis, limitation and confidence.
    Declared,
}

impl ProvenanceKind {
    /// The name the manifest uses.
    pub fn name(self) -> &'static str {
        match self {
            ProvenanceKind::MeasuredReference => "measured_reference",
            ProvenanceKind::Declared => "declared",
        }
    }
}

/// What a declared table is carried over from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BasisKind {
    /// The same binary operand recorded at other extents.
    OtherExtentsRecording,
    /// A recorded side file.
    RecordedSideFile,
    /// A related recorded tensor.
    RelatedTensor,
}

impl BasisKind {
    /// The name the manifest uses.
    pub fn name(self) -> &'static str {
        match self {
            BasisKind::OtherExtentsRecording => "other_extents_recording",
            BasisKind::RecordedSideFile => "recorded_side_file",
            BasisKind::RelatedTensor => "related_tensor",
        }
    }
}

/// How certainly the true operand is known to follow a declared table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    High,
    Medium,
    Low,
}

impl Confidence {
    /// The name the manifest uses.
    pub fn name(self) -> &'static str {
        match self {
            Confidence::High => "high",
            Confidence::Medium => "medium",
            Confidence::Low => "low",
        }
    }
}

/// The grounding of a scope table.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Provenance {
    pub kind: ProvenanceKind,
    #[serde(default)]
    pub basis_kind: Option<BasisKind>,
    #[serde(default)]
    pub basis: Vec<String>,
    #[serde(default)]
    pub confidence: Option<Confidence>,
    #[serde(default)]
    pub relation: Option<String>,
    #[serde(default)]
    pub limitation: Option<String>,
}

/// One binary contraction of a corpus, at the reference extents.
#[derive(Debug)]
pub struct Row {
    pub corpus: String,
    pub case: String,
    /// For example `rPiu,rPiv->uv`, or `ruv,rvu->` for a scalar output.
    pub equation: String,
    /// The index domain of every label, for example `r:nk,P:naux,i:o,u:ao`.
    pub index_domains: String,
    /// 1 or 2: tier 2 exceeds any single host.
    pub tier: u8,
    pub entry_reason: String,
    pub calls: u64,
    pub footprint_bytes: u64,
    pub peak_bytes: u64,
    /// Bytes of A, B and C.
    pub operand_bytes: [u64; 3],
    pub gemm: Gemm,
    /// The tensor A, B and C name; `None` where the row has no such operand
    /// (the output of a scalar row is recorded, but is no operand).
    pub operands: [Option<OperandRef>; 3],
    pub scope_provenance: ProvenanceKind,
    pub recording: Recording,
    /// The one executable call of the row, and how its site was chosen.
    pub canonical_call: CanonicalCall,
    /// Recorded sites retired from the active call, as audit provenance.
    pub retired_sites: Vec<RetiredSite>,
    /// The calls of a row beyond its canonical recorded site and any retired
    /// sites.
    pub unrecorded_sites: Option<Unrecorded>,
    pub anchor: Anchor,
    pub note: Option<String>,
    /// How a call of a periodic CCSD or (T) row is made from its tensors;
    /// `None` for a row whose operands are tensors of the equation's shape.
    pub realization: Option<Realization>,
}

impl Row {
    /// `corpus/case`.
    pub fn name(&self) -> String {
        format!("{}/{}", self.corpus, self.case)
    }

    /// The recorded site tags: at most one, the canonical site's.
    pub fn tags(&self) -> Vec<&str> {
        self.recording
            .sites
            .iter()
            .map(|site| site.tag.as_str())
            .collect()
    }
}

/// The tensor an operand names.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct OperandRef {
    /// The tensor id, or its template for a per-site family (`id@{site}`).
    pub tensor: String,
    pub view: Option<View>,
}

/// A view the harness takes of an operand that is one array with another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum View {
    /// The conjugate: the operand is the same array as another, conjugated.
    Conj,
}

impl View {
    /// The name the manifest uses.
    pub fn name(self) -> &'static str {
        match self {
            View::Conj => "conj",
        }
    }
}

/// The shape of the row's GEMM at the reference extents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct Gemm {
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub batch: u64,
}

impl Gemm {
    /// `m * n * k * batch`: the multiply-add count of the call.
    pub fn macs(&self) -> u64 {
        self.m * self.n * self.k * self.batch
    }
}

/// What is recorded of a row.
#[derive(Debug)]
pub struct Recording {
    pub status: RecordingStatus,
    pub sites: Vec<RecordedSite>,
}

/// How the row's operands are known.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordingStatus {
    /// Recorded at the reference extents.
    ExactReference,
    /// Known only from recordings at other extents.
    OtherExtentsOnly,
    /// Not recorded.
    None,
}

impl RecordingStatus {
    /// The name the manifest uses.
    pub fn name(self) -> &'static str {
        match self {
            RecordingStatus::ExactReference => "exact_reference",
            RecordingStatus::OtherExtentsOnly => "other_extents_only",
            RecordingStatus::None => "none",
        }
    }
}

/// One recorded call of a row.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct RecordedSite {
    /// The site's tag in the tensor ids (`k0`, `call001`, or empty).
    pub tag: String,
    /// The recording that holds the operands, when there is one.
    pub recording: Option<String>,
    /// A Dirac run that used the same content: its case and call count.
    pub dirac: Option<(String, u64)>,
}

/// The one executable call of a row, and how its site was chosen.
///
/// A row has at most one active recording site; the other recorded sites of
/// the same equation are [`Row::retired_sites`], audit provenance that is
/// never an active call, tensor or anchor file.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct CanonicalCall {
    /// The sole recorded site's tag, or `None` for a site-less holder.
    pub site: Option<String>,
    pub selection: Selection,
    pub external_momentum: ExternalMomentum,
}

/// How a row's canonical site was chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Selection {
    /// The row has one recorded site.
    SoleRecordedSite,
    /// The row had alternates; the smallest recorded tag is active.
    LexicographicallySmallestRecordedSiteTag,
    /// The row has no recorded site.
    SiteLessHolder,
}

impl Selection {
    /// The name the manifest uses.
    pub fn name(self) -> &'static str {
        match self {
            Selection::SoleRecordedSite => "sole_recorded_site",
            Selection::LexicographicallySmallestRecordedSiteTag => {
                "lexicographically_smallest_recorded_site_tag"
            }
            Selection::SiteLessHolder => "site_less_holder",
        }
    }
}

/// What the canonical call's external momentum is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalMomentum {
    /// The sole recorded site's tag carries the momentum.
    RecordedSiteTag,
    /// The recorder kept the k-point indices (`kptij`) and the site's tag
    /// is only a call number.
    RecordedKptij,
    /// A Rule 2A realization states the call's momentum metadata.
    RealizationMetadata,
    /// The recorder kept call sites without their q index; no q is claimed.
    UnknownFixedRepresentative,
    /// No external momentum context exists.
    NotApplicable,
}

impl ExternalMomentum {
    /// The name the manifest uses.
    pub fn name(self) -> &'static str {
        match self {
            ExternalMomentum::RecordedSiteTag => "recorded_site_tag",
            ExternalMomentum::RecordedKptij => "recorded_kptij",
            ExternalMomentum::RealizationMetadata => "realization_metadata",
            ExternalMomentum::UnknownFixedRepresentative => "unknown_fixed_representative",
            ExternalMomentum::NotApplicable => "not_applicable",
        }
    }
}

/// A recorded site retired from the active call, kept as audit provenance.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct RetiredSite {
    pub tag: String,
    pub recording: Option<String>,
    pub dirac: Option<(String, u64)>,
    pub reason: String,
}

/// The calls of a row that are not recorded as sites.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Unrecorded {
    pub count: u64,
    /// How their tags are formed, for example `call{n}`.  The numbering of
    /// the loop that makes the calls is not in the manifest.
    pub tag_format: String,
    pub scope_from: Option<String>,
    pub scope_provenance: ProvenanceKind,
}

/// Whether a row is an anchor: small enough to carry real operands.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Anchor {
    /// A+B+C at the reference extents is at most [`ANCHOR_MAX_BYTES`].
    pub eligible: bool,
    /// Every operand has a file in the anchor bundle.
    pub available: bool,
    pub reason: Option<String>,
}

/// How one call of a periodic CCSD or (T) row is made from its tensors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Realization {
    /// The call's two operands are read from parent tensors ([`Realized`]).
    Realized(Box<Realized>),
    /// The row states its call sites and is never generated: it is of
    /// tier 2, beyond any one host.
    PlanOnly {
        /// Why, in the manifest's words.
        reason: String,
        /// How many call sites the row states.
        sites: usize,
    },
}

impl Realization {
    /// The name the manifest uses for the status.
    pub fn name(&self) -> &'static str {
        match self {
            Realization::Realized(_) => "realized",
            Realization::PlanOnly { .. } => "plan_only",
        }
    }
}

/// A realized call: its metadata, and a read per operand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Realized {
    /// The names of the call's metadata, the k-points the caller chooses.
    pub metadata: Vec<String>,
    /// How the route makes the calls around this one, in the manifest's
    /// words.
    pub calls: String,
    /// The coefficient the corpus gives the binary.
    pub coefficient: String,
    pub a: Read,
    pub b: Read,
    /// A and B are one array: the same parent, read the same way.
    pub alias: bool,
    /// The sector of a (T) call: the metadata that is the k-point
    /// `kconserv` gives from the others, as an expression of them.
    pub sector: Option<Sector>,
}

/// The metadata k-point a conserving call derives from its others.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sector {
    /// The metadata name that is derived.
    pub name: String,
    pub of: Expr,
}

/// What one operand of a realized call takes from its parent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Read {
    /// The parent: every momentum axis the route indexes the quantity by,
    /// then its block axes.
    pub tensor: String,
    /// The operand's labels, as the equation names them for the role.
    pub labels: String,
    /// The operand's extents at the reference extents.
    pub extents: Vec<u64>,
    /// The route hands the conjugated block; the operand is built
    /// conjugated.
    pub conj: bool,
    /// How many of the parent's leading axes are momenta.
    pub momenta: usize,
    /// Per parent axis, in the parent's order: for a momentum axis, where
    /// its k-point comes from; for a block axis, [`Expr::Label`]: the
    /// position, among the operand's labels, of the label the axis carries.
    pub sources: Vec<Expr>,
    /// The parent's extents at the reference extents.
    pub parent: Vec<u64>,
    pub elements: u64,
    pub bytes: u64,
}

/// Where the k-point of a parent's momentum axis comes from at one call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expr {
    /// The Gamma point.
    Gamma,
    /// A label of the operand: its position among the operand's labels.
    Label(usize),
    /// A name of the call's metadata: its position among them.
    Meta(usize),
    /// `kconserv[a, b, c]`: the k-point of `a - b + c`.
    K(Box<Expr>, Box<Expr>, Box<Expr>),
}

impl Expr {
    /// The expression as the manifest writes it: the Gamma point is `0`, a
    /// label is itself, a metadata name is itself.
    pub fn describe(&self, labels: &str, metadata: &[String]) -> String {
        match self {
            Expr::Gamma => "0".to_string(),
            Expr::Label(position) => labels
                .chars()
                .nth(*position)
                .map_or_else(|| "?".to_string(), String::from),
            Expr::Meta(position) => metadata.get(*position).cloned().unwrap_or("?".to_string()),
            Expr::K(a, b, c) => format!(
                "K({}, {}, {})",
                a.describe(labels, metadata),
                b.describe(labels, metadata),
                c.describe(labels, metadata)
            ),
        }
    }
}

impl Read {
    /// The read in the manifest's words: the tensor indexed by one
    /// expression per axis, in the parent's order.
    pub fn describe(&self, metadata: &[String]) -> String {
        let axes: Vec<String> = self
            .sources
            .iter()
            .map(|source| source.describe(&self.labels, metadata))
            .collect();
        format!("{}[{}]", self.tensor, axes.join(", "))
    }
}

impl Realized {
    /// The names and k-points of a call's metadata, `q=1` or
    /// `ki=0,kj=1,kk=0,ka=0,kb=0,kc=1`; empty where the row has none.
    pub fn tag(&self, metadata: &[u64]) -> String {
        self.metadata
            .iter()
            .zip(metadata)
            .map(|(name, &k)| format!("{name}={k}"))
            .collect::<Vec<_>>()
            .join(",")
    }
}

impl Expr {
    /// The positions of the operand's labels the expression reads.
    pub fn labels(&self, into: &mut Vec<usize>) {
        match self {
            Expr::Gamma | Expr::Meta(_) => {}
            Expr::Label(position) => {
                if !into.contains(position) {
                    into.push(*position);
                }
            }
            Expr::K(a, b, c) => {
                a.labels(into);
                b.labels(into);
                c.labels(into);
            }
        }
    }
}

/// An operand's role in a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role {
    A,
    B,
    C,
}

impl Role {
    /// The three roles, in order.
    pub const ALL: [Role; 3] = [Role::A, Role::B, Role::C];

    /// Its index in a row's operand arrays.
    pub fn index(self) -> usize {
        match self {
            Role::A => 0,
            Role::B => 1,
            Role::C => 2,
        }
    }

    /// The name the manifest uses.
    pub fn name(self) -> &'static str {
        match self {
            Role::A => "A",
            Role::B => "B",
            Role::C => "C",
        }
    }
}

/// The anchor bundle's index: one entry per file.
#[derive(Clone, Debug)]
pub struct BundleIndex {
    pub name: String,
    pub rule: String,
    pub total_bytes: u64,
    pub files: Vec<BundleFile>,
}

impl BundleIndex {
    /// SHA-256 over the index, files in order: each file's SHA-256, its
    /// bytes, its rank and its shape, the numbers as little-endian `u64`.
    /// It pins what the reader read, against a digest of the package's own
    /// index.
    pub fn files_sha256(&self) -> String {
        let mut hash = Sha256::new();
        for file in &self.files {
            hash.update(file.sha256.as_bytes());
            hash.update(&file.bytes.to_le_bytes());
            hash.update(&(file.shape.len() as u64).to_le_bytes());
            for &extent in &file.shape {
                hash.update(&extent.to_le_bytes());
            }
        }
        hex(&hash.finish())
    }

    /// The files of one call of a row: `site` is the call's tag, or `None`
    /// for a site-less row (the manifest writes an empty tag).
    pub fn files_of<'a>(
        &'a self,
        row: &'a str,
        site: Option<&'a str>,
    ) -> impl Iterator<Item = &'a BundleFile> + 'a {
        self.files
            .iter()
            .filter(move |file| file.row == row && Some(file.site.as_str()) == site)
    }
}

/// One file of the anchor bundle: a real operand of one call of a row.  It
/// holds the operand's *tensor*, in the row's label order for the role; a
/// conjugate view is the harness's to take.
#[derive(Clone, Debug)]
pub struct BundleFile {
    pub row: String,
    pub site: String,
    pub role: Role,
    /// `None` for the recorded scalar output of a scalar row.
    pub tensor: Option<String>,
    pub recording: String,
    pub view: Option<View>,
    pub file: String,
    pub shape: Vec<u64>,
    pub dtype: DType,
    pub bytes: u64,
    pub sha256: String,
    /// How the file was derived from a recording of another role.
    pub derived: Option<String>,
}

/// The coverage block: the manifest's own account of what it holds.
#[derive(Debug)]
pub struct Coverage {
    pub rows: usize,
    pub rows_by_provenance: BTreeMap<ProvenanceKind, usize>,
    pub rows_by_recording: BTreeMap<RecordingStatus, usize>,
    pub tensors: usize,
    pub tensors_by_provenance: BTreeMap<ProvenanceKind, usize>,
    pub declared_by_basis_kind: BTreeMap<BasisKind, usize>,
    pub declared_by_confidence: BTreeMap<Confidence, usize>,
    pub anchor_rows: usize,
    pub anchor_rows_with_every_operand_real: usize,
    pub anchor_rows_without_real_operands: Vec<String>,
    pub anchor_bundle_files: usize,
    pub anchor_bundle_bytes: u64,
    pub anchor_footprint_bytes: u64,
    /// Rows by the status of their realization.
    pub rows_by_realization: BTreeMap<&'static str, usize>,
    /// The distinct tensors the realized rows read.
    pub realized_operand_tensors: usize,
    /// Rows by how their canonical site was chosen.
    pub canonical_call_selection: BTreeMap<Selection, usize>,
    /// Rows by the external momentum of their canonical call.
    pub canonical_call_external_momentum: BTreeMap<ExternalMomentum, usize>,
    /// Recorded sites retired from active calls, kept as provenance.
    pub retired_sites: usize,
}

/// The index labels of one binary contraction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Equation {
    pub a: String,
    pub b: String,
    /// `None` for a scalar output (`->`).
    pub c: Option<String>,
}

impl Equation {
    /// `A,B->C`, or `A,B->` for a scalar output.
    pub fn parse(equation: &str) -> Result<Equation, String> {
        let bad = || format!("equation {equation:?} is not `A,B->C`");
        let labels = |text: &str| !text.is_empty() && text.chars().all(|c| c.is_ascii_alphabetic());
        let (left, right) = equation.split_once("->").ok_or_else(bad)?;
        let (a, b) = left.split_once(',').ok_or_else(bad)?;
        if !labels(a) || !labels(b) || (!right.is_empty() && !labels(right)) {
            return Err(bad());
        }
        Ok(Equation {
            a: a.to_string(),
            b: b.to_string(),
            c: (!right.is_empty()).then(|| right.to_string()),
        })
    }

    /// The labels of a role; empty for the absent output of a scalar row.
    pub fn text(&self, role: Role) -> &str {
        match role {
            Role::A => &self.a,
            Role::B => &self.b,
            Role::C => self.c.as_deref().unwrap_or(""),
        }
    }
}

/// `label:domain` for every label of a row, in the manifest's order.
pub fn parse_domains(index_domains: &str) -> Result<Vec<(char, String)>, String> {
    let mut out: Vec<(char, String)> = Vec::new();
    for part in index_domains.split(',') {
        let bad = || format!("index domain {part:?} is not `label:domain` ({index_domains:?})");
        let (label, domain) = part.split_once(':').ok_or_else(bad)?;
        let mut chars = label.chars();
        let label = match (chars.next(), chars.next()) {
            (Some(label), None) => label,
            _ => return Err(bad()),
        };
        let named = |c: char| c.is_ascii_alphanumeric() || c == '_';
        if domain.is_empty()
            || !domain.chars().all(named)
            || out.iter().any(|&(seen, _)| seen == label)
        {
            return Err(bad());
        }
        out.push((label, domain.to_string()));
    }
    Ok(out)
}

/// A call of a row: a recorded site, or the site-less instance of a row
/// whose calls are not recorded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Site {
    /// The row's index in [`SeedManifest::rows`].
    pub row: usize,
    /// The call's tag; `None` for the site-less family holder of a row
    /// without recorded sites.
    pub tag: Option<String>,
    /// What is recorded for the call.
    pub evidence: Option<Evidence>,
}

impl Site {
    /// `corpus/case@tag`; the tag is empty for a site-less row.
    pub fn name(&self, row: &Row) -> String {
        format!("{}@{}", row.name(), self.tag.as_deref().unwrap_or(""))
    }
}

/// The evidence recorded for a call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Evidence {
    /// A recording that holds the operands.
    Recording(String),
    /// A Dirac run that used the same content: its case and call count.
    Dirac(String, u64),
}

/// The evidence of one recorded site.
fn evidence_of(site: &RecordedSite) -> Option<Evidence> {
    match (&site.recording, &site.dirac) {
        (Some(recording), _) => Some(Evidence::Recording(recording.clone())),
        (None, Some((case, count))) => Some(Evidence::Dirac(case.clone(), *count)),
        (None, None) => None,
    }
}

/// The tensor an operand is at one call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedOperand {
    pub tensor: String,
    pub view: Option<View>,
    /// In the equation's label order for the role.
    pub extents: Vec<u64>,
}

/// A call resolved into what an engine runs, at the manifest's reference
/// extents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SitePlan {
    pub equation: Equation,
    /// Every label of the row and the extent it has, in order of first
    /// appearance over the output, A and B.
    pub labels: Vec<(char, u64)>,
    /// Per role: the tensor, its view and its extents; `None` where the
    /// manifest names no tensor for the role.
    pub operands: [Option<PlannedOperand>; 3],
}

impl SitePlan {
    /// The extent of each of a role's labels, in the equation's order.  An
    /// operand that names no tensor — the output of most rows, or the scalar
    /// output of a scalar row — takes the extents of its labels.
    pub fn extents(&self, role: Role) -> Vec<u64> {
        match &self.operands[role.index()] {
            Some(operand) => operand.extents.clone(),
            None => self
                .equation
                .text(role)
                .chars()
                .map(|label| {
                    self.labels
                        .iter()
                        .find(|&&(found, _)| found == label)
                        .map(|&(_, n)| n)
                        // A call with a label that has no extent is refused.
                        .expect("a planned call has the extent of every label")
                })
                .collect(),
        }
    }
}

impl SeedManifest {
    /// A manifest from its JSON text, checked against itself.
    pub fn parse(text: &str) -> Result<SeedManifest, SeedError> {
        checks::parse(text)
    }

    /// The vendored manifest: its pin is checked before the text is read,
    /// and its counts are the accepted ones.
    pub fn vendored() -> Result<SeedManifest, SeedError> {
        vendored::check_pins().map_err(SeedError::Manifest)?;
        let manifest = Self::parse(vendored::MANIFEST)?;
        manifest.check_accepted().map_err(SeedError::Manifest)?;
        manifest
            .check_record(vendored::RECORD)
            .map_err(SeedError::Manifest)?;
        Ok(manifest)
    }

    /// Whether `record` is the one this manifest was built from: it parses,
    /// it is the bytes of the digest the manifest names, it passed against
    /// the same commit of the routes, it carries the manifest's k-point
    /// table, and it realizes and states exactly the manifest's rows, each
    /// with as many calls as the manifest counts.
    pub fn check_record(&self, record: &str) -> Result<(), String> {
        let prefix = |problem: String| {
            format!(
                "{} {}: {problem}",
                self.momentum.provenance.file, self.momentum.provenance.schema
            )
        };
        let digest = hex(&sha256(record.as_bytes()));
        if digest != self.momentum.provenance.sha256 {
            return Err(prefix(format!(
                "the record hashes to {digest}, not {}",
                self.momentum.provenance.sha256
            )));
        }
        let record = Record::parse(record).map_err(|error| prefix(error.to_string()))?;
        let provenance = &self.momentum.provenance;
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
            (record.reference_mesh.mesh != self.momentum.mesh
                || record.reference_mesh.nk != self.momentum.nk
                || record.reference_mesh.gamma_index != self.momentum.gamma_index)
                .then(|| "its reference mesh is not the manifest's".to_string()),
            (record.reference_mesh.kconserv != self.momentum.kconserv.as_slice()).then(|| {
                "its k-point table of the reference mesh is not the manifest's".to_string()
            }),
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
        let realized = sorted(
            Self::with_status(&self.rows, "realized")
                .map(Row::name)
                .collect(),
        );
        if realized != sorted(record.realized.clone()) {
            problems.push(format!(
                "it realizes {:?}, the manifest {:?}",
                record.realized, realized
            ));
        }
        let stated = sorted(
            Self::with_status(&self.rows, "plan_only")
                .map(Row::name)
                .collect(),
        );
        let record_stated: Vec<String> =
            sorted(record.plan_only.iter().map(|row| row.row.clone()).collect());
        if stated != record_stated {
            problems.push(format!(
                "it states {:?}, the manifest {:?}",
                record_stated, stated
            ));
        }
        for row in Self::with_status(&self.rows, "realized") {
            let name = row.name();
            let (corpus, case) = name.split_once('/').expect("`corpus/case`");
            let counted = match corpus {
                "pbc_rccsd_corpus" => record.calls.ccsd.get(case),
                "pbc_rccsd_t_corpus" => record.calls.triples.get(case),
                _ => None,
            };
            if counted != Some(&row.calls) {
                problems.push(format!(
                    "the routes made {} calls of {}, the manifest {}",
                    counted.map_or_else(|| "no".to_string(), |n| n.to_string()),
                    row.name(),
                    row.calls
                ));
            }
        }
        match problems.is_empty() {
            true => Ok(()),
            false => Err(prefix(problems.join("\n"))),
        }
    }

    /// The counts of the accepted manifest: 70 rows (63 tier 1, 7 tier 2;
    /// 30 `measured_reference`, 40 `declared`; 30 recorded at the reference
    /// extents, 15 at other extents only, 25 not recorded), 121 tensors and
    /// 13 anchor rows, 12 with every operand real; 14 rows with a
    /// realization, 12 of them realized and 2 stated only, on a reference
    /// mesh of 27 k-points.  Every row is one canonical call: 40 site-less,
    /// 27 with one recorded site, 3 with a lexicographically chosen site;
    /// the three retired sites are provenance only; response.static's and
    /// the GW screened.left's external momentum is
    /// unknown_fixed_representative, and the GW sigma.contract's and
    /// sigma.green's is recorded_kptij.
    pub fn check_accepted(&self) -> Result<(), String> {
        let rows = |test: fn(&Row) -> bool| self.rows.iter().filter(|row| test(row)).count();
        let anchors = rows(|row| row.anchor.eligible);
        let counts = [
            ("rows", self.rows.len(), 70),
            ("tier-1 rows", rows(|row| row.tier == 1), 63),
            (
                "measured_reference rows",
                rows(|row| row.scope_provenance == ProvenanceKind::MeasuredReference),
                30,
            ),
            (
                "declared rows",
                rows(|row| row.scope_provenance == ProvenanceKind::Declared),
                40,
            ),
            (
                "rows recorded at the reference extents",
                rows(|row| row.recording.status == RecordingStatus::ExactReference),
                30,
            ),
            (
                "rows recorded at other extents only",
                rows(|row| row.recording.status == RecordingStatus::OtherExtentsOnly),
                15,
            ),
            ("tensors", self.tensors.len(), 121),
            (
                "rows with a realization",
                rows(|row| row.realization.is_some()),
                14,
            ),
            (
                "realized rows",
                rows(|row| {
                    row.realization
                        .as_ref()
                        .is_some_and(|r| r.name() == "realized")
                }),
                12,
            ),
            ("k-points of the reference mesh", self.momentum.nk, 27),
            ("anchor rows", anchors, 13),
            (
                "anchor rows with every operand real",
                rows(|row| row.anchor.available),
                12,
            ),
            ("anchor bundle files", self.bundle.files.len(), 37),
            (
                "anchor bundle bytes",
                usize::try_from(self.bundle.total_bytes).unwrap_or(usize::MAX),
                159_054_256,
            ),
            (
                "lexicographic canonical selections",
                rows(|row| {
                    row.canonical_call.selection
                        == Selection::LexicographicallySmallestRecordedSiteTag
                }),
                3,
            ),
            (
                "sole recorded sites",
                rows(|row| row.canonical_call.selection == Selection::SoleRecordedSite),
                27,
            ),
            (
                "site-less rows",
                rows(|row| row.canonical_call.selection == Selection::SiteLessHolder),
                40,
            ),
            (
                "unknown fixed representatives",
                rows(|row| {
                    row.canonical_call.external_momentum
                        == ExternalMomentum::UnknownFixedRepresentative
                }),
                2,
            ),
            (
                "recorded kptij",
                rows(|row| row.canonical_call.external_momentum == ExternalMomentum::RecordedKptij),
                2,
            ),
            (
                "retired sites",
                self.rows
                    .iter()
                    .map(|row| row.retired_sites.len())
                    .sum::<usize>(),
                3,
            ),
        ];
        let problems: Vec<String> = counts
            .iter()
            .filter(|(_, got, want)| got != want)
            .map(|(what, got, want)| format!("{what}: {got}, not {want}"))
            .collect();
        if problems.is_empty() {
            Ok(())
        } else {
            Err(problems.join("; "))
        }
    }

    /// The rows whose realization has the status `name`.
    fn with_status<'a>(
        rows: &'a [Row],
        status: &'static str,
    ) -> impl Iterator<Item = &'a Row> + 'a {
        rows.iter()
            .filter(move |row| row.realization.as_ref().is_some_and(|r| r.name() == status))
    }

    /// SHA-256 over the bits of every scope-table number the generator
    /// reads, tensors in id order
    /// ([`crate::seed::scope::scope_floats_sha256`]).  It pins what the
    /// decimal-to-binary conversion produced, against the package's own
    /// doubles.
    pub fn scope_floats_sha256(&self) -> String {
        scope_floats_sha256(self.tensors.values().map(|tensor| &tensor.table))
    }

    /// SHA-256 over the integers of every row, rows in order: the calls,
    /// the footprint, the peak, the bytes of A, B and C, `m`, `n`, `k`,
    /// `batch` and the tier, each as a little-endian `u64`.  It pins what
    /// the reader read, against a digest of the package's own integers.
    pub fn row_integers_sha256(&self) -> String {
        let mut hash = Sha256::new();
        for row in &self.rows {
            let Row {
                calls,
                footprint_bytes,
                peak_bytes,
                operand_bytes,
                gemm,
                tier,
                ..
            } = row;
            for value in [
                *calls,
                *footprint_bytes,
                *peak_bytes,
                operand_bytes[0],
                operand_bytes[1],
                operand_bytes[2],
                gemm.m,
                gemm.n,
                gemm.k,
                gemm.batch,
                u64::from(*tier),
            ] {
                hash.update(&value.to_le_bytes());
            }
        }
        hex(&hash.finish())
    }

    /// The one executable call of a row: its canonical recorded site, or the
    /// site-less holder of a row without recorded sites.
    ///
    /// The reader refuses a row with more than one active recording site, so
    /// this never chooses among alternates: `canonical_call.site` and the
    /// unique recording evidence define the call.
    pub fn canonical_site(&self, row: usize) -> Site {
        let recorded = &self.rows[row].recording.sites;
        let call = &self.rows[row].canonical_call;
        debug_assert!(
            recorded.len() <= 1,
            "one row is one call; the reader rejects an active multi-site row"
        );
        let site = recorded
            .iter()
            .find(|site| Some(site.tag.as_str()) == call.site.as_deref());
        Site {
            row,
            tag: call.site.clone(),
            evidence: site.and_then(evidence_of),
        }
    }

    /// The calls of a row: its one canonical call ([`Self::canonical_site`]).
    ///
    /// Kept for callers that iterate; the vector holds at most one call, and
    /// the calls of a loop (`unrecorded_sites`) are not enumerated.
    pub fn sites(&self, row: usize) -> Vec<Site> {
        vec![self.canonical_site(row)]
    }

    /// The tensor a row operand names at a call: the template with the
    /// call's tag, or without `@{site}` for the site-less family holder.
    pub fn resolve(template: &str, tag: Option<&str>) -> String {
        if !template.contains("{site}") {
            return template.to_string();
        }
        match tag {
            Some(tag) => template.replace("{site}", tag),
            None => template.replace("@{site}", ""),
        }
    }

    /// Resolves a call into the tensors and extents an engine runs, at the
    /// manifest's reference extents; otherwise, every reason it cannot.
    ///
    /// An operand's labels are the equation's, positionally: a tensor's own
    /// labels only name its stored axes.  The call is refused when a tensor
    /// is undefined, has no reference extents, or its extents differ from
    /// the equation's; such a row is not generated, with any extents.
    pub fn plan(&self, site: &Site) -> Result<SitePlan, Vec<String>> {
        let row = &self.rows[site.row];
        let name = site.name(row);
        match &row.realization {
            // Stated so that nothing is left undescribed, and never built.
            Some(Realization::PlanOnly { reason, sites }) => {
                return Err(vec![format!(
                    "{name}: plan only, tier 2 ({sites} call site(s) stated): {reason}"
                )]);
            }
            Some(Realization::Realized(realized)) => {
                let system = &self.systems[&self.tensors[&realized.a.tensor].system];
                return self.plan_realized_at(site.row, system);
            }
            None => {}
        }
        let mut problems = Vec::new();
        let equation = match Equation::parse(&row.equation) {
            Ok(equation) => equation,
            Err(problem) => return Err(vec![format!("{name}: {problem}")]),
        };
        let domains = match parse_domains(&row.index_domains) {
            Ok(domains) => domains,
            Err(problem) => return Err(vec![format!("{name}: {problem}")]),
        };
        let tag = site.tag.as_deref();

        // The tensor of each operand, and the system its extents come from.
        let mut operands: [Option<PlannedOperand>; 3] = [None, None, None];
        let mut system: Option<(&str, &BTreeMap<String, u64>)> = None;
        for role in Role::ALL {
            let Some(operand) = &row.operands[role.index()] else {
                continue;
            };
            let id = Self::resolve(&operand.tensor, tag);
            match self.tensors.get(&id) {
                Some(tensor) => {
                    if system.is_none() {
                        system = Some((tensor.system.as_str(), &self.systems[&tensor.system]));
                    }
                    match &tensor.reference_extents {
                        Some(extents) => {
                            operands[role.index()] = Some(PlannedOperand {
                                tensor: id,
                                view: operand.view,
                                extents: extents.clone(),
                            });
                        }
                        None => problems.push(format!(
                            "{name}: operand {} is {id}, which has no reference extents",
                            role.name()
                        )),
                    }
                }
                None => problems.push(format!(
                    "{name}: operand {} names the undefined tensor {id}",
                    role.name()
                )),
            }
        }

        // The extent of every label, in order of first appearance over the
        // output, A and B.
        let mut labels: Vec<(char, u64)> = Vec::new();
        if let Some((system_name, extents)) = system {
            let mut seen = BTreeSet::new();
            for role in [Role::C, Role::A, Role::B] {
                for label in equation.text(role).chars() {
                    if !seen.insert(label) {
                        continue;
                    }
                    let extent = domains
                        .iter()
                        .find(|&&(found, _)| found == label)
                        .and_then(|(_, domain)| extents.get(domain))
                        .copied();
                    match extent {
                        Some(extent) => labels.push((label, extent)),
                        None => problems.push(format!(
                            "{name}: label {label} has no extent in system {system_name}"
                        )),
                    }
                }
            }
        }

        // Every tensor has the extents of its labels.
        for role in Role::ALL {
            let Some(operand) = &operands[role.index()] else {
                continue;
            };
            let text = equation.text(role);
            // A label without an extent was named above.
            let wanted: Option<Vec<u64>> = text
                .chars()
                .map(|label| {
                    labels
                        .iter()
                        .find(|&&(found, _)| found == label)
                        .map(|&(_, n)| n)
                })
                .collect();
            if let Some(wanted) = wanted.filter(|wanted| *wanted != operand.extents) {
                problems.push(format!(
                    "{name}: operand {} is {} with extents {:?}, but its labels {text:?} have \
                     {wanted:?} at the reference extents",
                    role.name(),
                    operand.tensor,
                    operand.extents
                ));
            }
        }
        if problems.is_empty() {
            Ok(SitePlan {
                equation,
                labels,
                operands,
            })
        } else {
            Err(problems)
        }
    }

    /// A realized row's call at the extents of `system`: the operands are
    /// what its reads build, at the extents given.  The reads were checked
    /// against the equation's labels and the reference system when the
    /// manifest was read, so this only resolves them into a plan.  The
    /// reference system gives the call the harness runs ([`Self::plan`]);
    /// a smaller system gives the call the record's fixture holds of it.
    ///
    /// # Errors
    ///
    /// Every reason the row is not a realized row whose labels every one
    /// has an extent in `system`.
    pub fn plan_realized_at(
        &self,
        row: usize,
        system: &BTreeMap<String, u64>,
    ) -> Result<SitePlan, Vec<String>> {
        let row = &self.rows[row];
        let name = row.name();
        let refused = |problem: String| vec![format!("{name}: {problem}")];
        let Some(Realization::Realized(realized)) = &row.realization else {
            return Err(refused("is not a realized row".to_string()));
        };
        let equation = Equation::parse(&row.equation).map_err(refused)?;
        let domains = parse_domains(&row.index_domains).map_err(refused)?;
        let mut labels: Vec<(char, u64)> = Vec::new();
        for role in [Role::C, Role::A, Role::B] {
            for label in equation.text(role).chars() {
                if labels.iter().any(|&(seen, _)| seen == label) {
                    continue;
                }
                let extent = domains
                    .iter()
                    .find(|&&(found, _)| found == label)
                    .and_then(|(_, domain)| system.get(domain))
                    .copied()
                    .ok_or_else(|| refused(format!("label {label} has no extent")))?;
                labels.push((label, extent));
            }
        }
        // An operand's extents are its labels' at this system: the reads
        // carry the reference ones.
        let of_labels = |text: &str| -> Result<Vec<u64>, Vec<String>> {
            text.chars()
                .map(|label| {
                    labels.iter().find(|&&(seen, _)| seen == label).map_or_else(
                        || Err(refused(format!("label {label} has no extent"))),
                        |&(_, extent)| Ok(extent),
                    )
                })
                .collect()
        };
        let operand = |read: &Read| -> Result<PlannedOperand, Vec<String>> {
            Ok(PlannedOperand {
                tensor: read.tensor.clone(),
                view: None,
                extents: of_labels(&read.labels)?,
            })
        };
        let a = operand(&realized.a)?;
        let b = operand(&realized.b)?;
        Ok(SitePlan {
            equation,
            labels,
            operands: [Some(a), Some(b), None],
        })
    }
}

mod checks;

#[cfg(test)]
mod tests;
