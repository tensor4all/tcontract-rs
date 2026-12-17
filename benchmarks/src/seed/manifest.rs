//! The ZQCBench seed manifest (`zqcbench_seed_manifest.json`, schema
//! `zqcbench-seed-manifest/2`): the runtime contract between the corpus and
//! the seed generator, and the only per-corpus case/tensor artifact a run
//! reads (the shared normative constants are the generator contract's,
//! [`crate::seed::contract`]).
//!
//! One row is one binary contraction of a corpus: its equation, the concrete
//! tensor each operand names (with a view where it is one array with
//! another), its tier, and -- for the periodic CCSD and (T) rows -- its Rule
//! 2A realization.  A tensor is its index domains (its labels and its extents
//! derive from them and its system's extents; two side files without domains
//! carry labels and extents), the storage dtype where a recording states it,
//! and the generator's inputs.  The reference mesh is named, and kconserv is
//! derived from it ([`crate::seed::momentum`]), never stored.
//!
//! Nothing in the manifest is prose or a number that can be derived: a row's
//! operand bytes, footprint, peak and GEMM sides are derived here from its
//! equation, index domains and system extents ([`derive()`]) as the corpus's
//! `derive.py` derives them and checks them against the selection.  The
//! evidence -- scope provenance, recordings, canonical-call choices, anchors
//! -- stays in the corpus repository; a run needs none of it.
//!
//! [`SeedManifest::parse`] accepts a manifest when it is consistent with
//! itself, check for check as the package's builder does;
//! [`SeedManifest::check_accepted`] adds the counts of the accepted manifest.
//! The manifest binds the executable Rule 2A contract to the record it was
//! accepted by: `momentum.record` names the record's file, schema and
//! SHA-256, and [`SeedManifest::check_record`] holds `call_realizations.json`
//! to that binding and to the manifest's mesh and rows.
//! [`SeedManifest::plan`] resolves a call of a row into the tensors and
//! extents an engine runs, or says why it cannot; for a realized row the
//! operands are what its reads build at the reference extents.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

use crate::seed::generator::DType;
use crate::seed::momentum::Mesh;
use crate::seed::record::Record;
use crate::seed::scope::{scope_floats_sha256, ScopeSpec, ScopeTable};
use crate::seed::sha256::{hex, sha256, Sha256};
use crate::seed::{vendored, SeedError};

/// The schema line of a seed manifest.
pub const SCHEMA: &str = "zqcbench-seed-manifest/2";

/// The digest of kconserv of the reference mesh, as the record and the
/// manifest pin it: the table the package used to store, reproduced from
/// the mesh by [`Mesh::digest`].
pub const REFERENCE_KCONSERV_SHA256: &str =
    "526c4d9840e4bc7c513aed48aa585f542dbfb05bddda03b209fb2c0703723e5c";

/// The index domain of a momentum axis.
const MOMENTUM: &str = "nk";

/// Whether `text` is a SHA-256 digest as the artifacts write one: 64
/// lowercase hexadecimal digits.
fn is_sha256(text: &str) -> bool {
    text.len() == 64
        && text
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

/// A seed manifest, checked.
#[derive(Debug)]
pub struct SeedManifest {
    pub base_seed_default: u64,
    /// The extent of every index domain, per reference system.
    pub systems: BTreeMap<String, BTreeMap<String, u64>>,
    pub tensors: BTreeMap<String, Tensor>,
    pub rows: Vec<Row>,
    /// The reference mesh, from which kconserv is derived.
    pub momentum: Momentum,
}

/// The momentum axes of the periodic rows: the reference mesh.
#[derive(Debug)]
pub struct Momentum {
    /// The index domain of a momentum axis, `nk`.
    pub domain: String,
    /// The mesh: its extent in each direction.
    pub mesh: Mesh,
    /// The index of the Gamma point: 0, as every realization writes it.
    pub gamma_index: usize,
    /// The binding of the executable Rule 2A contract to the record it was
    /// accepted by: the record's file, schema and SHA-256
    /// ([`SeedManifest::check_record`]).  Not general provenance: a run that
    /// realizes a call may check its record, and nothing else of the evidence
    /// is needed to run.
    pub record: RecordBinding,
}

/// What `momentum.record` states of the call realizations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordBinding {
    /// The file the record is vendored as (`call_realizations.json`).
    pub file: String,
    /// The schema the record states.
    pub schema: String,
    /// The SHA-256 of the record's bytes.
    pub sha256: String,
}

impl Momentum {
    /// The number of k-points of the mesh.
    pub fn nk(&self) -> usize {
        self.mesh.nk()
    }

    /// `kconserv[a, b, c]`: the k-point of `a - b + c` on the mesh.
    pub fn kpoint_of(&self, a: usize, b: usize, c: usize) -> usize {
        self.mesh.kpoint_of(a, b, c)
    }
}

/// One tensor: its axes and extents, its structure and the generator's
/// inputs.
#[derive(Debug)]
pub struct Tensor {
    /// The reference system its extents come from: the tensor id's prefix.
    pub system: String,
    /// Its stored axes, as the recording names them.
    pub labels: String,
    /// `label:domain` for every axis; `None` for a side file without
    /// domains, whose extents are its recorded shape.
    pub index_domains: Option<String>,
    /// Its extents at the reference system.
    pub extents: Vec<u64>,
    pub structure: Structure,
    pub table: ScopeTable,
    pub spec: ScopeSpec,
    /// The dtype the recording stores; `None` for a declared tensor.
    pub storage_dtype: Option<DType>,
}

/// Whether every imaginary part of the tensor is exactly zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Structure {
    ExactlyReal,
    Complex,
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
    /// The reference system of the row's extents: its operands'.
    pub system: String,
    /// The tensor A, B and C name; `None` where the row has no such operand
    /// (the output of a scalar row is recorded, but is no operand).
    pub operands: [Option<OperandRef>; 3],
    /// A+B+C at the reference extents, derived.
    pub footprint_bytes: u64,
    /// The footprint and the output's storage once more, derived: the
    /// selection's peak.
    pub peak_bytes: u64,
    /// Bytes of A, B and C, derived.
    pub operand_bytes: [u64; 3],
    /// The GEMM sides at the reference extents, derived.
    pub gemm: Gemm,
    /// How a call of a periodic CCSD or (T) row is made from its tensors;
    /// `None` for a row whose operands are tensors of the equation's shape.
    pub realization: Option<Realization>,
}

impl Row {
    /// `corpus/case`.
    pub fn name(&self) -> String {
        format!("{}/{}", self.corpus, self.case)
    }
}

/// The tensor an operand names.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct OperandRef {
    /// The tensor's id.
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

/// A row's numbers, derived from its equation, index domains and the
/// extents of its system (`derive.py` of the corpus package, which the
/// package's builder checks against the selection's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Numbers {
    pub a: u64,
    pub b: u64,
    pub c: u64,
    pub footprint: u64,
    pub peak: u64,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub batch: u64,
    pub macs: u64,
}

/// The bytes of one element of the suite's canonical storage, complex128.
pub const BYTES_PER_ELEMENT: u64 = 16;

/// A label's role in a contraction (corpus/selection_rules.md section 3.1):
/// `M` in A and C only, `N` in B and C only, `K` in A and B, `B` in all
/// three, `S` in one operand only.
fn role_of(label: char, a: &str, b: &str, c: &str) -> char {
    let (in_a, in_b, in_c) = (a.contains(label), b.contains(label), c.contains(label));
    match (in_a, in_b, in_c) {
        (true, false, true) => 'M',
        (false, true, true) => 'N',
        (true, true, false) => 'K',
        (true, true, true) => 'B',
        _ => 'S',
    }
}

/// A row's numbers from its equation, index domains and system extents:
/// operand bytes (a scalar output is one element), the footprint, the peak
/// (the footprint and the output's storage once more), the GEMM sides and the
/// multiply-add count, every product checked.
pub fn derive(
    equation: &Equation,
    domains: &[(char, String)],
    base: &BTreeMap<String, u64>,
) -> Result<Numbers, String> {
    let (a, b, c) = (
        &equation.a,
        &equation.b,
        equation.c.as_deref().unwrap_or(""),
    );
    let extent_of = |label: char| -> Result<u64, String> {
        domains
            .iter()
            .find(|&&(found, _)| found == label)
            .and_then(|(_, domain)| base.get(domain))
            .copied()
            .ok_or_else(|| format!("label {label} has no extent in the system"))
    };
    let elements = |text: &str| -> Result<u64, String> {
        let mut total = 1u64;
        for label in text.chars().collect::<BTreeSet<_>>() {
            total = total
                .checked_mul(extent_of(label)?)
                .ok_or_else(|| "the elements of an operand do not fit 64 bits".to_string())?;
        }
        Ok(total)
    };
    let mut labels: Vec<char> = Vec::new();
    for label in a.chars().chain(b.chars()).chain(c.chars()) {
        if !labels.contains(&label) {
            labels.push(label);
        }
    }
    let roles: Vec<(char, u64)> = labels
        .iter()
        .map(|&label| Ok((role_of(label, a, b, c), extent_of(label)?)))
        .collect::<Result<_, String>>()?;
    let side = |want: char| -> Result<u64, String> {
        roles
            .iter()
            .filter(|(role, _)| *role == want)
            .try_fold(1u64, |total, &(_, extent)| {
                total
                    .checked_mul(extent)
                    .ok_or_else(|| "a GEMM side does not fit 64 bits".to_string())
            })
    };
    let bytes = |text: &str| {
        elements(text)?
            .checked_mul(BYTES_PER_ELEMENT)
            .ok_or_else(|| "an operand's bytes do not fit 64 bits".to_string())
    };
    let (ba, bb, bc) = (bytes(a)?, bytes(b)?, bytes(c)?);
    let footprint = ba
        .checked_add(bb)
        .and_then(|sum| sum.checked_add(bc))
        .ok_or_else(|| "the footprint does not fit 64 bits".to_string())?;
    let peak = footprint
        .checked_add(bc)
        .ok_or_else(|| "the peak does not fit 64 bits".to_string())?;
    let macs = roles.iter().try_fold(1u64, |total, &(_, extent)| {
        total
            .checked_mul(extent)
            .ok_or_else(|| "the multiply-add count does not fit 64 bits".to_string())
    })?;
    let (m, n, k, batch) = (side('M')?, side('N')?, side('K')?, side('B')?);
    if !roles.iter().any(|(role, _)| *role == 'S') {
        let mnkb = m
            .checked_mul(n)
            .and_then(|mn| mn.checked_mul(k))
            .and_then(|mnk| mnk.checked_mul(batch))
            .ok_or_else(|| "m*n*k*batch does not fit 64 bits".to_string())?;
        if mnkb != macs {
            return Err(format!("macs are m*n*k*batch: {macs} is not {mnkb}"));
        }
    }
    Ok(Numbers {
        a: ba,
        b: bb,
        c: bc,
        footprint,
        peak,
        m,
        n,
        k,
        batch,
        macs,
    })
}

impl SeedManifest {
    /// A manifest from its JSON text, checked against itself.
    pub fn parse(text: &str) -> Result<SeedManifest, SeedError> {
        let raw: Raw = serde_json::from_str(text)
            .map_err(|e| SeedError::Manifest(format!("not a manifest of schema {SCHEMA}: {e}")))?;
        let mut problems = Vec::new();
        if raw.schema != SCHEMA {
            problems.push(format!(
                "the manifest is schema {}, not {SCHEMA}",
                raw.schema
            ));
        }
        let systems: BTreeMap<String, BTreeMap<String, u64>> = raw
            .systems
            .iter()
            .map(|(system, raw)| (system.clone(), raw.extents.clone()))
            .collect();
        for (system, extents) in &systems {
            if extents.is_empty() {
                problems.push(format!("system {system} has no extents"));
            }
            for (domain, extent) in extents {
                if *extent == 0 {
                    problems.push(format!("system {system}: domain {domain} has extent 0"));
                }
            }
        }
        let momentum = raw.momentum;
        let mesh = Mesh::new(&momentum.mesh);
        if let Err(error) = &mesh {
            problems.push(format!("momentum.mesh {:?} {error}", momentum.mesh));
        }
        let mut momentum_problems = Vec::new();
        if momentum.domain != MOMENTUM {
            momentum_problems.push(format!(
                "momentum.domain is {:?}, not {MOMENTUM:?}",
                momentum.domain
            ));
        }
        if momentum.gamma_index != 0 {
            momentum_problems.push(format!(
                "momentum.gamma_index is {}, not 0",
                momentum.gamma_index
            ));
        }
        if let Ok(mesh) = mesh {
            if mesh.nk() != momentum.nk {
                momentum_problems.push(format!(
                    "momentum.nk is {}, but the mesh {:?} has {} k-points",
                    momentum.nk,
                    momentum.mesh,
                    mesh.nk()
                ));
            }
        }
        let binding = RecordBinding {
            file: momentum.record.file.clone(),
            schema: momentum.record.schema.clone(),
            sha256: momentum.record.sha256.clone(),
        };
        if binding.file.is_empty() || binding.schema.is_empty() {
            momentum_problems.push("momentum.record names no file or schema".to_string());
        }
        if !is_sha256(&binding.sha256) {
            momentum_problems.push(format!(
                "momentum.record.sha256 is {:?}, not a 64-digit lowercase digest",
                binding.sha256
            ));
        }
        problems.extend(momentum_problems.iter().cloned());

        let mut tensors: BTreeMap<String, Tensor> = BTreeMap::new();
        for (id, tensor) in &raw.tensors {
            let system = id.split(':').next().unwrap_or_default().to_string();
            if !systems.contains_key(&system) {
                problems.push(format!("{id}: its system {system:?} has no extents"));
            }
            let mut tensor_problems = Vec::new();
            let (labels, extents) = match (
                tensor.index_domains.as_deref(),
                tensor.labels.as_deref(),
                tensor.extents.as_deref(),
            ) {
                (Some(domains), None, None) => {
                    let (labels, extents) =
                        axes_of(domains, &system, &systems, &mut tensor_problems);
                    (labels, extents)
                }
                (None, Some(labels), Some(extents))
                    if !labels.is_empty() && !extents.is_empty() =>
                {
                    if labels.chars().count() != extents.len() {
                        tensor_problems.push(format!(
                            "{id}: {} axis names for {} extents",
                            labels.chars().count(),
                            extents.len()
                        ));
                    }
                    (labels.to_string(), extents.to_vec())
                }
                (Some(_), _, _) | (None, _, _) => {
                    tensor_problems.push(format!(
                        "{id}: a tensor has index domains, or labels and extents, and not both \
                         or neither"
                    ));
                    (String::new(), Vec::new())
                }
            };
            let spec = ScopeSpec::new(&tensor.scope)
                .map_err(|problem| tensor_problems.push(format!("{id}: {problem}")))
                .ok();
            let structure = if tensor.scope.exactly_real {
                Structure::ExactlyReal
            } else {
                Structure::Complex
            };
            let storage_dtype = tensor.storage_dtype.as_deref().and_then(|dtype| {
                DType::parse(dtype).or_else(|| {
                    tensor_problems
                        .push(format!("{id}: storage dtype {dtype:?} is not c64 or f64"));
                    None
                })
            });
            problems.append(&mut tensor_problems);
            if let Some(spec) = spec {
                tensors.insert(
                    id.clone(),
                    Tensor {
                        system,
                        labels,
                        index_domains: tensor.index_domains.clone(),
                        extents,
                        structure,
                        table: tensor.scope.clone(),
                        spec,
                        storage_dtype,
                    },
                );
            }
        }

        let mut rows: Vec<Row> = Vec::with_capacity(raw.rows.len());
        let mut names = BTreeSet::new();
        for raw_row in &raw.rows {
            let name = format!("{}/{}", raw_row.corpus, raw_row.case);
            if raw_row.corpus.is_empty() || raw_row.case.is_empty() || raw_row.case.contains('/') {
                problems.push(format!("{name}: a row is `corpus/case` of non-empty parts"));
            }
            if !names.insert(name.clone()) {
                problems.push(format!("{name}: two rows have one name"));
            }
            if !matches!(raw_row.tier, 1 | 2) {
                problems.push(format!("{name}: tier {} is not 1 or 2", raw_row.tier));
            }
            let mut row_problems = Vec::new();
            let equation = Equation::parse(&raw_row.equation);
            let domains = parse_domains(&raw_row.index_domains);
            let mut operands: [Option<OperandRef>; 3] = [None, None, None];
            let mut operand_system: Option<String> = None;
            let operands_raw = [
                &raw_row.operands.a,
                &raw_row.operands.b,
                &raw_row.operands.c,
            ];
            for role in Role::ALL {
                let Some(operand) = operands_raw[role.index()] else {
                    continue;
                };
                let at = format!("{name}: operand {}", role.name());
                match tensors.get(&operand.tensor) {
                    Some(tensor) => {
                        // Every operand of a row is of one system, the one
                        // the row's extents are derived at: an operand of
                        // another system would be given extents that are not
                        // its own.  A realized row's operands are parents the
                        // realization reads a part of, checked there.
                        match &operand_system {
                            None => operand_system = Some(tensor.system.clone()),
                            Some(first)
                                if raw_row.realization.is_none() && *first != tensor.system =>
                            {
                                row_problems.push(format!(
                                    "{at} is {} of system {:?}, but the row's first operand is of \
                                     system {first:?}: a row's operands are of one system, the one \
                                     its extents are derived at",
                                    operand.tensor, tensor.system
                                ));
                            }
                            Some(_) => {}
                        }
                        operands[role.index()] = Some(OperandRef {
                            tensor: operand.tensor.clone(),
                            view: operand.view,
                        });
                    }
                    None => row_problems.push(format!(
                        "{at} names the undefined tensor {}",
                        operand.tensor
                    )),
                }
            }
            let Some(system) = operand_system else {
                problems.push(format!("{name}: a row names no operand of the manifest"));
                continue;
            };
            let base = match systems.get(&system) {
                Some(base) => base,
                None => {
                    problems.push(format!("{name}: its system {system:?} has no extents"));
                    continue;
                }
            };
            let (equation, domains) = match (equation, domains) {
                (Ok(equation), Ok(domains)) => (equation, domains),
                (Err(problem), _) => {
                    problems.push(format!("{name}: {problem}"));
                    continue;
                }
                (_, Err(problem)) => {
                    problems.push(format!("{name}: {problem}"));
                    continue;
                }
            };
            let numbers = match derive(&equation, &domains, base) {
                Ok(numbers) => numbers,
                Err(problem) => {
                    problems.push(format!("{name}: {problem}"));
                    continue;
                }
            };
            // Every operand tensor has the extents of its labels; a realized
            // or stated row's operands are parents the realization reads a
            // part of, checked by the realization instead.
            for role in Role::ALL
                .into_iter()
                .filter(|_| raw_row.realization.is_none())
            {
                let Some(operand) = &operands[role.index()] else {
                    continue;
                };
                let text = equation.text(role);
                let wanted: Option<Vec<u64>> = text
                    .chars()
                    .map(|label| {
                        domains
                            .iter()
                            .find(|&&(found, _)| found == label)
                            .and_then(|(_, domain)| base.get(domain))
                            .copied()
                    })
                    .collect();
                let tensor = &tensors[&operand.tensor];
                if wanted.as_ref() != Some(&tensor.extents) {
                    row_problems.push(format!(
                        "{name}: operand {} is {} with extents {:?}, but its labels {text:?} have \
                         {wanted:?} at the reference extents",
                        role.name(),
                        operand.tensor,
                        tensor.extents
                    ));
                }
            }
            let realization = raw_row.realization.as_ref().and_then(|realization| {
                realization_of(
                    realization,
                    &name,
                    raw_row.tier,
                    &equation,
                    &domains,
                    &systems,
                    &tensors,
                    &numbers,
                    &operands,
                    &mut row_problems,
                )
            });
            if !row_problems.is_empty() {
                problems.append(&mut row_problems);
                continue;
            }
            rows.push(Row {
                corpus: raw_row.corpus.clone(),
                case: raw_row.case.clone(),
                equation: raw_row.equation.clone(),
                index_domains: raw_row.index_domains.clone(),
                tier: raw_row.tier,
                system,
                operands,
                footprint_bytes: numbers.footprint,
                peak_bytes: numbers.peak,
                operand_bytes: [numbers.a, numbers.b, numbers.c],
                gemm: Gemm {
                    m: numbers.m,
                    n: numbers.n,
                    k: numbers.k,
                    batch: numbers.batch,
                },
                realization,
            });
        }
        if problems.is_empty() {
            Ok(SeedManifest {
                base_seed_default: raw.base_seed_default,
                systems,
                tensors,
                rows,
                momentum: Momentum {
                    domain: momentum.domain,
                    mesh: mesh.expect("a mesh, checked above"),
                    gamma_index: momentum.gamma_index,
                    record: binding,
                },
            })
        } else {
            Err(SeedError::Manifest(problems.join("\n")))
        }
    }

    /// The vendored manifest: its pin is checked before the text is read,
    /// and its counts are the accepted ones.
    pub fn vendored() -> Result<SeedManifest, SeedError> {
        vendored::check_pins().map_err(SeedError::Manifest)?;
        let manifest = Self::parse(vendored::MANIFEST)?;
        manifest.check_accepted().map_err(SeedError::Manifest)?;
        Ok(manifest)
    }

    /// Whether `text` is the record the manifest's `momentum.record` binds,
    /// and the record the manifest's mesh and rows name: it is the bytes of
    /// the digest the binding names, of the schema the binding names;
    /// [`Record::parse`] reads it only if it passed; its reference mesh is
    /// the manifest's, with the manifest's k-point count and Gamma point, and
    /// its pinned kconserv digest is what the mesh gives; and it realizes and
    /// states exactly the manifest's rows, every realized row of the two CCSD
    /// corpora counted by the record's own call table.  The record, on
    /// success.
    ///
    /// # Errors
    ///
    /// A word of what the binding or the record contradicts.
    pub fn check_record(&self, text: &str) -> Result<Record, String> {
        let binding = &self.momentum.record;
        let prefix = |problem: String| format!("momentum.record {}: {problem}", binding.file);
        if binding.file != vendored::RECORD_FILE {
            return Err(prefix(format!(
                "names {:?}, not the vendored {:?}",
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
        let momentum = &self.momentum;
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
        let with_status = |status: &'static str| {
            sorted(
                self.rows
                    .iter()
                    .filter(|row| row.realization.as_ref().is_some_and(|r| r.name() == status))
                    .map(|row| row.name())
                    .collect(),
            )
        };
        let mut problems = Vec::new();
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
        // The route's outer-call counts are the record's own words: the
        // manifest asks only that every realized row of the two CCSD corpora
        // is counted by them.
        for row in self.rows.iter().filter(|row| {
            row.realization
                .as_ref()
                .is_some_and(|r| r.name() == "realized")
        }) {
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

    /// SHA-256 over the bits of every scope-table number the generator
    /// reads, tensors in id order
    /// ([`crate::seed::scope::scope_floats_sha256`]).  It pins what the
    /// decimal-to-binary conversion produced, against the package's own
    /// doubles.
    pub fn scope_floats_sha256(&self) -> String {
        scope_floats_sha256(self.tensors.values().map(|tensor| &tensor.table))
    }

    /// SHA-256 over the integers of every row, rows in order: the footprint,
    /// the peak, the bytes of A, B and C, `m`, `n`, `k`, `batch` and the
    /// tier, each as a little-endian `u64`.  Every number is derived here
    /// from the row's equation, domains and extents; the digest pins the
    /// derived integer values, which the corpus's builder checks against the
    /// selection (`corpus/selection/selection.csv`).
    pub fn row_integers_sha256(&self) -> String {
        let mut hash = Sha256::new();
        for row in &self.rows {
            let Row {
                footprint_bytes,
                peak_bytes,
                operand_bytes,
                gemm,
                tier,
                ..
            } = row;
            for value in [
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

    /// The counts of the accepted manifest: 70 rows (63 tier 1, 7 tier 2),
    /// 121 tensors (119 with index domains, 2 side files), 14 rows with a
    /// realization (12 realized, 2 stated only), 14 exactly-real tensors (8
    /// stored float64), and the 3x3x3 reference mesh of 27 k-points whose
    /// derived kconserv has the pinned digest.
    pub fn check_accepted(&self) -> Result<(), String> {
        let rows = |test: fn(&Row) -> bool| self.rows.iter().filter(|row| test(row)).count();
        let tensors =
            |test: fn(&Tensor) -> bool| self.tensors.values().filter(|tensor| test(tensor)).count();
        let counts = [
            ("rows", self.rows.len(), 70),
            ("tier-1 rows", rows(|row| row.tier == 1), 63),
            (
                "realized rows",
                rows(|row| {
                    row.realization
                        .as_ref()
                        .is_some_and(|r| r.name() == "realized")
                }),
                12,
            ),
            (
                "plan-only rows",
                rows(|row| {
                    row.realization
                        .as_ref()
                        .is_some_and(|r| r.name() == "plan_only")
                }),
                2,
            ),
            ("tensors", self.tensors.len(), 121),
            (
                "tensors with index domains",
                tensors(|tensor| tensor.index_domains.is_some()),
                119,
            ),
            (
                "side files without domains",
                tensors(|tensor| tensor.index_domains.is_none()),
                2,
            ),
            (
                "exactly-real tensors",
                tensors(|tensor| tensor.structure == Structure::ExactlyReal),
                14,
            ),
            (
                "float64-stored tensors",
                tensors(|tensor| tensor.storage_dtype == Some(DType::F64)),
                8,
            ),
            ("k-points of the reference mesh", self.momentum.nk(), 27),
            (
                "the reference mesh's kconserv digest",
                usize::from(
                    self.momentum.mesh.digest().as_deref() == Ok(REFERENCE_KCONSERV_SHA256),
                ),
                1,
            ),
        ];
        let problems: Vec<String> = counts
            .iter()
            .filter(|(_, got, want)| got != want)
            .map(|(what, got, want)| format!("{what}: {got}, not {want}"))
            .collect();
        match problems.is_empty() {
            true => Ok(()),
            false => Err(problems.join("; ")),
        }
    }

    /// Resolves a row's call into the tensors and extents an engine runs, at
    /// the manifest's reference extents; otherwise, every reason it cannot.
    ///
    /// An operand's labels are the equation's, positionally: a tensor's own
    /// labels only name its stored axes.  The call is refused when a tensor
    /// has no reference extents, or its extents differ from the equation's;
    /// such a row is not generated, with any extents.
    pub fn plan(&self, index: usize) -> Result<SitePlan, Vec<String>> {
        let row = &self.rows[index];
        let name = row.name();
        match &row.realization {
            // Stated so that nothing is left undescribed, and never built.
            Some(Realization::PlanOnly { reason, sites }) => {
                return Err(vec![format!(
                    "{name}: plan only, tier 2 ({sites} call site(s) stated): {reason}"
                )]);
            }
            Some(Realization::Realized(_)) => {
                return self.plan_realized_at(index, &self.systems[&row.system]);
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
        let extents = &self.systems[&row.system];

        // The tensor of each operand.
        let mut operands: [Option<PlannedOperand>; 3] = [None, None, None];
        for role in Role::ALL {
            let Some(operand) = &row.operands[role.index()] else {
                continue;
            };
            match self.tensors.get(&operand.tensor) {
                Some(tensor) => {
                    operands[role.index()] = Some(PlannedOperand {
                        tensor: operand.tensor.clone(),
                        view: operand.view,
                        extents: tensor.extents.clone(),
                    });
                }
                None => problems.push(format!(
                    "{name}: operand {} names the undefined tensor {}",
                    role.name(),
                    operand.tensor
                )),
            }
        }

        // The extent of every label, in order of first appearance over the
        // output, A and B.
        let mut labels: Vec<(char, u64)> = Vec::new();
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
                        "{name}: label {label} has no extent in system {}",
                        row.system
                    )),
                }
            }
        }

        // Every tensor has the extents of its labels.
        for role in Role::ALL {
            let Some(operand) = &operands[role.index()] else {
                continue;
            };
            let text = equation.text(role);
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
        match problems.is_empty() {
            true => Ok(SitePlan {
                equation,
                labels,
                operands,
            }),
            false => Err(problems),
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

/// The axes of a tensor from its index domains: the labels, and the extents
/// the system gives their domains; a problem names the label and the domain.
fn axes_of(
    domains: &str,
    system: &str,
    systems: &BTreeMap<String, BTreeMap<String, u64>>,
    problems: &mut Vec<String>,
) -> (String, Vec<u64>) {
    let parsed = match parse_domains(domains) {
        Ok(parsed) => parsed,
        Err(problem) => {
            problems.push(problem);
            return (String::new(), Vec::new());
        }
    };
    let base = systems.get(system);
    let mut labels = String::new();
    let mut extents = Vec::with_capacity(parsed.len());
    for (label, domain) in &parsed {
        labels.push(*label);
        match base.and_then(|base| base.get(domain)) {
            Some(&extent) if extent > 0 => extents.push(extent),
            Some(_) => problems.push(format!(
                "{system}: domain {domain} has extent 0, for label {label}"
            )),
            None => problems.push(format!(
                "label {label} of domain {domain:?} has no extent in system {system}"
            )),
        }
    }
    (labels, extents)
}

/// One operand of a realized call or of a stated call site: resolved
/// against the operand's labels and the call's metadata, and checked against
/// its tensor, its equation and its system.
fn read_of(
    role: Role,
    raw: &RawRead,
    labels: &str,
    metadata: &[String],
    domains: &[(char, String)],
    systems: &BTreeMap<String, BTreeMap<String, u64>>,
    tensors: &BTreeMap<String, Tensor>,
    counted: Option<u64>,
    where_: &str,
    problems: &mut Vec<String>,
) -> Option<Read> {
    let operand: Vec<char> = labels.chars().collect();
    let Some(tensor) = tensors.get(&raw.tensor) else {
        problems.push(format!(
            "{where_}: operand {}: read from the undefined tensor {}",
            role.name(),
            raw.tensor
        ));
        return None;
    };
    macro_rules! refuse {
        ($what:expr $(,)?) => {
            refused(problems, where_, role, &raw.tensor, $what)
        };
    }
    let parent: &[u64] = &tensor.extents;
    let Some(axes) = tensor
        .index_domains
        .as_deref()
        .and_then(|d| parse_domains(d).ok())
    else {
        refuse!("no index domains: a side file is not a parent".to_string());
        return None;
    };
    let momenta = raw.momenta.len();
    if axes.len() != parent.len()
        || !axes
            .iter()
            .enumerate()
            .all(|(axis, (_, domain))| (domain == MOMENTUM) == (axis < momenta))
    {
        let counted = axes.iter().filter(|(_, domain)| domain == MOMENTUM).count();
        refuse!(format!(
            "{momenta} momentum axes are indexed, of the {counted} it has"
        ));
        return None;
    }
    if parent.len() != momenta + raw.axes.len() {
        refuse!(format!(
            "{} axes are indexed, of the {} it has",
            momenta + raw.axes.len(),
            parent.len()
        ));
        return None;
    }
    let extents: Option<Vec<u64>> = operand
        .iter()
        .map(|&label| {
            domains
                .iter()
                .find(|&&(seen, _)| seen == label)
                .and_then(|(_, domain)| systems.get(&tensor.system).and_then(|s| s.get(domain)))
                .copied()
        })
        .collect();
    let Some(extents) = extents else {
        refuse!("a label has no extent in the system".to_string());
        return None;
    };
    let mut taken = Vec::new();
    let mut sources: Vec<Expr> = Vec::with_capacity(parent.len());
    for expr in &raw.momenta {
        sources.push(resolve(
            expr, labels, metadata, &mut taken, where_, problems,
        ));
    }
    let left: Vec<usize> = (0..operand.len())
        .filter(|position| !taken.contains(position))
        .collect();
    let mut block: Vec<usize> = Vec::with_capacity(raw.axes.len());
    for label in raw.axes.chars() {
        match operand.iter().position(|&found| found == label) {
            Some(position) if !block.contains(&position) && left.contains(&position) => {
                block.push(position);
            }
            _ => {
                let left: String = left.iter().map(|&p| operand[p]).collect();
                refuse!(format!(
                    "the block axes are read as {:?}; they are the operand's labels {left:?}",
                    raw.axes
                ));
                return None;
            }
        }
    }
    // Distinct: a label may feed more than one momentum axis.
    let mut leading = taken.clone();
    leading.sort_unstable();
    leading.dedup();
    if leading != (0..leading.len()).collect::<Vec<usize>>() {
        refuse!(
            "the labels its momentum axes read are not a leading part of the operand".to_string()
        );
        return None;
    }
    let elements = extents
        .iter()
        .try_fold(1u64, |total, &extent| total.checked_mul(extent));
    let Some(elements) = elements else {
        refuse!("the operand's elements do not fit 64 bits".to_string());
        return None;
    };
    let Some(bytes) = elements.checked_mul(BYTES_PER_ELEMENT) else {
        refuse!("the operand's bytes do not fit 64 bits".to_string());
        return None;
    };
    if let Some(counted) = counted {
        if bytes != counted {
            refuse!(format!(
                "the realization builds {bytes} bytes of operand {}, the row counts {counted}",
                role.name()
            ));
            return None;
        }
    }
    Some(Read {
        tensor: raw.tensor.clone(),
        labels: labels.to_string(),
        extents,
        conj: raw.conj,
        momenta,
        sources: sources
            .into_iter()
            .chain(block.into_iter().map(Expr::Label))
            .collect(),
        parent: parent.to_vec(),
        elements,
        bytes,
    })
}

/// A problem of an operand's read: the call, the operand, the tensor and
/// what is wrong.
fn refused(problems: &mut Vec<String>, where_: &str, role: Role, tensor: &str, what: String) {
    problems.push(format!(
        "{where_}: operand {} reads {tensor}: {what}",
        role.name()
    ));
}

/// The names of a call's metadata: none empty, no two equal, and none a
/// label of the equation it belongs to.
fn check_metadata(names: &[String], equation: &str, where_: &str, problems: &mut Vec<String>) {
    let labels: Vec<char> = equation
        .split("->")
        .next()
        .unwrap_or("")
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if names.iter().any(String::is_empty) {
        problems.push(format!("{where_}: a name of the call's metadata is empty"));
    }
    let mut distinct = names.to_vec();
    distinct.sort();
    distinct.dedup();
    if distinct.len() != names.len() {
        problems.push(format!(
            "{where_}: the names of the call's metadata {names:?} are not distinct"
        ));
    }
    if let Some(label) = names
        .iter()
        .find(|label| label.chars().count() == 1 && labels.contains(&label.chars().next().unwrap()))
    {
        problems.push(format!(
            "{where_}: {label:?} is a name of the call's metadata and a label of the equation"
        ));
    }
}

/// A row's realization, checked against its equation, its labels' extents
/// and its tensors; `None` where the row has none.
fn realization_of(
    raw: &RawRealization,
    name: &str,
    tier: u8,
    equation: &Equation,
    domains: &[(char, String)],
    systems: &BTreeMap<String, BTreeMap<String, u64>>,
    tensors: &BTreeMap<String, Tensor>,
    numbers: &Numbers,
    operands: &[Option<OperandRef>; 3],
    problems: &mut Vec<String>,
) -> Option<Realization> {
    let counted = [numbers.a, numbers.b, numbers.c];
    match raw {
        RawRealization::PlanOnly {
            metadata: names,
            reason,
            sites,
        } => {
            check_metadata(names, &equation_string(equation), name, problems);
            if tier != 2 {
                problems.push(format!("{name}: a row that is only stated is of tier {tier}, not 2: it is never generated, and a tier-1 row is"));
            }
            if reason.is_empty() {
                problems.push(format!("{name}: the row is only stated and says no reason"));
            }
            for (index, site) in sites.iter().enumerate() {
                let row_equation = equation_string(equation);
                let text = site.equation.as_deref().unwrap_or(&row_equation);
                let stated = match Equation::parse(text) {
                    Ok(stated) => stated,
                    Err(problem) => {
                        problems.push(format!("{name}: call site {index}: {problem}"));
                        continue;
                    }
                };
                check_metadata(
                    &site.metadata,
                    text,
                    &format!("{name}, call site {index}"),
                    problems,
                );
                for role in [Role::A, Role::B] {
                    read_of(
                        role,
                        if role == Role::A { &site.a } else { &site.b },
                        stated.text(role),
                        &site.metadata,
                        domains,
                        systems,
                        tensors,
                        None,
                        &format!("{name}, call site {index}"),
                        problems,
                    );
                }
            }
            Some(Realization::PlanOnly {
                reason: reason.clone(),
                sites: sites.len(),
            })
        }
        RawRealization::Realized {
            metadata: names,
            r#loop,
            coefficient,
            a,
            b,
            alias,
            kc,
        } => {
            check_metadata(names, &equation_string(equation), name, problems);
            if tier != 1 {
                problems.push(format!(
                    "{name}: a realized row is of tier {tier}, not 1: tier 2 is never generated"
                ));
            }
            if r#loop.is_empty() || coefficient.is_empty() {
                problems.push(format!("{name}: the realization says neither how the calls are made nor its coefficient"));
            }
            let a = read_of(
                Role::A,
                a,
                equation.text(Role::A),
                names,
                domains,
                systems,
                tensors,
                Some(counted[0]),
                name,
                problems,
            );
            let b = read_of(
                Role::B,
                b,
                equation.text(Role::B),
                names,
                domains,
                systems,
                tensors,
                Some(counted[1]),
                name,
                problems,
            );
            if let (Some(a), Some(b)) = (&a, &b) {
                if tensors[&a.tensor].system != tensors[&b.tensor].system {
                    problems.push(format!(
                        "{name}: operand A is read from {} and B from {}, of another system",
                        a.tensor, b.tensor
                    ));
                }
                // One array: the same parent, read axis for axis the same
                // way, at the same extents.  The operands' own labels may
                // differ: the route hands one T1 array as `ria` and as `sjb`.
                let one = a.tensor == b.tensor
                    && a.conj == b.conj
                    && a.momenta == b.momenta
                    && a.sources == b.sources
                    && a.extents == b.extents;
                if one != *alias {
                    problems.push(format!(
                        "{name}: the realization says A and B are {} one array, and the reads {}",
                        if *alias { "" } else { "not" },
                        if one { "are" } else { "are not" }
                    ));
                }
            }
            for role in [Role::A, Role::B] {
                let read = [a.as_ref(), b.as_ref()][role.index()];
                let Some(read) = read else { continue };
                match operands[role.index()].as_ref() {
                    Some(operand) if operand.tensor == read.tensor && operand.view.is_none() => {}
                    Some(operand) => problems.push(format!(
                        "{name}: operand {} is declared {:?}, but the realization reads {} with the conjugate written out",
                        role.name(),
                        (operand.tensor.as_str(), operand.view.map(View::name)),
                        read.tensor
                    )),
                    None => problems.push(format!(
                        "{name}: the realization reads an operand {}, which the row does not name",
                        role.name()
                    )),
                }
            }
            if operands[Role::C.index()].is_some() {
                problems.push(format!("{name}: a realized row names an output tensor"));
            }
            let sector = kc.as_ref().map(|of| Sector {
                name: "kc".to_string(),
                of: resolve(
                    of,
                    "",
                    names,
                    &mut Vec::new(),
                    &format!("{name}: the sector"),
                    problems,
                ),
            });
            if sector.is_some() && !names.iter().any(|n| n == "kc") {
                problems.push(format!("{name}: the realization gives the k-point of the metadata kc, which the call's metadata does not name"));
            }
            Some(Realization::Realized(Box::new(Realized {
                metadata: names.clone(),
                calls: r#loop.clone(),
                coefficient: coefficient.clone(),
                a: a?,
                b: b?,
                alias: *alias,
                sector,
            })))
        }
    }
}

fn equation_string(equation: &Equation) -> String {
    let c = equation.c.as_deref().unwrap_or("");
    format!("{},{}->{c}", equation.a, equation.b)
}

/// An index expression as stored, resolved: the Gamma point, the position
/// of a label of the operand, the position of a name of the call's metadata,
/// or `kconserv[a, b, c]` of three.  The operand's labels the expression
/// reads are collected in `taken`; one that resolves to nothing is named and
/// read as the Gamma point.
fn resolve(
    raw: &RawExpr,
    labels: &str,
    metadata: &[String],
    taken: &mut Vec<usize>,
    where_: &str,
    problems: &mut Vec<String>,
) -> Expr {
    macro_rules! refuse {
        ($what:expr $(,)?) => {{
            problems.push(format!("{where_}: the realization: {}", $what));
            Expr::Gamma
        }};
    }
    match raw {
        RawExpr::Name(text) => {
            if text == "0" {
                Expr::Gamma
            } else if let Some(position) = metadata.iter().position(|name| name == text) {
                Expr::Meta(position)
            } else if let Some(position) =
                labels.chars().position(|label| label.to_string() == *text)
            {
                taken.push(position);
                Expr::Label(position)
            } else {
                refuse!(format!(
                    "{text:?} is neither the Gamma point, a name of the call's metadata \
                     {metadata:?}, nor a label of {labels:?}"
                ))
            }
        }
        RawExpr::K(parts) => match parts.as_slice() {
            [RawExpr::Name(k), a, b, c] if k == "K" => Expr::K(
                Box::new(resolve(a, labels, metadata, taken, where_, problems)),
                Box::new(resolve(b, labels, metadata, taken, where_, problems)),
                Box::new(resolve(c, labels, metadata, taken, where_, problems)),
            ),
            _ => refuse!(format!("{parts:?} is not [\"K\", a, b, c]")),
        },
    }
}

// ---------------------------------------------------------------- raw shapes --

#[derive(Deserialize)]
struct Raw {
    schema: String,
    base_seed_default: u64,
    systems: BTreeMap<String, RawSystem>,
    momentum: RawMomentum,
    tensors: BTreeMap<String, RawTensor>,
    rows: Vec<RawRow>,
}

/// A reference system: the extent of every index domain.
#[derive(Deserialize)]
struct RawSystem {
    extents: BTreeMap<String, u64>,
}

#[derive(Deserialize)]
struct RawMomentum {
    domain: String,
    nk: usize,
    mesh: Vec<usize>,
    gamma_index: usize,
    record: RawRecordBinding,
}

/// What `momentum.record` states, as the manifest writes it.
#[derive(Debug, Deserialize)]
struct RawRecordBinding {
    file: String,
    schema: String,
    sha256: String,
}

#[derive(Deserialize)]
struct RawTensor {
    #[serde(default)]
    index_domains: Option<String>,
    #[serde(default)]
    labels: Option<String>,
    #[serde(default)]
    extents: Option<Vec<u64>>,
    #[serde(default)]
    storage_dtype: Option<String>,
    scope: ScopeTable,
}

#[derive(Deserialize)]
struct RawRow {
    corpus: String,
    case: String,
    equation: String,
    index_domains: String,
    tier: u8,
    operands: RawOperands,
    #[serde(default)]
    realization: Option<RawRealization>,
}

/// A row's operands by role; `None` where the row has no such operand.
#[derive(Deserialize, Default)]
struct RawOperands {
    #[serde(rename = "A", default)]
    a: Option<RawOperand>,
    #[serde(rename = "B", default)]
    b: Option<RawOperand>,
    #[serde(rename = "C", default)]
    c: Option<RawOperand>,
}

#[derive(Deserialize)]
struct RawOperand {
    tensor: String,
    #[serde(default)]
    view: Option<View>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawRealization {
    Realized {
        metadata: Vec<String>,
        #[serde(rename = "loop")]
        r#loop: String,
        coefficient: String,
        #[serde(rename = "A")]
        a: RawRead,
        #[serde(rename = "B")]
        b: RawRead,
        alias: bool,
        #[serde(default)]
        kc: Option<RawExpr>,
    },
    PlanOnly {
        metadata: Vec<String>,
        reason: String,
        sites: Vec<RawSite>,
    },
}

#[derive(Deserialize)]
struct RawSite {
    #[serde(default)]
    equation: Option<String>,
    metadata: Vec<String>,
    #[serde(rename = "A")]
    a: RawRead,
    #[serde(rename = "B")]
    b: RawRead,
}

#[derive(Deserialize)]
struct RawRead {
    tensor: String,
    conj: bool,
    momenta: Vec<RawExpr>,
    axes: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawExpr {
    Name(String),
    K(Vec<RawExpr>),
}

#[cfg(test)]
mod tests;
