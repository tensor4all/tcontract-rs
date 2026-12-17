//! The ZQCBench seed corpus: the runtime contract between the corpus and
//! the seed generator, and the only per-corpus case/tensor artifact a run
//! reads (the shared normative constants are the generator contract's,
//! [`crate::seed::contract`]).  The corpus is compiled in as generated Rust
//! ([`crate::seed::static_corpus`]); the corpus repository's JSON manifest is
//! a development source the harness neither vendors nor parses.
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
//! equation, index domains and system extents ([`Numbers::of`]) as the corpus's
//! `derive.py` derives them and checks them against the selection.  The
//! evidence -- scope provenance, recordings, canonical-call choices, anchors
//! -- stays in the corpus repository; a run needs none of it.
//!
//! The corpus is built once from the generated static specs
//! ([`crate::seed::static_corpus`]), constructed with the checks the manifest reader
//! made: every extent, byte count and GEMM side derived; a tensor's scope
//! floats are checked from their exact bits when the tensor's scope is first
//! prepared ([`Tensor::scope_spec`]). [`SeedManifest::check_accepted`] holds the counts of
//! the accepted corpus. The corpus binds the executable Rule 2A contract to
//! the record it was accepted by: `momentum.record` names the record's file,
//! schema and SHA-256, and the tests' `check_record` holds
//! `call_realizations.json` to that binding and to the mesh and rows.
//! [`SeedManifest::plan`] resolves a call of a row into the tensors and
//! extents an engine runs, or says why it cannot; for a realized row the
//! operands are what its reads build at the reference extents.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use crate::seed::generator::DType;
use crate::seed::momentum::Mesh;
#[cfg(test)]
use crate::seed::record::Record;
use crate::seed::scope::{scope_floats_sha256, ScopeSpec, ScopeTable};
#[cfg(test)]
use crate::seed::sha256::sha256;
use crate::seed::sha256::{hex, Sha256};
use crate::seed::static_corpus as statics;
#[cfg(test)]
use crate::seed::vendored;
use crate::seed::SeedError;

/// The built corpus with `alter` had its way with it: what a wrong
/// generated file would have built, for the record-binding and mesh
/// refusals to be tested against.
#[cfg(test)]
pub(crate) fn build(alter: impl FnOnce(&mut SeedManifest)) -> SeedManifest {
    let mut manifest = construct();
    alter(&mut manifest);
    manifest
}

/// The digest of kconserv of the reference mesh, as the record and the
/// manifest pin it: the table the package used to store, reproduced from
/// the mesh by [`Mesh::digest`].
pub const REFERENCE_KCONSERV_SHA256: &str =
    "526c4d9840e4bc7c513aed48aa585f542dbfb05bddda03b209fb2c0703723e5c";

/// The index domain of a momentum axis.
const MOMENTUM: &str = "nk";

/// The spec types the generated corpus fills
/// ([`crate::seed::static_corpus`]): the shapes of the stored data, without
/// anything the runtime derives. Every float is stored as its exact
/// IEEE-754 bits and converted with `f64::from_bits`; every extent, byte
/// count and GEMM side is computed from the equation, domains and system.
///
/// A reference system: its name, and the extent of every index domain.
pub type SystemSpec = (&'static str, &'static [(&'static str, u64)]);

/// A scope table as stored: the four generator inputs of a tensor as exact
/// bits, shared by every tensor whose inputs are the same bits
/// ([`crate::seed::static_corpus::SCOPES`]).
pub struct SpecScope {
    pub zero_bits: u64,
    pub im_bits: u64,
    pub exactly_real: bool,
    /// `log2 |x|` at the contract's quantile levels, as exact bits; `None`
    /// for an all-zero scope.
    pub quantiles: Option<&'static [u64]>,
}

/// One tensor of the shared registry: its stored axes, its index domains
/// (or its recorded extents, for a side file), its storage dtype, and the
/// position of its scope table.
pub struct TensorSpec {
    pub id: &'static str,
    pub labels: Option<&'static str>,
    pub domains: Option<&'static str>,
    pub extents: &'static [u64],
    pub storage: Option<&'static str>,
    /// The tensor's scope: its position in the deduplicated
    /// [`crate::seed::static_corpus::SCOPES`].
    pub scope: usize,
}

/// An operand a row names: the tensor, and a view where it is one array
/// with another.
pub struct SpecOperand {
    pub tensor: &'static str,
    pub view: Option<View>,
}

/// A row of the corpus: its equation, its index domains, its tier, its
/// concrete operands, and its Rule 2A realization, stated or realized.
pub struct RowSpec {
    /// `corpus/case`.
    pub name: &'static str,
    pub equation: &'static str,
    pub domains: &'static str,
    pub tier: u8,
    pub operands: [Option<SpecOperand>; 3],
    pub realization: Option<SpecRealization>,
}

/// One operand of a realized call or of a stated call site, as stored: the
/// parent, whether the route hands the conjugate, one index expression per
/// momentum axis, and the block axes as the operand's labels.
pub struct SpecRead {
    pub tensor: &'static str,
    pub conj: bool,
    pub momenta: &'static [SpecExpr],
    pub axes: &'static str,
}

/// A call site a plan-only row states.
pub struct SpecSite {
    pub equation: Option<&'static str>,
    pub metadata: &'static [&'static str],
    pub a: SpecRead,
    pub b: SpecRead,
}

/// A row's realization, as stored.
pub enum SpecRealization {
    Realized {
        metadata: &'static [&'static str],
        r#loop: &'static str,
        coefficient: &'static str,
        a: SpecRead,
        b: SpecRead,
        alias: bool,
        /// The k-point of the metadata `kc`, as an expression of the others,
        /// for a (T) call.
        kc: Option<&'static SpecExpr>,
    },
    PlanOnly {
        metadata: &'static [&'static str],
        reason: &'static str,
        sites: &'static [SpecSite],
    },
}

/// An index expression as stored: a name -- the Gamma point `0`, a metadata
/// name, or a label of the operand -- or `["K", a, b, c]`.
#[derive(Clone, Copy, Debug)]
pub enum SpecExpr {
    Name(&'static str),
    K(&'static [SpecExpr]),
}

/// What `momentum.record` states of the record, as stored.
pub struct RecordBindingSpec {
    pub file: &'static str,
    pub schema: &'static str,
    pub sha256: &'static str,
}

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
    /// accepted by: the record's file, schema and SHA-256 (the tests'
    /// `SeedManifest::check_record` holds the fixture to it).  Not general
    /// provenance: a run that realizes a call may check its record, and
    /// nothing else of the evidence is needed to run.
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
    pub index_domains: Option<Vec<(char, &'static str)>>,
    /// Its extents at the reference system.
    pub extents: Vec<u64>,
    pub structure: Structure,
    pub table: ScopeTable,
    /// The dtype the recording stores; `None` for a declared tensor.
    pub storage_dtype: Option<DType>,
}

impl Tensor {
    /// The scope prepared for generation: `ScopeSpec::new(&self.table)`,
    /// built at the point a call first needs this tensor rather than for all
    /// of the registry at startup.  There is no cache and no interior
    /// mutability: each caller constructs its own value.  A generated table
    /// that is invalid is refused here, at first use, with
    /// [`SeedError::Scope`].
    ///
    /// # Errors
    ///
    /// [`SeedError::Scope`] when the table does not describe a tensor.
    pub fn scope_spec(&self) -> Result<ScopeSpec, SeedError> {
        ScopeSpec::new(&self.table)
    }
}

/// Whether every imaginary part of the tensor is exactly zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Structure {
    ExactlyReal,
    Complex,
}

/// One binary contraction of a corpus, at the reference extents.
#[derive(Debug)]
pub struct Row {
    /// `corpus/case`, a slice of the generated text: every report, census
    /// and `Case` shares the one `'static` string.
    pub name: &'static str,
    /// The equation, for example `rPiu,rPiv->uv`, or `ruv,rvu->` for a
    /// scalar output.
    pub equation: Equation,
    /// The index domain of every label, for example `r:nk,P:naux,i:o,u:ao`.
    pub labels: Vec<(char, &'static str)>,
    /// 1 or 2: tier 2 exceeds any single host.
    pub tier: u8,
    /// The reference system of the row's extents: its operands'.
    pub system: String,
    /// The tensor A, B and C name; `None` where the row has no such operand
    /// (the output of a scalar row is recorded, but is no operand).
    pub operands: [Option<OperandRef>; 3],
    /// A+B+C, the footprint and peak, and the GEMM sides at the reference
    /// extents, derived.
    pub numbers: Numbers,
    /// How a call of a periodic CCSD or (T) row is made from its tensors;
    /// `None` for a row whose operands are tensors of the equation's shape.
    pub realization: Option<Realization>,
}

impl Row {
    /// `corpus/case`.
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// Whether the row's call is made from parent tensors.
    pub fn is_realized(&self) -> bool {
        matches!(self.realization, Some(Realization::Realized(_)))
    }

    /// Whether the row states its call sites and is never generated.
    pub fn is_plan_only(&self) -> bool {
        matches!(self.realization, Some(Realization::PlanOnly { .. }))
    }

    /// The call at the extents `extent_of` gives each domain: a realized
    /// row's operands are what its reads build; any other row's are its
    /// tensor per role, at the extents of the role's labels.  The numbers
    /// are derived from the same labels.
    ///
    /// # Errors
    ///
    /// Every reason the row's labels have no extents at this system.
    pub fn at(&self, extent_of: impl Fn(&str) -> Option<u64>) -> Result<SitePlan, Vec<String>> {
        let name = self.name;
        let refused = |problem: String| vec![format!("{name}: {problem}")];
        let mut labels: Vec<(char, u64)> = Vec::new();
        for role in [Role::C, Role::A, Role::B] {
            for label in self.equation.text(role).chars() {
                if labels.iter().any(|&(seen, _)| seen == label) {
                    continue;
                }
                let extent = self
                    .labels
                    .iter()
                    .find(|&&(found, _)| found == label)
                    .and_then(|&(_, domain)| extent_of(domain))
                    .ok_or_else(|| {
                        refused(format!(
                            "label {label} has no extent in system {}",
                            self.system
                        ))
                    })?;
                labels.push((label, extent));
            }
        }
        let of_labels = |text: &str| -> Vec<u64> {
            text.chars()
                .map(|label| {
                    labels
                        .iter()
                        .find(|&&(seen, _)| seen == label)
                        .map(|&(_, extent)| extent)
                        // Row::at filled every label of the equation.
                        .expect("a planned call has the extent of every label")
                })
                .collect()
        };
        let operands = match &self.realization {
            Some(Realization::Realized(realized)) => [
                Some(PlannedOperand {
                    tensor: realized.a.tensor,
                    view: None,
                    extents: of_labels(realized.a.labels),
                }),
                Some(PlannedOperand {
                    tensor: realized.b.tensor,
                    view: None,
                    extents: of_labels(realized.b.labels),
                }),
                None,
            ],
            _ => Role::ALL.map(|role| {
                self.operands[role.index()]
                    .as_ref()
                    .map(|operand| PlannedOperand {
                        tensor: operand.tensor,
                        view: operand.view,
                        extents: of_labels(self.equation.text(role)),
                    })
            }),
        };
        let numbers = Numbers::of(&self.equation, &labels).map_err(refused)?;
        Ok(SitePlan {
            name,
            equation: self.equation,
            labels,
            operands,
            numbers,
        })
    }
}

/// The tensor an operand names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperandRef {
    /// The tensor's id.
    pub tensor: &'static str,
    pub view: Option<View>,
}

/// A view the harness takes of an operand that is one array with another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemm {
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub batch: u64,
}

/// A label's role in a contraction (corpus/selection_rules.md section 3.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabelRole {
    /// In A and C only.
    M,
    /// In B and C only.
    N,
    /// In A and B and not C.
    K,
    /// In all three.
    Batch,
    /// In one operand only: summed inside it, on no side.
    Summed,
}

impl LabelRole {
    /// The role of `label` in `equation` (`derive.py`'s roles).  A scalar
    /// output has no C, so a label of A and B is K.
    pub fn of(label: char, equation: &Equation) -> LabelRole {
        let (in_a, in_b, in_c) = (
            equation.a.contains(label),
            equation.b.contains(label),
            equation.c.contains(label),
        );
        match (in_a, in_b, in_c) {
            (true, false, true) => LabelRole::M,
            (false, true, true) => LabelRole::N,
            (true, true, false) => LabelRole::K,
            (true, true, true) => LabelRole::Batch,
            _ => LabelRole::Summed,
        }
    }
}

impl Gemm {
    /// `m * n * k * batch`: the multiply-add count of the call.
    pub fn macs(&self) -> u64 {
        self.m * self.n * self.k * self.batch
    }

    /// The GEMM sides of a call from its equation and its labels' extents:
    /// `M = A∧C∧¬B`, `N = B∧C∧¬A`, `K = A∧B∧¬C`, `Batch` in all three;
    /// a Summed label is on no side.  Every product is checked.
    ///
    /// # Errors
    ///
    /// A side does not fit 64 bits.
    pub fn of(equation: &Equation, labels: &[(char, u64)]) -> Result<Gemm, String> {
        let mut sides = [1u64; 4];
        for &(label, extent) in labels {
            let side = match LabelRole::of(label, equation) {
                LabelRole::M => &mut sides[0],
                LabelRole::N => &mut sides[1],
                LabelRole::K => &mut sides[2],
                LabelRole::Batch => &mut sides[3],
                LabelRole::Summed => continue,
            };
            *side = side
                .checked_mul(extent)
                .ok_or_else(|| "a GEMM side does not fit 64 bits".to_string())?;
        }
        Ok(Gemm {
            m: sides[0],
            n: sides[1],
            k: sides[2],
            batch: sides[3],
        })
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
        reason: &'static str,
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
    pub metadata: Vec<&'static str>,
    /// How the route makes the calls around this one, in the manifest's
    /// words.
    pub calls: &'static str,
    /// The coefficient the corpus gives the binary.
    pub coefficient: &'static str,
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
    pub name: &'static str,
    pub of: Expr,
}

/// What one operand of a realized call takes from its parent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Read {
    /// The parent: every momentum axis the route indexes the quantity by,
    /// then its block axes.
    pub tensor: &'static str,
    /// The operand's labels, as the equation names them for the role.
    pub labels: &'static str,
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
    pub fn describe(&self, labels: &str, metadata: &[&str]) -> String {
        match self {
            Expr::Gamma => "0".to_string(),
            Expr::Label(position) => labels
                .chars()
                .nth(*position)
                .map_or_else(|| "?".to_string(), String::from),
            Expr::Meta(position) => metadata
                .get(*position)
                .map(|name| (*name).to_string())
                .unwrap_or_else(|| "?".to_string()),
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
    pub fn describe(&self, metadata: &[&str]) -> String {
        let axes: Vec<String> = self
            .sources
            .iter()
            .map(|source| source.describe(self.labels, metadata))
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Equation {
    pub a: &'static str,
    pub b: &'static str,
    /// Empty for a scalar output (`->`).
    pub c: &'static str,
}

impl Equation {
    /// `A,B->C`, or `A,B->` for a scalar output.  The slices come from
    /// `text`, so nothing is allocated.
    ///
    /// # Errors
    ///
    /// `text` is not `A,B->C` or `A,B->`.
    pub fn split(text: &'static str) -> Result<Equation, String> {
        let bad = || format!("equation {text:?} is not `A,B->C`");
        let labels = |text: &str| !text.is_empty() && text.chars().all(|c| c.is_ascii_alphabetic());
        let (left, right) = text.split_once("->").ok_or_else(bad)?;
        let (a, b) = left.split_once(',').ok_or_else(bad)?;
        if !labels(a) || !labels(b) || (!right.is_empty() && !labels(right)) {
            return Err(bad());
        }
        Ok(Equation { a, b, c: right })
    }

    /// The labels of a role; empty for the absent output of a scalar row.
    pub fn text(self, role: Role) -> &'static str {
        match role {
            Role::A => self.a,
            Role::B => self.b,
            Role::C => self.c,
        }
    }

    /// Whether the output is a scalar (`->`).
    pub fn scalar(self) -> bool {
        self.c.is_empty()
    }
}

impl std::fmt::Display for Equation {
    /// `A,B->C`, or `A,B->` for a scalar output.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{},{}->{}", self.a, self.b, self.c)
    }
}

/// `label:domain` for every label of a row, in the manifest's order.  The
/// domain slices come from `index_domains`, so nothing is allocated.
pub fn parse_domains(index_domains: &'static str) -> Result<Vec<(char, &'static str)>, String> {
    let mut out: Vec<(char, &'static str)> = Vec::new();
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
        out.push((label, domain));
    }
    Ok(out)
}

/// The tensor an operand is at one call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedOperand {
    pub tensor: &'static str,
    pub view: Option<View>,
    /// In the equation's label order for the role.
    pub extents: Vec<u64>,
}

/// A call resolved into what an engine runs, at given extents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SitePlan {
    /// `corpus/case`.
    pub name: &'static str,
    pub equation: Equation,
    /// Every label of the row and the extent it has, in order of first
    /// appearance over the output, A and B.
    pub labels: Vec<(char, u64)>,
    /// Per role: the tensor, its view and its extents; `None` where the
    /// manifest names no tensor for the role.
    pub operands: [Option<PlannedOperand>; 3],
    /// The row's numbers at this plan's extents.
    pub numbers: Numbers,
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

/// A row's numbers, derived from its equation and labels' extents
/// (`derive.py` of the corpus package, which the package's builder checks
/// against the selection's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Numbers {
    /// Bytes of A, B and C; a scalar output is one element.
    pub operand_bytes: [u64; 3],
    pub footprint: u64,
    /// The footprint and the output's storage once more.
    pub peak: u64,
    pub gemm: Gemm,
    pub macs: u64,
}

/// The bytes of one element of the suite's canonical storage, complex128.
pub const BYTES_PER_ELEMENT: u64 = 16;

impl Numbers {
    /// The numbers of an equation at the extents `labels` gives its labels:
    /// operand bytes (a scalar output is one element), the footprint, the
    /// peak (the footprint and the output's storage once more), the GEMM
    /// sides and the multiply-add count, every product checked.
    ///
    /// # Errors
    ///
    /// A label has no extent, a product does not fit 64 bits, or the sides
    /// do not multiply to the multiply-add count.
    pub fn of(equation: &Equation, labels: &[(char, u64)]) -> Result<Numbers, String> {
        let extent_of = |label: char| -> Result<u64, String> {
            labels
                .iter()
                .find(|&&(found, _)| found == label)
                .map(|&(_, extent)| extent)
                .ok_or_else(|| format!("label {label} has no extent in the system"))
        };
        let (a, b, c) = (equation.a, equation.b, equation.c);
        let mut unique: Vec<(char, u64)> = Vec::new();
        for label in a.chars().chain(b.chars()).chain(c.chars()) {
            if !unique.iter().any(|&(seen, _)| seen == label) {
                unique.push((label, extent_of(label)?));
            }
        }
        let elements = |text: &str| -> Result<u64, String> {
            let mut total = 1u64;
            for label in text.chars().collect::<BTreeSet<_>>() {
                total = total
                    .checked_mul(extent_of(label)?)
                    .ok_or_else(|| "the elements of an operand do not fit 64 bits".to_string())?;
            }
            Ok(total)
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
        let macs = unique.iter().try_fold(1u64, |total, &(_, extent)| {
            total
                .checked_mul(extent)
                .ok_or_else(|| "the multiply-add count does not fit 64 bits".to_string())
        })?;
        let gemm = Gemm::of(equation, &unique)?;
        if !unique
            .iter()
            .any(|&(label, _)| LabelRole::of(label, equation) == LabelRole::Summed)
        {
            let mnkb = gemm
                .m
                .checked_mul(gemm.n)
                .and_then(|mn| mn.checked_mul(gemm.k))
                .and_then(|mnk| mnk.checked_mul(gemm.batch))
                .ok_or_else(|| "m*n*k*batch does not fit 64 bits".to_string())?;
            if mnkb != macs {
                return Err(format!("macs are m*n*k*batch: {macs} is not {mnkb}"));
            }
        }
        Ok(Numbers {
            operand_bytes: [ba, bb, bc],
            footprint,
            peak,
            gemm,
            macs,
        })
    }
}

impl SeedManifest {
    /// The seed corpus the harness compiles in: built once from the
    /// generated static specs ([`crate::seed::static_corpus`]) by the same construction
    /// the manifest reader performed -- every extent, byte count and GEMM
    /// side derived here; a tensor's scope floats are checked from their
    /// exact bits when its scope is first prepared ([`Tensor::scope_spec`]).
    /// A problem in the generated data is a panic naming it: the data was
    /// checked when it was generated, and the static consistency tests hold
    /// the accepted counts.
    pub fn corpus() -> &'static SeedManifest {
        static CORPUS: OnceLock<SeedManifest> = OnceLock::new();
        CORPUS.get_or_init(construct)
    }

    #[cfg(test)]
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
        let with_status = |realized: bool| {
            let mut names: Vec<String> = self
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
        // The route's outer-call counts are the record's own words: the
        // manifest asks only that every realized row of the two CCSD corpora
        // is counted by them.
        for row in self.rows.iter().filter(|row| row.is_realized()) {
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
            let Numbers {
                operand_bytes,
                footprint,
                peak,
                gemm,
                ..
            } = &row.numbers;
            for value in [
                *footprint,
                *peak,
                operand_bytes[0],
                operand_bytes[1],
                operand_bytes[2],
                gemm.m,
                gemm.n,
                gemm.k,
                gemm.batch,
                u64::from(row.tier),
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
            ("realized rows", rows(Row::is_realized), 12),
            ("plan-only rows", rows(Row::is_plan_only), 2),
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
    /// labels only name its stored axes.  The call is refused when a label
    /// has no reference extent, or a tensor's extents differ from the
    /// equation's (checked when the corpus is built); such a row is not
    /// generated, with any extents.
    pub fn plan(&self, index: usize) -> Result<SitePlan, Vec<String>> {
        let row = &self.rows[index];
        if let Some(Realization::PlanOnly { reason, sites }) = &row.realization {
            return Err(vec![format!(
                "{}: plan only, tier 2 ({sites} call site(s) stated): {reason}",
                row.name()
            )]);
        }
        let base = &self.systems[&row.system];
        row.at(|domain| base.get(domain).copied())
    }
}

/// The axes of a tensor from its index domains: the labels, and the extents
/// the system gives their domains; a problem names the label and the domain.
/// The corpus from the generated static specs ([`crate::seed::static_corpus`]).  The
/// construction is the manifest reader's, minus the JSON: the same extents,
/// bytes and GEMM sides are derived, the same checks are made, and a
/// problem is a panic naming it, because the data is not a file a user
/// handed over but reviewed source the generator wrote.
fn construct() -> SeedManifest {
    assert_eq!(
        statics::MOMENTUM_DOMAIN,
        MOMENTUM,
        "the generated momentum domain"
    );
    assert_eq!(
        statics::MOMENTUM_GAMMA_INDEX,
        0,
        "the generated Gamma point"
    );
    let mesh = Mesh::new(statics::MOMENTUM_MESH)
        .expect("the generated reference mesh is three positive extents");
    assert_eq!(mesh.nk(), statics::MOMENTUM_NK, "the generated momentum.nk");
    assert!(
        is_sha256(statics::MOMENTUM_RECORD.sha256),
        "the generated momentum.record.sha256 is not a 64-digit lowercase digest"
    );
    let mut problems = Vec::new();
    let systems: BTreeMap<String, BTreeMap<String, u64>> = statics::SYSTEMS
        .iter()
        .map(|(system, domains)| {
            (
                system.to_string(),
                domains
                    .iter()
                    .map(|(domain, extent)| (domain.to_string(), *extent))
                    .collect(),
            )
        })
        .collect();
    let mut tensors: BTreeMap<String, Tensor> = BTreeMap::new();
    for tensor in statics::TENSORS {
        let id = tensor.id;
        let system = id.split(':').next().unwrap_or_default().to_string();
        if !systems.contains_key(&system) {
            problems.push(format!("{id}: its system {system:?} has no extents"));
        }
        let mut tensor_problems = Vec::new();
        let (labels, extents, index_domains) = match (tensor.domains, tensor.labels) {
            (Some(domains), None) => axes_of(domains, &system, &systems, &mut tensor_problems)
                .unwrap_or_else(|| (String::new(), Vec::new(), Vec::new())),
            (None, Some(labels)) if !labels.is_empty() && !tensor.extents.is_empty() => {
                if labels.chars().count() != tensor.extents.len() {
                    tensor_problems.push(format!(
                        "{id}: {} axis names for {} extents",
                        labels.chars().count(),
                        tensor.extents.len()
                    ));
                }
                (labels.to_string(), tensor.extents.to_vec(), Vec::new())
            }
            _ => {
                tensor_problems.push(format!(
                    "{id}: a tensor has index domains, or labels and extents, and not both or \
                     neither"
                ));
                (String::new(), Vec::new(), Vec::new())
            }
        };
        let Some(scope) = statics::SCOPES.get(tensor.scope) else {
            problems.push(format!(
                "{id}: scope {} names none of the {} scope tables",
                tensor.scope,
                statics::SCOPES.len()
            ));
            continue;
        };
        let table = ScopeTable {
            elements: None,
            denormal_frac: None,
            nonfinite: None,
            max_abs: None,
            rms: None,
            zero_frac: f64::from_bits(scope.zero_bits),
            im_frac: f64::from_bits(scope.im_bits),
            exactly_real: scope.exactly_real,
            abs_quantiles: None,
            abs_quantiles_log2: scope.quantiles.map(|bits| {
                bits.iter()
                    .map(|bits| f64::from_bits(*bits))
                    .collect::<Vec<f64>>()
            }),
        };
        let structure = if scope.exactly_real {
            Structure::ExactlyReal
        } else {
            Structure::Complex
        };
        let storage_dtype = tensor.storage.and_then(|dtype| {
            DType::parse(dtype).or_else(|| {
                tensor_problems.push(format!("{id}: storage dtype {dtype:?} is not c64 or f64"));
                None
            })
        });
        problems.append(&mut tensor_problems);
        tensors.insert(
            id.to_string(),
            Tensor {
                system,
                labels,
                index_domains: match tensor.domains {
                    Some(_) if !index_domains.is_empty() => Some(index_domains),
                    _ => None,
                },
                extents,
                structure,
                table,
                storage_dtype,
            },
        );
    }

    let mut rows: Vec<Row> = Vec::with_capacity(statics::ROWS.len());
    let mut names = BTreeSet::new();
    for raw_row in statics::ROWS {
        let name = raw_row.name;
        let parts = name.split_once('/');
        if !parts.is_some_and(|(corpus, case)| {
            !corpus.is_empty() && !case.is_empty() && !case.contains('/')
        }) {
            problems.push(format!("{name}: a row is `corpus/case` of non-empty parts"));
        }
        if !names.insert(name) {
            problems.push(format!("{name}: two rows have one name"));
        }
        if !matches!(raw_row.tier, 1 | 2) {
            problems.push(format!("{name}: tier {} is not 1 or 2", raw_row.tier));
        }
        let mut row_problems = Vec::new();
        let equation = Equation::split(raw_row.equation);
        let domains = parse_domains(raw_row.domains);
        let mut operands: [Option<OperandRef>; 3] = [None, None, None];
        let mut operand_system: Option<String> = None;
        for role in Role::ALL {
            let Some(operand) = raw_row.operands[role.index()].as_ref() else {
                continue;
            };
            let at = format!("{name}: operand {}", role.name());
            match tensors.get(operand.tensor) {
                Some(tensor) => {
                    // Every operand of a row is of one system, the one
                    // the row's extents are derived at: an operand of
                    // another system would be given extents that are not
                    // its own.  A realized row's operands are parents the
                    // realization reads a part of, checked there.
                    match &operand_system {
                        None => operand_system = Some(tensor.system.clone()),
                        Some(first) if raw_row.realization.is_none() && *first != tensor.system => {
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
                        tensor: operand.tensor,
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
        let mut row = Row {
            name,
            equation,
            labels: domains.clone(),
            tier: raw_row.tier,
            system,
            operands,
            numbers: Numbers {
                operand_bytes: [0; 3],
                footprint: 0,
                peak: 0,
                gemm: Gemm {
                    m: 0,
                    n: 0,
                    k: 0,
                    batch: 0,
                },
                macs: 0,
            },
            realization: None,
        };
        let plan = match row.at(|domain| base.get(domain).copied()) {
            Ok(plan) => plan,
            Err(plan_problems) => {
                problems.extend(plan_problems);
                problems.append(&mut row_problems);
                continue;
            }
        };
        row.numbers = plan.numbers;
        // Every operand tensor has the extents of its labels; a realized
        // or stated row's operands are parents the realization reads a
        // part of, checked by the realization instead.
        for role in Role::ALL
            .into_iter()
            .filter(|_| raw_row.realization.is_none())
        {
            let Some(operand) = &row.operands[role.index()] else {
                continue;
            };
            let text = row.equation.text(role);
            let wanted: Option<Vec<u64>> = text
                .chars()
                .map(|label| {
                    plan.labels
                        .iter()
                        .find(|&&(found, _)| found == label)
                        .map(|&(_, n)| n)
                })
                .collect();
            let tensor = &tensors[operand.tensor];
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
                name,
                raw_row.tier,
                &row.equation,
                &domains,
                &systems,
                &tensors,
                &row.numbers,
                &row.operands,
                &mut row_problems,
            )
        });
        if !row_problems.is_empty() {
            problems.append(&mut row_problems);
            continue;
        }
        row.realization = realization;
        rows.push(row);
    }
    if !problems.is_empty() {
        panic!(
            "the generated seed corpus is inconsistent:\n  {}",
            problems.join("\n  ")
        );
    }
    SeedManifest {
        base_seed_default: statics::BASE_SEED_DEFAULT,
        systems,
        tensors,
        rows,
        momentum: Momentum {
            domain: statics::MOMENTUM_DOMAIN.to_string(),
            mesh,
            gamma_index: statics::MOMENTUM_GAMMA_INDEX,
            record: RecordBinding {
                file: statics::MOMENTUM_RECORD.file.to_string(),
                schema: statics::MOMENTUM_RECORD.schema.to_string(),
                sha256: statics::MOMENTUM_RECORD.sha256.to_string(),
            },
        },
    }
}

/// A tensor's axes from its index domains: its labels, the extents the
/// system gives their domains, and the domains themselves.
type Axes = (String, Vec<u64>, Vec<(char, &'static str)>);

fn axes_of(
    domains: &'static str,
    system: &str,
    systems: &BTreeMap<String, BTreeMap<String, u64>>,
    problems: &mut Vec<String>,
) -> Option<Axes> {
    let parsed = match parse_domains(domains) {
        Ok(parsed) => parsed,
        Err(problem) => {
            problems.push(problem);
            return None;
        }
    };
    let base = systems.get(system);
    let mut labels = String::new();
    let mut extents = Vec::with_capacity(parsed.len());
    for (label, domain) in &parsed {
        labels.push(*label);
        match base.and_then(|base| base.get(*domain)) {
            Some(&extent) if extent > 0 => extents.push(extent),
            Some(_) => problems.push(format!(
                "{system}: domain {domain} has extent 0, for label {label}"
            )),
            None => problems.push(format!(
                "label {label} of domain {domain:?} has no extent in system {system}"
            )),
        }
    }
    Some((labels, extents, parsed))
}

/// One operand of a realized call or of a stated call site: resolved
/// against the operand's labels and the call's metadata, and checked against
/// its tensor, its equation and its system.
fn read_of(
    role: Role,
    raw: &SpecRead,
    labels: &'static str,
    metadata: &[&str],
    domains: &[(char, &'static str)],
    systems: &BTreeMap<String, BTreeMap<String, u64>>,
    tensors: &BTreeMap<String, Tensor>,
    counted: Option<u64>,
    where_: &str,
    problems: &mut Vec<String>,
) -> Option<Read> {
    let operand: Vec<char> = labels.chars().collect();
    let Some(tensor) = tensors.get(raw.tensor) else {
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
    let Some(axes) = tensor.index_domains.as_deref() else {
        refuse!("no index domains: a side file is not a parent".to_string());
        return None;
    };
    let momenta = raw.momenta.len();
    if axes.len() != parent.len()
        || !axes
            .iter()
            .enumerate()
            .all(|(axis, (_, domain))| (*domain == MOMENTUM) == (axis < momenta))
    {
        let counted = axes
            .iter()
            .filter(|&&(_, domain)| domain == MOMENTUM)
            .count();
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
                .and_then(|(_, domain)| systems.get(&tensor.system).and_then(|s| s.get(*domain)))
                .copied()
        })
        .collect();
    let Some(extents) = extents else {
        refuse!("a label has no extent in the system".to_string());
        return None;
    };
    let mut taken = Vec::new();
    let mut sources: Vec<Expr> = Vec::with_capacity(parent.len());
    for expr in raw.momenta {
        sources.push(resolve(
            *expr, labels, metadata, &mut taken, where_, problems,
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
        tensor: raw.tensor,
        labels,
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
fn check_metadata(names: &[&str], equation: &str, where_: &str, problems: &mut Vec<String>) {
    let labels: Vec<char> = equation
        .split("->")
        .next()
        .unwrap_or("")
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if names.iter().any(|name| name.is_empty()) {
        problems.push(format!("{where_}: a name of the call's metadata is empty"));
    }
    let mut distinct = names.to_vec();
    distinct.sort_unstable();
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
    raw: &SpecRealization,
    name: &str,
    tier: u8,
    equation: &Equation,
    domains: &[(char, &'static str)],
    systems: &BTreeMap<String, BTreeMap<String, u64>>,
    tensors: &BTreeMap<String, Tensor>,
    numbers: &Numbers,
    operands: &[Option<OperandRef>; 3],
    problems: &mut Vec<String>,
) -> Option<Realization> {
    let counted = numbers.operand_bytes;
    match raw {
        SpecRealization::PlanOnly {
            metadata: names,
            reason,
            sites,
        } => {
            check_metadata(names, &equation.to_string(), name, problems);
            if tier != 2 {
                problems.push(format!("{name}: a row that is only stated is of tier {tier}, not 2: it is never generated, and a tier-1 row is"));
            }
            if reason.is_empty() {
                problems.push(format!("{name}: the row is only stated and says no reason"));
            }
            for (index, site) in sites.iter().enumerate() {
                let stated = match site.equation {
                    Some(text) => match Equation::split(text) {
                        Ok(stated) => stated,
                        Err(problem) => {
                            problems.push(format!("{name}: call site {index}: {problem}"));
                            continue;
                        }
                    },
                    None => *equation,
                };
                let text = site
                    .equation
                    .map_or_else(|| equation.to_string(), str::to_string);
                check_metadata(
                    site.metadata,
                    &text,
                    &format!("{name}, call site {index}"),
                    problems,
                );
                for role in [Role::A, Role::B] {
                    read_of(
                        role,
                        if role == Role::A { &site.a } else { &site.b },
                        stated.text(role),
                        site.metadata,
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
                reason,
                sites: sites.len(),
            })
        }
        SpecRealization::Realized {
            metadata: names,
            r#loop,
            coefficient,
            a,
            b,
            alias,
            kc,
        } => {
            check_metadata(names, &equation.to_string(), name, problems);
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
                if tensors[a.tensor].system != tensors[b.tensor].system {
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
                        (operand.tensor, operand.view.map(View::name)),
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
            let sector = kc.map(|of| Sector {
                name: "kc",
                of: resolve(
                    *of,
                    "",
                    names,
                    &mut Vec::new(),
                    &format!("{name}: the sector"),
                    problems,
                ),
            });
            if sector.is_some() && !names.contains(&"kc") {
                problems.push(format!("{name}: the realization gives the k-point of the metadata kc, which the call's metadata does not name"));
            }
            Some(Realization::Realized(Box::new(Realized {
                metadata: names.to_vec(),
                calls: r#loop,
                coefficient,
                a: a?,
                b: b?,
                alias: *alias,
                sector,
            })))
        }
    }
}

/// An index expression as stored, resolved: the Gamma point, the position
/// of a label of the operand, the position of a name of the call's metadata,
/// or `kconserv[a, b, c]` of three.  The operand's labels the expression
/// reads are collected in `taken`; one that resolves to nothing is named and
/// read as the Gamma point.
fn resolve(
    raw: SpecExpr,
    labels: &str,
    metadata: &[&str],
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
        SpecExpr::Name(text) => {
            if text == "0" {
                Expr::Gamma
            } else if let Some(position) = metadata.iter().position(|name| **name == *text) {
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
        SpecExpr::K(parts) => match parts {
            [SpecExpr::Name(k), a, b, c] if *k == "K" => Expr::K(
                Box::new(resolve(*a, labels, metadata, taken, where_, problems)),
                Box::new(resolve(*b, labels, metadata, taken, where_, problems)),
                Box::new(resolve(*c, labels, metadata, taken, where_, problems)),
            ),
            _ => refuse!(format!("{parts:?} is not [\"K\", a, b, c]")),
        },
    }
}

#[cfg(test)]
mod tests;
