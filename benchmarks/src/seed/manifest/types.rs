use std::collections::{BTreeMap, BTreeSet};

use crate::seed::generator::DType;
use crate::seed::momentum::Mesh;
use crate::seed::scope::{ScopeSpec, ScopeTable};
use crate::seed::SeedError;

/// The tensor-level facts of the compiled-in corpus, built once by
/// [`SeedManifest::tensor_registry`]: the systems' extents, every tensor,
/// the momentum (mesh and record binding) and the default base seed.
/// `seed-gen` works from this alone; the 70 rows and their derived numbers
/// are a separate construction (`corpus_rows`) for `run`/`verify` and the
/// other row consumers.  Both entry points are public, and a caller may use
/// both in one process, which then holds the registry and the rows as two
/// constructions from the same `static_corpus` source (the source data is
/// never duplicated); the normal zqcbench commands each take one path, and
/// the tests exercise both.
#[derive(Debug)]
pub struct TensorRegistry {
    pub base_seed_default: u64,
    /// The extent of every index domain, per reference system.
    pub systems: BTreeMap<String, BTreeMap<String, u64>>,
    pub tensors: BTreeMap<String, Tensor>,
    /// The reference mesh, from which kconserv is derived.
    pub momentum: Momentum,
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
    /// `record::check_record` holds the fixture to it).  Not general
    /// provenance: a run that realizes a call may check its record, and
    /// nothing else of the evidence is needed to run.
    pub record: RecordBinding,
}

/// What `momentum.record` states of the call realizations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordBinding {
    /// The file the record is named by in the corpus (`call_realizations.json`).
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

#[cfg(test)]
mod tests;
