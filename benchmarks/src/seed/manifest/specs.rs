use super::View;

/// The digest of kconserv of the reference mesh, as the record and the
/// manifest pin it: the table the package used to store, reproduced from
/// the mesh by `Mesh::digest`.
pub const REFERENCE_KCONSERV_SHA256: &str =
    "526c4d9840e4bc7c513aed48aa585f542dbfb05bddda03b209fb2c0703723e5c";

/// The index domain of a momentum axis.
pub(super) const MOMENTUM: &str = "nk";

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
