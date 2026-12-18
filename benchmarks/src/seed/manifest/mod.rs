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
//! whole manifest is built into the accepted corpus the harness compiled in;
//! a problem in the generated data is a panic naming it: the data was
//! checked when it was generated, and the static consistency tests hold
//! the accepted counts. The corpus binds the executable Rule 2A contract to
//! the record it was accepted by: `momentum.record` names the record's file,
//! schema and SHA-256, and the tests' `record::check_record` holds
//! `call_realizations.json` to that binding and to the mesh and rows.
//! [`SeedManifest::plan`] resolves a call of a row into the tensors and
//! extents an engine runs, or says why it cannot; for a realized row the
//! operands are what its reads build at the reference extents.

mod accept;
mod construct;
mod plan;
mod realize;
mod specs;
mod types;

pub use construct::corpus_rows;
pub use plan::{PlannedOperand, SitePlan};
pub use specs::{
    RecordBindingSpec, RowSpec, SpecExpr, SpecOperand, SpecRead, SpecRealization, SpecScope,
    SpecSite, SystemSpec, TensorSpec, REFERENCE_KCONSERV_SHA256,
};
pub use types::{
    parse_domains, Equation, Expr, Gemm, LabelRole, Momentum, Numbers, OperandRef, Read,
    Realization, Realized, RecordBinding, Role, Row, Sector, SeedManifest, Structure, Tensor,
    TensorRegistry, View, BYTES_PER_ELEMENT,
};

/// The built corpus with `alter` had its way with it: what a wrong
/// generated file would have built, for the record-binding and mesh
/// refusals to be tested against.
#[cfg(test)]
pub(crate) fn build(alter: impl FnOnce(&mut SeedManifest)) -> SeedManifest {
    let mut manifest = construct::construct();
    alter(&mut manifest);
    manifest
}

#[cfg(test)]
mod tests;
