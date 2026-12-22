//! The ZQCBench seed generator and its versioned artifacts.
//!
//! One seeded operand is computable slab by slab, on any thread count, and
//! is the same array bit for bit: element `j` of tensor `t` at base seed
//! `s` is a pure function of `(s, t, j)`, drawn from Philox4x64-10 keyed by
//! SHA-256 of `"<label>|<s>|<t>"` and mapped through the quantile table of
//! the tensor; the label, the quantile levels and the stream's constants are
//! the vendored generator contract's ([`contract`]).  L1 passes the reference extents of the seed
//! manifest ([`manifest`]), L2 the extents a solver produced; the value at
//! a logical index depends on neither, nor on the layout, the storage type,
//! the slab size or the number of threads.
//!
//! Port provenance.  [`philox`], [`exp2`], [`scope`] and [`generator`] are
//! a close translation of `corpus/seed_generator/{rng,scope,generator}.py`
//! of <https://github.com/chenningyuan/tcontract-qcbench> at generator
//! code-port commit `3ef447c1591ba60eec887eed10c4929e03554a04` (Ning-Yuan
//! Chen), and are therefore a derived work of that package.  The source
//! repository is MIT-licensed (copyright Ning-Yuan Chen); `docs/provenance.md`
//! records this.  [`golden`] and [`contract`] read the files vendored verbatim
//! under `benchmarks/benchmarks/zqcbench/seed/`, where a README names the commit
//! and the SHA-256 of each file; that seed README and the generated
//! [`static_corpus`] own the active manifest/CI data pin, distinct from
//! that generator code-port commit.  [`manifest`] compiles `static_corpus` in;
//! the record fixture's module, `record`, compiles
//! under the `fixture` feature the package's test targets enable, and reads
//! the record the corpus keeps, from the checkout
//! `ZQCBENCH_CALL_REALIZATIONS` names.  The corpus keeps the provenance
//! evidence, and the harness vendors none of it -- the manifest's own
//! `momentum.record` binds the record ([`manifest`]).  [`momentum`] derives kconserv from the
//! mesh; [`sha256`] is written from FIPS 180-4.
//!
//! Float rules the port keeps, because a last-bit difference would make the
//! "same" seed a different tensor: no fused multiply-add (the source's
//! `out * z + coef` rounds twice), `sqrt` and the power-of-two scaling are
//! exact, `exp2` is libm-free, and the tables are parsed with correctly
//! rounded decimal-to-binary conversion (`serde_json/float_roundtrip`).

pub mod contract;
pub mod exp2;
pub mod generator;
pub mod golden;
pub mod manifest;
pub mod momentum;
pub mod philox;
pub mod realize;
#[cfg(feature = "fixture")]
pub mod record;
pub mod scope;
pub mod sha256;
pub mod solver;
pub mod static_corpus;
pub mod vendored;

/// A refused seed input or artifact.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SeedError {
    /// A scope table that does not describe a tensor.
    #[error("scope table: {0}")]
    Scope(String),
    /// A generator request the source refuses, or words that fail their
    /// self-check.
    #[error("generator: {0}")]
    Generate(String),
    /// A seed manifest that is missing, altered or inconsistent, or a
    /// record its `momentum.record` does not bind.
    #[error("seed manifest: {0}")]
    Manifest(String),
    /// A golden fixture that is missing, altered or inconsistent.
    #[error("golden fixture: {0}")]
    Golden(String),
}
