//! The lib's reader of the Rule 2A record (`call_realizations.json`), a test
//! fixture the corpus repository keeps: the harness does not vendor a copy.
//! The tests read it from the checkout of the bound corpus commit that
//! `ZQCBENCH_CALL_REALIZATIONS` names, held to the manifest's
//! `momentum.record` binding and whole before any test looks at it.
//!
//! The reader lives in `record/fixture.rs` so the `zqcbench` binary's tests
//! compile the same source (`benchmarks/benchmarks/zqcbench/record.rs`);
//! nothing of this module is in a release build.

use crate::seed;
#[path = "record/fixture.rs"]
mod fixture;
pub use fixture::*;

#[cfg(test)]
mod tests;
