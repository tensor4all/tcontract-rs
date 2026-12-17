//! The lib's reader of the Rule 2A record (`src/seed/record/fixture.rs`),
//! compiled into this binary's tests too: the engine-level check reads the
//! same verified fixture as the lib's tests. Nothing of it is in a release
//! build (the lib declares the reader under `#[cfg(test)]`).
use tcontract_bench::seed;
// INVARIANT: the lib's tests read what this build does not (the parser's
// negatives, the binding's); the module is whole on its own and is never
// edited from here.
#[allow(dead_code)]
#[path = "../../src/seed/record/fixture.rs"]
pub(crate) mod fixture;
