//! Shared harness code for tcontract benchmarks.
//!
//! [`threads::BenchThreads`] enforces the thread-count contract of
//! `PERFORMANCE_TIPS.md`: the requested count builds the `Exec`, conflicting
//! thread environment variables abort the run, and the effective width is
//! printed and asserted at startup.
//!
//! [`seed`] is the ZQCBench seed generator, a port of the corpus package's
//! normative generator, with the readers of its manifest, golden fixture,
//! record, generator contract and provenance artifact.
pub mod corpus;
pub mod partition;
pub mod seed;
pub mod threads;
pub mod timing;
