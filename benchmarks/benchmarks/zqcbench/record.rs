//! The `zqcbench` binary's tests read the same Rule 2A record fixture the
//! lib's tests do: one reader in `tcontract-testkit::zqcbench`, one context
//! adapter in the lib's `seed::record`, and this module re-exports what the
//! engine tests use of the latter.  The lib's `fixture` feature is a
//! dev-only self-dependency, so nothing of it is in a release build.
#[cfg(test)]
pub(crate) mod fixture {
    pub(crate) use tcontract_bench::seed::record::{external, System};
}
