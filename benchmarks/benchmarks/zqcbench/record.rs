//! The `zqcbench` binary's tests read the same Rule 2A record fixture the
//! lib's tests do: the reader is single-owned in `tcontract-testkit::zqcbench`
//! (a dev-dependency of this package), and this module re-exports it behind
//! the thin bench-side glue — the explicit context from the compiled-in
//! corpus and the sha256/kconserv callbacks.  Nothing of it is in a release
//! build (dev-dependencies do not reach one, and the process-wide fixture
//! cache lives in the testkit's reader).
pub(crate) mod fixture {
    use tcontract_bench::seed;
    use tcontract_testkit::zqcbench;

    pub(crate) use zqcbench::{Fixture, System};

    /// The explicit inputs the reader takes, from the compiled-in corpus.
    fn context() -> zqcbench::RecordContext {
        let manifest = seed::manifest::SeedManifest::corpus();
        let momentum = &manifest.momentum;
        zqcbench::RecordContext {
            file: momentum.record.file.clone(),
            schema: momentum.record.schema.clone(),
            record_sha256: momentum.record.sha256.clone(),
            corpus_commit: seed::static_corpus::CORPUS_SOURCE_COMMIT.to_string(),
            reference_mesh: momentum.mesh.as_slice().to_vec(),
            reference_nk: momentum.nk(),
            reference_gamma_index: momentum.gamma_index,
            realized_rows: manifest
                .rows
                .iter()
                .filter(|row| row.is_realized())
                .map(|row| row.name().to_string())
                .collect(),
            plan_only_rows: manifest
                .rows
                .iter()
                .filter(|row| row.is_plan_only())
                .map(|row| row.name().to_string())
                .collect(),
        }
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        seed::sha256::hex(&seed::sha256::sha256(bytes))
    }

    fn kconserv_digest(mesh: &[usize]) -> Result<String, String> {
        seed::momentum::Mesh::new(mesh)
            .map_err(|error| error.to_string())?
            .digest()
            .map_err(|error| error.to_string())
    }

    /// The fixture, read once per process from where `ZQCBENCH_CALL_REALIZATIONS`
    /// names it, held to the corpus's binding and whole: the same reader and
    /// the same process-wide cache the lib's tests use.
    pub(crate) fn external() -> &'static Fixture {
        zqcbench::external_with(&context(), sha256_hex, kconserv_digest)
    }
}
