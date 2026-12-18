use crate::seed::generator::DType;
use crate::seed::scope::scope_floats_sha256;
use crate::seed::sha256::{hex, Sha256};

use super::specs::REFERENCE_KCONSERV_SHA256;
use super::types::*;

impl SeedManifest {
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
}

#[cfg(test)]
mod tests;
