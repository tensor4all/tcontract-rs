//! Scope tables: the few numbers of a recorded tensor that the seed
//! reproduces (`scope.py`).
//!
//! A scope table describes a tensor's values without the tensor: zero
//! fraction, imaginary fraction and the quantiles of `|x|`.  A table of a
//! pooled sample (several call sites, several recordings) is the table of
//! the values of all of them together.
//!
//! The tables keep what was measured, tiny tail included.  The generator
//! does not reproduce that tail: it writes an exact zero for every drawn
//! modulus below [`FLOOR_EXP`], so no product of two generated values is
//! denormal.  [`ScopeSpec::floor_zero_mass`] says how much of a table that
//! rule turns into zeros.
//!
//! Port provenance: a close translation of `ScopeSpec`,
//! `effective_zero_frac`, `QLEV` and `FLOOR_EXP` of
//! `corpus/seed_generator/scope.py`; see the module docs.  Its checks are the
//! source's, in the source's order.

use serde::Deserialize;

use crate::seed::sha256::{hex, Sha256};
use crate::seed::SeedError;

/// The quantile levels every table is read at.
pub const QLEV: [f64; 21] = [
    f64::from_bits(0x0000000000000000),
    f64::from_bits(0x3ee4f8b588e368f1),
    f64::from_bits(0x3f1a36e2eb1c432d),
    f64::from_bits(0x3f50624dd2f1a9fc),
    f64::from_bits(0x3f847ae147ae147b),
    f64::from_bits(0x3fa999999999999a),
    f64::from_bits(0x3fb999999999999a),
    f64::from_bits(0x3fc999999999999a),
    f64::from_bits(0x3fd3333333333333),
    f64::from_bits(0x3fd999999999999a),
    f64::from_bits(0x3fe0000000000000),
    f64::from_bits(0x3fe3333333333333),
    f64::from_bits(0x3fe6666666666666),
    f64::from_bits(0x3fe999999999999a),
    f64::from_bits(0x3feccccccccccccd),
    f64::from_bits(0x3fee666666666666),
    f64::from_bits(0x3fefae147ae147ae),
    f64::from_bits(0x3feff7ced916872b),
    f64::from_bits(0x3fefff2e48e8a71e),
    f64::from_bits(0x3fefffeb074a771d),
    f64::from_bits(0x3ff0000000000000),
];

/// `log2` of the denormal floor: a drawn modulus below `2**-511` is an
/// exact zero.
pub const FLOOR_EXP: f64 = -511.0;

/// The scope table of one tensor, as the manifest or the golden fixture
/// stores it.
///
/// `elements`, `denormal_frac`, `nonfinite`, `max_abs`, `rms` and
/// `abs_quantiles` describe the recording; only `zero_frac`, `im_frac`,
/// `exactly_real` and `abs_quantiles_log2` reach the generator.  A table of
/// an all-zero tensor has no quantiles.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ScopeTable {
    #[serde(default)]
    pub elements: Option<u64>,
    pub zero_frac: f64,
    #[serde(default)]
    pub denormal_frac: Option<f64>,
    #[serde(default)]
    pub nonfinite: Option<u64>,
    #[serde(default)]
    pub max_abs: Option<f64>,
    #[serde(default)]
    pub rms: Option<f64>,
    pub im_frac: f64,
    pub exactly_real: bool,
    #[serde(default)]
    pub abs_quantiles: Option<Vec<f64>>,
    pub abs_quantiles_log2: Option<Vec<f64>>,
}

/// A scope table checked and prepared for generation.
///
/// `quantile_log2` and `slope` are the piecewise-linear map from the uniform
/// coordinate `p` in `[0, 1]` to `log2|x|`: on `[QLEV[i], QLEV[i+1]]` the
/// log2 modulus runs linearly from `quantile_log2[i]` to `quantile_log2[i+1]`.
///
/// A complex element is the drawn modulus times the unit vector
/// `(a, g b) / |(a, g b)|` for `(a, b)` a uniform point of the unit disk and
/// `g` the imaginary weight.  Real-only scopes (exactly real, or `im_frac` 0)
/// take the sign rule instead of a phase.
impl ScopeTable {
    /// The table of a tensor whose every element is zero.
    pub fn all_zero() -> ScopeTable {
        ScopeTable {
            elements: None,
            zero_frac: 1.0,
            denormal_frac: None,
            nonfinite: None,
            max_abs: None,
            rms: None,
            im_frac: 0.0,
            exactly_real: true,
            abs_quantiles: None,
            abs_quantiles_log2: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScopeSpec {
    pub zero_frac: f64,
    pub im_frac: f64,
    pub exactly_real: bool,
    /// An exactly-real scope, or one whose imaginary fraction is 0: it takes
    /// the sign rule instead of a phase.
    pub real_only: bool,
    /// A table whose every element is zero.
    pub all_zero: bool,
    quantile_log2: [f64; 21],
    slope: [f64; 20],
    /// `im_frac**2 / (1 - im_frac**2)`: over the unit disk the mean of
    /// `(Im x / |x|)**2` is `g / (1 + g)`, so the tensor's `||Im x|| / ||x||`
    /// is the table's `im_frac` in expectation.
    pub imag_weight: f64,
    pub floor_zero_mass: f64,
}

impl ScopeSpec {
    /// Checks a table and prepares it; refuses what the source refuses.
    ///
    /// An `im_frac` between 0 and `2**-200` of a table that is not exactly
    /// real is refused: below it the imaginary parts are round-off, and a
    /// component `r g b / |(a, g b)|` could be denormal, which the denormal
    /// policy excludes (the kept `r` is at least `2**-511`, `|b|` at least
    /// `2**-53` and `g` at least `2**-400`, so the component stays above
    /// `2**-964`).
    pub fn new(table: &ScopeTable) -> Result<ScopeSpec, SeedError> {
        let ScopeTable {
            zero_frac,
            im_frac,
            exactly_real,
            abs_quantiles_log2,
            ..
        } = table;
        if !(0.0..=1.0).contains(zero_frac) {
            return Err(SeedError::Scope(format!(
                "zero_frac {zero_frac} is outside [0, 1]; it is a fraction"
            )));
        }
        if !(0.0..1.0).contains(im_frac) {
            return Err(SeedError::Scope(format!(
                "im_frac {im_frac} is outside [0, 1); it is ||Im x|| / ||x||, and a purely \
                 imaginary tensor is not a supported scope"
            )));
        }
        if *exactly_real && *im_frac != 0.0 {
            return Err(SeedError::Scope(format!(
                "an exactly-real scope has im_frac 0, not {im_frac}"
            )));
        }
        if !*exactly_real && 0.0 < *im_frac && *im_frac < 2.0f64.powi(-200) {
            return Err(SeedError::Scope(format!(
                "im_frac {im_frac} is below 2**-200 while exactly_real is false: the imaginary \
                 parts of such a tensor are round-off. Set exactly_real (with im_frac 0) in its \
                 table"
            )));
        }
        let all_zero = *zero_frac == 1.0;
        let (quantile_log2, slope, floor_zero_mass) = if all_zero {
            ([0.0; 21], [0.0; 20], 0.0)
        } else {
            let Some(qlog2) = abs_quantiles_log2 else {
                return Err(SeedError::Scope(format!(
                    "the scope has zero_frac {zero_frac} but no abs_quantiles_log2; a table with \
                     quantiles has a zero_frac below 1"
                )));
            };
            if qlog2.len() != QLEV.len() {
                return Err(SeedError::Scope(format!(
                    "abs_quantiles_log2 must hold one value per level of QLEV ({}), not {}; rebuild \
                     the table with scope.scope_table()",
                    QLEV.len(),
                    qlog2.len()
                )));
            }
            if qlog2.iter().any(|q| !q.is_finite()) || qlog2.windows(2).any(|w| w[1] < w[0]) {
                return Err(SeedError::Scope(
                    "abs_quantiles_log2 must be finite and nondecreasing; a scope table describes \
                     nonzero moduli in increasing order"
                        .to_string(),
                ));
            }
            let quantile_log2: [f64; 21] =
                qlog2.clone().try_into().expect("21 levels, checked above");
            let mut slope = [0.0; 20];
            for i in 0..20 {
                slope[i] = (quantile_log2[i + 1] - quantile_log2[i]) / (QLEV[i + 1] - QLEV[i]);
            }
            let floor = mass_below(&quantile_log2, &slope, FLOOR_EXP);
            (quantile_log2, slope, floor)
        };
        Ok(ScopeSpec {
            zero_frac: *zero_frac,
            im_frac: *im_frac,
            exactly_real: *exactly_real,
            real_only: *exactly_real || *im_frac == 0.0,
            all_zero,
            quantile_log2,
            slope,
            imag_weight: if all_zero {
                0.0
            } else {
                im_frac * im_frac / (1.0 - im_frac * im_frac)
            },
            floor_zero_mass,
        })
    }

    /// `log2|x|` at the quantile levels; `None` for an all-zero scope.
    pub fn quantile_log2(&self) -> Option<&[f64; 21]> {
        (!self.all_zero).then_some(&self.quantile_log2)
    }

    /// The slope of the inverse CDF on every segment; `None` for an
    /// all-zero scope.
    pub fn slope(&self) -> Option<&[f64; 20]> {
        (!self.all_zero).then_some(&self.slope)
    }

    /// Probability that a nonzero draw lands below `2**log2_level`.
    pub fn mass_below(&self, log2_level: f64) -> f64 {
        if self.all_zero {
            return 0.0;
        }
        mass_below(&self.quantile_log2, &self.slope, log2_level)
    }

    /// Zero fraction of a generated tensor: the table's zeros plus the
    /// floor's.
    pub fn effective_zero_frac(&self) -> f64 {
        if self.all_zero {
            return 1.0;
        }
        self.zero_frac + (1.0 - self.zero_frac) * self.floor_zero_mass
    }
}

/// Probability that a nonzero draw lands below `2**log2_level`, on a table
/// with quantiles.
fn mass_below(q: &[f64; 21], slope: &[f64; 20], log2_level: f64) -> f64 {
    if log2_level < q[0] {
        return 0.0;
    }
    if log2_level >= q[20] {
        return 1.0;
    }
    let seg = last_at_most(q, log2_level).min(19);
    QLEV[seg] + (log2_level - q[seg]) / slope[seg]
}

/// SHA-256 over the bits of the numbers the generator reads from the
/// tables, in the order given: `zero_frac`, `im_frac` and every level of
/// `abs_quantiles_log2`, each as a little-endian `f64`.
///
/// It pins what the decimal-to-binary conversion produced, against a digest
/// of the package's own doubles.
pub fn scope_floats_sha256<'a>(tables: impl IntoIterator<Item = &'a ScopeTable>) -> String {
    let mut hash = Sha256::new();
    for table in tables {
        hash.update(&table.zero_frac.to_le_bytes());
        hash.update(&table.im_frac.to_le_bytes());
        for &level in table.abs_quantiles_log2.iter().flatten() {
            hash.update(&level.to_le_bytes());
        }
    }
    hex(&hash.finish())
}

/// `searchsorted(levels, value, side='right') - 1` for a value in
/// `[levels[0], levels[20])`: the index of the last level not above `value`.
fn last_at_most(levels: &[f64; 21], value: f64) -> usize {
    let mut seg = 0;
    while seg < 20 && levels[seg + 1] <= value {
        seg += 1;
    }
    seg
}

#[cfg(test)]
mod tests;
