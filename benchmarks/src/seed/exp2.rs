//! `2**y` without libm (`rng.exp2`).
//!
//! The generator cannot call the platform's `exp2`: libm may differ in the
//! last bit between platforms, which would make the "same" seed differ
//! between engines.  The function uses only `+ - * /` and exact power-of-two
//! scaling:
//!
//! `y = n + f` with `n = floor(y)` and `f` in `[0, 1)`.  `2**f` is
//! `exp(f ln 2)`: the argument is divided by 4 so that it is at most
//! `ln 2 / 4`, the exponential is the degree-11 Taylor polynomial in Horner
//! form (truncation error below `2**-70` there), and two squarings restore
//! `2**f`.  The final scaling by `2**n` is exact because the results stay
//! normal.
//!
//! Port provenance: a close translation of `exp2` of
//! `corpus/seed_generator/rng.py`; see the module docs.  Every operation is
//! an separately rounded IEEE operation, as in the source: no fused
//! multiply-add (`out * z + coef` rounds twice) and no algebraic rewrite.

/// ln 2, correctly rounded (`0x1.62e42fefa39efp-1`).
const LN2: f64 = f64::from_bits(0x3fe62e42fefa39ef);

/// `1/k!` for `k` in `0..12`: the Taylor coefficients of the exponential.
const COEF: [f64; 12] = [
    f64::from_bits(0x3ff0000000000000),
    f64::from_bits(0x3ff0000000000000),
    f64::from_bits(0x3fe0000000000000),
    f64::from_bits(0x3fc5555555555555),
    f64::from_bits(0x3fa5555555555555),
    f64::from_bits(0x3f81111111111111),
    f64::from_bits(0x3f56c16c16c16c17),
    f64::from_bits(0x3f2a01a01a01a01a),
    f64::from_bits(0x3efa01a01a01a01a),
    f64::from_bits(0x3ec71de3a556c734),
    f64::from_bits(0x3e927e4fb7789f5c),
    f64::from_bits(0x3e5ae64567f544e4),
];

/// `2**k`: exact on `[-1074, 1023]`, zero or infinite beyond.
fn pow2(k: i64) -> f64 {
    if k < -1074 {
        0.0
    } else if k < -1022 {
        f64::from_bits(1u64 << (k + 1074))
    } else if k <= 1023 {
        f64::from_bits(((k + 1023) as u64) << 52)
    } else {
        f64::INFINITY
    }
}

/// `x * 2**k`: one exact scaling while `x` is normal and `k >= -1022` (the
/// generator's range), a product of two exact factors below it.
fn ldexp(x: f64, k: i64) -> f64 {
    if k >= -1022 {
        x * pow2(k)
    } else {
        (x * pow2(-1022)) * pow2(k + 1022)
    }
}

/// `2**y` for float64 `y` in `[-1022, 1024)`, exact to a few ulp and exact
/// at every integer.
///
/// Below `-1022` the result leaves the normal range and the two-factor
/// scaling applies; the generator never keeps such an element (the denormal
/// floor is `2**-511`), so nothing of the seed contract depends on it.
pub fn exp2(y: f64) -> f64 {
    let n = y.floor();
    let z = (y - n) * (LN2 / 4.0);
    let mut out = COEF[11];
    for &coef in COEF[..11].iter().rev() {
        out = out * z + coef;
    }
    out = out * out;
    out = out * out;
    ldexp(out, n as i64)
}

#[cfg(test)]
mod tests;
