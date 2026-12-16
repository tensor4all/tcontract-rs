use super::*;

/// `(y, 2**y)` in bits, as the normative package's `rng.exp2` gives them:
/// integers, halves and quarters, both signs, the ends of the range and the
/// neighbourhood of 0 and 1.
const PACKAGE_VALUES: [(f64, f64); 41] = [
    (
        f64::from_bits(0xc008000000000000),
        f64::from_bits(0x3fc0000000000000),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0x4000000000000000),
        f64::from_bits(0x4010000000000000),
    ),
    (
        f64::from_bits(0xc085e00000000000),
        f64::from_bits(0x1430000000000000),
    ),
    (
        f64::from_bits(0xc07ff00000000000),
        f64::from_bits(0x2000000000000000),
    ),
    (
        f64::from_bits(0x408fff3333333333),
        f64::from_bits(0x7feddb680117aa8b),
    ),
    (
        f64::from_bits(0xbfe0000000000000),
        f64::from_bits(0x3fe6a09e667f3bcc),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x3ff6a09e667f3bcc),
    ),
    (
        f64::from_bits(0x3ff8000000000000),
        f64::from_bits(0x4006a09e667f3bcc),
    ),
    (
        f64::from_bits(0xc08ff00000000000),
        f64::from_bits(0x0010000000000000),
    ),
    (
        f64::from_bits(0xc087380000000000),
        f64::from_bits(0x1180000000000000),
    ),
    (
        f64::from_bits(0x4024333333333333),
        f64::from_bits(0x409125fbee250663),
    ),
    (
        f64::from_bits(0x40365c873548a9c1),
        f64::from_bits(0x41548e27c1f9a1ed),
    ),
    (
        f64::from_bits(0xc04982e8904ce4d8),
        f64::from_bits(0x3cbf7ffcd8cc4608),
    ),
    (
        f64::from_bits(0x400921fb54442d18),
        f64::from_bits(0x4021a6637e666f82),
    ),
    (
        f64::from_bits(0xc00921fb54442d18),
        f64::from_bits(0x3fbd0231bd5e9d02),
    ),
    (
        f64::from_bits(0x3fefffffffffffff),
        f64::from_bits(0x3ffffffffffffffe),
    ),
    (
        f64::from_bits(0xbfefffffffffffff),
        f64::from_bits(0x3fe0000000000000),
    ),
    (
        f64::from_bits(0x3e112e0be826d695),
        f64::from_bits(0x3ff00000002fa1f8),
    ),
    (
        f64::from_bits(0xbe112e0be826d695),
        f64::from_bits(0x3fefffffffa0bc0f),
    ),
    (
        f64::from_bits(0x407ff80000000000),
        f64::from_bits(0x5fe6a09e667f3bcc),
    ),
    (
        f64::from_bits(0xc07fec0000000000),
        f64::from_bits(0x200306fe0a31b713),
    ),
    (
        f64::from_bits(0x405edd2f1a9fbe77),
        f64::from_bits(0x47a5f29e9ad54c6b),
    ),
    (
        f64::from_bits(0xc05edd2f1a9fbe77),
        f64::from_bits(0x38375401a4747499),
    ),
    (
        f64::from_bits(0x3fb999999999999a),
        f64::from_bits(0x3ff125fbee250663),
    ),
    (
        f64::from_bits(0x3fc999999999999a),
        f64::from_bits(0x3ff2611186bae676),
    ),
    (
        f64::from_bits(0x3fd3333333333333),
        f64::from_bits(0x3ff3b2c47bff8327),
    ),
    (
        f64::from_bits(0x3fe6666666666666),
        f64::from_bits(0x3ff9fdf8bcce533c),
    ),
    (
        f64::from_bits(0x3fd0000000000000),
        f64::from_bits(0x3ff306fe0a31b713),
    ),
    (
        f64::from_bits(0x3fe8000000000000),
        f64::from_bits(0x3ffae89f995ad3aa),
    ),
    (
        f64::from_bits(0xc004000000000000),
        f64::from_bits(0x3fc6a09e667f3bcc),
    ),
    (
        f64::from_bits(0x408f3feb851eb852),
        f64::from_bits(0x7e6fc769e9b9c394),
    ),
    (
        f64::from_bits(0xc08f440000000000),
        f64::from_bits(0x0166a09e667f3bcc),
    ),
    (
        f64::from_bits(0x3cb0000000000000),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0xbcb0000000000000),
        f64::from_bits(0x3feffffffffffffe),
    ),
    (
        f64::from_bits(0x3ff0000000000001),
        f64::from_bits(0x4000000000000000),
    ),
    (
        f64::from_bits(0x408fffffffffffff),
        f64::from_bits(0x7feffffffffffd3b),
    ),
    (
        f64::from_bits(0xc08fefffffffffff),
        f64::from_bits(0x0010000000000164),
    ),
    (
        f64::from_bits(0x430c6bf526340000),
        f64::from_bits(0x7ff0000000000000),
    ),
    (
        f64::from_bits(0xc30c6bf526340000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x3fc62e42fefa39ef),
        f64::from_bits(0x3ff20ac00abf1244),
    ),
];

#[test]
fn matches_the_package_bit_for_bit() {
    for (y, want) in PACKAGE_VALUES {
        assert_eq!(exp2(y).to_bits(), want.to_bits(), "y = {y}");
    }
}

#[test]
fn exact_at_integers() {
    for y in [-3.0, 0.0, 2.0, -700.0, -511.0, 1.0, 512.0, -1022.0] {
        let n = y as i64;
        assert_eq!(
            exp2(y),
            f64::from_bits(((n + 1023) as u64) << 52),
            "y = {y}"
        );
    }
    assert_eq!(exp2(-3.0), 0.125);
    assert_eq!(exp2(0.0), 1.0);
    assert_eq!(exp2(2.0), 4.0);
}

#[test]
fn within_a_few_ulp_of_libm() {
    // The package's own acceptance bound (`check_exp2`): below 4e-15.
    let mut worst = 0.0f64;
    let mut y = -1022.0f64;
    while y < 1024.0 {
        let relative = (exp2(y) / y.exp2() - 1.0).abs();
        worst = worst.max(relative);
        y += 0.0025;
    }
    assert!(worst < 4e-15, "largest relative deviation {worst:e}");
}

#[test]
fn the_coefficients_are_one_over_factorial() {
    let mut factorial = 1.0f64;
    for (k, &coefficient) in COEF.iter().enumerate() {
        if k > 0 {
            factorial *= k as f64;
        }
        assert_eq!(coefficient, 1.0 / factorial);
    }
    // The package holds ln 2 by its bits; they are the nearest double.
    assert_eq!(LN2, std::f64::consts::LN_2);
}

#[test]
fn outside_the_range_it_underflows_or_overflows() {
    assert_eq!(exp2(-1074.0), f64::from_bits(1));
    assert_eq!(exp2(-1075.0), 0.0);
    assert_eq!(exp2(-1e15), 0.0);
    assert!(exp2(1024.0).is_infinite());
    assert!(exp2(1e15).is_infinite());
}
