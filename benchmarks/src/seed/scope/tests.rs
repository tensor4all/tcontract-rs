use num_complex::Complex;

use super::*;
use crate::seed::generator::generate_range;
use crate::seed::golden::Golden;
use crate::seed::manifest::SeedManifest;

/// Where a table of the reference vectors comes from.
#[derive(Clone, Copy)]
enum Table {
    /// A table of the golden fixture.
    Golden(&'static str),
    /// A tensor of the seed manifest.
    Tensor(&'static str),
}

fn table_of(table: Table) -> ScopeTable {
    match table {
        Table::Golden(name) => {
            Golden::vendored().expect("the vendored fixture").tables[name].clone()
        }
        Table::Tensor(id) => SeedManifest::corpus().tensors[id].table.clone(),
    }
}

/// The golden fixture's seven tables and six manifest tensors: a wide and a
/// narrow table, a real one, a flat one, a sparse one, an all-zero one, one
/// with a tail at the denormal floor, and tables with the smallest and the
/// largest imaginary fractions the manifest holds.
///
/// Each entry's second field is the SHA-256 of the derived numbers of its
/// table, over the bytes `derived_message` lays out: every `f64` as its
/// exact bits.  The digests are the normative package's, as its `ScopeSpec`
/// and Python's `hashlib` give them: `benchmarks/scripts/zqcbench_oracle_digests.py`
/// computes them and, with `--check`, recomputes them against this table, so
/// no derived number of the package is transcribed here.
const PACKAGE: [(Table, &str); 13] = [
    (
        Table::Golden("wide"),
        "afe35263c8c567653da4e870765f6c06d78fa30788b2c8c9018f37d408a06100",
    ),
    (
        Table::Golden("narrow"),
        "e912ae74ac019c9d1f749954225589abad360478aee6ff88a6561ed0cb07149d",
    ),
    (
        Table::Golden("real"),
        "8b8dafab60c9f54d13acf5fb17d5aaa33cf1e1753f16b34d7fda14a0a2f8bce8",
    ),
    (
        Table::Golden("flat"),
        "5b5597e9a061968fc8e409eaddfe724083c461405f8a806b926c2101d0583885",
    ),
    (
        Table::Golden("sparse_unit"),
        "06c134e1aa867503edbbbb6329bc43ff0f4277cc9a6d7f2655a80c02119c3832",
    ),
    (
        Table::Golden("all_zero"),
        "34d5c2d3d6d49ae94f77d744d7c53c19d8565ea33d59e04f12b7b2caea96bc5a",
    ),
    (
        Table::Golden("tiny_tail"),
        "bd351cb93d7795bc7b1a4f7e7fcbb4d5a31fcc86ab34a8e36e99ce4f0e85c6ee",
    ),
    (
        Table::Tensor("periodic:p_iu@k0"),
        "d803e41475e2bc567b7d42ace688eca0a7841274006bb711e1a1d64633fbc357",
    ),
    (
        Table::Tensor("periodic:k_matrix@k0"),
        "d4c7e7bdc01b66716e42d271a14bdb0e33cdce9abe300ead5a0f83ddf8d6cbc2",
    ),
    (
        Table::Tensor("x2camf:l_ao"),
        "bd351cb93d7795bc7b1a4f7e7fcbb4d5a31fcc86ab34a8e36e99ce4f0e85c6ee",
    ),
    (
        Table::Tensor("ghf:v_inv"),
        "3a6ae1a2dd5ee8bdb6a3ec71979656cf81e8dc4ed9f8422b423380642367dc85",
    ),
    (
        Table::Tensor("ghf:p3c_spinor"),
        "a839c549ef2013925e8636f9e796a28a7b4ed3f924b8b36406a3f7e058d730fb",
    ),
    (
        Table::Tensor("periodic:identity_metric"),
        "71d5be55bcf5c628a0320c6f3f5893004c2d8eed1218a2421a432faef939595c",
    ),
];

/// How many derived numbers the message of one table holds.
#[derive(Default, Debug, PartialEq, Eq)]
struct Covered {
    /// `real_only`, `imag_weight`, `floor_zero_mass` and
    /// `effective_zero_frac`: four of every table.
    scalars: usize,
    mass_below: usize,
    slopes: usize,
    probes: usize,
    /// The `None` of `quantile_log2` and of `slope`: two of an all-zero table.
    no_quantiles: usize,
}

/// The derived numbers of one table as the bytes their digest is taken over,
/// and how many they are.  In order: `real_only` (one byte, 1 or 0); the bits
/// of `imag_weight`, `floor_zero_mass` and `effective_zero_frac`, each a
/// little-endian `f64`; `all_zero` (one byte).  A table with quantiles then
/// adds the bits of `mass_below` at the denormal floor, at 0, below its
/// smallest quantile and at its largest, of its 20 slopes and of `mass_below`
/// at the midpoint of every segment.  An all-zero table has no quantiles and
/// no slope: that is asserted here, and its message ends after `all_zero`.
/// The package's script lays the same numbers out the same way.
fn derived_message(spec: &ScopeSpec) -> (Vec<u8>, Covered) {
    let mut message = vec![u8::from(spec.real_only)];
    let mut covered = Covered::default();
    for value in [
        spec.imag_weight,
        spec.floor_zero_mass,
        spec.effective_zero_frac(),
    ] {
        message.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    covered.scalars = 4;
    message.push(u8::from(spec.all_zero));
    if spec.all_zero {
        assert_eq!(
            spec.quantile_log2(),
            None,
            "an all-zero table has no quantiles"
        );
        assert_eq!(spec.slope(), None, "an all-zero table has no slope");
        covered.no_quantiles = 2;
        return (message, covered);
    }
    let q = spec.quantile_log2().expect("a table with quantiles");
    for level in [floor_exp(), 0.0, q[0] - 1.0, q[20]] {
        message.extend_from_slice(&spec.mass_below(level).to_bits().to_le_bytes());
        covered.mass_below += 1;
    }
    for &slope in spec.slope().expect("a table with a slope") {
        message.extend_from_slice(&slope.to_bits().to_le_bytes());
        covered.slopes += 1;
    }
    for pair in q.windows(2) {
        let mid = (pair[0] + pair[1]) / 2.0;
        message.extend_from_slice(&spec.mass_below(mid).to_bits().to_le_bytes());
        covered.probes += 1;
    }
    (message, covered)
}

#[test]
fn derived_numbers_match_the_package() {
    for (table, digest) in PACKAGE {
        let name = match table {
            Table::Golden(name) => name,
            Table::Tensor(id) => id,
        };
        let spec = ScopeSpec::new(&table_of(table)).expect(name);
        let (message, _) = derived_message(&spec);
        let mut hash = Sha256::new();
        hash.update(&message);
        assert_eq!(hex(&hash.finish()), digest, "{name}: the derived numbers");
    }
}

/// The digests cover what the literals they replace covered (the baseline
/// census): 13 tables, the 4 scalars of each; the 4 `mass_below` probes, the
/// 20 slopes and the 20 midpoint probes of the 12 with quantiles; and the two
/// `None`s of the all-zero table.  580 numbers and 2 `None`s in all.
#[test]
fn the_digests_cover_every_table_and_probe() {
    assert_eq!(PACKAGE.len(), 13);
    let golden = PACKAGE
        .iter()
        .filter(|(table, _)| matches!(table, Table::Golden(_)))
        .count();
    assert_eq!((golden, PACKAGE.len() - golden), (7, 6));
    assert!(PACKAGE.iter().all(|(_, digest)| digest.len() == 64));
    let (mut covered, mut tables) = (Covered::default(), 0);
    for (table, _) in PACKAGE {
        let spec = ScopeSpec::new(&table_of(table)).expect("a table of the package");
        let (_, here) = derived_message(&spec);
        covered.scalars += here.scalars;
        covered.mass_below += here.mass_below;
        covered.slopes += here.slopes;
        covered.probes += here.probes;
        covered.no_quantiles += here.no_quantiles;
        tables += 1;
    }
    assert_eq!(
        covered,
        Covered {
            scalars: 52,
            mass_below: 48,
            slopes: 240,
            probes: 240,
            no_quantiles: 2,
        }
    );
    assert_eq!(tables, 13);
}

#[test]
fn the_levels_are_the_package_tuple() {
    let tuple: [f64; 21] = [
        0.0, 1e-5, 1e-4, 1e-3, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99,
        0.999, 0.9999, 0.99999, 1.0,
    ];
    assert_eq!(qlev().len(), tuple.len());
    for (level, literal) in qlev().iter().zip(tuple) {
        assert_eq!(level.to_bits(), literal.to_bits());
    }
    assert_eq!(floor_exp(), -511.0);
}

/// The fixture's `wide` table as JSON, to alter one field at a time.
fn wide() -> serde_json::Value {
    let mut json: serde_json::Value =
        serde_json::from_str(crate::seed::vendored::GOLDEN).expect("the vendored fixture");
    json["tables"]["wide"].take()
}

fn table(json: &serde_json::Value) -> ScopeTable {
    serde_json::from_value(json.clone()).expect("a scope table")
}

/// One alteration of the `wide` table.
type Edit = fn(&mut serde_json::Value);

#[test]
fn what_the_package_refuses_is_refused() {
    let cases: [(&str, Edit, &str); 8] = [
        (
            "zero_frac above 1",
            |t| t["zero_frac"] = 1.5.into(),
            "zero_frac",
        ),
        (
            "zero_frac below 0",
            |t| t["zero_frac"] = (-0.1).into(),
            "zero_frac",
        ),
        ("im_frac 1", |t| t["im_frac"] = 1.0.into(), "im_frac"),
        (
            "exactly_real with a phase",
            |t| t["exactly_real"] = true.into(),
            "exactly-real",
        ),
        (
            "a round-off imaginary fraction",
            |t| t["im_frac"] = 1e-300.into(),
            "below 2**-200",
        ),
        (
            "no quantiles below zero_frac 1",
            |t| t["abs_quantiles_log2"] = serde_json::Value::Null,
            "no abs_quantiles_log2",
        ),
        (
            "twenty levels",
            |t| {
                let mut levels = t["abs_quantiles_log2"].as_array().unwrap().clone();
                levels.pop();
                t["abs_quantiles_log2"] = levels.into();
            },
            "one value per quantile level",
        ),
        (
            "a decreasing table",
            |t| t["abs_quantiles_log2"][5] = (-9.0).into(),
            "nondecreasing",
        ),
    ];
    for (what, alter, expected) in cases {
        let mut json = wide();
        ScopeSpec::new(&table(&json)).expect("the table as stored is accepted");
        alter(&mut json);
        let error = ScopeSpec::new(&table(&json)).expect_err(what).to_string();
        assert!(error.contains(expected), "{what}: {error}");
    }
    // A table that is missing a generator field, or holds a quantile that
    // is not a number, is not a scope table at all.
    let mut json = wide();
    json.as_object_mut().unwrap().remove("im_frac");
    assert!(serde_json::from_value::<ScopeTable>(json).is_err());
    let mut json = wide();
    json["abs_quantiles_log2"][7] = serde_json::Value::Null;
    assert!(serde_json::from_value::<ScopeTable>(json).is_err());
}

#[test]
fn an_all_zero_table_has_no_quantiles() {
    let json = serde_json::json!({
        "zero_frac": 1.0, "im_frac": 0.0, "exactly_real": false,
        "abs_quantiles": null, "abs_quantiles_log2": null,
    });
    let spec = ScopeSpec::new(&serde_json::from_value(json).unwrap()).unwrap();
    assert!(spec.all_zero);
    assert!(spec.real_only);
    assert_eq!(spec.quantile_log2(), None);
    assert_eq!(spec.slope(), None);
    assert_eq!(spec.imag_weight, 0.0);
    assert_eq!(spec.effective_zero_frac(), 1.0);
    assert_eq!(spec.mass_below(0.0), 0.0);
}

#[test]
fn a_table_of_one_value_gives_that_value() {
    // Every quantile of `sparse_unit` is 1: every segment has slope 0, and
    // the mass below a level is all or nothing.
    let spec = ScopeSpec::new(&table_of(Table::Golden("sparse_unit"))).unwrap();
    let q = spec.quantile_log2().unwrap();
    assert!(q.iter().all(|&level| level == 0.0));
    assert!(spec.slope().unwrap().iter().all(|&slope| slope == 0.0));
    let cases: [(f64, f64); 4] = [(floor_exp(), 0.0), (-1e-12, 0.0), (0.0, 1.0), (1e-12, 1.0)];
    for (level, mass) in cases {
        assert_eq!(
            spec.mass_below(level).to_bits(),
            mass.to_bits(),
            "below {level}"
        );
    }
    assert_eq!(spec.floor_zero_mass, 0.0);
    assert_eq!(
        spec.effective_zero_frac().to_bits(),
        spec.zero_frac.to_bits()
    );
    let values: Vec<Complex<f64>> = generate_range("t", &spec, 7, 0, 4096).unwrap();
    let zeros = values
        .iter()
        .filter(|value| **value == Complex::new(0.0, 0.0))
        .count();
    assert!(zeros > 4000 && zeros < 4096, "{zeros} zeros of 4096");
    for value in &values {
        let unit = value.re.abs() == 1.0 && value.im == 0.0;
        assert!(unit || *value == Complex::new(0.0, 0.0), "{value}");
    }
}

#[test]
fn a_real_only_table_needs_no_phase() {
    for table in [
        Table::Golden("real"),
        Table::Golden("all_zero"),
        Table::Tensor("ghf:v_inv"),
    ] {
        assert!(ScopeSpec::new(&table_of(table)).unwrap().real_only);
    }
}
