//! The golden fixture: reproduced byte for byte, whatever the slab and the
//! thread count, and refused when it is not the fixture.

use tcontract_exec::Exec;

use super::*;
use crate::seed::generator::DEFAULT_CHUNK_ELEMS;

/// Runs `f` with an `Exec` of `threads` threads, and what its budget was.
fn with_exec<R>(threads: usize, f: impl FnOnce(&mut Exec<'_>) -> R) -> (usize, R) {
    crate::threads::BenchThreads::new(threads, |_| ()).with_exec(|exec, _| (exec.budget(), f(exec)))
}

/// The vendored fixture as JSON text, after `alter`.
fn altered(alter: impl FnOnce(&mut serde_json::Value)) -> String {
    let mut json: serde_json::Value = serde_json::from_str(vendored::GOLDEN).expect("JSON");
    alter(&mut json);
    json.to_string()
}

/// The index of the case `name` in the fixture's JSON.
fn case(json: &serde_json::Value, name: &str) -> usize {
    json["cases"]
        .as_array()
        .expect("the cases")
        .iter()
        .position(|case| case["name"] == name)
        .unwrap_or_else(|| panic!("no case named {name}"))
}

#[test]
fn every_case_is_reproduced_byte_for_byte() {
    let golden = Golden::vendored().expect("the vendored fixture");
    assert_eq!(golden.schema, SCHEMA);
    assert_eq!(golden.cases.len(), 13);
    assert_eq!(golden.tables.len(), 7);
    for threads in [1usize, 4] {
        let (budget, reproduced) = with_exec(threads, |exec| {
            golden.reproduce(exec).expect("every case regenerates")
        });
        assert_eq!(budget, threads);
        assert_eq!(reproduced.len(), 13);
        for case in reproduced {
            assert!(case.equal, "{} is not the fixture's bytes", case.name);
            assert_eq!(case.sha256, case.golden_sha256, "{}", case.name);
            assert!(case.elements > 0);
        }
    }
}

#[test]
fn the_bytes_depend_on_neither_slab_nor_threads() {
    let golden = Golden::vendored().expect("the vendored fixture");
    for case in &golden.cases {
        let table = &golden.tables[&case.table];
        let reference = with_exec(1, |exec| {
            case.regenerate(table, golden.base_seed, exec)
                .expect("the case regenerates")
        })
        .1;
        assert_eq!(reference, case.golden_bytes(), "{}", case.name);
        // A slab of one element to the default; slabs that cut the rows.
        for chunk in [1, 2, 3, 5, 7, 9, 13, DEFAULT_CHUNK_ELEMS] {
            let got = with_exec(1, |exec| {
                case.regenerate_with(table, golden.base_seed, exec, chunk)
                    .expect("the case regenerates")
            })
            .1;
            assert_eq!(got, reference, "{} through slabs of {chunk}", case.name);
        }
        for threads in [2usize, 3, 5] {
            let (budget, got) = with_exec(threads, |exec| {
                case.regenerate_with(table, golden.base_seed, exec, 7)
                    .expect("the case regenerates")
            });
            assert_eq!(budget, threads);
            assert_eq!(got, reference, "{} on {threads} threads", case.name);
        }
    }
}

#[test]
fn the_numbers_read_are_the_package_s() {
    let golden = Golden::vendored().expect("the vendored fixture");
    assert_eq!(golden.base_seed, 20261128);
    // The bits of zero_frac, im_frac and abs_quantiles_log2 of the seven
    // tables in name order, as the package's own doubles hash.
    assert_eq!(
        golden.scope_floats_sha256(),
        "7002295f78c54e8aa07f9e546ca56379a004c785f76dc400e8136fc431e2a5bb"
    );
    for (name, tensor_id, dtype, layout) in [
        ("wide_c", "golden:wide_c", "complex128", None),
        ("wide_f_view", "golden:wide_f_view", "float64", None),
        (
            "wide_layout_f",
            "golden:wide_layout_f",
            "complex128",
            Some(vec![2, 1, 0]),
        ),
        ("all_zero_c", "golden:all_zero_c", "complex128", None),
    ] {
        let case = golden
            .cases
            .iter()
            .find(|case| case.name == name)
            .expect(name);
        assert_eq!(case.tensor_id, tensor_id);
        assert_eq!(case.dtype, dtype);
        assert_eq!(case.layout, layout);
    }
}

#[test]
fn an_altered_value_is_not_reproduced() {
    // The first byte of one case's tensor.
    let text = altered(|json| {
        let case = case(json, "wide_c");
        let hex = json["cases"][case]["values_hex"]
            .as_str()
            .unwrap()
            .to_string();
        let flipped = if hex.starts_with('0') { "1" } else { "0" };
        json["cases"][case]["values_hex"] = format!("{flipped}{}", &hex[1..]).into();
    });
    let golden = Golden::parse(&text).expect("the fixture's form");
    let reproduced = with_exec(1, |exec| golden.reproduce(exec).unwrap()).1;
    let unequal: Vec<&str> = reproduced
        .iter()
        .filter(|case| !case.equal)
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unequal, ["wide_c"]);

    // Another base seed is another tensor: the all-zero one is the same
    // bytes by construction, the others are not.
    let text = altered(|json| json["base_seed"] = 20261129.into());
    let golden = Golden::parse(&text).expect("the fixture's form");
    let reproduced = with_exec(1, |exec| golden.reproduce(exec).unwrap()).1;
    let equal = |name: &str| {
        reproduced
            .iter()
            .find(|case| case.name == name)
            .expect(name)
            .equal
    };
    assert!(equal("all_zero_c"));
    for name in [
        "wide_c",
        "wide_f_view",
        "narrow_c",
        "real_c",
        "flat_c",
        "tiny_tail_c",
    ] {
        assert!(!equal(name), "{name} under another base seed");
    }
}

/// One alteration of the fixture's JSON.
type Edit = Box<dyn FnOnce(&mut serde_json::Value)>;

#[test]
fn a_fixture_that_is_not_the_fixture_is_refused() {
    let cases: Vec<(&str, Edit, &str)> = vec![
        (
            "another schema",
            Box::new(|json| json["schema"] = "zqcbench-seed-golden/2".into()),
            "schema zqcbench-seed-golden/2, not zqcbench-seed-golden/1",
        ),
        (
            "no case",
            Box::new(|json| json["cases"] = serde_json::json!([])),
            "holds no case",
        ),
        (
            "two cases of one name",
            Box::new(|json| {
                let first = json["cases"][0].clone();
                json["cases"].as_array_mut().unwrap().push(first);
            }),
            "two cases named wide_c",
        ),
        (
            "a missing table",
            Box::new(|json| json["cases"][0]["table"] = "nowhere".into()),
            "case wide_c names the missing table nowhere",
        ),
        (
            "a table that is not a scope table",
            Box::new(|json| json["tables"]["wide"]["zero_frac"] = 1.5.into()),
            "table wide: scope table: zero_frac 1.5 is outside [0, 1]",
        ),
        (
            "another storage type",
            Box::new(|json| json["cases"][0]["dtype"] = "complex64".into()),
            "dtype \"complex64\" is not a storage type",
        ),
        (
            "no tensor id",
            Box::new(|json| json["cases"][0]["tensor_id"] = "".into()),
            "case wide_c has no tensor id",
        ),
        (
            "an empty extent",
            Box::new(|json| json["cases"][0]["extents"][1] = 0.into()),
            "extents [7, 0] hold no elements",
        ),
        (
            "a layout with a repeated axis",
            Box::new(|json| {
                let index = case(json, "wide_layout_f");
                json["cases"][index]["layout"] = serde_json::json!([0, 1, 1]);
            }),
            "layout [0, 1, 1] is not a permutation",
        ),
        (
            "a layout of another rank",
            Box::new(|json| {
                let index = case(json, "wide_layout_f");
                json["cases"][index]["layout"] = serde_json::json!([0, 1]);
            }),
            "layout [0, 1] is not a permutation",
        ),
        (
            "a slab of nothing",
            Box::new(|json| json["cases"][0]["chunk"] = 0.into()),
            "case wide_c: chunk is 0",
        ),
        (
            "a truncated tensor",
            Box::new(|json| {
                let hex = json["cases"][0]["values_hex"].as_str().unwrap().to_string();
                json["cases"][0]["values_hex"] = hex[..hex.len() - 2].to_string().into();
            }),
            "case wide_c: values_hex is not the 1456 bytes of 91 elements",
        ),
        (
            "a character that is not hex",
            Box::new(|json| {
                let hex = json["cases"][0]["values_hex"].as_str().unwrap().to_string();
                json["cases"][0]["values_hex"] = format!("g{}", &hex[1..]).into();
            }),
            "values_hex is not the 1456 bytes",
        ),
    ];
    for (what, alter, expected) in cases {
        let text = altered(alter);
        let error = Golden::parse(&text).expect_err(what).to_string();
        assert!(error.contains(expected), "{what}: {error}");
        assert!(matches!(Golden::parse(&text), Err(SeedError::Golden(_))));
    }
    for text in ["{", ""] {
        let error = Golden::parse(text).expect_err("not JSON").to_string();
        assert!(error.contains("not a fixture of schema"), "{error}");
    }
}

/// A fixture whose extents overflow the element count is refused instead of
/// wrapping, and a case that holds no elements is refused as malformed.
#[test]
fn a_fixture_with_overflowing_or_empty_extents_is_refused() {
    let case = |extents: &[u64]| GoldenCase {
        name: "boundary".to_string(),
        table: "t".to_string(),
        tensor_id: "t".to_string(),
        extents: extents.to_vec(),
        layout: None,
        dtype: "complex128".to_string(),
        chunk: 1,
        values_hex: String::new(),
    };
    let error = case(&[u64::MAX, 2])
        .check()
        .expect_err("the extents overflow the element count");
    assert!(error.to_string().contains("overflow"), "{error}");
    let error = case(&[2, 0])
        .check()
        .expect_err("a zero extent holds no elements");
    assert!(error.to_string().contains("hold no elements"), "{error}");
}
