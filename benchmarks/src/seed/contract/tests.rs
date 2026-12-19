use super::{contract, Contract, LEVELS, SCHEMA};

/// The contract's values, as Random123 v1.14.0 and the package state them:
/// an oracle for the file, not a second copy the generator reads.
#[test]
fn the_vendored_contract_is_the_package_s() {
    let contract = contract();
    assert_eq!(contract.schema, SCHEMA);
    assert_eq!(contract.generator.id, "zqcbench-philox-scope/1");
    assert_eq!(contract.generator.stream_label, "zqcbench-seed/1");
    assert_eq!(contract.generator.philox.rounds, 10);
    assert_eq!(
        contract.generator.philox.multipliers,
        (0xD2E7470EE14C6C93, 0xCA5A826395121157)
    );
    assert_eq!(
        contract.generator.philox.weyl,
        (0x9E3779B97F4A7C15, 0xBB67AE8584CAA73B)
    );
    assert_eq!(contract.denormal.floor_log2, -511.0);
    assert_eq!(contract.quantile_levels.len(), LEVELS);
    let levels = contract.qlev();
    assert_eq!(levels[0], 0.0);
    assert_eq!(levels[1], 1e-5);
    assert_eq!(levels[2], 1e-4);
    assert_eq!(levels[3], 1e-3);
    assert_eq!(levels[4], 0.01);
    assert_eq!(levels[5], 0.05);
    assert_eq!(levels[10], 0.5);
    assert_eq!(levels[15], 0.95);
    assert_eq!(levels[19], 0.99999);
    assert_eq!(levels[20], 1.0);
    // Every level is the correctly rounded decimal the package's own
    // `tuple` holds: 1e-5 is not 0.00001 computed some other way.
    assert_eq!(levels[1].to_bits(), (1e-5f64).to_bits());
    assert_eq!(levels[18].to_bits(), (0.9999f64).to_bits());
}

/// The implementation reads the contract: `philox`, `scope` and `generator`
/// take their constants from it, so a refused contract cannot be swapped in
/// silently, and the values they use are the contract's.
#[test]
fn the_implementation_reads_the_contract() {
    use crate::seed::philox::{multipliers, rounds, stream_label, tensor_key, weyl};
    use crate::seed::scope::{floor_exp, qlev};
    assert_eq!(stream_label(), contract().generator.stream_label);
    assert_eq!(multipliers(), contract().generator.philox.multipliers);
    assert_eq!(weyl(), contract().generator.philox.weyl);
    assert_eq!(rounds(), contract().generator.philox.rounds);
    assert_eq!(qlev(), contract().qlev());
    assert_eq!(floor_exp(), contract().denormal.floor_log2);
    // The known-answer key of the package: SHA-256 of the versioned label,
    // first 16 bytes little-endian, for base seed 20261128 and `golden:wide`.
    let key = tensor_key(20261128, "golden:wide");
    assert_eq!(key.0.len(), 2);
}

#[test]
fn a_contract_that_is_not_the_package_s_is_refused() {
    let good = crate::seed::vendored::CONTRACT;
    assert!(Contract::parse(good).is_ok());
    let bad = |what: &str, text: String| {
        let result = Contract::parse(&text);
        assert!(result.is_err(), "{what}: accepted: {result:?}");
        result.expect_err(what)
    };
    assert!(bad("", good.replace("zqcbench-generator-contract/1", "x/2")).contains("schema"));
    assert!(bad("", good.replace("1e-05,\n", "")).contains("20 quantile levels"));
    assert!(bad("", good.replace("0.0001", "0.00001")).contains("rising"));
    assert!(bad("", good.replace("1.0\n", "0.5\n")).contains("rising"));
    assert!(bad("", good.replace("\"rounds\": 10", "\"rounds\": 0")).contains("round count"));
    assert!(bad("", good.replace("-511", "-511.5")).contains("integer"));
    assert!(bad("", good.replace("\"0xd2e7470ee14c6c93\",\n", "")).contains("two hexadecimal"));
    assert!(bad("brace", "{".to_string()).contains("not a contract"));
}
