//! The generator's normative constants, read from the vendored
//! `generator_contract.json`: the one owner (`contract.py` of the corpus
//! package reads the same bytes).
//!
//! The quantile levels every scope table is read at, the exponent of the
//! denormal floor, the Philox multipliers, the Weyl constants and the round
//! count, the stream label of the tensor key and the generator's id are kept
//! nowhere else in this crate: [`philox`](crate::seed::philox) and
//! [`scope`](crate::seed::scope) read them here, and their tests check the
//! implementation against the published known-answer vectors, which is an
//! oracle for the values and not a second copy of them.  The citation and
//! the prose that go with the constants are in the provenance artifact, not
//! here.

use std::sync::OnceLock;

use serde::Deserialize;

use crate::seed::vendored;

/// The schema line of a generator contract.
pub const SCHEMA: &str = "zqcbench-generator-contract/1";

/// How many quantile levels a scope table carries.
pub const LEVELS: usize = 21;

/// The contract, parsed.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Philox {
    pub rounds: usize,
    #[serde(deserialize_with = "hex_pair")]
    pub multipliers: (u64, u64),
    #[serde(deserialize_with = "hex_pair")]
    pub weyl: (u64, u64),
}

/// The generator contract.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Contract {
    pub schema: String,
    pub generator: Generator,
    pub quantile_levels: Vec<f64>,
    pub denormal: Denormal,
}

/// The generator the contract states.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Generator {
    pub id: String,
    pub stream_label: String,
    pub philox: Philox,
}

/// The denormal rule's floor.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Denormal {
    pub floor_log2: f64,
}

fn hex_pair<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<(u64, u64), D::Error> {
    let words = Vec::<String>::deserialize(deserializer)?;
    let parsed: Result<Vec<u64>, _> = words
        .iter()
        .map(|word| u64::from_str_radix(word.trim_start_matches("0x"), 16))
        .collect();
    match parsed {
        Ok(mut values) if values.len() == 2 => {
            let second = values.pop().expect("two");
            let first = values.pop().expect("one");
            Ok((first, second))
        }
        _ => Err(serde::de::Error::custom("two hexadecimal words")),
    }
}

impl Contract {
    /// A contract from its JSON text, refused unless it is of this schema
    /// and complete: 21 rising quantile levels from 0 to 1, an integral
    /// floor exponent, two multipliers, two Weyl constants and a round count.
    pub fn parse(text: &str) -> Result<Contract, String> {
        let contract: Contract = serde_json::from_str(text)
            .map_err(|error| format!("not a contract of schema {SCHEMA}: {error}"))?;
        let mut problems = Vec::new();
        if contract.schema != SCHEMA {
            problems.push(format!(
                "the contract is schema {}, not {SCHEMA}",
                contract.schema
            ));
        }
        let levels = &contract.quantile_levels;
        if levels.len() != LEVELS {
            problems.push(format!("{} quantile levels, not {LEVELS}", levels.len()));
        } else if levels[0] != 0.0
            || levels[LEVELS - 1] != 1.0
            || levels.windows(2).any(|w| w[0] >= w[1])
        {
            problems.push("the quantile levels are not a rising list from 0 to 1".to_string());
        }
        if contract.generator.philox.rounds == 0 {
            problems.push("the Philox round count is 0".to_string());
        }
        if contract.denormal.floor_log2.fract() != 0.0 {
            problems.push("the denormal floor exponent is not an integer".to_string());
        }
        match problems.is_empty() {
            true => Ok(contract),
            false => Err(problems.join("; ")),
        }
    }

    /// The quantile levels as the fixed-length array the tables are read at.
    pub fn qlev(&self) -> [f64; LEVELS] {
        let mut out = [0.0; LEVELS];
        out.copy_from_slice(&self.quantile_levels);
        out
    }
}

/// The vendored contract, parsed once.  It is read through a [`OnceLock`]
/// because it is data, not code; the vendored pins are not re-checked here
/// ([`vendored::check_pins`] does that, and `seed-accept` runs it).
pub fn contract() -> &'static Contract {
    static CONTRACT: OnceLock<Contract> = OnceLock::new();
    CONTRACT.get_or_init(|| {
        Contract::parse(vendored::CONTRACT).unwrap_or_else(|problem| {
            panic!("the vendored generator contract is refused: {problem}")
        })
    })
}

#[cfg(test)]
mod tests;
