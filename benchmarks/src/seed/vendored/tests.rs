use super::*;
use crate::seed::sha256::{hex, sha256};

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

/// A README of the vendored directory's form that pins `pins`.
fn readme(pins: &[(&str, &str)]) -> String {
    let mut text =
        format!("copied from the corpus repository\nat commit `{COMMIT}` (\"a commit\")\n\n```\n");
    for (digest, file) in pins {
        text.push_str(&format!("{digest}  {file}\n"));
    }
    text.push_str("```\n");
    text
}

fn digest(text: &str) -> String {
    hex(&sha256(text.as_bytes()))
}

#[test]
fn the_vendored_files_are_the_pinned_ones() {
    check_pins().expect("the vendored files are the ones the README pins");
    assert_eq!(
        pins(),
        [
            (
                "call_realizations.json",
                "48f5239236cb3e3c916e5b6c9eafdf77b691fa795e7d75be6fa211de46d5e103"
            ),
            (
                "golden_generator.json",
                "8493bb7c0f3c5cc085a5599be63d416de2de336f700d54950e643ecbae19402e"
            ),
            (
                "generator_contract.json",
                "3d9d861ff65fc62e5d4c5dbe1d04b46b7addb873165b821f4abd97b7c34caa8d"
            ),
        ]
    );
    // The normal check holds without the record file: embedded digests, the
    // pin set, and the record's pin the static binding names.
    check_pins().expect("the normal pin check holds");
    // The strict full check holds with the fixture bytes from the corpus checkout.
    check_pins_full().expect("the full pin check holds");
    // The record is the corpus's to keep: bound here, never vendored.
    let seed = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks/zqcbench/seed");
    assert!(
        seed.is_dir(),
        "the seed directory is missing: {}",
        seed.display()
    );
    assert!(
        !seed.join(RECORD_FILE).exists(),
        "{RECORD_FILE} is bound and read from a corpus checkout; it is not vendored"
    );
    // Negative, strict: a README whose record pin is not the binding's
    // digest is refused, naming the binding.
    let readme = README.replace(
        "48f5239236cb3e3c916e5b6c9eafdf77b691fa795e7d75be6fa211de46d5e103",
        "48f5239236cb3e3c916e5b6c9eafdf77b691fa795e7d75be6fa211de46d5e104",
    );
    let error =
        check_pins_without_record(&readme, crate::seed::static_corpus::MOMENTUM_RECORD.sha256)
            .expect_err("the record pin is not the binding's");
    assert!(error.contains("not the digest the corpus binds"), "{error}");
    // Negative, strict: a README that drops the record pin entirely.
    let dropped = readme
        .lines()
        .filter(|line| !line.ends_with("call_realizations.json"))
        .collect::<Vec<_>>()
        .join("\n");
    let error =
        check_pins_without_record(&dropped, crate::seed::static_corpus::MOMENTUM_RECORD.sha256)
            .expect_err("the record is not pinned");
    assert!(error.contains("is not pinned"), "{error}");
    // Negative, strict: an embedded file whose pin is another digest.
    let golden_wrong = README.replace(
        "8493bb7c0f3c5cc085a5599be63d416de2de336f700d54950e643ecbae19402e",
        "8493bb7c0f3c5cc085a5599be63d416de2de336f700d54950e643ecbae19402d",
    );
    let error = check_pins_without_record(
        &golden_wrong,
        crate::seed::static_corpus::MOMENTUM_RECORD.sha256,
    )
    .expect_err("the golden pin is not the bytes'");
    assert!(error.contains("hashes to"), "{error}");
    // Negative, strict: a pin set missing the contract.
    let no_contract = README
        .lines()
        .filter(|line| !line.ends_with("generator_contract.json"))
        .collect::<Vec<_>>()
        .join("\n");
    let error = check_pins_without_record(
        &no_contract,
        crate::seed::static_corpus::MOMENTUM_RECORD.sha256,
    )
    .expect_err("the contract is not pinned");
    assert!(
        error.contains("generator_contract.json is vendored but not pinned"),
        "{error}"
    );
    // The source commit is the README's record alone (the files' pins are
    // what the code holds); it is a 40-digit hex id.
    let commit = source_commit().expect("the README names its commit");
    assert_eq!(commit.len(), 40);
    assert!(commit.chars().all(|c| c.is_ascii_hexdigit()));
}

#[test]
fn a_file_that_is_not_the_pinned_one_is_named() {
    let one = "the first file";
    let two = "the second file";
    let files = [("one.json", one), ("two.json", two)];
    let (one_digest, two_digest) = (digest(one), digest(two));
    let pins = [
        (one_digest.as_str(), "one.json"),
        (two_digest.as_str(), "two.json"),
    ];
    check_pins_of(&readme(&pins), &files).expect("the pinned files");

    // An altered file.
    let altered = [("one.json", "an edited file"), files[1]];
    let error = check_pins_of(&readme(&pins), &altered).unwrap_err();
    assert!(
        error.contains(&format!("one.json hashes to {}", digest("an edited file"))),
        "{error}"
    );

    // A file the README does not pin.
    let unpinned = [("three.json", "a third file"), files[0], files[1]];
    let error = check_pins_of(&readme(&pins), &unpinned).unwrap_err();
    assert!(
        error.contains("three.json is vendored but not pinned"),
        "{error}"
    );

    // A pin without a file.
    let third = digest("a third file");
    let extra = [(third.as_str(), "three.json"), pins[0], pins[1]];
    let error = check_pins_of(&readme(&extra), &files).unwrap_err();
    assert!(
        error.contains("three.json is pinned but not vendored"),
        "{error}"
    );

    // An upper-case pin is a pin, and it is refused: a file's digest is
    // lower-case.
    let one_upper = digest(one).to_uppercase();
    let upper = [
        (one_upper.as_str(), "one.json"),
        (two_digest.as_str(), "two.json"),
    ];
    let error = check_pins_of(&readme(&upper), &files).unwrap_err();
    assert!(
        error.contains(&format!(
            "one.json hashes to {}, not {one_upper}",
            digest(one)
        )),
        "{error}"
    );

    // A line that is not of the pinned form is not read as a pin.
    let spaced = readme(&pins).replace("  one.json", " one.json");
    let error = check_pins_of(&spaced, &files).unwrap_err();
    assert!(
        error.contains("one.json is vendored but not pinned"),
        "{error}"
    );

    // Every problem is named at once.
    let both = [
        ("one.json", "an edited file"),
        files[1],
        ("three.json", "a third file"),
    ];
    let error = check_pins_of(&readme(&pins), &both).unwrap_err();
    assert_eq!(error.matches("; ").count() + 1, 2, "{error}");
}

#[test]
fn a_readme_without_a_source_commit_is_refused() {
    let files = [("one.json", "a file")];
    let digest = digest("a file");
    for text in [
        format!("```\n{digest}  one.json\n```\n"),
        // A short id is not a commit.
        format!("at commit `1b62933` (a short id)\n```\n{digest}  one.json\n```\n"),
        // Not hexadecimal.
        format!(
            "at commit `{}` (a commit)\n```\n{digest}  one.json\n```\n",
            "z".repeat(40)
        ),
    ] {
        let error = check_pins_of(&text, &files).unwrap_err();
        assert!(
            error.contains("does not name a 40-digit source commit"),
            "{error}"
        );
    }
    // A pin without its file.
    let pins = [(digest.as_str(), "two.json")];
    let error = check_pins_of(&readme(&pins), &files).unwrap_err();
    assert!(
        error.contains("two.json is pinned but not vendored"),
        "{error}"
    );
}
