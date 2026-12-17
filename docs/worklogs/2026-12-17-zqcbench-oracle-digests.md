# ZQCBench oracle digests

Phase 3 of the ZQCBench slim work: replace the transcribed oracle literals of
the philox and scope unit tests with SHA-256 digests computed from the
normative package, without reducing test coverage.

## What changed

- `benchmarks/src/seed/philox/tests.rs`: `SAMPLED` (28 ranges x 38 lines, 560
  words) becomes `GROUPS` x `DRAWS` + `DIGESTS` (28 values) and the new
  `the_digests_cover_every_sampled_range`; `sampled_ranges_match_the_package`
  still draws all 560 words with `super::words` and now also checks the
  generation path `Parameters::words`. The published vectors, parameter
  equivalence, constants, `KEYS` and counter tests are unchanged.
- `benchmarks/src/seed/scope/tests.rs`: `Derived`, `ALL_ZERO` and the 564 bit
  literals become `PACKAGE: [(Table, &str); 13]`, `derived_message` and
  `the_digests_cover_every_table_and_probe`. `derived_numbers_match_the_package`
  still prepares every table with `ScopeSpec::new` and hashes the exact bits of
  the same 580 compared numbers (4 scalars + 4 mass_below + 20 slopes + 20
  probes per table with quantiles; 4 scalars for the all-zero table) and
  asserts its two `None`s. The other five scope tests and `Table`/`table_of`
  are unchanged.
- New `benchmarks/scripts/zqcbench_oracle_digests.py` recomputes the digests
  from the package's `rng.py` and `scope.py` and checks the package is the
  vendored revision (golden and contract bytes, manifest SHA-256 against
  `static_corpus::CORPUS_SOURCE_SHA256`). `--output` writes the bridge TSV,
  `--check` compares, `--update` rewrites the literals; a digest is never
  handwritten. New `benchmarks/scripts/test_zqcbench_oracle_digests.py` covers
  the tables, message layout, mismatch naming and literal rewriting, standard
  library only; the CI `scripts` job runs it and `py_compile`s the script.
- `benchmarks/benchmarks/zqcbench/seed/README.md` gets a 14-line section on
  the digest oracle and its commands; no existing line changes.
- New gate `g21_oracle_coverage` (`gate/jobs.sh`, routed in
  `gate/verify_gate.sh`, documented in `gate/commands.md`): script tests,
  `--check`, bridge to `H0` and the baseline census, the seed unit tests, and
  tampered-copy negative controls.

## Layout and why digests

The philox message is the five indices of a range, each its four little-endian
`u64` words (160 bytes), the same serialization as the census's
`words_sha256_le`. The scope message is `real_only` (1 byte), the exact bits
of `imag_weight`, `floor_zero_mass` and `effective_zero_frac`, `all_zero` (1
byte), and for a table with quantiles the bits of `mass_below` at the denormal
floor, 0, below the smallest quantile and at the largest, of the 20 slopes and
of the 20 midpoint probes (378 bytes); the all-zero table's message is 26
bytes and ends after `all_zero`.

The old test never compared `Derived::ALL_ZERO`'s stored 44 array values
(`mass_below` 4, `slope` 20, `probes` 20): `if spec.all_zero { ...; continue; }`
skipped them. The digest does not cover them either; it covers the same 580
compared numbers plus the two `None` assertions. The baseline census reports
260 stored slopes and 260 stored probes (13 x 20); the digest compares
240 + 240 (12 tables with quantiles x 20).

## Verification

- `zqcbench_oracle_digests.py --output` then `oracle_bridge.sh`:
  `ORACLE_BRIDGE PASS: 28 ranges / 560 words, 13 tables (1 all-zero) / 580
  compared numbers / 240 slopes / 240 probes` (28/28 philox digests equal the
  census; the scope digests equal the literals at HEAD `63c0999`).
- After `--update`, `--check --output` ended with: `ok: 28 ranges, 140 indices,
  560 words; 13 tables (1 all-zero), 580 compared numbers, 2 None; 48
  mass-below probes, 240 slopes, 240 midpoint probes; the package is the
  vendored revision`.
- Gates (one Slurm job each through `gate/verify_gate.sh`): `g01_sync_check`,
  `g02_sync_tests`, `g03_git_diff_check`, `g04_fmt`, `g05_clippy`,
  `g06_rustdoc`, `g07_cargo_test`, `g08_zqcbench_bin_tests`,
  `g21_oracle_coverage`, `g09_regen_vectors`, `g10_release_seed_tests` all
  PASS. Both test modules run 7 tests (6 original names + 1 coverage test).
- Line counts: `philox/tests.rs` 1259 -> 300, `scope/tests.rs` 971 -> 351
  (drafts 296 / 328; rustfmt splits the 13 `PACKAGE` entries, +23 on scope);
  script 458, test 125, README 144 (+14), CI +3.

## Remaining

- `g20_scope_equiv` is still the fourth phase's placeholder; `scope.rs` is
  untouched (its `ScopeTable::all_zero` belongs to phase 4).
- CI does not recompute digests (no corpus checkout or numpy there); it runs
  the script's own tests and compiles it. `--check` runs in `g21` and locally.
