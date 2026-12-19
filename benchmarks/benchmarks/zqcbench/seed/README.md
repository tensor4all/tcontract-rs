# ZQCBench seed package (two files vendored, the record bound)

`golden_generator.json` and `generator_contract.json` are copied verbatim
from `corpus/seed_generator/` of the corpus repository
<https://github.com/chenningyuan/tcontract-qcbench>, and
`call_realizations.json` is bound there by digest and kept, not copied,
at commit `3ef447c1591ba60eec887eed10c4929e03554a04` ("corpus: keep only
delta provenance evidence"). `tcontract_bench::seed` embeds the two vendored
files (`benchmarks/src/seed/vendored.rs`) and compiles the corpus itself in:
`benchmarks/src/seed/static_corpus.rs` is the runtime manifest as generated,
reviewed Rust, written mechanically by the sync script below — every
tensor's extents, index domains, structure and generator inputs (each scope
float as the exact IEEE-754 bits of the source), every row's concrete
operands and Rule 2A realization, and the reference mesh, from which
`benchmarks/src/seed/momentum.rs` derives the k-point conservation table and
pins its digest. The corpus's source manifest is a development source, never
vendored or parsed at run time; its digest is the generated file's
`CORPUS_SOURCE_SHA256`, printed by every `zqcbench` report, and the
module's own documentation has the details. The generator's normative
constants are read at run time from the vendored contract
(`benchmarks/src/seed/contract.rs`); no value of the files is transcribed
into code, so a change to the seed package is one new commit in the corpus
repository and a refreshed copy here, never an edit to these files.

`benchmarks/src/seed/` is a close translation of the package's `rng.py`,
`scope.py`, `generator.py`, `contract.py` and `momentum.py`; the translation
map and license history are in `docs/provenance.md`, and the phase history
in `docs/worklogs/`. The provenance evidence — policies, recordings, scope
provenance, selection numbers, canonical calls — stays in the corpus
repository, which alone owns it; the harness vendors none of it. The anchor
bundle (the operands the application recorded, outside git) is external
statistical evidence the corpus keeps and is not an input of the suite:
every row runs on the operands the seed generator makes.

The corpus repository is MIT-licensed: see its root `LICENSE`
(`SPDX-License-Identifier: MIT`), copyright (c) 2026 Ning-Yuan Chen.
Unless a file or directory says otherwise, the license covers every file in
the repository, `corpus/` (with the seed generator and its data) included;
material that is not the author's own states its own license in place. Keep
the upstream copyright and permission notice in copies or substantial
portions; the corpus `LICENSE` is the text to reproduce.

SHA-256 of the three corpus files at the pinned commit (two vendored here,
the record kept by the corpus; checked by `cargo test -p tcontract-bench`,
`zqcbench seed-accept` and the sync script):

```
48f5239236cb3e3c916e5b6c9eafdf77b691fa795e7d75be6fa211de46d5e103  call_realizations.json
8493bb7c0f3c5cc085a5599be63d416de2de336f700d54950e643ecbae19402e  golden_generator.json
3d9d861ff65fc62e5d4c5dbe1d04b46b7addb873165b821f4abd97b7c34caa8d  generator_contract.json
```

## The record fixture (tests only)

The tests read `call_realizations.json` from a checkout of the pinned
commit through `ZQCBENCH_CALL_REALIZATIONS`, holding it to the manifest's
`momentum.record` binding (digest and schema), the reference mesh and its
kconserv digest, the realized and plan-only row sets, and the captured-calls
fixture (`tcontract-testkit::zqcbench`, the reader's single owner; the
lib's `benchmarks/src/seed/record.rs` is the one adapter that builds the
reader's binding context and re-exports it); missing fails with remedy. Normal
commands never read it.  The acceptance itself is enforced, not printed:
`zqcbench seed-accept` (through `SeedManifest::check_accepted`) refuses a
corpus whose source commit is not the vendored README's, whose source-manifest
digest is not the compiled-in pin, or whose derived scope-float and
row-integer digests differ -- beside the accepted counts, the generator
contract, the golden fixture's byte-for-byte reproduction, the kconserv
digest and the record binding checked above.  The record fixture's bytes
stay outside the binary: only the tests read them.

```sh
git clone https://github.com/chenningyuan/tcontract-qcbench
git -C tcontract-qcbench checkout 3ef447c1591ba60eec887eed10c4929e03554a04
ZQCBENCH_CALL_REALIZATIONS=$PWD/tcontract-qcbench/corpus/seed_generator/call_realizations.json cargo test -p tcontract-bench
```

## Reference vectors and oracle digests (computed locally, not in CI)

To compare the port with the package on the corpus's own tensors,
`benchmarks/scripts/zqcbench_reference_vectors.py` runs the *package's*
generator (numpy) and writes the SHA-256 of three windows of each of the
121 tensors, of the whole tensors of at most 128 MiB, and of the same
tensors at the deterministic L2 extents, with the package's identity; a
vectors file of another revision is refused
(`benchmarks/src/seed/generator/tests.rs`). Without
`ZQCBENCH_REFERENCE_VECTORS` those tests return after saying so, and the
whole-tensor comparison runs only in a release build:

```sh
python3 benchmarks/scripts/zqcbench_reference_vectors.py vectors.json \
    --package ../tcontract-qcbench/corpus/seed_generator
ZQCBENCH_REFERENCE_VECTORS=$PWD/vectors.json \
    cargo test --release -p tcontract-bench --lib seed::
```

The expected values of the philox and scope oracle tests are SHA-256
digests computed from the same package:
`benchmarks/scripts/zqcbench_oracle_digests.py` recomputes them (numpy and
the corpus package), `--update` rewrites the digest literals in
`benchmarks/src/seed/philox/tests.rs` and
`benchmarks/src/seed/scope/tests.rs`, and `--check` refuses a package that
is not the vendored revision:

```sh
python3 benchmarks/scripts/zqcbench_oracle_digests.py --check --package ../tcontract-qcbench/corpus/seed_generator
python3 benchmarks/scripts/zqcbench_oracle_digests.py --update --package ../tcontract-qcbench/corpus/seed_generator
```

CI runs these scripts' standard-library unit tests
(`test_zqcbench_seed_sync.py`; `test_zqcbench_oracle_digests.py`, which
importlib-loads and executes the script) and the seed unit tests, but it
recomputes neither the reference vectors nor the oracle digests: the
`scripts` job checks out no corpus, and the `test` job checks the corpus
out only for the Rule 2A conformance tests. The corpus-and-numpy
comparisons above run locally, and are not CI-verified.

## Checking and refreshing

`benchmarks/scripts/zqcbench_seed_sync.py` (Python 3, standard library only)
is the mechanical check and the mechanical refresh. The corpus checkout is
the sibling directory `../tcontract-qcbench` by default; override it with
`--corpus DIR` or `ZQCBENCH_CORPUS`.

```sh
# Vendored files == README pins == the pinned commit's bytes, and
# static_corpus.rs == what that commit's manifest generates?
python3 benchmarks/scripts/zqcbench_seed_sync.py --check

# Move the baseline: refresh the two vendored files from COMMIT (the record
# is bound, not copied), regenerate static_corpus.rs, rewrite the commit and
# the hashes above. Review the diff and the prose quoting the subject.
python3 benchmarks/scripts/zqcbench_seed_sync.py --update --commit <sha>
```

`--check` passes without a corpus checkout (it then verifies the pins and
refuses a vendored record) and reports when the checkout's `HEAD` moved past
the pinned commit, so a stale baseline is visible without being an error.
