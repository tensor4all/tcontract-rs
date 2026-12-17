# ZQCBench seed package (two files vendored, the record bound)

`golden_generator.json` and `generator_contract.json` are copied verbatim
from `corpus/seed_generator/` of the corpus repository
<https://github.com/chenningyuan/tcontract-qcbench>, and
`call_realizations.json` is bound there by digest and kept, not copied,
at commit `3ef447c1591ba60eec887eed10c4929e03554a04` ("corpus: keep only
delta provenance evidence"). They are the seed contract this harness reads
beside the corpus itself, which is compiled in:

- `benchmarks/src/seed/static_corpus.rs` is the runtime contract, generated
  reviewed Rust: the extents of every reference system, every tensor's index
  domains, structure and generator inputs (each scope float as the exact
  IEEE-754 bits of the source), every row's concrete operands (which tensor,
  which view), index domains and Rule 2A realization (12 rows realized, 2
  stated as plan only), and the reference mesh, 3x3x3 with 27 k-points and
  the Gamma point first, bound under `momentum.record` to the record that
  accepted its realizations. It names no site, policy, recording or
  coverage: the harness derives a row's extents, its GEMM sides and its
  bytes from the equation and the system, and the k-point conservation
  table from the mesh (`x*ny*nz + y*nz + z`, the last axis fastest;
  `benchmarks/src/seed/momentum.rs`), whose SHA-256 for the reference mesh
  the reader checks against a pin. The source manifest
  (`zqcbench_seed_manifest.json` at the pinned commit) is a development
  source: it is never vendored here or parsed at run time, and its SHA-256
  (`f8d3538622a9fdb21a5e921b91061a57b71057dfee955de7b7acb271312e5d34`) is
  `static_corpus::CORPUS_SOURCE_SHA256`, printed by every `zqcbench` report;
- `generator_contract.json` holds the generator's normative constants, the
  quantile levels, the denormal floor, the Philox constants, the stream label
  and the generator's id, which the Rust port reads at run time
  (`benchmarks/src/seed/contract.rs`): no operational copy of them is kept
  in code;
- `golden_generator.json` holds the bytes the normative generator writes for
  thirteen tensors;
- `call_realizations.json` records what running the application's own routes
  said of the 14 periodic CCSD and (T) rows: for each of the 12 realized
  rows that every captured call's operands are what the corpus's
  realization builds from the parent tensors, the reference mesh with its
  k-point count and the digest of the kconserv table the mesh gives, and a
  fixture of parents and calls that this harness realizes again in its
  tests. The corpus's `momentum.record` names its file, schema and SHA-256,
  and the tests read it from a checkout of that commit through
  `ZQCBENCH_CALL_REALIZATIONS`, checking digest, schema/passed, mesh, kconserv,
  realized/plan_only rows and fixture; missing fails with remedy; normal commands never read it.
  ```sh
  git clone https://github.com/chenningyuan/tcontract-qcbench
  git -C tcontract-qcbench checkout 3ef447c1591ba60eec887eed10c4929e03554a04
  ZQCBENCH_CALL_REALIZATIONS=$PWD/tcontract-qcbench/corpus/seed_generator/call_realizations.json cargo test -p tcontract-bench
  ```

`tcontract_bench::seed` embeds the two runtime files
(`benchmarks/src/seed/vendored.rs`) and compiles the static corpus in, and
its tests check the pins below. No value of the files is transcribed into
code, so a change to the seed package is one new commit in the corpus
repository and a refreshed copy here, never an edit to these files.
`benchmarks/src/seed/` is a close translation of the package's `rng.py`,
`scope.py`, `generator.py`, `contract.py` and `momentum.py`; see
`docs/provenance.md`. The provenance evidence — the policies, the
recordings, every tensor's scope provenance, every row's selection numbers,
recording status and canonical call — stays in the corpus repository, which
alone owns it; the harness vendors none of it.

The corpus repository is MIT-licensed: see its root `LICENSE`
(`SPDX-License-Identifier: MIT`), copyright (c) 2026 Ning-Yuan Chen.
Unless a file or directory says otherwise, the license covers every file in
the repository, `corpus/` (with the seed generator and its data), `plan/`,
`3D_Fig/` and `skills/`; material that is not the author's own states its
own license in place, and the papers a corpus cites by DOI are not copied
into the repository.

The anchor bundle is not here and is not an input of the suite: the operands
the application recorded (37 files, 159,054,256 bytes, outside git) are
external statistical evidence the corpus repository keeps. Every row of the
manifest runs on the operands the seed generator makes.

SHA-256 of the three corpus files at the pinned commit (two vendored here, the
record kept by the corpus; checked by `cargo test -p tcontract-bench`,
`zqcbench seed-accept` and the sync script):

```
48f5239236cb3e3c916e5b6c9eafdf77b691fa795e7d75be6fa211de46d5e103  call_realizations.json
8493bb7c0f3c5cc085a5599be63d416de2de336f700d54950e643ecbae19402e  golden_generator.json
3d9d861ff65fc62e5d4c5dbe1d04b46b7addb873165b821f4abd97b7c34caa8d  generator_contract.json
```

## Reference vectors from the package

The golden fixture holds thirteen small tensors. To compare the port with
the package on the corpus's own tensors, `benchmarks/scripts/zqcbench_reference_vectors.py`
runs the *package's* generator (it needs numpy) and writes the SHA-256 of
three windows of each of the 121 tensors and of the 69 whole tensors of at
most 128 MiB, of the same tensors at deterministic non-reference extents
(the L2 shapes), together with the package's identity (the digest of the
source manifest — which the test compares against
`static_corpus::CORPUS_SOURCE_SHA256` — and of the golden fixture and the
default base seed):

```sh
python3 benchmarks/scripts/zqcbench_reference_vectors.py vectors.json \
    --package ../tcontract-qcbench/corpus/seed_generator
ZQCBENCH_REFERENCE_VECTORS=$PWD/vectors.json \
    cargo test --release -p tcontract-bench --lib seed::
```

Without the variable the tests that read the file return after saying
so; the whole-tensor comparison runs only in a release build (it is skipped,
with a message, in a debug build). The file's digest of the package's
manifest must equal the static corpus's `CORPUS_SOURCE_SHA256`, and its
golden digest the pin above, or the tests refuse the file: vectors of
another revision compare nothing. The corpus package is
not vendored for this (it is read where it is checked out), so CI does not
run these comparisons.

## Checking and refreshing

`benchmarks/scripts/zqcbench_seed_sync.py` (Python 3, standard library only)
is the mechanical check and the mechanical refresh. The corpus checkout is
the sibling directory `../tcontract-qcbench` by default; override it with
`--corpus DIR` or `ZQCBENCH_CORPUS`.

```sh
# Do the vendored files hash to the pins above, are they the bytes of the
# pinned commit in the corpus checkout, and is static_corpus.rs exactly what
# that commit's manifest generates?
python3 benchmarks/scripts/zqcbench_seed_sync.py --check

# Move the baseline: refresh the two vendored files from COMMIT in the corpus
# checkout (the record is bound, not copied), regenerate static_corpus.rs from
# that commit's manifest, and rewrite the commit and the hashes above. Review
# the resulting diff, and the prose above, which quotes the commit's subject.
python3 benchmarks/scripts/zqcbench_seed_sync.py --update --commit <sha>
```

`--check` passes without a corpus checkout (it then verifies the pins and
refuses a vendored record) and reports when the checkout's `HEAD` moved past
the pinned commit, so a stale baseline is visible without being an error.

## Oracle digests of the seed unit tests

The expected values of the philox and scope oracle tests are SHA-256 digests
computed from the same package: `benchmarks/scripts/zqcbench_oracle_digests.py`
recomputes them (it needs numpy and the corpus package) and compares them with
`benchmarks/src/seed/philox/tests.rs` and `benchmarks/src/seed/scope/tests.rs`;
`--update` rewrites the digest literals, and `--check` refuses a package that is
not the vendored revision. CI runs the script's own tests and compiles it only.

```sh
python3 benchmarks/scripts/zqcbench_oracle_digests.py --check --package ../tcontract-qcbench/corpus/seed_generator
python3 benchmarks/scripts/zqcbench_oracle_digests.py --update --package ../tcontract-qcbench/corpus/seed_generator
```
