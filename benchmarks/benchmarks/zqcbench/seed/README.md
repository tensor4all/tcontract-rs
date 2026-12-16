# ZQCBench seed package (vendored)

`zqcbench_seed_manifest.json`, `golden_generator.json`,
`call_realizations.json`, `generator_contract.json` and
`zqcbench_seed_provenance.json` are copied verbatim from
`corpus/seed_generator/` of the corpus repository
<https://github.com/chenningyuan/tcontract-qcbench>,
at commit `8841da2153f4dea35ec6c64d00508d71f5dad603` ("corpus: split the seed
runtime contract from evidence"). They are the seed contract this harness
reads and are the only copy of it here:

- `zqcbench_seed_manifest.json` (schema `zqcbench-seed-manifest/2`) is the
  runtime contract: the extents of every reference system, every tensor's
  index domains, structure and generator inputs, every row's concrete
  operands (which tensor, which view), index domains and Rule 2A
  realization (12 rows realized, 2 stated as plan only), and the reference
  mesh, 3x3x3 with 27 k-points and the Gamma point first. It names no site,
  policy, recording or coverage: the harness derives a row's extents, its
  GEMM sides and its bytes from the equation and the system, and the
  k-point conservation table from the mesh (`x*ny*nz + y*nz + z`, the last
  axis fastest; `benchmarks/src/seed/momentum.rs`), whose SHA-256 for the
  reference mesh the reader checks against a pin;
- `generator_contract.json` holds the generator's normative constants, the
  quantile levels, the denormal floor, the Philox constants, the stream label
  and the generator's id, which the Rust port reads at run time
  (`benchmarks/src/seed/contract.rs`): no operational copy of them is kept
  in code;
- `golden_generator.json` holds the bytes the normative generator writes for
  thirteen tensors;
- `call_realizations.json` records what running the application's own routes
  said of the 14 periodic CCSD and (T) rows: for each of the 12 realized
  rows that every captured call's operands are what the manifest's
  realization builds from the parent tensors, the reference mesh with its
  k-point count and the digest of the kconserv table the mesh gives, and a
  fixture of parents and calls that this harness realizes again in its
  tests;
- `zqcbench_seed_provenance.json` (schema `zqcbench-seed-provenance/1`) is
  the evidence the manifest was selected from: the policies, the recordings,
  every tensor's scope provenance, every row's selection numbers, recording
  status, canonical call and outer momentum, and the coverage block; it names
  the runtime manifest's SHA-256. The harness reads it narrowly, for its
  reports only (`benchmarks/src/seed/provenance.rs`): a row's recorded site
  tag (the `@tag` of a call's name), its scope provenance, its recording
  status and how many calls the route makes of it; a tensor's scope
  provenance. `seed-accept` checks that it is bound to the vendored manifest,
  that its rows and tensors are the manifest's, that every row's derived
  numbers are the selection's, and that the record is the one it names.

`tcontract_bench::seed` embeds all five (`benchmarks/src/seed/vendored.rs`),
and its tests check the pins below. No value of the files is transcribed into
code, so a change to the seed package is one new commit in the corpus
repository and a refreshed copy here, never an edit to these files.
`benchmarks/src/seed/` is a close translation of the package's `rng.py`,
`scope.py`, `generator.py`, `contract.py` and `momentum.py`; see
`docs/provenance.md`.

The corpus repository is MIT-licensed: see its root `LICENSE`
(`SPDX-License-Identifier: MIT`), copyright (c) 2026 Ning-Yuan Chen.
Unless a file or directory says otherwise, the license covers every file in
the repository, `corpus/` (with the seed generator and its data), `plan/`,
`3D_Fig/` and `skills/`; material that is not the author's own states its
own license in place, and the papers a corpus cites by DOI are not copied
into the repository.

The anchor bundle is not here and is not an input of the suite: the operands
the application recorded (37 files, 159,054,256 bytes, outside git) are
external statistical evidence the corpus repository keeps, and the
provenance artifact summarizes. Every row of the manifest runs on the
operands the seed generator makes.

SHA-256 of the files as vendored (checked by `cargo test -p tcontract-bench`
and by `zqcbench seed-accept`):

```
ec3d59b702b35bd8609881ae5daf1ebe22dc4ae66a320256971d5cbdafd0e48b  zqcbench_seed_manifest.json
8493bb7c0f3c5cc085a5599be63d416de2de336f700d54950e643ecbae19402e  golden_generator.json
48f5239236cb3e3c916e5b6c9eafdf77b691fa795e7d75be6fa211de46d5e103  call_realizations.json
3d9d861ff65fc62e5d4c5dbe1d04b46b7addb873165b821f4abd97b7c34caa8d  generator_contract.json
0de7c0bbbe42f08731582277b7dd5a64b2bf0ce388f0d93a48fc481fafc092fa  zqcbench_seed_provenance.json
```

## Reference vectors from the package

The golden fixture holds thirteen small tensors. To compare the port with
the package on the manifest's own tensors, `benchmarks/scripts/zqcbench_reference_vectors.py`
runs the *package's* generator (it needs numpy) and writes the SHA-256 of
three windows of each of the 121 tensors and of the 69 whole tensors of at
most 128 MiB, together with the package's identity (the digests of the
manifest and the golden fixture and the default base seed):

```sh
python3 benchmarks/scripts/zqcbench_reference_vectors.py vectors.json \
    --package ../tcontract-qcbench/corpus/seed_generator
ZQCBENCH_REFERENCE_VECTORS=$PWD/vectors.json \
    cargo test --release -p tcontract-bench --lib seed::
```

Without the variable the two tests that read the file return after saying
so; the whole-tensor comparison runs only in a release build (it is skipped,
with a message, in a debug build). The file's digests of the package's
manifest and golden fixture must equal the pins above, or the tests refuse
the file: vectors of another revision compare nothing. The corpus package is
not vendored for this (it is read where it is checked out), so CI does not
run these two comparisons.

## Checking and refreshing

`benchmarks/scripts/zqcbench_seed_sync.py` (Python 3, standard library only)
is the mechanical check and the mechanical refresh. The corpus checkout is
the sibling directory `../tcontract-qcbench` by default; override it with
`--corpus DIR` or `ZQCBENCH_CORPUS`.

```sh
# Do the vendored files hash to the pins above, and are they the bytes of the
# pinned commit in the corpus checkout?
python3 benchmarks/scripts/zqcbench_seed_sync.py --check

# Move the baseline: copy the five files from COMMIT in the corpus checkout
# and rewrite the commit and the five hashes above. Review the resulting diff,
# and the prose above, which quotes the commit's subject.
python3 benchmarks/scripts/zqcbench_seed_sync.py --update --commit <sha>
```

`--check` passes without a corpus checkout (it then verifies the pins only)
and reports when the checkout's `HEAD` has moved past the pinned commit, so a
stale baseline is visible without being an error.
