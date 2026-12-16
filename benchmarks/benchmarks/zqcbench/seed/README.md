# ZQCBench seed package (vendored)

`zqcbench_seed_manifest.json`, `golden_generator.json` and
`call_realizations.json` are copied verbatim from `corpus/seed_generator/`
of the corpus repository
<https://github.com/chenningyuan/tcontract-qcbench>,
at commit `576d0783fa351fb7ea7a4fc6e3b8ac665b23d1fd` ("license: cover the whole
repository and drop the paper excerpts"). They are the seed contract
this harness reads and are the only copy of it here:

- `zqcbench_seed_manifest.json` names the 70 rows, their 121 tensors, scope
  tables and provenance, and indexes the anchor bundle; each row is one
  canonical call, with `canonical_call` naming its site and what the call's
  external momentum is, read off the recordings (`external_momentum`:
  `recorded_kptij` where the recorder kept the k-point indices and the tag is
  only a call number; `unknown_fixed_representative` where a call made
  several times has none recorded, and no value is claimed), and
  `retired_sites` keeping recorded alternates as audit provenance;
- `golden_generator.json` holds the bytes the normative generator writes for
  thirteen tensors;
- `call_realizations.json` records what running the application's own routes
  said of the 14 periodic CCSD and (T) rows: for each of the 12 realized
  rows that every captured call's operands are what the manifest's
  `realization` builds from the parent tensors, with the k-point table of the
  reference mesh and a fixture of parents and calls that this harness
  realizes again in its tests.

`tcontract_bench::seed` embeds all three (`benchmarks/src/seed/vendored.rs`);
the manifest names the SHA-256 of the record, and the reader refuses a
record that is not the one the manifest was built from. No value of the
files is transcribed into code, so a change to the seed package is one new
commit in the corpus repository and a refreshed copy here, never an edit to
these files. `benchmarks/src/seed/` is a close
translation of the package's `rng.py`, `scope.py` and `generator.py`; see
`docs/provenance.md`.

The corpus repository is MIT-licensed: see its root `LICENSE`
(`SPDX-License-Identifier: MIT`), copyright (c) 2026 Ning-Yuan Chen.
Unless a file or directory says otherwise, the license covers every file in
the repository, `corpus/` (with the seed generator and its data), `plan/`,
`3D_Fig/` and `skills/`; material that is not the author's own states its
own license in place, and the papers a corpus cites by DOI are not copied
into the repository.

The anchor bundle is not here: its 37 operand files (159,054,256 bytes) stay
outside git, and `zqcbench` takes their directory with `--anchor-bundle DIR`
(or `ZQCBENCH_ANCHOR_BUNDLE`) and checks every file against the manifest's
SHA-256 and size before it uses one.

SHA-256 of the files as vendored (checked by `cargo test -p tcontract-bench`
and by `zqcbench seed-accept`):

```
40004c98a54ab9915883dac759c8104b0fb7b160f7837b014f3e82907c9820ae  zqcbench_seed_manifest.json
8493bb7c0f3c5cc085a5599be63d416de2de336f700d54950e643ecbae19402e  golden_generator.json
5ae146b6edb45d6d4379078a91a211f0694dcd905314dc9a06a2ad2ab3a1f0ff  call_realizations.json
```

## Reference vectors from the package

The golden fixture holds thirteen small tensors. To compare the port with
the package on the manifest's own tensors, `benchmarks/scripts/zqcbench_reference_vectors.py`
runs the *package's* generator (it needs numpy) and writes the SHA-256 of
three windows of each of the 119 tensors with reference extents and of the
68 whole tensors of at most 128 MiB, together with the package's identity:

```sh
python3 benchmarks/scripts/zqcbench_reference_vectors.py vectors.json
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

# Move the baseline: copy the three files from COMMIT in the corpus checkout
# and rewrite the commit and the three hashes above. Review the resulting diff.
python3 benchmarks/scripts/zqcbench_seed_sync.py --update --commit <sha>
```

`--check` passes without a corpus checkout (it then verifies the pins only)
and reports when the checkout's `HEAD` has moved past the pinned commit, so a
stale baseline is visible without being an error.
