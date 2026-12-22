# Provenance, licenses, and citation

On 2026-10-11 (issue #105) the repository and its crates were renamed from
`tprims-*` to `tcontract*` (repository `tensor4all/tcontract-rs`); see the
[migration guide](migration-tprims-to-tcontract.md) for the surface mapping.
Historical statements below keep the names they recorded at the time, and the
import records of Phase 0 describe the pre-rename repository.

This repository began with research notes. In Phase 0 (2026-09-29) three
projects were imported with `git subtree add` without `--squash`, so their
history and authorship are preserved:

| Directory | Upstream | Commit | License | Notices kept |
| --- | --- | --- | --- | --- |
| `strided/` (removed) | [tensor4all/strided-rs](https://github.com/tensor4all/strided-rs) | `71b7cb9` | MIT OR Apache-2.0; `strided-perm` also BSD-3-Clause (HPTT-derived) | removed with the directory |
| `tensorprimitives/` (dissolved, see below) | [lkdvos/tensorprimitives-rs](https://github.com/lkdvos/tensorprimitives-rs) (Lukas Devos) | `8cda75e` | MIT OR Apache-2.0 | root `LICENSE-*`, per-crate `LICENSE-*` |
| `benchmarks/` | [tensor4all/strided-rs-benchmark-suite](https://github.com/tensor4all/strided-rs-benchmark-suite) | `0550611` | MIT | `benchmarks/LICENSE` |

On 2026-09-30 `strided/` and the strided and einsum benchmarks under
`benchmarks/` were removed: strided-rs is again an external dependency
(now pinned to its published v0.4.6 release), and its benchmarks live in
strided-rs-benchmark-suite. The only tcontract addition to strided,
`run_with_exec`, moved to `tcontract_exec::strided` and deleted when strided 0.7 took the placement token directly. Their history stays
reachable through the import merges.

`crates/tcontract-capi/include/dlpack/dlpack.h` is DLPack v1.1
(<https://github.com/dmlc/dlpack>, tag `v1.1`), copied verbatim under the
Apache License 2.0 (`crates/tcontract-capi/include/dlpack/LICENSE`); the Rust
`#[repr(C)]` mirror in `tcontract-capi/src/dlpack.rs` follows it.

`crates/tcontract-capi/include/tapp.h` and `include/tapp/*.h` are the TAPP C API
headers of <https://github.com/TAPPorg/reference-implementation> at commit
`77c32d744ee6d339f504620cc80b8679601669bc` (BSD 3-Clause), copied verbatim with
the upstream `LICENSE.md` and `AUTHORS.md`; `include/tapp/README.md` records the
commit and the SHA-256 of each file, which `cargo test -p tcontract-capi`
checks. The ABI baseline is this commit, not moving `main`.

The history of an imported file is reachable through the import merge
commit's second parent (for example `git log 6a84228^2 -- strided-perm/src/lib.rs`).

## Kernel-layer move (2026-09-30)

Pure-rename commit `d5776b8` moved Lukas Devos's tensorcontract files into
`crates/tprims-gemm-kernel` (`element`, `scatter`, `pack`, `writeback`,
`kernel/cache`) and `crates/tprims-kernel-tensorcontract`
(`kernel/{scalar,simd,x86,aarch64}`); both crates were merged into
`crates/tcontract-kernel` by a pure `git mv` commit in #37, so `git log --follow`
reaches these commits. The type/selection split of
`kernel/mod.rs` retains the original bodies and relocates their tests.
Both crates retain Lukas Devos in `authors` and copies of the imported
MIT/Apache-2.0 license texts. `git log --follow` reaches the original files;
no imported history was rewritten. Plain `git subtree pull` no longer
updates these moved files: upstream changes must be reconciled explicitly.
The kernel provider no longer has a tensorcontract dev-dependency: the
custom-scalar contraction doctest went with the public `KernelSet` trait.

## Contraction-crate move (2026-10-02, source integration PR 3)

Lukas Devos's `tensorcontract` crate (`plan.rs`, `driver.rs`, `driver/dynamic.rs`, `select.rs`, `resolve.rs`, `batch.rs`,
`buffer.rs`, `reference.rs` and its tests) moved by `git mv` into `crates/tcontract` (and the oracle into
`crates/tcontract-testkit`), and `tensorprimitives-bench` into `benchmarks/` (`tcbench`), each in a pure-rename commit
followed by separate edit commits; the splits are listed in
[the migration guide](migration-2026-10.md#source-moves-pr-3). `crates/tcontract` keeps Lukas Devos in
`authors` and carries the imported license texts (`LICENSE-MIT`, `LICENSE-APACHE`); commits that touch his code carry a
`Co-authored-by` trailer. The faer batched loop of `tprims-blas` was reduced to the copy-free path in
`strategy/faer.rs`; the permute+GEMM approach is tenferro-rs's CPU `dot_general` (`tenferro-cpu/src/dot_runtime.rs`,
`gemm/mod.rs` at `5a4e7fd`), reimplemented.

### Downstream kernels (issue #28)

A downstream crate that supplies its own kernels through a caller-scoped
`KernelCatalog` reports itself as `Origin::External { crate_name, license }`.
tcontract prints those strings in diagnostics (`PlanReport`'s `PackedReport::origin`,
`list_kernels`/`KernelCatalog::list`) and never labels them `Portable` or
`Tensorcontract`; it does not vouch for their license or correctness, which
is the provider's `unsafe` promise at admission. `tcontract_testkit::custom_kernels` (formerly the
`tprims-custom-kernel-test` crate) is the test stand-in: its kernels are new MIT OR Apache-2.0 code written for
the test, and its complex family calls the project's own public reference loop
(`portable::cplx_tile`), so no upstream kernel body is copied.

## TAPP C ABI and the dissolution of `tensorprimitives/` (2026-10-02, source integration PR 4)

`tprims-core`, `tprims-bundle` and Lukas Devos's `tensorprimitives-tapp` were merged by `git mv` into
`crates/tcontract-capi` (libtcontract_capi), then split by responsibility in a following commit (the ledger is in
[the migration guide](migration-2026-10.md#c-abi-pr-4)). `tcontract-capi` keeps Lukas Devos in `authors`, carries the
imported license texts, and the commits touching his code carry a `Co-authored-by` trailer. His second copy of `tapp.h`
was deleted: the pinned upstream headers above are the only declaration.

The remaining `tensorprimitives/` tree was then dissolved. Its `docs/`, `README.md` and `CHANGELOG.md` moved by `git mv`
to [`docs/archive/tensorprimitives/`](archive/tensorprimitives/README.md) (the README and CHANGELOG as
`original-README.md` and `original-CHANGELOG.md`; the archive is a historical record, its relative links to the
deleted trees do not resolve); its `LICENSE-MIT` and `LICENSE-APACHE` moved to the repository root, with the copyright
line "Lukas Devos and tensor4all contributors". `CONTRIBUTING.md`, `CLAUDE.md`, `RELEASING.md`, `.gitignore`,
`scripts/` and `bench-results/` were deleted. The supported `tcbench` workflow needs none of the deleted scripts; its
helpers are `benchmarks/scripts/`.

The parent of the deletion commit, the last commit that contains the deleted trees, is

`0fc06f4578e20017e510807ccaaa72ab4bab08f4`

and the deleted measurement record and scripts are browsable at
[`tensorprimitives/bench-results`](https://github.com/tensor4all/tcontract-rs/tree/0fc06f4578e20017e510807ccaaa72ab4bab08f4/tensorprimitives/bench-results)
and [`tensorprimitives/scripts`](https://github.com/tensor4all/tcontract-rs/tree/0fc06f4578e20017e510807ccaaa72ab4bab08f4/tensorprimitives/scripts). This
repository's PR 4 must be merged with a merge commit (or the SHA tagged) so that the commit stays reachable.
The three crates under `tensorprimitives/crates/` (`tensorcontract`, `tensorprimitives-bench`, `tensorprimitives-tapp`) had already moved by then; their last in-place tree is main at `6edb664f0b02fbc6fc27072b83f41479561db593`, which the archived README's crate links use. Source comments that cite `tensorprimitives/bench-results/...` or `tensorprimitives/scripts/...` refer to that tree.

## Three different uses of prior work

1. **Published algorithm or documented API:** Implement independently from a paper or public operation contract. Record the paper and the important implementation choices in the module and research notes. The algorithm itself does not bring the upstream software license into independently written code. This idea/expression distinction is stated by the [U.S. Copyright Office](https://www.copyright.gov/register/tx-programs.html); local law and any patent claims are separate questions.
2. **Code port or close translation:** Treat the affected code as derived from the original. Preserve the original file-level copyright and license notices, name the source file/version in the new file, and include the full required license text with source and binary distributions. Changing language or variable names does not make it independent.
3. **External oracle or benchmark:** Running an installed BLIS, TBLIS, faer, OpenBLAS, or LAPACK implementation without copying its files does not put its source in this repository. If its code or test vectors are imported, reclassify that import under item 2 or examine the exact file's terms.

The [shared tensor4all provenance policy](https://github.com/tensor4all/tensor4all-agent-rules/blob/main/rules/common/provenance.md) calls for recording source provenance when code is written, rather than reconstructing it later. Scientific credit is due even when no code license transfers. Cite the original algorithm papers and relevant implementation papers in documentation and publications.

## Verified upstream license starting points

| Project | Project license file | Review note |
| --- | --- | --- |
| faer | [MIT](https://github.com/sarah-quinones/faer-rs/blob/main/LICENSE) (GitHub mirror of Codeberg project) | Keep the original copyright and permission notice when copying substantial code. |
| BLIS | [BSD 3-Clause](https://github.com/flame/blis/blob/master/LICENSE) | The root license explicitly says to inspect file-level copyright headers. |
| TBLIS | [BSD 3-Clause](https://github.com/MatthewsResearchGroup/tblis/blob/master/LICENSE) | Its license says “except where otherwise indicated”; inspect each imported file. |
| OpenBLAS | [BSD 3-Clause](https://github.com/OpenMathLib/OpenBLAS/blob/develop/LICENSE) | Inspect the exact imported test/source file and bundled subproject; the root text alone is not a file inventory. |
| Reference LAPACK | [LICENSE](https://github.com/Reference-LAPACK/lapack/blob/master/LICENSE) | Check the selected file and version before reuse. |
| gemmkit | [MIT or Apache-2.0](https://github.com/SomeB1oody/gemmkit) | Verify the chosen release's package contents if integrating. |
| tenferro-rs | MIT OR Apache-2.0 | Planned port (Phase 1): permute plus batched GEMM contraction and the CPU GEMM driver from `tenferro-cpu`. Same maintainers; record the source commit. |
| tensorprimitives-rs | MIT OR Apache-2.0 | Imported (Phase 0) at `8cda75e` with `git subtree add`, history and authorship preserved, then moved into `tcontract-kernel`, `tcontract`, `tcontract-capi`, `tcontract-testkit` and `benchmarks/` by pure-rename commits (TBLIS-style direct contraction and driver, scalar and SIMD microkernels, the TAPP C API) by Lukas Devos; the tree is dissolved, see below. |
| gemm-f64, gemm-f32, gemm-common | [MIT](https://github.com/sarah-ek/gemm/blob/main/LICENSE) | Called, not copied (the adapter `tprims-kernel-gemm` was removed in #37): it reached the public microkernel tables through a shim. The microkernel module is undocumented upstream, so the versions are pinned exactly (`=0.19.0`) and a bump has to be re-checked. |
| private-gemm-x86 | [MIT](https://github.com/sarah-ek/gemm-x64-v2/blob/main/LICENSE) | Called, not copied (the adapter `tprims-kernel-pgx86` was removed in #37): it wrapped the single `gemm` entry point, pinned exactly (`=0.1.20`) for the same reason. |
| `tprims-kernel-cplx` (project-owned, MIT OR Apache-2.0) | n/a | Independent intrinsics written from the interleaved complex arithmetic `Cr += Ar*Br - Ai*Bi; Ci += Ai*Br + Ar*Bi` with a signed swap formed once per A vector, as stated in issue #30. Not a port: no source of `gemm-c32/c64` (0.19.0: `mod microkernel` is private, so no callable tile entry exists) or `private-gemm-x86` (0.1.20: `call_microkernel`/`millikernel_*` take a custom register/parameter ABI, unusable as a `TileUkrFn` without a larger adapter) was read into or copied. Reuse check done 2026-10-01 against the pinned registry sources; the independent-intrinsics route was chosen for that reason. Panels, scatter, write-back and scheduling are the existing driver's (Lukas Devos's tensorcontract driver). Its families report `Origin::Cplx` (crate `tprims-kernel-cplx`, `MIT OR Apache-2.0`); `Origin::External` is reserved for downstream third-party kernels. |

### Double-double scalar (2026-12-17, issue #220)

`DoubleDouble` in `crates/tcontract/src/api/double_double.rs` is a newtype over
[`xprec`](https://github.com/tuwien-cms/xprec-rs) 0.2.4 (MIT, Markus Wallerberger
and others, TU Wien), called as an optional dependency of `tcontract` behind the
`xprec` feature. Its `+` and `×` implement Algorithms 6 and 12 of Joldes et al.,
*ACM Trans. Math. Softw.* 44(1), 2018. No `xprec` source was copied into this
repository; `tcontract` binds its own static descriptor over
`tcontract_kernel::portable::real_tile` through `ResolvedGemm::from_static_family`.
The integration tests use [`astro-float`](https://github.com/stencillogic/astro-float)
0.9.6 (dev-dependency only, MIT, pure Rust) as an independent 256-bit oracle;
no test code from either project was imported.

### Per-origin crate rule

A crate that contains imported code states its origin, authorship and license
in its manifest and keeps the imported license texts beside it
(`tcontract-kernel`, `tcontract`, `tcontract-capi`). A crate that only *calls*
another project carries the same provenance in this file and in its header, but
its own license is the project's (as `tprims-kernel-gemm` and
`tprims-kernel-pgx86` were, before #37 removed them). The kernel contract crate
(`tcontract-kernel`) is project code: it was written here, from the design and
the research notes, and only the *moved* kernel files carry Lukas Devos's
authorship.

### The no-port rule (issue #23)

The switchable-engine work is a **contract around** other people's kernels, not
a port of them: a family holds a function pointer to a compiled upstream kernel
or to one of ours, and the driver calls it. No upstream kernel body was copied
into `tprims-gemm-kernel` (or the removed `tprims-kernel-gemm` and `tprims-kernel-pgx86`), and
`faer` remains a called dependency under its upstream license, which is not the
project's: nothing here relicenses it. Any future port would be a new decision
with its own provenance record.

[MIT](https://opensource.org/license/mit) requires its copyright and permission notices in copies or substantial portions. [BSD 3-Clause](https://opensource.org/license/BSD-3-clause) requires retaining the copyright notice, conditions, and disclaimer in source redistributions, reproducing them in binary distribution materials, and not implying endorsement. A `NOTICE` file is useful as an index, but its name alone does not satisfy these conditions. Including such permissively licensed portions does not, by itself, relicense unrelated original project code.

For any future imported file, record: upstream project, URL, version or commit, path, relationship (verbatim/ported/adapted/test fixture), applicable license, retained copyright headers, and the distribution path for license texts. Review package artifacts before publication.

## ZQCBench seed generator (2026-12-10; repinned 2026-12-16, 2026-12-17; manifest repinned 2026-12-22)

`tcontract-bench`'s `seed` module (`benchmarks/src/seed/`) is a **code
port** (use 2 above) of the ZQCBench seed package:
[chenningyuan/tcontract-qcbench](https://github.com/chenningyuan/tcontract-qcbench)
(Ning-Yuan Chen), `corpus/seed_generator/`, at generator code-port commit
`3ef447c1591ba60eec887eed10c4929e03554a04` ("corpus: keep only delta
provenance evidence"), which is unchanged by the manifest repin below.
The earlier pins (`1b629338…`, rebased through `576d0783…` and
`8841da21…`) moved the corpus from a vendored-evidence layout to schema 2 —
the runtime manifest alone, the k-point conservation table derived from the
mesh, the generator's constants in `generator_contract.json`, the anchor
bundle and provenance evidence external — and `3ef447c…` made the
provenance artifact delta-only and put the binding of the Rule 2A contract
to `call_realizations.json` into the manifest's `momentum.record`; the
harness's vendor set shrank to two files vendored verbatim, the manifest
compiled in as static Rust, and the record bound by digest and kept by the
corpus. `scope.py` and the golden fixture are byte-identical across those
commits, and `179b49cd…` corrected the `rng.py`/`generator.py` docstrings
that state the normative evaluation order and the `exp2` error bound the
port follows. The pin-by-pin history is in
`docs/worklogs/2026-12-15-zqcbench-replacement.md` and the 2026-12-17
ZQCBench worklogs. The reference vectors the tests compare against are
computed by the package at the unchanged generator code-port commit.

The **active manifest and CI data pin**, repinned on **2026-12-22**, is
`ccb5d4bdddb8c4799e53ecbe89ab0b915550d4b4` ("corpus: add ZQCBench
compute-load tier rule", corpus PR #3). It changes eight rows' `tier`
fields and the source-manifest digest (`CORPUS_SOURCE_SHA256`) only: the
seed generator code and the two vendored files are unchanged. The seed
README (`benchmarks/benchmarks/zqcbench/seed/README.md`) and
`benchmarks/src/seed/static_corpus.rs` (`CORPUS_SOURCE_COMMIT`) carry this
active data pin; CI's corpus checkout pin matches it.

| Here | There | Relationship |
| --- | --- | --- |
| `seed/philox.rs` | `rng.py`: `philox_reference`, `tensor_key`, `_indices`; the Philox constants and the stream label read from `generator_contract.json` | close translation. The Philox4x64-10 constants are the reference implementation's (Random123 v1.14.0, `philox.h`); the algorithm is Salmon, Moraes, Dror and Shaw, "Parallel random numbers: as easy as 1, 2, 3", SC11, doi:10.1145/2063384.2063405 |
| `seed/exp2.rs` | `rng.py`: `exp2` | close translation, operation for operation, no fused multiply-add |
| `seed/scope.rs` | `scope.py`: `ScopeSpec`, `effective_zero_frac`; the quantile levels and the denormal floor read from the contract | close translation |
| `seed/generator.rs` | `generator.py`: `generate`, `generate_range`, `generate_operands`, `_modulus`, `_disk` | close translation. The source's slab scheme (`_slabs`) is replaced by contiguous segments of the output array, which the value-at-an-index rule leaves unobservable |
| `seed/contract.rs` | `contract.py`: the reader of `generator_contract.json` | close translation; the constants are read from the vendored file at run time and never copied into code |
| `seed/momentum.rs` | `momentum.py`: `nk_of`, `coords`, `index`, `kpoint_of`, `table`, `digest` | close translation: kconserv of a Gamma-centred mesh from the mesh itself, last axis fastest, nothing stored. Checked against the table the previous pin's manifest stored, all 19,683 entries, and against the record's fixture meshes |
| `seed/sha256.rs` | none | written here from FIPS 180-4: the workspace lock file holds no hash crate |
| `seed/manifest.rs`, `seed/golden.rs` | what `build_manifest.py` (schema 2) and the golden fixture's writer produce | readers of those formats; a row's extents, GEMM sides and bytes are derived here as `derive.py` derives them there, and pinned by the row-integers and scope-floats digests the tests hold; no code translated |
| `seed/record.rs` | `verify_call_realizations.py`'s record, `call_realizations.json` | a reader of that format (schema 2: the reference mesh, its k-point count and the digest of the kconserv table the mesh gives); since 2026-12-18 the reader is single-owned in `crates/tcontract-testkit/src/zqcbench.rs`, linked by the bench only behind its `fixture` feature (the package's test targets), against an explicit binding/mesh/rows context and sha256/kconserv callbacks the bench supplies; `check_record` holds `call_realizations.json` to the manifest's `momentum.record` binding; no code translated |
| `seed/realize.rs` | `registry.py`'s declaration of how one call of a periodic CCSD or (T) row reads its parent tensors (the k-point table and the reads of Rule 2A) | written here from the declaration. The application's own code (the PySCF fork's routes) is neither translated nor called: the module is checked against the calls those routes made and the record captured |
| `benchmarks/benchmarks/zqcbench/seed/` | `corpus/seed_generator/` | two files vendored verbatim (the golden fixture and the generator contract), the runtime manifest compiled in as static Rust, and the record bound by digest and kept by the corpus; the corpus alone keeps the provenance evidence; `benchmarks/scripts/zqcbench_seed_sync.py` checks them against the commit and refreshes the vendored copies |
| the tests' vectors | `golden_generator.json`, and digests `benchmarks/scripts/zqcbench_reference_vectors.py` computes with the package's own generator | test fixtures. The SHA-256 and Philox vectors are also checked against the published FIPS 180-4 and Random123 values |

**License: MIT.** The corpus repository is MIT-licensed: its root `LICENSE`
(copyright (c) 2026 Ning-Yuan Chen, `SPDX-License-Identifier: MIT`) covers
every file of the repository at the pinned commit unless a file or directory
says otherwise, `corpus/` with the seed generator and its data included;
material that is not the author's own states its license in place, and the
papers a corpus cites are not copied into the repository. (The license was
added on 2026-12-15 and extended to the whole repository before the pin;
earlier seed commits carried no license file — the worklogs above record the
commits.) The port and the two vendored files are therefore a close
translation and a verbatim copy of an MIT-licensed package; keep the
upstream copyright and permission notice in copies or substantial portions.
The corpus `LICENSE` is the license text to reproduce.

## Intel oneMKL distinction

The [Intel oneMKL product](https://www.intel.com/content/www/us/en/docs/oneapi/programming-guide/2025-0/intel-oneapi-math-kernel-library-onemkl.html) and the open-source oneMKL/oneMath interface project are distinct. Public oneMKL APIs and academic papers can inform an independent implementation; do not assume optimized product internals are available as open-source implementation material. Check the applicable terms before using any Intel source or binary.
