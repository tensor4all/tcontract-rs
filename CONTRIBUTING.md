<!-- unified contribution policy: ../../docs/contributing/rust-repositories.md in tensor4all/tensor4all-meta -->
# Contributing to tcontract-rs

The rules that apply to every Rust repository in `tensor4all` are in one place:
**[tensor4all-meta · docs/contributing/rust-repositories.md](https://github.com/tensor4all/tensor4all-meta/blob/main/docs/contributing/rust-repositories.md)**.
Read that first — it covers the issue-first workflow, what a pull request body has to contain, red-first tests, the
gates every repository runs, the review requirement, and the version policy.

This file only records what is specific to `tcontract-rs`:

## Local facts

- **MSRV**: `rust-version = "1.89"` in the workspace `Cargo.toml`, inherited by every crate
  (`rust-version.workspace = true`). The `msrv` job builds `cargo build --workspace --all-targets` on `1.89.0`; every
  other Rust job uses `stable`, and `nightly` is installed only in the `placement` lane for `cargo-public-api`.
- **Feature combinations CI builds**: every job but two builds default features (all four `dtype-*`). The `dtype-features`
  job turns them off: `clippy --lib --no-default-features` (the empty set pins `dead_code`), `clippy --lib` for
  `dtype-f64,dtype-c64`, `dtype-c32` and `dtype-f32,dtype-c64`, `cargo test -p tcontract-kernel --lib` with
  `dtype-f64,dtype-c64` and with `std,dtype-f64` (plus the matching `cargo clippy --lib`), and `cargo test -p
  tcontract-dtype-gate` with `dtype-f64,dtype-c64`, `dtype-c32` and `dtype-f32,dtype-c64`. The gate test lives in its own `publish = false` crate because `tcontract-testkit` (a
  dev-dependency of `tcontract`) re-enables every dtype on `tcontract`, which would make a reduced build of it
  vacuous. `tcontract-kernel` has `default = ["std", "dtype-*"]` and no crate is `#![no_std]`. The `isa-gate`
  job's refusal check builds it with `--no-default-features` to prove a `std`-less build above the baseline target
  is refused at compile time (the `std` feature only gates run time detection). The remaining lanes differ by
  profile and target: `cargo test --profile ci --workspace` on both operating systems (macOS daily), `--profile
  release-test` on Linux, the C ABI test and its exported-symbol list, and an installed and a prebuilt `cmake`
  consumer.
- **Platforms claimed**: `ubuntu-latest` and `macos-latest` for `clippy`, `test` and `capi`. `ubuntu-latest` runs
  them on every PR and every push to `main`; `macos-latest` runs them only on the daily schedule and on manual `workflow_dispatch` of
  `ci.yml`, because macOS runners are costly and limited to five concurrent jobs across the organization. `fmt`, `placement`,
  `scripts`, `test-release`, `c-consumer`, `msrv`, `doc` and `isa-gate` run on `ubuntu-latest` only.
- **Local gate**:

  ```sh
  cargo build --profile ci -p tcontract-capi && cargo test --profile ci --workspace
  ```

  The `cargo test` run includes ZQCBench's Rule 2A conformance tests, which read
  `corpus/seed_generator/call_realizations.json` from the corpus repository at
  its pinned commit: set `ZQCBENCH_CALL_REALIZATIONS` to a checkout's copy (CI
  does); without it they fail, naming the commit and how to get it.

  The `cargo build` is the step people forget: `crates/tcontract-capi/tests/c_abi.rs` links the built shared library,
  and `cargo test` alone builds only the rlib, so three of its tests fail with `libtcontract_capi ... not built`.

## Anything here that departs from the shared rules

Nothing departs from the rules in the shared page. This repository adds a `deny`/`cargo-public-api` placement check
(no `rayon` type in `tcontract-exec`'s public API), the `release-test` profile lane, and the C consumers that link the
built library.
