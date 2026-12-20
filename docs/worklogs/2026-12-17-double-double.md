# 2026-12-17 Homogeneous double-double contractions (#220)

The decision record (representation, owning crate, dependency, supported route,
kernel arithmetic requirement and rounding points) is in the
[decision log](../decision-log.md#2026-12-17-homogeneous-double-double-scalars-220),
following the maintainer decision on #220 (2026-12-17).

## Shape of the implementation

- **Newtype in `tcontract`, no `tcontract-kernel` dependency.** `api::DoubleDouble`
  (`#[repr(transparent)]` over `xprec::Df64`) implements the public `Real` and
  `Element` traits, `ElementOpApply`, and `num_traits::One`. Its `+`, `-`, `×`
  delegate to `xprec::Df64`'s double-double algorithms (Joldes et al.,
  Algorithms 6 and 12); no transcendental function, division or `sqrt` is used.
- **Sealed registry stays sealed.** `Scalar` drops its `Families` and
  `FaerGemm` supertraits in favour of hooks on the crate-private `Sealed`
  trait. The four built-in dtypes keep their registry menu and faer call;
  `DoubleDouble` (`PACKED_ONLY = true`) binds one static descriptor
  (`ref.f64x2.real.4x4`, `portable::real_tile::<DoubleDouble, 4, 4>`) via the
  new `ResolvedGemm::from_static_family`. `Plan::new_with_selector` keeps its
  `T: Families` bound.
- **Planner and output pass.** `Plan::build` skips the faer and inner-product
  strategies for `PACKED_ONLY` scalars and refuses all-batch problems with
  `Unsupported`; `new_rank_k` refuses them too, and `tcontract-capi` refuses
  `DType::F64x2` even when feature unification enables `tcontract/xprec`.
  The shared `strided-basic` output pass runs generically over `DoubleDouble`
  for `alpha == 0`, an empty `K`, and the separate-`C` pre-pass, so those paths
  stay in double-double arithmetic as well.

## Correctness and rounding

`crates/tcontract/tests/double_double.rs` compares executions against a pure-Rust
256-bit (`astro-float`) oracle built from the exact `(hi, lo)` input limbs, across:
low-limb values and cancellation (`(1 + 2^-60) * 1 - 1 + 2^-65`), `K = 100`
with `KC = 32` override, `K = 300` with default `KC = 256`, `DynamicTiles`,
separate and in-place `C` with nonzero `beta`, `alpha == 0` with NaN-poisoned
inputs, `beta == 0` with NaN-poisoned output, empty `K`, and 1T vs 4T pool
execution (bitwise identical). Observed per-case relative residuals span
`6.019e-36` to `7.889e-31` (about `6.0e-36` to `7.9e-31`) on Linux x86_64 (AMD
EPYC 9575F) with `rustc 1.99.1` (`--profile ci`, `xprec 0.2.4`,
`astro-float 0.9.6`), against a `1e-26` gate; an intermediate `f64` conversion
would cap accuracy near `1e-16` and fail the gate.

## Constraints and unmeasured items

No mixed precision, complex double-double, C ABI dtype, or SIMD double-double
family is provided. Performance was not measured: portable scalar double-double
loops do many more flops per multiply-add than `f64`, and no speed or parity
claim is made. No benchmark rows were added because the issue scopes this as
capability work with no performance claim.
