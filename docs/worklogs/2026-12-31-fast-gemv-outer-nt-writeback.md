# Guarded fast paths for GEMV, `k == 1` outer products, unit-stride-`H` batch-inner GEMV, and NT slab write-back

## Motivation and scope

On ZQCBench L1 quantum-chemistry contractions, four memory-bandwidth-bound and
shallow-`K` regimes spent most of their time in 2D packing, RFO output traffic,
or per-batch dispatch overhead rather than GEMM compute:

1. **Vector-matrix contractions (`m == 1` or `n == 1`)** (`coulomb.matrix`,
   `coulomb.aux_density`, `t1.fov_theta`, `bse.sigma`): the packed driver paid
   full 2D packing and five-loop micro-tile overhead for rank-1 free groups.
2. **Batched contractions with a unit-stride batch axis (`H`)**
   (`fae.cd_inner_v`): the faer strategy looped item-by-item over `H`, missing
   SIMD vectorization along the contiguous batch axis.
3. **Rank-1 outer products (`k == 1`, `m > 1 && n > 1`)**
   (`t2.ring_t1t1_outer`) and **tiny-row shallow-`K` panels** (`t2.occupied`):
   2D packing plus read-for-ownership (RFO) cache-line fills on large
   `beta == 0` outputs doubled DRAM traffic, and row-split grids under-utilized
   4T parallelism when `m` was tiny.
4. **Shallow-`K`, unit-stride-`M`, large `beta == 0` packed GEMM tiles**:
   normal cacheable stores paid RFO on full output writes even after `N`-panel
   tiling.

No public API, C ABI symbol, dependency, or explicit-packed (`PlanConfig`
explicit packed / custom partition / rank-k) behavior changes.

## What changed

- `crates/tcontract/src/driver/gemv.rs`: copy-free Tensor-GEMV fast path
  (`try_execute_gemv`) with AVX-512F `f64`/`c64` AXPY/DOT micro-kernels
  (runtime-dispatched via `is_x86_feature_detected!("avx512f")`), strict
  contiguity/footprint/width guards, and `Exec`-owned thread partitioning.
- `crates/tcontract/src/strategy/faer.rs`: unit-stride-`H` batch-inner GEMV
  (`batch_inner_gemv_eligible` / `run_batch_inner_gemv`) with runtime-dispatched
  AVX-512F `f64`/`c64` FMA4/FMA1 inner kernels, strictly gated to unit-stride
  `H`, `|m_k| <= |m_l|`, and non-small-batch regimes so small/dense GEMMs stay
  on faer.
- `crates/tcontract/src/driver/outer.rs` & `crates/tcontract/src/plan/orientation.rs`:
  output-ordered `k == 1` outer-product streaming (`try_execute_outer_k1`,
  confined to `CSpec::Absent` so `beta == 0` is guaranteed at plan/route time)
  with 64-byte-aligned non-temporal stores (`_mm512_stream_pd`) on large
  outputs, plus `tiny_row_panel_prefers_columns` `(1, p)` column-split
  orientation for tiny-row shallow-`K` panels.
- `crates/tcontract/src/driver/tile.rs`: L1-staged 64-byte-aligned multi-column
  non-temporal slab write-back (`nt_slab_eligible`, staged inside
  `compute_block` via `stream_copy_nt`) for large `beta == 0`, shallow-`K`,
  unit-stride-`M` tiles (`k <= 16`, `m <= 256`, `nr <= 32`, `m * nr <= 1024`,
  `(m * nr * size_of::<T>()) % 64 == 0`, output `>= 32 MiB`), with scalar
  fallback. Parity is bitwise between slab on and slab off for one resolved
  kernel, blocking and grid; the tests assert on AVX-512F hosts that the slab ran,
  and elsewhere that it did not. Against another engine (the default plan sends
  this fusable shape to faer) agreement is to rounding only. A Direct kernel
  loses its in-place write under the slab, which moves the `alpha` scaling from
  the kernel to the emitter: that is bitwise equal for the registered reference
  Direct kernels, and not promised for one that folds `alpha` into its
  multiply-adds.
- `crates/tcontract/src/driver/mod.rs`, `driver/fused.rs`, `plan/analysis.rs`,
  `plan/execution.rs`: explicit-packed / ISA-pin bypass (`explicit_packed`),
  `has_c` plan-time flag for `k == 1` outer products, and shared
  `fast_path_route` / `batch_inner_gemv_lanes` helpers so `execution_route` and
  `execution_width` report the exact active scheduling kind and width of every
  fast path.

## Predeclared evaluation protocol and measured results

Measured in a sealed paired AB/BA benchmark harness on HPC2 (`i64m512re`,
exclusive 64-core node, `--cpu-freq=Performance`, `pinned.sh` 3 s warm-up,
N = 5 paired AB/BA rounds per cell on the same node/session, baseline pinned at
`815b8b75`, `plan` engine, cross-engine `plan` vs `tblis` verify on every
instance, per-cell regression guard `>= 1/1.03`, RSS guard
`candidate <= 2.0 * baseline + 512 MiB`, predeclared goal `>= 1.20x` geomean).

### Formal `dev_full` (12 L1 instances x {1T, 4T} = 24 cells)

- **Geometric mean speedup**: **`1.475521x`** (`optimization_pass`)
- **Cell guard failures**: `0 / 24` (minimum cell ratio `1.000253x`)
- **RSS guard failures**: `0 / 24`; **cross-engine verify**: `12 / 12` pass

| Instance | 1T paired ratio | 4T paired ratio | Primary mechanism |
| --- | ---: | ---: | --- |
| `cd_x2camf_ccsd_corpus/energy.tau_oovv` | 1.0007x | 1.0014x | Dense GEMM (untouched) |
| `cd_x2camf_ccsd_corpus/fae.cd_inner_v` | 3.0359x | 2.0004x | Unit-stride-`H` batch-inner GEMV |
| `cd_x2camf_ccsd_corpus/t2.ring_t1t1_outer` | 2.4714x | 2.8006x | `k == 1` NT outer-product |
| `pbc_r_ri_bse_corpus/bse.coulomb` | 1.0008x | 1.0003x | Dense GEMM (untouched) |
| `pbc_r_ri_bse_corpus/bse.sigma` | 1.5349x | 1.5087x | Copy-free Tensor-GEMV |
| `pbc_r_ri_bse_corpus/response.static` | 1.0011x | 1.0116x | Dense GEMM (untouched) |
| `pbc_r_ri_gdf_hf_corpus/coulomb.aux_density` | 1.6103x | 2.1958x | Copy-free Tensor-GEMV |
| `pbc_r_ri_gdf_hf_corpus/coulomb.matrix` | 2.1047x | 2.0958x | Copy-free Tensor-GEMV |
| `pbc_r_ri_gw_corpus/screened.left` | 1.0012x | 1.0017x | Dense GEMM (untouched) |
| `pbc_rccsd_corpus/t1.fov_theta` | 1.6256x | 1.5817x | Copy-free Tensor-GEMV |
| `pbc_rccsd_corpus/t2.lvv` | 1.0121x | 1.0149x | Dense GEMM (untouched) |
| `pbc_rccsd_corpus/t2.occupied` | 1.2381x | 2.2427x | `(1, p)` column-split + NT slab |

### Sealed disjoint 4-corpus holdout (8 instances x {1T, 4T} = 16 cells, aggregate-only)

- **Geometric mean speedup**: **`1.251144x`** (`optimization_pass`)
- **Cell guard failures**: `0 / 16`; **RSS guard failures**: `0 / 16`; **verify**: `8 / 8` pass

## Remaining constraints

- The specialized SIMD micro-kernels (`gemv`, `outer`, `tile` NT slab,
  `batch_inner_gemv`) are runtime-dispatched on x86_64 with `avx512f`; other
  architectures and CPUs without AVX-512F fall back to the existing packed/faer
  routes cleanly (verified by `aarch64-apple-darwin` cross-check and ISA gate).
- Rebased onto `origin/main` (`e110655a`) from the validated `815b8b75` base;
  upstream commits between `815b8b75` and `e110655a` are orthogonal to these
  four fast paths (`serial_one_item`, workspace slot locks, CPUID host row).
