# Thin-output-side sweep (tcontract-rs#160, minisforum host)

One-host evidence for the short-output-side rule approved for evaluation in
#160. **No routing code was changed.** This is one CPU family; it is a row for
that host, not a global threshold.

## Host and method

- Host: `minisforum`, 24 logical CPUs, one thread per core (SMT not exposed),
  single 36 MiB L3 domain (`0-23`), 31 GiB RAM.
- CPU: Intel 13th Gen Core i9-13900HX, family 6, model 183 (Raptor Lake,
  AVX2/FMA/AVX-VNNI only; no AVX-512). `boost=1`, cpufreq governor `powersave`.
- Rust: `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0`; release
  profile `opt-level=3`, thin LTO, `codegen-units=1`, default target CPU
  (`RUSTFLAGS` unset, matching the existing `faer-limit-sweep` probe).
- Measured source commit: `9480612c7bfa2672e0ae923a52a7e0a29654d9e7`
  (`experiments/faer-limit-sweep`).
- Command: `PATH="$HOME/.cargo/bin:$PATH" CARGO_BUILD_JOBS=4
  bash experiments/faer-limit-sweep/run-thin.sh 1 {1,2,3}`, i.e. three
  guarded sessions, each running 1T on CPU `0` and 4T on CPUs `0,1,2,3`;
  binary arguments `--shapes thin --c-modes absent --threads {1,4}
  --arms default,packed,faer_forced --reps 5 --prime-ms 500`.
- 1T uses `Exec::serial()`; 4T uses a `threadteam::Pool` of 4 reserved as a
  team and a team-carrying token (`team.exec(4)`), so faer runs with
  `Par::Team` and the packed driver uses the same 4-slot token.
- Every sub-run passed `benchmarks/scripts/pinned.sh` (`idle before and
  after`, 3 s window, max busy 0.05). All six sub-runs are valid; session 3's
  4T passed on attempt 2. The host is shared by several worker slots, so
  measurements started only when the idle guard passed.
- Statistic: best of 5 calls per arm after 500 ms untimed wall-clock priming
  per arm. Each cell was repeated in three sessions; tables give the ratio of
  the median across sessions of `packed` ns to `faer_forced` ns (`>1` means
  faer faster). Raw rows: `results/thin-session{1,2,3}.csv`, checks in
  `results/thin-session{1,2,3}.txt`, guard logs in `*.guard`, summary in
  `results/thin-summary.json`.

## Shapes

Column-major contiguous, `D[i,k] = sum_j A[i,j] B[j,k]`, `absent` / overwrite
mode (`CSpec::Absent`, `alpha=1`):

- `thin_m`: `(s x 141) * (141 x 282) -> (s x 282)`, short output side `m=s`.
- `thin_n`: `(282 x 141) * (141 x s) -> (282 x s)`, short output side `n=s`.
- `s` in `{1,2,4,6,8,12,16,24,32}`; all four dtypes `f64,f32,c64,c32`.
- Controls: squares `n=64,128,256`, `mps_site chi=64`, and larger-volume
  thin shapes `s={16,32}` with `k=512, long=2048` in both orientations.
  `mnk` is the packed plan's fused per-item `m*n*k`.

All 312 checks per session (26 shapes x 4 dtypes x 3 arms x 1T/4T) passed
the naive label oracle. Worst relative error over all sessions: `f64`
`7.8e-16` (default/faer) and `1.8e-15` (packed); `c64` `3.9e-15` /
`2.5e-15`; `f32` `6.0e-7` / `7.2e-7`; `c32` `2.1e-6` / `1.6e-6`
(tolerance `1e-10` for f64/c64, `1e-5` for f32/c32). Packed-vs-faer worst
relative difference: `f64 1.83e-15`, `c64 4.39e-15`, `f32 5.89e-7`,
`c32 1.18e-6`. They differ in at least one element on some checks
(f64 30/312, f32 30/312, c32 138/312, c64 150/312); this is the expected
summation-order last-bit difference. Repo tests `faer_limit` and
`small_gemm` (release) also pass unchanged.

## Crossover (packed/faer median ratio, 1T/4T)

Values below 1 mean packed was faster. Full min/max and ns are in
`results/thin-summary.json`.

### f64
| orientation | s=1 | s=2 | s=4 | s=6 | s=8 | s=12 | s=16 | s=24 | s=32 |
|---|---|---|---|---|---|---|---|---|---|
| thin_m | 3.65/3.22 | 1.58/1.58 | 1.75/2.60 | 1.53/2.75 | 1.97/2.08 | 2.11/4.05 | 1.41/2.89 | 1.50/1.59 | 1.36/2.33 |
| thin_n | 3.36/3.35 | 3.36/3.40 | 2.90/3.70 | 1.79/3.12 | 2.13/3.08 | 1.61/2.55 | 1.47/2.28 | 1.32/1.94 | 1.32/1.82 |

### f32
| orientation | s=1 | s=2 | s=4 | s=6 | s=8 | s=12 | s=16 | s=24 | s=32 |
|---|---|---|---|---|---|---|---|---|---|
| thin_m | 5.03/4.36 | 1.25/1.20 | 1.29/1.04 | 1.38/1.69 | 1.67/2.48 | 1.49/2.64 | 1.94/2.06 | 2.05/3.41 | 1.41/2.21 |
| thin_n | 2.63/3.72 | 4.09/3.86 | 3.41/3.03 | 2.11/2.67 | 2.42/3.28 | 1.79/3.19 | 1.65/2.86 | 1.43/2.42 | 1.42/2.25 |

### c64
| orientation | s=1 | s=2 | s=4 | s=6 | s=8 | s=12 | s=16 | s=24 | s=32 |
|---|---|---|---|---|---|---|---|---|---|
| thin_m | 3.50/4.04 | 2.01/2.75 | 2.21/2.28 | 2.45/3.51 | 1.51/2.25 | 1.60/1.72 | 1.43/2.07 | 1.35/2.02 | 1.24/1.54 |
| thin_n | 3.68/2.49 | 3.16/3.76 | 2.57/3.19 | 2.10/2.58 | 1.91/2.41 | 1.69/2.09 | 1.57/1.93 | 1.34/1.60 | 1.33/1.54 |

### c32
| orientation | s=1 | s=2 | s=4 | s=6 | s=8 | s=12 | s=16 | s=24 | s=32 |
|---|---|---|---|---|---|---|---|---|---|
| thin_m | 4.18/4.42 | 1.34/2.18 | 1.48/2.23 | 1.67/2.42 | 1.78/1.91 | 2.17/3.49 | 1.33/2.30 | 1.47/1.56 | 1.31/1.68 |
| thin_n | 3.46/2.10 | 3.04/3.91 | 2.48/3.32 | 2.05/2.82 | 1.89/2.54 | 1.70/2.27 | 1.60/2.01 | 1.37/1.72 | 1.35/1.67 |

Session variance is typically 0-2% at 1T and 1-10% at 4T (range in
`thin-summary.json`). Two outlier cells: f64 thin_n s=32 1T packed had one
session at 654 us vs 401-405 us in the other two (median ratio still 1.33);
f32 thin_n s=1 1T faer had two sessions near 5.8 us vs 3.9 us (ratio range
2.63-3.86). A 4T c64 thin_m s=24 packed cell ranged 18% (ratio 2.01-2.37).

## Controls (median packed/faer, 1T / 4T)

| control | f64 | f32 | c64 | c32 |
|---|---|---|---|---|
| square n=64 (short side 64) | 1.37 / 3.23 | 1.59 / 2.60 | 1.31 / 2.23 | 1.29 / 2.40 |
| square n=128 | 1.21 / 1.58 | 1.21 / 1.86 | 1.19 / 1.46 | 1.19 / 1.40 |
| square n=256 | 1.07 / 1.18 | 1.13 / 1.13 | 1.14 / 1.15 | 1.15 / 1.20 |
| mps_site chi=64 | 1.19 / 2.41 | 1.44 / 2.63 | 1.16 / 1.61 | 1.21 / 1.90 |
| large_m s=16, k=512, long=2048 | 1.47 / 1.89 | 1.98 / 1.98 | 1.50 / 1.99 | 1.39 / 1.49 |
| large_n s=16, k=512, long=2048 | 1.07 / 1.01 | 1.02 / 1.26 | 1.19 / 1.17 | 1.29 / 1.33 |
| large_m s=32, k=512, long=2048 | 1.45 / 2.03 | 1.39 / 1.46 | 1.27 / 1.54 | 1.38 / 1.54 |
| large_n s=32, k=512, long=2048 | **0.94 / 0.98** | 1.06 / 1.22 | 1.12 / 1.14 | 1.19 / 1.23 |

The one sub-1 control is f64 `large_n` s=32 at volume 33.5M, where packed is
2-6% faster; the s=16 large_n f64 control is near parity at 4T (1.01) and
faer wins at 1T (1.07). All non-thin controls have short side >= 64 and are
outside any candidate T.

## Decision (one CPU family, this host)

- **c64: T = 32 supported on this host's data.** It is the only dtype whose
  default routing currently uses a volume bound (`FaerLimit::default` sends
  c64 above `2^17` to packed), so it is the only default change. On this
  sweep every `s <= 32` favors faer in both orientations and at 1T/4T, and
  the c64 large-long controls favor faer too. For the c64 cells that default
  currently sends to packed (`s >= 4` above the bound), expected gain is
  1.24-2.57x at 1T (geomean 1.69) and 1.54-3.51x at 4T (geomean 2.13).
  `s = 1,2` already go to faer under the default limit.
- **f32: T = 32 supported on the sweep and controls** (all ratios >= 1.04;
  s=4 at 4T is near parity, 1.04 with one session at 0.996, so not a gain to
  advertise). Default `FaerLimit` for f32 is unbounded, so it already routes
  faer everywhere: no routing change and no gain today.
- **c32: T = 32 supported** (sweep 1.31-4.42x, controls >= 1.19x). Default
  is unbounded, already faer; no routing change today.
- **f64: a pure short-side T=32 is not regression-free across volumes.**
  The 141/282 sweep favors faer at every s<=32, but the large `thin_n` s=32
  control (k=512, long=2048) favors packed by ~2% at 4T and ~6% at 1T.
  T <= 16 has no tested regression (s=16 large_n is 1.07 at 1T and 1.01 at
  4T). Default is unbounded, already faer; no routing change today. If a
  volume bound is later set for f64 on this host, use T <= 16 or add a
  long-side/volume guard.

**Not a global threshold.** These are one CPU family (Intel Raptor Lake,
AVX2, no AVX-512); the measured margins and the f64 large-long exception
may differ on another family. A second family row run with the same shapes
and method is needed before changing any global default.

## Ordered change list (for the routing step, not done here)

1. When a second family confirms the row, add an internal short-side check
   beside the volume check in `crates/tcontract/src/plan/mod.rs`
   (`Plan::build`, around the `FaerLimit` decision) or a private helper in
   `crates/tcontract/src/plan/config.rs`, keyed per dtype (and later per host
   class). Do **not** add a public `PlanConfig`/`FaerLimit` field.
2. First default candidate: c64 on x86 host class, `T = 32` (route fused
   short side `min(m,n) <= 32` to faer even above the volume bound). Leave
   everything else (forced strategies, non-fusable, all-batch, inner-product,
   other dtypes' unbounded defaults) unchanged. Do not lower f64 below 32
   without a long-side/volume guard; the sweep only shows the large-long
   exception at s=32.
3. Tests in `crates/tcontract/tests/faer_limit.rs`: c64 short side 32 above
   `2^17` routes faer (both orientations), short side 33/64 stays packed,
   forced `PlanConfig::packed()` unchanged, f32/f64/c32 defaults unchanged,
   non-fusable/all-batch unchanged, and the c64 large-long s=32 control stays
   on faer without regression. Update `plan_retained_bytes.rs`'s c64 note if
   its fixture shape is caught by the rule, and record the row in the decision
   log.

## Not measured

- Other CPU families (Intel AVX-512, AMD Zen, aarch64).
- The `output` (accumulating) C mode and `CSpec::Separate`; only the
  `absent` mode of #156 was measured.
- Other `k`/`long` pairs besides the 141/282 sweep and the two large-long
  control pairs; no long-side threshold was fitted.
- `RUSTFLAGS=-C target-cpu=native`; this used the probe's default target CPU
  to match the earlier `faer-limit-sweep` runs.
- Any routing code or automatic threshold (intentionally unchanged).
