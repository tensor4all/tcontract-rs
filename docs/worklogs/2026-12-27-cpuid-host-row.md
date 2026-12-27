# CpuClass::detect without `/proc/cpuinfo`; skip unused fitted rows (#290)

## What changed

- `t4a_cost::CpuClass::detect()` on x86_64 Linux reads the vendor, family and
  model from CPUID leaves 0 and 1 (the Intel SDM extended family/model rule,
  the same decode as `tcontract-kernel`'s host classification) and counts
  logical CPUs from `/sys/devices/system/cpu/online` (sparse ranges included).
  `/proc/cpuinfo` remains the fallback when either source is unavailable or
  invalid; other platforms keep their previous behaviour. The decode is local
  because `t4a-cost` has no dependencies and `tcontract-kernel` is `no_std`.
- The faer fitted row is no longer looked up where the decision cannot read it:
  a forced batch strategy, a one-slot budget, or a token without a team.
  `FaerPlan::decision` and `Plan::batch_budget` both go through
  `faer_time::row_if_used`; a lookup spy in the tests proves neither caller
  calls it in those cases.
- `CpuClass` counts online CPUs, not the affinity set, so the fitted row is the
  same under `taskset -c <subset>`.

## Verification

- Focused tests: `t4a-cost` (parser, known-host CPUID decode, detect vs
  `/proc/cpuinfo`); `tcontract` faer-time tests (lookup spies, restricted
  affinity child).
- First-call `CpuClass::detect()` on minisforum (`i9-13900HX`, 24 CPUs, release
  build, 30 fresh processes pinned with `taskset -c 0`): before median
  0.440 ms (min 0.430, max 0.473); after median 0.016 ms (min 0.015,
  max 0.024).
- Local gates: fmt, clippy `-D warnings`, workspace tests (with the pinned
  `ZQCBENCH_CALL_REALIZATIONS` fixture), `tcontract` release tests, deny bans,
  no-public-rayon, aarch64-apple-darwin check, MSRV 1.89 build.
