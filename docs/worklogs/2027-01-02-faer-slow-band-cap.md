# The slow band of faer's f64 item time is capped (#215)

## Decisions

- **Form.** The packing band costs `min(slow * work, slow_cap_ns) + slow_per_width_ns * (w - 1)`. The
  cap is a feature of faer's row (`Row::slow_cap_ns`), passed to the existing
  `ItemFit::item_time_with_bounds`; `t4a-cost` does not change.
- **Value.** 100 us, the smallest cap of a 25 us grid that passes the gate of #203 on the 2026-11
  sweeps (`fit2`, and `accept3-old` / `accept3` / `accept3m` pooled) at budgets 2, 3, 4, 6, 8, 16 and
  96: no further product above 1.25x width 1, no worse geo-mean. Smaller caps fit the new rows
  better and fail it.
- **Everything else in the row stays,** the gain margin included (0.264; derived with the cap it would
  be 0.236), so products with `0.5 * work <= 100 us` decide exactly as before.
- **Alternatives tried.** A band proportional to the packed operand (`m * k`; 0.5, 1, 2 and 4 ns per element) needs 4 ns to
  pass the gate and then predicts 1.1 to 3.0 times the measured times at `N >= 512`. A joint search over
  `O`, `E`, `Q0`, `Q1` and the cap lowers the mean `|ln(predicted / measured)|` of the 20 new rows from
  0.287 to 0.268 only (1.029 without a cap), and would move small-product decisions.

## Verification conclusions and constraints

- The uncapped model reproduces the predictions published in the issue, so the 2026-12-28 rows and the
  script describe the same row.
- The new rows are 20 cubes and two one-row-block shapes. The gate sweeps are of
  t4a-private-gemm-x86 0.1.28, whose parallel calls are slower than today's (`256^3` at four threads:
  0.295 ms in the issue's first table, 0.115 ms now). The cap is therefore conservative: at `N = 256`
  the predicted parallel times are still 1.8 to 3.4 times the measured ones, and `256^3` and
  `64 x 512 x 512` stay serial at budget 2.
- The new decisions were not timed: no machine of this class is available here.
