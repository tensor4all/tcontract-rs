# inner_product

The batched inner product `D[p] = sum_i A[p,i] B[p,i]` (tcontract-rs#186), f64,
against `mul` followed by `reduce_sum` in the same binary:

- `fused`: one `Plan` of the problem, the planner's own route (the binary exits
  with status 1 unless it is `Algorithm::InnerProduct`);
- `mul_reduce`: an all-batch elementwise `Plan` writing the product into a
  compact temporary allocated once outside the timed region, then a unary-sum
  `Plan` (`B` the rank-zero scalar one, as `unary::add` lowers it).

Cases are `pi_<p>x<i>` (column-major, the batch axis contiguous) and
`ip_<p>x<i>` (its transpose) over the cells of tenferro-rs#2293 / #186:
`64x4`, `1024x4`, `1024x64`, `64x1024`, `1024x256`, `1024x1024`,
`4096x4096`, `8x32768`, `8x131072`.

The binary uses only the public `Plan` API, so the same source built on an
older commit times that commit's `fused` route (the "current einsum spelling"
of a before/after comparison).

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release -p tcontract-bench --bin inner_product
benchmarks/scripts/paired.sh target/release/inner_product out/inner 0-7 1 4 8
```

Before a case is timed both variants run once on the measured context and must
agree within `(i + 2) * eps * sum|a b|` per item (`CHECK ... ok`, otherwise exit
status 1). Environment: `BENCH_RUNS` (default 31), `BENCH_WARMUP_MS` (default
1500 ms of untimed calls per arm), `BENCH_WARMUP` (default 3 more calls),
`BENCH_CASE` (exact name), `BENCH_FILTER` (substring). Each CSV row is followed
by a `# spread case variant threads min p25 p75 max` line (ns). Timed boundary:
one execute of each plan; inputs and output pass through `black_box`.

No result is recorded here: the measurements cited by #186 are in its PR.
