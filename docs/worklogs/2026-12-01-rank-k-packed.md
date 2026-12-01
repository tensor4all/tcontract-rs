# Rank-k update, step 2: the packed family (#175)

Design is recorded in `docs/decision-log.md` (2026-12-01). Measurement:
`CARGO_BUILD_JOBS=4 taskset -c 4 cargo test -p tcontract --release --lib rank_k::tests::timing -- --ignored --nocapture`,
serial, no `-C target-cpu=native`, AMD Ryzen AI 9 HX 470, CPU 4 (idle,
L3-domain pick by `benchmarks/scripts/idle_cpus.py`), median of >= 7 runs.
The reference kernel is an unblocked scalar loop, so "ref/packed" overstates the
benefit of tiling; the fair multiply-add comparison is the packed driver on the
full product ("general(packed)"). Inputs are `seeded` random; beta = 0.

Results and the shapes' bit-identity are in the PR body. #2673 names no
sizes; n = 512, k = 32 (the requested SDP shape) and n = 256, k = 256 (a square
Gram) were used. Small updates (n <= 64) are slower on the packed rank-k path
than on the packed general product's setup-free faer/packed route, but still
faster than the reference kernel down to n = 24.
