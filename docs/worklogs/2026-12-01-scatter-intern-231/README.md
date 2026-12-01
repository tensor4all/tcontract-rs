# Interning the derived scatter maps (#231): measurement, recommendation to close

Status: measurement only, no cache implemented. Recommendation: **close #231 as not worth it.**

## What was measured

The 463-step n30m14 circuit (`sampled-einsum` `examples/circuit_amplitudes.rs`, c64, 16 threads, 1 run) on
tenferro-rs `61e0a1083` with tcontract-rs `41dcd12` (#222, the carry-delta `ScatterMap`), the same
pairing as the #2742 `p222` rows. A probe in `Plan::plan_packed` prints the `Debug` of `a_m`, `c_m`, `d_m` (and a
hash of the other nine maps) when a packed plan is built and prints a line when it is dropped
(`harness/probe.patch`). Live distinct counts are replayed from those events (`harness/analyze.py`).
"Same table" is `ScatterMap` equality, i.e. equal `(extents, strides)` with extent-1 axes dropped.
Raw data: `raw/probe_*.txt`, `raw/run_*.out`.

| cache cap | live packed plans, peak | distinct `a_m` / `c_m` / `d_m` at peak | all three equal-together |
|---|---|---|---|
| 1024 (default; nothing evicted) | 93 | **66 / 62 / 62** | 66 |
| 32 | 30 | 26 / 25 / 25 | 26 |
| 8 | 9 | 9 / 9 / 9 | 9 |

Sequence-wide over all 97 packed plans built: 67 / 63 / 63. Run 1 under the default cap: 78.9 s, 108 misses,
102 entries, `retained_gib 0.0017`, RSS 25.2 GB (same as `p222`).

## Findings

1. **The peak-live count is not small, but the sequence-wide count is nearly the same.** With the default
   cap nothing is evicted, so the live set only grows and peak-live (66/62/62) is within 1-5 of sequence-wide
   (67/63/63). Interning would shrink 93 live plans' tables by 1.4x, not 5.7-13x.
2. **The issue's 72/31/31 of 412 did not reproduce here.** This run builds 97 packed plans, not 412 (the plan
   cache already shares 337 of 445 lookups), and `c_m`/`d_m` are 62-63 distinct, not 31. I cannot tell
   which harness or layout produced 412; the numbers here are from the harness above and the raw data is
   committed.
3. **What a "table" is now.** After #222 a `ScatterMap` is `24 B + 32 B x axes` (extent, stride, delta, radix per
   axis), never one entry per element. Max axes in any a/c/d map on this sequence: 7. At the step with the
   most held, the 93 plans hold 30,792 B in `a_m + c_m + d_m`; interned that is 15,280 B. **Saving: 15.5 KB**
   against a 24.07 GiB high-water (6e-7). At cap 32 it is 4.9 KB, at cap 8 1.6 KB. The "2^27 entries" in the
   task text is the pre-#222 table; it no longer exists.
4. **The key** would be `(extents, strides)` per role (equivalently the `ScatterMap` itself, which already
   drops extent-1 axes so that equal maps compare equal). Block size is not part of a `ScatterMap`; it is
   derived from it, so the pair is sufficient for the map. `mr`/`nr` belong to the plan, not the table.
5. **Hashing cost** (`harness/keycost.rs`, release, one core, std SipHash, ns per call):

   | rank | `ScatterMap::new` | hash of key | lookup incl. building the key |
   |---|---|---|---|
   | 1 | 33 | 16 | 49 |
   | 3 | 24 | 26 | 59 |
   | 7 | 37 | 47 | 78 |
   | 30 | 113 | 169 | 213 |

   Hashing is O(rank), not O(elements): deriving the map is itself O(rank), so **the lookup costs as much as or
   more than the derivation it would save at every rank**. A hit saves no time.

## Projected saving and crossover

- Time: 97 packed plans x 3 maps x ~40 ns is about 12 us of derivation in a 79 s run. Interning cannot win it
  back and loses it as soon as the lookup is dearer than `ScatterMap::new`, which it is at every measured rank.
  There is no crossover on time: it does not pay at any distinct count.
- Memory: a duplicate saves one map (about 100-330 B here) minus a pointer/`Arc` and the shared table's own
  entry. It pays only while `live / distinct` is above roughly 1.1; at the measured 1.4x it saves 15.5 KB. At
  any count reachable by the byte bound it cannot matter: #2742's bound is on `retained_bytes`, which
  is 0.0017 GiB for 102 plans, 1.8 MB in total including everything but the tables.
- #2742's bound and #2744's counting would have to count a shared map once and charge it to the first owner, or
  `retained_bytes` would under- or over-report. That complexity buys the 15.5 KB above.

## Recommendation

Close #231. The saving is 15.5 KB of a 25 GB run and the lookup is not cheaper than the derivation. Revisit only if
a workload keeps thousands of live plans with rank-30 decompositions, which the byte bound would evict first.

## Reproducing

`harness/Cargo.toml.diff` points `sampled-einsum` at local tenferro-rs `61e0a1083` and `[patch.crates-io]` at a
tcontract-rs `41dcd12` worktree with `harness/probe.patch`; build `--release --example circuit_amplitudes`, run
`T2742_CAPACITY=<n> circuit_amplitudes data/n30m14 16 c64 1 2> err`, then
`python3 harness/analyze.py err` and `python3 harness/bytes.py err`. The run needs about 25 GB RSS.
`cargo run --release -p tcontract-kernel --example keycost` (copy `harness/keycost.rs` to
`crates/tcontract-kernel/examples/`) gives the hashing table.
The `evictions` field printed by the harness stays 0 even when the Drop probe sees plans leave the cache; the
live counts above come from the Drop events, not from that field.
