# faer_auto chooses lanes or team by predicted time (#308)

## Decisions

- The faer batch schedule compares the predicted time of the two routes when both are possible:
  - lanes: `ceil(items / lanes) * item_time(1) + one dispatch`;
  - team: `items * (item_time(team_width) + item_sections * dispatch(team_width))`.
- `item_time(w)` is the query's own model: faer's fitted `ItemTime::at(w)` on a host class with a row,
  ideal division `item_ns / w` of the shared `WorkModel` estimate otherwise. Dispatch is the token's
  measured `threadteam` cost for the width; no new bound, constant, tolerance or public API.
- Ties keep the team route. Single-route cases (one item, serial, one lane, or an item that cannot
  use a team) keep their previous route unchanged.
- The `BatchQuery::outer_only_when_item_serial` name is kept for the public API; its documentation now
  describes the predicted-time comparison.

## Verification conclusions and constraints

- Fixed chooser tests cover `c64` 64^3 batches 16 and 64 (lanes) and 12 (team) on the x86_64-avx512
  8-thread row, and batches 16/32/64 on the aarch64-apple 4-thread row (lanes).
- The chosen route's result matches the serial and both forced routes bitwise (`c64` 48^3, batches
  16 and 12, 8-thread team token).
- Count Before You Time for `c64` 64^3 with default settings:

  | class / threads | batch | route |
  | --- | ---: | --- |
  | x86_64-avx512 / 8 | 12 | team (lanes=1, item_threads=8) |
  | x86_64-avx512 / 8 | 16 | lanes (lanes=8, item_threads=1) |
  | x86_64-avx512 / 8 | 32 | lanes (lanes=8, item_threads=1) |
  | x86_64-avx512 / 8 | 64 | lanes (lanes=8, item_threads=1) |
  | aarch64-apple / 4 | 12 | lanes (lanes=4, item_threads=1) |
  | aarch64-apple / 4 | 16 | lanes (lanes=4, item_threads=1) |
  | aarch64-apple / 4 | 32 | lanes (lanes=4, item_threads=1) |
  | aarch64-apple / 4 | 64 | lanes (lanes=4, item_threads=1) |

- Before/after gate rows on evo2 (8 threads) and the Mac (4 threads) are measured by the bench lead at
  the PR head. A short local probe on evo confirmed the selected route matches the predicted one; the
  host was shared by other workers, so those timings are not evidence.
- Known unrelated failure on main: `driver::tile::nt_slab_tests::nt_slab_large_shallow_k_c64_bitwise_matches_packed_1t_and_4t`
  (#299, being fixed in another PR); the tcontract suite passes with that test skipped.
