# ZQCBench static scope dedup

Phase 4 of the ZQCBench slim work: deduplicate the static corpus's scope
payloads by exact bit pattern and remove the unused `ScopeTable::all_zero`,
without changing any scope bits, tensor order, tensor id or numeric path.

## What changed

- `zqcbench_seed_sync.py` groups the 121 tensors' four generator inputs (as
  exact Rust bit literals) into 97 `S::SpecScope` tables in `SCOPES`,
  numbered by first use, and emits one `scope: N` per tensor. Shared tables
  (17) carry a `// shared: ...` comment (rustfmt puts it on its own line):
  the table is shared, never the stream. `static_corpus.rs` was regenerated
  from `3ef447c…`; its header, `SYSTEMS` and `ROWS` are unchanged. It is
  4625 lines (post-runtime 4909, net -284: the design's -300, +17 for the
  moved comments, -1 for the collapsed simulated blank line).
- `manifest.rs` adds `SpecScope`; `TensorSpec` gains `scope: usize`.
  `construct()` resolves `statics::SCOPES.get(tensor.scope)` (an out-of-range
  index is a corpus problem that skips the tensor) and still builds each
  tensor's `table` and `structure` from the shared bits.
- `scope.rs`: removed the unused `ScopeTable::all_zero()` (18 lines, 282 ->
  264); `ScopeSpec::new` and all numeric paths are untouched.
- Tests: `the_scope_tables_are_deduplicated_by_their_exact_bits` checks 97
  distinct tables, all used, indices valid, and every tensor's
  `scope_spec()`/`structure`; the generator test asserts `x2camf:t2` and
  `x2camf:eom.r2` share a spec but not a stream; the Python tests cover
  exact-bit grouping/keying, the `SCOPES` header and three drift refusals.
- Gate `g20_scope_equiv` (`gate/jobs.sh`, `verify_gate.sh`, `commands.md`):
  per-tensor scope bits equal `63c0999`'s in order, 97 tables for 121
  tensors, and `--check` refuses moved references, changed bits and edited
  member lists.

## Verification

`g20` (121 tensors, 97 scopes, 3/3 drifts refused), `g21`, `g01`, `g02`
(13 sync tests), `g03`, `g04`, `g05`, `g06`, `g07` (173 tests), `g08` (26),
`g09` and `g10` (363 windows / 69 whole / 121 L2 / 39,382 kconserv entries,
all genuinely compared) passed via `verify_gate.sh`. Remaining constraint:
scope indices are positional, so a later corpus insert renumbers later
tensors; `--check` still regenerates and compares the file byte for byte.
