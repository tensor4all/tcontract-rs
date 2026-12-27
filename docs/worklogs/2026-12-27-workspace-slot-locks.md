# Workspace per-slot locks and one-participant slot storage (#291)

Issue: `tensor4all/tcontract-rs#291`. Base `0327aacf`.

## Cause

`ArenaProvider` kept every worker slot and the shared team-set free list under
one provider-wide `Mutex<State>`. A warm one-participant packed call acquired it
five times (`take_team` twice, `TeamLease::drop`, `checkout`/`give_back`), so
independent one-thread calls on one shared provider serialized on the lock.

## Change

- Each worker slot is its own `SlotCell` with its own `Mutex<SlotState>`; the
  provider-wide state is only the slot registry (`stats`/`trim` visit every
  live slot) and the shared team-set pool. A thread finds its slot through a
  non-owning thread-local cache of `Weak` handles keyed by the provider's
  never-reused key (storage stays provider-owned and is dropped with it;
  expired entries are pruned on every lookup). The cache entry stores its
  `Weak` handle to the provider registry when the slot is created, so the warm
  lookup never touches the shared registry `Arc` refcount (the earlier head
  called `Arc::downgrade(&self.slots)` on every lookup, which contended across
  8 threads). The cache removes the thread's
  slot from the registry when the thread exits, so departed threads do not
  accumulate storage; a slot with a checked-out part (for example a lease
  moved to another thread) is marked orphaned and removed when that part
  returns. During thread teardown, after the cache has been destroyed, a lookup
  uses `try_with` and falls back to an unregistered call-local slot instead of
  panicking. No `unsafe` was added.
- A checked-out part (`worker` or one-participant `single` set) is removed from
  the slot (`None`), so a re-entrant call on the same thread gets fresh
  buffers; the slot lock is never held across a callback or preparation. A
  one-participant preparation unwind drops the set and restores an empty slot
  set, keeping the accounting at zero.
- `take_team(req, 1, 1)` takes the calling thread's slot's `single` `TeamSet`
  (packed `B` panel + block-scatter vector + no barriers); a re-entrant
  one-participant lease falls back to the shared free list as before. Multi-
  participant calls and `take_team_domains` keep the shared team-set pool.
- Retained capacity is derived per slot (stored idle parts, or the billed
  capacity while checked out) and summed with the shared pool in `stats()`;
  `retained_panel_bytes()` now sums shared and per-slot panels. `trim()` trims
  idle parts of every slot and the idle shared sets, skipping live leases.
- `Workspace::prepare_for` warms one shared team set's panel and scatter for a
  parallel budget in addition to the worker slots; `Workspace::reserve` grows
  that shared team set too when the workspace was prepared for a parallel
  executor, so a later `prepare_for` at the same budget remains a no-op and a
  team execute does not allocate on its hot path. `Workspace::with_req` warms
  the calling thread's slot (including its one-participant panel/scatter). The
  rustdoc notes that a one-participant execute from another thread warms that
  thread's slot on its first call.
- The `retained_panel_bytes`/`worker_slots` docs, the module doc, the driver's
  old `p == 1` ponytail note, `docs/architecture.md`, `docs/decision-log.md`
  and the earlier workspace design/worklog records were updated.

## Fix round (review at `32e6f072`)

The GPT review at `32e6f072` asked for four fixes, all in this head:

- Departed-thread slots are released at thread exit (the TLS cache's `Drop`
  removes the slot from the registry, with the orphaned-checkout path for a
  lease moved to another thread), covering mixed serial and shared-team use.
  Tests: `workspace::departed_threads_release_their_slots_for_serial_and_team_use`
  and `concurrent_serial_workspace::departed_threads_do_not_accumulate_retained_storage`
  (the same serial product on successive OS threads, joining each before the
  next).
- The TLS lookup uses `try_with`; a destructor running after the cache is
  destroyed gets a call-local slot. Regression test:
  `concurrent_serial_workspace::execute_in_a_tls_destructor_after_the_slot_cache_is_destroyed`.
  Its TLS entry is a `RunOnDrop` wrapper whose `Drop` invokes the stored
  closure; the closure sets an `AtomicBool` after the call succeeds, and the
  test asserts the flag after joining the thread, so a silently dropped
  callback fails the test.
- `Workspace::reserve` warms the shared team panel and scatter again when the
  workspace is prepared for a parallel executor, restoring the old team
  warmup. Test:
  `workspace::reserve_after_prepare_for_warms_the_shared_team_set`.
- The 1T check is deterministic: the wall-clock comparison of two identical 1T
  configurations was removed, and the lock-count unit test
  (`workspace::thread_entries::warm_serial_calls_take_no_shared_lock`) is the
  1T gate. The 8T latency gate compares paired baseline (one provider per
  thread) and candidate (one shared provider) runs, alternating their order
  and gating on the median within-pair ratio. The evo2 acceptance run at this
  head is arranged by the lead and is recorded when it lands. Local checks for
  this head: `cargo fmt --all -- --check`, `cargo clippy --workspace
  --all-targets -- -D warnings`, `cargo test -p tcontract-exec -p tcontract`,
  and `cargo test -p tcontract --release --test concurrent_serial_workspace`.

## Fix round (warm lookup shared refcount at `8bd7fc60`)

The `8bd7fc60` warm slot lookup called `Arc::downgrade(&self.slots)` on every
call, incrementing and decrementing the same shared registry `Arc` refcount
across all threads (the per-thread slot `Arc` itself is not shared between
threads). The cache entry now stores its registry `Weak` once, when the slot is
created, so the warm path creates no handle to the shared registry and touches
no shared refcount. Departed-thread release and orphan reclamation are
unchanged (they use the stored handle on the cold path). Tests:
`workspace::thread_entries::warm_lookup_does_not_touch_the_shared_registry_refcount`
and the shared-refcount assertion added to
`workspace::thread_entries::warm_serial_calls_take_no_shared_lock`.

## Measurements

Machine: minisforum-w4, Intel i9-13900HX, 24 threads, one L3 domain (CPUs
0-23), Ubuntu 24.04, rustc 1.100.0, `--release`, governor `powersave`,
`no_turbo=1`, unpinned, host load average about 15 from other worker slots.
Program: the reproduction in issue #291 unchanged (`32 x 32 x 32` f64,
20 000 warm repetitions per thread, slowest thread, us per product). Three
alternating runs of the base and candidate binaries; table reports the median
and is **indicative**, not a quiet-host benchmark (the shared host was busy and
the measurement was not pinned).

| threads | before one arena | before per-thread arena | after one arena | after per-thread arena |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.69 | 5.73 | 5.73 | 5.76 |
| 2 | 6.91 | 5.76 | 5.76 | 6.41 |
| 4 | 8.63 | 6.52 | 6.43 | 6.29 |
| 8 | 20.82 | 8.52 | 8.45 | 8.55 |
| 12 | 37.09 | 9.34 | 9.30 | 8.73 |

At 8 threads the shared arena is within 1 % of one arena per thread; one
thread moved 0.7 % (noise). The 2-thread private arm is visibly noisy on the
busy host.

Counting with the same program and a temporary counting copy of `lock_shared`
(reverted afterwards): the timed warm loop of every thread count (1/2/4/8/12)
recorded **0** provider-wide lock acquisitions on both the shared and
per-thread-provider arms. The permanent unit test
`workspace::thread_entries::warm_serial_calls_take_no_shared_lock` asserts the
same on four threads sharing one provider.

## Verification

`cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D
warnings`; `cargo test --workspace` (only the `tcontract-bench` ZQCBench tests
that require `ZQCBENCH_CALL_REALIZATIONS` failed, as expected without the
external corpus); `cargo test -p tcontract --release`; `cargo deny check bans`;
`scripts/check-no-public-rayon.sh`; `cargo +1.89.0 build --workspace
--all-targets`. The aarch64-apple-darwin check could not run locally because
the installed toolchain lacks its `core`/`std` target files.

## Remaining constraints

- A one-participant set and a shared team set do not exchange storage: a live
  provider that serves both serial and multi-participant shapes retains both
  capacities until `trim()`.
- `retained_panel_bytes()` follows the live workers that have taken part in
  one-participant calls, in addition to the shared team panels; a departed
  thread's slot is released at thread exit.
- `trim()` keeps the entries of live threads' slots (with their buffers freed)
  and releases the idle shared sets; a departed thread's entry is removed at
  thread exit.
- `prepare_for` and `reserve` warm the executor's worker slots and one shared
  team set, not another calling thread's one-participant slot.
