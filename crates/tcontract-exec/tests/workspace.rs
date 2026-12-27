//! Workspace ownership: no allocation for a zero requirement, page-aligned
//! reuse, fresh buffers on re-entry, exclusive team sets, and per-worker
//! first touch.
use tcontract_exec::*;

#[test]
fn zero_requirement_never_allocates() {
    let arena = ArenaProvider::traced();
    let _ = arena.trace_take();
    arena.with_worker(&WorkspaceReq::default(), &mut |_, _, _| {});
    let _lease = arena.take_team(&WorkspaceReq::default(), 1, 1);
    assert!(arena.trace_take().is_empty());
}

#[test]
fn page_aligned_and_reused() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        a_bytes: 1000,
        tile_bytes: 64,
        ..Default::default()
    };
    let (mut p1, mut t1) = (0usize, 0usize);
    arena.with_worker(&req, &mut |a, t, _| {
        p1 = a as usize;
        t1 = t as usize;
    });
    let (mut p2, mut t2) = (0usize, 0usize);
    arena.with_worker(&req, &mut |a, t, _| {
        p2 = a as usize;
        t2 = t as usize;
    });
    assert_eq!(p1 % 4096, 0);
    assert_eq!(t1 % 4096, 0);
    assert_eq!(p1, p2, "the second call must reuse the A block");
    assert_eq!(t1, t2, "and the tile");
}

#[test]
fn reentrant_execute_uses_fresh_buffers() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        a_bytes: 64,
        ..Default::default()
    };
    arena.with_worker(&req, &mut |outer, _, _| {
        let mut inner = outer;
        arena.with_worker(&req, &mut |a, _, _| inner = a);
        assert_ne!(outer, inner);
    });
    // The outer slot is usable again afterwards.
    let (mut first, mut second) = (0usize, 0usize);
    arena.with_worker(&req, &mut |a, _, _| first = a as usize);
    arena.with_worker(&req, &mut |a, _, _| second = a as usize);
    assert_eq!(first, second);
}

#[test]
fn concurrent_team_sets_never_share_buffers() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        b_bytes: 4096,
        barriers: 2,
        ..Default::default()
    };
    // The driver sizes the panel it needs, because only it knows the element
    // type; the lease provides the storage and the barriers.
    let mut a = arena.take_team(&req, 2, 2);
    let a_ptr = a.panel(req.b_bytes);
    let mut b = arena.take_team(&req, 2, 2);
    let b_ptr = b.panel(req.b_bytes);
    assert_ne!(a_ptr, b_ptr);
    assert_eq!(a.barriers().len(), 2);
    assert_eq!(b.barriers().len(), 2);
    drop(a);
    // The returned set is what the next lease reuses, not a fresh allocation.
    let mut c = arena.take_team(&req, 2, 2);
    assert_eq!(c.panel(req.b_bytes), a_ptr);
    assert_eq!(c.barriers().len(), 2);
}

#[test]
fn trimmed_storage_is_released_and_live_storage_is_not() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        a_bytes: 1 << 16,
        b_bytes: 1 << 16,
        ..Default::default()
    };
    arena.with_worker(&req, &mut |_, _, _| {});
    let mut lease = arena.take_team(&req, 1, 1);
    lease.panel(req.b_bytes);
    let before = arena.retained_bytes();
    assert!(before >= 2 * (1 << 16), "retained {before}");
    arena.trim();
    // The worker slot was idle, so its storage is gone; the leased team set is
    // live and must survive.
    let after = arena.retained_bytes();
    assert!(after < before, "before {before}, after {after}");
    assert!(after >= 1 << 16, "the live lease was released");
    drop(lease);
    arena.trim();
    assert_eq!(arena.retained_bytes(), 0);
}

/// Worker buffers are allocated by the thread that writes them, which is the
/// property that makes their first touch node-local.
#[test]
fn worker_buffers_are_allocated_on_the_worker() {
    let arena = ArenaProvider::traced();
    let _ = arena.trace_take();
    let req = WorkspaceReq {
        a_bytes: 1 << 16,
        tile_bytes: 4096,
        ..Default::default()
    };
    let tid = std::thread::scope(|s| {
        s.spawn(|| {
            arena.with_worker(&req, &mut |_, _, _| {});
            std::thread::current().id()
        })
        .join()
        .unwrap()
    });
    let recorded = arena.trace_take();
    assert!(!recorded.is_empty(), "the worker's buffers were not grown");
    assert!(
        recorded.iter().all(|(t, _)| *t == tid),
        "storage was first touched off the worker: {recorded:?}"
    );
}

/// Two owners used from one caller never share a worker slot, even though the
/// thread-local handle is per thread.
#[test]
fn two_owners_do_not_share_a_worker_slot() {
    let a = ArenaProvider::default();
    let b = ArenaProvider::default();
    let req = WorkspaceReq {
        a_bytes: 4096,
        ..Default::default()
    };
    let (mut pa, mut pb) = (0usize, 0usize);
    a.with_worker(&req, &mut |p, _, _| pa = p as usize);
    b.with_worker(&req, &mut |p, _, _| pb = p as usize);
    assert_ne!(pa, pb);
}

/// A callback that unwinds must not leave its worker slot marked as borrowed:
/// the next call on the thread reuses (and grows) the slot, and `trim` can
/// release it, instead of every later call taking the fresh-buffer path.
#[test]
fn a_panicking_callback_releases_the_worker_slot() {
    let arena = ArenaProvider::default();
    let small = WorkspaceReq {
        a_bytes: 4096,
        ..WorkspaceReq::default()
    };
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        arena.with_worker(&small, &mut |_, _, _| panic!("kernel panicked"));
    }));
    assert!(unwound.is_err());
    let big = WorkspaceReq {
        a_bytes: 1 << 16,
        ..WorkspaceReq::default()
    };
    arena.with_worker(&big, &mut |_, _, _| {});
    assert!(
        arena.retained_bytes() >= 1 << 16,
        "the slot stayed borrowed after the panic: {} bytes retained",
        arena.retained_bytes()
    );
    arena.trim();
    assert_eq!(arena.retained_bytes(), 0);
}

/// A caller that wants a serial steady state keeps its own provider: the first
/// call allocates, the next reuses, `stats` reports both directions and `trim`
/// releases only the idle half.
#[test]
fn a_caller_owned_provider_reuses_and_accounts() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        a_bytes: 1 << 16,
        tile_bytes: 4096,
        b_bytes: 1 << 16,
        team_scatter: 8,
        ..Default::default()
    };
    let warm = |arena: &ArenaProvider| {
        arena.with_worker(&req, &mut |_, _, _| {});
        let mut lease = arena.take_team(&req, 1, 1);
        lease.panel(req.b_bytes);
    };
    let cold = arena.stats();
    assert_eq!(
        cold,
        WorkspaceStats::default(),
        "an idle owner holds nothing"
    );
    warm(&arena);
    let hot = arena.stats();
    assert!(hot.retained_bytes >= 2 * (1 << 16), "{hot:?}");
    assert_eq!(hot.leased_bytes, 0, "nothing is leased between calls");
    // A second identical call reuses: the owner does not grow.
    warm(&arena);
    assert_eq!(arena.stats().retained_bytes, hot.retained_bytes);
    arena.trim();
    assert_eq!(
        arena.stats(),
        WorkspaceStats::default(),
        "trim kept idle storage"
    );
    // Still usable, and it grows again rather than holding the trimmed bytes.
    warm(&arena);
    assert!(arena.stats().retained_bytes > 0);
}

/// A live lease is accounted separately from the idle storage, and `trim` on
/// another thread never releases it.
#[test]
fn a_live_lease_is_accounted_and_survives_a_trim() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        b_bytes: 1 << 16,
        barriers: 1,
        ..Default::default()
    };
    let mut lease = arena.take_team(&req, 2, 2);
    lease.panel(req.b_bytes);
    let live = arena.stats();
    assert!(live.leased_bytes >= 1 << 16, "{live:?}");
    assert!(live.leased_bytes <= live.retained_bytes, "{live:?}");
    arena.trim();
    assert!(
        arena.stats().leased_bytes >= 1 << 16,
        "trim released a live lease"
    );
    assert_eq!(arena.retained_panel_bytes(), 1 << 16);
    drop(lease);
    assert_eq!(arena.stats().leased_bytes, 0);
}

/// `stats` and `trim` run against a worker that is checking storage in and out.
/// Before the checkout/return rule, the snapshot and `trim` read and freed
/// buffers another thread was writing.
#[test]
fn stats_and_trim_race_neither_side_against_a_running_worker() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        a_bytes: 1 << 15,
        tile_bytes: 4096,
        b_bytes: 1 << 15,
        team_scatter: 16,
        barriers: 1,
        ..Default::default()
    };
    std::thread::scope(|s| {
        s.spawn(|| {
            for _ in 0..2000 {
                arena.with_worker(&req, &mut |_, _, _| {});
                let mut lease = arena.take_team(&req, 2, 2);
                lease.panel(req.b_bytes);
                lease.scatter_mut().push(1);
            }
        });
        s.spawn(|| {
            for _ in 0..2000 {
                let st = arena.stats();
                assert!(
                    st.leased_bytes <= st.retained_bytes,
                    "leased exceeds retained: {st:?}"
                );
                arena.trim();
            }
        });
    });
    arena.trim();
    assert_eq!(arena.stats(), WorkspaceStats::default());
}

/// A panic while a popped team set is being prepared must not leave its
/// capacity counted: the set is dropped with its pages, so the owner has to
/// stop counting them.
#[test]
fn a_panicking_team_prepare_counts_nothing() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        team_scatter: 64,
        barriers: 1,
        ..Default::default()
    };
    let lease = arena.take_team(&req, 2, 2);
    drop(lease);
    let warm = arena.stats().retained_bytes;
    let warm_panel = arena.retained_panel_bytes();
    assert!(warm > 0 || warm_panel > 0);

    // `Vec::reserve(usize::MAX)` overflows and panics inside `prepare`, after the
    // idle set has been popped.
    let impossible = WorkspaceReq {
        team_scatter: usize::MAX,
        barriers: 1,
        ..Default::default()
    };
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = arena.take_team(&impossible, 2, 2);
    }));
    assert!(unwound.is_err(), "the oversized request must panic");
    assert_eq!(arena.stats().retained_bytes, 0, "{:?}", arena.stats());
    assert_eq!(arena.retained_panel_bytes(), 0, "panel capacity survived");
    assert_eq!(arena.stats().leased_bytes, 0);
}

/// Re-preparing a set for a different geometry rebuilds the barrier vector, and
/// the accounting follows it down as well as up.
#[test]
fn a_geometry_change_settles_the_barrier_capacity() {
    let arena = ArenaProvider::default();
    let two = WorkspaceReq {
        barriers: 2,
        ..Default::default()
    };
    let one = WorkspaceReq {
        barriers: 1,
        ..Default::default()
    };
    let lease = arena.take_team(&two, 2, 2);
    drop(lease);
    let with_two = arena.stats().retained_bytes;
    assert!(with_two >= 2 * core::mem::size_of::<std::sync::Barrier>());
    // A different `pn` forces `prepare` to rebuild the barrier vector.
    let lease = arena.take_team(&one, 2, 3);
    drop(lease);
    let with_one = arena.stats().retained_bytes;
    assert!(with_one < with_two, "{with_one} is not below {with_two}");
}

/// A grid-shaped lease on a set that a domain-shaped lease used last carries no
/// domain table: every domain accessor answers as on a fresh grid lease.
#[test]
fn a_grid_lease_after_a_domain_lease_has_no_domain_table() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        barriers: 1,
        ..Default::default()
    };
    let place = |rank| threadteam::ParticipantPlace {
        node: threadteam::NodeKey::UNKNOWN,
        domain: threadteam::DomainKey::UNKNOWN,
        domain_rank: rank,
        domain_width: 2,
        perf_class: threadteam::PerfClass::UNKNOWN,
    };
    let lease = arena.take_team_domains(
        &req,
        &[place(0), place(1)],
        &[threadteam::DomainKey::UNKNOWN],
    );
    assert_eq!(lease.domain_ordinals(), &[0, 0]);
    assert_eq!(lease.domain_widths(), &[2]);
    assert_eq!(lease.domain_of(1), Some(0));
    assert_eq!(lease.barriers().len(), 1);
    drop(lease);

    let lease = arena.take_team(&req, 2, 2);
    assert_eq!(lease.domain_ordinals(), &[] as &[usize]);
    assert_eq!(lease.domain_widths(), &[] as &[usize]);
    assert_eq!(lease.domain_of(0), None);
    assert_eq!(lease.barriers().len(), 1);
}

/// Nothing is billed through `panel()` alone: a zero-byte request on a set that
/// already holds a panel still reports it, and `trim` releases it.
#[test]
fn a_zero_request_keeps_a_warmed_panel_counted() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        b_bytes: 1 << 16,
        ..Default::default()
    };
    let mut lease = arena.take_team(&req, 1, 1);
    lease.panel(req.b_bytes);
    drop(lease);
    assert_eq!(arena.retained_panel_bytes(), 1 << 16);
    let lease = arena.take_team(&WorkspaceReq::default(), 1, 1);
    assert!(arena.stats().leased_bytes >= 1 << 16, "{:?}", arena.stats());
    drop(lease);
    assert_eq!(arena.retained_panel_bytes(), 1 << 16);
    arena.trim();
    assert_eq!(arena.retained_panel_bytes(), 0);
    assert_eq!(arena.stats(), WorkspaceStats::default());
}

/// Reserving a B panel after a large A block must not be swallowed by the byte
/// total: the bound is component-wise.
#[test]
fn reserve_keeps_component_wise_maxima() {
    let mut ws = Workspace::with_req(&WorkspaceReq {
        a_bytes: 128,
        ..Default::default()
    });
    assert_eq!(ws.req().a_bytes, 128);
    assert_eq!(ws.req().b_bytes, 0);
    ws.reserve(&WorkspaceReq {
        b_bytes: 64,
        ..Default::default()
    });
    assert_eq!(ws.req().a_bytes, 128, "the A block must be kept");
    assert_eq!(ws.req().b_bytes, 64, "the B panel must be added");
    // A same-total request does not shrink or replace a component.
    ws.reserve(&WorkspaceReq {
        a_bytes: 32,
        b_bytes: 16,
        ..Default::default()
    });
    assert_eq!(ws.req().a_bytes, 128);
    assert_eq!(ws.req().b_bytes, 64);
}

/// `prepare_for` warms one worker slot per worker the executor may use.
#[test]
fn prepare_for_warms_every_worker_slot() {
    let sp = threadteam::Pool::builder().threads(2).build().unwrap();
    let pool = Pool::borrow(&sp);
    let mut exec = Exec::new(&pool, 2).unwrap();
    let req = WorkspaceReq {
        a_bytes: 4096,
        ..Default::default()
    };
    let mut ws = Workspace::with_req(&req);
    assert_eq!(ws.slots(), 1);
    ws.prepare_for(&mut exec);
    assert_eq!(ws.slots(), 2, "both workers must be warmed");
    assert!(
        ws.retained_bytes() >= 2 * req.a_bytes,
        "two slots are retained: {}",
        ws.retained_bytes()
    );
    let before = ws.retained_bytes();
    ws.prepare_for(&mut exec);
    assert_eq!(ws.retained_bytes(), before, "a second prepare is a no-op");
}

/// `reserve` after a parallel `prepare_for` grows the shared team set too, so
/// the second `prepare_for` at the same budget is a no-op and a team execute
/// within the new bound does not allocate on its hot path.
#[test]
fn reserve_after_prepare_for_warms_the_shared_team_set() {
    let sp = threadteam::Pool::builder().threads(2).build().unwrap();
    let pool = Pool::borrow(&sp);
    let mut exec = Exec::new(&pool, 2).unwrap();
    let small = WorkspaceReq {
        a_bytes: 4096,
        b_bytes: 4096,
        team_scatter: 8,
        ..Default::default()
    };
    let big = WorkspaceReq {
        b_bytes: 1 << 16,
        team_scatter: 64,
        ..Default::default()
    };
    let mut ws = Workspace::with_req(&small);
    ws.prepare_for(&mut exec);
    ws.reserve(&big);
    ws.prepare_for(&mut exec);
    let before = ws.retained_bytes();
    let provider = ws.as_provider();
    let mut lease = provider.take_team(&big, 2, 2);
    lease.panel(big.b_bytes);
    lease.scatter_mut().reserve(big.team_scatter);
    drop(lease);
    assert_eq!(
        ws.retained_bytes(),
        before,
        "a team lease after reserve grew the warmed shared set"
    );
}

/// Concurrent one-participant calls on one provider each keep their own slot's
/// buffers, B panel and block scatter, and a nested one-participant lease on the
/// same thread gets fresh buffers from the shared free list.
#[test]
fn concurrent_single_participant_sets_never_share_buffers() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        a_bytes: 4096,
        b_bytes: 4096,
        team_scatter: 8,
        ..Default::default()
    };
    let threads = 4;
    let gate = std::sync::Barrier::new(threads);
    let results = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut a_ptr = 0usize;
                    arena.with_worker(&req, &mut |a, _, _| a_ptr = a as usize);
                    let mut lease = arena.take_team(&req, 1, 1);
                    let b_ptr = lease.panel(req.b_bytes) as usize;
                    lease.scatter_mut().push(1);
                    gate.wait();
                    (a_ptr, b_ptr, lease.scatter().len())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    for (i, (a, b, len)) in results.iter().enumerate() {
        assert_eq!(*len, 1);
        for (a2, b2, _) in results.iter().skip(i + 1) {
            assert_ne!(a, a2, "two threads shared a worker A block");
            assert_ne!(b, b2, "two threads shared a one-participant B panel");
        }
    }
}

#[test]
fn nested_single_participant_lease_gets_fresh_buffers() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        b_bytes: 4096,
        team_scatter: 4,
        ..Default::default()
    };
    let mut outer = arena.take_team(&req, 1, 1);
    let outer_panel = outer.panel(req.b_bytes) as usize;
    outer.scatter_mut().push(1);
    let inner_panel = {
        let mut inner = arena.take_team(&req, 1, 1);
        let panel = inner.panel(req.b_bytes) as usize;
        inner.scatter_mut().push(2);
        assert_eq!(inner.scatter().len(), 1, "inner reused outer's scatter");
        panel
    };
    assert_ne!(outer_panel, inner_panel, "inner reused outer's B panel");
    assert_eq!(outer.scatter(), &[1], "inner touched outer's scatter");
    drop(outer);
    // The outer set returned to this thread's slot and is reused next.
    let mut again = arena.take_team(&req, 1, 1);
    assert_eq!(again.panel(req.b_bytes) as usize, outer_panel);
    assert_eq!(again.scatter().len(), 0);
}

#[test]
fn a_panicking_single_prepare_counts_nothing_and_recovers() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        b_bytes: 4096,
        team_scatter: 8,
        ..Default::default()
    };
    {
        let mut lease = arena.take_team(&req, 1, 1);
        lease.panel(req.b_bytes);
    }
    assert!(arena.retained_bytes() >= 4096);

    let impossible = WorkspaceReq {
        team_scatter: usize::MAX,
        ..Default::default()
    };
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = arena.take_team(&impossible, 1, 1);
    }));
    assert!(unwound.is_err(), "the oversized request must panic");
    assert_eq!(
        arena.stats(),
        WorkspaceStats::default(),
        "{:?}",
        arena.stats()
    );
    assert_eq!(arena.retained_panel_bytes(), 0, "panel capacity survived");

    // The slot recovers its reusable set and grows again.
    let mut lease = arena.take_team(&req, 1, 1);
    let panel = lease.panel(req.b_bytes);
    assert!(!panel.is_null());
    drop(lease);
    assert!(arena.retained_bytes() >= 4096);
}

#[test]
fn a_panic_inside_a_callback_returns_the_worker_slot_with_a_live_single_lease() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        a_bytes: 4096,
        b_bytes: 4096,
        ..Default::default()
    };
    let mut lease = arena.take_team(&req, 1, 1);
    lease.panel(req.b_bytes);
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        arena.with_worker(&req, &mut |_, _, _| panic!("kernel panicked"));
    }));
    assert!(unwound.is_err());
    let live = arena.stats();
    assert!(live.leased_bytes >= 4096, "{live:?}");
    assert!(live.leased_bytes <= live.retained_bytes, "{live:?}");
    assert!(live.retained_bytes >= 8192, "worker slot lost: {live:?}");
    arena.trim();
    let trimmed = arena.stats();
    assert!(
        trimmed.leased_bytes >= 4096,
        "trim released the live lease: {trimmed:?}"
    );
    assert!(
        trimmed.leased_bytes <= trimmed.retained_bytes,
        "{trimmed:?}"
    );
    drop(lease);
    assert_eq!(arena.stats().leased_bytes, 0);
    arena.trim();
    assert_eq!(arena.stats(), WorkspaceStats::default());
}

#[test]
fn trim_during_a_single_participant_call_keeps_live_storage() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        a_bytes: 1 << 16,
        b_bytes: 1 << 16,
        team_scatter: 8,
        ..Default::default()
    };
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|s| {
        let (arena, req) = (&arena, &req);
        let worker = s.spawn(move || {
            // Warm this thread's worker slot so the live call is billed at its
            // capacity while the callback waits.
            arena.with_worker(req, &mut |_, _, _| {});
            let mut lease = arena.take_team(req, 1, 1);
            lease.panel(req.b_bytes);
            arena.with_worker(req, &mut |a, _, sc| {
                assert!(!a.is_null());
                sc.extend([1, 2, 3]);
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            });
            drop(lease);
        });
        entered_rx.recv().unwrap();
        let live = arena.stats();
        assert!(live.leased_bytes >= 2 * (1 << 16), "{live:?}");
        assert!(live.leased_bytes <= live.retained_bytes, "{live:?}");
        arena.trim();
        let after_trim = arena.stats();
        assert!(
            after_trim.leased_bytes >= 2 * (1 << 16),
            "trim released a live call: {after_trim:?}"
        );
        assert!(
            after_trim.leased_bytes <= after_trim.retained_bytes,
            "{after_trim:?}"
        );
        release_tx.send(()).unwrap();
        worker.join().unwrap();
    });
    assert_eq!(arena.stats().leased_bytes, 0);
    arena.trim();
    assert_eq!(arena.stats(), WorkspaceStats::default());
}

/// `stats` and `trim` visit every live worker slot, not only the calling
/// thread's; a departed thread's slot is released at thread exit.
#[test]
fn stats_and_trim_visit_every_worker_slot() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        a_bytes: 1 << 15,
        b_bytes: 1 << 15,
        team_scatter: 16,
        ..Default::default()
    };
    let threads = 4;
    let ready = std::sync::Barrier::new(threads + 1);
    let done = std::sync::Barrier::new(threads + 1);
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    arena.with_worker(&req, &mut |_, _, _| {});
                    let mut lease = arena.take_team(&req, 1, 1);
                    lease.panel(req.b_bytes);
                    lease.scatter_mut().push(1);
                    drop(lease);
                    ready.wait();
                    done.wait();
                })
            })
            .collect();
        ready.wait();
        assert_eq!(arena.worker_slots(), threads);
        let st = arena.stats();
        assert_eq!(st.leased_bytes, 0, "{st:?}");
        assert!(st.retained_bytes >= threads * 2 * (1 << 15), "{st:?}");
        assert!(arena.retained_panel_bytes() >= threads * (1 << 15));
        arena.trim();
        assert_eq!(arena.stats(), WorkspaceStats::default());
        assert_eq!(arena.retained_panel_bytes(), 0);
        assert_eq!(
            arena.worker_slots(),
            threads,
            "trim keeps the live slot entries"
        );
        done.wait();
        for handle in handles {
            handle.join().unwrap();
        }
    });
    assert_eq!(arena.worker_slots(), 0, "a departed thread kept its slot");
    assert_eq!(arena.stats(), WorkspaceStats::default());
}

/// Slots belong to live threads: a departed thread's worker buffers and
/// one-participant panel are released at thread exit, including when the same
/// thread also used a shared team set.
#[test]
fn departed_threads_release_their_slots_for_serial_and_team_use() {
    let arena = ArenaProvider::default();
    let req = WorkspaceReq {
        a_bytes: 1 << 15,
        tile_bytes: 4096,
        b_bytes: 1 << 15,
        worker_scatter: 16,
        team_scatter: 16,
        barriers: 1,
    };
    let mut steady = None;
    for _ in 0..8 {
        std::thread::scope(|s| {
            s.spawn(|| {
                arena.with_worker(&req, &mut |_, _, _| {});
                let mut serial = arena.take_team(&req, 1, 1);
                serial.panel(req.b_bytes);
                serial.scatter_mut().push(1);
                drop(serial);
                let mut team = arena.take_team(&req, 2, 2);
                team.panel(req.b_bytes);
                team.scatter_mut().push(1);
                drop(team);
            })
            .join()
            .unwrap();
        });
        assert_eq!(arena.worker_slots(), 0, "a departed thread kept its slot");
        let retained = arena.retained_bytes();
        match steady {
            Some(first) => assert_eq!(
                retained, first,
                "retained storage grew with departed threads"
            ),
            None => steady = Some(retained),
        }
    }
    assert_eq!(
        arena.retained_panel_bytes(),
        1 << 15,
        "only the reusable shared team panel remains"
    );
    arena.trim();
    assert_eq!(arena.stats(), WorkspaceStats::default());
}
