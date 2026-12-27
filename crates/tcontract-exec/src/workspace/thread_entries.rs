use super::*;

fn trace_records(owner: u64) -> usize {
    lock(&TRACE)
        .iter()
        .filter(|(key, _, _)| *key == owner)
        .count()
}

#[test]
fn one_entry_per_thread_and_none_carried_over() {
    let req = WorkspaceReq::default();
    let provider = ArenaProvider::default();
    assert_eq!(provider.worker_slots(), 0);
    provider.with_worker(&req, &mut |_, _, _| {});
    assert_eq!(provider.worker_slots(), 1);
    provider.with_worker(&req, &mut |_, _, _| {});
    assert_eq!(provider.worker_slots(), 1);

    // The map belongs to the provider, so a new one never inherits an
    // entry: nothing outlives the owner that created it.
    let fresh = ArenaProvider::default();
    assert_eq!(fresh.worker_slots(), 0);
    fresh.with_worker(&req, &mut |_, _, _| {});
    assert_eq!(fresh.worker_slots(), 1);
    assert_eq!(provider.worker_slots(), 1);
}

#[test]
fn two_threads_get_two_entries() {
    let provider = ArenaProvider::default();
    let ready = std::sync::Barrier::new(3);
    let done = std::sync::Barrier::new(3);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..2)
            .map(|_| {
                scope.spawn(|| {
                    provider.with_worker(&WorkspaceReq::default(), &mut |_, _, _| {});
                    ready.wait();
                    done.wait();
                })
            })
            .collect();
        ready.wait();
        assert_eq!(provider.worker_slots(), 2);
        done.wait();
        for handle in handles {
            handle.join().unwrap();
        }
    });
    assert_eq!(
        provider.worker_slots(),
        0,
        "departed threads kept their slots"
    );
}

#[test]
fn dropping_a_traced_provider_drops_its_trace_records() {
    let provider = ArenaProvider::traced();
    let key = provider.key;
    provider.with_worker(
        &WorkspaceReq {
            a_bytes: 4096,
            ..Default::default()
        },
        &mut |_, _, _| {},
    );
    assert!(trace_records(key) > 0);
    drop(provider);
    assert_eq!(
        trace_records(key),
        0,
        "a dropped traced provider must not keep records in the process-global log"
    );
}

/// Warm one-participant calls on a shared provider take no provider-wide lock:
/// the slot comes from the thread-local `Weak` cache, and the B panel and
/// scatter stay in that slot. The provider's shared-acquisition counter covers
/// the registry and shared-team locks; it must not move during the timed calls.
#[test]
fn warm_serial_calls_take_no_shared_lock() {
    let provider = ArenaProvider::new();
    let req = WorkspaceReq {
        a_bytes: 4096,
        tile_bytes: 4096,
        b_bytes: 4096,
        worker_scatter: 8,
        team_scatter: 8,
        ..Default::default()
    };
    let threads = 4;
    let warm_done = std::sync::Barrier::new(threads + 1);
    let go = std::sync::Barrier::new(threads + 1);
    let done = std::sync::Barrier::new(threads + 1);
    let (provider, req) = (&provider, &req);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                provider.with_worker(req, &mut |_, _, _| {});
                let mut lease = provider.take_team(req, 1, 1);
                lease.panel(req.b_bytes);
                lease.scatter_mut().push(1);
                drop(lease);
                warm_done.wait();
                go.wait();
                for _ in 0..200 {
                    provider.with_worker(req, &mut |_, _, _| {});
                    let mut lease = provider.take_team(req, 1, 1);
                    lease.panel(req.b_bytes);
                    lease.scatter_mut().push(1);
                    drop(lease);
                }
                done.wait();
            });
        }
        warm_done.wait();
        let before = provider.shared_acquisitions.load(Ordering::Relaxed);
        let refs_before = provider.shared_ref_touches.load(Ordering::Relaxed);
        go.wait();
        done.wait();
        assert_eq!(
            provider.shared_acquisitions.load(Ordering::Relaxed),
            before,
            "a warm one-participant call took a provider-wide lock"
        );
        assert_eq!(
            provider.shared_ref_touches.load(Ordering::Relaxed),
            refs_before,
            "a warm one-participant call touched the shared registry refcount"
        );
    });
}

/// The warm slot lookup reuses the cache entry's stored `Weak` handles and
/// creates no new handle to the provider-wide registry, so it does not touch
/// the shared registry `Arc` refcount. Only a cold lookup (slot creation)
/// touches it.
#[test]
fn warm_lookup_does_not_touch_the_shared_registry_refcount() {
    let provider = ArenaProvider::default();
    let req = WorkspaceReq {
        a_bytes: 4096,
        b_bytes: 4096,
        team_scatter: 8,
        ..Default::default()
    };
    // Cold: creates this thread's slot and its cache entry.
    provider.with_worker(&req, &mut |_, _, _| {});
    let mut lease = provider.take_team(&req, 1, 1);
    lease.panel(req.b_bytes);
    drop(lease);
    let created = provider.shared_ref_touches.load(Ordering::Relaxed);
    assert_eq!(created, 1, "one slot creation per provider/thread");
    let weak_before = Arc::weak_count(&provider.slots);
    for _ in 0..100 {
        provider.with_worker(&req, &mut |_, _, _| {});
        let mut lease = provider.take_team(&req, 1, 1);
        lease.panel(req.b_bytes);
        lease.scatter_mut().push(1);
        drop(lease);
    }
    assert_eq!(
        provider.shared_ref_touches.load(Ordering::Relaxed),
        created,
        "a warm lookup touched the shared registry refcount"
    );
    assert_eq!(Arc::weak_count(&provider.slots), weak_before);
}
