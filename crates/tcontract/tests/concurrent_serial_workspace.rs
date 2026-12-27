//! Issue #291: independent one-thread packed calls on one shared
//! `ArenaProvider` must scale like calls with one provider per thread. The
//! reproduction uses OS threads with their own `Exec::serial_with_workspace`,
//! not pool workers.
use std::sync::Barrier;
use std::time::Instant;

use tcontract::api::{CSpec, DType, Labels, LayoutSpec, Op, OperandSpec, Problem};
use tcontract::{Plan, PlanConfig, SliceAccumulationSource};
use tcontract_exec::{ArenaProvider, Exec};

const N: usize = 32;

fn identity_plan() -> Plan<f64> {
    let l = || OperandSpec::new(LayoutSpec::new(&[N, N], &[1, N as isize], 0).unwrap());
    let labels = Labels::new(&[0, 1], &[1, 2], &[0, 2]);
    let problem = Problem::from_labels(
        DType::F64,
        l(),
        l(),
        CSpec::Output(Op::Identity),
        l(),
        &labels,
    )
    .unwrap();
    Plan::new(&problem, &PlanConfig::packed()).unwrap()
}

/// Mean microseconds of one product on the slowest of `threads` threads.
fn time(plan: &Plan<f64>, threads: usize, shared: bool, reps: usize) -> f64 {
    let count = if shared { 1 } else { threads };
    let arenas: Vec<_> = (0..count).map(|_| ArenaProvider::new()).collect();
    let gate = Barrier::new(threads);
    let one = |i: usize| {
        let (a, b, mut d) = (vec![1.0; N * N], vec![2.0; N * N], vec![0.0; N * N]);
        let arena = if shared { 0 } else { i };
        let exec = &mut Exec::serial_with_workspace(&arenas[arena]);
        let absent = SliceAccumulationSource::Absent;
        let mut run = || {
            plan.execute_slices_accum(exec, 1.0, (&a, 0), (&b, 0), 0.0, absent, (&mut d, 0))
                .unwrap()
        };
        run();
        gate.wait();
        let start = Instant::now();
        (0..reps).for_each(|_| run());
        start.elapsed().as_secs_f64() * 1e6 / reps as f64
    };
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|i| {
                s.spawn({
                    let one = &one;
                    move || one(i)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|t| t.join().unwrap())
            .fold(0.0, f64::max)
    })
}

#[test]
fn concurrent_one_thread_calls_on_one_shared_provider_scale_like_separate_providers() {
    let plan = identity_plan();
    let reps = if cfg!(debug_assertions) { 500 } else { 5000 };
    // Paired baseline (one provider per thread) vs candidate (one shared
    // provider) runs: alternate their order each round and compare the ratio
    // within each pair, so host load affects both arms alike. The 1T check is
    // the deterministic lock-count test in tcontract-exec
    // (`workspace::thread_entries::warm_serial_calls_take_no_shared_lock`);
    // comparing two identical 1T configurations by wall clock is noise.
    let mut ratios = Vec::new();
    for round in 0..3 {
        let (shared, private) = if round % 2 == 0 {
            let s = time(&plan, 8, true, reps);
            let p = time(&plan, 8, false, reps);
            (s, p)
        } else {
            let p = time(&plan, 8, false, reps);
            let s = time(&plan, 8, true, reps);
            (s, p)
        };
        ratios.push((shared, private, shared / private));
    }
    ratios.sort_by(|a, b| a.2.total_cmp(&b.2));
    let (shared8, private8, ratio) = ratios[ratios.len() / 2];
    assert!(
        ratio <= 1.10,
        "8 threads: shared provider {shared8:.2} us vs one per thread {private8:.2} us (ratio {ratio:.3})"
    );
}

/// Successive short-lived OS threads running the same serial product release
/// their slots at exit, so retained storage does not grow with the number of
/// threads that have used one provider.
#[test]
fn departed_threads_do_not_accumulate_retained_storage() {
    let plan = identity_plan();
    let arena = ArenaProvider::new();
    for _ in 0..6 {
        std::thread::scope(|s| {
            s.spawn(|| {
                let (a, b, mut d) = (vec![1.0; N * N], vec![2.0; N * N], vec![0.0; N * N]);
                let mut exec = Exec::serial_with_workspace(&arena);
                plan.execute_slices_accum(
                    &mut exec,
                    1.0,
                    (&a, 0),
                    (&b, 0),
                    0.0,
                    SliceAccumulationSource::Absent,
                    (&mut d, 0),
                )
                .unwrap();
                assert!(d.iter().all(|&x| x == 2.0 * N as f64));
            })
            .join()
            .unwrap();
        });
        assert_eq!(arena.worker_slots(), 0, "a departed thread kept its slot");
        assert_eq!(
            arena.retained_bytes(),
            0,
            "a departed thread's storage stayed retained"
        );
    }
}

/// Invokes the wrapped closure when dropped. A boxed `FnOnce` only runs when
/// called, so dropping it directly would silently skip the teardown callback.
struct RunOnDrop(Option<Box<dyn FnOnce() + Send>>);

impl Drop for RunOnDrop {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

thread_local! {
    /// Runs a closure when the thread exits; installed before the slot cache
    /// is initialized, so its destructor runs after the cache has been torn
    /// down.
    static AFTER_CACHE_EXIT: std::cell::RefCell<Option<RunOnDrop>> =
        const { std::cell::RefCell::new(None) };
}

/// A TLS destructor that calls `Exec::serial_with_workspace` after the slot
/// cache has been destroyed must not panic; it runs on a call-local slot.
#[test]
fn execute_in_a_tls_destructor_after_the_slot_cache_is_destroyed() {
    use std::sync::Arc;

    let arena = Arc::new(ArenaProvider::new());
    let worker_arena = Arc::clone(&arena);
    let completed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let exit_completed = Arc::clone(&completed);
    std::thread::scope(|s| {
        s.spawn(move || {
            // Initialize this destructor first, then the slot cache via a
            // normal execute; destructors run in reverse initialization order.
            let exit_arena = Arc::clone(&worker_arena);
            AFTER_CACHE_EXIT.with(|slot| {
                *slot.borrow_mut() = Some(RunOnDrop(Some(Box::new(move || {
                    let plan = identity_plan();
                    let (a, b, mut d) = (vec![1.0; N * N], vec![2.0; N * N], vec![0.0; N * N]);
                    let mut exec = Exec::serial_with_workspace(&*exit_arena);
                    plan.execute_slices_accum(
                        &mut exec,
                        1.0,
                        (&a, 0),
                        (&b, 0),
                        0.0,
                        SliceAccumulationSource::Absent,
                        (&mut d, 0),
                    )
                    .unwrap();
                    assert!(d.iter().all(|&x| x == 2.0 * N as f64));
                    exit_completed.store(true, std::sync::atomic::Ordering::SeqCst);
                }))));
            });
            let plan = identity_plan();
            let (a, b, mut d) = (vec![1.0; N * N], vec![2.0; N * N], vec![0.0; N * N]);
            let mut exec = Exec::serial_with_workspace(&*worker_arena);
            plan.execute_slices_accum(
                &mut exec,
                1.0,
                (&a, 0),
                (&b, 0),
                0.0,
                SliceAccumulationSource::Absent,
                (&mut d, 0),
            )
            .unwrap();
        })
        .join()
        .unwrap();
    });
    assert!(
        completed.load(std::sync::atomic::Ordering::SeqCst),
        "the TLS destructor callback did not run"
    );
    assert_eq!(arena.worker_slots(), 0);
    assert_eq!(arena.retained_bytes(), 0);
}

/// A nested one-participant execute on the same provider and thread gets fresh
/// worker buffers and a separate one-participant set from the shared free list,
/// instead of aliasing the outer call's buffers or deadlocking on its slot.
#[test]
fn a_nested_one_participant_execute_uses_fresh_buffers() {
    use tcontract_exec::WorkspaceProvider;

    let l = || OperandSpec::new(LayoutSpec::new(&[N, N], &[1, N as isize], 0).unwrap());
    let labels = Labels::new(&[0, 1], &[1, 2], &[0, 2]);
    let problem = Problem::from_labels(
        DType::F64,
        l(),
        l(),
        CSpec::Output(Op::Identity),
        l(),
        &labels,
    )
    .unwrap();
    let plan = Plan::new(&problem, &PlanConfig::packed()).unwrap();
    let arena = ArenaProvider::new();
    let req = plan.workspace_req(&Exec::serial(), tcontract::OutputContract::Initialized);
    let (a, b) = (vec![1.0; N * N], vec![2.0; N * N]);
    let mut outer_d = vec![0.0; N * N];
    let mut inner_d = vec![0.0; N * N];

    // Hold the outer call's one-participant set and worker slot while the
    // nested call runs on the same thread.
    let mut lease = arena.take_team(&req, 1, 1);
    lease.panel(req.b_bytes);
    arena.with_worker(&req, &mut |_, _, _| {
        let mut inner_exec = Exec::serial_with_workspace(&arena);
        plan.execute_slices_accum(
            &mut inner_exec,
            1.0,
            (&a, 0),
            (&b, 0),
            0.0,
            SliceAccumulationSource::Absent,
            (&mut inner_d, 0),
        )
        .unwrap();
    });
    drop(lease);

    let mut outer_exec = Exec::serial_with_workspace(&arena);
    plan.execute_slices_accum(
        &mut outer_exec,
        1.0,
        (&a, 0),
        (&b, 0),
        0.0,
        SliceAccumulationSource::Absent,
        (&mut outer_d, 0),
    )
    .unwrap();
    assert_eq!(inner_d, outer_d);
    assert!(outer_d.iter().all(|&x| x == 2.0 * N as f64));
}
