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
    let reps = if cfg!(debug_assertions) { 500 } else { 5000 };
    let best = |threads: usize| {
        let (mut shared, mut private) = (f64::INFINITY, f64::INFINITY);
        for round in 0..3 {
            let (s, p) = if round % 2 == 0 {
                (
                    time(&plan, threads, true, reps),
                    time(&plan, threads, false, reps),
                )
            } else {
                let p = time(&plan, threads, false, reps);
                let s = time(&plan, threads, true, reps);
                (s, p)
            };
            shared = shared.min(s);
            private = private.min(p);
        }
        (shared, private)
    };
    let (shared8, private8) = best(8);
    assert!(
        shared8 <= private8 * 1.10,
        "8 threads: shared provider {shared8:.2} us vs one per thread {private8:.2} us"
    );
    let (shared1, private1) = best(1);
    assert!(
        shared1 <= private1 * 1.03,
        "1 thread: shared provider {shared1:.2} us vs one per thread {private1:.2} us"
    );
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
