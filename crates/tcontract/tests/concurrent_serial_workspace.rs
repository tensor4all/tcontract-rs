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
    let arenas: Vec<_> = (0..threads).map(|_| ArenaProvider::new()).collect();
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
    let threads = 4;
    let reps = if cfg!(debug_assertions) { 1000 } else { 5000 };
    let (mut shared, mut private) = (f64::INFINITY, f64::INFINITY);
    for round in 0..2 {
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
    assert!(
        shared <= private * 1.5,
        "shared provider {shared:.2} us vs one per thread {private:.2} us"
    );
}
