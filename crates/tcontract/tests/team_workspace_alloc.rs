//! Repeated prepared execution on a warm persistent `Team` allocates nothing
//! (tcontract-rs#239): the worker buffers are the team's per-member slots, the
//! packed `B` panels its per-domain storage, and the scatter vectors and
//! barriers the lease's reused capacity, so after the warm-up neither the
//! driver, the provider nor the team section touches the allocator.
//!
//! Its own binary, because the counter is process-wide (it covers the team's
//! worker threads too) and another test running in parallel would show up in
//! the count.
use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use strided_view::{StridedView, StridedViewMut};
use tcontract::{Plan, PlanConfig};
use tcontract_exec::{ArenaProvider, BatchPolicy, Exec};

mod common;
use common::plans::matmul_problem;

static COUNT: AtomicUsize = AtomicUsize::new(0);

struct Counting;

// SAFETY: every method forwards to the system allocator unchanged; the
// counter is an atomic with no aliasing.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: AllocLayout) -> *mut u8 {
        COUNT.fetch_add(1, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: AllocLayout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: AllocLayout, n: usize) -> *mut u8 {
        COUNT.fetch_add(1, Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

const WIDTH: usize = 4;

#[test]
fn a_warm_team_execute_allocates_nothing() {
    let Ok(team) = threadteam::Pool::builder()
        .threads(WIDTH)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(WIDTH)
    else {
        eprintln!("skipped: no idle pool for a team of {WIDTH}");
        return;
    };
    let arena = ArenaProvider::new();
    // Large enough for a barrier-bearing team at width four.
    let (m, n, k) = (203usize, 157usize, 311usize);
    let plan = Plan::<f64>::new(&matmul_problem(m, n, k), &PlanConfig::packed()).unwrap();
    let a: Vec<f64> = (0..m * k).map(|i| (i % 13) as f64 * 0.25 - 1.0).collect();
    let b: Vec<f64> = (0..k * n).map(|i| (i % 7) as f64 * 0.5 - 1.5).collect();
    let mut d = vec![0.0f64; m * n];
    let av = StridedView::new(&a, &[m, k], &[1, m as isize], 0).unwrap();
    let bv = StridedView::new(&b, &[k, n], &[1, k as isize], 0).unwrap();
    let mut exec = Exec::from_token(team.exec(WIDTH), Some(&arena), BatchPolicy::default());
    let mut run = |d: &mut [f64]| {
        let mut dv = StridedViewMut::new(d, &[m, n], &[1, m as isize], 0).unwrap();
        plan.execute_into(&mut exec, 1.0, &av, &bv, &mut dv)
            .unwrap();
    };
    // Warm-up: the team's entries grow on their participants, the lease's
    // scatter vectors and barriers are built once.
    run(&mut d);
    run(&mut d);
    let stats = team.workspace_stats();
    assert!(
        stats.entries > 0,
        "the call did not use the team's workspace"
    );

    let before = COUNT.load(Relaxed);
    for _ in 0..10 {
        run(&mut d);
    }
    let allocs = COUNT.load(Relaxed) - before;

    assert_eq!(allocs, 0, "a warm team execute allocated {allocs} times");
    assert_eq!(
        team.workspace_stats(),
        stats,
        "a warm call grew the team's workspace"
    );
    assert_eq!(
        arena.worker_slots(),
        0,
        "the team route created a provider worker slot"
    );
}
