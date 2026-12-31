//! Counting-allocator and threadteam-ledger proof for the one-item serial
//! entry: warm `SerialOneItem::execute_into` calls allocate nothing and enter
//! no pool section. Kept as the only `#[test]` in its binary so parallel test
//! threads cannot perturb the allocation counter.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use num_complex::Complex64;
use tcontract::api::{DType, DotGeneral, LayoutSpec, OperandSpec, Problem};
use tcontract::{Plan, PlanConfig};
use tcontract_exec::{Exec, Pool};

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

struct Counting;

// SAFETY: every method forwards to the system allocator unchanged; the counter
// is an atomic with no aliasing.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.realloc(p, l, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

mod common;
use common::placement::{installs, root};

fn problem(dtype: DType, n: usize) -> Problem {
    let l = |d: &[usize]| OperandSpec::new(LayoutSpec::new(d, &[1, d[0] as isize], 0).unwrap());
    Problem::from_dot_general(
        dtype,
        l(&[n, n]),
        l(&[n, n]),
        l(&[n, n]),
        &DotGeneral::new(&[1], &[0], &[], &[]),
    )
    .unwrap()
}

#[test]
fn warm_serial_one_item_allocates_nothing_and_installs_no_pool_work() {
    let sp = common::placement::pool(4);

    // Pool workers are spawned without a readiness barrier; each worker's first
    // loop entry allocates its JobFifo buffer and its first Stealer::steal
    // registers a crossbeam-epoch Local handle on that worker thread. Those are
    // pool-startup allocations, not `execute_into` allocations, and a delayed
    // worker can otherwise run them inside a counted window (the counter is
    // process-wide). A broadcast runs one job on every pool worker and waits for
    // all of them, plus fork rounds for local deque buffers. A separate token
    // has its own ledger root, so `installs(root)` for `exec` is unchanged.
    {
        let mut warm = threadteam::Exec::new(&sp, 4).unwrap();
        warm.reborrow().broadcast(|_| {}).unwrap();
        for _ in 0..32 {
            warm.reborrow().fork(8, |_, _| {});
        }
    }

    let pool = Pool::borrow(&sp);
    let mut exec = Exec::new(&pool, 4).unwrap();

    for n in 2usize..=16 {
        let fplan = Plan::<f64>::new(&problem(DType::F64, n), &PlanConfig::default()).unwrap();
        let fentry = fplan.serial_one_item(&exec).unwrap();
        let a = vec![1.0f64; n * n];
        let b = vec![1.0f64; n * n];
        let mut d = vec![0.0f64; n * n];

        let cplan =
            Plan::<Complex64>::new(&problem(DType::C64, n), &PlanConfig::default()).unwrap();
        let centry = cplan.serial_one_item(&exec).unwrap();
        let ca = vec![Complex64::new(1.0, 0.0); n * n];
        let cb = vec![Complex64::new(1.0, 0.0); n * n];
        let mut cd = vec![Complex64::new(0.0, 0.0); n * n];

        // Warm one-time faer kernel/slab state outside the counted window.
        assert!(fentry.execute_into(1.0, &a, &b, &mut d));
        assert!(centry.execute_into(Complex64::new(1.0, 0.0), &ca, &cb, &mut cd));

        let before = ALLOCS.load(Relaxed);
        for _ in 0..256 {
            assert!(std::hint::black_box(fentry).execute_into(
                std::hint::black_box(0.75),
                std::hint::black_box(&a),
                std::hint::black_box(&b),
                std::hint::black_box(&mut d),
            ));
            assert!(std::hint::black_box(centry).execute_into(
                std::hint::black_box(Complex64::new(0.75, 0.25)),
                std::hint::black_box(&ca),
                std::hint::black_box(&cb),
                std::hint::black_box(&mut cd),
            ));
        }
        assert_eq!(
            ALLOCS.load(Relaxed) - before,
            0,
            "n={n}: warm call allocated"
        );
    }

    let r = root(&mut exec);
    assert_eq!(installs(r), 0, "no call installed work into the pool");
}
