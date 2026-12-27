use std::{sync::Barrier, time::Instant};
use tcontract::api::{CSpec, DType, Labels, LayoutSpec, Op, OperandSpec, Problem};
use tcontract::{Plan, PlanConfig, SliceAccumulationSource};
use tcontract_exec::{ArenaProvider, Exec};

const N: usize = 32;

/// Mean microseconds of one product on the slowest of `threads` threads.
fn time(plan: &Plan<f64>, threads: usize, arena: impl Fn(usize) -> usize + Sync) -> f64 {
    let arenas: Vec<_> = (0..threads).map(|_| ArenaProvider::new()).collect();
    let gate = Barrier::new(threads);
    let one = |i: usize| {
        let (a, b, mut d) = (vec![1.0; N * N], vec![2.0; N * N], vec![0.0; N * N]);
        let exec = &mut Exec::serial_with_workspace(&arenas[arena(i)]);
        let (absent, reps) = (SliceAccumulationSource::Absent, 20_000);
        let mut run = || {
            plan.execute_slices_accum(exec, 1.0, (&a, 0), (&b, 0), 0.0, absent, (&mut d, 0))
                .unwrap()
        };
        run();
        gate.wait();
        let start = Instant::now();
        (0..reps).for_each(|_| run());
        start.elapsed().as_secs_f64() * 1e6 / f64::from(reps)
    };
    std::thread::scope(|s| {
        let threads: Vec<_> = (0..threads)
            .map(|i| {
                s.spawn({
                    let one = &one;
                    move || one(i)
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|t| t.join().unwrap())
            .fold(0.0, f64::max)
    })
}

fn main() {
    let l = || OperandSpec::new(LayoutSpec::new(&[N, N], &[1, N as isize], 0).unwrap());
    let labels = Labels::new(&[0, 1], &[1, 2], &[0, 2]);
    let p = Problem::from_labels(
        DType::F64,
        l(),
        l(),
        CSpec::Output(Op::Identity),
        l(),
        &labels,
    );
    let plan = Plan::new(&p.unwrap(), &PlanConfig::packed()).unwrap();
    println!("threads  one arena  one arena per thread   (us per product)");
    for threads in [1, 2, 4, 8, 12] {
        println!(
            "{threads:7}  {:9.2}  {:20.2}",
            time(&plan, threads, |_| 0),
            time(&plan, threads, |i| i)
        );
    }
}
