//! The batched inner product `D[p] = sum_i A[p,i] B[p,i]` (tcontract-rs#186)
//! against `mul` followed by `reduce_sum`, f64, at an enforced thread count.
//!
//! Usage: `inner_product --threads N [--list]`. CSV
//! `case,variant,threads,median_ns,samples`, each row followed by a
//! `# spread case variant threads min p25 p75 max` line (ns). Variants:
//!
//! * `fused`: one `Plan` of `pi,pi->p` (or `ip,ip->p`), the planner's own
//!   route (`InnerProduct` for every case here; the binary checks it);
//! * `mul_reduce`: an all-batch elementwise `Plan` writing the product into a
//!   compact temporary (allocated once, outside the timed region), then a
//!   unary-sum `Plan` (`B` the rank-zero scalar one, as `unary::add` lowers it)
//!   over the contracted axis.
//!
//! Before a case is timed both variants run once on the measured context and
//! must agree within `(i + 2) * eps * sum|a b|` per item; a mismatch exits with
//! status 1 (`CHECK ... ok` otherwise). Cases are `<layout>_<p>x<i>`: `pi` is
//! column-major with the batch axis contiguous, `ip` its transpose. `--list`
//! prints the case names (for `scripts/paired.sh`). Environment: `BENCH_RUNS`
//! (default 31), `BENCH_WARMUP_MS` (default 1500 ms of untimed calls per arm),
//! `BENCH_WARMUP` (default 3 more calls), `BENCH_CASE` (exact name),
//! `BENCH_FILTER` (substring). Timed boundary: one execute of each plan; plans
//! are built outside it, inputs and output pass through `black_box`.
use std::hint::black_box;
use std::time::Duration;

use strided_view::{StridedView, StridedViewMut};
use tcontract::api::{CSpec, DType, Labels, LayoutSpec, OperandSpec, Problem};
use tcontract::{Algorithm, Plan, PlanConfig};
use tcontract_bench::threads::BenchThreads;
use tcontract_bench::timing::{env_usize, samples_ns};
use tcontract_exec::Exec;

/// The `(p, i)` cells of the tenferro-rs#2293 / tcontract-rs#186 tables.
const CELLS: [(usize, usize); 9] = [
    (64, 4),
    (1024, 4),
    (1024, 64),
    (64, 1024),
    (1024, 256),
    (1024, 1024),
    (4096, 4096),
    (8, 32768),
    (8, 131072),
];

struct Case {
    name: String,
    p: usize,
    i: usize,
    /// Strides of the `[p, i]` operand.
    s: [isize; 2],
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    for layout in ["pi", "ip"] {
        for (p, i) in CELLS {
            let s = if layout == "pi" {
                [1, p as isize]
            } else {
                [i as isize, 1]
            };
            v.push(Case {
                name: format!("{layout}_{p}x{i}"),
                p,
                i,
                s,
            });
        }
    }
    v
}

fn spec(dims: &[usize], strides: &[isize]) -> OperandSpec {
    OperandSpec::new(LayoutSpec::new(dims, strides, 0).expect("a valid layout"))
}

fn plan(p: &Problem) -> Plan<f64> {
    Plan::from_problem(p.clone(), &PlanConfig::default()).expect("a plan")
}

fn spread(case: &str, variant: &str, threads: usize, s: &[f64]) {
    let q = |f: f64| s[((s.len() - 1) as f64 * f).round() as usize];
    println!(
        "# spread {case} {variant} {threads} {:.0} {:.0} {:.0} {:.0}",
        s[0],
        q(0.25),
        q(0.75),
        s[s.len() - 1]
    );
}

fn main() {
    let cases = cases();
    if std::env::args().any(|a| a == "--list") {
        for c in &cases {
            println!("{}", c.name);
        }
        return;
    }
    let threads = BenchThreads::from_args();
    threads.verify();
    let t = threads.requested;
    let runs = env_usize("BENCH_RUNS", 31);
    let prime = Duration::from_millis(env_usize("BENCH_WARMUP_MS", 1500) as u64);
    let warmup = env_usize("BENCH_WARMUP", 3);
    let exact = std::env::var("BENCH_CASE").ok().filter(|f| !f.is_empty());
    let filter = std::env::var("BENCH_FILTER").ok().filter(|f| !f.is_empty());
    println!("case,variant,threads,median_ns,samples");
    for c in &cases {
        if exact.as_deref().is_some_and(|e| e != c.name)
            || filter.as_deref().is_some_and(|f| !c.name.contains(f))
        {
            continue;
        }
        let (p, i) = (c.p, c.i);
        let n = p * i;
        let a: Vec<f64> = (0..n)
            .map(|k| ((k * 7 + 3) % 101) as f64 / 101.0 - 0.5)
            .collect();
        let b: Vec<f64> = (0..n)
            .map(|k| ((k * 13 + 5) % 103) as f64 / 103.0 - 0.5)
            .collect();
        let dims = [p, i];
        let compact = [1, p as isize];
        let fused = plan(
            &Problem::from_labels(
                DType::F64,
                spec(&dims, &c.s),
                spec(&dims, &c.s),
                CSpec::Absent,
                spec(&[p], &[1]),
                &Labels::new(&[0, 1], &[0, 1], &[0]),
            )
            .expect("the inner-product problem"),
        );
        let mul = plan(
            &Problem::from_labels(
                DType::F64,
                spec(&dims, &c.s),
                spec(&dims, &c.s),
                CSpec::Absent,
                spec(&dims, &compact),
                &Labels::new(&[0, 1], &[0, 1], &[0, 1]),
            )
            .expect("the product problem"),
        );
        let reduce = plan(
            &Problem::from_labels(
                DType::F64,
                spec(&dims, &compact),
                spec(&[], &[]),
                CSpec::Absent,
                spec(&[p], &[1]),
                &Labels::new(&[0, 1], &[], &[0]),
            )
            .expect("the reduction problem"),
        );
        if fused.report().algorithm != Algorithm::InnerProduct {
            eprintln!("{}: fused route is {:?}", c.name, fused.report().algorithm);
            std::process::exit(1);
        }
        let mut tmp = vec![0.0f64; n];
        let one = [1.0f64];
        let av = StridedView::<f64>::new(&a, &dims, &c.s, 0).expect("A");
        let bv = StridedView::<f64>::new(&b, &dims, &c.s, 0).expect("B");
        let onev = StridedView::<f64>::new(&one, &[], &[], 0).expect("one");
        threads.with_exec(|exec: &mut Exec<'_>, _| {
            let mut run_fused = |d: &mut [f64], exec: &mut Exec<'_>| {
                let mut dv = StridedViewMut::new(d, &[p], &[1], 0).expect("D");
                fused
                    .execute_into(exec, 1.0, black_box(&av), black_box(&bv), &mut dv)
                    .expect("fused");
            };
            let mut run_mul_reduce = |d: &mut [f64], tmp: &mut [f64], exec: &mut Exec<'_>| {
                {
                    let mut tv = StridedViewMut::new(tmp, &dims, &compact, 0).expect("tmp");
                    mul.execute_into(exec, 1.0, black_box(&av), black_box(&bv), &mut tv)
                        .expect("mul");
                }
                let tv = StridedView::<f64>::new(tmp, &dims, &compact, 0).expect("tmp");
                let mut dv = StridedViewMut::new(d, &[p], &[1], 0).expect("D");
                reduce
                    .execute_into(exec, 1.0, &tv, &onev, &mut dv)
                    .expect("reduce");
            };
            // The check, on the measured context.
            let (mut d1, mut d2) = (vec![f64::NAN; p], vec![f64::NAN; p]);
            run_fused(&mut d1, exec);
            run_mul_reduce(&mut d2, &mut tmp, exec);
            let mut worst = 0.0f64;
            for item in 0..p {
                let mut m = 0.0f64;
                for k in 0..i {
                    let at = (item as isize * c.s[0] + k as isize * c.s[1]) as usize;
                    m += (a[at] * b[at]).abs();
                }
                let bound = (i as f64 + 2.0) * f64::EPSILON * m + f64::MIN_POSITIVE;
                let err = (d1[item] - d2[item]).abs();
                if err > bound {
                    eprintln!(
                        "CHECK {} item {item}: {} against {}",
                        c.name, d1[item], d2[item]
                    );
                    std::process::exit(1);
                }
                worst = worst.max(err / bound);
            }
            println!("CHECK {} ok (worst error {worst:.3} of the bound)", c.name);
            let mut d = vec![0.0f64; p];
            let s = samples_ns(prime, warmup, runs, || {
                run_fused(black_box(&mut d), exec);
            });
            println!("{},fused,{t},{:.0},{}", c.name, s[s.len() / 2], s.len());
            spread(&c.name, "fused", t, &s);
            let s = samples_ns(prime, warmup, runs, || {
                run_mul_reduce(black_box(&mut d), &mut tmp, exec);
            });
            println!(
                "{},mul_reduce,{t},{:.0},{}",
                c.name,
                s[s.len() / 2],
                s.len()
            );
            spread(&c.name, "mul_reduce", t, &s);
        });
    }
}
