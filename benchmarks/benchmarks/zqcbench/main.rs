//! `zqcbench` -- manifest-driven complex-orbital contractions with tcbench's
//! engines.

#[path = "../tcbench/blas.rs"]
mod blas;
mod corpus;
#[path = "../tcbench/engines/mod.rs"]
mod engines;
#[path = "../tcbench/knobs.rs"]
mod knobs;
mod l1;
#[allow(dead_code)]
#[path = "../tcbench/layout.rs"]
mod layout;
#[path = "../tcbench/report.rs"]
mod report;
#[cfg(feature = "tblis")]
#[path = "../tcbench/tblis.rs"]
mod tblis;
#[path = "../tcbench/ttgt.rs"]
mod ttgt;

use std::process::ExitCode;

use crate::engines::Statistic;

const ENGINE_ORDER: &[&str] = &[
    "plan",
    #[cfg(feature = "tblis")]
    "tblis",
];

fn die(msg: &str) -> ! {
    eprintln!("zqcbench: {msg}");
    std::process::exit(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("help");

    if let Err(e) = knobs::init_from_env() {
        eprintln!("zqcbench: {e}");
        return ExitCode::from(2);
    }
    let seed = cmd.starts_with("seed-");

    if let Some(msg) = l1::argument_error(cmd, &args[2.min(args.len())..], 1) {
        eprintln!("{msg}");
        return ExitCode::from(2);
    }

    // Vendor thread pools are created by `configure_threads`, and they must
    // exist before any team is built (see `from_args_with`).
    let threads =
        tcontract_bench::threads::BenchThreads::from_args_with(engines::configure_threads);
    threads.verify();
    match cmd {
        "verify" => threads
            .with_exec(|exec, _| l1::run(cmd, &args[2.min(args.len())..], threads.requested, exec)),
        "run" => threads
            .with_exec(|exec, _| l1::run(cmd, &args[2.min(args.len())..], threads.requested, exec)),
        _ if seed => threads
            .with_exec(|exec, _| l1::run(cmd, &args[2.min(args.len())..], threads.requested, exec)),
        "info" => {
            threads.with_exec(|exec, _| {
                report::print_environment();
                report::print_evidence_keys(threads.requested, exec.budget());
            });
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!(
                "usage: zqcbench <run|verify|info|seed-accept|seed-gate|seed-gen|\
                 \x20       seed-align> [options]\n\
                 \x20       [options]\n\
                 \n\
                 options:\n\
                 \x20 --threads <n>     host/provider thread budget (default 1)\n\
                 \x20 --n 1             timing-v2 identity sentinel; not an extent\n\
                 \x20 --reps <n>        timed repetitions per measurement (default 5)\n\
                 \x20 --prime-ms <n>    untimed time-based priming per arm (default 1500)\n\
                 \x20 --dtype <list>    c64,f64 for run/verify; storage type for seed-gen\n\
                 \x20 --case <substr>   only families whose name contains this\n\
                 \x20 --family <list>   exact family IDs, intersected with --case\n\
                 \x20 --batch 1         declared unit batch (the only supported value)\n\
                 \x20 --regime <label>  evidence regime (default zqcbench)\n\
                 \x20 --engines <list>  plan,tblis, subject to build features\n\
                 \x20 --rows <list>     engine rows for run/verify; manifest rows for seed-*\n\
                 \x20 --rotate-rows <k> rotate engine execution order (default 0)\n\
                 \x20 --statistic <s>   best|median of the timed samples (default best)\n\
                 \x20 --csv <path>      write machine-readable results\n\
                 \x20 --census-csv <p>  write the declared-cell census\n\
                 \x20 --stress none     fixed contiguous layouts (the only supported value){}",
                l1::usage()
            );
            ExitCode::FAILURE
        }
    }
}

pub struct Options {
    pub size_mib: f64,
    pub n_spec: String,
    pub reps: usize,
    pub prime_ms: u64,
    pub dtypes: Vec<String>,
    pub case_filter: Option<String>,
    pub families: Vec<String>,
    pub engines: Vec<String>,
    pub rotate: usize,
    pub statistic: Statistic,
    pub regime: String,
    pub batch: String,
    pub csv: Option<String>,
    pub census_csv: Option<String>,
    pub stress: corpus::Stress,
    pub permute: corpus::Permute,
}

impl Options {
    pub fn wants(&self, dtype: &str) -> bool {
        self.dtypes.iter().any(|d| d == dtype)
    }

    pub fn engine(&self, name: &str) -> bool {
        self.engines.iter().any(|e| e == name)
    }

    pub fn case_selected(&self, base: &str, id: &str) -> bool {
        let _ = base;
        if !self.families.is_empty() && !self.families.iter().any(|f| f == id) {
            return false;
        }
        if let Some(f) = &self.case_filter {
            if !id.contains(f.as_str()) {
                return false;
            }
        }
        true
    }

    /// The manifest-driven corpus declares the base order only.
    pub fn effective_permute(&self) -> corpus::Permute {
        self.permute
    }

    /// The cases the selection keeps, in corpus order.
    pub fn selected_cases(&self) -> Vec<corpus::Declared> {
        corpus::declared_cases(self.effective_permute())
            .into_iter()
            .filter(|declared| self.case_selected(declared.case.name, &declared.id()))
            .collect()
    }

    pub fn exec_order(&self) -> Vec<String> {
        if self.engines.is_empty() {
            return Vec::new();
        }
        let k = self.rotate % self.engines.len();
        let mut v = self.engines[k..].to_vec();
        v.extend_from_slice(&self.engines[..k]);
        v
    }

    pub fn tensor_bytes(&self) -> f64 {
        self.size_mib
    }
}
