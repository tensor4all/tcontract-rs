//! `zqcbench` -- fixed-extent complex-orbital contractions with tcbench's
//! engines.

#[path = "../tcbench/blas.rs"]
mod blas;
mod corpus;
#[path = "../tcbench/engines/mod.rs"]
mod engines;
#[path = "../tcbench/knobs.rs"]
mod knobs;
#[allow(dead_code)] // the QC benches use only the base order of this shared module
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
    let opts = Options::parse(&args[2.min(args.len())..]);
    // What the arguments alone refute is refused here, before a thread pool is
    // built and before anything is printed: a `--family` entry that names no
    // case must not leave a shorter grid measuring successfully, an empty
    // selection and `--reps 0` must not build a pool for nothing.
    if let Some(msg) = opts.argument_error(cmd) {
        eprintln!("{msg}");
        return ExitCode::from(2);
    }

    // Vendor thread pools are created by `configure_threads`, and they must
    // exist before any team is built (see `from_args_with`).
    let threads =
        tcontract_bench::threads::BenchThreads::from_args_with(engines::configure_threads);
    threads.verify();
    match cmd {
        "verify" => threads.with_exec(|exec, _| engines::verify::run(&opts, exec)),
        "run" => threads.with_exec(|exec, _| engines::run::run(&opts, exec)),
        "info" => {
            threads.with_exec(|exec, _| {
                report::print_environment();
                report::print_evidence_keys(threads.requested, exec.budget());
            });
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!(
                "usage: zqcbench <run|verify|info> [options]\n\
                 \n\
                 options:\n\
                 \x20 --threads <n>     host/provider thread budget (default 1)\n\
                 \x20 --n 1             timing-v2 identity sentinel; not an extent\n\
                 \x20 --reps <n>        timed repetitions per measurement (default 5)\n\
                 \x20 --prime-ms <n>    untimed time-based priming per arm (default 1500)\n\
                 \x20 --dtype c64       complex-orbital storage type (the only supported value)\n\
                 \x20 --case <substr>   only families whose name contains this\n\
                 \x20 --family <list>   exact family IDs, intersected with --case\n\
                 \x20 --batch 1         declared unit batch (the only supported value)\n\
                 \x20 --regime <label>  evidence regime (default zqcbench)\n\
                 \x20 --engines <list>  plan,tblis, subject to build features\n\
                 \x20 --rows <list>     engine rows to run, in order\n\
                 \x20 --rotate-rows <k> rotate engine execution order (default 0)\n\
                 \x20 --statistic <s>   best|median of the timed samples (default best)\n\
                 \x20 --csv <path>      write machine-readable results\n\
                 \x20 --census-csv <p>  write the declared-cell census\n\
                 \x20 --stress none     fixed contiguous layouts (the only supported value)"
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
    /// These corpora declare the base order only; the shared engine code reads
    /// the effective mode, which is always `none` here.
    pub permute: corpus::Permute,
}

impl Options {
    fn parse(args: &[String]) -> Options {
        let mut o = Options {
            size_mib: 0.0,
            n_spec: String::new(),
            reps: 5,
            prime_ms: 1500,
            dtypes: vec!["c64".into()],
            case_filter: None,
            families: Vec::new(),
            engines: ENGINE_ORDER.iter().map(|s| s.to_string()).collect(),
            rotate: 0,
            statistic: Statistic::Best,
            regime: "zqcbench".into(),
            batch: "1".into(),
            csv: None,
            census_csv: None,
            stress: corpus::Stress::None,
            permute: corpus::Permute::None,
        };
        let mut rows = Vec::new();
        let mut engines_explicit = false;
        let mut i = 0;
        while i < args.len() {
            let next = |i: usize| args.get(i + 1).cloned().unwrap_or_default();
            match args[i].as_str() {
                "--threads" => i += 1,
                "--n" => {
                    let v = next(i);
                    if v.split(',').any(|n| n.trim() != "1") {
                        die("--n is the identity sentinel 1 for this fixed-shape corpus");
                    }
                    o.n_spec = v;
                    i += 1;
                }
                "--reps" => {
                    o.reps = next(i).parse().unwrap_or(5);
                    i += 1;
                }
                "--prime-ms" => {
                    o.prime_ms = next(i).parse().unwrap_or(1500);
                    i += 1;
                }
                "--dtype" => {
                    o.dtypes = split_list(&next(i));
                    i += 1;
                }
                "--case" => {
                    o.case_filter = Some(next(i));
                    i += 1;
                }
                "--family" => {
                    o.families = split_list(&next(i));
                    i += 1;
                }
                "--batch" => {
                    let v = next(i);
                    if v.split(',').any(|b| b.trim() != "1") {
                        die("--batch must be 1 for this corpus");
                    }
                    i += 1;
                }
                "--regime" => {
                    o.regime = next(i);
                    i += 1;
                }
                "--engines" => {
                    engines_explicit = true;
                    o.engines = next(i).split(',').map(|s| s.to_string()).collect();
                    i += 1;
                }
                "--rows" => {
                    rows = split_list(&next(i));
                    i += 1;
                }
                "--rotate-rows" => {
                    let v = next(i);
                    o.rotate = v.parse().unwrap_or_else(|_| {
                        die(&format!("--rotate-rows {v:?}: expected a whole number"))
                    });
                    i += 1;
                }
                "--statistic" => {
                    let v = next(i);
                    o.statistic = Statistic::parse(&v).unwrap_or_else(|| {
                        die(&format!("--statistic {v:?}: expected best|median"))
                    });
                    i += 1;
                }
                "--csv" => {
                    o.csv = Some(next(i));
                    i += 1;
                }
                "--census-csv" => {
                    o.census_csv = Some(next(i));
                    i += 1;
                }
                "--stress" => {
                    let v = next(i);
                    o.stress = corpus::Stress::parse(&v).unwrap_or_else(|| {
                        die(&format!(
                            "--stress {v:?}: expected none for fixed complex-orbital layouts"
                        ))
                    });
                    i += 1;
                }
                "--size" => {
                    die("zqcbench has fixed complex-orbital extents and does not accept --size")
                }
                other => die(&format!("unknown option {other}")),
            }
            i += 1;
        }
        if o.dtypes != ["c64"] {
            die("zqcbench supports exactly --dtype c64 (complex128; f64 is the real bench)");
        }
        for value in rows.iter().chain(o.engines.iter()) {
            if !crate::engines::run::ENGINE_ORDER.contains(&value.as_str())
                || !ENGINE_ORDER.contains(&value.as_str())
            {
                die(&format!(
                    "unknown or unavailable engine {value:?}; this binary has {} \
                     (`--features tblis` adds tblis)",
                    ENGINE_ORDER.join(",")
                ));
            }
        }
        if !rows.is_empty() {
            o.engines = if engines_explicit {
                rows.into_iter().filter(|e| o.engines.contains(e)).collect()
            } else {
                rows
            };
        }
        if o.engines.is_empty() {
            die("no engine rows selected");
        }
        o
    }

    pub fn wants(&self, dtype: &str) -> bool {
        self.dtypes.iter().any(|d| d == dtype)
    }

    pub fn engine(&self, name: &str) -> bool {
        self.engines.iter().any(|e| e == name)
    }

    /// Whether `--case`/`--family` select this case id. This corpus declares
    /// the base order only, so a `--family` entry is one of its case ids
    /// ([`layout::family_selects`] with no family to expand into); `--case` is
    /// a substring of the id.
    pub fn case_selected(&self, base: &str, id: &str) -> bool {
        if !self.families.is_empty()
            && !self
                .families
                .iter()
                .any(|f| layout::family_selects(f, base, id, false))
        {
            return false;
        }
        if let Some(f) = &self.case_filter {
            if !id.contains(f.as_str()) {
                return false;
            }
        }
        true
    }

    /// The error for the `--family` entries that name no case of this corpus,
    /// `None` when every entry does.
    ///
    /// The shared `run` and `verify` only filter, so a mistyped id beside a
    /// valid one leaves a smaller grid that still measures and exits
    /// successfully. The campaign recorder passes a suite's families here, so
    /// a family that cannot be found has to stop the run, not shorten it.
    pub fn unmatched_family_error(&self) -> Option<String> {
        let unmatched = layout::unmatched_families(
            &self.families,
            &corpus::declared_cases(self.effective_permute()),
            false,
        );
        (!unmatched.is_empty()).then(|| {
            format!(
                "zqcbench: --family names no declared case: {}",
                unmatched.join(", ")
            )
        })
    }

    /// The cases of this corpus the selection keeps, in corpus order: the list
    /// `run` and `verify` work on.
    pub fn selected_cases(&self) -> Vec<corpus::Declared> {
        corpus::declared_cases(self.effective_permute())
            .into_iter()
            .filter(|d| self.case_selected(d.case.name, &d.id()))
            .collect()
    }

    /// The error for a selection that names no case at all; `None` when the
    /// selection has a case, or asked for none. Every `--family` entry has
    /// been checked against the corpus by then, so what is left is `--case`
    /// removing every case the entries named.
    pub fn empty_selection_error(&self) -> Option<String> {
        let asked = !self.families.is_empty() || self.case_filter.is_some();
        (asked && self.selected_cases().is_empty()).then(|| {
            "zqcbench: --family/--case selects no declared case; name a case this corpus declares"
                .to_string()
        })
    }

    /// Why `cmd` must not start, when the arguments alone say so; `None` when
    /// it may. `main` asks before a thread pool is built and before anything
    /// is printed. `info` selects nothing and is never refused. In this order:
    /// a `--family` entry that names no case, then `run --reps 0`, then a
    /// selection that names no case.
    pub fn argument_error(&self, cmd: &str) -> Option<String> {
        if !matches!(cmd, "run" | "verify") {
            return None;
        }
        if let Some(msg) = self.unmatched_family_error() {
            return Some(msg);
        }
        if cmd == "run" && self.reps == 0 {
            return Some(engines::reps_zero_error());
        }
        self.empty_selection_error()
    }

    /// The QC benches declare the base order only.
    pub fn effective_permute(&self) -> corpus::Permute {
        self.permute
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

fn split_list(v: &str) -> Vec<String> {
    v.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(args: &[&str]) -> Options {
        Options::parse(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    /// The ids a `run` or a `verify` selects ([`Options::selected_cases`]), as
    /// a set.
    fn selected_set(o: &Options) -> Vec<String> {
        let mut ids: Vec<String> = o.selected_cases().into_iter().map(|d| d.id()).collect();
        ids.sort();
        ids
    }

    #[test]
    fn a_family_entry_that_names_no_case_is_an_error() {
        // Alone or beside a valid one; the valid one still selects its cell.
        let o = opts(&["--family", "ov_03/krccsd.t2.vvvv,bogus-id"]);
        assert_eq!(selected_set(&o), ["ov_03/krccsd.t2.vvvv"]);
        let msg = o
            .unmatched_family_error()
            .expect("the bogus entry is reported");
        assert_eq!(msg, "zqcbench: --family names no declared case: bogus-id");
        assert!(opts(&["--family", "ov_03/krccsd.t2.vvvv"])
            .unmatched_family_error()
            .is_none());
        assert!(opts(&[]).unmatched_family_error().is_none());
        // A tag is no id here: this corpus declares the base order only.
        let msg = opts(&["--family", "ov_03/krccsd.t2.vvvv@A=abcd;B=ijcd;C=ijab"])
            .unmatched_family_error()
            .expect("a tag names no cell of this corpus");
        assert_eq!(
            msg,
            "zqcbench: --family names no declared case: ov_03/krccsd.t2.vvvv@A=abcd;B=ijcd;C=ijab"
        );
        // Every entry that names nothing is named, and nothing else is.
        let msg = opts(&["--family", "bogus-a,ov_03/krccsd.t2.vvvv,bogus-b"])
            .unmatched_family_error()
            .expect("two entries are reported");
        assert_eq!(
            msg,
            "zqcbench: --family names no declared case: bogus-a, bogus-b"
        );
        // `--case` removing everything is the other refusal; it names this
        // binary and nothing this binary does not accept.
        let want =
            "zqcbench: --family/--case selects no declared case; name a case this corpus declares";
        let o = opts(&["--case", "no-such-case"]);
        assert!(o.selected_cases().is_empty());
        assert!(o.unmatched_family_error().is_none());
        assert_eq!(o.empty_selection_error().as_deref(), Some(want));
        for cmd in ["run", "verify"] {
            assert_eq!(o.argument_error(cmd).as_deref(), Some(want), "{cmd}");
        }
        // Nothing asked for is the whole corpus, and a selection with a case is
        // fine: neither is refused, for either command.
        for o in [opts(&[]), opts(&["--family", "ov_03/krccsd.t2.vvvv"])] {
            assert!(!o.selected_cases().is_empty());
            assert!(o.argument_error("run").is_none());
            assert!(o.argument_error("verify").is_none());
        }
        // `--reps 0` refuses `run` under this binary's name, before the
        // selection; `verify` does not time and is not refused for it.
        let o = opts(&["--reps", "0"]);
        let msg = o.argument_error("run").expect("`run --reps 0` is refused");
        assert!(
            msg.starts_with("zqcbench: --reps 0 leaves nothing to time"),
            "{msg}"
        );
        assert!(o.argument_error("verify").is_none());
        // `info` selects nothing and is never refused.
        for o in [
            opts(&["--case", "no-such-case"]),
            opts(&["--family", "bogus-id"]),
            opts(&["--reps", "0"]),
        ] {
            assert!(o.argument_error("info").is_none());
        }
    }
}
