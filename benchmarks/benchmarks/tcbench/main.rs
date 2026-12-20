//! `tcbench` -- correctness and performance harness over the TCCG corpus.
//!
//! Subcommands:
//!
//! * `run` -- the corpus across engines and dtypes, reporting GFLOP/s and the
//!   per-case complex efficiency ratio. Engines: `plan` (the planner's choice
//!   under the `TCBENCH_*` knobs), `packed` (the packed driver, forced),
//!   `ttgt` and `tblis` (external baselines).
//! * `verify` -- the planner's choice, the packed driver, TTGT and TBLIS over the
//!   whole corpus at benchmark sizes, in every dtype and under every
//!   stride-stress mode.
//! * `info` -- the machine and the baselines this binary was built with.
//!
//! Defaults to one thread; `--threads N` selects an enforced host budget. The `sweep`, `shapes`, `orient`
//! and `premise` analyses of the original harness were retired with the move into
//! `tcontract-bench`; `docs/migration-2026-10.md` records where they went.

mod blas;
mod corpus;
mod engines;
mod knobs;
mod layout;
mod report;
#[cfg(feature = "tblis")]
mod tblis;
mod ttgt;

use std::process::ExitCode;

use crate::engines::Statistic;

/// Exit with status 2 and a clear message. A bad flag must not be ignored: the
/// evidence columns it would have set are read by a downstream toolkit.
fn die(msg: &str) -> ! {
    eprintln!("tcbench: {msg}");
    std::process::exit(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("help");

    if let Err(e) = knobs::init_from_env() {
        eprintln!("tcbench: {e}");
        return ExitCode::from(2);
    }
    let opts = Options::parse(&args[2.min(args.len())..]);
    // What the arguments alone refute is refused here, before a thread pool is
    // built and before anything is printed: a `--family` entry that names no
    // declared case must not leave a shorter grid measuring successfully, an
    // empty selection and `--reps 0` must not build a pool for nothing.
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
                "usage: tcbench <run|verify|info> [options]\n\
                 \n\
                 options:\n\
                 \x20 --threads <n>     host/provider thread budget (default 1)\n\
                 \x20 --size <MiB>      tensor size target for TCCG sizing (default 200)\n\
                 \x20 --n <spec>        declared size spec, echoed into the census; for\n\
                 \x20                   tcbench it is the tensor-size target in MiB, so\n\
                 \x20                   --n 16 behaves like --size 16 (default empty)\n\
                 \x20 --reps <n>        timed repetitions per measurement (default 5)\n\
                 \x20 --prime-ms <n>    untimed time-based priming per arm, per engine (default 1500)\n\
                 \x20 --dtype <list>    comma separated: f32,f64,c32,c64 (default all)\n\
                 \x20 --case <substr>   only cases whose name contains this\n\
                 \x20 --family <list>   comma separated exact case ids (default all),\n\
                 \x20                   intersected with --case\n\
                 \x20 --batch <list>    comma separated declared batch values; this\n\
                 \x20                   corpus has unit batch, so every value must be 1\n\
                 \x20 --regime <label>  regime label echoed into the evidence (default\n\
                 \x20                   `default`)\n\
                 \x20 --engines <list>  comma separated, default all of:\n\
                 \x20                   plan,packed   (this library)\n\
                 \x20                   ttgt,tblis     (optional external baselines)\n\
                 \x20 --rows <list>     comma separated engine rows to run, in order\n\
                 \x20                   (default the declared engine list), intersected\n\
                 \x20                   with --engines\n\
                 \x20 --rotate-rows <k> rotate the engine execution order by k positions\n\
                 \x20                   (default 0); the reported row name is unchanged\n\
                 \x20 --statistic <s>   best|median of the per-call samples (default best)\n\
                 \x20 --csv <path>      also write machine-readable results\n\
                 \x20 --census-csv <p>  also write the declared-cell census\n\
                 \x20 --stress <mode>   none|ragged|padded: perturb TCCG extents/layouts\n\
                 \x20                   so the block-scatter gather path is exercised\n\
                 \x20 --permute <mode>  axis-order families: none|reverse|grouped|\n\
                 \x20                   canonical|interleaved|all (default none). With\n\
                 \x20                   it, a bare --family case name selects every\n\
                 \x20                   variant the mode declares for that case.\n\
                 \x20                   Without it, a --family entry is an exact id:\n\
                 \x20                   the base cell, or one variant by its\n\
                 \x20                   case@tag (which implies permute all).\n"
            );
            ExitCode::FAILURE
        }
    }
}

/// Parsed command line.
pub struct Options {
    pub size_mib: f64,
    /// The declared size spec, echoed verbatim into the census. `--n`'s value;
    /// empty when the flag was not given.
    pub n_spec: String,
    pub reps: usize,
    /// Untimed priming per arm, in milliseconds. Time-based rather than a call
    /// count: see [`engines::timed`].
    pub prime_ms: u64,
    pub dtypes: Vec<String>,
    pub case_filter: Option<String>,
    /// Exact case-id filter, intersected with `case_filter`.
    pub families: Vec<String>,
    /// The engine rows to measure, in the order `--rows`/`--engines` gave them.
    /// Rotation is applied only to execution order, not to the reported order.
    pub engines: Vec<String>,
    /// How far to rotate [`Options::exec_order`] by.
    pub rotate: usize,
    pub statistic: Statistic,
    /// The run's regime label, echoed into the evidence.
    pub regime: String,
    /// The effective unit batch, echoed into the evidence.
    pub batch: String,
    pub csv: Option<String>,
    pub census_csv: Option<String>,
    pub stress: corpus::Stress,
    /// The axis-order families `--permute` gave, `None` when the flag is
    /// absent. What a run expands is [`Options::effective_permute`], which
    /// tells the two apart.
    pub permute: corpus::Permute,
    /// Whether `--permute` was on the command line. Given, it is obeyed as
    /// written, `none` included; absent, a tagged `--family`/`--case` entry
    /// implies `all`, and then a bare case name is its base cell rather than
    /// the whole family.
    pub permute_explicit: bool,
}

impl Options {
    fn parse(args: &[String]) -> Options {
        let mut o = Options {
            size_mib: 200.0,
            n_spec: String::new(),
            reps: 5,
            prime_ms: 1500,
            dtypes: vec!["f32".into(), "f64".into(), "c32".into(), "c64".into()],
            case_filter: None,
            families: Vec::new(),
            engines: crate::engines::run::ENGINE_ORDER
                .iter()
                .map(|s| s.to_string())
                .collect(),
            rotate: 0,
            statistic: Statistic::Best,
            regime: "default".into(),
            batch: "1".into(),
            csv: None,
            census_csv: None,
            stress: corpus::Stress::None,
            permute: corpus::Permute::None,
            permute_explicit: false,
        };
        let mut rows: Vec<String> = Vec::new();
        let mut size_arg: Option<f64> = None;
        let mut n_arg: Option<f64> = None;
        let mut engines_explicit = false;
        let mut i = 0;
        while i < args.len() {
            let next = |i: usize| args.get(i + 1).cloned().unwrap_or_default();
            match args[i].as_str() {
                "--threads" => i += 1, // validated by BenchThreads
                "--size" => {
                    size_arg = Some(next(i).parse().unwrap_or(200.0));
                    i += 1;
                }
                "--n" => {
                    let v = next(i);
                    n_arg = Some(v.parse().unwrap_or_else(|_| {
                        die(&format!(
                            "--n {v:?}: for tcbench the declared spec is the tensor-size \
                             target in MiB, so it must be a number"
                        ))
                    }));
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
                    o.dtypes = next(i).split(',').map(|s| s.to_string()).collect();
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
                        die(&format!(
                            "--batch {v:?}: this corpus has unit batch; every value must be 1"
                        ));
                    }
                    i += 1;
                }
                "--regime" => {
                    o.regime = next(i);
                    i += 1;
                }
                "--engines" => {
                    engines_explicit = true;
                    // The old flag keeps its exact parsing: `.split(',')` with no
                    // filtering, so a trailing comma is still an error.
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
                    o.stress = corpus::Stress::parse(&next(i)).unwrap_or_else(|| {
                        eprintln!("unknown --stress value; expected none|ragged|padded");
                        std::process::exit(2)
                    });
                    i += 1;
                }
                "--permute" => {
                    let v = next(i);
                    o.permute = corpus::Permute::parse(&v).unwrap_or_else(|| {
                        die(&format!(
                            "--permute {v:?}: expected none|reverse|grouped|canonical|\
                             interleaved|all"
                        ))
                    });
                    o.permute_explicit = true;
                    i += 1;
                }
                other => {
                    eprintln!("unknown option {other}");
                    std::process::exit(2);
                }
            }
            i += 1;
        }
        // `--n` and `--size` name the same knob; two disagreeing values are a
        // caller error rather than a last-flag-wins surprise.
        o.size_mib = match (n_arg, size_arg) {
            (Some(n), Some(sz)) if n != sz => die(&format!(
                "--n {n} conflicts with --size {sz} MiB; they name the same target"
            )),
            (Some(n), _) => n,
            (None, Some(sz)) => sz,
            (None, None) => 200.0,
        };
        // Fail closed. A requested arm this binary was not built with produces no
        // rows at all, and a run that measures nothing else still exits successfully,
        // which would let a caller publish a cell with an arm silently missing.
        let supported = crate::engines::run::ENGINE_ORDER;
        for value in rows.iter().chain(o.engines.iter()) {
            if !supported.contains(&value.as_str()) {
                die(&format!(
                    "unknown or unavailable engine {value:?}; this binary has {} \
                     (baselines are cargo features: `--features tblis` adds tblis, \
                     `--features blas` adds ttgt)",
                    supported.join(",")
                ));
            }
        }
        // `--rows` selects and orders the declared rows; `--engines` keeps
        // working as a filter on top of them.
        if !rows.is_empty() {
            o.engines = if engines_explicit {
                rows.into_iter().filter(|e| o.engines.contains(e)).collect()
            } else {
                rows
            };
        }
        o
    }

    pub fn wants(&self, dtype: &str) -> bool {
        self.dtypes.iter().any(|d| d == dtype)
    }
    pub fn engine(&self, name: &str) -> bool {
        self.engines.iter().any(|e| e == name)
    }
    /// Whether `--case`/`--family` select this case id. A `--family` entry is
    /// read by [`layout::family_selects`]: an exact id (the bare case name is
    /// the base cell, `case@tag` one variant), or the bare case name for every
    /// variant of the mode once `--permute` was given. `--case` is a substring
    /// of the tagged id, which contains the base name.
    pub fn case_selected(&self, base: &str, id: &str) -> bool {
        if !self.families.is_empty()
            && !self
                .families
                .iter()
                .any(|f| layout::family_selects(f, base, id, self.permute_explicit))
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

    /// The error for the `--family` entries that select no declared case: see
    /// [`layout::family_selects`] for what an entry selects. `None` when every
    /// entry selects something.
    ///
    /// The shared `run` and `verify` only filter, so a mistyped id beside a
    /// valid one leaves a smaller grid that still measures and exits
    /// successfully. The campaign recorder passes a suite's families here, so
    /// a family that cannot be found has to stop the run, not shorten it.
    pub fn unmatched_family_error(&self) -> Option<String> {
        let mode = self.effective_permute();
        // Against the whole declaration, not the `--case` intersection: an
        // entry that names a case the substring filter then removes is the
        // documented intersection, and an empty grid is already refused.
        let unmatched = layout::unmatched_families(
            &self.families,
            &corpus::declared_cases(mode),
            self.permute_explicit,
        );
        (!unmatched.is_empty()).then(|| {
            let mut msg = format!(
                "tcbench: --family names no declared case under permute={}: {}",
                mode.name(),
                unmatched.join(", ")
            );
            // The refusal whose reason is not in the entry: `none` declares the
            // base order alone, so no tag can exist under it.
            if self.permute_explicit
                && self.permute == corpus::Permute::None
                && unmatched.iter().any(|f| f.contains('@'))
            {
                msg.push_str(
                    "; an explicit --permute none declares the base order only: name a mode \
                     that declares the variant, or drop the flag, which a tagged entry sets \
                     to all",
                );
            }
            msg
        })
    }

    /// The declared cases the selection keeps, in the grid's order: the list
    /// `run` and `verify` work on.
    pub fn selected_cases(&self) -> Vec<corpus::Declared> {
        corpus::declared_cases(self.effective_permute())
            .into_iter()
            .filter(|d| self.case_selected(d.case.name, &d.id()))
            .collect()
    }

    /// The error for a selection that names no declared case at all; `None`
    /// when the selection has a case, or asked for none. Every `--family` entry
    /// has been checked against the declaration by then, so what is left is
    /// `--case` removing every case the entries named.
    pub fn empty_selection_error(&self) -> Option<String> {
        let asked = !self.families.is_empty() || self.case_filter.is_some();
        (asked && self.selected_cases().is_empty()).then(|| {
            format!(
                "tcbench: --family/--case selects no declared case; name a case, a case@tag \
                 variant that permute={} declares, or, with --permute <mode>, a case for all \
                 its variants",
                self.effective_permute().name()
            )
        })
    }

    /// Why `cmd` must not start, when the arguments alone say so; `None` when
    /// it may. `main` asks before a thread pool is built and before anything
    /// is printed. `info` selects nothing and is never refused. In this order: a `--family` entry that names no declared case, then
    /// `run --reps 0`, then a selection that names no case.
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

    /// The families a run expands: what `--permute` gave, `none` included.
    /// Without the flag, a `--family`/`--case` value that names an exact
    /// `case@tag` variant implies `all`, because the campaign recorder never
    /// passes the layout flag: the suite's family ids are the declared
    /// variants.
    pub fn effective_permute(&self) -> corpus::Permute {
        if self.permute_explicit {
            return self.permute;
        }
        let tagged = self.families.iter().any(|f| f.contains('@'))
            || self.case_filter.as_deref().is_some_and(|f| f.contains('@'));
        if tagged {
            corpus::Permute::All
        } else {
            corpus::Permute::None
        }
    }
    /// The engine rows in the order the run executes them: the reported order
    /// rotated by `--rotate-rows`. Names are unchanged; only the schedule moves.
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
        self.size_mib * 1024.0 * 1024.0
    }
}

/// A comma-separated flag value, dropping empty entries so a trailing comma is
/// not a phantom filter.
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
    use crate::engines::run::ratio_table;
    use crate::report::{Results, Row};

    fn opts(args: &[&str]) -> Options {
        Options::parse(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    /// The ids of the selected grid ([`Options::selected_cases`]), in grid
    /// order.
    fn selected_ids(o: &Options) -> Vec<String> {
        o.selected_cases().into_iter().map(|d| d.id()).collect()
    }

    /// The ids of [`selected_ids`] as a set, when cases of more than one group
    /// are named and the corpus order is not what is under test.
    fn selected_set(o: &Options) -> Vec<String> {
        let mut ids = selected_ids(o);
        ids.sort();
        ids
    }

    /// How many variants `mode` declares for `case`, the base one included.
    fn variant_count(case: &str, mode: corpus::Permute) -> usize {
        corpus::corpus()
            .iter()
            .find(|c| c.name == case)
            .map_or(0, |c| layout::variants(c, mode).len())
    }

    #[test]
    fn without_the_flag_a_family_entry_is_an_exact_id() {
        // A tagged entry implies `all`, so the variant exists; the bare name
        // beside it is still the base cell, and two entries are two cells.
        let o = opts(&["--family", "ij-ik-kj,ij-ik-kj@A=ik;B=jk;C=ij"]);
        assert_eq!(o.effective_permute(), corpus::Permute::All);
        assert_eq!(selected_ids(&o), ["ij-ik-kj", "ij-ik-kj@A=ik;B=jk;C=ij"]);
        // Two tags are two cells, not the case's whole family.
        let o = opts(&[
            "--family",
            "ij-ik-kj@A=ki;B=jk;C=ji,ij-ik-kj@A=ik;B=jk;C=ij",
        ]);
        assert_eq!(selected_ids(&o).len(), 2);
        // A bare name on its own is the base cell, under the default `none`.
        let o = opts(&["--family", "ij-ik-kj"]);
        assert_eq!(o.effective_permute(), corpus::Permute::None);
        assert_eq!(selected_ids(&o), ["ij-ik-kj"]);
        // No `--family` at all is the whole grid, and never an error.
        assert!(opts(&[]).unmatched_family_error().is_none());
    }

    #[test]
    fn an_explicit_mode_makes_a_bare_name_the_whole_family() {
        for name in ["reverse", "grouped", "canonical", "interleaved", "all"] {
            let mode = corpus::Permute::parse(name).expect("a declared mode");
            let o = opts(&["--permute", mode.name(), "--family", "ij-ik-kj"]);
            assert_eq!(o.effective_permute(), mode);
            let grid = o.selected_cases();
            assert_eq!(
                grid.len(),
                variant_count("ij-ik-kj", mode),
                "{}",
                mode.name()
            );
            assert!(
                grid.iter().all(|d| d.case.name == "ij-ik-kj"),
                "{}",
                mode.name()
            );
        }
        // Pinned: the `all` grid of `ij-ik-kj`.
        let o = opts(&["--permute", "all", "--family", "ij-ik-kj"]);
        assert_eq!(selected_ids(&o).len(), 8);
        // A tagged entry beside the bare name is one of those cells already.
        let o = opts(&[
            "--permute",
            "all",
            "--family",
            "ij-ik-kj,ij-ik-kj@A=ik;B=jk;C=ij",
        ]);
        assert_eq!(selected_ids(&o).len(), 8);
        // A tagged entry alone stays that one cell.
        let o = opts(&["--permute", "all", "--family", "ij-ik-kj@A=ik;B=jk;C=ij"]);
        assert_eq!(selected_ids(&o), ["ij-ik-kj@A=ik;B=jk;C=ij"]);
    }

    #[test]
    fn an_explicit_permute_none_is_obeyed() {
        // The flag is the caller's, `none` included: a tagged entry does not
        // flip it to `all`. It names no cell under `none`, so it is refused.
        let o = opts(&["--permute", "none", "--family", "ij-ik-kj@A=ki;B=jk;C=ji"]);
        assert_eq!(o.effective_permute(), corpus::Permute::None);
        let msg = o
            .unmatched_family_error()
            .expect("the tag names no cell under none");
        assert!(
            msg.starts_with("tcbench: --family names no declared case under permute=none"),
            "{msg}"
        );
        assert!(msg.contains("ij-ik-kj@A=ki;B=jk;C=ji"), "{msg}");
        assert_eq!(
            msg.matches('@').count(),
            1,
            "only the unmatched tag is named: {msg}"
        );
        // Bare names are base cells under it, as they are without the flag.
        let o = opts(&["--permute", "none", "--family", "ij-ik-kj,ijkl-imjn-lnkm"]);
        assert_eq!(selected_set(&o), ["ij-ik-kj", "ijkl-imjn-lnkm"]);
        assert!(o.unmatched_family_error().is_none());
    }

    #[test]
    fn a_family_entry_that_names_no_variant_is_an_error() {
        // A mistyped tag beside valid entries must not leave a shorter grid,
        // and must not change what the valid entries select.
        let o = opts(&[
            "--family",
            "ij-ik-kj,ij-ik-kj@A=ik;B=jk;C=ij,ij-ik-kj@A=ik;B=kj;C=xy",
        ]);
        assert_eq!(
            selected_ids(&o),
            ["ij-ik-kj", "ij-ik-kj@A=ik;B=jk;C=ij"],
            "the mistyped tag selects none of them"
        );
        let msg = o
            .unmatched_family_error()
            .expect("the mistyped tag is reported");
        assert!(msg.contains("ij-ik-kj@A=ik;B=kj;C=xy"), "{msg}");
        assert!(msg.contains("permute=all"), "{msg}");
        assert_eq!(
            msg.matches('@').count(),
            1,
            "only the unmatched tag is named: {msg}"
        );
        // Another case's real order names nothing here; its own case declares
        // it.
        let o = opts(&[
            "--permute",
            "grouped",
            "--family",
            "ij-ik-kj@A=ijmn;B=nmlk;C=ijkl",
        ]);
        assert!(o.unmatched_family_error().is_some());
        let o = opts(&[
            "--permute",
            "grouped",
            "--family",
            "ijkl-imjn-lnkm@A=ijmn;B=nmlk;C=ijkl",
        ]);
        assert!(o.unmatched_family_error().is_none());
        // A case id that is not in the corpus is refused like a mistyped tag.
        assert!(opts(&["--family", "ij-ik-jk"])
            .unmatched_family_error()
            .is_some());
        // A family the `--case` substring then removes is the documented
        // intersection, not an unknown id: the empty grid is what gets refused.
        let o = opts(&["--family", "ij-ik-kj", "--case", "abrs"]);
        assert!(o.selected_cases().is_empty());
        assert!(o.unmatched_family_error().is_none());
        let msg = o
            .empty_selection_error()
            .expect("the empty grid is refused");
        assert!(
            msg.starts_with("tcbench: --family/--case selects no declared case"),
            "{msg}"
        );
    }

    #[test]
    fn an_empty_selection_and_reps_zero_are_argument_errors() {
        // `--case` that removes every case: refused for `run` and `verify`.
        let o = opts(&["--case", "no-such-case"]);
        assert!(o.selected_cases().is_empty());
        for cmd in ["run", "verify"] {
            let msg = o
                .argument_error(cmd)
                .unwrap_or_else(|| panic!("{cmd} refuses the empty selection"));
            assert!(
                msg.starts_with(
                    "tcbench: --family/--case selects no declared case; name a case, a case@tag"
                ),
                "{cmd}: {msg}"
            );
        }
        // Nothing asked for is the whole grid, never an error; a selection with
        // a case is fine.
        for args in [&[] as &[&str], &["--family", "ij-ik-kj"] as &[&str]] {
            let o = opts(args);
            assert!(o.empty_selection_error().is_none(), "{args:?}");
            assert!(!o.selected_cases().is_empty(), "{args:?}");
        }
        // `--reps 0` refuses `run`, under the binary's name, and not `verify`,
        // which does not time.
        let o = opts(&["--reps", "0"]);
        let msg = o.argument_error("run").expect("`run --reps 0` is refused");
        assert!(
            msg.starts_with("tcbench: --reps 0 leaves nothing to time"),
            "{msg}"
        );
        assert!(o.argument_error("verify").is_none());
        // The order when more than one applies: the unmatched entry first, as
        // before; then `--reps 0`; the empty selection last.
        let o = opts(&["--reps", "0", "--family", "ij-ik-jk"]);
        assert!(
            o.argument_error("run")
                .unwrap()
                .starts_with("tcbench: --family names no declared case"),
            "the unmatched entry is named before --reps 0"
        );
        let o = opts(&["--reps", "0", "--case", "no-such-case"]);
        let msg = o
            .argument_error("run")
            .expect("`run --reps 0` with nothing selected is refused");
        assert!(
            msg.contains("--reps 0"),
            "`--reps 0` is named before the empty selection: {msg}"
        );
        assert!(o
            .argument_error("verify")
            .unwrap()
            .starts_with("tcbench: --family/--case selects no declared case"));
        // `info` selects nothing, so it is never refused.
        for args in [
            &["--case", "no-such-case"][..],
            &["--family", "ij-ik-jk"][..],
            &["--reps", "0"][..],
        ] {
            assert!(opts(args).argument_error("info").is_none(), "{args:?}");
            assert!(opts(args).argument_error("help").is_none(), "{args:?}");
        }
    }

    /// A timed row of `gflops` for `engine` on the cell `id`.
    fn row(id: &str, dtype: &str, engine: &str, gflops: f64) -> Row {
        Row {
            case: id.to_string(),
            base_case: id.split('@').next().unwrap_or(id).to_string(),
            layout: "base".to_string(),
            dtype: dtype.to_string(),
            engine: engine.to_string(),
            threads: 1,
            m: 2,
            n: 2,
            k: 2,
            macs: 8,
            secs: 1.0,
            spread: 0.0,
            prepare_s: 0.0,
            gflops,
            reg_a: 0.0,
            reg_b: 0.0,
            notes: String::new(),
            samples: vec![1.0],
        }
    }

    /// The base cells of the named cases, in corpus order.
    fn base_cells(cases: &[&str]) -> Vec<corpus::Declared> {
        corpus::declared_cases(corpus::Permute::None)
            .into_iter()
            .filter(|d| cases.contains(&d.case.name))
            .collect()
    }

    /// The trimmed cells of one rendered table line.
    fn cells(line: &str) -> Vec<String> {
        line.split('|').map(|c| c.trim().to_string()).collect()
    }

    #[test]
    fn every_ratio_table_line_has_a_cell_per_column() {
        let declared = base_cells(&["ij-ik-kj", "ijkl-imjn-lnkm"]);
        // plan has both dtypes on both cases; packed on one case only, so its
        // other cell is a blank and its mean has one sample.
        let results = Results {
            rows: vec![
                row("ij-ik-kj", "f64", "plan", 100.0),
                row("ij-ik-kj", "c64", "plan", 150.0),
                row("ij-ik-kj", "f64", "packed", 50.0),
                row("ij-ik-kj", "c64", "packed", 100.0),
                row("ijkl-imjn-lnkm", "f64", "plan", 200.0),
                row("ijkl-imjn-lnkm", "c64", "plan", 300.0),
            ],
            ..Results::default()
        };
        let t = ratio_table(
            &results,
            &opts(&["--engines", "plan,packed"]),
            &declared,
            "f64",
            "c64",
        )
        .expect("there is a row to show");
        let rendered = t.render();
        let lines: Vec<&str> = rendered.lines().collect();
        // The header, the rule, two case rows and the mean row.
        assert_eq!(lines.len(), 5, "{rendered}");
        assert!(
            lines[1].chars().all(|c| c == '-' || c == '+'),
            "the rule: {}",
            lines[1]
        );
        for line in [lines[0], lines[2], lines[3], lines[4]] {
            assert_eq!(line.split('|').count(), 4, "a cell per column: {line}");
        }
        assert_eq!(
            cells(lines[0]),
            ["case", "layout", "plan c64/f64", "packed c64/f64"]
        );
        assert_eq!(cells(lines[2]), ["ij-ik-kj", "base", "1.500", "2.000"]);
        assert_eq!(cells(lines[3]), ["ijkl-imjn-lnkm", "base", "1.500", "-"]);
        assert_eq!(cells(lines[4]), ["MEAN", "-", "1.500", "2.000"]);
    }

    #[test]
    fn the_ratio_table_is_empty_without_a_ratio_to_show() {
        let declared = base_cells(&["ij-ik-kj"]);
        let plan = opts(&["--engines", "plan"]);
        let results = Results::default();
        assert!(ratio_table(&results, &plan, &declared, "f64", "c64").is_none());
        // A real arm without its complex one is no ratio.
        let results = Results {
            rows: vec![row("ij-ik-kj", "f64", "plan", 1.0)],
            ..Results::default()
        };
        assert!(ratio_table(&results, &plan, &declared, "f64", "c64").is_none());
        // An engine that produced no row is not a column.
        let results = Results {
            rows: vec![
                row("ij-ik-kj", "f64", "plan", 1.0),
                row("ij-ik-kj", "c64", "plan", 2.0),
            ],
            ..Results::default()
        };
        let t = ratio_table(
            &results,
            &opts(&["--engines", "plan,packed"]),
            &declared,
            "f64",
            "c64",
        )
        .expect("plan has a ratio");
        let rendered = t.render();
        let header = rendered.lines().next().expect("a header");
        assert_eq!(cells(header).len(), 3);
    }

    /// One complex cell of the corpus at one-MiB tensors, run once per engine
    /// without priming: the smallest run of the fixed-corpus path.
    fn one_case(args: &[&str]) -> (Options, corpus::Sized) {
        let mut all = vec![
            "--size",
            "1",
            "--reps",
            "1",
            "--prime-ms",
            "0",
            "--dtype",
            "c64",
        ];
        all.extend(args);
        let o = opts(&all);
        let declared = o.selected_cases();
        assert_eq!(declared.len(), 1, "one cell is selected");
        let s = corpus::size_variant(
            &declared[0].case,
            o.tensor_bytes(),
            o.stress,
            &declared[0].order,
        );
        (o, s)
    }

    #[test]
    fn run_case_names_its_rows_like_the_grid_and_marks_the_census() {
        use crate::engines::run::run_case;
        let (o, s) = one_case(&["--engines", "plan", "--family", "ij-ik-kj"]);
        let declared = o.selected_cases();
        let mut results = Results::default();
        let mut census = crate::report::Census::declared(
            &o.regime,
            &o.n_spec,
            &o.batch,
            1,
            &declared,
            &o.dtypes,
            &o.exec_order(),
        );
        tcontract_bench::threads::BenchThreads::new(1, |_| ()).with_exec(|exec, _| {
            run_case::<num_complex::Complex<f64>>(&s, &o, exec, &mut results, Some(&mut census));
        });
        let engines = o.exec_order();
        assert_eq!(results.rows.len(), engines.len());
        for (row, engine) in results.rows.iter().zip(&engines) {
            assert_eq!(row.case, s.case_id());
            assert_eq!(row.base_case, s.case.name);
            assert_eq!(row.layout, s.layout_name());
            assert_eq!(row.dtype, "c64");
            assert_eq!(row.engine, *engine);
            assert_eq!(row.samples.len(), 1);
            assert_eq!((row.m, row.n, row.k), s.mnk());
            assert_eq!(row.macs, s.macs());
            assert!(!row.notes.contains("MISMATCH"), "{}", row.notes);
        }
        let path = std::env::temp_dir().join(format!("tcbench-census-{}.csv", std::process::id()));
        census
            .write_csv(path.to_str().unwrap())
            .expect("the census CSV");
        let text = std::fs::read_to_string(&path).expect("the census CSV");
        let _ = std::fs::remove_file(&path);
        let cells: Vec<&str> = text.lines().skip(1).collect();
        assert_eq!(cells.len(), engines.len());
        for line in cells {
            assert!(line.contains(&format!(",{},c64,", s.case_id())), "{line}");
            assert!(line.ends_with(",ok,"), "{line}");
        }
    }

    #[test]
    fn run_case_is_the_engine_loop_on_the_operands_it_samples() {
        use crate::engines::run::{run_case, run_operands_into, sample_operands};
        use crate::engines::Inputs;
        type C = num_complex::Complex<f64>;
        let (o, s) = one_case(&["--engines", "plan", "--family", "ij-ik-kj"]);
        // The operands are the same every time, and the output starts at zero.
        let (a, b, mut d) = sample_operands::<C>(&s);
        let (a2, b2, _) = sample_operands::<C>(&s);
        assert_eq!(a, a2);
        assert_eq!(b, b2);
        assert_eq!(
            (a.len(), b.len(), d.len()),
            (s.elems_a(), s.elems_b(), s.elems_c())
        );
        assert!(a.iter().any(|v| v.norm_sqr() > 0.0));
        assert!(b.iter().any(|v| v.norm_sqr() > 0.0));
        assert!(a != b, "A and B are sampled in turn");
        assert!(d.iter().all(|v| v.norm_sqr() == 0.0));

        let mut results = Results::default();
        let given = tcontract_bench::threads::BenchThreads::new(1, |_| ()).with_exec(|exec, _| {
            run_case::<C>(&s, &o, exec, &mut results, None);
            let inputs = Inputs {
                a: &a,
                b: &b,
                conj_a: false,
                conj_b: false,
                recorded: None,
                allowance: None,
            };
            run_operands_into::<C>(&s, &o, exec, &inputs, None, &mut d)
        });
        // The caller's view: nothing kept, the one arm wrote it, where it is.
        assert!(given.outputs.is_empty());
        assert_eq!(given.rows.len(), 1);
        assert_eq!(given.written.len(), 1);
        assert_eq!(given.written[0].1, d.as_ptr() as usize);
        assert!(
            d.iter().any(|v| v.norm_sqr() > 0.0),
            "the arm wrote the view"
        );
        // The same row, name for name and note for note: one loop.
        assert_eq!(results.rows.len(), 1);
        let (sampled, own) = (&results.rows[0], &given.rows[0]);
        for (what, sampled, own) in [
            ("case", sampled.case.as_str(), own.case.as_str()),
            (
                "base_case",
                sampled.base_case.as_str(),
                own.base_case.as_str(),
            ),
            ("layout", sampled.layout.as_str(), own.layout.as_str()),
            ("dtype", sampled.dtype.as_str(), own.dtype.as_str()),
            ("engine", sampled.engine.as_str(), own.engine.as_str()),
            ("notes", sampled.notes.as_str(), own.notes.as_str()),
        ] {
            assert_eq!(sampled, own, "{what}");
        }
        assert_eq!(
            (sampled.m, sampled.n, sampled.k, sampled.macs),
            (own.m, own.n, own.k, own.macs)
        );
    }
}
