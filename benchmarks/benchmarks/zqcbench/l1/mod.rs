//! The manifest-driven ZQCBench path through this binary's engines.
//!
//! Every row runs on the tensors the seed generator makes from the row's
//! scope tables at the mesh the manifest names. They end in the same
//! [`crate::corpus::Sized`] and the same engine arms
//! ([`crate::engines::run::run_operands`]), so an engine sees the shapes,
//! labels and strides the row names. The operands the application recorded
//! and the evidence behind the corpus's rows are external evidence the
//! corpus repository owns; this harness reads the runtime manifest, the
//! golden fixture, the record the manifest's `momentum.record` binds, and
//! the generator contract, and nothing else of the corpus.
//!
//! - `verify`: correctness over the manifest rows, and the timing-v2 census.
//! - `run`: one timed canonical call per selected manifest row.
//! - `seed-accept`: the generator against its golden fixture, the manifest's
//!   accepted counts, and the record against the binding of the manifest.
//! - `seed-gen`: one tensor at caller extents, with its throughput and peak
//!   memory.
//!
//! Tier 1 is the routine default. An ordinary tier-2 reference shape runs at
//! reference extents under explicit `--tiers 2`, including a layout or applicable
//! dtype diagnostic, where the operand footprint guard permits it. A plan-only
//! reference row never runs; an explicit non-legacy extent diagnostic may instead
//! exercise its abstract manifest equation at transformed extents. A row whose
//! tensors do not fit its equation is listed with that reason and not generated.

pub mod call;
#[cfg(test)]
pub mod conditions;
pub mod control;
pub mod gen;
pub mod run;
pub mod verify;

use std::path::PathBuf;
use std::process::ExitCode;

use tcontract_bench::seed::generator::DType;
use tcontract_bench::seed::manifest::SeedManifest;
use tcontract_bench::seed::static_corpus::{CORPUS_SOURCE_COMMIT, CORPUS_SOURCE_SHA256};
use tcontract_exec::Exec;

use crate::{die, Options, Statistic, ENGINE_ORDER};
use control::Control;

/// A correctness check or engine execution failed.
pub const FAILED: u8 = 1;
/// A selected diagnostic was refused or no selected diagnostic executed.
pub const INCOMPLETE: u8 = 3;

/// The options of the standard and experimental ZQCBench commands.
pub struct SeedOptions {
    /// What the engines are asked: repetitions, priming, statistic, engines.
    pub bench: Options,
    /// Manifest rows for experimental `seed-*`; standard commands select all rows
    /// in their tiers and read engines from `bench.engines` instead.
    pub rows: Vec<String>,
    /// The tiers a row may run at (`--tiers`, 1 by default).
    pub tiers: Vec<u8>,
    /// Operand footprint guard: logical A+B+C. Non-control/legacy reference caps
    /// use canonical c64 numbers; new controls use the selected storage width.
    /// It limits neither planner scratch nor peak process RSS.
    pub max_gib: f64,
    /// `--base-seed`: the manifest's default when `None`.
    pub base_seed: Option<u64>,
    /// The explicit L2 diagnostic; `--l2 FACTOR` is its compatibility frontend.
    pub control: Option<Control>,
    pub csv: Option<PathBuf>,
    pub threads: usize,
    /// `--tensor ID`: the tensor `seed-gen` generates.
    pub tensor: Option<String>,
    /// `--extents`: caller extents for `seed-gen`; empty for the reference.
    pub extents: Vec<u64>,
    /// `--layout`: the axes slowest first, for `seed-gen`; empty is
    /// row-major.
    pub layout: Vec<usize>,
    /// `--dtype`: the storage `seed-gen` generates into.
    pub dtype: DType,
    /// `--call name=k, ...`: the k-points of the names of a realized call's
    /// metadata; a name not given is the Gamma point.
    pub call: Vec<(String, u64)>,
}

impl SeedOptions {
    fn parse(args: &[String], threads: usize) -> SeedOptions {
        Self::parse_mode(args, threads, false)
    }

    fn parse_mode(args: &[String], threads: usize, standard: bool) -> SeedOptions {
        let mut o = SeedOptions {
            bench: base_options(),
            rows: Vec::new(),
            tiers: vec![1],
            max_gib: 2.0,
            base_seed: None,
            control: None,
            csv: None,
            threads,
            tensor: None,
            extents: Vec::new(),
            layout: Vec::new(),
            dtype: DType::C128,
            call: Vec::new(),
        };
        let mut pending_base = None;
        let mut i = 0;
        while i < args.len() {
            let next = |i: usize| args.get(i + 1).cloned().unwrap_or_default();
            let whole = |what: &str, text: String| -> u64 {
                text.trim()
                    .parse()
                    .unwrap_or_else(|_| die(&format!("{what} {text:?}: expected a whole number")))
            };
            let number = |what: &str, text: String| -> f64 {
                text.trim()
                    .parse()
                    .unwrap_or_else(|_| die(&format!("{what} {text:?}: expected a number")))
            };
            match args[i].as_str() {
                // Read by the thread configuration before the command runs.
                "--threads" => i += 1,
                "--n" => {
                    let v = next(i);
                    if v.split(',').any(|n| n.trim() != "1") {
                        die("--n is the identity sentinel 1 for the seed corpus");
                    }
                    o.bench.n_spec = v;
                    i += 1;
                }
                "--batch" => {
                    let v = next(i);
                    if v.split(',').any(|b| b.trim() != "1") {
                        die("--batch is the identity sentinel 1 for the seed corpus");
                    }
                    o.bench.batch = v;
                    i += 1;
                }
                "--regime" => {
                    o.bench.regime = next(i);
                    i += 1;
                }
                "--case" => {
                    o.bench.case_filter = Some(next(i));
                    i += 1;
                }
                "--family" => {
                    o.bench.families = split_list(&next(i));
                    i += 1;
                }
                "--census-csv" => {
                    o.bench.census_csv = Some(next(i));
                    i += 1;
                }
                "--stress" => {
                    let v = next(i);
                    if v != "none" {
                        die("--stress must be none for the seed corpus");
                    }
                    i += 1;
                }
                "--size" => die("the seed corpus's extents come from its manifest, not --size"),
                // campaign-toolkit record_run.py passes engines as --rows.
                // Keep that alias; new L2 callers and documentation use --engines.
                "--rows" if standard => {
                    o.bench.engines = split_list(&next(i));
                    i += 1;
                }
                "--rows" => {
                    o.rows = split_list(&next(i));
                    i += 1;
                }
                "--tiers" => {
                    o.tiers = split_list(&next(i))
                        .into_iter()
                        .map(|t| match t.as_str() {
                            "1" => 1,
                            "2" => 2,
                            _ => die(&format!("--tiers {t:?}: expected 1, 2 or 1,2")),
                        })
                        .collect();
                    if o.tiers.is_empty() {
                        die("--tiers names no tier");
                    }
                    i += 1;
                }
                "--max-gib" => {
                    o.max_gib = number("--max-gib", next(i));
                    i += 1;
                }
                "--base-seed" => {
                    o.base_seed = Some(whole("--base-seed", next(i)));
                    i += 1;
                }
                "--call" => {
                    o.call = split_list(&next(i))
                        .into_iter()
                        .map(|given| {
                            let (name, value) = given.split_once('=').unwrap_or_else(|| {
                                die(&format!("--call {given:?}: expected name=k"))
                            });
                            let named = |c: char| c.is_ascii_alphanumeric() || c == '_';
                            if name.is_empty()
                                || name.starts_with(|c: char| c.is_ascii_digit())
                                || !name.chars().all(named)
                            {
                                die(&format!("--call {given:?}: {name:?} is not a name"));
                            }
                            (name.to_string(), whole("--call", value.to_string()))
                        })
                        .collect();
                    i += 1;
                }
                "--l2" => {
                    if o.control.is_some() {
                        die("--l2 and --control are mutually exclusive and may be named only once");
                    }
                    o.control = Some(Control::legacy(number("--l2", next(i))));
                    i += 1;
                }
                "--control" if standard => {
                    if o.control.is_some() {
                        die("--l2 and --control are mutually exclusive and may be named only once");
                    }
                    let value = next(i);
                    o.control = Some(
                        Control::parse(&value)
                            .unwrap_or_else(|error| die(&format!("--control {value:?}: {error}"))),
                    );
                    i += 1;
                }
                "--base" if standard => {
                    if pending_base.is_some() {
                        die("--base may be named only once");
                    }
                    let value = next(i);
                    pending_base = Some(
                        Control::parse_base(&value)
                            .unwrap_or_else(|error| die(&format!("--base {value:?}: {error}"))),
                    );
                    i += 1;
                }
                "--csv" => {
                    o.csv = Some(PathBuf::from(next(i)));
                    i += 1;
                }
                "--tensor" => {
                    o.tensor = Some(next(i));
                    i += 1;
                }
                "--extents" => {
                    o.extents = split_list(&next(i))
                        .into_iter()
                        .map(|n| whole("--extents", n))
                        .collect();
                    i += 1;
                }
                "--layout" => {
                    o.layout = split_list(&next(i))
                        .into_iter()
                        .map(|n| whole("--layout", n) as usize)
                        .collect();
                    i += 1;
                }
                "--dtype" if standard => {
                    o.bench.dtypes = split_list(&next(i));
                    if o.bench.dtypes.is_empty()
                        || o.bench.dtypes.iter().any(|d| d != "c64" && d != "f64")
                    {
                        die("--dtype: expected a comma-separated subset of c64,f64");
                    }
                    i += 1;
                }
                "--dtype" => {
                    let v = next(i);
                    o.dtype = DType::parse(&v)
                        .unwrap_or_else(|| die(&format!("--dtype {v:?}: expected c64 or f64")));
                    i += 1;
                }
                "--engines" => {
                    o.bench.engines = split_list(&next(i));
                    i += 1;
                }
                "--reps" => {
                    o.bench.reps = whole("--reps", next(i)) as usize;
                    i += 1;
                }
                "--prime-ms" => {
                    o.bench.prime_ms = whole("--prime-ms", next(i));
                    i += 1;
                }
                "--rotate-rows" => {
                    o.bench.rotate = whole("--rotate-rows", next(i)) as usize;
                    i += 1;
                }
                "--statistic" => {
                    let v = next(i);
                    o.bench.statistic = Statistic::parse(&v).unwrap_or_else(|| {
                        die(&format!("--statistic {v:?}: expected best|median"))
                    });
                    i += 1;
                }
                other => die(&format!("unknown option {other}")),
            }
            i += 1;
        }
        if let Some(base) = pending_base {
            o.control
                .as_mut()
                .unwrap_or_else(|| die("--base needs --control layout or --control dtype"))
                .set_base(base)
                .unwrap_or_else(|error| die(&error.to_string()));
        }
        if o.bench.engines.is_empty() {
            die("no engine selected");
        }
        for engine in &o.bench.engines {
            if !ENGINE_ORDER.contains(&engine.as_str()) {
                die(&format!(
                    "unknown or unavailable engine {engine:?}; this binary has {}",
                    ENGINE_ORDER.join(",")
                ));
            }
        }
        if o.bench.reps == 0 && !standard {
            die("--reps 0 leaves nothing to measure");
        }
        if o.max_gib <= 0.0 || !o.max_gib.is_finite() {
            die("--max-gib must be a positive number");
        }
        if o.control.as_ref().and_then(|control| control.extent_target()).is_some_and(
            |target| matches!(target, tcontract_bench::seed::solver::ExtentTarget::Scale(factor) if !factor.is_finite() || factor <= 0.0),
        ) {
            die("--l2/--control scale must be a positive factor");
        }
        o
    }

    /// The base seed of the run: the one given, or the manifest's default.
    pub fn base_seed(&self, manifest: &SeedManifest) -> u64 {
        self.base_seed.unwrap_or(manifest.base_seed_default)
    }

    /// What the reports say of the base seed: the effective value, and
    /// whether it was given or is the manifest's default.
    pub fn base_seed_report(&self, manifest: &SeedManifest) -> String {
        match self.base_seed {
            Some(seed) => format!("{seed:#x} (--base-seed)"),
            None => format!("{:#x} (the manifest's default)", manifest.base_seed_default),
        }
    }

    /// The engines asked for one execution each, untimed in effect: what a
    /// correctness pass runs.
    pub fn correctness(&self) -> Options {
        Options {
            reps: 1,
            prime_ms: 0,
            dtypes: self.bench.dtypes.clone(),
            engines: self.bench.engines.clone(),
            statistic: self.bench.statistic,
            regime: self.bench.regime.clone(),
            ..base_options()
        }
    }
}

/// The options every run starts from: the engines named on the command
/// line, this command's regime.
fn base_options() -> Options {
    Options {
        size_mib: 0.0,
        n_spec: String::new(),
        reps: 5,
        prime_ms: 1500,
        dtypes: Vec::new(),
        case_filter: None,
        families: Vec::new(),
        engines: ENGINE_ORDER.iter().map(|s| s.to_string()).collect(),
        rotate: 0,
        statistic: Statistic::Best,
        regime: "zqcbench-seed".to_string(),
        batch: "1".to_string(),
        csv: None,
        census_csv: None,
        stress: crate::corpus::Stress::None,
        permute: crate::corpus::Permute::None,
    }
}

fn split_list(v: &str) -> Vec<String> {
    v.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

/// Why `cmd` must not start, when the arguments alone say so; `None` when it
/// may.  `main` asks before a thread pool is built and before anything is
/// printed: a `--family` entry that names no declared case, a `--case` that
/// selects none, or `run --reps 0`.
pub(crate) fn argument_error(cmd: &str, args: &[String], threads: usize) -> Option<String> {
    if !matches!(cmd, "run" | "verify") {
        return None;
    }
    let opts = SeedOptions::parse_mode(args, threads, true);
    if (args.iter().any(|arg| arg == "--family") && opts.bench.families.is_empty())
        || opts
            .bench
            .case_filter
            .as_deref()
            .is_some_and(|case| case.trim().is_empty())
    {
        return Some("zqcbench: an explicit --family/--case must not be empty".to_string());
    }
    let manifest = SeedManifest::corpus();
    let unmatched: Vec<String> = opts
        .bench
        .families
        .iter()
        .filter(|family| {
            !manifest
                .rows
                .iter()
                .any(|row| row.name() == family.as_str())
        })
        .cloned()
        .collect();
    if !unmatched.is_empty() {
        return Some(format!(
            "zqcbench: --family names no declared case: {}",
            unmatched.join(", ")
        ));
    }
    let wrong_tier: Vec<String> = opts
        .bench
        .families
        .iter()
        .filter(|family| {
            manifest
                .rows
                .iter()
                .any(|row| row.name() == family.as_str() && !opts.tiers.contains(&row.tier))
        })
        .cloned()
        .collect();
    if !wrong_tier.is_empty() {
        return Some(format!(
            "zqcbench: --family rows are outside the selected tiers: {}",
            wrong_tier.join(", ")
        ));
    }
    if cmd == "run" && opts.bench.reps == 0 {
        return Some(
            "zqcbench: --reps 0 leaves nothing to time and skips priming for every arm; \
             use `zqcbench verify` for a correctness pass without timing"
                .to_string(),
        );
    }
    let asked = !opts.bench.families.is_empty() || opts.bench.case_filter.is_some();
    let selected = manifest
        .rows
        .iter()
        .filter(|row| {
            opts.tiers.contains(&row.tier) && opts.bench.case_selected(row.name(), row.name())
        })
        .count();
    (asked && selected == 0).then(|| {
        "zqcbench: --family/--case selects no declared case in the selected tiers".to_string()
    })
}

/// The options of the standard manifest-driven `run` and `verify` commands.
pub fn standard_options(args: &[String], threads: usize) -> SeedOptions {
    let mut opts = SeedOptions::parse_mode(args, threads, true);
    opts.rows = vec!["all".to_string()];
    if opts.bench.n_spec.is_empty() {
        opts.bench.n_spec = "1".to_string();
    }
    if opts.bench.dtypes.is_empty() {
        opts.bench.dtypes = vec!["c64".to_string(), "f64".to_string()];
    }
    if !args.iter().any(|arg| arg == "--max-gib") {
        opts.max_gib = 48.0;
    }
    if opts.bench.regime == "zqcbench-seed" {
        opts.bench.regime = "zqcbench".to_string();
    }
    if opts.control.is_some() && opts.bench.regime == "zqcbench" {
        opts.bench.regime = "zqcbench-l2".to_string();
    }
    opts
}

/// Runs one ZQCBench command: `run`, `verify`, `seed-accept` or `seed-gen`.
/// Each arm builds only what it reads: the standard commands and
/// `seed-accept` the manifest's rows, `seed-gen` the tensor registry alone.
pub fn run(cmd: &str, args: &[String], threads: usize, exec: &mut Exec<'_>) -> ExitCode {
    match cmd {
        "verify" | "run" => {
            let opts = standard_options(args, threads);
            let manifest = SeedManifest::corpus();
            if cmd == "verify" {
                verify::run(&opts, manifest, exec)
            } else {
                run::run(&opts, manifest, exec)
            }
        }
        "seed-accept" => {
            let opts = SeedOptions::parse(args, threads);
            verify::accept(&opts, SeedManifest::corpus(), exec)
        }
        "seed-gen" => {
            let opts = SeedOptions::parse(args, threads);
            gen::run(&opts, SeedManifest::tensor_registry(), exec)
        }
        _ => unreachable!("main dispatches only run, verify, seed-accept and seed-gen"),
    }
}

/// The usage text of the ZQCBench commands.
pub fn usage() -> String {
    format!(
        "\n\
         \x20 zqcbench seed-accept [options]\n\
         \x20   the generator against its golden fixture, the manifest's accepted\n\
         \x20   counts, and the record against the binding of the manifest\n\
         \x20 zqcbench seed-gen --tensor ID [options]\n\
         \x20   one tensor at caller extents: bytes, throughput, peak memory\n\
         \n\
         options:\n\
         \x20 --family <list>     standard commands: manifest rows `corpus/case`\n\
         \x20 --engines <list>    engines for run/verify: plan,tblis, subject to features\n\
         \x20 --rows <list>       compatibility alias of --engines for run/verify;\n\
         \x20                       manifest rows for seed-* commands\n\
         \x20 --tiers <list>      run/verify: 1 (default), 2 or 1,2; explicit 2 admits tier 2\n\
         \x20 --max-gib <n>       A+B+C operand guard: reference c64 / realized dtype\n\
         \x20                       (standard 48, seed-gen 2); not scratch or peak RSS\n\
         \x20 --base-seed <n>     the manifest's default when omitted\n\
         \x20 --call <name=k,...> the k-points of a realized call's metadata;\n\
         \x20                       a name not given is the Gamma point (default)\n\
         \x20 --l2 <factor>       legacy scale + reversed B; reference tier/cap policy\n\
         \x20 --control <target>  scale=F, work=N, footprint=N, aspect=R,\n\
         \x20                       layout=ORDER or dtype=c64|f64; realized cap\n\
         \x20 --base <target>     fixed extent base for a layout/dtype control\n\
         \x20 --tensor <id>       (seed-gen) a tensor of the manifest\n\
         \x20 --extents <list>    (seed-gen) caller extents; the reference ones by default\n\
         \x20 --layout <list>     (seed-gen) the axes slowest first in memory\n\
         \x20 --dtype c64|f64     (seed-gen) storage type (default c64)\n\
         \x20 --threads <n>       host/provider thread budget (default 1)\n\
         \x20 --rotate-rows <k>   rotate the engine execution order (default 0)\n\
         \x20 --reps <n>          timed repetitions per measurement (default 5)\n\
         \x20 --prime-ms <n>      untimed time-based priming per arm (default 1500)\n\
         \x20 --statistic <s>     best|median of the timed samples (default best)\n\
         \x20 --csv <path>        write machine-readable results\n\
         \n\
         exit status: 0 as asked; 1 a check failed; 2 a bad option or empty selection; \
         {} a selected diagnostic was refused or no diagnostic executed",
        INCOMPLETE
    )
}

/// The environment a seed report is read against: the harness's own lines,
/// then the revisions and the data paths.
pub fn print_environment(opts: &SeedOptions, manifest: &SeedManifest) {
    crate::report::print_environment();
    println!("base seed   : {}", opts.base_seed_report(manifest));
    println!(
        "cpu         : {}",
        cpu_model().unwrap_or_else(|| "not recorded".to_string())
    );
    println!(
        "profile     : {}",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    );
    println!("core set    : {}", recorded("ZQCBENCH_CPUS", "not pinned"));
    println!(
        "build flags : {}",
        recorded("ZQCBENCH_BUILD_FLAGS", "not recorded")
    );
    println!(
        "tcontract-rs: {}",
        recorded("ZQCBENCH_TCONTRACT_COMMIT", "not recorded")
    );
    println!(
        "seed corpus : source manifest {} from corpus commit {}",
        &CORPUS_SOURCE_SHA256[..16],
        CORPUS_SOURCE_COMMIT
    );
    println!(
        "operands    : every row on the seed generator; the application's recorded operands \
         are external evidence the corpus repository keeps, and this binary does not load them"
    );
    println!(
        "engines     : {} at {} thread(s)",
        opts.bench.engines.join(","),
        opts.threads
    );
    println!(
        "timing      : execute only; {} reps, {} ms priming, statistic {:?}; operand generation outside the timed region",
        opts.bench.reps, opts.bench.prime_ms, opts.bench.statistic
    );
}

/// A fact of the build or the run, recorded in the environment by the script
/// that ran the command.
pub(super) fn recorded(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

/// The CPU's model name, as the kernel reports it.
pub(super) fn cpu_model() -> Option<String> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    text.lines()
        .find(|line| line.starts_with("model name"))
        .and_then(|line| {
            line.split_once(':')
                .map(|(_, model)| model.trim().to_string())
        })
}

/// The peak resident set of this process so far, in bytes (`VmHWM`), on
/// Linux.
pub fn peak_rss_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = text.lines().find(|line| line.starts_with("VmHWM:"))?;
    let kb: u64 = line
        .split_whitespace()
        .nth(1)?
        .parse()
        .expect("VmHWM is a number of kB");
    Some(kb * 1024)
}

/// A size for a report line, in the unit that keeps it short: `712 KiB`,
/// `31.6 MiB`, `93.4 GiB`, `100.2 TiB`.
pub fn size(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    let bytes = bytes as f64;
    let unit = |power: i32, name: &str| format!("{:.1} {name}", bytes / KIB.powi(power));
    [(5, "PiB"), (4, "TiB"), (3, "GiB"), (2, "MiB")]
        .into_iter()
        .find_map(|(power, name)| (bytes >= KIB.powi(power)).then(|| unit(power, name)))
        .unwrap_or_else(|| format!("{} B", bytes as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reports name the effective base seed, and say whether it was
    /// given or is the manifest's default.
    #[test]
    fn the_base_seed_report_names_the_effective_seed_and_its_source() {
        let manifest = SeedManifest::corpus();
        let default = standard_options(&[], 1);
        assert!(default.base_seed.is_none(), "no --base-seed given");
        let report = default.base_seed_report(manifest);
        assert!(report.contains("the manifest's default"), "{report}");
        assert_eq!(
            default.base_seed(manifest),
            manifest.base_seed_default,
            "the effective seed is the manifest's default"
        );
        let explicit = standard_options(&["--base-seed".to_string(), "7".to_string()], 1);
        assert_eq!(explicit.base_seed, Some(7));
        let report = explicit.base_seed_report(manifest);
        assert!(report.contains("--base-seed"), "{report}");
        assert!(report.contains("0x7"), "{report}");
    }

    /// Both standard commands refuse a selection empty under the requested tiers.
    #[test]
    fn standard_commands_refuse_tier_mismatched_empty_selections() {
        let args = |tiers: &str| -> Vec<String> {
            [
                "--family".to_string(),
                "pbc_rccsd_corpus/t2.wvoov_exchange".to_string(),
                "--tiers".to_string(),
                tiers.to_string(),
            ]
            .to_vec()
        };
        let default_tiers = [
            "--family".to_string(),
            "pbc_rccsd_corpus/t2.wvoov_exchange".to_string(),
        ];
        assert!(
            argument_error("verify", &args("1"), 1).is_some(),
            "verify --tiers 1 refuses an empty tier-2-only selection"
        );
        assert!(argument_error("verify", &default_tiers, 1).is_some());
        assert_eq!(argument_error("verify", &args("2"), 1), None);
        assert_eq!(argument_error("verify", &args("1,2"), 1), None);
        assert!(
            argument_error("run", &args("1"), 1).is_some(),
            "run --tiers 1: selects nothing, and is refused"
        );
        assert!(argument_error("run", &default_tiers, 1).is_some());
        let unknown = [
            "--family".to_string(),
            "pbc_rccsd_corpus/no_such_case".to_string(),
        ];
        assert!(argument_error("verify", &unknown, 1).is_some());

        let tier_one_only = [
            "--family".to_string(),
            "pbc_rccsd_corpus/energy.w".to_string(),
            "--tiers".to_string(),
            "2".to_string(),
        ];
        assert!(
            argument_error("verify", &tier_one_only, 1).is_some(),
            "verify --tiers 2 refuses a tier-1-only family"
        );
        let tier_one_case = [
            "--case".to_string(),
            "pbc_rccsd_corpus/energy.w".to_string(),
            "--tiers".to_string(),
            "2".to_string(),
        ];
        assert!(
            argument_error("verify", &tier_one_case, 1).is_some(),
            "verify --tiers 2 refuses a tier-1-only case"
        );
        let controlled_default_tiers = [
            "--family".to_string(),
            "pbc_rccsd_corpus/t2.wvoov_exchange".to_string(),
            "--control".to_string(),
            "work=1".to_string(),
        ];
        assert!(
            argument_error("verify", &controlled_default_tiers, 1).is_some(),
            "verify with a control and default tiers refuses a tier-2-only family"
        );
        let controlled_tier_two = [
            "--family".to_string(),
            "pbc_rccsd_corpus/t2.wvoov_exchange".to_string(),
            "--control".to_string(),
            "work=1".to_string(),
            "--tiers".to_string(),
            "2".to_string(),
        ];
        assert_eq!(
            argument_error("verify", &controlled_tier_two, 1),
            None,
            "verify --tiers 2 accepts a controlled tier-2 family"
        );
    }

    #[test]
    fn explicit_families_cannot_silently_lose_tier_mismatched_rows() {
        let mixed = [
            "--family".to_string(),
            "pbc_r_ri_gdf_hf_corpus/coulomb.matrix,pbc_rccsd_corpus/t2.wvoov_exchange".to_string(),
        ];
        assert!(argument_error("verify", &mixed, 1).is_some());
        assert!(argument_error("run", &mixed, 1).is_some());

        for args in [
            vec!["--family".to_string(), String::new()],
            vec!["--family".to_string(), ",".to_string()],
            vec!["--case".to_string(), String::new()],
        ] {
            assert!(argument_error("verify", &args, 1).is_some(), "{args:?}");
        }
    }
}
