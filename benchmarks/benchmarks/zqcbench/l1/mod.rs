//! The manifest-driven ZQCBench path through this binary's engines.
//!
//! An anchor row runs on the operands the application recorded (the anchor
//! bundle); every other row runs on the tensors the seed generator makes from
//! the row's scope tables. Both end in the same [`crate::corpus::Sized`] and
//! the same engine arms ([`crate::engines::run::run_operands`]), so an engine
//! sees the shapes, labels and strides the row names; only where the values
//! come from differs, and the report says which.
//!
//! - `verify`: correctness over the manifest rows, and the timing-v2 census.
//! - `run`: one timed canonical call per selected manifest row.
//! - `seed-accept`: the generator against its golden fixture, the manifest's
//!   accepted counts, and the anchor bundle.
//! - `seed-gate`: the timing gate, real against seeded operands on the
//!   anchor rows, with a real-against-real null.
//! - `seed-gen`: one tensor at caller extents, with its throughput and peak
//!   memory.
//! - `seed-align`: an experiment, not part of the gate -- does where a call's
//!   output is written change its time? ([`gate::align`].)
//!
//! Nothing here shrinks a row to make it runnable. A tier-2 row is listed
//! with its footprint and not run; a row whose tensors do not fit its
//! equation at the reference extents is listed with that reason and not
//! generated with any extents; an anchor row without the bundle is not
//! regenerated in place of its recorded operands.

pub mod call;
pub mod gate;
pub mod gen;
pub mod run;
pub mod verify;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use tcontract_bench::seed::bundle::AnchorBundle;
use tcontract_bench::seed::generator::DType;
use tcontract_bench::seed::manifest::SeedManifest;
use tcontract_bench::seed::{sha256, vendored};
use tcontract_exec::Exec;

use crate::{die, Options, Statistic, ENGINE_ORDER};

/// A check failed, or something selected was not run.
pub const FAILED: u8 = 1;
/// A required input was not given, so the acceptance is incomplete.
pub const INCOMPLETE: u8 = 3;

/// The options of the standard and experimental ZQCBench commands.
pub struct SeedOptions {
    /// What the engines are asked: repetitions, priming, statistic, engines.
    pub bench: Options,
    /// The rows `--rows` names, exactly; empty for the command's own set.
    pub rows: Vec<String>,
    /// The tiers a row may run at (`--tiers`, 1 by default).
    pub tiers: Vec<u8>,
    /// A call whose A+B+C is above `--max-gib` is listed and not run.
    pub max_gib: f64,
    /// `--anchor-bundle DIR`, or `ZQCBENCH_ANCHOR_BUNDLE`.
    pub anchor_bundle: Option<PathBuf>,
    /// `--base-seed`: the manifest's default when `None`.
    pub base_seed: Option<u64>,
    /// `--seeded`: an anchor row on generated operands, not its recorded ones.
    pub seeded: bool,
    /// `--l2 FACTOR`: every label's extent, scaled: the L2 path's shapes.
    pub l2: Option<f64>,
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
    /// `--rounds`: how many times the gate measures a call in one process.
    pub rounds: usize,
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
            anchor_bundle: None,
            base_seed: None,
            seeded: false,
            l2: None,
            csv: None,
            threads,
            tensor: None,
            extents: Vec::new(),
            layout: Vec::new(),
            dtype: DType::C128,
            call: Vec::new(),
            rounds: 1,
        };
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
                "--anchor-bundle" => {
                    o.anchor_bundle = Some(PathBuf::from(next(i)));
                    i += 1;
                }
                "--base-seed" => {
                    o.base_seed = Some(whole("--base-seed", next(i)));
                    i += 1;
                }
                "--seeded" => o.seeded = true,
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
                "--rounds" => {
                    o.rounds = whole("--rounds", next(i)) as usize;
                    i += 1;
                }
                "--l2" => {
                    o.l2 = Some(number("--l2", next(i)));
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
        if o.rounds == 0 {
            die("--rounds 0 leaves nothing to measure");
        }
        if o.max_gib <= 0.0 || !o.max_gib.is_finite() {
            die("--max-gib must be a positive number");
        }
        if o.l2
            .is_some_and(|factor| !factor.is_finite() || factor <= 0.0)
        {
            die("--l2 must be a positive factor");
        }
        if o.anchor_bundle.is_none() {
            o.anchor_bundle = std::env::var_os("ZQCBENCH_ANCHOR_BUNDLE").map(PathBuf::from);
        }
        o
    }

    /// The base seed of the run: the one given, or the manifest's default.
    pub fn base_seed(&self, manifest: &SeedManifest) -> u64 {
        self.base_seed.unwrap_or(manifest.base_seed_default)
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
    let manifest = SeedManifest::vendored().ok()?;
    let unmatched: Vec<String> = opts
        .bench
        .families
        .iter()
        .filter(|family| !manifest.rows.iter().any(|row| row.name() == **family))
        .cloned()
        .collect();
    if !unmatched.is_empty() {
        return Some(format!(
            "zqcbench: --family names no declared case: {}",
            unmatched.join(", ")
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
        .filter(|row| opts.bench.case_selected(&row.name(), &row.name()))
        .count();
    (asked && selected == 0).then(|| {
        "zqcbench: --family/--case selects no declared case; name a case this corpus declares"
            .to_string()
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
    opts
}

/// Runs a `seed-*` command.
pub fn run(cmd: &str, args: &[String], threads: usize, exec: &mut Exec<'_>) -> ExitCode {
    // The experiment keeps its own options beside the commands'.
    if cmd == "seed-align" {
        return gate::align::run(args, threads, exec);
    }
    let opts = if matches!(cmd, "run" | "verify") {
        standard_options(args, threads)
    } else {
        SeedOptions::parse(args, threads)
    };
    let manifest = match SeedManifest::vendored() {
        Ok(manifest) => manifest,
        Err(error) => {
            eprintln!("zqcbench: {error}");
            return ExitCode::from(FAILED);
        }
    };
    match cmd {
        "verify" => verify::run(&opts, &manifest, exec),
        "run" => run::run(&opts, &manifest, exec),
        "seed-accept" => verify::accept(&opts, &manifest, exec),
        "seed-gate" => gate::run(&opts, &manifest, exec),
        _ => gen::run(&opts, &manifest, exec),
    }
}

/// The usage text of the ZQCBench commands.
pub fn usage() -> String {
    format!(
        "\n\
         \x20 zqcbench seed-accept [options]\n\
         \x20   the generator against its golden fixture, the manifest's accepted\n\
         \x20   counts, and the anchor bundle (exit {} without a bundle)\n\
         \x20 zqcbench seed-gate [options]\n\
         \x20   real against seeded operands on the anchor rows, with a\n\
         \x20   real-against-real null; needs the anchor bundle\n\
         \x20 zqcbench seed-gen --tensor ID [options]\n\
         \x20 zqcbench seed-align --calls LIST [options]\n\
         \x20   (an experiment, not the gate) a call's output at chosen offsets of one\n\
         \x20   page-aligned block, every offset twice in a row\n\
         \x20   one tensor at caller extents: bytes, throughput, peak memory\n\
         \n\
         options:\n\
         \x20 --family <list>     standard commands: manifest rows `corpus/case`\n\
         \x20 --rows <list>       engines for run/verify; manifest rows for seed-* commands\n\
         \x20 --tiers <list>      (verify) 1 (default), 2 or 1,2\n\
         \x20 --max-gib <n>       do not run a call above this A+B+C (standard 48, seed-* 2)\n\
         \x20 --anchor-bundle <d> the anchor bundle (or ZQCBENCH_ANCHOR_BUNDLE)\n\
         \x20 --base-seed <n>     the manifest's default when omitted\n\
         \x20 --seeded            run an anchor row on generated operands\n\
         \x20 --call <name=k,...> the k-points of a realized call's metadata;\n\
         \x20                       a name not given is the Gamma point (default)\n\
         \x20 --l2 <factor>       every extent scaled: the L2 path's shapes\n\
         \x20 --tensor <id>       (seed-gen) a tensor of the manifest\n\
         \x20 --extents <list>    (seed-gen) caller extents; the reference ones by default\n\
         \x20 --layout <list>     (seed-gen) the axes slowest first in memory\n\
         \x20 --dtype c64|f64     (seed-gen) storage type (default c64)\n\
         \x20 --threads <n>       host/provider thread budget (default 1)\n\
         \x20 --engines <list>    plan,tblis, subject to build features\n\
         \x20 --rotate-rows <k>   rotate the engine execution order (default 0)\n\
         \x20 --reps <n>          timed repetitions per measurement (default 5)\n\
         \x20 --prime-ms <n>      untimed time-based priming per arm (default 1500)\n\
         \x20 --statistic <s>     best|median of the timed samples (default best)\n\
         \x20 --rounds <n>        (seed-gate, seed-align) how many times a call's measurements are\
         \x20                       repeated in one process (default 1)\n\
         \x20 --calls <list>       (seed-align) the calls measured, exactly: corpus/case@tag\n\
         \x20 --offsets <list>     (seed-align) offsets of the output in its block, in bytes\n\
         \x20                       (default 0,16,32,48,64,80,4096,4112)\n\
         \x20 --process <n>        (seed-align) which process of the run, from 0 (default 0):\n\
         \x20                       it turns the order of the offsets\n\
         \x20 --output arena|fresh (seed-align) one block and a chosen offset (default), or a\n\
         \x20                       zeroed buffer allocated afresh for each measurement\n\
         \x20 --held <n>           (seed-align) buffers of the output's size kept alive (default 0)\n\
         \x20 --csv <path>        write machine-readable results\n\
         \n\
         exit status: 0 as asked; 1 a check failed, a gate ratio departed, or \n\
         (seed-align) the engines disagreed; 2 a bad option; 3 a selected call \n\
         was not run (a row without a plan, above --max-gib, or of tier 2 \n\
         under --tiers 2), the bundle is missing, seed-gate found no row with \n\
         recorded operands, or seed-align measured nothing",
        INCOMPLETE
    )
}

/// The anchor bundle, when a directory names it: verified against the
/// manifest before anything is read from it.
pub fn anchor_bundle(
    manifest: &SeedManifest,
    dir: Option<&Path>,
) -> Result<Option<AnchorBundle>, String> {
    let Some(dir) = dir else {
        return Ok(None);
    };
    let manifest_sha256 = sha256::hex(&sha256::sha256(vendored::MANIFEST.as_bytes()));
    AnchorBundle::verify(dir, &manifest.bundle, &manifest_sha256)
        .map(Some)
        .map_err(|error| error.to_string())
}

/// The environment a seed report is read against: the harness's own lines,
/// then the revisions and the data paths.
pub fn print_environment(
    opts: &SeedOptions,
    manifest: &SeedManifest,
    bundle: Option<&AnchorBundle>,
) {
    crate::report::print_environment();
    println!(
        "base seed   : {:#x} (the manifest's default)",
        manifest.base_seed_default
    );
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
        "seed package: manifest {} from corpus commit {}",
        &sha256::hex(&sha256::sha256(vendored::MANIFEST.as_bytes()))[..16],
        vendored::source_commit().unwrap_or("unnamed"),
    );
    match bundle {
        Some(bundle) => println!(
            "anchor bundle: {} verified: {} files, {} bytes, every size and SHA-256 as the manifest indexes them",
            bundle.dir().display(),
            bundle.index().files.len(),
            bundle.index().total_bytes
        ),
        None => println!("anchor bundle: not given (anchor rows are not regenerated in its place)"),
    }
    println!(
        "engines     : {} at {} thread(s)",
        opts.bench.engines.join(","),
        opts.threads
    );
    println!(
        "timing      : execute only; {} reps, {} ms priming, statistic {:?}; generation and bundle loading outside",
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
