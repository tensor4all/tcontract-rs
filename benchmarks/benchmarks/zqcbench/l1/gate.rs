//! `zqcbench seed-gate`: real against seeded operands, on the anchor rows.
//!
//! For every call of an available anchor row the engines run four times on
//! the same shapes, in this order: on the operands the application
//! recorded, on the operands the seed generator makes for the row's
//! tensors, on the recorded operands again, and on them a third time.  The
//! recorded-again measurement is the null: it says how far this run's own
//! noise moves a time when nothing changed but the place in the order.  A
//! seeded/real ratio departs when it is further from 1 than twice the null
//! is, and by at least [`LEAST_DEPARTURE`] at that.  The third measurement
//! is reported beside the two: whether the seeded one left something behind
//! that outlived it.  The rule was declared before any gate ran, and what a
//! gate finds does not change it.
//!
//! The four are timed at one place.  A call's operands are read from one
//! page-aligned block ([`place::Slot`]): an arm's values are copied into it
//! before the arm is measured, outside anything timed, and what was written
//! is checked against its source, bit for bit.  Its output is written into
//! one buffer of the call's, allocated when the call is prepared and never
//! moved: every engine, on every measurement of every round, writes there.
//! So the recorded and the seeded operands of a call differ in their values
//! and in nothing that placement could change, on either side of the
//! contraction.  Before the first round that counts every call is measured
//! once more and the result dropped, so that what the engines allocate
//! around their work comes, at each measurement that counts, from the free
//! blocks it came from at the last.  Where the buffers are is recorded, and
//! a measurement whose output was written anywhere else than the call's
//! buffer is refused: the call is then not measured.
//!
//! `--rounds n` measures every call n times in one process, a round at a
//! time, so the scatter from round to round is seen beside the scatter
//! from sample to sample.  What one process cannot see -- the placement a
//! new process is given -- is seen by running the process again
//! (`benchmarks/scripts/zqcbench_gate_summary.py` reads several runs).
//!
//! What is timed is the contraction and nothing else ([`crate::engines`]):
//! every call's seeded operands are generated and its recorded ones read
//! before the first is measured, and both are reported on their own.

pub mod align;
mod place;
#[cfg(test)]
mod tests;

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use num_complex::Complex;
use tcontract_bench::seed::bundle::AnchorBundle;
use tcontract_bench::seed::generator::SeedElem;
use tcontract_bench::seed::manifest::{Row, SeedManifest, Site, SitePlan};
use tcontract_exec::Exec;
use tcontract_kernel::Element;

use super::call::{self, conjugate_view_plans, Call};
use super::{
    cpu_model, peak_rss_bytes, print_environment, recorded, size, SeedOptions, FAILED, INCOMPLETE,
};
use crate::corpus::Sized;
use crate::engines::run::run_operands_into;
use crate::engines::{BenchElem, Distance, Inputs, Measured, Statistic};
use crate::report::Table;
use crate::Options as BenchOptions;
use place::{digest, resident, Census, Resident, Slot};

/// The least departure of a seeded/real ratio from 1 that is read as a
/// departure, when the null is smaller.
const LEAST_DEPARTURE: f64 = 0.05;

/// How the gate places a call's output, as the CSV's `output_policy` column
/// names it: every engine writes every measurement's output into one buffer
/// of the call's.
const OUTPUT_POLICY: &str = "one_buffer";

/// The four measurements of a round, in the order they are made.
const ARMS: [Arm; 4] = [Arm::Real, Arm::Seeded, Arm::Again, Arm::Third];
/// Where, in a round's per-measurement arrays, each measurement is.
const REAL: usize = 0;
const SEEDED: usize = 1;
const AGAIN: usize = 2;
const THIRD: usize = 3;
/// The order, as the CSV names it.
const ORDER: &str = "recorded,seeded,recorded_again,recorded_third";
/// What outputs are held to, relatively ([`super::verify`]'s tolerance).
const TOLERANCE: f64 = 1e-10;

/// One measurement of a round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    /// The operands the application recorded.
    Real,
    /// The operands the seed generator makes for the row's tensors.
    Seeded,
    /// The recorded operands again: the null.
    Again,
    /// The recorded operands a third time, after the seeded measurement.
    Third,
}

impl Arm {
    /// The source of the arm's values: the recorded operands, or the
    /// generated ones.
    fn source(self) -> usize {
        match self {
            Arm::Seeded => 1,
            _ => 0,
        }
    }

    /// The name the reports use.
    fn name(self) -> &'static str {
        match self {
            Arm::Real => "recorded",
            Arm::Seeded => "seeded",
            Arm::Again => "recorded again",
            Arm::Third => "recorded a third time",
        }
    }
}

/// How a row that reads B conjugated was run: through the view, or on the
/// conjugate written out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Conj {
    None,
    View,
    WrittenOut,
}

impl Conj {
    /// How a call is run when it reads B conjugated: through the view this
    /// library takes, or on the conjugate written out where it takes none.
    fn of<T: BenchElem>(sized: &Sized, conj_b: bool) -> Conj {
        if !conj_b {
            Conj::None
        } else if conjugate_view_plans::<T>(sized).is_ok() {
            Conj::View
        } else {
            // This library does not take the view: every engine gets the
            // conjugate written out, so the measurements stay one work.
            Conj::WrittenOut
        }
    }

    fn name(self) -> &'static str {
        match self {
            Conj::None => "none",
            Conj::View => "conjugate view",
            Conj::WrittenOut => "conjugate written out",
        }
    }
}

/// One source of a call's operands: what the application recorded, or what
/// the generator made.
struct Source<T> {
    arrays: Vec<Vec<T>>,
    /// The arrays the block holds, in its order: the two operands, or the
    /// one of an alias row.
    which: Vec<usize>,
    /// What the application wrote as the output; every engine's output is
    /// compared with it.  The generated source has none.
    output: Option<Vec<T>>,
    /// The elementwise rounding allowance of the contraction on these
    /// values, once evaluated.
    allowance: Option<Vec<f64>>,
}

impl<T> Source<T>
where
    T: SeedElem,
{
    /// The source of a call's operands.  `one` for an alias row, which
    /// reads one buffer twice as the application passed it: the block holds
    /// that one, and the generator's two arrays of the row must be one
    /// tensor.
    fn of(call: Call<T>, one: bool) -> Result<Source<T>, String> {
        let Call {
            name,
            arrays,
            a,
            b,
            recorded,
            allowance,
            ..
        } = call;
        let which = if one {
            if a != b && !place::same(&arrays[b], &arrays[a]) {
                return Err(format!(
                    "{name}: the generated A and B of an alias row are not one tensor"
                ));
            }
            vec![a]
        } else {
            vec![a, b]
        };
        Ok(Source {
            arrays,
            which,
            output: recorded,
            allowance,
        })
    }

    /// The arrays the block holds, as slices.
    fn parts(&self) -> Vec<&[T]> {
        self.which
            .iter()
            .map(|&at| self.arrays[at].as_slice())
            .collect()
    }

    /// What the values are like.
    fn census(&self) -> Census {
        Census::of(&self.parts()[..])
    }
}

/// A call prepared for the gate: its two sources and the block both are
/// timed from.
struct Prepared<T> {
    name: String,
    sized: Sized,
    sources: [Source<T>; 2],
    /// Whether B is read conjugated, a view the engines take on the block.
    conj_b: bool,
    conj: Conj,
    /// Which arrays of the block A and B are: the one, twice, in an alias
    /// row.
    ab: [usize; 2],
    slot: Slot<T>,
    /// The one buffer every engine writes the call's output into, on every
    /// measurement of every round: allocated here, before anything is
    /// timed, and never reallocated or moved.
    output: Vec<T>,
    census: [Census; 2],
    digests: [String; 2],
    generation: (f64, u64),
    /// The process's peak resident size right after the seeded operands
    /// were made.
    peak: Option<u64>,
    /// `(m, n, k, batch)`, as the manifest gives the row.
    gemm: (u64, u64, u64, u64),
    scope: &'static str,
    engines: Vec<String>,
    /// Per engine, the rounds as they were measured.
    rounds: Vec<Vec<Round>>,
    /// A round could not be measured: no later round is tried.
    failed: bool,
}

impl<T> Prepared<T>
where
    T: BenchElem + SeedElem,
{
    /// The call on `real` and on `seeded`, which are the same shapes.
    fn new(
        real: Call<T>,
        seeded: Call<T>,
        generation: (f64, u64),
        peak: Option<u64>,
        gemm: (u64, u64, u64, u64),
    ) -> Result<Prepared<T>, String> {
        let name = real.name.clone();
        if real.conj_b != seeded.conj_b {
            return Err(format!(
                "{name}: the recorded operands {} B conjugated, the generated ones {}",
                if real.conj_b { "read" } else { "do not read" },
                if seeded.conj_b { "do" } else { "do not" }
            ));
        }
        let (conj_b, sized) = (real.conj_b, real.sized.clone());
        let scope = seeded.provenance;
        let conj = Conj::of::<T>(&real.sized, real.conj_b);
        let (real, seeded) = match conj {
            Conj::WrittenOut => (real.materialized(), seeded.materialized()),
            _ => (real, seeded),
        };
        // An alias row reads one buffer twice, as the application passed it.
        let one = real.arrays.len() == 1;
        let real = Source::of(real, one)?;
        let seeded = Source::of(seeded, one)?;
        let lens: Vec<usize> = real.arrays.iter().map(Vec::len).collect();
        for (part, &len) in lens.iter().enumerate() {
            let other = &seeded.arrays[seeded.which[part]];
            if other.len() != len {
                return Err(format!(
                    "{name}: the generated {} operand holds {} elements, the recorded one {len}",
                    if part == 0 { "A" } else { "B" },
                    other.len()
                ));
            }
        }
        let slot = Slot::new(&lens)?;
        let census = [real.census(), seeded.census()];
        let output = vec![<T as Element>::zero(); sized.elems_c()];
        Ok(Prepared {
            name,
            sized,
            sources: [real, seeded],
            conj_b,
            conj,
            ab: if one { [0, 0] } else { [0, 1] },
            slot,
            output,
            census,
            digests: std::array::from_fn(|_| String::new()),
            generation,
            peak,
            gemm,
            scope,
            engines: Vec::new(),
            rounds: Vec::new(),
            failed: false,
        })
    }

    /// The SHA-256 of each source's operands, for the record.
    fn fingerprint(&mut self) {
        let of = |source: &Source<T>| {
            source
                .which
                .iter()
                .map(|&at| digest(&source.arrays[at]))
                .collect::<Vec<_>>()
                .join("+")
        };
        self.digests = [of(&self.sources[0]), of(&self.sources[1])];
    }

    /// A round measured and dropped, before the first that counts.  What the
    /// engines allocate around their work -- a plan, the runner's copy of
    /// the first engine's output -- then comes, at every measurement that
    /// counts, from the free blocks it came from at the last; the output
    /// buffer itself is the call's and does not depend on it.
    fn settle(&mut self, opts: &SeedOptions, exec: &mut Exec<'_>) -> Result<(), String> {
        measure_round(self, opts, exec)?;
        self.engines.clear();
        self.rounds.clear();
        Ok(())
    }

    /// The trials of the call, one per engine, with what the kernel says
    /// of the block now that every page of it was written and read.  None
    /// when no round of the call was measured.
    fn into_trials(self, statistic: Statistic, base_seed: u64) -> Vec<Trial> {
        if self.rounds.is_empty() {
            return Vec::new();
        }
        let facts = Facts {
            call: self.name,
            gemm: self.gemm,
            scope: self.scope,
            conj: self.conj,
            generation: self.generation,
            census: self.census,
            buffers: (0..self.slot.arrays())
                .map(|part| self.slot.address(part))
                .collect(),
            block_bytes: self.slot.bytes() as u64,
            resident: resident(self.slot.address(0), self.slot.bytes()),
            digests: self.digests,
            base_seed,
            output_len: self.output.len(),
        };
        self.engines
            .into_iter()
            .enumerate()
            .map(|(engine, name)| {
                let rounds = self
                    .rounds
                    .iter()
                    .map(|round| round[engine].clone())
                    .collect();
                Trial::new(&facts, name, T::NAME, rounds, statistic)
            })
            .collect()
    }
}

/// What is the same of every engine's trials of a call.
struct Facts {
    call: String,
    /// `(m, n, k, batch)`, as the manifest gives the row.
    gemm: (u64, u64, u64, u64),
    scope: &'static str,
    conj: Conj,
    /// Seconds spent generating the seeded operands, and their elements.
    generation: (f64, u64),
    /// What the values of the recorded operands are like, and of the
    /// generated ones.
    census: [Census; 2],
    /// Where each array of the block is.
    buffers: Vec<usize>,
    block_bytes: u64,
    resident: Resident,
    /// The SHA-256 of the operands of each source.
    digests: [String; 2],
    base_seed: u64,
    /// The elements of the call's output buffer.
    output_len: usize,
}

/// One engine's four measurements of one round.
#[derive(Clone)]
struct Round {
    /// The declared statistic of each measurement's samples.
    secs: [f64; 4],
    /// `(worst - best) / best` over each measurement's samples.
    spread: [f64; 4],
    /// Every timed sample of each measurement, in order.
    samples: [Vec<f64>; 4],
    /// The engine's distance from the first engine measured, per
    /// measurement; `None` when one engine ran.
    agreement: [Option<Distance>; 4],
    /// Whether a measurement's notes carry a `MISMATCH`.
    mismatched: [bool; 4],
    /// Where the output buffer was, per measurement.
    output_at: [Option<usize>; 4],
}

impl Round {
    fn empty() -> Round {
        Round {
            secs: [0.0; 4],
            spread: [0.0; 4],
            samples: std::array::from_fn(|_| Vec::new()),
            agreement: [None; 4],
            mismatched: [false; 4],
            output_at: [None; 4],
        }
    }
}

/// One engine's measurements of one call, every round.
struct Trial {
    call: String,
    engine: String,
    dtype: &'static str,
    /// `(m, n, k, batch)`, as the manifest gives the row.
    gemm: (u64, u64, u64, u64),
    rounds: Vec<Round>,
    /// Every sample of each measurement: the rounds', in order.
    pooled: [Vec<f64>; 4],
    /// The time of each measurement over the run: the declared statistic
    /// of its pooled samples.
    secs: [f64; 4],
    scope: &'static str,
    conj: Conj,
    generation: (f64, u64),
    census: [Census; 2],
    buffers: Vec<usize>,
    block_bytes: u64,
    resident: Resident,
    digests: [String; 2],
    base_seed: u64,
    /// The elements of the call's output buffer ([`OUTPUT_POLICY`]).
    output_len: usize,
}

impl Trial {
    fn new(
        facts: &Facts,
        engine: String,
        dtype: &'static str,
        rounds: Vec<Round>,
        statistic: Statistic,
    ) -> Trial {
        let pooled: [Vec<f64>; 4] = std::array::from_fn(|arm| {
            rounds
                .iter()
                .flat_map(|round| round.samples[arm].iter().copied())
                .collect()
        });
        let secs = pooled.each_ref().map(|samples| statistic.of(samples));
        Trial {
            call: facts.call.clone(),
            engine,
            dtype,
            gemm: facts.gemm,
            rounds,
            pooled,
            secs,
            scope: facts.scope,
            conj: facts.conj,
            generation: facts.generation,
            census: facts.census,
            buffers: facts.buffers.clone(),
            block_bytes: facts.block_bytes,
            resident: facts.resident.clone(),
            digests: facts.digests.clone(),
            base_seed: facts.base_seed,
            output_len: facts.output_len,
        }
    }

    /// Over the run: seeded over recorded.
    fn ratio(&self) -> f64 {
        self.secs[SEEDED] / self.secs[REAL]
    }

    /// The null: recorded again over recorded.
    fn null(&self) -> f64 {
        self.secs[AGAIN] / self.secs[REAL]
    }

    /// Recorded a third time over recorded.
    fn third(&self) -> f64 {
        self.secs[THIRD] / self.secs[REAL]
    }

    /// Whether the seeded operands timed differently from the recorded
    /// ones, beyond this run's own noise.
    fn departed(&self) -> bool {
        departs(self.ratio(), self.null())
    }

    fn mismatch(&self) -> bool {
        self.rounds
            .iter()
            .any(|round| round.mismatched.iter().any(|bad| *bad))
    }

    /// Whether an output of this engine was not within [`TOLERANCE`] of the
    /// first engine's, or of the recorded output, on any measurement.
    fn disagreed(&self) -> bool {
        self.rounds.iter().any(|round| {
            round
                .agreement
                .iter()
                .flatten()
                .any(|apart| !apart.within(TOLERANCE))
        })
    }

    /// `(worst - best) / best` over the pooled samples of a measurement.
    fn spread(&self, arm: usize) -> f64 {
        spread_of(&self.pooled[arm])
    }

    /// The engine's furthest distance from the first engine over the
    /// rounds of a measurement.
    fn agreement(&self, arm: usize) -> Option<Distance> {
        self.rounds
            .iter()
            .fold(None, |worst, round| furthest(worst, round.agreement[arm]))
    }

    /// The distinct output buffers of the run: their addresses.
    fn outputs(&self) -> Vec<usize> {
        let mut at: Vec<usize> = self
            .rounds
            .iter()
            .flat_map(|round| round.output_at.into_iter().flatten())
            .collect();
        at.sort_unstable();
        at.dedup();
        at
    }
}

/// The predeclared rule: a seeded/real `ratio` departs when it is further
/// from 1 than twice the `null` is, and by at least [`LEAST_DEPARTURE`] at
/// that.
fn departs(ratio: f64, null: f64) -> bool {
    departure(ratio) > (2.0 * departure(null)).max(LEAST_DEPARTURE)
}

/// A ratio's distance from 1.
fn departure(ratio: f64) -> f64 {
    (ratio - 1.0).abs()
}

/// `(worst - best) / best` over samples; 0 for none, or a zero best.
fn spread_of(samples: &[f64]) -> f64 {
    let (best, worst) = samples
        .iter()
        .fold((f64::INFINITY, 0.0f64), |(best, worst), &secs| {
            (best.min(secs), worst.max(secs))
        });
    if best.is_finite() && best > 0.0 {
        (worst - best) / best
    } else {
        0.0
    }
}

/// The furthest of the distances an engine was from the first one
/// measured; one that does not agree outranks one that does.
fn furthest(worst: Option<Distance>, apart: Option<Distance>) -> Option<Distance> {
    match (worst, apart) {
        (None, apart) => apart,
        (worst, None) => worst,
        (Some(worst), Some(apart)) => {
            Some(if worst.within(TOLERANCE) && !apart.within(TOLERANCE) {
                apart
            } else {
                worst
            })
        }
    }
}

/// An engine's distance from the first arm of a measurement, the furthest
/// there is; `None` when the engine is the only arm.
fn agreement_of<T>(measured: &Measured<T>, engine: &str) -> Option<Distance> {
    measured
        .agreement
        .iter()
        .filter(|(other, _)| other == engine)
        .fold(None, |worst, (_, apart)| furthest(worst, Some(*apart)))
}

/// A time for a table cell, in the unit that keeps it legible.
fn seconds(secs: f64) -> String {
    if secs < 1e-3 {
        format!("{:.1} us", secs * 1e6)
    } else {
        format!("{:.3} ms", secs * 1e3)
    }
}

/// The geometric mean of `value` over `trials`.
fn geomean<'a>(trials: impl Iterator<Item = &'a Trial>, value: impl Fn(&Trial) -> f64) -> f64 {
    let (sum, n) = trials
        .map(|trial| value(trial).ln())
        .fold((0.0, 0usize), |(sum, n), log| (sum + log, n + 1));
    (sum / n.max(1) as f64).exp()
}

/// A call of either element type, prepared for the gate.
enum Any {
    Real(Box<Prepared<f64>>),
    Complex(Box<Prepared<Complex<f64>>>),
}

impl Any {
    fn name(&self) -> &str {
        match self {
            Any::Real(made) => &made.name,
            Any::Complex(made) => &made.name,
        }
    }

    fn peak(&self) -> Option<u64> {
        match self {
            Any::Real(made) => made.peak,
            Any::Complex(made) => made.peak,
        }
    }

    fn failed(&self) -> bool {
        match self {
            Any::Real(made) => made.failed,
            Any::Complex(made) => made.failed,
        }
    }

    fn fail(&mut self) {
        match self {
            Any::Real(made) => made.failed = true,
            Any::Complex(made) => made.failed = true,
        }
    }

    fn measure(&mut self, opts: &SeedOptions, exec: &mut Exec<'_>) -> Result<(), String> {
        match self {
            Any::Real(made) => measure_round(made, opts, exec),
            Any::Complex(made) => measure_round(made, opts, exec),
        }
    }

    /// A round measured and dropped before the first that counts
    /// ([`Prepared::settle`]).
    fn settle(&mut self, opts: &SeedOptions, exec: &mut Exec<'_>) -> Result<(), String> {
        match self {
            Any::Real(made) => made.settle(opts, exec),
            Any::Complex(made) => made.settle(opts, exec),
        }
    }

    /// What the round measured, as it was ordered.
    fn print(&self, round: usize) {
        let (name, engines, rounds) = match self {
            Any::Real(made) => (&made.name, &made.engines, &made.rounds),
            Any::Complex(made) => (&made.name, &made.engines, &made.rounds),
        };
        for (engine, measured) in engines.iter().zip(&rounds[round]) {
            println!(
                "measured {name} round {round} {engine:<6} real {}, seeded {}, again {}, third {}",
                seconds(measured.secs[REAL]),
                seconds(measured.secs[SEEDED]),
                seconds(measured.secs[AGAIN]),
                seconds(measured.secs[THIRD]),
            );
        }
    }

    fn into_trials(self, statistic: Statistic, base_seed: u64) -> Vec<Trial> {
        match self {
            Any::Real(made) => made.into_trials(statistic, base_seed),
            Any::Complex(made) => made.into_trials(statistic, base_seed),
        }
    }
}

/// The call on its recorded and on its generated operands, each with its
/// rounding allowance evaluated, and the block both are timed from; with
/// the process's peak resident size right after the seeded operands were
/// made.
fn prepare<T>(
    bundle: &AnchorBundle,
    manifest: &SeedManifest,
    base_seed: u64,
    row: &Row,
    site: &Site,
    plan: &SitePlan,
    exec: &mut Exec<'_>,
) -> Result<Prepared<T>, String>
where
    T: BenchElem + SeedElem,
{
    // Before any timed call, and before the recorded operands are read: the
    // seeded operands of the row's tensors, at the reference extents.
    let start = Instant::now();
    let seeded = call::seeded::<T>(manifest, base_seed, row, site, plan, &[], exec, None)?;
    let generation = (
        start.elapsed().as_secs_f64(),
        (seeded.bytes / std::mem::size_of::<T>() as u64).max(1),
    );
    let peak = peak_rss_bytes();
    // Still outside the timed region: the allowance the engines' outputs
    // are read against when their sums cancel.
    let seeded = seeded.with_rounding_bound(exec)?;
    let real = call::recorded::<T>(bundle, row, site, plan)?.with_rounding_bound(exec)?;
    let mut prepared = Prepared::new(
        real,
        seeded,
        generation,
        peak,
        (row.gemm.m, row.gemm.n, row.gemm.k, row.gemm.batch),
    )?;
    prepared.fingerprint();
    Ok(prepared)
}

/// One measurement: an arm's values copied into the block, the call's output
/// buffer cleared, then every engine once, in the engine order, each writing
/// into that buffer.  Returns what the engines measured, and where each of
/// them wrote; whether that is the call's buffer is [`round_of`]'s to say.
///
/// # Errors
///
/// The copy is not its source.
fn measure<T>(
    prepared: &mut Prepared<T>,
    arm: Arm,
    bench: &BenchOptions,
    exec: &mut Exec<'_>,
) -> Result<Measured<T>, String>
where
    T: BenchElem + SeedElem,
{
    let name = prepared.name.as_str();
    let source = &prepared.sources[arm.source()];
    // The copy is why every arm is timed at one place: what is not its
    // source, bit for bit, would time other values than it says.
    prepared
        .slot
        .fill(&source.arrays, &source.which)
        .map_err(|error| format!("{name}: the {} operands: {error}", arm.name()))?;
    let inputs = Inputs {
        a: prepared.slot.part(prepared.ab[0]),
        b: prepared.slot.part(prepared.ab[1]),
        conj_b: prepared.conj_b,
        recorded: source.output.as_deref(),
        allowance: source.allowance.as_deref(),
    };
    // Outside anything timed, the one buffer of the call is cleared.  Every
    // engine then writes it with beta = 0 and reads none of what it held;
    // clearing it keeps what a buffer newly allocated for each measurement
    // gave, that an element no engine writes reads zero, and not the value
    // of the measurement before.
    prepared.output.fill(<T as Element>::zero());
    Ok(run_operands_into(
        &prepared.sized,
        bench,
        exec,
        &inputs,
        None,
        &mut prepared.output,
    ))
}

/// Whether every engine wrote its output into the call's buffer at `at`:
/// `Ok` when each did; otherwise the error that says which engine wrote
/// where, or that where one wrote is not known.
fn at_one_place<T>(name: &str, at: usize, measured: &Measured<T>) -> Result<(), String> {
    for row in &measured.rows {
        let told = measured
            .written
            .iter()
            .find(|(engine, _)| engine == &row.engine);
        match told {
            Some((_, written)) if *written == at => {}
            Some((engine, written)) => {
                return Err(format!(
                    "{name}: {engine} wrote its output at {written:#x}, not into the call's output \
                     buffer at {at:#x}"
                ));
            }
            None => {
                return Err(format!(
                    "{name}: where {} wrote its output is not known",
                    row.engine
                ));
            }
        }
    }
    Ok(())
}

/// Where the engine `engine` wrote its output in a measurement.
fn wrote_at<T>(measured: &Measured<T>, engine: &str) -> Option<usize> {
    measured
        .written
        .iter()
        .find(|(name, _)| name == engine)
        .map(|(_, at)| *at)
}

/// One round of a call: the four measurements, each every engine once.
fn measure_round<T>(
    prepared: &mut Prepared<T>,
    opts: &SeedOptions,
    exec: &mut Exec<'_>,
) -> Result<(), String>
where
    T: BenchElem + SeedElem,
{
    round_of(prepared, |arm, prepared| {
        measure(prepared, arm, &opts.bench, exec)
    })
}

/// [`measure_round`], on what measures an arm: each arm in turn, and a round
/// only when every engine of every arm wrote its output into the call's one
/// buffer ([`at_one_place`]).  A measurement written anywhere else makes no
/// round, and no later arm or round of the call is measured.
fn round_of<T>(
    prepared: &mut Prepared<T>,
    mut one: impl FnMut(Arm, &mut Prepared<T>) -> Result<Measured<T>, String>,
) -> Result<(), String>
where
    T: BenchElem,
{
    let name = prepared.name.clone();
    let buffer = prepared.output.as_ptr() as usize;
    let mut round: Vec<Round> = Vec::new();
    for arm in ARMS {
        let measured = one(arm, prepared)?;
        if measured.rows.is_empty() {
            return Err(format!(
                "{name}: no engine ran on the {} operands",
                arm.name()
            ));
        }
        at_one_place(&name, buffer, &measured)?;
        let engines: Vec<&str> = measured
            .rows
            .iter()
            .map(|row| row.engine.as_str())
            .collect();
        if round.is_empty() {
            prepared.engines = engines.iter().map(|engine| engine.to_string()).collect();
            round = vec![Round::empty(); engines.len()];
        } else if engines
            != prepared
                .engines
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
        {
            return Err(format!(
                "{name}: the {} measurement ran {}, not {}",
                arm.name(),
                engines.join(","),
                prepared.engines.join(",")
            ));
        }
        for (mine, row) in round.iter_mut().zip(&measured.rows) {
            mine.secs[arm as usize] = row.secs;
            mine.spread[arm as usize] = row.spread;
            mine.samples[arm as usize] = row.samples.clone();
            mine.agreement[arm as usize] = agreement_of(&measured, &row.engine);
            mine.mismatched[arm as usize] = row.notes.contains("MISMATCH");
            // Where this engine wrote, which [`at_one_place`] saw was the
            // call's one buffer.
            mine.output_at[arm as usize] = wrote_at(&measured, &row.engine);
        }
    }
    prepared.rounds.push(round);
    Ok(())
}

/// `seed-gate`.
pub fn run(opts: &SeedOptions, manifest: &SeedManifest, exec: &mut Exec<'_>) -> ExitCode {
    let bundle = match super::anchor_bundle(manifest, opts.anchor_bundle.as_deref()) {
        Ok(Some(bundle)) => bundle,
        Ok(None) => {
            eprintln!(
                "zqcbench: seed-gate needs the anchor bundle (--anchor-bundle DIR, or \
                 ZQCBENCH_ANCHOR_BUNDLE)"
            );
            return ExitCode::from(INCOMPLETE);
        }
        Err(error) => {
            eprintln!("zqcbench: {error}");
            return ExitCode::from(FAILED);
        }
    };
    for name in &opts.rows {
        if name != "all" && !manifest.rows.iter().any(|row| row.name() == *name) {
            crate::die(&format!(
                "--rows {name:?}: no row of that name in the manifest"
            ));
        }
    }
    // Without `--rows`: every available anchor row.
    let all = opts.rows.is_empty() || opts.rows.iter().any(|name| name == "all");
    print_environment(opts, manifest, Some(&bundle));
    println!(
        "rounds      : {} a call, every call once a round",
        opts.rounds
    );
    println!(
        "operands    : read from one page-aligned block a call; an arm's values are copied into \
         it before it is measured, and the copy checked against its source, bit for bit"
    );
    println!(
        "output      : one buffer a call, allocated before anything is timed; every engine writes \
         every measurement's output into it, cleared outside the timed region, and a measurement \
         written anywhere else is refused ({OUTPUT_POLICY})"
    );

    let base_seed = opts.base_seed(manifest);
    // A call the gate should have measured and could not.
    let mut not_run: Vec<String> = Vec::new();
    // Rows with no recorded operands to time against: not in the gate, and
    // listed so that nothing selected is left out silently.
    let mut without_operands: Vec<String> = Vec::new();
    let mut generation_peak: Option<u64> = None;
    // Every call is prepared before the first is measured: nothing is
    // generated or read while another is timed.
    let mut calls: Vec<Any> = Vec::new();
    for (index, row) in manifest.rows.iter().enumerate() {
        if !all && !opts.rows.contains(&row.name()) {
            continue;
        }
        if !row.anchor.available {
            let why = match (&row.anchor.eligible, &row.anchor.reason) {
                (true, Some(reason)) => format!("an eligible anchor row, but {reason}"),
                (true, None) => {
                    "an eligible anchor row, but the bundle holds no operands of it".to_string()
                }
                (false, _) => "not an anchor row: its operands are not recorded".to_string(),
            };
            without_operands.push(format!("{}: {why}", row.name()));
            continue;
        }
        let site = manifest.canonical_site(index);
        {
            let plan = manifest.plan(&site).unwrap_or_else(|problems| {
                panic!(
                    "{}: an available anchor plans: {problems:?}",
                    site.name(row)
                )
            });
            let made = if call::all_real(manifest, &plan) {
                prepare::<f64>(&bundle, manifest, base_seed, row, &site, &plan, exec)
                    .map(|made| Any::Real(Box::new(made)))
            } else {
                prepare::<Complex<f64>>(&bundle, manifest, base_seed, row, &site, &plan, exec)
                    .map(|made| Any::Complex(Box::new(made)))
            };
            match made {
                Ok(made) => {
                    generation_peak =
                        Some(generation_peak.unwrap_or(0).max(made.peak().unwrap_or(0)));
                    calls.push(made);
                }
                Err(error) => not_run.push(format!("{}: {error}", site.name(row))),
            }
        }
    }
    // Before the first round that counts, every call is measured once more
    // and the result dropped, so that no measurement that counts is the
    // first of its call ([`Prepared::settle`]).
    for made in &mut calls {
        if let Err(error) = made.settle(opts, exec) {
            made.fail();
            not_run.push(format!("{}: before the first round: {error}", made.name()));
        }
    }
    // Round by round: every call once, then the next round.
    for round in 0..opts.rounds {
        for made in &mut calls {
            if made.failed() {
                continue;
            }
            match made.measure(opts, exec) {
                Ok(()) => made.print(round),
                Err(error) => {
                    made.fail();
                    not_run.push(format!("{}: round {round}: {error}", made.name()));
                }
            }
        }
    }
    let mut trials: Vec<Trial> = Vec::new();
    for made in calls {
        trials.extend(made.into_trials(opts.bench.statistic, base_seed));
    }
    report(opts, &trials, &not_run, &without_operands, generation_peak);
    if let Some(path) = &opts.csv {
        write_csv(path, opts, &trials);
    }
    let disagreed = trials
        .iter()
        .any(|trial| trial.mismatch() || trial.disagreed());
    if disagreed {
        eprintln!(
            "zqcbench: seed-gate: the engines disagreed, or one did not reproduce the recorded \
             output"
        );
    } else if trials.is_empty() && not_run.is_empty() {
        eprintln!(
            "zqcbench: seed-gate measured nothing: no selected row has its recorded operands in \
             the bundle"
        );
    }
    verdict(
        disagreed,
        !not_run.is_empty() || trials.is_empty(),
        trials.iter().any(Trial::departed),
    )
}

/// The gate's exit status.  A disagreement of the engines is a failure
/// wherever it happens.  A call that should have been measured and was not,
/// or nothing measured at all, is incomplete: a gate that ran nothing has
/// not held.
fn verdict(disagreed: bool, incomplete: bool, departed: bool) -> ExitCode {
    if disagreed || (!incomplete && departed) {
        ExitCode::from(FAILED)
    } else if incomplete {
        ExitCode::from(INCOMPLETE)
    } else {
        ExitCode::SUCCESS
    }
}

/// The table, what it says, and what was left out.
fn report(
    opts: &SeedOptions,
    trials: &[Trial],
    not_run: &[String],
    without_operands: &[String],
    generation_peak: Option<u64>,
) {
    let engines: Vec<&str> = {
        let mut seen: Vec<&str> = Vec::new();
        for trial in trials {
            if !seen.contains(&trial.engine.as_str()) {
                seen.push(&trial.engine);
            }
        }
        seen
    };
    let mut said: Vec<&str> = Vec::new();
    for trial in trials {
        if !said.contains(&trial.call.as_str()) {
            said.push(&trial.call);
        }
    }
    let calls = said.len();
    println!(
        "\n== the gate on {} thread(s): {} call(s) through {} engine(s), real against seeded \
         operands, {} round(s) a call",
        opts.threads,
        calls,
        engines.len(),
        opts.rounds,
    );
    let mut table = Table::new(&[
        "call",
        "engine",
        "real",
        "seeded",
        "again",
        "third",
        "seeded/real",
        "again/real",
        "third/real",
        "spread r,s,a,t",
        "agreement s,a,t",
        "B conjugate",
        "verdict",
    ]);
    for trial in trials {
        let agreement = |arm: usize| match trial.agreement(arm) {
            None => "-".to_string(),
            Some(apart) if apart.relative <= TOLERANCE => format!("{:.0e}", apart.relative),
            // Held only to the contraction's rounding allowance.
            Some(apart) => format!("{:.0e}b", apart.relative),
        };
        table.row(vec![
            trial.call.clone(),
            trial.engine.clone(),
            seconds(trial.secs[REAL]),
            seconds(trial.secs[SEEDED]),
            seconds(trial.secs[AGAIN]),
            seconds(trial.secs[THIRD]),
            format!("{:.3}", trial.ratio()),
            format!("{:.3}", trial.null()),
            format!("{:.3}", trial.third()),
            [REAL, SEEDED, AGAIN, THIRD]
                .map(|arm| trial.spread(arm))
                .map(|spread| format!("{spread:.3}"))
                .join(","),
            format!(
                "{},{},{}",
                agreement(SEEDED),
                agreement(AGAIN),
                agreement(THIRD)
            ),
            trial.conj.name().to_string(),
            if trial.mismatch() {
                "MISMATCH"
            } else if trial.departed() {
                "DEPARTS"
            } else {
                "within noise"
            }
            .to_string(),
        ]);
    }
    table.print();

    // Where everything was, and what the values are like: once a call.
    let mut placed: Vec<&str> = Vec::new();
    for trial in trials {
        if placed.contains(&trial.call.as_str()) {
            continue;
        }
        placed.push(&trial.call);
        let buffers = if trial.buffers.len() == 1 {
            format!("A and B at {:#x}", trial.buffers[0])
        } else {
            trial
                .buffers
                .iter()
                .enumerate()
                .map(|(part, &at)| format!("{} at {at:#x}", ['A', 'B'][part]))
                .collect::<Vec<_>>()
                .join(", ")
        };
        println!(
            "   {}: operands in one page-aligned block of {} ({buffers}); {}; {}",
            trial.call,
            size(trial.block_bytes),
            trial.resident.describe(),
            outputs(trial),
        );
        println!("      {}", values(&trial.census));
    }
    for line in not_run {
        println!("   NOT RUN: {line}");
    }
    if !without_operands.is_empty() {
        println!("   rows with no recorded operands, so not in the gate:");
        for line in without_operands {
            println!("      {line}");
        }
    }
    if trials.iter().any(|trial| trial.disagreed()) {
        println!(
            "   b: the engines' outputs agreed only to the contraction's rounding allowance, not \
             to 1e-10 relatively (sums that cancel); the CSV carries both"
        );
    }

    println!("\n== summaries (geometric means; the rows above are the result, this is not)");
    for engine in &engines {
        let mine = || trials.iter().filter(|trial| trial.engine == *engine);
        println!(
            "   {engine:<6}: seeded/real {:.3}, largest departure {:.1}%; the null {:.3}, largest \
             {:.1}%; the third measurement {:.3}, largest {:.1}%; {} of {} call(s) depart",
            geomean(mine(), Trial::ratio),
            100.0
                * mine()
                    .map(|trial| departure(trial.ratio()))
                    .fold(0.0, f64::max),
            geomean(mine(), Trial::null),
            100.0
                * mine()
                    .map(|trial| departure(trial.null()))
                    .fold(0.0, f64::max),
            geomean(mine(), Trial::third),
            100.0
                * mine()
                    .map(|trial| departure(trial.third()))
                    .fold(0.0, f64::max),
            mine().filter(|trial| trial.departed()).count(),
            mine().count(),
        );
    }
    if trials.is_empty() {
        println!("   nothing was measured");
        return;
    }
    if !trials.iter().any(Trial::departed) {
        println!(
            "   no call departs in this run: the seeded operands timed within {:.1}% of the \
             recorded ones of every call, where this run's own null was at most {:.1}%.  That is \
             the bound measured here -- {} thread(s), statistic {:?}, {} round(s) of {} sample(s) \
             after {} ms of priming, these operands on this machine -- and not a claim for other \
             conditions",
            100.0
                * trials
                    .iter()
                    .map(|trial| departure(trial.ratio()))
                    .fold(0.0, f64::max),
            100.0
                * trials
                    .iter()
                    .map(|trial| departure(trial.null()))
                    .fold(0.0, f64::max),
            opts.threads,
            opts.bench.statistic,
            opts.rounds,
            opts.bench.reps,
            opts.bench.prime_ms,
        );
    }
    println!(
        "   generating the seeded operands: {:.3} s at most for a call, {:.2} M elements/s at \
         least; the process's peak resident size after a generation was {} (a cumulative \
         high-water mark, which includes the calls read before).  Both are outside the timed \
         region",
        trials
            .iter()
            .map(|trial| trial.generation.0)
            .fold(0.0, f64::max),
        trials
            .iter()
            .filter(|trial| trial.generation.0 > 0.0)
            .map(|trial| trial.generation.1 as f64 / trial.generation.0 / 1e6)
            .fold(f64::INFINITY, f64::min),
        generation_peak.map_or("not read".to_string(), size),
    );
    println!(
        "   a call departs when |seeded/real - 1| exceeds twice |again/real - 1| and at least \
         {:.0}%.  Every call here is at the reference extents; away from them nothing is \
         measured",
        100.0 * LEAST_DEPARTURE
    );
}

/// Where the outputs of a call's measurements were, for a report.
fn outputs(trial: &Trial) -> String {
    let at = trial.outputs();
    match at.len() {
        1 => format!(
            "every engine wrote the output, {} element(s), into the call's one buffer at {:#x}",
            trial.output_len, at[0]
        ),
        0 => "where the output buffer was is not known".to_string(),
        _ => format!(
            "the output was written at {} address(es) over the run, {} to {:#x}: not the call's one \
             buffer, and the CSV says which measurement had which",
            at.len(),
            at.first()
                .map_or(String::new(), |first| format!("{first:#x}")),
            at[at.len() - 1]
        ),
    }
}

/// What the values of the two sources are like, for a report.
fn values(census: &[Census; 2]) -> String {
    let one = |what: &str, census: &Census| {
        format!(
            "{what}: {} elements, {} zero, {} subnormal",
            census.elements, census.zero, census.subnormal
        )
    };
    [one("recorded", &census[0]), one("generated", &census[1])].join("; ")
}

/// The CSV's columns, in order.
const COLUMNS: &[&str] = &[
    "call",
    "engine",
    "dtype",
    "threads",
    "m",
    "n",
    "k",
    "batch",
    "real_s",
    "seeded_s",
    "real_again_s",
    "seeded_over_real",
    "real_again_over_real",
    "spread_real",
    "spread_seeded",
    "spread_real_again",
    "agreement_seeded",
    "agreement_real_again",
    "allowance_seeded",
    "allowance_real_again",
    "mismatch",
    "b_conjugate",
    "operand_scope",
    "away_from_reference_extents",
    "generation_s",
    "generated_elements",
    "tcontract_rs_commit",
    "cpu",
    "core_set",
    "build_flags",
    "profile",
    "prime_ms",
    "reps",
    "statistic",
    "round",
    "rounds",
    "order",
    "real_third_s",
    "real_third_over_real",
    "seeded_over_real_again",
    "spread_real_third",
    "agreement_real_third",
    "allowance_real_third",
    "samples_real",
    "samples_seeded",
    "samples_real_again",
    "samples_real_third",
    "output_real",
    "output_seeded",
    "output_real_again",
    "output_real_third",
    "output_elements",
    "output_policy",
    "buffer_a",
    "buffer_b",
    "buffer_bytes",
    "buffer_anon_huge_kb",
    "buffer_numa",
    "real_elements",
    "real_zero",
    "real_subnormal",
    "seeded_elements",
    "seeded_zero",
    "seeded_subnormal",
    "real_sha256",
    "seeded_sha256",
    "base_seed",
];

/// What one CSV row says of each measurement: the time, its spread, its
/// samples, the engine's distance from the first one and where the output
/// was.
struct Cells {
    secs: [f64; 4],
    spread: [f64; 4],
    samples: [String; 4],
    agreement: [Option<Distance>; 4],
    output: [Option<usize>; 4],
}

/// The measurements as CSV: a row per call, engine and round, then one for
/// the whole run (`round` is `all`: over every sample, and no samples of
/// its own), with what they are read against.
fn write_csv(path: &Path, opts: &SeedOptions, trials: &[Trial]) {
    let mut text = format!("{}\n", COLUMNS.join(","));
    for trial in trials {
        for round in 0..trial.rounds.len() {
            text.push_str(&trial.csv_row(opts, Some(round)));
            text.push('\n');
        }
        text.push_str(&trial.csv_row(opts, None));
        text.push('\n');
    }
    match std::fs::write(path, text) {
        Ok(()) => println!("\nwrote {}", path.display()),
        Err(error) => eprintln!("zqcbench: cannot write {}: {error}", path.display()),
    }
}

impl Trial {
    /// One CSV row: of the round `round`, or of the whole run when `None`.
    fn csv_row(&self, opts: &SeedOptions, round: Option<usize>) -> String {
        let relative = |apart: Option<Distance>| {
            apart.map_or_else(String::new, |apart| format!("{:.3e}", apart.relative))
        };
        let used = |apart: Option<Distance>| {
            apart
                .and_then(|apart| apart.excess)
                .map_or_else(String::new, |used| format!("{used:.3e}"))
        };
        let list = |samples: &[f64]| {
            samples
                .iter()
                .map(|secs| format!("{secs:.9e}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let address = |at: Option<usize>| at.map_or_else(String::new, |at| format!("{at:#x}"));
        let shown = match round {
            Some(round) => {
                let round = &self.rounds[round];
                Cells {
                    secs: round.secs,
                    spread: round.spread,
                    samples: round.samples.each_ref().map(|samples| list(samples)),
                    agreement: round.agreement,
                    output: round.output_at,
                }
            }
            None => Cells {
                secs: self.secs,
                spread: [REAL, SEEDED, AGAIN, THIRD].map(|arm| self.spread(arm)),
                samples: std::array::from_fn(|_| String::new()),
                agreement: std::array::from_fn(|arm| self.agreement(arm)),
                output: [None; 4],
            },
        };
        let Cells {
            secs,
            spread,
            samples,
            agreement,
            output,
        } = shown;
        let over = |numerator: usize, denominator: usize| {
            format!("{:.6}", secs[numerator] / secs[denominator])
        };
        let cells = [
            self.call.clone(),
            self.engine.clone(),
            self.dtype.to_string(),
            opts.threads.to_string(),
            self.gemm.0.to_string(),
            self.gemm.1.to_string(),
            self.gemm.2.to_string(),
            self.gemm.3.to_string(),
            format!("{:.9e}", secs[REAL]),
            format!("{:.9e}", secs[SEEDED]),
            format!("{:.9e}", secs[AGAIN]),
            over(SEEDED, REAL),
            over(AGAIN, REAL),
            format!("{:.4}", spread[REAL]),
            format!("{:.4}", spread[SEEDED]),
            format!("{:.4}", spread[AGAIN]),
            relative(agreement[SEEDED]),
            relative(agreement[AGAIN]),
            used(agreement[SEEDED]),
            used(agreement[AGAIN]),
            if self.mismatch() { "yes" } else { "no" }.to_string(),
            self.conj.name().to_string(),
            self.scope.to_string(),
            "not_applicable".to_string(),
            format!("{:.6}", self.generation.0),
            self.generation.1.to_string(),
            recorded("ZQCBENCH_TCONTRACT_COMMIT", "not recorded"),
            cpu_model().unwrap_or_else(|| "not recorded".to_string()),
            recorded("ZQCBENCH_CPUS", "not pinned"),
            recorded("ZQCBENCH_BUILD_FLAGS", "not recorded"),
            if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            }
            .to_string(),
            opts.bench.prime_ms.to_string(),
            opts.bench.reps.to_string(),
            format!("{:?}", opts.bench.statistic),
            round.map_or_else(|| "all".to_string(), |round| round.to_string()),
            self.rounds.len().to_string(),
            ORDER.to_string(),
            format!("{:.9e}", secs[THIRD]),
            over(THIRD, REAL),
            over(SEEDED, AGAIN),
            format!("{:.4}", spread[THIRD]),
            relative(agreement[THIRD]),
            used(agreement[THIRD]),
            samples[REAL].clone(),
            samples[SEEDED].clone(),
            samples[AGAIN].clone(),
            samples[THIRD].clone(),
            address(output[REAL]),
            address(output[SEEDED]),
            address(output[AGAIN]),
            address(output[THIRD]),
            self.output_len.to_string(),
            OUTPUT_POLICY.to_string(),
            self.buffers
                .first()
                .map_or_else(String::new, |at| format!("{at:#x}")),
            self.buffers
                .get(1)
                .map_or_else(String::new, |at| format!("{at:#x}")),
            self.block_bytes.to_string(),
            self.resident.cells()[0].clone(),
            self.resident.cells()[1].clone(),
            self.census[0].cells()[0].clone(),
            self.census[0].cells()[1].clone(),
            self.census[0].cells()[2].clone(),
            self.census[1].cells()[0].clone(),
            self.census[1].cells()[1].clone(),
            self.census[1].cells()[2].clone(),
            self.digests[0].clone(),
            self.digests[1].clone(),
            format!("{:#x}", self.base_seed),
        ];
        cells
            .iter()
            .map(crate::report::csv_field)
            .collect::<Vec<_>>()
            .join(",")
    }
}
