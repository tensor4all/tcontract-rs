//! What the gate answers, and how it measures.

use std::process::ExitCode;

use num_complex::Complex;
use tcontract_bench::seed::generator::SeedElem;
use tcontract_bench::seed::manifest::SeedManifest;
use tcontract_exec::Exec;
use tcontract_kernel::Element;

use super::super::call::{self, Call};
use super::super::SeedOptions;
use super::{
    at_one_place, departs, departure, measure, measure_round, round_of, spread_of, Arm, Census,
    Conj, Facts, Prepared, Round, Trial, AGAIN, COLUMNS, LEAST_DEPARTURE, OUTPUT_POLICY, REAL,
    SEEDED, THIRD,
};
use super::{verdict, FAILED, INCOMPLETE};
use crate::engines::run::{run_operands, run_operands_into};
use crate::engines::{distance, BenchElem, Distance, Measured, Statistic};
use crate::report::Row;

/// The engines this binary has, in their declared order.
const ENGINES: &[&str] = crate::ENGINE_ORDER;

/// Runs `f` with an `Exec` of one thread.
pub(super) fn with_exec<R>(f: impl FnOnce(&mut Exec<'_>) -> R) -> R {
    tcontract_bench::threads::BenchThreads::new(1, |_| ()).with_exec(|exec, _| f(exec))
}

#[test]
fn nothing_measured_is_not_a_gate_that_held() {
    assert_eq!(verdict(false, false, false), ExitCode::SUCCESS);
    assert_eq!(verdict(false, false, true), ExitCode::from(FAILED));
    // A call not run -- one whose output was not written into the call's
    // buffer is not run either -- or nothing measured at all.
    assert_eq!(verdict(false, true, false), ExitCode::from(INCOMPLETE));
    // A disagreement outranks a call that was not run.
    assert_eq!(verdict(true, true, false), ExitCode::from(FAILED));
}

#[test]
fn a_call_departs_only_beyond_its_own_null_and_the_least_departure() {
    assert_eq!(LEAST_DEPARTURE, 0.05);
    assert!(!departs(1.0, 1.0));
    // Up to the least departure, whatever the null.
    assert!(!departs(1.049, 1.0));
    assert!(!departs(0.951, 1.0));
    // Beyond it, with a quiet null.
    assert!(departs(1.051, 1.0));
    assert!(departs(0.949, 1.0));
    // A null half as large as the ratio covers it; a smaller one does not.
    assert!(!departs(1.10, 1.055));
    assert!(!departs(0.90, 0.945));
    assert!(departs(1.10, 1.045));
    assert!(departs(0.90, 0.955));
    // A null on the other side counts the same.
    assert!(!departs(1.10, 0.95));
    assert!(departure(0.9) > departure(0.95));
}

/// Whether two optional distances are the same one.
fn same(found: Option<Distance>, wanted: Option<Distance>) -> bool {
    let key = |apart: Distance| (apart.relative.to_bits(), apart.excess.map(f64::to_bits));
    found.map(key) == wanted.map(key)
}

/// A round of samples, per measurement; its times are the samples' medians.
fn round(samples: [[f64; 4]; 4], output_at: [Option<usize>; 4]) -> Round {
    let mut round = Round::empty();
    for (arm, samples) in samples.into_iter().enumerate() {
        round.secs[arm] = Statistic::Median.of(&samples);
        round.spread[arm] = spread_of(&samples);
        round.samples[arm] = samples.to_vec();
        round.output_at[arm] = output_at[arm];
    }
    round
}

fn facts() -> Facts {
    Facts {
        call: "corpus/case".to_string(),
        gemm: (2, 3, 4, 5),
        scope: "a scope",
        conj: Conj::None,
        generation: (0.5, 1000),
        census: [Census::default(); 2],
        buffers: vec![0x1000, 0x2000],
        block_bytes: 2 * super::place::PAGE as u64,
        resident: super::place::Resident::default(),
        digests: ["a".to_string(), "b".to_string()],
        base_seed: 0x5EED,
        output_len: 6,
    }
}

/// A trial of two rounds, whose samples do not lie the same way from round
/// to round.
fn trial(statistic: Statistic) -> Trial {
    let rounds = vec![
        round(
            [
                [3.0, 1.0, 2.0, 3.0],
                [8.0, 4.0, 6.0, 8.0],
                [2.5, 1.5, 2.0, 2.0],
                [2.0, 2.0, 2.0, 2.0],
            ],
            [Some(0x7000), Some(0x8000), Some(0x7000), None],
        ),
        round(
            [
                [5.0, 9.0, 7.0, 5.0],
                [14.0, 10.0, 12.0, 10.0],
                [3.0, 5.0, 4.0, 4.0],
                [4.0, 4.0, 4.0, 4.0],
            ],
            [Some(0x9000); 4],
        ),
    ];
    Trial::new(&facts(), "plan".to_string(), "c64", rounds, statistic)
}

#[test]
fn the_time_of_a_measurement_is_the_declared_statistic_of_its_every_sample() {
    // Recorded: 3, 1, 2, 5, 9, 7.  Seeded: 8, 4, 6, 14, 10, 12.
    let median = trial(Statistic::Median);
    assert_eq!(median.rounds.len(), 2);
    assert_eq!(median.rounds[0].secs[REAL], 2.5);
    assert_eq!(median.rounds[1].secs[REAL], 6.0);
    // Not a median of the rounds' medians (that would be 4.25).
    assert_eq!(median.secs, [4.0, 9.0, 2.75, 3.0]);
    assert!((median.ratio() - 2.25).abs() < 1e-12);
    assert!((median.null() - 0.6875).abs() < 1e-12);
    assert!((median.third() - 0.75).abs() < 1e-12);
    assert_eq!(median.spread(REAL), 8.0);
    assert_eq!(median.spread(SEEDED), 2.5);
    assert!(median.departed(), "the seeded operands took 2.25 times");

    let best = trial(Statistic::Best);
    assert_eq!(best.secs, [1.0, 4.0, 1.5, 2.0]);
    assert_eq!(best.outputs(), [0x7000, 0x8000, 0x9000]);
}

#[test]
fn an_engine_that_disagreed_once_disagreed() {
    let mut trial = trial(Statistic::Median);
    assert!(!trial.disagreed());
    let tight = Distance {
        relative: 1e-13,
        excess: None,
    };
    // Held only to the allowance, or to nothing.
    let bounded = Distance {
        relative: 1e-6,
        excess: Some(0.5),
    };
    let apart = Distance {
        relative: 1e-6,
        excess: Some(12.0),
    };
    trial.rounds[0].agreement[SEEDED] = Some(tight);
    assert!(!trial.disagreed());
    trial.rounds[1].agreement[AGAIN] = Some(bounded);
    assert!(!trial.disagreed());
    assert!(same(trial.agreement(SEEDED), Some(tight)));
    trial.rounds[1].agreement[SEEDED] = Some(apart);
    assert!(trial.disagreed());
    // One that does not agree outranks one that does.
    assert!(same(trial.agreement(SEEDED), Some(apart)));
    assert!(same(trial.agreement(THIRD), None));
    assert!(!trial.mismatch());
    trial.rounds[0].mismatched[REAL] = true;
    assert!(trial.mismatch());
}

/// The options of a quick measurement.
pub(super) fn options(statistic: &str) -> SeedOptions {
    SeedOptions::parse(
        &[
            "--reps".to_string(),
            "2".to_string(),
            "--prime-ms".to_string(),
            "0".to_string(),
            "--statistic".to_string(),
            statistic.to_string(),
        ],
        1,
    )
}

/// Two calls of a small row on the same generated operands, each with its
/// rounding allowance evaluated; the second stands in for the recorded one.
pub(super) fn calls_as<T>(row: &str) -> (Call<T>, Call<T>)
where
    T: BenchElem + SeedElem,
{
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let index = manifest
        .rows
        .iter()
        .position(|found| found.name() == row)
        .expect("a row of the manifest");
    let row = &manifest.rows[index];
    let site = manifest.canonical_site(index);
    let plan = manifest
        .plan(&site)
        .expect("a row that plans at the reference extents");
    let made = |exec: &mut Exec<'_>| {
        call::seeded::<T>(
            &manifest,
            manifest.base_seed_default,
            row,
            &site,
            &plan,
            &[],
            exec,
            None,
        )
        .and_then(|call| call.with_rounding_bound(exec))
        .expect("the call is made")
    };
    (with_exec(made), with_exec(made))
}

pub(super) fn calls(row: &str) -> (Call<Complex<f64>>, Call<Complex<f64>>) {
    calls_as(row)
}

/// The call prepared for the gate.
fn prepared<T>(real: Call<T>, seeded: Call<T>) -> Prepared<T>
where
    T: BenchElem + SeedElem,
{
    Prepared::new(real, seeded, (0.0, 0), None, (1, 1, 1, 1)).expect("the call is prepared")
}

/// Free blocks of the output's size around live ones: what the allocator
/// has to hand out between two measurements.
struct Shaped<T> {
    /// What stays allocated: a block between the two free ones, and one
    /// after the higher.
    live: Vec<Vec<T>>,
}

impl<T: Element> Shaped<T> {
    /// Two free blocks of `len` elements, the lower one freed first, with a
    /// live block between them and a live one after the higher: two places
    /// of the output's size for the allocator to hand out between
    /// measurements.  A runner that allocated the output afresh for each
    /// measurement took two blocks of that size a measurement -- the output,
    /// and the copy of the first engine's -- out of whichever free ones it
    /// was given; this gate has none to take.
    fn new(len: usize) -> Shaped<T> {
        let mut blocks: Vec<Vec<T>> = (0..6).map(|_| vec![<T as Element>::zero(); len]).collect();
        blocks.sort_by_key(|block| block.as_ptr() as usize);
        let mut live = Vec::with_capacity(4);
        for (at, block) in blocks.into_iter().enumerate() {
            if !matches!(at, 1 | 4) {
                live.push(block);
            }
        }
        Shaped { live }
    }
}

/// Measures `rounds` rounds, a measurement at a time, with two free blocks
/// of the output's size shaped before the first and kept so, and strings
/// that come and go: allocated before the recorded measurements, gone after
/// the others.  Returns `(round, engine, where the engine wrote)`.
fn measured_between<T>(
    prepared: &mut Prepared<T>,
    opts: &SeedOptions,
    exec: &mut Exec<'_>,
    rounds: usize,
) -> Vec<(usize, String, usize)>
where
    T: BenchElem + SeedElem,
{
    let shaped = Shaped::<T>::new(prepared.output.len());
    let mut strings: Vec<String> = Vec::new();
    let mut out = Vec::new();
    for round in 0..rounds {
        for arm in [Arm::Real, Arm::Seeded, Arm::Again, Arm::Third] {
            if matches!(arm, Arm::Real | Arm::Again) {
                strings = (0..8).map(|n| format!("held-{n}")).collect();
            }
            let measured =
                measure(prepared, arm, &opts.bench, exec).expect("a measurement is made");
            assert!(
                measured.outputs.is_empty(),
                "no engine hands an output back: the buffer is the call's"
            );
            for (engine, at) in &measured.written {
                out.push((round, engine.clone(), *at));
            }
            if matches!(arm, Arm::Seeded | Arm::Third) {
                strings = Vec::new();
            }
        }
    }
    std::hint::black_box((&shaped.live, &strings));
    out
}

/// What a measurement of every engine wrote: every engine at `at`, over
/// `rounds` rounds of the four measurements.
fn assert_one_place(written: &[(usize, String, usize)], at: usize, rounds: usize) {
    assert_eq!(written.len(), rounds * 4 * ENGINES.len());
    for (round, engine, wrote) in written {
        assert_eq!(*wrote, at, "round {round}, {engine}");
    }
    for engine in ENGINES {
        assert_eq!(
            written
                .iter()
                .filter(|(_, measured, _)| measured == engine)
                .count(),
            rounds * 4,
            "{engine} was measured"
        );
    }
}

/// The base seed of the vendored manifest.
fn base_seed() -> u64 {
    SeedManifest::vendored()
        .expect("the vendored manifest")
        .base_seed_default
}

#[test]
fn every_arm_is_measured_at_one_place_and_the_block_holds_what_it_says() {
    let (real, seeded) = calls("pbc_r_ri_gdf_hf_corpus/coulomb.matrix");
    assert!(!real.alias());
    let output_len = real.sized.elems_c();
    let opts = options("median");
    with_exec(|exec| {
        let mut prepared = prepared(real, seeded);
        assert_eq!(prepared.ab, [0, 1]);
        assert_eq!(prepared.slot.arrays(), 2);
        for part in 0..2 {
            assert_eq!(prepared.slot.address(part) % super::place::PAGE, 0);
        }
        assert_eq!(prepared.output.len(), output_len);
        let at = prepared.output.as_ptr() as usize;
        // The round that is dropped leaves nothing.
        prepared.settle(&opts, exec).expect("settled");
        assert!(prepared.rounds.is_empty() && prepared.engines.is_empty());
        for _ in 0..2 {
            measure_round(&mut prepared, &opts, exec).expect("a round is measured");
        }
        assert_eq!(prepared.output.as_ptr() as usize, at);
        assert_eq!(prepared.engines, ENGINES);
        assert_eq!(prepared.rounds.len(), 2);
        for engine in &prepared.rounds {
            assert_eq!(engine.len(), ENGINES.len());
            for mine in engine {
                for arm in [REAL, SEEDED, AGAIN, THIRD] {
                    assert_eq!(mine.samples[arm].len(), 2);
                    assert!(mine.secs[arm] > 0.0);
                    assert!(!mine.mismatched[arm], "{arm}");
                }
                // Who wrote in it does not change where it was.
                assert!(mine.output_at[REAL].is_some());
                assert_eq!(mine.output_at, [Some(at); 4]);
            }
        }
        // The last measurement was of the recorded operands a third time.
        assert_eq!(prepared.slot.part(0), prepared.sources[0].arrays[0]);
        assert_eq!(prepared.slot.part(1), prepared.sources[0].arrays[1]);
        let trials = prepared.into_trials(opts.bench.statistic, base_seed());
        assert_eq!(trials.len(), ENGINES.len());
        for trial in &trials {
            assert_eq!(trial.rounds.len(), 2);
            assert_eq!(trial.pooled[REAL].len(), 4);
            assert_eq!(trial.buffers.len(), 2);
            assert_eq!(trial.base_seed, base_seed());
            assert_eq!(trial.outputs(), [at]);
            assert_eq!(trial.output_len, output_len);
        }
    });
}

#[test]
fn the_output_stays_at_one_address_between_two_free_blocks_of_its_size() {
    // 3364 elements, 53824 bytes: the size of the output of the three calls
    // that were written at two addresses, by arm slot, in one of the ten
    // processes of job 14477915 (at one in the other nine).
    let (real, seeded) = calls("pbc_r_ri_gdf_hf_corpus/exchange.matrix");
    assert_eq!(real.sized.elems_c(), 3364);
    let opts = options("median");
    with_exec(|exec| {
        let mut prepared = prepared(real, seeded);
        let at = prepared.output.as_ptr() as usize;
        prepared.settle(&opts, exec).expect("settled");
        let written = measured_between(&mut prepared, &opts, exec, 3);
        assert_eq!(
            prepared.output.as_ptr() as usize,
            at,
            "the buffer is not moved"
        );
        assert_one_place(&written, at, 3);
        assert_eq!(prepared.rounds.len(), 0, "a measurement is not a round");
    });
}

#[test]
fn a_scalar_output_stays_at_one_address_between_strings_that_come_and_go() {
    // One element: with an output allocated for each measurement, this
    // buffer was written at 27 to 31 addresses in each of the ten processes
    // of job 14477915.
    let (real, seeded) = calls("pbc_r_ri_gdf_hf_corpus/energy.coulomb");
    assert_eq!(real.sized.elems_c(), 1);
    let opts = options("median");
    with_exec(|exec| {
        let mut prepared = prepared(real, seeded);
        let at = prepared.output.as_ptr() as usize;
        prepared.settle(&opts, exec).expect("settled");
        let written = measured_between(&mut prepared, &opts, exec, 8);
        assert_one_place(&written, at, 8);
        for _ in 0..8 {
            measure_round(&mut prepared, &opts, exec).expect("a round is measured");
        }
        for engine in &prepared.rounds {
            for mine in engine {
                assert_eq!(mine.output_at, [Some(at); 4]);
            }
        }
    });
}

#[test]
fn a_float64_call_writes_its_small_output_into_the_calls_one_buffer() {
    // 470 float64 elements, 3760 bytes: at 8 to 13 addresses in each of the
    // ten processes of job 14477915.  A cancelling sum, held to its
    // rounding allowance: the engines still agree through the call's buffer.
    let (real, seeded) = calls_as::<f64>("complex_ri_ghf_gks_corpus/coulomb.metric");
    assert_eq!(real.sized.elems_c(), 470);
    let opts = options("median");
    with_exec(|exec| {
        let mut prepared = prepared(real, seeded);
        let at = prepared.output.as_ptr() as usize;
        prepared.settle(&opts, exec).expect("settled");
        let written = measured_between(&mut prepared, &opts, exec, 3);
        assert_one_place(&written, at, 3);
        for _ in 0..8 {
            measure_round(&mut prepared, &opts, exec).expect("a round is measured");
        }
        for engine in &prepared.rounds {
            for mine in engine {
                assert_eq!(mine.output_at, [Some(at); 4]);
                for arm in [REAL, SEEDED, AGAIN, THIRD] {
                    assert!(!mine.mismatched[arm], "{arm}");
                }
            }
        }
    });
}

/// A report row of one engine, as the runner leaves it.
fn row_of(engine: &str) -> Row {
    Row {
        case: "corpus/case".to_string(),
        layout: "base".to_string(),
        base_case: "corpus/case".to_string(),
        dtype: "c64".to_string(),
        engine: engine.to_string(),
        threads: 1,
        m: 1,
        n: 1,
        k: 1,
        macs: 1,
        secs: 0.0,
        spread: 0.0,
        prepare_s: 0.0,
        gflops: 0.0,
        reg_a: 0.0,
        reg_b: 0.0,
        notes: String::new(),
        samples: Vec::new(),
    }
}

/// The two engines the fixtures report, whether or not this binary was built
/// with TBLIS: what the gate refuses is what a runner reported, not what was
/// compiled.
const REPORTED: [&str; 2] = ["plan", "tblis"];

/// A measurement of both engines, as the runner reports one: `plan` having
/// written its output at `plan_at`, `tblis` at `tblis_at`.
fn as_written(plan_at: usize, tblis_at: usize) -> Measured<Complex<f64>> {
    Measured {
        rows: REPORTED.iter().map(|engine| row_of(engine)).collect(),
        outputs: Vec::new(),
        agreement: Vec::new(),
        written: REPORTED
            .iter()
            .zip([plan_at, tblis_at])
            .map(|(engine, at)| (engine.to_string(), at))
            .collect(),
    }
}

#[test]
fn an_output_written_anywhere_else_than_the_calls_buffer_is_refused() {
    let buffer = 0x7f00_0000_1000usize;
    assert_eq!(
        at_one_place("corpus/case", buffer, &as_written(buffer, buffer)),
        Ok(())
    );

    // One engine elsewhere, out of two; the error says which and where.
    let elsewhere = 0x7f3c_6c33_3380usize;
    let refused =
        at_one_place("corpus/case", buffer, &as_written(buffer, elsewhere)).expect_err("refused");
    assert_eq!(
        refused,
        format!(
            "corpus/case: tblis wrote its output at {elsewhere:#x}, not into the call's output \
             buffer at {buffer:#x}"
        )
    );

    // Where an engine wrote is not known.
    let mut unknown = as_written(buffer, buffer);
    unknown.written.truncate(1);
    assert_eq!(
        at_one_place("corpus/case", buffer, &unknown).expect_err("refused"),
        "corpus/case: where tblis wrote its output is not known"
    );
    // Nothing measured is nothing to refuse: the caller says no engine ran.
    assert_eq!(
        at_one_place("corpus/case", buffer, &Measured::<Complex<f64>>::default()),
        Ok(())
    );
}

#[test]
fn a_round_is_made_only_when_every_measurement_wrote_into_the_calls_buffer() {
    let (real, seeded) = calls("pbc_r_ri_gdf_hf_corpus/coulomb.matrix");
    let opts = options("median");
    with_exec(|exec| {
        let mut prepared = prepared(real, seeded);
        prepared.settle(&opts, exec).expect("settled");
        let buffer = prepared.output.as_ptr() as usize;
        // What the runner reported in job 14477915 (4 threads, process 3):
        // the recorded measurements' output at one address, the seeded one's
        // at another.  No round is made of it -- not of the arm measured
        // before it either -- and none was recorded.
        let seeded_at = 0x7f3c_6c33_3380usize;
        let refused = round_of(&mut prepared, |arm, _| {
            Ok(if arm == Arm::Seeded {
                as_written(seeded_at, seeded_at)
            } else {
                as_written(buffer, buffer)
            })
        })
        .expect_err("no round is made");
        assert_eq!(
            refused,
            format!(
                "{}: plan wrote its output at {seeded_at:#x}, not into the call's output buffer \
                 at {buffer:#x}",
                prepared.name
            )
        );
        assert!(prepared.rounds.is_empty());
        // A measurement no engine made makes no round either.
        round_of(&mut prepared, |arm, _| {
            Ok(if arm == Arm::Third {
                Measured::default()
            } else {
                as_written(buffer, buffer)
            })
        })
        .expect_err("no round is made");
        assert!(prepared.rounds.is_empty());
        // Every engine of every arm in the call's buffer: a round, which
        // says where each of them wrote.
        round_of(&mut prepared, |_, _| Ok(as_written(buffer, buffer))).expect("a round");
        assert_eq!(prepared.rounds.len(), 1);
        for mine in &prepared.rounds[0] {
            assert_eq!(mine.output_at, [Some(buffer); 4]);
        }
    });
}

#[test]
fn the_runner_writes_into_the_buffer_it_is_given_and_hands_no_output_back() {
    let (real, _seeded) = calls("pbc_r_ri_gdf_hf_corpus/coulomb.matrix");
    let opts = options("median");
    with_exec(|exec| {
        // What every caller of `run_operands` had: one output per engine,
        // the last of them the buffer the last arm wrote.
        let mut kept = run_operands(&real.sized, &opts.bench, exec, &real.inputs(), None, true);
        assert_eq!(kept.outputs.len(), ENGINES.len());
        assert_eq!(kept.written.len(), ENGINES.len());
        let own = kept.written[0].1;
        assert!(kept.written.iter().all(|(_, at)| *at == own));
        let last = kept.outputs.pop().expect("the last engine's output").1;
        assert_eq!(
            last.as_ptr() as usize,
            own,
            "the last arm hands its buffer back"
        );

        // The call's buffer, deliberately holding values no engine wrote.
        let mut buffer = vec![Complex::new(7.0, -7.0); real.sized.elems_c()];
        let (at, capacity) = (buffer.as_ptr() as usize, buffer.capacity());
        let into = run_operands_into(
            &real.sized,
            &opts.bench,
            exec,
            &real.inputs(),
            None,
            &mut buffer,
        );
        assert_eq!(into.rows.len(), ENGINES.len());
        assert!(into.outputs.is_empty());
        assert_eq!(into.written.len(), ENGINES.len());
        for (engine, wrote) in &into.written {
            assert_eq!(*wrote, at, "{engine}");
        }
        // Not moved, not grown, not shrunk.
        assert_eq!(buffer.as_ptr() as usize, at);
        assert_eq!(buffer.capacity(), capacity);
        assert_eq!(buffer.len(), real.sized.elems_c());
        // The same engines measured, none finding another at fault, and what
        // the last engine wrote is what the owned run returned.
        for (mine, old) in into.rows.iter().zip(&kept.rows) {
            assert_eq!(mine.engine, old.engine);
            assert!(!mine.notes.contains("MISMATCH"), "{}", mine.notes);
            assert!(!old.notes.contains("MISMATCH"), "{}", old.notes);
        }
        assert!(distance(&buffer, &last, None).relative <= 1e-10);
        let before = vec![Complex::new(7.0, -7.0); buffer.len()];
        assert_ne!(distance(&buffer, &before, None).relative, 0.0);

        // A buffer of another size is refused: nothing runs.
        let mut small = vec![Complex::new(0.0, 0.0); real.sized.elems_c() - 1];
        let refused = run_operands_into(
            &real.sized,
            &opts.bench,
            exec,
            &real.inputs(),
            None,
            &mut small,
        );
        assert!(refused.rows.is_empty() && refused.written.is_empty());
        assert_eq!(
            small,
            vec![Complex::new(0.0, 0.0); real.sized.elems_c() - 1]
        );
    });
}

#[test]
fn one_engine_alone_leaves_the_callers_buffer_whole() {
    // An engine selected on its own is the last arm measured too, and the
    // last arm used to hand its buffer back emptied -- the caller's buffer,
    // which `run_operands_into` had lent it.  A second measurement was then
    // refused for holding no element, and a call was not run (since 6dc9a12f;
    // no recorded run selected one engine).
    let (real, _seeded) = calls("pbc_r_ri_gdf_hf_corpus/coulomb.matrix");
    with_exec(|exec| {
        let whole = {
            let opts = options("median");
            let mut kept = run_operands(&real.sized, &opts.bench, exec, &real.inputs(), None, true);
            kept.outputs.pop().expect("the last engine's output").1
        };
        for engine in ENGINES {
            let opts = SeedOptions::parse(
                &[
                    "--engines".to_string(),
                    engine.to_string(),
                    "--reps".to_string(),
                    "2".to_string(),
                    "--prime-ms".to_string(),
                    "0".to_string(),
                    "--statistic".to_string(),
                    "median".to_string(),
                ],
                1,
            );
            // The call's buffer, deliberately holding values no engine wrote.
            let mut buffer = vec![Complex::new(7.0, -7.0); real.sized.elems_c()];
            let (at, capacity) = (buffer.as_ptr() as usize, buffer.capacity());
            for _ in 0..3 {
                let into = run_operands_into(
                    &real.sized,
                    &opts.bench,
                    exec,
                    &real.inputs(),
                    None,
                    &mut buffer,
                );
                assert_eq!(into.rows.len(), 1, "{engine}");
                assert_eq!(into.rows[0].engine, *engine);
                assert!(
                    !into.rows[0].notes.contains("MISMATCH"),
                    "{}",
                    into.rows[0].notes
                );
                assert!(into.outputs.is_empty() && into.agreement.is_empty());
                assert_eq!(into.written, [(engine.to_string(), at)]);
                // Not moved out, not shrunk: the engine's output is in it.
                assert_eq!(buffer.len(), real.sized.elems_c(), "{engine}");
                assert_eq!(buffer.as_ptr() as usize, at, "{engine}");
                assert_eq!(buffer.capacity(), capacity, "{engine}");
                assert!(
                    distance(&buffer, &whole, None).relative <= 1e-10,
                    "{engine}"
                );
            }
        }
    });
}

#[test]
fn the_output_view_is_any_part_of_a_buffer_and_nothing_outside_it_is_written() {
    let (real, _seeded) = calls("pbc_r_ri_gdf_hf_corpus/coulomb.matrix");
    let opts = options("median");
    let (elems, size) = (real.sized.elems_c(), std::mem::size_of::<Complex<f64>>());
    with_exec(|exec| {
        let whole = {
            let mut kept = run_operands(&real.sized, &opts.bench, exec, &real.inputs(), None, true);
            kept.outputs.pop().expect("the last engine's output").1
        };
        // A larger buffer, and the output's view inside it: 37 elements in,
        // so that it starts where no allocation would.
        let mut big = vec![Complex::new(7.0, -7.0); elems + 64];
        let base = big.as_ptr() as usize;
        {
            let view = &mut big[37..37 + elems];
            let at = base + 37 * size;
            assert_eq!(view.as_ptr() as usize, at);
            let into =
                run_operands_into(&real.sized, &opts.bench, exec, &real.inputs(), None, view);
            assert_eq!(into.rows.len(), ENGINES.len());
            for (engine, wrote) in &into.written {
                assert_eq!(*wrote, at, "{engine}: the view, not the buffer");
            }
            assert!(distance(view, &whole, None).relative <= 1e-10);
        }
        // What is outside the view is as it was.
        for (i, value) in big.iter().enumerate() {
            if i < 37 || i >= 37 + elems {
                assert_eq!(*value, Complex::new(7.0, -7.0), "element {i}");
            }
        }
        assert_eq!(big.as_ptr() as usize, base);

        // A view of another size is refused, whatever else the buffer holds.
        let short = &mut big[37..37 + elems - 1];
        let refused =
            run_operands_into(&real.sized, &opts.bench, exec, &real.inputs(), None, short);
        assert!(refused.rows.is_empty() && refused.written.is_empty());
        let long = &mut big[63..];
        let refused = run_operands_into(&real.sized, &opts.bench, exec, &real.inputs(), None, long);
        assert!(refused.rows.is_empty() && refused.written.is_empty());
    });
}

/// Every way to select the engines given, as the orders they can run in:
/// each sequence of them with none repeated.
fn selections(engines: &[&'static str]) -> Vec<Vec<&'static str>> {
    let mut all: Vec<Vec<&'static str>> = Vec::new();
    let mut grow: Vec<Vec<&'static str>> = vec![Vec::new()];
    while let Some(prefix) = grow.pop() {
        for &next in engines {
            if prefix.contains(&next) {
                continue;
            }
            let mut order = prefix.clone();
            order.push(next);
            grow.push(order.clone());
            all.push(order);
        }
    }
    all
}

#[test]
fn the_last_engine_hands_back_the_buffer_it_wrote_and_no_arm_twice() {
    // With the outputs kept there is one per arm measured, in the order they
    // ran, and the last is the buffer that arm wrote itself, not a copy.  An
    // arm with a buffer of its own (TTGT, in a binary built with it) hands
    // that one back when it is last: the caller's buffer, which it never
    // wrote, is not handed back in its place or beside it.
    let (real, _seeded) = calls("pbc_r_ri_gdf_hf_corpus/coulomb.matrix");
    // This binary's engines, and the runner's TTGT arm when it is built with
    // it: zqcbench does not offer it, but the runner is the benches' own.
    let mut engines: Vec<&'static str> = ENGINES.to_vec();
    if cfg!(feature = "blas") {
        engines.push("ttgt");
    }
    let orders = selections(&engines);
    // Every sequence of them without repetition, one engine to all in any
    // order: 1 of `plan` alone, 4 of two engines, 15 of three.
    let n = engines.len();
    let expected: usize = (1..=n).map(|k| (n - k + 1..=n).product::<usize>()).sum();
    assert_eq!(orders.len(), expected);
    with_exec(|exec| {
        for engines in &orders {
            let shown = engines.join(",");
            let mut opts = options("median");
            opts.bench.engines = engines.iter().map(|e| e.to_string()).collect();
            let kept = run_operands(&real.sized, &opts.bench, exec, &real.inputs(), None, true);
            let names: Vec<&str> = kept.outputs.iter().map(|(name, _)| name.as_str()).collect();
            assert_eq!(
                names, *engines,
                "{shown}: an output per arm, in the order they ran"
            );
            assert_eq!(kept.written.len(), engines.len(), "{shown}");
            let (last, output) = kept.outputs.last().expect("an output");
            let wrote = &kept.written[kept.written.len() - 1];
            assert_eq!(last.as_str(), wrote.0, "{shown}");
            assert_eq!(
                output.as_ptr() as usize,
                wrote.1,
                "{shown}: the last arm hands back the buffer it wrote"
            );
            assert_eq!(output.len(), real.sized.elems_c());
            // The arms that write the caller's buffer all wrote the same one;
            // TTGT's is another.
            let theirs: std::collections::HashSet<usize> = kept
                .written
                .iter()
                .filter(|(name, _)| name != "ttgt")
                .map(|(_, at)| *at)
                .collect();
            assert!(theirs.len() <= 1, "{shown}");
            for (name, at) in &kept.written {
                if name == "ttgt" {
                    assert!(!theirs.contains(at), "{shown}: TTGT's buffer is its own");
                }
            }
            for row in &kept.rows {
                assert!(!row.notes.contains("MISMATCH"), "{shown}: {}", row.notes);
            }
            for (name, apart) in &kept.agreement {
                assert!(apart.relative <= 1e-10, "{shown}: {name} {}", apart.apart());
            }
            // Not kept: nothing is handed back, and the same arms ran.
            let none = run_operands(&real.sized, &opts.bench, exec, &real.inputs(), None, false);
            assert!(none.outputs.is_empty(), "{shown}");
            assert_eq!(none.rows.len(), engines.len(), "{shown}");
            assert_eq!(
                none.written
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .collect::<Vec<_>>(),
                *engines,
                "{shown}"
            );
        }
    });
}

#[test]
fn an_alias_row_is_timed_with_one_buffer_twice_like_the_application_passed_it() {
    let (real, seeded) = calls("pbc_r_ri_gdf_hf_corpus/exchange.matrix");
    assert!(real.conj_b);
    assert!(
        real.alias() && seeded.alias(),
        "one tensor generated once, and the bundle holds it once"
    );
    // The bundle holds one array of the row, read twice.
    let real = Call {
        arrays: vec![real.arrays[real.a].clone()],
        a: 0,
        b: 0,
        ..real
    };
    assert!(real.alias());
    let opts = options("median");
    with_exec(|exec| {
        let mut prepared = prepared(real, seeded);
        // This library takes the conjugate view of the row.
        assert_eq!(prepared.conj, Conj::View);
        assert!(prepared.conj_b);
        assert_eq!(prepared.ab, [0, 0]);
        assert_eq!(prepared.slot.arrays(), 1);
        measure_round(&mut prepared, &opts, exec).expect("a round is measured");
        assert_eq!(prepared.sources[1].which, [0]);
    });
}

#[test]
fn generated_operands_that_are_not_one_tensor_make_no_alias_row() {
    let (real, seeded) = calls("pbc_r_ri_gdf_hf_corpus/exchange.matrix");
    let real = Call {
        arrays: vec![real.arrays[real.a].clone()],
        a: 0,
        b: 0,
        ..real
    };
    // Were the generator to make two arrays that are not one tensor, the
    // row could not be timed as the application passed it.
    assert!(seeded.alias());
    let mut other = seeded.arrays[seeded.a].clone();
    other[0] += Complex::new(1.0, 0.0);
    let seeded = Call {
        arrays: vec![seeded.arrays[seeded.a].clone(), other],
        a: 0,
        b: 1,
        ..seeded
    };
    let refused = Prepared::new(real, seeded, (0.0, 0), None, (1, 1, 1, 1));
    let error = refused.err().expect("refused");
    assert!(error.contains("are not one tensor"), "{error}");

    // An operand of another length than the recorded one is refused too.
    let (real, seeded) = calls("pbc_r_ri_gdf_hf_corpus/coulomb.matrix");
    let mut seeded = seeded;
    seeded.arrays[seeded.b].pop();
    let refused = Prepared::new(real, seeded, (0.0, 0), None, (1, 1, 1, 1));
    let error = refused.err().expect("refused");
    assert!(error.contains("the recorded one"), "{error}");
}

/// The cells of a CSV row, quotes honoured.
fn cells(row: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cell = String::new();
    let mut quoted = false;
    let mut chars = row.chars().peekable();
    while let Some(c) = chars.next() {
        match (quoted, c) {
            (true, '"') if chars.peek() == Some(&'"') => {
                cell.push('"');
                chars.next();
            }
            (true, '"') => quoted = false,
            (_, '"') => quoted = true,
            (false, ',') => out.push(std::mem::take(&mut cell)),
            (_, c) => cell.push(c),
        }
    }
    out.push(cell);
    out
}

/// The cell named `name` in a CSV row of the gate.
fn cell(row: &str, name: &str) -> String {
    let cells = cells(row);
    assert_eq!(cells.len(), COLUMNS.len(), "{row}");
    cells
        .get(
            COLUMNS
                .iter()
                .position(|&column| column == name)
                .expect("a column"),
        )
        .expect("the column is in the row")
        .to_owned()
}

#[test]
fn the_csv_carries_each_round_and_the_run_with_what_they_are_read_against() {
    let opts = options("median");
    let trial = trial(Statistic::Median);
    for row in [trial.csv_row(&opts, Some(1)), trial.csv_row(&opts, None)] {
        assert_eq!(cell(&row, "call"), "corpus/case");
        assert_eq!(cell(&row, "engine"), "plan");
        assert_eq!(cell(&row, "rounds"), "2");
        assert_eq!(
            cell(&row, "order"),
            "recorded,seeded,recorded_again,recorded_third"
        );
        assert_eq!(cell(&row, "statistic"), "Median");
        assert_eq!(cell(&row, "reps"), "2");
        assert_eq!(cell(&row, "mismatch"), "no");
        assert_eq!(cell(&row, "base_seed"), "0x5eed");
        assert_eq!(cell(&row, "buffer_a"), "0x1000");
        assert_eq!(cell(&row, "buffer_numa"), "");
        assert_eq!(cell(&row, "buffer_bytes"), "8192");
        // The placement evidence of the raw record.
        assert_eq!(cell(&row, "output_elements"), "6");
        assert_eq!(cell(&row, "output_policy"), "one_buffer");
    }
    let one = trial.csv_row(&opts, Some(1));
    assert_eq!(cell(&one, "round"), "1");
    assert_eq!(cell(&one, "real_s"), "6.000000000e0");
    assert_eq!(cell(&one, "seeded_over_real"), "1.833333");
    assert_eq!(
        cell(&one, "samples_real"),
        "5.000000000e0 9.000000000e0 7.000000000e0 5.000000000e0"
    );
    assert_eq!(cell(&one, "output_real"), "0x9000");

    // The run: over every sample, and no samples of its own.
    let all = trial.csv_row(&opts, None);
    assert_eq!(cell(&all, "round"), "all");
    assert_eq!(cell(&all, "real_s"), "4.000000000e0");
    assert_eq!(cell(&all, "seeded_over_real"), "2.250000");
    assert_eq!(cell(&all, "real_again_over_real"), "0.687500");
    assert_eq!(cell(&all, "samples_real"), "");
    assert_eq!(cell(&all, "output_seeded"), "");
}

#[test]
fn a_measured_calls_csv_rows_say_where_every_measurement_wrote() {
    let (real, seeded) = calls("pbc_r_ri_gdf_hf_corpus/energy.coulomb");
    let opts = options("median");
    with_exec(|exec| {
        let mut prepared = prepared(real, seeded);
        let at = prepared.output.as_ptr() as usize;
        for _ in 0..3 {
            measure_round(&mut prepared, &opts, exec).expect("a round is measured");
        }
        for trial in prepared.into_trials(opts.bench.statistic, base_seed()) {
            for round in 0..3 {
                let row = trial.csv_row(&opts, Some(round));
                for name in [
                    "output_real",
                    "output_seeded",
                    "output_real_again",
                    "output_real_third",
                ] {
                    assert_eq!(
                        cell(&row, name),
                        format!("{at:#x}"),
                        "round {round}, {name}"
                    );
                }
                assert_eq!(cell(&row, "round"), round.to_string());
                assert_eq!(cell(&row, "output_policy"), OUTPUT_POLICY);
                assert_eq!(cell(&row, "output_elements"), "1");
            }
        }
    });
}

#[test]
fn what_the_gate_reads_an_output_against_is_what_the_engines_distance_says() {
    // A comparison that holds only to the allowance the call evaluated.
    let got = vec![Complex::new(1.0, 0.0); 4];
    let want = vec![Complex::new(1.0, 1e-9); 4];
    let allowance = [1e-8f64; 4];
    let apart = distance(&got, &want, Some(&allowance));
    assert!(apart.relative > 1e-10);
    assert!(apart.excess.is_some_and(|used| used <= 1.0));
    assert!(apart.within(1e-10));
}
