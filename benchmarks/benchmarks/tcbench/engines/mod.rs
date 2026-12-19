//! Shared plumbing for the harness: element traits, timing, and the
//! per-engine runners.

pub mod run;
#[allow(dead_code)]
pub mod verify;

#[cfg(feature = "tblis")]
use std::os::raw::c_int;
use std::time::Instant;

use num_complex::Complex;
use rand::Rng;
use tcontract::api::{CSpec, Labels, LayoutSpec, Op, OperandSpec, Problem, Scalar};
use tcontract_kernel::Element;

use crate::blas::GemmScalar;
use crate::corpus::{Layout, Sized};

/// The binary the shared engines were built into. The three benches compile
/// this module by path, so a message that is not `tcbench`'s alone names the
/// binary that prints it.
// INVARIANT: the shared module is compiled into every QC bench; only the TCCG
// binary prints its own name.
#[allow(dead_code)]
pub const BIN_NAME: &str = env!("CARGO_BIN_NAME");

/// The refusal of `run --reps 0`, under this binary's name: nothing would be
/// timed, and priming is skipped for every arm.
// INVARIANT: used by the TCCG main's argument validation; the QC benches parse
// their own options.
#[allow(dead_code)]
pub fn reps_zero_error() -> String {
    format!(
        "{BIN_NAME}: --reps 0 leaves nothing to time and skips priming for every arm; \
         use `{BIN_NAME} verify` for a correctness pass without timing"
    )
}

/// An element type the harness can drive through every engine.
#[allow(dead_code)] // `REAL_NAME` is not read by any current report
pub trait BenchElem: Scalar + GemmScalar {
    const NAME: &'static str;
    /// The same shape in the corresponding real type, for ratio reporting.
    const REAL_NAME: &'static str;
    /// The `type_t` this type maps to in the linked TBLIS.
    #[cfg(feature = "tblis")]
    const TBLIS_TYPE: c_int;
    /// A TBLIS scalar of this type, from the real value `v`.
    #[cfg(feature = "tblis")]
    fn tblis_scalar(v: f64) -> crate::tblis::tblis_scalar;

    fn sample(rng: &mut impl Rng) -> Self;
    fn from_f64(v: f64) -> Self;
}

impl BenchElem for f32 {
    const NAME: &'static str = "f32";
    const REAL_NAME: &'static str = "f32";
    #[cfg(feature = "tblis")]
    const TBLIS_TYPE: c_int = crate::tblis::TYPE_SINGLE;
    #[cfg(feature = "tblis")]
    fn tblis_scalar(v: f64) -> crate::tblis::tblis_scalar {
        crate::tblis::tblis_scalar::f32(v as f32)
    }
    fn sample(rng: &mut impl Rng) -> Self {
        rng.gen_range(-1.0..1.0)
    }
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}

impl BenchElem for f64 {
    const NAME: &'static str = "f64";
    const REAL_NAME: &'static str = "f64";
    #[cfg(feature = "tblis")]
    const TBLIS_TYPE: c_int = crate::tblis::TYPE_DOUBLE;
    #[cfg(feature = "tblis")]
    fn tblis_scalar(v: f64) -> crate::tblis::tblis_scalar {
        crate::tblis::tblis_scalar::f64(v)
    }
    fn sample(rng: &mut impl Rng) -> Self {
        rng.gen_range(-1.0..1.0)
    }
    fn from_f64(v: f64) -> Self {
        v
    }
}

impl BenchElem for Complex<f32> {
    const NAME: &'static str = "c32";
    const REAL_NAME: &'static str = "f32";
    #[cfg(feature = "tblis")]
    const TBLIS_TYPE: c_int = crate::tblis::TYPE_SCOMPLEX;
    #[cfg(feature = "tblis")]
    fn tblis_scalar(v: f64) -> crate::tblis::tblis_scalar {
        crate::tblis::tblis_scalar::c32(v as f32, 0.0)
    }
    fn sample(rng: &mut impl Rng) -> Self {
        Complex::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0))
    }
    fn from_f64(v: f64) -> Self {
        Complex::new(v as f32, 0.0)
    }
}

impl BenchElem for Complex<f64> {
    const NAME: &'static str = "c64";
    const REAL_NAME: &'static str = "f64";
    #[cfg(feature = "tblis")]
    const TBLIS_TYPE: c_int = crate::tblis::TYPE_DCOMPLEX;
    #[cfg(feature = "tblis")]
    fn tblis_scalar(v: f64) -> crate::tblis::tblis_scalar {
        crate::tblis::tblis_scalar::c64(v, 0.0)
    }
    fn sample(rng: &mut impl Rng) -> Self {
        Complex::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0))
    }
    fn from_f64(v: f64) -> Self {
        Complex::new(v, 0.0)
    }
}

fn operand(l: &Layout) -> OperandSpec {
    let dims: Vec<usize> = l.extents().iter().map(|&e| e as usize).collect();
    let strides: Vec<isize> = l.strides().iter().map(|&s| s as isize).collect();
    OperandSpec::new(LayoutSpec::new(&dims, &strides, 0).expect("corpus layouts are valid"))
}

/// The validated problem of a sized corpus case in storage type `T`: `D` is
/// overwritten (`beta = 0`), so there is no `C`.
#[allow(dead_code)]
pub fn problem_of<T: BenchElem>(s: &Sized) -> Result<Problem, tcontract::Error> {
    problem_with::<T>(s, Op::Identity, Op::Identity)
}

/// [`problem_of`] with the element-wise operation each input is read
/// through: a row whose second operand is the conjugate of a stored tensor
/// reads that buffer through [`Op::Conjugate`].
pub fn problem_with<T: BenchElem>(
    s: &Sized,
    op_a: Op,
    op_b: Op,
) -> Result<Problem, tcontract::Error> {
    let input = |l: &Layout, op: Op| operand(l).with_op(op);
    Problem::from_labels(
        T::STORAGE,
        input(&s.la, op_a),
        input(&s.lb, op_b),
        CSpec::Absent,
        operand(&s.lc),
        &Labels::new(&s.idx_a, &s.idx_b, &s.idx_c),
    )
}

/// How far apart two outputs of one call are.
///
/// The relative Frobenius error is the first word.  A contraction whose sums
/// cancel cannot bring two binary64 evaluations of it to one fixed relative
/// error, however exact each is; for those the caller gives an elementwise
/// rounding allowance ([`Inputs::allowance`]) and `excess` says how much of
/// it the two outputs use.
#[derive(Clone, Copy, Debug)]
pub struct Distance {
    /// `||got - want|| / ||want||`.
    pub relative: f64,
    /// The largest elementwise `|got_i - want_i| / allowance_i`; `None` when
    /// the caller gave no allowance.  At most 1 is within it.
    pub excess: Option<f64>,
}

impl Distance {
    /// Whether the outputs agree: within `tolerance` relatively, or within
    /// the allowance.
    pub fn within(self, tolerance: f64) -> bool {
        self.relative.is_finite()
            && (self.relative <= tolerance || self.excess.is_some_and(|excess| excess <= 1.0))
    }

    /// The error for a note, of outputs that agree.
    pub fn agreed(self) -> String {
        match self.excess {
            Some(excess) => format!("{:.2e} bound={excess:.2e}", self.relative),
            None => format!("{:.2e}", self.relative),
        }
    }

    /// The error for a note, of outputs that do not.
    pub fn apart(self) -> String {
        match self.excess {
            Some(excess) => format!("rel_err={:.2e} bound={excess:.2e}", self.relative),
            None => format!("rel_err={:.2e}", self.relative),
        }
    }
}

/// The distance of `got` from `want`, against `allowance` when it is given.
pub fn distance<T: Element>(got: &[T], want: &[T], allowance: Option<&[f64]>) -> Distance {
    Distance {
        relative: rel_error(got, want),
        excess: allowance.map(|allowance| {
            debug_assert_eq!(allowance.len(), want.len());
            got.iter()
                .zip(want)
                .zip(allowance)
                .map(|((&got, &want), &allow)| {
                    let apart = Element::sub(got, want).norm();
                    if apart == 0.0 {
                        0.0
                    } else {
                        apart / allow
                    }
                })
                .fold(0.0, f64::max)
        }),
    }
}

/// What [`run::run_operands`] measured for one call.
pub struct Measured<T> {
    /// The row of every arm measured, in execution order.
    pub rows: Vec<crate::report::Row>,
    /// Each arm's output, in execution order, when the caller asked for them.
    pub outputs: Vec<(String, Vec<T>)>,
    /// `(engine, how far its output is from the first arm measured)` for
    /// every arm after the first.
    pub agreement: Vec<(String, Distance)>,
    /// `(engine, the address of the buffer the engine wrote its output
    /// into)`, in execution order: where the output of each row was written,
    /// whether or not that output is among `outputs`.
    pub written: Vec<(String, usize)>,
    /// `(engine, why)` for every selected engine that did not run: planning
    /// or description refused, or the output view was refused.  A consumer
    /// that compares arms must count these, or a call whose engines all
    /// failed would pass as an empty success.
    pub failed: Vec<(String, String)>,
}

impl<T> Default for Measured<T> {
    fn default() -> Self {
        Measured {
            rows: Vec::new(),
            outputs: Vec::new(),
            agreement: Vec::new(),
            written: Vec::new(),
            failed: Vec::new(),
        }
    }
}

/// The operands of one call beyond what its [`Sized`] says
/// ([`run::run_operands`]).
pub struct Inputs<'a, T> {
    pub a: &'a [T],
    pub b: &'a [T],
    /// Whether A is read conjugated.
    pub conj_a: bool,
    /// Whether B is read conjugated.  In an alias row A and B are then one
    /// buffer, the same array and its conjugate view.
    pub conj_b: bool,
    /// The output the application recorded for the call, compared against
    /// beside the engines' agreement with each other.
    pub recorded: Option<&'a [T]>,
    /// An elementwise rounding allowance for every output element: two
    /// outputs are taken to agree when they are this close elementwise, if
    /// they are not close relatively (see [`Distance`]).  `None` for the
    /// relative error alone.
    pub allowance: Option<&'a [f64]>,
}

/// Which summary of an arm's chronological per-call samples is reported as that
/// arm's time. `best` is the historic default; `median` is what a process-level
/// evidence record wants, because best-of hides a systematically slow process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Statistic {
    /// The fastest call.
    #[default]
    Best,
    /// The median call. An even count averages the two central samples.
    Median,
}

impl Statistic {
    pub fn parse(s: &str) -> Option<Statistic> {
        match s.trim() {
            "best" => Some(Statistic::Best),
            "median" => Some(Statistic::Median),
            _ => None,
        }
    }

    /// Apply the statistic to the chronological samples (seconds). An empty
    /// slice reports 0: there is nothing to summarise, and `timed` never
    /// produces one.
    pub fn of(self, samples: &[f64]) -> f64 {
        match self {
            Statistic::Best => samples.iter().copied().fold(f64::INFINITY, f64::min),
            Statistic::Median => {
                if samples.is_empty() {
                    return 0.0;
                }
                let mut v = samples.to_vec();
                v.sort_by(f64::total_cmp);
                let n = v.len();
                if n % 2 == 1 {
                    v[n / 2]
                } else {
                    (v[n / 2 - 1] + v[n / 2]) / 2.0
                }
            }
        }
    }
}

/// Best-of-`reps` wall time in seconds, after time-based priming, plus every
/// call's wall time in chronological order.
///
/// Priming is a wall-clock duration, not a call count: after an idle gate this
/// host reads up to 25% low for the first one to two seconds of sustained
/// AVX-512 work, and a fixed number of warm-up calls removes a different share
/// of that bias in every arm (largest in the fastest arm). `prime_ms == 0`
/// skips priming.
///
/// The 1500 ms default is not a round number: at 500 ms the *first* arm measured
/// for a case read 2.89 ms against 2.06 ms once settled — 40% higher latency, a
/// 29% lower rate — and the arm measured after it read 2.20 ms, so it looked 29%
/// faster than the same work measured on its own. At 1500 ms that case read 2.06
/// ms whether measured alone or after another arm, and so did it at 3000 ms.
/// That is those measured cases, not a guarantee: the arms are still measured one
/// after another in a fixed order, and `best` alone would hide a slow first
/// repetition, which is why the scatter is returned beside it. The diagnostic to
/// apply by hand — the harness compares outputs, not timings — is that two arms
/// whose rows carry the same family, blocking and partition policy must agree.
///
/// The samples are **serial observations within one process, not replicates**.
/// They share whatever thermal, frequency and cache state the process had when
/// each call ran, so the spread between them is not the spread a re-run would
/// show; a repeat meant to answer that question is a separate process.
///
/// Returns `(best, scatter, samples)` in seconds, scatter being
/// `(max - min) / best` over the repetitions, which is 0 for a single repetition.
pub fn timed(reps: usize, prime_ms: u64, mut f: impl FnMut()) -> (f64, f64, Vec<f64>) {
    let until = Instant::now() + std::time::Duration::from_millis(prime_ms);
    while Instant::now() < until {
        f();
    }
    let (mut best, mut worst) = (f64::INFINITY, 0.0f64);
    let mut samples = Vec::with_capacity(reps.max(1));
    for _ in 0..reps.max(1) {
        let t = Instant::now();
        f();
        let secs = t.elapsed().as_secs_f64();
        best = best.min(secs);
        worst = worst.max(secs);
        samples.push(secs);
    }
    let scatter = if best.is_finite() && best > 0.0 {
        (worst - best) / best
    } else {
        0.0
    };
    (best, scatter, samples)
}

/// Time what an arm prepares *before* the timed call — a plan, or the reference's
/// operand descriptors — as `(value, best seconds)`, best of `reps`.
///
/// The timing policy excludes this work, which is why the harness builds a `Plan`
/// once and times `execute`; recording it keeps the exclusion visible, because the
/// reference has nothing equivalent to hoist (its analysis is inside the call it
/// exposes) and that asymmetry is what the per-shape ratios on microsecond cases
/// actually report. Plan construction is microseconds, so the clock's own ~25 ns
/// resolution is a few percent at worst, and it costs `reps` constructions per arm.
pub fn timed_prepare<T>(reps: usize, mut prepare: impl FnMut() -> T) -> (T, f64) {
    let mut keep = None;
    let mut best = f64::INFINITY;
    for _ in 0..reps.max(1) {
        let t = Instant::now();
        let v = prepare();
        best = best.min(t.elapsed().as_secs_f64());
        keep = Some(v);
    }
    (keep.expect("at least one preparation"), best)
}

/// GFLOP/s given a multiply-accumulate count and a time.
pub fn gflops<T: Element>(macs: u64, secs: f64) -> f64 {
    (macs as f64) * (<T as Element>::FLOPS_PER_MAC as f64) / secs / 1e9
}

/// Relative Frobenius error `||got - want|| / ||want||`.
pub fn rel_error<T: Element>(got: &[T], want: &[T]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (&g, &w) in got.iter().zip(want) {
        num += Element::sub(g, w).norm().powi(2);
        den += Element::norm(w).powi(2);
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

/// Set provider budgets, and confirm the linked TBLIS ABI.
pub fn configure_threads(threads: usize) {
    let _ = threads;
    #[cfg(feature = "tblis")]
    unsafe {
        crate::tblis::tblis_set_num_threads(
            threads.try_into().expect("TBLIS thread count fits u32"),
        );
        assert_eq!(crate::tblis::tblis_get_num_threads() as usize, threads);
        if let Err(e) = crate::tblis::verify_type_tags() {
            eprintln!("FATAL: {e}");
            std::process::exit(2);
        }
    };
    // Accelerate has no equivalent: it reads `VECLIB_MAXIMUM_THREADS` once at
    // first use, so pinning it is the caller's job and cannot be done from here.
    #[cfg(all(feature = "blas", not(feature = "accelerate")))]
    unsafe {
        crate::blas::openblas_set_num_threads(
            threads.try_into().expect("BLAS thread count fits i32"),
        )
    };
}
