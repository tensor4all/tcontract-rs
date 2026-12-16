//! `zqcbench seed-align`: does where a call's output is written change its
//! time?  An experiment beside the gate ([`super`]): the gate does not run
//! it, and nothing it finds is a condition of the gate.
//!
//! The gate writes every measurement's output of a call into one buffer of
//! the call's, and records where.  In the runs recorded so far one call's
//! TBLIS time differed by 4 to 6% between two classes of that address, the
//! 32-byte aligned and the 16-byte aligned only -- between processes, where
//! the alignment went with everything else the allocator had decided.  Here
//! that is taken apart.  The output of a call is written into one
//! page-aligned block ([`Arena`]), allocated when the call is prepared and
//! never moved, at an offset chosen per measurement; nothing else differs
//! between two measurements of a call.  The operands are the ones the
//! application recorded, read from one block as in the gate, at the same
//! addresses and the same bytes on every measurement; the engines, their
//! order, the thread count, the priming and the samples are the gate's.
//!
//! Every offset is measured twice in a row, a round at a time: the
//! measurement that counts, and the *null* right after it, which says how
//! far two measurements at one offset differ when nothing changed.  The
//! order of the offsets is turned by the process and the round
//! ([`first_at`]), so that no offset is always measured first.
//!
//! What is recorded: every sample of every measurement, the address each
//! engine wrote at and its distance from the 16-, 32- and 64-byte
//! boundaries, and the SHA-256 of what the last engine left in the view.  A
//! measurement whose output an engine wrote anywhere else than the view
//! makes no round ([`super::at_one_place`]), and the call is not measured
//! again.
//!
//! `--output fresh` writes the output into a buffer allocated afresh for
//! each measurement, as the runner did before the gate had its one buffer:
//! the same call, engines and block in one process, with only that
//! differing.  `--held N` keeps N buffers of the output's size alive for the
//! run.

use std::alloc::{alloc, dealloc, Layout};
use std::marker::PhantomData;
use std::path::Path;
use std::process::ExitCode;
use std::slice;

use num_complex::Complex;
use tcontract::api::Op;
use tcontract::Plan;
use tcontract_bench::seed::bundle::AnchorBundle;
use tcontract_bench::seed::generator::SeedElem;
use tcontract_bench::seed::manifest::{Row, SeedManifest, Site, SitePlan};
use tcontract_bench::seed::sha256::{hex, sha256};
use tcontract_exec::Exec;
use tcontract_kernel::Element;

use super::super::call::{self, Call};
use super::super::{
    anchor_bundle, cpu_model, print_environment, recorded, size, SeedOptions, FAILED, INCOMPLETE,
};
use super::place::{digest, resident, round_up, Census, Slot, PAGE};
use super::{agreement_of, at_one_place, wrote_at, Conj, Source, TOLERANCE};
use crate::corpus::Sized;
use crate::engines::run::run_operands_into;
use crate::engines::{problem_with, BenchElem, Distance, Inputs, Measured, Statistic};
use crate::report::Table;

#[cfg(test)]
mod tests;

/// The offsets tried when none are named, in bytes, of a 16-byte element:
/// the four places a 16-byte allocator puts a buffer within a cache line
/// (0 is 64-byte aligned, 32 is 32-byte and not 64, 16 and 48 are 16-byte
/// only), two a line further on, and two on the next page -- 4096 aligned as
/// 0 is, and 4096 + 16, which is where the allocator puts a block it maps.
const OFFSETS: [usize; 8] = [0, 16, 32, 48, 64, 80, 4096, 4112];

/// How the order of the offsets is said in the record.
const ORDER_RULE: &str = "(process * rounds + round) mod offsets, then ascending";

/// The CSV's columns, in order.
const COLUMNS: &[&str] = &[
    "experiment",
    "call",
    "engine",
    "dtype",
    "threads",
    "process",
    "round",
    "arm",
    "position",
    "offset_bytes",
    "secs",
    "spread",
    "samples",
    "output_at",
    "output_mod16",
    "output_mod32",
    "output_mod64",
    "output_class",
    "output_page",
    "output_in_page",
    "output_sha256",
    "agreement",
    "allowance_used",
    "mismatch",
    "notes",
    "output_elements",
    "arena_at",
    "arena_bytes",
    "held_buffers",
    "output_mode",
    "buffer_a",
    "buffer_b",
    "buffer_bytes",
    "real_census",
    "real_sha256",
    "b_conjugate",
    "plan_id",
    "prime_ms",
    "reps",
    "statistic",
    "rounds",
    "offsets",
    "order_rule",
    "tcontract_rs_commit",
    "cpu",
    "core_set",
    "build_flags",
    "profile",
];

/// The experiment's own options; every other option is a `seed-*` command's.
struct Extra {
    /// The calls measured, by name, in the order given.
    calls: Vec<String>,
    /// The offsets of the output in its block, in bytes, as given.
    offsets: Vec<usize>,
    /// Which process of the experiment this is, from 0.
    process: usize,
    /// A buffer allocated afresh for each measurement, instead of the block.
    fresh: bool,
    /// Buffers of the output's size kept alive for the run.
    held: usize,
}

impl Extra {
    /// The experiment's options out of `args`; the rest are returned for
    /// [`SeedOptions::parse`].
    fn parse(args: &[String]) -> (Extra, Vec<String>) {
        let mut extra = Extra {
            calls: Vec::new(),
            offsets: OFFSETS.to_vec(),
            process: 0,
            fresh: false,
            held: 0,
        };
        let mut rest = Vec::new();
        let mut i = 0;
        while i < args.len() {
            let next = |i: usize| args.get(i + 1).cloned().unwrap_or_default();
            let whole = |what: &str, text: String| -> usize {
                text.trim().parse().unwrap_or_else(|_| {
                    crate::die(&format!("{what} {text:?}: expected a whole number"))
                })
            };
            let mut takes = true;
            match args[i].as_str() {
                "--calls" => extra.calls = split(&next(i)),
                "--offsets" => {
                    extra.offsets = split(&next(i))
                        .into_iter()
                        .map(|offset| whole("--offsets", offset))
                        .collect()
                }
                "--process" => extra.process = whole("--process", next(i)),
                "--held" => extra.held = whole("--held", next(i)),
                "--output" => {
                    extra.fresh = match next(i).trim() {
                        "arena" => false,
                        "fresh" => true,
                        other => crate::die(&format!(
                            "--output {other:?}: expected arena (one block, a chosen offset) or \
                             fresh (a buffer for each measurement)"
                        )),
                    }
                }
                other => {
                    rest.push(other.to_string());
                    takes = false;
                }
            }
            i += if takes { 2 } else { 1 };
        }
        if extra.calls.is_empty() {
            crate::die("seed-align names the calls it measures: --calls corpus/case@tag,...");
        }
        if extra.offsets.is_empty() {
            crate::die("--offsets names no offset");
        }
        (extra, rest)
    }
}

fn split(v: &str) -> Vec<String> {
    v.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

/// One page-aligned block a call's output is written into, at one of the
/// offsets it was made for.
struct Arena<T> {
    ptr: *mut T,
    layout: Layout,
    /// The elements of the output.
    len: usize,
    /// The offsets tried, in bytes, each a multiple of the element's size.
    offsets: Vec<usize>,
    element: PhantomData<T>,
}

// INVARIANT: the block is `layout.size()` bytes at a page boundary, a
// multiple of the element's size, and holds `len` elements from the start of
// every offset in `offsets`.
//
// The block is owned and moved with the arena; nothing else points at it
// while it is.
unsafe impl<T: Send> Send for Arena<T> {}
unsafe impl<T: Sync> Sync for Arena<T> {}

impl<T> Arena<T> {
    /// A block for an output of `len` elements at each of the `offsets`.
    ///
    /// # Errors
    ///
    /// No offset, an offset that does not start on an element, bytes that
    /// do not fit, or a block that could not be allocated.
    fn new(len: usize, offsets: &[usize]) -> Result<Arena<T>, String> {
        let size = std::mem::size_of::<T>();
        if offsets.is_empty() {
            return Err("no offset to try".to_string());
        }
        if let Some(offset) = offsets.iter().find(|&&offset| offset % size != 0) {
            return Err(format!(
                "the offset {offset} does not start on an element of {size} bytes"
            ));
        }
        let furthest = offsets.iter().copied().max().unwrap_or(0);
        let bytes = len
            .checked_mul(size)
            .and_then(|bytes| bytes.checked_add(furthest))
            .ok_or_else(|| "the block's bytes do not fit".to_string())?;
        let bytes = round_up(bytes)?;
        let layout = Layout::from_size_align(bytes.max(PAGE), PAGE)
            .map_err(|error| format!("a block of {bytes} bytes: {error}"))?;
        // SAFETY: `layout` has a non-zero size.
        let ptr = unsafe { alloc(layout) } as *mut T;
        if ptr.is_null() {
            return Err(format!(
                "cannot allocate the {} bytes of a block",
                layout.size()
            ));
        }
        Ok(Arena {
            ptr,
            layout,
            len,
            offsets: offsets.to_vec(),
            element: PhantomData,
        })
    }

    /// Where the block begins, at a page boundary.
    fn base(&self) -> usize {
        self.ptr as usize
    }

    /// The bytes of the block.
    fn bytes(&self) -> usize {
        self.layout.size()
    }

    /// The address of the output's view at the place `place` of those tried.
    fn address(&self, place: usize) -> usize {
        self.base() + self.offsets[place]
    }

    /// The whole block.
    #[cfg(test)]
    fn whole(&mut self) -> &mut [T] {
        // SAFETY: by the invariant the block holds that many elements, and
        // `&mut self` lends no other view into it.
        unsafe {
            slice::from_raw_parts_mut(self.ptr, self.layout.size() / std::mem::size_of::<T>())
        }
    }

    /// The output's view at the place `place` of those tried: the whole
    /// output, and nothing else.
    fn view(&mut self, place: usize) -> &mut [T] {
        let at = self.offsets[place] / std::mem::size_of::<T>();
        // SAFETY: by the invariant the block holds `len` elements from `at`,
        // and `&mut self` lends no other view into it.
        unsafe { slice::from_raw_parts_mut(self.ptr.add(at), self.len) }
    }
}

impl<T> Drop for Arena<T> {
    fn drop(&mut self) {
        // SAFETY: the block was allocated by `alloc` with `self.layout`, and
        // this arena owns it.
        unsafe { dealloc(self.ptr as *mut u8, self.layout) }
    }
}

/// An address's distance, in bytes, from the nearest multiple of 16, of 32
/// and of 64 below it.
fn residues(address: usize) -> [usize; 3] {
    [address % 16, address % 32, address % 64]
}

/// What an address is aligned to: 64, 32 or 16 bytes, as the gate's records
/// were grouped; else 8 bytes, or nothing here.
fn class(address: usize) -> &'static str {
    if address.is_multiple_of(64) {
        "64"
    } else if address.is_multiple_of(32) {
        "32"
    } else if address.is_multiple_of(16) {
        "16"
    } else if address.is_multiple_of(8) {
        "8"
    } else {
        "other"
    }
}

/// The place, among `offsets`, a round tries first: the process and the
/// round turn the order, so that over as many rounds of as many processes
/// as there are offsets (or a multiple), each offset is first as often.
fn first_at(process: usize, rounds: usize, round: usize, offsets: usize) -> usize {
    (process * rounds + round) % offsets.max(1)
}

/// Which of the two measurements at an offset this is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    /// The measurement that counts.
    Offset,
    /// The same offset again, right after it: how far two measurements at
    /// one offset differ when nothing changed.
    Null,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Arm::Offset => "offset",
            Arm::Null => "null",
        }
    }
}

/// What one measurement was, for this process's own report.
struct Seen {
    round: Option<usize>,
    arm: Arm,
    place: usize,
    /// Where the view was.
    at: usize,
    engine: String,
    samples: Vec<f64>,
}

/// A call prepared for the experiment: its recorded operands and the block
/// they are read from, as the gate's; and where its output is written.
struct Subject<T> {
    name: String,
    sized: Sized,
    source: Source<T>,
    conj_b: bool,
    conj: Conj,
    /// Which arrays of the block A and B are: the one, twice, in an alias
    /// row.
    ab: [usize; 2],
    slot: Slot<T>,
    /// Buffers of the output's size, alive for the run.
    held: Vec<Vec<T>>,
    /// The output's block; `None` when a buffer is allocated afresh for
    /// each measurement.
    arena: Option<Arena<T>>,
    census: Census,
    /// The SHA-256 of the recorded operands.
    digest: String,
    /// The planner's whole report for the call, and the SHA-256 of that
    /// text.
    plan: (String, String),
    engines: Vec<String>,
    seen: Vec<Seen>,
    /// The CSV rows written so far.
    lines: Vec<String>,
    /// A measurement could not be made; no later round is tried.
    failed: bool,
    /// An output was not within the tolerance of the first engine's, or of
    /// the recorded one.
    disagreed: bool,
    process: usize,
    fresh: bool,
}

/// What one measurement left.
struct Taken<T> {
    measured: Measured<T>,
    /// Which place of the block's the view was at.
    place: usize,
    /// Where the view was.
    at: usize,
    /// The SHA-256 of what the last engine left in the view.
    output: String,
}

/// What the planner makes of the call, as the `plan` engine runs it: the
/// whole report, as text.
fn plan_of<T: BenchElem>(sized: &Sized, conj_b: bool) -> Result<String, String> {
    let op_b = if conj_b { Op::Conjugate } else { Op::Identity };
    let problem =
        problem_with::<T>(sized, Op::Identity, op_b).map_err(|error| error.to_string())?;
    let plan = Plan::<T>::new(&problem, &crate::knobs::get().config())
        .map_err(|error| error.to_string())?;
    Ok(format!("{:?}", plan.report()))
}

/// The call on its recorded operands, and the blocks both sides are at.
fn prepare<T>(
    bundle: &AnchorBundle,
    row: &Row,
    site: &Site,
    plan: &SitePlan,
    extra: &Extra,
    exec: &mut Exec<'_>,
) -> Result<Subject<T>, String>
where
    T: BenchElem + SeedElem,
{
    // Outside anything timed: the allowance the engines' outputs are read
    // against when their sums cancel.
    let call = call::recorded::<T>(bundle, row, site, plan)?.with_rounding_bound(exec)?;
    Subject::of(call, extra)
}

impl<T> Subject<T>
where
    T: BenchElem + SeedElem,
{
    /// The call, its rounding allowance evaluated, with the blocks the
    /// experiment measures it at.
    fn of(call: Call<T>, extra: &Extra) -> Result<Subject<T>, String> {
        let (name, sized) = (call.name.clone(), call.sized.clone());
        let conj = Conj::of::<T>(&sized, call.conj_b);
        let call = if conj == Conj::WrittenOut {
            call.materialized()
        } else {
            call
        };
        // An alias row reads one buffer twice, as the application passed it.
        let one = call.arrays.len() == 1;
        let conj_b = call.conj_b;
        let source = Source::of(call, one)?;
        let slot = Slot::new(&source.arrays.iter().map(Vec::len).collect::<Vec<_>>())?;
        let held = (0..extra.held)
            .map(|_| vec![<T as Element>::zero(); sized.elems_c()])
            .collect();
        let arena = if extra.fresh {
            None
        } else {
            Some(Arena::new(sized.elems_c(), &extra.offsets)?)
        };
        let digest = source
            .which
            .iter()
            .map(|&at| digest(&source.arrays[at]))
            .collect::<Vec<_>>()
            .join("+");
        let census = source.census();
        let reported = plan_of::<T>(&sized, conj_b)?;
        let plan_id = hex(&sha256(reported.as_bytes()))[..16].to_string();
        Ok(Subject {
            name,
            sized,
            source,
            conj_b,
            conj,
            ab: if one { [0, 0] } else { [0, 1] },
            slot,
            held,
            arena,
            census,
            digest,
            plan: (reported, plan_id),
            engines: Vec::new(),
            seen: Vec::new(),
            lines: Vec::new(),
            failed: false,
            disagreed: false,
            process: extra.process,
            fresh: extra.fresh,
        })
    }

    /// How many places the output is written at, a round: the offsets of the
    /// block, or one when a buffer is allocated afresh.
    fn places(&self) -> usize {
        self.arena.as_ref().map_or(1, |arena| arena.offsets.len())
    }

    /// The recorded operands copied into the block, and checked.
    fn fill(&mut self) -> Result<(), String> {
        let name = self.name.as_str();
        let source = &self.source;
        self.slot
            .fill(&source.arrays, &source.which)
            .map_err(|error| format!("{name}: {error}"))
    }

    /// One measurement at the place `place`: the recorded operands copied
    /// into the block and checked, the output's view cleared, then every
    /// engine once, in the engine order.  The view is the output at that
    /// place of the block's, or a buffer allocated here.
    ///
    /// # Errors
    ///
    /// The operands are not their source, or an engine wrote its output
    /// anywhere else than the view.
    fn measure(
        &mut self,
        place: usize,
        bench: &crate::Options,
        exec: &mut Exec<'_>,
    ) -> Result<Taken<T>, String> {
        self.fill()?;
        let inputs = Inputs {
            a: self.slot.part(self.ab[0]),
            b: self.slot.part(self.ab[1]),
            conj_b: self.conj_b,
            recorded: self.source.output.as_deref(),
            allowance: self.source.allowance.as_deref(),
        };
        let mut fresh;
        let view = match &mut self.arena {
            Some(arena) => arena.view(place),
            None => {
                fresh = vec![<T as Element>::zero(); self.sized.elems_c()];
                &mut fresh[..]
            }
        };
        // Outside anything timed, the view is cleared ([`super::measure`]).
        view.fill(<T as Element>::zero());
        let measured = run_operands_into(&self.sized, bench, exec, &inputs, None, view);
        let at = view.as_ptr() as usize;
        at_one_place(&self.name, at, &measured)?;
        Ok(Taken {
            measured,
            place,
            at,
            output: digest(view),
        })
    }

    /// What the measurement wrote, kept.  The engines are to be the same
    /// ones every time, and where each wrote is read against what was asked
    /// of the place: the view's address, and its distances from the 16-, 32-
    /// and 64-byte boundaries.
    ///
    /// # Errors
    ///
    /// No engine ran, others ran than before, or an engine's address is not
    /// what the place asked for.
    fn keep(
        &mut self,
        taken: Taken<T>,
        round: Option<usize>,
        arm: Arm,
        position: usize,
        opts: &SeedOptions,
        offsets: &[usize],
    ) -> Result<(), String> {
        let name = self.name.clone();
        let Taken {
            measured,
            place,
            at,
            output,
        } = taken;
        if measured.rows.is_empty() {
            return Err(format!("{name}: no engine ran"));
        }
        let engines: Vec<&str> = measured
            .rows
            .iter()
            .map(|row| row.engine.as_str())
            .collect();
        if self.engines.is_empty() {
            self.engines = engines.iter().map(|engine| engine.to_string()).collect();
        } else if engines != self.engines.iter().map(String::as_str).collect::<Vec<_>>() {
            return Err(format!(
                "{name}: a measurement ran {}, not {}",
                engines.join(","),
                self.engines.join(",")
            ));
        }
        // Of a block's offset: what the offset says.  Of a buffer allocated
        // afresh: nothing was asked; where the allocator put it is recorded.
        let asked = self
            .arena
            .as_ref()
            .map_or(residues(at), |arena| residues(arena.address(place)));
        for row in &measured.rows {
            let Some(written) = wrote_at(&measured, &row.engine) else {
                return Err(format!("{name}: where {} wrote is not known", row.engine));
            };
            if written != at || residues(written) != asked {
                return Err(format!(
                    "{name}: {} wrote at {written:#x}, {:?} from the 16-, 32- and 64-byte \
                     boundaries; the place asks {at:#x}, {asked:?}",
                    row.engine,
                    residues(written)
                ));
            }
        }
        let [mod16, mod32, mod64] = residues(at);
        let offset = self
            .arena
            .as_ref()
            .map_or_else(String::new, |arena| arena.offsets[place].to_string());
        for row in &measured.rows {
            let mismatched = row.notes.contains("MISMATCH");
            let agreement = agreement_of(&measured, &row.engine);
            if mismatched || agreement.is_some_and(|apart| !apart.within(TOLERANCE)) {
                self.disagreed = true;
            }
            self.seen.push(Seen {
                round,
                arm,
                place,
                at,
                engine: row.engine.clone(),
                samples: row.samples.clone(),
            });
            let relative = |apart: Option<Distance>| {
                apart.map_or_else(String::new, |apart| format!("{:.3e}", apart.relative))
            };
            let used = |apart: Option<Distance>| {
                apart
                    .and_then(|apart| apart.excess)
                    .map_or_else(String::new, |used| format!("{used:.3e}"))
            };
            let cells = [
                "seed-align".to_string(),
                self.name.clone(),
                row.engine.clone(),
                T::NAME.to_string(),
                opts.threads.to_string(),
                self.process.to_string(),
                round.map_or_else(|| "settle".to_string(), |round| round.to_string()),
                arm.name().to_string(),
                position.to_string(),
                offset.clone(),
                format!("{:.9e}", row.secs),
                format!("{:.4}", row.spread),
                row.samples
                    .iter()
                    .map(|secs| format!("{secs:.9e}"))
                    .collect::<Vec<_>>()
                    .join(" "),
                format!("{at:#x}"),
                mod16.to_string(),
                mod32.to_string(),
                mod64.to_string(),
                class(at).to_string(),
                (at / PAGE).to_string(),
                (at % PAGE).to_string(),
                output.clone(),
                relative(agreement),
                used(agreement),
                if mismatched { "yes" } else { "no" }.to_string(),
                row.notes.clone(),
                self.sized.elems_c().to_string(),
                self.arena
                    .as_ref()
                    .map_or_else(String::new, |arena| format!("{:#x}", arena.base())),
                self.arena
                    .as_ref()
                    .map_or_else(String::new, |arena| arena.bytes().to_string()),
                self.held.len().to_string(),
                if self.fresh { "fresh" } else { "arena" }.to_string(),
                format!("{:#x}", self.slot.address(0)),
                if self.slot.arrays() > 1 {
                    format!("{:#x}", self.slot.address(1))
                } else {
                    String::new()
                },
                self.slot.bytes().to_string(),
                self.census.cells().join("/"),
                self.digest.clone(),
                self.conj.name().to_string(),
                self.plan.1.clone(),
                opts.bench.prime_ms.to_string(),
                opts.bench.reps.to_string(),
                format!("{:?}", opts.bench.statistic),
                opts.rounds.to_string(),
                offsets
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(" "),
                ORDER_RULE.to_string(),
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
            ];
            self.lines.push(
                cells
                    .iter()
                    .map(crate::report::csv_field)
                    .collect::<Vec<_>>()
                    .join(","),
            );
        }
        Ok(())
    }

    /// Where everything is and what the planner makes of the call, once
    /// the memory was written and read.
    fn where_it_is(&self) {
        let buffers = if self.slot.arrays() == 1 {
            format!("A and B at {:#x}", self.slot.address(0))
        } else {
            format!(
                "A at {:#x}, B at {:#x}",
                self.slot.address(0),
                self.slot.address(1)
            )
        };
        println!(
            "\n   {}: operands in one page-aligned block of {} ({buffers}); {}; {} buffer(s) of \
             the output's size alive after it; B conjugate: {}",
            self.name,
            size(self.slot.bytes() as u64),
            resident(self.slot.address(0), self.slot.bytes()).describe(),
            self.held.len(),
            self.conj.name()
        );
        println!(
            "      recorded operands: {} elements, {} zero, {} subnormal; sha256 {}",
            self.census.elements, self.census.zero, self.census.subnormal, self.digest
        );
        match &self.arena {
            Some(arena) => {
                let places: Vec<String> = (0..arena.offsets.len())
                    .map(|place| {
                        let at = arena.address(place);
                        format!("{}:0x{at:x}", arena.offsets[place])
                    })
                    .collect();
                println!(
                    "      output: {} element(s), written into one page-aligned block of {} at \
                     {:#x} ({}); an offset in bytes and where it puts the output: {}",
                    self.sized.elems_c(),
                    size(arena.bytes() as u64),
                    arena.base(),
                    resident(arena.base(), arena.bytes()).describe(),
                    places.join(" ")
                )
            }
            None => println!(
                "      output: {} element(s), a zeroed buffer allocated afresh for each \
                 measurement, where the allocator puts it (output_at of every row)",
                self.sized.elems_c()
            ),
        }
        println!("      plan {}: {}", self.plan.1, self.plan.0);
    }

    /// This process's report of the call, per engine: over the rounds that
    /// count, the declared statistic of the pooled samples at each place,
    /// for each arm.
    fn report(&self, statistic: Statistic, counted: usize) {
        let pooled = |engine: &str, place: usize, arm: Arm| -> Vec<f64> {
            self.seen
                .iter()
                .filter(|seen| {
                    seen.round.is_some()
                        && seen.engine == engine
                        && seen.place == place
                        && seen.arm == arm
                })
                .flat_map(|seen| seen.samples.iter().copied())
                .collect()
        };
        let count = |engine: &str, place: usize, arm: Arm| {
            self.seen
                .iter()
                .filter(|seen| {
                    seen.round.is_some()
                        && seen.engine == engine
                        && seen.place == place
                        && seen.arm == arm
                })
                .count()
        };
        let mut table = Table::new(&[
            "engine",
            "offset:address",
            "aligned",
            "offset arm",
            "null arm",
            "null/offset",
            "offset arm / offset 0",
            "rounds a,n",
        ]);
        for engine in &self.engines {
            let first = statistic.of(&pooled(engine, 0, Arm::Offset));
            for place in 0..self.places() {
                let (mine, again) = (
                    statistic.of(&pooled(engine, place, Arm::Offset)),
                    statistic.of(&pooled(engine, place, Arm::Null)),
                );
                let over = |to: f64, from: f64| {
                    if from > 0.0 {
                        format!("{:.4}", to / from)
                    } else {
                        String::new()
                    }
                };
                let at = self
                    .seen
                    .iter()
                    .rev()
                    .find(|seen| seen.place == place)
                    .map_or(0, |seen| seen.at);
                let where_ = match &self.arena {
                    Some(arena) => format!("{}:0x{at:x}", arena.offsets[place]),
                    None => format!("fresh:0x{at:x}"),
                };
                table.row(vec![
                    engine.clone(),
                    where_,
                    class(at).to_string(),
                    seconds(mine),
                    seconds(again),
                    over(again, mine),
                    over(mine, first),
                    format!(
                        "{},{}",
                        count(engine, place, Arm::Offset),
                        count(engine, place, Arm::Null)
                    ),
                ]);
            }
        }
        println!(
            "\n== {} after {counted} round(s) that count: this process, the statistic of every \
             sample pooled over the rounds",
            self.name
        );
        table.print();
    }
}

/// A time for a table cell.
fn seconds(secs: f64) -> String {
    if secs <= 0.0 {
        "-".to_string()
    } else if secs < 1e-3 {
        format!("{:.1} us", secs * 1e6)
    } else {
        format!("{:.3} ms", secs * 1e3)
    }
}

/// One round of a call: every place of the output once, each measured twice
/// in a row, in the turned order; the round that is dropped (`round` is
/// `None`) measures each place once.
fn measure_round<T>(
    subject: &mut Subject<T>,
    opts: &SeedOptions,
    offsets: &[usize],
    round: Option<usize>,
    exec: &mut Exec<'_>,
) -> Result<(), String>
where
    T: BenchElem + SeedElem,
{
    let places = subject.places();
    let first = round.map_or(0, |round| {
        first_at(subject.process, opts.rounds, round, places)
    });
    let arms: &[Arm] = match round {
        Some(_) => &[Arm::Offset, Arm::Null],
        None => &[Arm::Offset],
    };
    for position in 0..places {
        let place = (first + position) % places;
        for arm in arms {
            let taken = subject.measure(place, &opts.bench, exec)?;
            subject.keep(taken, round, *arm, position, opts, offsets)?;
        }
    }
    Ok(())
}

/// A call of either element type, prepared for the experiment.
enum Any {
    Real(Box<Subject<f64>>),
    Complex(Box<Subject<Complex<f64>>>),
}

impl Any {
    fn name(&self) -> &str {
        match self {
            Any::Real(made) => &made.name,
            Any::Complex(made) => &made.name,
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

    fn disagreed(&self) -> bool {
        match self {
            Any::Real(made) => made.disagreed,
            Any::Complex(made) => made.disagreed,
        }
    }

    fn round(
        &mut self,
        opts: &SeedOptions,
        offsets: &[usize],
        round: Option<usize>,
        exec: &mut Exec<'_>,
    ) -> Result<(), String> {
        match self {
            Any::Real(made) => measure_round(made, opts, offsets, round, exec),
            Any::Complex(made) => measure_round(made, opts, offsets, round, exec),
        }
    }

    fn where_it_is(&self) {
        match self {
            Any::Real(made) => made.where_it_is(),
            Any::Complex(made) => made.where_it_is(),
        }
    }

    fn report(&self, statistic: Statistic, counted: usize) {
        match self {
            Any::Real(made) => made.report(statistic, counted),
            Any::Complex(made) => made.report(statistic, counted),
        }
    }

    fn lines(&self) -> impl Iterator<Item = &String> {
        let lines = match self {
            Any::Real(made) => &made.lines,
            Any::Complex(made) => &made.lines,
        };
        lines.iter()
    }

    /// The call's name, the id of the planner's report and the report.
    fn plan_line(&self, text: &mut String) {
        let (name, plan) = match self {
            Any::Real(made) => (&made.name, &made.plan),
            Any::Complex(made) => (&made.name, &made.plan),
        };
        text.push_str(&format!("{name}\t{}\t{}\n", plan.1, plan.0));
    }
}

/// The experiment's exit status.  A disagreement of the engines is a failure
/// wherever it happens.  A call that should have been measured and was not,
/// or nothing measured at all, is incomplete.
fn verdict(disagreed: bool, incomplete: bool) -> ExitCode {
    if disagreed {
        ExitCode::from(FAILED)
    } else if incomplete {
        ExitCode::from(INCOMPLETE)
    } else {
        ExitCode::SUCCESS
    }
}

/// `seed-align`.
pub fn run(args: &[String], threads: usize, exec: &mut Exec<'_>) -> ExitCode {
    let (extra, rest) = Extra::parse(args);
    let opts = SeedOptions::parse(&rest, threads);
    let manifest = match SeedManifest::vendored() {
        Ok(manifest) => manifest,
        Err(error) => {
            eprintln!("zqcbench: {error}");
            return ExitCode::from(FAILED);
        }
    };
    let bundle = match anchor_bundle(&manifest, opts.anchor_bundle.as_deref()) {
        Ok(Some(bundle)) => bundle,
        Ok(None) => {
            eprintln!(
                "zqcbench: seed-align needs the anchor bundle (--anchor-bundle DIR, or \
                 ZQCBENCH_ANCHOR_BUNDLE): it measures the operands the application recorded"
            );
            return ExitCode::from(INCOMPLETE);
        }
        Err(error) => {
            eprintln!("zqcbench: {error}");
            return ExitCode::from(FAILED);
        }
    };
    for name in &extra.calls {
        if extra.calls.iter().filter(|other| *other == name).count() > 1 {
            crate::die(&format!("--calls names {name:?} twice"));
        }
    }
    // The calls named, each where the manifest has it.  One whose row has no
    // recorded operands in the bundle is not measured, and is listed.
    let mut found: Vec<(usize, Site)> = Vec::new();
    let mut not_run: Vec<String> = Vec::new();
    'named: for name in &extra.calls {
        for (index, row) in manifest.rows.iter().enumerate() {
            let site = manifest.canonical_site(index);
            {
                if site.name(row) == *name {
                    if row.anchor.available {
                        found.push((index, site));
                    } else {
                        not_run.push(format!(
                            "{name}: the bundle holds no recorded operands of its row"
                        ));
                    }
                    continue 'named;
                }
            }
        }
        crate::die(&format!(
            "--calls {name:?}: no call of that name in the manifest"
        ));
    }
    print_environment(&opts, &manifest, Some(&bundle));
    let where_ = if extra.fresh {
        "a zeroed buffer allocated afresh for each measurement"
    } else {
        "one page-aligned block a call, at a chosen offset"
    };
    println!("experiment   : seed-align (not the gate); the output written into {where_}");
    println!(
        "output      : {} buffer(s) of the output's size kept alive for the run, allocated after \
         the operands' block",
        extra.held
    );
    println!(
        "offsets     : {} bytes; a round tries them from place {} of the list, then ascending \
         ({ORDER_RULE}); this is process {}",
        extra
            .offsets
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(","),
        first_at(extra.process, opts.rounds, 0, extra.offsets.len()),
        extra.process
    );
    println!(
        "arms        : each offset twice in a row, the measurement that counts then the null at \
         the same offset; one round dropped before the first that counts; every sample recorded"
    );

    // Every call is prepared before the first is measured.
    let mut calls: Vec<Any> = Vec::new();
    for (index, site) in &found {
        let row = &manifest.rows[*index];
        let plan = manifest.plan(site).unwrap_or_else(|problems| {
            panic!(
                "{}: an available anchor plans: {problems:?}",
                site.name(row)
            )
        });
        let made = if call::all_real(&manifest, &plan) {
            prepare::<f64>(&bundle, row, site, &plan, &extra, exec)
                .map(|made| Any::Real(Box::new(made)))
        } else {
            prepare::<Complex<f64>>(&bundle, row, site, &plan, &extra, exec)
                .map(|made| Any::Complex(Box::new(made)))
        };
        match made {
            Ok(made) => calls.push(made),
            Err(error) => not_run.push(format!("{}: {error}", site.name(row))),
        }
    }
    // Before the first round that counts, every call is measured once and
    // the result dropped ([`super::Prepared::settle`]).
    for made in &mut calls {
        if let Err(error) = made.round(&opts, &extra.offsets, None, exec) {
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
            match made.round(&opts, &extra.offsets, Some(round), exec) {
                Ok(()) => made.report(opts.bench.statistic, round + 1),
                Err(error) => {
                    made.fail();
                    not_run.push(format!("{}: round {round}: {error}", made.name()));
                }
            }
        }
    }
    // Where everything is, read now that the memory was written and read.
    for made in &calls {
        made.where_it_is();
    }
    for line in &not_run {
        println!("   NOT RUN: {line}");
    }
    if let Some(path) = &opts.csv {
        write_csv(path, &calls);
    }
    let disagreed = calls.iter().any(Any::disagreed);
    if disagreed {
        eprintln!(
            "zqcbench: seed-align: the engines disagreed, or one did not reproduce the recorded \
             output"
        );
    } else if calls.is_empty() {
        eprintln!("zqcbench: seed-align measured nothing");
    }
    verdict(disagreed, !not_run.is_empty() || calls.is_empty())
}

/// The CSV of every measurement, and beside it the planner's report of
/// every call.
fn write_csv(path: &Path, calls: &[Any]) {
    let mut text = format!("{}\n", COLUMNS.join(","));
    for made in calls {
        for line in made.lines() {
            text.push_str(line);
            text.push('\n');
        }
    }
    match std::fs::write(path, text) {
        Ok(()) => println!("\nwrote {}", path.display()),
        Err(error) => eprintln!("zqcbench: cannot write {}: {error}", path.display()),
    }
    let mut with = path.as_os_str().to_os_string();
    with.push(".plans.txt");
    let plans = Path::new(&with);
    let mut text = String::from("call\tplan_id\tplan_report\n");
    for made in calls {
        made.plan_line(&mut text);
    }
    match std::fs::write(plans, text) {
        Ok(()) => println!("wrote {}", plans.display()),
        Err(error) => eprintln!("zqcbench: cannot write {}: {error}", plans.display()),
    }
}
