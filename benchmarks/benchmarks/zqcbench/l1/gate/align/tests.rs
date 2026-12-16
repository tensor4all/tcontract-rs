//! What the experiment asks of a place, and how it measures.

use num_complex::Complex;
use tcontract_kernel::Element;

use super::super::tests::{calls, options, with_exec};
use super::*;

/// The engines this binary has, in their declared order.
const ENGINES: &[&str] = crate::ENGINE_ORDER;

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

/// The cell named `name` in a row of the experiment's CSV.
fn cell<'a>(row: &'a [String], name: &str) -> &'a str {
    let at = COLUMNS
        .iter()
        .position(|&column| column == name)
        .expect("a column");
    row.get(at).expect("the column is in the row")
}

/// The options of the experiment as a test gives them.
fn extra(offsets: &[usize], process: usize, fresh: bool, held: usize) -> Extra {
    Extra {
        calls: vec!["corpus/case@tag".to_string()],
        offsets: offsets.to_vec(),
        process,
        fresh,
        held,
    }
}

#[test]
fn a_block_starts_at_a_page_and_puts_the_output_where_the_offset_says() {
    // The output of sigma.green@call001: 3364 elements of 16 bytes.
    let offsets = [0usize, 16, 32, 48, 64, 80, 4096, 4112];
    assert_eq!(offsets, OFFSETS);
    let mut arena = Arena::<Complex<f64>>::new(3364, &offsets).expect("a block");
    assert_eq!(arena.base() % PAGE, 0);
    // 3364 elements and 4112 bytes more: 57936 bytes, fifteen pages.
    assert_eq!(arena.bytes(), 15 * PAGE);
    let classes: Vec<&str> = (0..offsets.len())
        .map(|place| class(arena.address(place)))
        .collect();
    for (place, &offset) in offsets.iter().enumerate() {
        let at = arena.base() + offset;
        assert_eq!(arena.address(place), at);
        // Of the 16-, 32- and 64-byte boundaries: what the offset says.
        assert_eq!(residues(at), [offset % 16, offset % 32, offset % 64]);
        assert_eq!(arena.view(place).len(), 3364);
        assert_eq!(arena.view(place).as_ptr() as usize, at);
        // The whole output, and the furthest one no further than the block.
        assert!(at + 3364 * 16 <= arena.base() + arena.bytes());
    }
    assert_eq!(classes, ["64", "16", "32", "16", "64", "16", "64", "16"]);
    assert_eq!(
        [0usize, 8, 16, 32, 48, 64, 4112].map(class),
        ["64", "8", "16", "32", "16", "64", "16"]
    );
    assert_eq!(class(7), "other");
}

#[test]
fn clearing_a_view_leaves_the_rest_of_the_block_alone() {
    let mut arena = Arena::<Complex<f64>>::new(4, &[16, 4096]).expect("a block");
    assert_eq!(arena.bytes(), 2 * PAGE);
    for value in arena.whole() {
        *value = Complex::new(7.0, -7.0);
    }
    assert_eq!(arena.whole().len(), 2 * PAGE / 16);
    arena.view(1).fill(<Complex<f64> as Element>::zero());
    for (i, value) in arena.whole().iter().enumerate() {
        let inside = (4096 / 16..4096 / 16 + 4).contains(&i);
        assert_eq!(*value == Complex::new(0.0, 0.0), inside, "element {i}");
    }
    // The first place is the offset 16: the element before it is untouched.
    arena.view(0).fill(<Complex<f64> as Element>::one());
    assert_eq!(arena.whole()[0], Complex::new(7.0, -7.0));
    assert_eq!(arena.whole()[1], Complex::new(1.0, 0.0));
    assert_eq!(arena.whole()[4], Complex::new(1.0, 0.0));
    assert_eq!(arena.whole()[5], Complex::new(7.0, -7.0));
}

#[test]
fn a_block_is_refused_what_it_cannot_hold() {
    let Err(none) = Arena::<Complex<f64>>::new(4, &[]) else {
        panic!("refused")
    };
    assert!(none.contains("no offset"), "{none}");
    let Err(off) = Arena::<Complex<f64>>::new(4, &[0, 8]) else {
        panic!("refused")
    };
    assert!(
        off.contains("does not start on an element of 16 bytes"),
        "{off}"
    );
    // Eight bytes is an element of f64.
    assert!(Arena::<f64>::new(4, &[0, 8]).is_ok());
    let Err(fit) = Arena::<Complex<f64>>::new(usize::MAX, &[0]) else {
        panic!("refused")
    };
    assert!(fit.contains("do not fit"), "{fit}");
}

#[test]
fn the_first_offset_of_a_round_turns_with_the_process_and_the_round() {
    // Eight offsets, eight processes of two rounds: each is first exactly
    // twice, and never in the same round of two processes.
    let mut first = [0usize; 8];
    for process in 0..8 {
        for round in 0..2 {
            first[first_at(process, 2, round, 8)] += 1;
        }
    }
    assert_eq!(first, [2; 8]);
    assert_eq!(first_at(0, 2, 0, 8), 0);
    assert_eq!(first_at(3, 2, 1, 8), 7);
    assert_eq!(first_at(4, 2, 0, 8), 0);
    // A run of two processes and two rounds over four offsets.
    assert_eq!(
        [[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]],
        [0, 1, 2, 3].map(|n| {
            let at = first_at(n / 2, 2, n % 2, 4);
            std::array::from_fn(|position| (at + position) % 4)
        })
    );
    assert_eq!(first_at(1, 4, 0, 0), 0);
}

#[test]
fn the_experiments_own_options_are_taken_and_the_rest_left_to_the_commands() {
    let args = |given: &[&str]| -> Vec<String> { given.iter().map(|s| s.to_string()).collect() };
    let (extra, rest) = Extra::parse(&args(&[
        "--calls",
        "corpus/a@tag,corpus/b@",
        "--offsets",
        "0, 16",
        "--process",
        "4",
        "--output",
        "fresh",
        "--held",
        "15",
        "--rounds",
        "3",
        "--engines",
        "plan,tblis",
    ]));
    assert_eq!(extra.calls, ["corpus/a@tag", "corpus/b@"]);
    assert_eq!(extra.offsets, [0, 16]);
    assert_eq!((extra.process, extra.fresh, extra.held), (4, true, 15));
    assert_eq!(rest, args(&["--rounds", "3", "--engines", "plan,tblis"]));
    // What a round of the declared run is given.
    let (extra, rest) = Extra::parse(&args(&["--calls", "corpus/a@tag", "--reps", "5"]));
    assert_eq!(extra.offsets, OFFSETS);
    assert_eq!((extra.process, extra.fresh, extra.held), (0, false, 0));
    assert_eq!(rest, args(&["--reps", "5"]));
}

/// A subject of a small call, on generated operands that stand in for the
/// recorded ones, and the options of a quick measurement.
fn subject(offsets: &[usize], process: usize, fresh: bool, held: usize) -> Subject<Complex<f64>> {
    let (real, _seeded) = calls("pbc_r_ri_gdf_hf_corpus/energy.coulomb");
    assert_eq!(real.sized.elems_c(), 1);
    Subject::of(real, &extra(offsets, process, fresh, held)).expect("prepared")
}

#[test]
fn a_round_writes_each_offset_twice_in_a_row_where_the_offset_says() {
    let opts = SeedOptions::parse(
        &[
            "--reps".to_string(),
            "2".to_string(),
            "--prime-ms".to_string(),
            "0".to_string(),
            "--statistic".to_string(),
            "median".to_string(),
            "--rounds".to_string(),
            "2".to_string(),
        ],
        1,
    );
    let offsets = [0usize, 16, 32, 48];
    with_exec(|exec| {
        let mut subject = subject(&offsets, 2, false, 2);
        assert_eq!(subject.places(), 4);
        assert_eq!(subject.held.len(), 2);
        assert!(!subject.plan.0.is_empty(), "{}", subject.plan.0);
        assert_eq!(subject.plan.1.len(), 16);
        let base = subject.arena.as_ref().expect("a block").base();
        // The dropped round, then two that count.
        measure_round(&mut subject, &opts, &offsets, None, exec).expect("settled");
        for counted in 0..2 {
            measure_round(&mut subject, &opts, &offsets, Some(counted), exec).expect("a round");
        }
        assert!(!subject.disagreed && !subject.failed);
        assert_eq!(subject.engines, ENGINES);
        // (4 + 2 * 8) measurements, each every engine, and a row of the
        // record for each.
        assert_eq!(subject.seen.len(), (4 + 16) * ENGINES.len());
        assert_eq!(subject.lines.len(), subject.seen.len());
        // The order: the dropped round as given; then from place 0, as
        // process 2 and round 0 say ((2 * 2 + 0) mod 4); then from place 1.
        let order: Vec<(Option<usize>, Arm, usize)> = subject
            .seen
            .iter()
            .filter(|seen| seen.engine == ENGINES[0])
            .map(|seen| (seen.round, seen.arm, seen.place))
            .collect();
        let once = |round: Option<usize>, first: usize| {
            let arms: &[Arm] = match round {
                Some(_) => &[Arm::Offset, Arm::Null],
                None => &[Arm::Offset],
            };
            (0..4)
                .flat_map(|position| {
                    arms.iter()
                        .map(move |&arm| (round, arm, (first + position) % 4))
                })
                .collect::<Vec<_>>()
        };
        let mut asked = once(None, 0);
        asked.extend(once(Some(0), 0));
        asked.extend(once(Some(1), 1));
        assert_eq!(order, asked);

        // Every measurement wrote where its offset says, and its row of the
        // record says the same.
        for (seen, line) in subject.seen.iter().zip(&subject.lines) {
            let offset = offsets[seen.place];
            let at = base + offset;
            assert_eq!(seen.at, at, "round {:?}, {}", seen.round, seen.engine);
            assert_eq!(residues(seen.at), [offset % 16, offset % 32, offset % 64]);
            assert_eq!(seen.samples.len(), 2);
            assert!(seen.samples.iter().all(|&secs| secs > 0.0));
            let row = cells(line);
            assert_eq!(row.len(), COLUMNS.len(), "{line}");
            assert_eq!(cell(&row, "experiment"), "seed-align");
            assert_eq!(cell(&row, "engine"), seen.engine);
            assert_eq!(
                cell(&row, "round").to_string(),
                seen.round
                    .map_or_else(|| "settle".to_string(), |n| n.to_string())
            );
            assert_eq!(cell(&row, "arm"), seen.arm.name());
            assert_eq!(cell(&row, "output_at"), format!("{at:#x}"));
            assert_eq!(cell(&row, "offset_bytes"), offset.to_string());
            assert_eq!(
                [
                    cell(&row, "output_mod16").to_string(),
                    cell(&row, "output_mod32").to_string(),
                    cell(&row, "output_mod64").to_string()
                ],
                [
                    (offset % 16).to_string(),
                    (offset % 32).to_string(),
                    (offset % 64).to_string()
                ]
            );
            assert_eq!(cell(&row, "output_class"), class(at));
            assert_eq!(cell(&row, "output_in_page"), (at % PAGE).to_string());
            assert_eq!(cell(&row, "arena_at"), format!("{base:#x}"));
            assert_eq!(cell(&row, "arena_bytes"), PAGE.to_string());
            assert_eq!(cell(&row, "output_mode"), "arena");
            assert_eq!(cell(&row, "held_buffers"), "2");
            assert_eq!(cell(&row, "process"), "2");
            assert_eq!(cell(&row, "mismatch"), "no");
            assert_eq!(cell(&row, "samples").split(' ').count(), 2);
            let sha256 = cell(&row, "output_sha256");
            assert!(sha256.chars().all(|c| c.is_ascii_hexdigit()) && sha256.len() == 64);
        }
        // One element and 48 bytes more fit in a page.
        assert_eq!(subject.arena.as_ref().map(Arena::bytes), Some(PAGE));
    });
}

#[test]
fn a_fresh_output_is_a_buffer_apiece_and_the_block_is_not_made() {
    let opts = options("median");
    with_exec(|exec| {
        let mut subject = subject(&OFFSETS, 0, true, 0);
        assert!(subject.arena.is_none());
        assert_eq!(subject.places(), 1);
        measure_round(&mut subject, &opts, &OFFSETS, None, exec).expect("settled");
        measure_round(&mut subject, &opts, &OFFSETS, Some(0), exec).expect("a round");
        // The dropped round once, then the measurement and its null.
        assert_eq!(subject.seen.len(), 3 * ENGINES.len());
        for line in &subject.lines {
            let row = cells(line);
            assert_eq!(row.len(), COLUMNS.len());
            assert_eq!(cell(&row, "output_mode"), "fresh");
            assert_eq!(cell(&row, "arena_at"), "");
            assert_eq!(cell(&row, "arena_bytes"), "");
            assert_eq!(cell(&row, "offset_bytes"), "");
            assert_eq!(cell(&row, "held_buffers"), "0");
        }
    });
}

#[test]
fn a_place_is_refused_that_an_engine_wrote_anywhere_else_than_it_asked() {
    let opts = options("median");
    with_exec(|exec| {
        let mut subject = subject(&[0, 16], 0, false, 0);
        let base = subject.arena.as_ref().expect("a block").base();
        let taken = subject
            .measure(1, &opts.bench, exec)
            .expect("a measurement");
        let at = base + 16;
        assert_eq!(taken.at, at);
        subject
            .keep(taken, Some(0), Arm::Offset, 0, &opts, &[0, 16])
            .expect("kept");

        // What the runner would report had an engine written at the place's
        // address with the other alignment asked for.
        let taken = subject
            .measure(0, &opts.bench, exec)
            .expect("a measurement");
        let mut elsewhere = taken.measured;
        for (_, written) in &mut elsewhere.written {
            *written = at;
        }
        let refused = subject
            .keep(
                Taken {
                    measured: elsewhere,
                    place: 0,
                    at: base,
                    output: String::new(),
                },
                Some(0),
                Arm::Null,
                0,
                &opts,
                &[0, 16],
            )
            .expect_err("refused");
        assert!(
            refused.contains("the place asks") && refused.contains(&format!("{at:#x}")),
            "{refused}"
        );
        // Nothing of it was kept.
        assert_eq!(subject.seen.len(), ENGINES.len());
    });
}
