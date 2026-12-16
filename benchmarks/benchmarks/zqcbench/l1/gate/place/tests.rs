//! The block the gate times from, the census of values, and what the kernel
//! says of memory.

use num_complex::Complex;
use tcontract_bench::seed::generator::to_le_bytes;
use tcontract_bench::seed::sha256::{hex, sha256};

use super::{digest, of_smaps, same, Census, Resident, Slot, PAGE};

type C = Complex<f64>;

#[test]
fn a_slot_holds_its_arrays_at_page_boundaries() {
    // Bytes that are not a multiple of a page: the next array still starts
    // at a page boundary.
    let slot = Slot::<C>::new(&[3, 5]).expect("a slot");
    assert_eq!(slot.arrays(), 2);
    for part in 0..2 {
        assert_eq!(slot.address(part) % PAGE, 0, "array {part}");
    }
    assert_eq!(slot.address(1) - slot.address(0), PAGE);
    assert_eq!(slot.bytes(), 2 * PAGE);
    assert_eq!(slot.part(0).len(), 3);
    assert_eq!(slot.part(1).len(), 5);
}

#[test]
fn what_was_written_is_what_the_source_holds_at_the_same_place() {
    let mut slot = Slot::<C>::new(&[4, 4]).expect("a slot");
    let source = |from: f64| -> Vec<Vec<C>> {
        vec![
            (0..4)
                .map(|n| C::new(from + n as f64, -(from + n as f64)))
                .collect(),
            (0..4)
                .map(|n| C::new(from - n as f64, 0.5 * from + n as f64))
                .collect(),
        ]
    };
    let (recorded, generated) = (source(0.0), source(10.0));
    let at = [slot.address(0), slot.address(1)];
    slot.fill(&recorded, &[0, 1]).expect("the copy");
    assert!(same(slot.part(0), &recorded[0]) && same(slot.part(1), &recorded[1]));

    // The other source, crossed: each array lands where the other was.
    slot.fill(&generated, &[1, 0]).expect("the copy");
    assert_eq!([slot.address(0), slot.address(1)], at);
    assert!(same(slot.part(0), &generated[1]) && same(slot.part(1), &generated[0]));
    assert!(!same(slot.part(0), &recorded[0]));

    // A source of another length, or one array too few, is refused.
    let short = vec![recorded[0].clone(), vec![C::new(0.0, 0.0); 3]];
    assert!(slot.fill(&short, &[0, 1]).is_err());
    assert!(slot.fill(&recorded, &[0]).is_err());
}

#[test]
fn one_array_is_read_for_both_operands() {
    let mut slot = Slot::<C>::new(&[6]).expect("a slot");
    let one = vec![(0..6).map(|n| C::new(n as f64, 1.0)).collect::<Vec<_>>()];
    slot.fill(&one, &[0]).expect("the copy");
    assert!(same(slot.part(0), &one[0]));
    assert_eq!(slot.bytes(), PAGE);
}

#[test]
fn the_same_bits_are_the_same_array() {
    assert!(same(&[C::new(0.0, -0.0)], &[C::new(0.0, -0.0)]));
    // A negative zero is another bit pattern.
    assert!(!same(&[C::new(0.0, 0.0)], &[C::new(0.0, -0.0)]));
    assert!(!same(&[1.0f64], &[1.0f64, 2.0]));
    assert!(!same::<f64>(&[], &[0.0]));
    assert!(same::<f64>(&[], &[]));
}

#[test]
fn the_digest_is_of_the_stored_bytes() {
    let complex = [C::new(1.0, -0.5), C::new(2.5, 0.0), C::new(-3.0, 1e-300)];
    assert_eq!(digest(&complex), hex(&sha256(&to_le_bytes(&complex))));
    let real = [1.0f64, -0.5, 1e-310];
    assert_eq!(digest(&real), hex(&sha256(&to_le_bytes(&real))));
    assert_ne!(digest(&complex), digest(&complex[..2]));
}

#[test]
fn the_census_counts_zeros_and_subnormals() {
    let a = [
        C::new(0.0, 0.0),
        C::new(1.0, 1e-320),
        C::new(-1e-310, 2.0),
        C::new(0.0, 1.0),
        C::new(3.0, -4.0),
    ];
    let b = [C::new(0.0, 0.0)];
    let found = Census::of(&[&a, &b]);
    assert_eq!(
        found,
        Census {
            elements: 6,
            zero: 2,
            subnormal: 2
        }
    );
    assert_eq!(found.cells(), ["6", "2", "2"]);
    // A float64 element has no imaginary part to be subnormal.
    assert_eq!(
        Census::of(&[&[0.0f64, 1e-320, 1.0]]),
        Census {
            elements: 3,
            zero: 1,
            subnormal: 1
        }
    );
}

#[test]
fn what_smaps_says_of_a_range() {
    let text = "\
1000-2000 rw-p 00000000 00:00 0
Size:                  4 kB
Rss:                   4 kB
AnonHugePages:         0 kB
N0=                    4 kB
N1=                    0 kB
2000-3000 rw-p 00000000 00:00 0
Size:                  4 kB
Rss:                   8 kB
AnonHugePages:         4 kB
N0=                    0 kB
N1=                    8 kB
N0IsNotAStat=          1 kB
3000-4000 ---p 00000000 00:00 0
Size:                  4 kB
VmFlags: rd mr mw me sd
";
    // Within the first range alone.
    assert_eq!(
        of_smaps(text, 0x1000, 0x1800),
        Resident {
            anon_huge_kb: Some(0),
            nodes: Some(vec![(0, 4), (1, 0)]),
        }
    );
    // Spanning two: what they say is summed, and a line that merely starts
    // with an `N` is not a node.
    assert_eq!(
        of_smaps(text, 0x1800, 0x2800),
        Resident {
            anon_huge_kb: Some(4),
            nodes: Some(vec![(0, 4), (1, 8)]),
        }
    );
    assert_eq!(
        of_smaps(text, 0x1800, 0x2800).cells(),
        ["4".to_string(), "N0=4 N1=8".to_string()]
    );
    // A range that tells neither.
    assert_eq!(of_smaps(text, 0x3000, 0x4000), Resident::default());
    assert_eq!(Resident::default().describe(), "the kernel does not say");
    // Nothing covers the block.
    assert_eq!(of_smaps(text, 0x5000, 0x6000), Resident::default());
}
