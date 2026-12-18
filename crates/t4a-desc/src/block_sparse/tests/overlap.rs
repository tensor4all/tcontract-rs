//! Exact touched-element disjointness, interleaved sector windows,
//! intra-block self-overlap and lowest-offending-block reporting.

use super::*;

#[test]
fn adjacent_packed_blocks_are_disjoint_and_overlapping_packed_blocks_rejected() {
    assert!(BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2, 1],
        vec![2, 2, 2],
        vec![0, 0, 1, 0],
        vec![4, 0],
        None,
    )
    .is_ok());

    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2, 1],
        vec![2, 2, 2],
        vec![0, 0, 1, 0],
        vec![0, 3],
        None,
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::Overlap { block: 0, other: 1 });
}

#[test]
fn accepts_interleaved_row_windows_of_a_shared_sector_matrix() {
    // Three 2×4 row blocks of a 6×4 column-major sector (ld = 6):
    // Block 0: {0,1, 6,7, 12,13, 18,19}   bounding [0, 20)
    // Block 1: {2,3, 8,9, 14,15, 20,21}   bounding [2, 22)
    // Block 2: {4,5, 10,11, 16,17, 22,23} bounding [4, 24)
    let desc = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![3, 1],
        vec![2, 2, 2, 4],
        vec![0, 0, 1, 0, 2, 0],
        vec![0, 2, 4],
        Some(vec![1, 6, 1, 6, 1, 6]),
    )
    .unwrap();
    assert_eq!(desc.required_len(), 24);
    assert_eq!(desc.block_span(0), 20);
    assert_eq!(desc.block_span(1), 20);
    assert_eq!(desc.block_span(2), 20);
}

#[test]
fn accepts_large_interleaved_windows_in_constant_time() {
    // Two 5000 × 10_000_000 interleaved windows of a 10000 × 10_000_000 sector.
    // Must succeed immediately via the modular certificate without enumerating
    // elements.
    let desc = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2, 1],
        vec![5_000, 5_000, 10_000_000],
        vec![0, 0, 1, 0],
        vec![0, 5_000],
        Some(vec![1, 10_000, 1, 10_000]),
    )
    .unwrap();
    assert_eq!(desc.required_len(), 100_000_000_000);
}

#[test]
fn accepts_3d_interleaved_octants_of_a_shared_tensor() {
    // 4×4×4 tensor (strides [1, 4, 16]) split into eight 2×2×2 octants.
    let coords = vec![
        0, 0, 0, // off 0
        1, 0, 0, // off 2
        0, 1, 0, // off 8
        1, 1, 0, // off 10
        0, 0, 1, // off 32
        1, 0, 1, // off 34
        0, 1, 1, // off 40
        1, 1, 1, // off 42
    ];
    let offsets = vec![0, 2, 8, 10, 32, 34, 40, 42];
    let strides = [1, 4, 16].repeat(8);
    let desc = BlockSparseDesc::new(
        ScalarKind::C64,
        vec![2, 2, 2],
        vec![2, 2, 2, 2, 2, 2],
        coords,
        offsets,
        Some(strides),
    )
    .unwrap();
    assert_eq!(desc.required_len(), 64);
}

#[test]
fn rejects_overlapping_interleaved_windows() {
    // Block 0: 3×2, ld = 4 at offset 0 -> {0, 1, 2, 4, 5, 6}
    // Block 1: 2×2, ld = 4 at offset 2 -> {2, 3, 6, 7} (collides at 2 and 6)
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2, 1],
        vec![3, 2, 2],
        vec![0, 0, 1, 0],
        vec![0, 2],
        Some(vec![1, 4, 1, 4]),
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::Overlap { block: 0, other: 1 });
}

#[test]
fn block_fitting_inside_strided_gap_is_accepted_and_touching_boundary_rejected() {
    // Block 0: 2×2 with strides [1, 4] at offset 0 -> {0, 1, 4, 5}, gap is {2, 3}.
    // Block 1: 2×1 at offset 2 -> {2, 3} (disjoint).
    assert!(BlockSparseDesc::new(
        ScalarKind::F64,
        vec![1, 2],
        vec![2, 2, 1],
        vec![0, 0, 0, 1],
        vec![0, 2],
        Some(vec![1, 4, 1, 1]),
    )
    .is_ok());

    // Block 1 shifted to offset 3 touches {3, 4}, colliding with block 0 at 4.
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![1, 2],
        vec![2, 2, 1],
        vec![0, 0, 0, 1],
        vec![0, 3],
        Some(vec![1, 4, 1, 1]),
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::Overlap { block: 0, other: 1 });
}

#[test]
fn coprime_strided_blocks_disjoint_and_overlapping_via_leapfrog() {
    // Block 0: {0, 3, 6, 9} (extent 4, stride 3, offset 0)
    // Block 1: {1, 5, 13} — wait: extent 3, stride 4, offset 1 -> {1, 5, 9}! Collides at 9!
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2],
        vec![4, 3],
        vec![0, 1],
        vec![0, 1],
        Some(vec![3, 4]),
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::Overlap { block: 0, other: 1 });

    // Shorten block 1 to extent 2 -> {1, 5}: completely disjoint from {0, 3, 6, 9}.
    assert!(BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2],
        vec![4, 2],
        vec![0, 1],
        vec![0, 1],
        Some(vec![3, 4]),
    )
    .is_ok());
}

#[test]
fn non_hierarchical_injective_blocks_and_overlap_detection() {
    // Block 0: extents [3, 2], strides [2, 3], offset 0 -> {0, 2, 3, 4, 5, 7} (injective!).
    // Block 1: extents [2, 1], strides [5, 1], offset 1 -> {1, 6} (fits in exact gaps).
    assert!(BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2, 2],
        vec![3, 2, 2, 1],
        vec![0, 0, 1, 1],
        vec![0, 1],
        Some(vec![2, 3, 5, 1]),
    )
    .is_ok());

    // Block 1 with stride 6 at offset 1 -> {1, 7}: collides with block 0 at 7.
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2, 2],
        vec![3, 2, 2, 1],
        vec![0, 0, 1, 1],
        vec![0, 1],
        Some(vec![2, 3, 6, 1]),
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::Overlap { block: 0, other: 1 });
}

#[test]
fn rejects_self_overlapping_strides_and_allows_unit_extent_zero_stride() {
    // Zero stride on an extent >= 2 mode aliases elements.
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F64,
            vec![1, 1],
            vec![2, 2],
            vec![0, 0],
            vec![0],
            Some(vec![0, 1]),
        )
        .unwrap_err(),
        BlockSparseError::SelfOverlap { block: 0 }
    );

    // Identical strides [1, 1] on 2×2 aliases (1, 0) and (0, 1) at offset 1.
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F64,
            vec![1, 1],
            vec![2, 2],
            vec![0, 0],
            vec![0],
            Some(vec![1, 1]),
        )
        .unwrap_err(),
        BlockSparseError::SelfOverlap { block: 0 }
    );

    // Non-trivial GCD collision: extents [3, 2], strides [2, 4] -> (2, 0) == (0, 1) == 4.
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F64,
            vec![1, 1],
            vec![3, 2],
            vec![0, 0],
            vec![0],
            Some(vec![2, 4]),
        )
        .unwrap_err(),
        BlockSparseError::SelfOverlap { block: 0 }
    );

    // 3-mode non-hierarchical self-overlap where no pair collides on its own,
    // wait: extents [2, 2, 2], strides [2, 3, 5] -> (1, 1, 0) == 5 == (0, 0, 1)!
    // Pairwise GCD checks pass (5/1>=2, 3/1>=2, 5/1>=2), only the 3-way sum collides!
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F64,
            vec![1, 1, 1],
            vec![2, 2, 2],
            vec![0, 0, 0],
            vec![0],
            Some(vec![2, 3, 5]),
        )
        .unwrap_err(),
        BlockSparseError::SelfOverlap { block: 0 }
    );

    // Unit extent with stride 0 (or arbitrary stride) does not alias.
    let desc = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![1, 1],
        vec![1, 3],
        vec![0, 0],
        vec![0],
        Some(vec![0, 1]),
    )
    .unwrap();
    assert_eq!(desc.block_span(0), 3);
}

#[test]
fn empty_blocks_never_overlap_and_do_not_self_overlap() {
    // Block 0 is 2×2 at [0, 4); block 1 is 0×2 at offset 1 (inside block 0) with stride [0, 0].
    let desc = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2, 1],
        vec![2, 0, 2],
        vec![0, 0, 1, 0],
        vec![0, 1],
        Some(vec![1, 2, 0, 0]),
    )
    .unwrap();
    assert_eq!(desc.required_len(), 4);
}

#[test]
fn reports_lowest_overlapping_block_index_not_lowest_offset() {
    // Blocks 3 and 4 overlap at offsets 0..4; blocks 0 and 2 overlap at offsets 100..104.
    // Must report (0, 2).
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![5],
        vec![4, 4, 4, 4, 4],
        vec![0, 1, 2, 3, 4],
        vec![100, 200, 102, 0, 2],
        None,
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::Overlap { block: 0, other: 2 });
}

#[test]
fn detects_overlap_hidden_under_a_wide_disjoint_strided_block() {
    // Block 0: {0, 99} (bounding [0, 100), does not touch [2, 10)).
    // Block 1: {2..10}
    // Block 2: {5..8} (overlaps block 1, hidden under block 0's wide bounding interval).
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![3],
        vec![2, 8, 3],
        vec![0, 1, 2],
        vec![0, 2, 5],
        Some(vec![99, 1, 1]),
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::Overlap { block: 1, other: 2 });
}

#[test]
fn reports_lowest_partner_when_one_block_overlaps_several() {
    // Block 0 ([0, 10)) overlaps block 3 ([2, 4)) and block 1 ([6, 8)).
    // Must report (0, 1), not (0, 3), even though block 3 comes earlier in offset order.
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![4],
        vec![10, 2, 2, 2],
        vec![0, 1, 2, 3],
        vec![0, 6, 20, 2],
        None,
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::Overlap { block: 0, other: 1 });
}

/// Brute-force reference set of touched elements for a 2D block, returning
/// `None` if the block aliases itself.
fn brute_force_2d(offset: usize, ext: [usize; 2], stride: [usize; 2]) -> Option<Vec<usize>> {
    let mut elems = Vec::with_capacity(ext[0] * ext[1]);
    for i0 in 0..ext[0] {
        for i1 in 0..ext[1] {
            elems.push(offset + i0 * stride[0] + i1 * stride[1]);
        }
    }
    elems.sort_unstable();
    let len = elems.len();
    elems.dedup();
    (elems.len() == len).then_some(elems)
}

#[test]
fn exact_disjointness_matches_brute_force_oracle_on_small_2d_strided_pairs() {
    // Deterministically sweep combinations of extents, strides (hierarchical,
    // transposed, non-hierarchical, self-overlapping) and offsets, asserting
    // exact agreement with brute-force element-set enumeration.
    let shapes = [[2, 2], [2, 3], [3, 2], [1, 3]];
    let strides = [
        [1, 1],
        [1, 2],
        [1, 3],
        [1, 4],
        [2, 3],
        [3, 1],
        [3, 2],
        [0, 1],
    ];
    let offsets = [0usize, 1, 2, 3, 5];

    for &ea in &shapes {
        for &sa in &strides {
            let set_a = brute_force_2d(0, ea, sa);
            for &eb in &shapes {
                for &sb in &strides {
                    for &off_b in &offsets {
                        let set_b = brute_force_2d(off_b, eb, sb);
                        let got = BlockSparseDesc::new(
                            ScalarKind::F64,
                            vec![2, 2],
                            vec![ea[0], eb[0], ea[1], eb[1]],
                            vec![0, 0, 1, 1],
                            vec![0, off_b],
                            Some(vec![sa[0], sa[1], sb[0], sb[1]]),
                        );
                        match (set_a.as_deref(), set_b.as_deref()) {
                            (None, _) => assert_eq!(
                                got.unwrap_err(),
                                BlockSparseError::SelfOverlap { block: 0 },
                                "ea={ea:?} sa={sa:?} eb={eb:?} sb={sb:?} off_b={off_b}"
                            ),
                            (Some(_), None) => assert_eq!(
                                got.unwrap_err(),
                                BlockSparseError::SelfOverlap { block: 1 },
                                "ea={ea:?} sa={sa:?} eb={eb:?} sb={sb:?} off_b={off_b}"
                            ),
                            (Some(a), Some(b)) => {
                                let overlaps = a.iter().any(|x| b.binary_search(x).is_ok());
                                if overlaps {
                                    assert_eq!(
                                        got.unwrap_err(),
                                        BlockSparseError::Overlap { block: 0, other: 1 },
                                        "ea={ea:?} sa={sa:?} eb={eb:?} sb={sb:?} off_b={off_b}"
                                    );
                                } else {
                                    assert!(
                                        got.is_ok(),
                                        "false overlap for ea={ea:?} sa={sa:?} eb={eb:?} sb={sb:?} off_b={off_b}: {:?}",
                                        got.unwrap_err()
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn large_non_hierarchical_3d_injective_block_avoids_footprint_allocation() {
    // Regression: one F32 block with extents [1 << 58, 2, 2] and strides [4, 5, 6]
    // is injective (the four inner offsets {0, 5, 6, 11} have distinct residues
    // mod 4) and its byte end fits isize, so validation must succeed without
    // allocating a footprint-sized offset table.
    let huge = 1usize << 58;
    let desc = BlockSparseDesc::new(
        ScalarKind::F32,
        vec![1, 1, 1],
        vec![huge, 2, 2],
        vec![0, 0, 0],
        vec![0],
        Some(vec![4, 5, 6]),
    )
    .unwrap();
    assert_eq!(desc.block_span(0), (1usize << 60) + 8);

    // Same huge extent with an actual 3-way collision (4 + 5 == 9) is still
    // rejected as SelfOverlap without allocating.
    let err = BlockSparseDesc::new(
        ScalarKind::F32,
        vec![1, 1, 1],
        vec![huge, 2, 2],
        vec![0, 0, 0],
        vec![0],
        Some(vec![4, 5, 9]),
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::SelfOverlap { block: 0 });

    // Two large extents [1 << 28, 1 << 28, 2]: injective when s2 = (4 << 56) + 2,
    // self-overlapping when s2 = (4 << 56) + 3.
    let mid = 1usize << 28;
    assert!(BlockSparseDesc::new(
        ScalarKind::F32,
        vec![1, 1, 1],
        vec![mid, mid, 2],
        vec![0, 0, 0],
        vec![0],
        Some(vec![4, (4 << 28) + 1, (4 << 56) + 2]),
    )
    .is_ok());
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F32,
            vec![1, 1, 1],
            vec![mid, mid, 2],
            vec![0, 0, 0],
            vec![0],
            Some(vec![4, (4 << 28) + 1, (4 << 56) + 3]),
        )
        .unwrap_err(),
        BlockSparseError::SelfOverlap { block: 0 }
    );

    // Two huge extents with near-equal strides [1 << 30, (1 << 30) + 1] that
    // would ping-pong single-unit clamping: must terminate immediately and give
    // the exact injective vs self-overlap boundary at extent 1 << 29 vs (1 << 29) + 1.
    let half_gig = 1usize << 29;
    let gig = 1usize << 30;
    assert!(BlockSparseDesc::new(
        ScalarKind::F32,
        vec![1, 1, 1],
        vec![half_gig, half_gig, 2],
        vec![0, 0, 0],
        vec![0],
        Some(vec![gig, gig + 1, half_gig + 1]),
    )
    .is_ok());
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F32,
            vec![1, 1, 1],
            vec![half_gig + 1, half_gig, 2],
            vec![0, 0, 0],
            vec![0],
            Some(vec![gig, gig + 1, half_gig + 1]),
        )
        .unwrap_err(),
        BlockSparseError::SelfOverlap { block: 0 }
    );

    // Pairwise overlap against the huge non-hierarchical block must also avoid
    // materializing its elements: offset 3 lies in a gap (disjoint), while
    // offset 11 (= 0*4 + 1*5 + 1*6) collides.
    assert!(BlockSparseDesc::new(
        ScalarKind::F32,
        vec![2, 2, 2],
        vec![huge, 1, 2, 1, 2, 1],
        vec![0, 0, 0, 1, 1, 1],
        vec![0, 3],
        Some(vec![4, 5, 6, 1, 1, 1]),
    )
    .is_ok());
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F32,
            vec![2, 2, 2],
            vec![huge, 1, 2, 1, 2, 1],
            vec![0, 0, 0, 1, 1, 1],
            vec![0, 11],
            Some(vec![4, 5, 6, 1, 1, 1]),
        )
        .unwrap_err(),
        BlockSparseError::Overlap { block: 0, other: 1 }
    );

    // Two huge non-hierarchical blocks with strides [8, 9, 10] touch residues
    // {0, 1, 2, 3} mod 8 at offset 0 and {4, 5, 6, 7} mod 8 at offset 4 (disjoint),
    // but collide at offset 1.
    let half_huge = 1usize << 57;
    assert!(BlockSparseDesc::new(
        ScalarKind::F32,
        vec![2, 1, 1],
        vec![half_huge, half_huge, 2, 2],
        vec![0, 0, 0, 1, 0, 0],
        vec![0, 4],
        Some(vec![8, 9, 10, 8, 9, 10]),
    )
    .is_ok());
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F32,
            vec![2, 1, 1],
            vec![half_huge, half_huge, 2, 2],
            vec![0, 0, 0, 1, 0, 0],
            vec![0, 1],
            Some(vec![8, 9, 10, 8, 9, 10]),
        )
        .unwrap_err(),
        BlockSparseError::Overlap { block: 0, other: 1 }
    );
}

/// Brute-force reference set of touched elements for a 3D block, returning
/// `None` if the block aliases itself.
fn brute_force_3d(offset: usize, ext: [usize; 3], stride: [usize; 3]) -> Option<Vec<usize>> {
    let mut elems = Vec::with_capacity(ext[0] * ext[1] * ext[2]);
    for i0 in 0..ext[0] {
        for i1 in 0..ext[1] {
            for i2 in 0..ext[2] {
                elems.push(offset + i0 * stride[0] + i1 * stride[1] + i2 * stride[2]);
            }
        }
    }
    elems.sort_unstable();
    let len = elems.len();
    elems.dedup();
    (elems.len() == len).then_some(elems)
}

#[test]
fn exact_3d_injectivity_and_overlap_matches_brute_force_oracle() {
    let shapes = [[2, 2, 2], [3, 2, 2], [2, 3, 2]];
    let strides = [
        [2, 3, 4],
        [2, 3, 5],
        [3, 4, 5],
        [4, 5, 6],
        [2, 5, 7],
        [3, 5, 8],
    ];
    let offsets = [0usize, 1, 2, 3, 7];

    for &ea in &shapes {
        for &sa in &strides {
            let set_a = brute_force_3d(0, ea, sa);
            for &eb in &shapes {
                for &sb in &strides {
                    for &off_b in &offsets {
                        let set_b = brute_force_3d(off_b, eb, sb);
                        let got = BlockSparseDesc::new(
                            ScalarKind::F64,
                            vec![2, 2, 2],
                            vec![ea[0], eb[0], ea[1], eb[1], ea[2], eb[2]],
                            vec![0, 0, 0, 1, 1, 1],
                            vec![0, off_b],
                            Some(vec![sa[0], sa[1], sa[2], sb[0], sb[1], sb[2]]),
                        );
                        match (set_a.as_deref(), set_b.as_deref()) {
                            (None, _) => assert_eq!(
                                got.unwrap_err(),
                                BlockSparseError::SelfOverlap { block: 0 },
                                "ea={ea:?} sa={sa:?} eb={eb:?} sb={sb:?} off_b={off_b}"
                            ),
                            (Some(_), None) => assert_eq!(
                                got.unwrap_err(),
                                BlockSparseError::SelfOverlap { block: 1 },
                                "ea={ea:?} sa={sa:?} eb={eb:?} sb={sb:?} off_b={off_b}"
                            ),
                            (Some(a), Some(b)) => {
                                let overlaps = a.iter().any(|x| b.binary_search(x).is_ok());
                                if overlaps {
                                    assert_eq!(
                                        got.unwrap_err(),
                                        BlockSparseError::Overlap { block: 0, other: 1 },
                                        "ea={ea:?} sa={sa:?} eb={eb:?} sb={sb:?} off_b={off_b}"
                                    );
                                } else {
                                    assert!(
                                        got.is_ok(),
                                        "false overlap for ea={ea:?} sa={sa:?} eb={eb:?} sb={sb:?} off_b={off_b}: {:?}",
                                        got.unwrap_err()
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
