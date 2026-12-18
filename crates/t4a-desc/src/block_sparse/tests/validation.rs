//! Table lengths, coordinate ranges, duplicates, overflow, bounds and
//! lowest-block-index error reporting.

use super::*;

#[test]
fn accepts_valid_packed_and_preserves_caller_block_order() {
    // 3-mode tensor with sections [2, 3], [4, 1], [2, 5].
    // Blocks listed in non-lexicographic order: (1, 0, 1) then (0, 1, 0).
    let desc = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2, 2, 2],
        vec![2, 3, 4, 1, 2, 5],
        vec![1, 0, 1, 0, 1, 0],
        vec![10, 0],
        None,
    )
    .unwrap();

    assert_eq!(desc.scalar(), ScalarKind::F64);
    assert_eq!(desc.num_modes(), 3);
    assert_eq!(desc.num_blocks(), 2);
    assert_eq!(desc.sections_per_mode(), &[2, 2, 2]);
    assert_eq!(desc.section_extents(), &[2, 3, 4, 1, 2, 5]);
    assert_eq!(desc.mode_section_extents(0), &[2, 3]);
    assert_eq!(desc.mode_section_extents(1), &[4, 1]);
    assert_eq!(desc.mode_section_extents(2), &[2, 5]);
    assert_eq!(desc.non_zero_coordinates(), &[1, 0, 1, 0, 1, 0]);
    assert_eq!(desc.block_offsets(), &[10, 0]);
    assert_eq!(desc.all_block_strides(), None);

    // Block 0: coords [1, 0, 1], extents [3, 4, 5], span 60, offset 10 -> end 70.
    assert_eq!(desc.block_coords(0), &[1, 0, 1]);
    assert_eq!(desc.block_offset(0), 10);
    assert_eq!(desc.block_strides(0), None);
    assert_eq!(desc.block_extent(0, 0), 3);
    assert_eq!(desc.block_extent(0, 1), 4);
    assert_eq!(desc.block_extent(0, 2), 5);
    assert_eq!(desc.block_extents(0).collect::<Vec<_>>(), vec![3, 4, 5]);
    assert_eq!(desc.block_span(0), 60);
    assert!(!desc.block_is_empty(0));

    // Block 1: coords [0, 1, 0], extents [2, 1, 2], span 4, offset 0 -> end 4.
    assert_eq!(desc.block_coords(1), &[0, 1, 0]);
    assert_eq!(desc.block_extents(1).collect::<Vec<_>>(), vec![2, 1, 2]);
    assert_eq!(desc.block_span(1), 4);

    assert_eq!(desc.required_len(), 70);
    assert!(desc.check_len(70).is_ok());
}

#[test]
fn empty_block_list_is_valid() {
    let desc = BlockSparseDesc::new(
        ScalarKind::C32,
        vec![2, 3],
        vec![4, 5, 1, 2, 3],
        vec![],
        vec![],
        None,
    )
    .unwrap();
    assert_eq!(desc.num_modes(), 2);
    assert_eq!(desc.num_blocks(), 0);
    assert_eq!(desc.required_len(), 0);
    assert!(desc.check_len(0).is_ok());

    // Explicit empty strides vector is also accepted.
    let desc = BlockSparseDesc::new(
        ScalarKind::F32,
        vec![0, 2],
        vec![3, 4],
        vec![],
        vec![],
        Some(vec![]),
    )
    .unwrap();
    assert_eq!(desc.num_blocks(), 0);
    assert_eq!(desc.all_block_strides(), Some(&[][..]));
}

#[test]
fn rank_zero_tensor_handles_zero_one_and_duplicate_blocks() {
    let empty =
        BlockSparseDesc::new(ScalarKind::F64, vec![], vec![], vec![], vec![], None).unwrap();
    assert_eq!(empty.num_modes(), 0);
    assert_eq!(empty.num_blocks(), 0);
    assert_eq!(empty.required_len(), 0);

    let one = BlockSparseDesc::new(ScalarKind::F64, vec![], vec![], vec![], vec![5], None).unwrap();
    assert_eq!(one.num_modes(), 0);
    assert_eq!(one.num_blocks(), 1);
    assert_eq!(one.block_coords(0), &[]);
    assert_eq!(one.block_span(0), 1);
    assert!(!one.block_is_empty(0));
    assert_eq!(one.required_len(), 6);
    assert!(one.check_len(6).is_ok());
    assert_eq!(
        one.check_len(5),
        Err(BlockSparseError::Bounds {
            block: 0,
            end: 6,
            available: 5,
        })
    );

    let dup = BlockSparseDesc::new(ScalarKind::F64, vec![], vec![], vec![], vec![0, 1], None)
        .unwrap_err();
    assert_eq!(dup, BlockSparseError::DuplicateBlock { block: 0, other: 1 });
}

#[test]
fn rejects_mismatched_table_lengths() {
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F64,
            vec![2, 1],
            vec![1, 2],
            vec![],
            vec![],
            None
        )
        .unwrap_err(),
        BlockSparseError::SectionExtentsLen {
            expected: 3,
            actual: 2,
        }
    );
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F64,
            vec![2, 2],
            vec![1, 1, 1, 1],
            vec![0, 0, 1],
            vec![0, 1],
            None,
        )
        .unwrap_err(),
        BlockSparseError::CoordinatesLen {
            expected: 4,
            actual: 3,
        }
    );
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F64,
            vec![2, 2],
            vec![1, 1, 1, 1],
            vec![0, 0, 1, 1],
            vec![0, 1],
            Some(vec![1, 1, 1]),
        )
        .unwrap_err(),
        BlockSparseError::StridesLen {
            expected: 4,
            actual: 3,
        }
    );
}

#[test]
fn rejects_out_of_range_coordinates_and_reports_lowest_block() {
    // Both block 1 and block 2 are out of range; block 1 is reported.
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2, 3],
        vec![2, 2, 2, 2, 2],
        vec![0, 2, 1, 3, 2, 0],
        vec![0, 4, 8],
        None,
    )
    .unwrap_err();
    assert_eq!(
        err,
        BlockSparseError::CoordOutOfRange {
            block: 1,
            mode: 1,
            coord: 3,
            sections: 3,
        }
    );

    // Zero sections on mode 0 rejects any coordinate on that mode.
    let err =
        BlockSparseDesc::new(ScalarKind::F64, vec![0], vec![], vec![0], vec![0], None).unwrap_err();
    assert_eq!(
        err,
        BlockSparseError::CoordOutOfRange {
            block: 0,
            mode: 0,
            coord: 0,
            sections: 0,
        }
    );
}

#[test]
fn rejects_duplicate_blocks_and_reports_lowest_block_index() {
    // Blocks 3 and 4 duplicate (0, 0) (lexicographically smaller);
    // blocks 0 and 2 duplicate (1, 1) (lower block index). Must report (0, 2).
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2, 2],
        vec![1, 1, 1, 1],
        vec![
            1, 1, // block 0
            0, 1, // block 1
            1, 1, // block 2 (duplicates 0)
            0, 0, // block 3
            0, 0, // block 4 (duplicates 3)
        ],
        vec![0, 1, 2, 3, 4],
        None,
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::DuplicateBlock { block: 0, other: 2 });

    // Three identical blocks at indices 1, 3, 4 -> reports (1, 3).
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2],
        vec![1, 1],
        vec![0, 1, 0, 1, 1],
        vec![0, 1, 2, 3, 4],
        None,
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::DuplicateBlock { block: 0, other: 2 });

    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![3],
        vec![1, 1, 1],
        vec![0, 2, 1, 2, 2],
        vec![0, 1, 2, 3, 4],
        None,
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::DuplicateBlock { block: 1, other: 3 });
}

#[test]
fn overflow_and_isize_limits_per_scalar_kind() {
    // Sum of sections_per_mode overflows usize.
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F64,
            vec![usize::MAX, 1],
            vec![],
            vec![],
            vec![],
            None,
        )
        .unwrap_err(),
        BlockSparseError::Overflow {
            block: None,
            what: "total sections",
        }
    );

    // Section extent > isize::MAX.
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F32,
            vec![1],
            vec![BIG + 1],
            vec![],
            vec![],
            None
        )
        .unwrap_err(),
        BlockSparseError::Overflow {
            block: None,
            what: "section extent",
        }
    );

    // Explicit stride > isize::MAX (checked even for empty blocks).
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F32,
            vec![1],
            vec![0],
            vec![0],
            vec![0],
            Some(vec![BIG + 1]),
        )
        .unwrap_err(),
        BlockSparseError::Overflow {
            block: Some(0),
            what: "stride",
        }
    );

    // Packed span product overflows usize: (2^22)^3 = 2^66.
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F32,
            vec![1, 1, 1],
            vec![1 << 22, 1 << 22, 1 << 22],
            vec![0, 0, 0],
            vec![0],
            None,
        )
        .unwrap_err(),
        BlockSparseError::Overflow {
            block: Some(0),
            what: "block span",
        }
    );

    // Strided span overflows usize: (3 - 1) * isize::MAX + 1 + 1.
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F32,
            vec![1, 1],
            vec![2, 3],
            vec![0, 0],
            vec![0],
            Some(vec![1, BIG]),
        )
        .unwrap_err(),
        BlockSparseError::Overflow {
            block: Some(0),
            what: "block span",
        }
    );

    // offset + span overflows usize.
    assert_eq!(
        BlockSparseDesc::new(
            ScalarKind::F32,
            vec![1],
            vec![1],
            vec![0],
            vec![usize::MAX],
            None,
        )
        .unwrap_err(),
        BlockSparseError::Overflow {
            block: Some(0),
            what: "block end",
        }
    );

    // Byte end depends on ScalarKind:
    // end = 2^60 elements -> 2^62 bytes for F32 (fits isize), 2^63 bytes for F64/C32 (overflows).
    let make = |scalar| {
        BlockSparseDesc::new(
            scalar,
            vec![1],
            vec![1],
            vec![0],
            vec![(1usize << 60) - 1],
            None,
        )
    };
    assert!(make(ScalarKind::F32).is_ok());
    for scalar in [ScalarKind::F64, ScalarKind::C32, ScalarKind::C64] {
        assert_eq!(
            make(scalar).unwrap_err(),
            BlockSparseError::Overflow {
                block: Some(0),
                what: "block byte end",
            }
        );
    }

    // C64 has 16 bytes/elem: end = 2^59 overflows C64 (2^63 bytes) but fits F64 (2^62 bytes).
    let make59 = |scalar| {
        BlockSparseDesc::new(
            scalar,
            vec![1],
            vec![1],
            vec![0],
            vec![(1usize << 59) - 1],
            None,
        )
    };
    assert!(make59(ScalarKind::F64).is_ok());
    assert_eq!(
        make59(ScalarKind::C64).unwrap_err(),
        BlockSparseError::Overflow {
            block: Some(0),
            what: "block byte end",
        }
    );
}

#[test]
fn per_block_errors_report_lowest_failing_block_across_kinds() {
    // Block 1 has CoordOutOfRange, block 2 has Overflow -> reports block 1.
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2],
        vec![1, 1],
        vec![0, 5, 1],
        vec![0, 1, usize::MAX],
        None,
    )
    .unwrap_err();
    assert!(
        matches!(err, BlockSparseError::CoordOutOfRange { block: 1, .. }),
        "{err}"
    );

    // Swap: block 1 has Overflow, block 2 has CoordOutOfRange -> reports block 1.
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2],
        vec![1, 1],
        vec![0, 1, 5],
        vec![0, usize::MAX, 1],
        None,
    )
    .unwrap_err();
    assert!(
        matches!(err, BlockSparseError::Overflow { block: Some(1), .. }),
        "{err}"
    );
}

#[test]
fn mixed_phase_errors_report_lowest_block_index_across_all_kinds() {
    // 1. Out-of-range coordinate at block 2 must not win over overlap at blocks (0, 1).
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2],
        vec![2, 2],
        vec![0, 1, 5],
        vec![0, 1, 10],
        None,
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::Overlap { block: 0, other: 1 });

    // 2. Overflow at block 2 must not win over overlap at blocks (0, 1):
    // three one-element blocks at offsets [0, 0, usize::MAX].
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![3],
        vec![1, 1, 1],
        vec![0, 1, 2],
        vec![0, 0, usize::MAX],
        None,
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::Overlap { block: 0, other: 1 });

    // 3. Duplicate at blocks (1, 2) must not mask overlap at blocks (0, 1).
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2],
        vec![1, 1],
        vec![0, 1, 1],
        vec![0, 0, 1],
        None,
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::Overlap { block: 0, other: 1 });

    // 4. Duplicate at blocks (1, 2) must not win over a lower-index range error at block 0.
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2],
        vec![1, 1],
        vec![5, 0, 0],
        vec![0, 1, 2],
        None,
    )
    .unwrap_err();
    assert_eq!(
        err,
        BlockSparseError::CoordOutOfRange {
            block: 0,
            mode: 0,
            coord: 5,
            sections: 2,
        }
    );

    // 5. Out-of-range at block 1 must not mask duplicate at blocks (0, 2).
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2],
        vec![1, 1],
        vec![0, 5, 0],
        vec![0, 1, 2],
        None,
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::DuplicateBlock { block: 0, other: 2 });

    // 6. Out-of-range at block 1 must not mask overlap at blocks (0, 2).
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2],
        vec![2, 2],
        vec![0, 5, 1],
        vec![0, 10, 1],
        None,
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::Overlap { block: 0, other: 2 });

    // 7. SelfOverlap at block 2 must not mask overlap at blocks (0, 1).
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![3, 1],
        vec![2, 2, 2, 2],
        vec![0, 0, 1, 0, 2, 0],
        vec![0, 1, 10],
        Some(vec![1, 2, 1, 2, 0, 1]),
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::Overlap { block: 0, other: 1 });

    // 8. Overflow at block 0 wins over higher-index overlap/duplicate at blocks (1, 2).
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2],
        vec![1, 1],
        vec![0, 1, 1],
        vec![usize::MAX, 0, 0],
        None,
    )
    .unwrap_err();
    assert_eq!(
        err,
        BlockSparseError::Overflow {
            block: Some(0),
            what: "block end",
        }
    );

    // 9. Tie at the same lowest block index breaks in check order:
    // per-block (CoordOutOfRange / Overflow / SelfOverlap) > DuplicateBlock > Overlap.
    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2],
        vec![1, 1],
        vec![0, 0],
        vec![0, 0],
        None,
    )
    .unwrap_err();
    assert_eq!(err, BlockSparseError::DuplicateBlock { block: 0, other: 1 });

    let err = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2],
        vec![1, 1],
        vec![5, 5],
        vec![0, 0],
        None,
    )
    .unwrap_err();
    assert_eq!(
        err,
        BlockSparseError::CoordOutOfRange {
            block: 0,
            mode: 0,
            coord: 5,
            sections: 2,
        }
    );
}

#[test]
fn check_len_names_lowest_block_past_end_not_longest() {
    // Ends: block 0 at 8, block 1 at 4, block 2 at 12.
    let desc = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![3],
        vec![4, 4, 4],
        vec![0, 1, 2],
        vec![4, 0, 8],
        None,
    )
    .unwrap();
    assert_eq!(desc.required_len(), 12);
    assert!(desc.check_len(12).is_ok());
    assert!(desc.check_len(20).is_ok());
    assert_eq!(
        desc.check_len(6),
        Err(BlockSparseError::Bounds {
            block: 0,
            end: 8,
            available: 6,
        })
    );
    assert_eq!(
        desc.check_len(11),
        Err(BlockSparseError::Bounds {
            block: 2,
            end: 12,
            available: 11,
        })
    );
}

#[test]
fn empty_block_offset_counts_toward_required_len_and_bounds() {
    // Block 0 is empty (0×3) at offset 10; block 1 is 2×3 at offset 0 (end 6).
    let desc = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2, 1],
        vec![0, 2, 3],
        vec![0, 0, 1, 0],
        vec![10, 0],
        None,
    )
    .unwrap();
    assert!(desc.block_is_empty(0));
    assert_eq!(desc.block_span(0), 0);
    assert_eq!(desc.required_len(), 10);
    assert!(desc.check_len(10).is_ok());
    assert_eq!(
        desc.check_len(9),
        Err(BlockSparseError::Bounds {
            block: 0,
            end: 10,
            available: 9,
        })
    );
}

#[test]
fn errors_display_and_descriptor_is_owned_shareable_and_debug_summarised() {
    let err = BlockSparseError::Bounds {
        block: 3,
        end: 12,
        available: 8,
    };
    assert_eq!(
        err.to_string(),
        "block 3: footprint ends at 12, buffer has 8 elements"
    );
    let dup = BlockSparseError::DuplicateBlock { block: 1, other: 4 };
    assert_eq!(dup.to_string(), "blocks 1 and 4 have identical coordinates");
    let ov = BlockSparseError::Overlap { block: 0, other: 2 };
    assert_eq!(ov.to_string(), "blocks 0 and 2 touch a common element");

    fn assert_owned<T: Clone + Send + Sync + 'static>() {}
    assert_owned::<BlockSparseDesc>();
    assert_owned::<BlockSparseError>();

    let n = 100usize;
    let desc = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![n],
        vec![1; n],
        (0..n).collect(),
        (0..n).collect(),
        None,
    )
    .unwrap();
    let text = format!("{desc:?}");
    assert!(text.contains("num_blocks: 100"), "{text}");
    assert!(text.contains("first_offsets: [0, 1, 2, 3]"), "{text}");
}
