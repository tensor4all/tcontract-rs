//! The one error type of the block-sparse tensor descriptor.

use core::fmt;

/// Why a block-sparse tensor descriptor or buffer length was rejected.
///
/// Every `block` field is an index into the caller's original block list. When
/// several blocks fail, the error names the **lowest** offending block index,
/// so the report does not depend on any internal sort order.
///
/// The enum is `#[non_exhaustive]`: a later descriptor rule may add a variant.
///
/// # Examples
///
/// ```
/// use t4a_desc::block_sparse::{BlockSparseDesc, BlockSparseError};
/// use t4a_desc::ScalarKind;
///
/// let err = BlockSparseDesc::new(
///     ScalarKind::F64,
///     vec![2, 2],
///     vec![2, 3, 2, 3],
///     vec![0, 2],
///     vec![0],
///     None,
/// )
/// .unwrap_err();
/// assert_eq!(
///     err,
///     BlockSparseError::CoordOutOfRange {
///         block: 0,
///         mode: 1,
///         coord: 2,
///         sections: 2,
///     }
/// );
/// ```
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockSparseError {
    /// `section_extents.len()` does not match the sum of `sections_per_mode`.
    SectionExtentsLen {
        /// Sum of `sections_per_mode`.
        expected: usize,
        /// Given `section_extents.len()`.
        actual: usize,
    },
    /// `non_zero_coordinates.len()` does not equal `num_blocks * num_modes`.
    CoordinatesLen {
        /// Expected length (`num_blocks * num_modes`).
        expected: usize,
        /// Given `non_zero_coordinates.len()`.
        actual: usize,
    },
    /// `block_strides.len()` does not equal `num_blocks * num_modes`.
    StridesLen {
        /// Expected length (`num_blocks * num_modes`).
        expected: usize,
        /// Given `block_strides.len()`.
        actual: usize,
    },
    /// A block's section coordinate is outside `0..sections_per_mode[mode]`.
    CoordOutOfRange {
        /// Lowest offending block index.
        block: usize,
        /// Mode index whose coordinate is out of range.
        mode: usize,
        /// Given section coordinate.
        coord: usize,
        /// Number of sections along `mode`.
        sections: usize,
    },
    /// Two blocks carry the same section coordinates.
    DuplicateBlock {
        /// Lowest block index that duplicates another block.
        block: usize,
        /// Lowest other block index with the same coordinates (`block < other`).
        other: usize,
    },
    /// Checked arithmetic overflowed, or a value or byte end does not fit in
    /// `isize`.
    Overflow {
        /// Lowest offending block index, or `None` for a tensor-wide quantity
        /// (such as the total section count or a section extent).
        block: Option<usize>,
        /// The quantity that overflowed (e.g. `"total sections"`,
        /// `"section extent"`, `"stride"`, `"block span"`, `"block end"`,
        /// `"block byte end"`).
        what: &'static str,
    },
    /// A non-empty block's strides map two distinct logical elements to the
    /// same buffer offset.
    SelfOverlap {
        /// Lowest offending block index.
        block: usize,
    },
    /// Two distinct non-empty blocks touch a common buffer element.
    ///
    /// Disjointness is checked on the sets of touched buffer elements, not on
    /// bounding intervals, so interleaved windows of a shared sector buffer are
    /// accepted.
    Overlap {
        /// Lowest block index whose touched elements intersect another block.
        block: usize,
        /// Lowest other block index it overlaps (`block < other`).
        other: usize,
    },
    /// A buffer is shorter than a block's footprint in it.
    Bounds {
        /// Lowest block index whose footprint ends past `available`.
        block: usize,
        /// Exclusive end of the block's footprint, in elements.
        end: usize,
        /// The buffer's length, in elements.
        available: usize,
    },
}

impl fmt::Display for BlockSparseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SectionExtentsLen { expected, actual } => write!(
                f,
                "block-sparse descriptor: expected {expected} section extents, got {actual}"
            ),
            Self::CoordinatesLen { expected, actual } => write!(
                f,
                "block-sparse descriptor: expected {expected} block coordinates, got {actual}"
            ),
            Self::StridesLen { expected, actual } => write!(
                f,
                "block-sparse descriptor: expected {expected} block strides, got {actual}"
            ),
            Self::CoordOutOfRange {
                block,
                mode,
                coord,
                sections,
            } => write!(
                f,
                "block {block}: mode {mode} coordinate {coord} is out of range for {sections} sections"
            ),
            Self::DuplicateBlock { block, other } => {
                write!(f, "blocks {block} and {other} have identical coordinates")
            }
            Self::Overflow {
                block: Some(block),
                what,
            } => write!(f, "block {block}: {what} overflows"),
            Self::Overflow { block: None, what } => {
                write!(f, "block-sparse descriptor: {what} overflows")
            }
            Self::SelfOverlap { block } => {
                write!(f, "block {block}: strides alias distinct elements")
            }
            Self::Overlap { block, other } => {
                write!(f, "blocks {block} and {other} touch a common element")
            }
            Self::Bounds {
                block,
                end,
                available,
            } => write!(
                f,
                "block {block}: footprint ends at {end}, buffer has {available} elements"
            ),
        }
    }
}

impl std::error::Error for BlockSparseError {}
