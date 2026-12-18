//! The validated block-sparse tensor descriptor and touched-element checks.

use core::fmt;

use super::overlap::{lowest_overlap, BlockGeom};
use super::BlockSparseError;
use crate::ScalarKind;

/// A validated, immutable block-sparse tensor descriptor in cuTENSOR's model.
///
/// [`BlockSparseDesc::new`] validates the section table, coordinates,
/// duplicate-free block set, checked offset/stride arithmetic, byte spans
/// within `isize`, intra-block injectivity, and pairwise disjointness of
/// touched buffer elements before any consumer reads or writes.
///
/// Disjointness is checked on **sets of touched elements**, not on bounding
/// intervals, so interleaved strided windows of a shared sector buffer are
/// accepted. Every error names the lowest offending block index in the
/// caller's original block order.
///
/// The descriptor is owned, `Clone + Send + Sync`, and has no lifetime
/// parameter. It holds no buffer, pointer, device, executor, plan or scalar
/// value.
///
/// # Examples
///
/// ```
/// use t4a_desc::block_sparse::BlockSparseDesc;
/// use t4a_desc::ScalarKind;
///
/// // Two 2×2 blocks stored as interleaved row windows of a 4×2 sector (ld = 4).
/// let desc = BlockSparseDesc::new(
///     ScalarKind::F64,
///     vec![2, 1],
///     vec![2, 2, 2],
///     vec![0, 0, 1, 0],
///     vec![0, 2],
///     Some(vec![1, 4, 1, 4]),
/// )?;
/// assert_eq!(desc.num_modes(), 2);
/// assert_eq!(desc.num_blocks(), 2);
/// assert_eq!(desc.required_len(), 8);
/// desc.check_len(8)?;
/// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
/// ```
#[derive(Clone)]
pub struct BlockSparseDesc {
    scalar: ScalarKind,
    sections_per_mode: Vec<usize>,
    /// Prefix sums of `sections_per_mode` (length `num_modes + 1`).
    mode_section_offsets: Vec<usize>,
    section_extents: Vec<usize>,
    /// Flattened `num_blocks × num_modes` section coordinates in caller order.
    non_zero_coordinates: Vec<usize>,
    /// Per-block element offsets into one base buffer.
    block_offsets: Vec<usize>,
    /// Optional flattened `num_blocks × num_modes` element strides.
    block_strides: Option<Vec<usize>>,
    /// Per-block bounding span in elements (0 for empty blocks).
    block_spans: Vec<usize>,
    /// Maximum `offset + span` over all blocks, in elements.
    required_len: usize,
}

impl BlockSparseDesc {
    /// Validate a block-sparse tensor layout and build an immutable descriptor.
    ///
    /// - `sections_per_mode`: number of sections along each mode (`len` is
    ///   `num_modes`).
    /// - `section_extents`: flattened section extents for all modes in
    ///   sequence, length `sections_per_mode.iter().sum()`. Zero-extent
    ///   sections are allowed.
    /// - `non_zero_coordinates`: flattened `num_blocks × num_modes` section
    ///   indices, where block `b`'s coordinates occupy
    ///   `b * num_modes .. (b + 1) * num_modes`. Blocks may be listed in any
    ///   order; that order is preserved as the block index. An empty block list
    ///   (`block_offsets.is_empty()`) is valid.
    /// - `block_offsets`: per-block element offset into one base buffer.
    /// - `block_strides`: optional flattened `num_blocks × num_modes` element
    ///   strides. When `None`, each block is packed column-major.
    ///
    /// Empty blocks (those with at least one zero-extent mode) touch no
    /// elements and never overlap other blocks, but their offset still counts
    /// toward [`required_len`](Self::required_len) so consumers can slice from
    /// every block offset.
    ///
    /// # Errors
    ///
    /// Table-level checks run first:
    /// [`BlockSparseError::SectionExtentsLen`],
    /// [`BlockSparseError::CoordinatesLen`],
    /// [`BlockSparseError::StridesLen`], and tensor-wide
    /// [`BlockSparseError::Overflow`].
    ///
    /// Next, block-specific checks run across all blocks: per-block
    /// [`BlockSparseError::CoordOutOfRange`], [`BlockSparseError::Overflow`]
    /// (strides, span, end, byte end), and [`BlockSparseError::SelfOverlap`],
    /// as well as cross-block [`BlockSparseError::DuplicateBlock`] and
    /// [`BlockSparseError::Overlap`]. When multiple blocks fail, the error
    /// with the lowest offending `block` index across all of these kinds is
    /// returned (breaking ties on the same `block` index in the order:
    /// per-block checks, `DuplicateBlock`, `Overlap`, and choosing the lowest
    /// `other` index for pairwise errors).
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::{BlockSparseDesc, BlockSparseError};
    /// use t4a_desc::ScalarKind;
    ///
    /// let err = BlockSparseDesc::new(
    ///     ScalarKind::F32,
    ///     vec![2, 2],
    ///     vec![2, 2, 2, 2],
    ///     vec![1, 0, 1, 0],
    ///     vec![0, 4],
    ///     None,
    /// )
    /// .unwrap_err();
    /// assert_eq!(err, BlockSparseError::DuplicateBlock { block: 0, other: 1 });
    /// ```
    pub fn new(
        scalar: ScalarKind,
        sections_per_mode: Vec<usize>,
        section_extents: Vec<usize>,
        non_zero_coordinates: Vec<usize>,
        block_offsets: Vec<usize>,
        block_strides: Option<Vec<usize>>,
    ) -> Result<Self, BlockSparseError> {
        let num_modes = sections_per_mode.len();
        let num_blocks = block_offsets.len();

        let mut mode_section_offsets = Vec::with_capacity(num_modes + 1);
        mode_section_offsets.push(0);
        let mut total_sections = 0usize;
        for &count in &sections_per_mode {
            total_sections =
                total_sections
                    .checked_add(count)
                    .ok_or(BlockSparseError::Overflow {
                        block: None,
                        what: "total sections",
                    })?;
            mode_section_offsets.push(total_sections);
        }

        if section_extents.len() != total_sections {
            return Err(BlockSparseError::SectionExtentsLen {
                expected: total_sections,
                actual: section_extents.len(),
            });
        }

        for &extent in &section_extents {
            if isize::try_from(extent).is_err() {
                return Err(BlockSparseError::Overflow {
                    block: None,
                    what: "section extent",
                });
            }
        }

        let expected_coords =
            num_blocks
                .checked_mul(num_modes)
                .ok_or(BlockSparseError::Overflow {
                    block: None,
                    what: "coordinate table length",
                })?;

        if non_zero_coordinates.len() != expected_coords {
            return Err(BlockSparseError::CoordinatesLen {
                expected: expected_coords,
                actual: non_zero_coordinates.len(),
            });
        }

        if let Some(ref strides) = block_strides {
            if strides.len() != expected_coords {
                return Err(BlockSparseError::StridesLen {
                    expected: expected_coords,
                    actual: strides.len(),
                });
            }
        }

        let mut block_spans = Vec::with_capacity(num_blocks);
        let mut required_len = 0usize;
        let mut non_empty: Vec<BlockGeom> = Vec::with_capacity(num_blocks);

        // Reuse scratch buffers across per-block validation to avoid per-block
        // heap churn when inspecting extents and strides.
        let mut extents_buf = Vec::with_capacity(num_modes);

        // Track the candidate error with the lowest offending block index
        // across all block-specific validation phases (per-block, duplicate,
        // and overlap).
        let mut best_err: Option<(usize, BlockSparseError)> = None;

        for block in 0..num_blocks {
            let base = block * num_modes;
            let coords = &non_zero_coordinates[base..base + num_modes];
            let strides = block_strides
                .as_deref()
                .map(|all| &all[base..base + num_modes]);
            match validate_block(
                block,
                coords,
                &sections_per_mode,
                &mode_section_offsets,
                &section_extents,
                block_offsets[block],
                strides,
                scalar,
                &mut extents_buf,
            ) {
                Ok((span, geom)) => {
                    // INVARIANT: `check_end_bytes` verified `offset + span`
                    // does not overflow and fits in `isize` bytes.
                    let end = block_offsets[block] + span;
                    required_len = required_len.max(end);
                    block_spans.push(span);
                    if let Some(g) = geom {
                        non_empty.push(g);
                    }
                }
                Err(err) => {
                    if best_err.is_none() {
                        if block == 0 {
                            // Block 0 already failed a per-block check; no
                            // duplicate or overlap error can name a strictly
                            // lower block index.
                            return Err(err);
                        }
                        best_err = Some((block, err));
                    }
                }
            }
        }

        if let Some((block, other)) = lowest_duplicate(&non_zero_coordinates, num_blocks, num_modes)
        {
            if best_err
                .as_ref()
                .is_none_or(|&(best_idx, _)| block < best_idx)
            {
                best_err = Some((block, BlockSparseError::DuplicateBlock { block, other }));
            }
        }

        let max_overlap_block = best_err.as_ref().map(|&(idx, _)| idx);
        if max_overlap_block != Some(0) {
            if let Some((block, other)) = lowest_overlap(&mut non_empty, max_overlap_block) {
                if best_err
                    .as_ref()
                    .is_none_or(|&(best_idx, _)| block < best_idx)
                {
                    best_err = Some((block, BlockSparseError::Overlap { block, other }));
                }
            }
        }

        if let Some((_, err)) = best_err {
            return Err(err);
        }

        Ok(Self {
            scalar,
            sections_per_mode,
            mode_section_offsets,
            section_extents,
            non_zero_coordinates,
            block_offsets,
            block_strides,
            block_spans,
            required_len,
        })
    }

    /// The element type the descriptor was validated for.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(ScalarKind::C64, vec![1], vec![2], vec![], vec![], None)?;
    /// assert_eq!(desc.scalar(), ScalarKind::C64);
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn scalar(&self) -> ScalarKind {
        self.scalar
    }

    /// Number of tensor modes (rank).
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![2, 1, 3],
    ///     vec![2, 2, 4, 1, 1, 1],
    ///     vec![],
    ///     vec![],
    ///     None,
    /// )?;
    /// assert_eq!(desc.num_modes(), 3);
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn num_modes(&self) -> usize {
        self.sections_per_mode.len()
    }

    /// Number of non-zero blocks in the descriptor.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F32,
    ///     vec![2],
    ///     vec![3, 4],
    ///     vec![0, 1],
    ///     vec![0, 3],
    ///     None,
    /// )?;
    /// assert_eq!(desc.num_blocks(), 2);
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn num_blocks(&self) -> usize {
        self.block_offsets.len()
    }

    /// Number of sections along each mode.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![2, 1],
    ///     vec![3, 4, 5],
    ///     vec![],
    ///     vec![],
    ///     None,
    /// )?;
    /// assert_eq!(desc.sections_per_mode(), &[2, 1]);
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn sections_per_mode(&self) -> &[usize] {
        &self.sections_per_mode
    }

    /// Flattened section extents for all modes in sequence.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![2, 1],
    ///     vec![3, 4, 5],
    ///     vec![],
    ///     vec![],
    ///     None,
    /// )?;
    /// assert_eq!(desc.section_extents(), &[3, 4, 5]);
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn section_extents(&self) -> &[usize] {
        &self.section_extents
    }

    /// The section extents along a single `mode`.
    ///
    /// # Panics
    ///
    /// Panics if `mode >= self.num_modes()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![2, 2],
    ///     vec![3, 4, 5, 6],
    ///     vec![],
    ///     vec![],
    ///     None,
    /// )?;
    /// assert_eq!(desc.mode_section_extents(0), &[3, 4]);
    /// assert_eq!(desc.mode_section_extents(1), &[5, 6]);
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn mode_section_extents(&self, mode: usize) -> &[usize] {
        let start = self.mode_section_offsets[mode];
        let end = self.mode_section_offsets[mode + 1];
        &self.section_extents[start..end]
    }

    /// Flattened `num_blocks × num_modes` section coordinates in caller order.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![2, 2],
    ///     vec![1, 1, 1, 1],
    ///     vec![1, 0, 0, 1],
    ///     vec![0, 1],
    ///     None,
    /// )?;
    /// assert_eq!(desc.non_zero_coordinates(), &[1, 0, 0, 1]);
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn non_zero_coordinates(&self) -> &[usize] {
        &self.non_zero_coordinates
    }

    /// Per-block element offsets into the base buffer, in caller order.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![2],
    ///     vec![2, 3],
    ///     vec![0, 1],
    ///     vec![10, 0],
    ///     None,
    /// )?;
    /// assert_eq!(desc.block_offsets(), &[10, 0]);
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn block_offsets(&self) -> &[usize] {
        &self.block_offsets
    }

    /// Flattened `num_blocks × num_modes` explicit element strides, or `None`
    /// when every block is packed column-major.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let packed = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![1, 1],
    ///     vec![2, 3],
    ///     vec![0, 0],
    ///     vec![0],
    ///     None,
    /// )?;
    /// assert_eq!(packed.all_block_strides(), None);
    ///
    /// let strided = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![1, 1],
    ///     vec![2, 3],
    ///     vec![0, 0],
    ///     vec![0],
    ///     Some(vec![1, 4]),
    /// )?;
    /// assert_eq!(strided.all_block_strides(), Some(&[1, 4][..]));
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn all_block_strides(&self) -> Option<&[usize]> {
        self.block_strides.as_deref()
    }

    /// The section coordinates of `block` (length `num_modes`).
    ///
    /// # Panics
    ///
    /// Panics if `block >= self.num_blocks()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![2, 2],
    ///     vec![2, 3, 4, 5],
    ///     vec![1, 0, 0, 1],
    ///     vec![0, 12],
    ///     None,
    /// )?;
    /// assert_eq!(desc.block_coords(0), &[1, 0]);
    /// assert_eq!(desc.block_coords(1), &[0, 1]);
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn block_coords(&self, block: usize) -> &[usize] {
        assert!(block < self.num_blocks(), "block index out of bounds");
        let n = self.num_modes();
        let start = block * n;
        &self.non_zero_coordinates[start..start + n]
    }

    /// The element offset of `block` in the base buffer.
    ///
    /// # Panics
    ///
    /// Panics if `block >= self.num_blocks()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![2],
    ///     vec![2, 3],
    ///     vec![0, 1],
    ///     vec![4, 0],
    ///     None,
    /// )?;
    /// assert_eq!(desc.block_offset(0), 4);
    /// assert_eq!(desc.block_offset(1), 0);
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn block_offset(&self, block: usize) -> usize {
        self.block_offsets[block]
    }

    /// The explicit element strides of `block` (length `num_modes`), or `None`
    /// when the descriptor uses packed column-major layout.
    ///
    /// # Panics
    ///
    /// Panics if `block >= self.num_blocks()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![1, 1],
    ///     vec![2, 3],
    ///     vec![0, 0],
    ///     vec![0],
    ///     Some(vec![1, 5]),
    /// )?;
    /// assert_eq!(desc.block_strides(0), Some(&[1, 5][..]));
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn block_strides(&self, block: usize) -> Option<&[usize]> {
        assert!(block < self.num_blocks(), "block index out of bounds");
        let n = self.num_modes();
        let start = block * n;
        self.block_strides.as_deref().map(|s| &s[start..start + n])
    }

    /// Extent of `block` along `mode`.
    ///
    /// # Panics
    ///
    /// Panics if `block >= self.num_blocks()` or `mode >= self.num_modes()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![2, 2],
    ///     vec![2, 3, 4, 5],
    ///     vec![1, 0],
    ///     vec![0],
    ///     None,
    /// )?;
    /// assert_eq!(desc.block_extent(0, 0), 3);
    /// assert_eq!(desc.block_extent(0, 1), 4);
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn block_extent(&self, block: usize, mode: usize) -> usize {
        let coord = self.block_coords(block)[mode];
        self.section_extents[self.mode_section_offsets[mode] + coord]
    }

    /// Iterator over the extents of `block`, one per mode.
    ///
    /// # Panics
    ///
    /// Panics if `block >= self.num_blocks()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![2, 2],
    ///     vec![2, 3, 4, 5],
    ///     vec![1, 0],
    ///     vec![0],
    ///     None,
    /// )?;
    /// let shape: Vec<usize> = desc.block_extents(0).collect();
    /// assert_eq!(shape, vec![3, 4]);
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn block_extents(&self, block: usize) -> impl ExactSizeIterator<Item = usize> + '_ {
        let coords = self.block_coords(block);
        coords.iter().enumerate().map(move |(mode, &coord)| {
            self.section_extents[self.mode_section_offsets[mode] + coord]
        })
    }

    /// Bounding span of `block` in elements: `0` when empty, `1` for a rank-0
    /// scalar block, otherwise `1 + Σ (extent_m - 1) · stride_m` (equal to the
    /// product of extents when packed column-major).
    ///
    /// # Panics
    ///
    /// Panics if `block >= self.num_blocks()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// // 2×3 block with strides [1, 5]: (3 - 1)*5 + (2 - 1)*1 + 1 = 12.
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![1, 1],
    ///     vec![2, 3],
    ///     vec![0, 0],
    ///     vec![1],
    ///     Some(vec![1, 5]),
    /// )?;
    /// assert_eq!(desc.block_span(0), 12);
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn block_span(&self, block: usize) -> usize {
        self.block_spans[block]
    }

    /// Whether `block` has at least one zero-extent mode (touches no elements).
    ///
    /// # Panics
    ///
    /// Panics if `block >= self.num_blocks()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![2, 1],
    ///     vec![0, 2, 3],
    ///     vec![0, 0, 1, 0],
    ///     vec![0, 0],
    ///     None,
    /// )?;
    /// assert!(desc.block_is_empty(0));
    /// assert!(!desc.block_is_empty(1));
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn block_is_empty(&self, block: usize) -> bool {
        self.block_spans[block] == 0
    }

    /// Smallest base buffer length, in elements, that holds every block's
    /// footprint: the maximum `block_offset + block_span` over all blocks
    /// (or `0` when there are no blocks).
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::BlockSparseDesc;
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F32,
    ///     vec![1, 1],
    ///     vec![2, 3],
    ///     vec![0, 0],
    ///     vec![1],
    ///     Some(vec![1, 5]),
    /// )?;
    /// assert_eq!(desc.required_len(), 13);
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn required_len(&self) -> usize {
        self.required_len
    }

    /// Check that a base buffer of `available` elements holds every block's
    /// footprint.
    ///
    /// O(1) on success; on failure one scan finds the lowest block index whose
    /// footprint ends past `available`.
    ///
    /// # Errors
    ///
    /// [`BlockSparseError::Bounds`] naming the lowest block index whose
    /// footprint ends past `available`.
    ///
    /// # Examples
    ///
    /// ```
    /// use t4a_desc::block_sparse::{BlockSparseDesc, BlockSparseError};
    /// use t4a_desc::ScalarKind;
    ///
    /// let desc = BlockSparseDesc::new(
    ///     ScalarKind::F64,
    ///     vec![2],
    ///     vec![4, 4],
    ///     vec![0, 1],
    ///     vec![4, 0],
    ///     None,
    /// )?;
    /// assert!(desc.check_len(8).is_ok());
    /// assert_eq!(
    ///     desc.check_len(7),
    ///     Err(BlockSparseError::Bounds { block: 0, end: 8, available: 7 }),
    /// );
    /// # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
    /// ```
    pub fn check_len(&self, available: usize) -> Result<(), BlockSparseError> {
        if available >= self.required_len {
            return Ok(());
        }
        for block in 0..self.num_blocks() {
            // INVARIANT: `BlockSparseDesc::new` checked `offset + span` does
            // not overflow.
            let end = self.block_offsets[block] + self.block_spans[block];
            if end > available {
                return Err(BlockSparseError::Bounds {
                    block,
                    end,
                    available,
                });
            }
        }
        // INVARIANT: `required_len` is the maximum `offset + span` over all
        // blocks (`BlockSparseDesc::new`), so the scan above returns whenever
        // `available < required_len`.
        unreachable!()
    }
}

impl fmt::Debug for BlockSparseDesc {
    /// A summary: counts, section counts and the first few block offsets, not
    /// the whole coordinate or stride tables.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const SHOWN: usize = 4;
        f.debug_struct("BlockSparseDesc")
            .field("scalar", &self.scalar)
            .field("num_modes", &self.num_modes())
            .field("num_blocks", &self.num_blocks())
            .field("sections_per_mode", &self.sections_per_mode)
            .field("has_strides", &self.block_strides.is_some())
            .field("required_len", &self.required_len)
            .field(
                "first_offsets",
                &&self.block_offsets[..self.block_offsets.len().min(SHOWN)],
            )
            .finish()
    }
}

/// Validate one block's coordinates, strides, span, byte end, and self-injectivity.
#[allow(clippy::too_many_arguments)]
fn validate_block(
    block: usize,
    coords: &[usize],
    sections_per_mode: &[usize],
    mode_section_offsets: &[usize],
    section_extents: &[usize],
    offset: usize,
    strides: Option<&[usize]>,
    scalar: ScalarKind,
    extents_buf: &mut Vec<usize>,
) -> Result<(usize, Option<BlockGeom>), BlockSparseError> {
    extents_buf.clear();
    let mut is_empty = false;

    for (mode, &coord) in coords.iter().enumerate() {
        let sections = sections_per_mode[mode];
        if coord >= sections {
            return Err(BlockSparseError::CoordOutOfRange {
                block,
                mode,
                coord,
                sections,
            });
        }
        let ext = section_extents[mode_section_offsets[mode] + coord];
        if ext == 0 {
            is_empty = true;
        }
        extents_buf.push(ext);
    }

    match strides {
        None => {
            if is_empty {
                check_end_bytes(block, offset, 0, scalar)?;
                Ok((0, None))
            } else {
                let span = packed_span(block, extents_buf)?;
                let end = check_end_bytes(block, offset, span, scalar)?;
                let geom = BlockGeom::contiguous(block, offset, end);
                Ok((span, Some(geom)))
            }
        }
        Some(strides) => {
            for &s in strides {
                if isize::try_from(s).is_err() {
                    return Err(BlockSparseError::Overflow {
                        block: Some(block),
                        what: "stride",
                    });
                }
            }
            if is_empty {
                check_end_bytes(block, offset, 0, scalar)?;
                Ok((0, None))
            } else {
                let span = strided_span(block, extents_buf, strides)?;
                let end = check_end_bytes(block, offset, span, scalar)?;
                let geom = BlockGeom::from_strided(block, offset, end, extents_buf, strides)?;
                Ok((span, Some(geom)))
            }
        }
    }
}

/// Checked packed column-major span (product of extents) for a non-empty block.
fn packed_span(block: usize, extents: &[usize]) -> Result<usize, BlockSparseError> {
    let mut prod = 1usize;
    for &e in extents {
        prod = prod.checked_mul(e).ok_or(BlockSparseError::Overflow {
            block: Some(block),
            what: "block span",
        })?;
    }
    Ok(prod)
}

/// Checked strided bounding span `1 + Σ (extent_m - 1) · stride_m` for a
/// non-empty block.
fn strided_span(
    block: usize,
    extents: &[usize],
    strides: &[usize],
) -> Result<usize, BlockSparseError> {
    let mut max_rel = 0usize;
    for (&e, &s) in extents.iter().zip(strides.iter()) {
        // INVARIANT: caller only calls `strided_span` on non-empty blocks (`e >= 1`).
        let term = (e - 1).checked_mul(s).ok_or(BlockSparseError::Overflow {
            block: Some(block),
            what: "block span",
        })?;
        max_rel = max_rel
            .checked_add(term)
            .ok_or(BlockSparseError::Overflow {
                block: Some(block),
                what: "block span",
            })?;
    }
    max_rel.checked_add(1).ok_or(BlockSparseError::Overflow {
        block: Some(block),
        what: "block span",
    })
}

/// Check `offset + span` and its byte end fit within `isize`.
fn check_end_bytes(
    block: usize,
    offset: usize,
    span: usize,
    scalar: ScalarKind,
) -> Result<usize, BlockSparseError> {
    let end = offset.checked_add(span).ok_or(BlockSparseError::Overflow {
        block: Some(block),
        what: "block end",
    })?;
    end.checked_mul(scalar.size_of())
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or(BlockSparseError::Overflow {
            block: Some(block),
            what: "block byte end",
        })?;
    Ok(end)
}

/// Lowest `(block, other)` with `block < other` sharing identical coordinates.
fn lowest_duplicate(
    coords: &[usize],
    num_blocks: usize,
    num_modes: usize,
) -> Option<(usize, usize)> {
    if num_blocks < 2 {
        return None;
    }
    if num_modes == 0 {
        // All rank-0 blocks have the empty coordinate tuple `[]`.
        return Some((0, 1));
    }
    let slice = |id: usize| &coords[id * num_modes..(id + 1) * num_modes];
    let mut order: Vec<usize> = (0..num_blocks).collect();
    order.sort_unstable_by(|&a, &b| slice(a).cmp(slice(b)).then_with(|| a.cmp(&b)));

    let mut best: Option<(usize, usize)> = None;
    for pair in order.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if slice(a) == slice(b) {
            // Because ties are sorted by ascending id, `a < b`, and the first
            // adjacent pair inside a duplicate run carries the two smallest ids
            // of that coordinate.
            if best.is_none_or(|cur| (a, b) < cur) {
                best = Some((a, b));
            }
        }
    }
    best
}
