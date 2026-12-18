//! The validated block-sparse tensor descriptor and touched-element checks.

use core::fmt;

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
    /// Checks run in order:
    ///
    /// 1. Table lengths and section-extent `isize` bounds:
    ///    [`BlockSparseError::SectionExtentsLen`],
    ///    [`BlockSparseError::CoordinatesLen`],
    ///    [`BlockSparseError::StridesLen`], and tensor-wide
    ///    [`BlockSparseError::Overflow`].
    /// 2. Per block in index order (`0..num_blocks`):
    ///    [`BlockSparseError::CoordOutOfRange`],
    ///    [`BlockSparseError::Overflow`] (strides, span, end, byte end), and
    ///    [`BlockSparseError::SelfOverlap`].
    /// 3. Across blocks: [`BlockSparseError::DuplicateBlock`] and
    ///    [`BlockSparseError::Overlap`], each naming the lowest offending
    ///    block index (and lowest partner index on ties).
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

        for block in 0..num_blocks {
            let base = block * num_modes;
            let coords = &non_zero_coordinates[base..base + num_modes];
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

            let offset = block_offsets[block];
            let (span, geom) = match block_strides.as_deref() {
                None => {
                    if is_empty {
                        check_end_bytes(block, offset, 0, scalar)?;
                        (0, None)
                    } else {
                        let span = packed_span(block, &extents_buf)?;
                        let end = check_end_bytes(block, offset, span, scalar)?;
                        let geom = BlockGeom::contiguous(block, offset, end);
                        (span, Some(geom))
                    }
                }
                Some(all_strides) => {
                    let strides = &all_strides[base..base + num_modes];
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
                        (0, None)
                    } else {
                        let span = strided_span(block, &extents_buf, strides)?;
                        let end = check_end_bytes(block, offset, span, scalar)?;
                        let geom =
                            BlockGeom::from_strided(block, offset, end, &extents_buf, strides)?;
                        (span, Some(geom))
                    }
                }
            };

            // INVARIANT: `check_end_bytes` verified `offset + span` does not
            // overflow and fits in `isize` bytes.
            let end = offset + span;
            required_len = required_len.max(end);
            block_spans.push(span);
            if let Some(g) = geom {
                non_empty.push(g);
            }
        }

        if let Some((block, other)) = lowest_duplicate(&non_zero_coordinates, num_blocks, num_modes)
        {
            return Err(BlockSparseError::DuplicateBlock { block, other });
        }

        if let Some((block, other)) = lowest_overlap(&mut non_empty) {
            return Err(BlockSparseError::Overlap { block, other });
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

/// Representation of a non-empty block's touched-element set for exact
/// disjointness checking.
struct BlockGeom {
    id: usize,
    start: usize,
    end: usize,
    kind: GeomKind,
}

enum GeomKind {
    /// Touches every element of `[start, end)`.
    Contiguous,
    /// Hierarchical strided layout after sorting and coalescing active modes:
    /// every outer mode satisfies `s_k > seg_len - 1 + Σ_{j < k} (e_j - 1) · s_j`.
    /// Touches the disjoint union of contiguous segments `[base, base + seg_len)`
    /// as `base` ranges over `start + Σ i_j · s_j`.
    Hierarchical {
        seg_len: usize,
        /// `(extent, stride, outer_max_tail)` for outer modes, sorted by
        /// ascending stride (`extent >= 2`, `outer_max_tail = Σ_{j < k} (e_j - 1) · s_j`).
        outer: Vec<(usize, usize, usize)>,
    },
    /// Non-hierarchical (still proven injective) strided layout: coalesced
    /// active `(extent, stride)` pairs sorted by ascending stride.
    General { modes: Vec<(usize, usize)> },
}

impl BlockGeom {
    fn contiguous(id: usize, start: usize, end: usize) -> Self {
        Self {
            id,
            start,
            end,
            kind: GeomKind::Contiguous,
        }
    }

    fn from_strided(
        id: usize,
        start: usize,
        end: usize,
        extents: &[usize],
        strides: &[usize],
    ) -> Result<Self, BlockSparseError> {
        // Drop trivial unit-extent modes (they only take index 0).
        let mut active: Vec<(usize, usize)> = Vec::new();
        for (&e, &s) in extents.iter().zip(strides.iter()) {
            if e >= 2 {
                if s == 0 {
                    return Err(BlockSparseError::SelfOverlap { block: id });
                }
                active.push((e, s));
            }
        }

        if active.is_empty() {
            // Single element at `start`.
            return Ok(Self::contiguous(id, start, end));
        }

        // Sort by ascending stride, then ascending extent.
        active.sort_unstable_by_key(|&(e, s)| (s, e));

        // Coalesce contiguous adjacent modes where `s_next == e_prev * s_prev`.
        let mut coalesced: Vec<(usize, usize)> = Vec::with_capacity(active.len());
        for (e, s) in active {
            if let Some(last) = coalesced.last_mut() {
                if last.0.checked_mul(last.1) == Some(s) {
                    if let Some(merged) = last.0.checked_mul(e) {
                        last.0 = merged;
                        continue;
                    }
                }
            }
            coalesced.push((e, s));
        }

        if coalesced.len() == 1 && coalesced[0].1 == 1 {
            return Ok(Self::contiguous(id, start, end));
        }

        // Check whether the coalesced modes are strictly hierarchical:
        // for every k >= 1, s_k > Σ_{j < k} (e_j - 1) · s_j.
        let mut is_hierarchical = true;
        let mut running_max = (coalesced[0].0 - 1) * coalesced[0].1;
        for &(e, s) in &coalesced[1..] {
            if s <= running_max {
                is_hierarchical = false;
                break;
            }
            // INVARIANT: `strided_span` already checked the total sum does not
            // overflow.
            running_max += (e - 1) * s;
        }

        if is_hierarchical {
            let (seg_len, start_idx) = if coalesced[0].1 == 1 {
                (coalesced[0].0, 1)
            } else {
                (1, 0)
            };
            let mut outer = Vec::with_capacity(coalesced.len() - start_idx);
            let mut outer_max_tail = 0usize;
            for &(e, s) in &coalesced[start_idx..] {
                outer.push((e, s, outer_max_tail));
                outer_max_tail += (e - 1) * s;
            }
            return Ok(Self {
                id,
                start,
                end,
                kind: GeomKind::Hierarchical { seg_len, outer },
            });
        }

        // Non-hierarchical strided block: verify intra-block injectivity.
        check_general_injective(id, end - start, &coalesced)?;
        Ok(Self {
            id,
            start,
            end,
            kind: GeomKind::General { modes: coalesced },
        })
    }

    /// For a hierarchical block, return the first touched segment `[s0, s1)`
    /// with `s1 > target` (i.e. overlapping or past `target`), in O(rank).
    fn next_segment_ge(&self, target: usize) -> Option<(usize, usize)> {
        if target >= self.end {
            return None;
        }
        match &self.kind {
            GeomKind::Contiguous => Some((self.start, self.end)),
            GeomKind::Hierarchical { seg_len, outer } => {
                // We need the smallest outer base `b >= target.saturating_sub(seg_len - 1)`.
                let base_target = target.saturating_sub(*seg_len - 1);
                let base = if base_target <= self.start {
                    self.start
                } else {
                    let rel = hierarchical_next_ge(outer, base_target - self.start)?;
                    self.start + rel
                };
                Some((base, base + *seg_len))
            }
            GeomKind::General { .. } => None,
        }
    }

    /// Materialize the sorted touched elements of a general (non-hierarchical)
    /// block from its coalesced active modes.
    fn materialize_general(&self, modes: &[(usize, usize)]) -> Vec<usize> {
        let mut out = vec![self.start];
        for &(e, s) in modes {
            let prev_len = out.len();
            out.reserve(prev_len * (e - 1));
            for i in 1..e {
                // INVARIANT: `strided_span` verified `start + Σ (e - 1) · s` fits `isize`.
                let step = i * s;
                for j in 0..prev_len {
                    out.push(out[j] + step);
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// Collect all non-unit strides (`>= 2`) of this block for modular testing.
    fn push_non_unit_strides(&self, out: &mut Vec<usize>) {
        match &self.kind {
            GeomKind::Contiguous => {}
            GeomKind::Hierarchical { outer, .. } => {
                for &(_, s, _) in outer {
                    if s >= 2 {
                        out.push(s);
                    }
                }
            }
            GeomKind::General { modes } => {
                for &(_, s) in modes {
                    if s >= 2 {
                        out.push(s);
                    }
                }
            }
        }
    }

    /// Span of all modes whose stride is NOT divisible by `modulus`.
    /// Every element of this block lies in `[start % modulus, (start + span) % modulus)`
    /// modulo `modulus`.
    fn inner_span_mod(&self, modulus: usize) -> usize {
        match &self.kind {
            GeomKind::Contiguous => self.end - self.start,
            GeomKind::Hierarchical { seg_len, outer } => {
                let mut max_rel = *seg_len - 1;
                for &(e, s, _) in outer {
                    if s % modulus != 0 {
                        max_rel += (e - 1) * s;
                    }
                }
                max_rel + 1
            }
            GeomKind::General { modes } => {
                let mut max_rel = 0usize;
                for &(e, s) in modes {
                    if s % modulus != 0 {
                        max_rel += (e - 1) * s;
                    }
                }
                max_rel + 1
            }
        }
    }
}

/// Smallest `Σ i_k · s_k >= rem` over hierarchical outer modes
/// `(extent, stride, max_tail)` sorted by ascending stride, in O(rank).
fn hierarchical_next_ge(outer: &[(usize, usize, usize)], rem: usize) -> Option<usize> {
    if rem == 0 {
        return Some(0);
    }
    if outer.is_empty() {
        return None;
    }
    let last = outer.len() - 1;
    let (e, s, outer_max_tail) = outer[last];
    let q = rem / s;
    if q >= e {
        return None;
    }
    let base = q * s;
    let sub_rem = rem - base;
    if sub_rem == 0 {
        return Some(base);
    }
    if sub_rem <= outer_max_tail {
        if let Some(sub) = hierarchical_next_ge(&outer[..last], sub_rem) {
            return Some(base + sub);
        }
    }
    // No completion with `i_last = q` reaches `rem`; take `i_last = q + 1` with
    // all lower coordinates 0.
    if q + 1 < e {
        Some((q + 1) * s)
    } else {
        None
    }
}

/// Exact intra-block injectivity check for a non-hierarchical block with
/// coalesced active modes (`e >= 2, s >= 1`).
fn check_general_injective(
    block: usize,
    span: usize,
    modes: &[(usize, usize)],
) -> Result<(), BlockSparseError> {
    // Pigeonhole principle: if logical element count exceeds the bounding span,
    // two distinct elements must collide.
    let mut num_elems = 1usize;
    for &(e, _) in modes {
        match num_elems.checked_mul(e) {
            Some(p) if p <= span => num_elems = p,
            _ => return Err(BlockSparseError::SelfOverlap { block }),
        }
    }

    // Exact O(log s) check for 2 active modes:
    // collision iff ∃ 0 < dx < e0, 0 < dy < e1 with dx * s0 == dy * s1,
    // i.e. s1 / gcd(s0, s1) < e0 and s0 / gcd(s0, s1) < e1.
    if modes.len() == 2 {
        let ((e0, s0), (e1, s1)) = (modes[0], modes[1]);
        let g = gcd(s0, s1);
        if s1 / g < e0 && s0 / g < e1 {
            return Err(BlockSparseError::SelfOverlap { block });
        }
        return Ok(());
    }

    // Fast pairwise check before full enumeration.
    for i in 0..modes.len() {
        for j in (i + 1)..modes.len() {
            let ((e0, s0), (e1, s1)) = (modes[i], modes[j]);
            let g = gcd(s0, s1);
            if s1 / g < e0 && s0 / g < e1 {
                return Err(BlockSparseError::SelfOverlap { block });
            }
        }
    }

    // Exact check for >= 3 non-hierarchical modes: materialize relative offsets.
    let mut offsets = Vec::with_capacity(num_elems);
    offsets.push(0usize);
    for &(e, s) in modes {
        let prev_len = offsets.len();
        for i in 1..e {
            let step = i * s;
            for j in 0..prev_len {
                offsets.push(offsets[j] + step);
            }
        }
    }
    offsets.sort_unstable();
    if offsets.windows(2).any(|w| w[0] == w[1]) {
        return Err(BlockSparseError::SelfOverlap { block });
    }
    Ok(())
}

/// Find the lexicographically smallest overlapping pair `(block, other)` with
/// `block < other` over all non-empty blocks.
fn lowest_overlap(blocks: &mut [BlockGeom]) -> Option<(usize, usize)> {
    if blocks.len() < 2 {
        return None;
    }
    blocks.sort_unstable_by_key(|b| (b.start, b.id));

    let mut active: Vec<usize> = Vec::new();
    let mut best: Option<(usize, usize)> = None;

    for cur_idx in 0..blocks.len() {
        let cur_start = blocks[cur_idx].start;
        let cur_id = blocks[cur_idx].id;

        active.retain(|&idx| blocks[idx].end > cur_start);

        for &prev_idx in &active {
            let prev_id = blocks[prev_idx].id;
            let pair = if prev_id < cur_id {
                (prev_id, cur_id)
            } else {
                (cur_id, prev_id)
            };
            if best.is_some_and(|b| pair >= b) {
                continue;
            }
            if blocks_overlap(&blocks[prev_idx], &blocks[cur_idx]) {
                best = Some(pair);
            }
        }

        active.push(cur_idx);
    }

    best
}

/// Exact test for whether two blocks whose bounding intervals intersect share
/// any touched buffer element.
fn blocks_overlap(a: &BlockGeom, b: &BlockGeom) -> bool {
    if a.end <= b.start || b.end <= a.start {
        return false;
    }

    // Both contiguous: intersecting bounding intervals guarantees overlap.
    if matches!(a.kind, GeomKind::Contiguous) && matches!(b.kind, GeomKind::Contiguous) {
        return true;
    }

    // Fast O(rank) modular certificate: proves interleaved sector windows
    // disjoint in constant time regardless of outer extents.
    if modular_disjoint(a, b) {
        return false;
    }

    // Exact segment leapfrog when both blocks are Contiguous or Hierarchical.
    if !matches!(a.kind, GeomKind::General { .. }) && !matches!(b.kind, GeomKind::General { .. }) {
        return hierarchical_overlap(a, b);
    }

    // Fallback when at least one block is non-hierarchical: materialize its
    // sorted elements and test against the other block.
    match (&a.kind, &b.kind) {
        (GeomKind::General { modes: ma }, GeomKind::General { modes: mb }) => {
            let ea = a.materialize_general(ma);
            let eb = b.materialize_general(mb);
            sorted_slices_intersect(&ea, &eb)
        }
        (GeomKind::General { modes }, _) => {
            let ea = a.materialize_general(modes);
            sorted_elements_overlap_hierarchical(&ea, b)
        }
        (_, GeomKind::General { modes }) => {
            let eb = b.materialize_general(modes);
            sorted_elements_overlap_hierarchical(&eb, a)
        }
        _ => unreachable!(),
    }
}

/// Sound O(rank) modular disjointness certificate.
///
/// If there exists a modulus `M >= 2` such that the circular intervals
/// `[a.start % M, (a.start + inner_span_a) % M)` and
/// `[b.start % M, (b.start + inner_span_b) % M)` are disjoint modulo `M`,
/// then `a` and `b` share no touched element.
fn modular_disjoint(a: &BlockGeom, b: &BlockGeom) -> bool {
    let mut strides = Vec::new();
    a.push_non_unit_strides(&mut strides);
    b.push_non_unit_strides(&mut strides);
    if strides.is_empty() {
        return false;
    }
    strides.sort_unstable();
    strides.dedup();

    let test_modulus = |m: usize| -> bool {
        if m < 2 {
            return false;
        }
        let len_a = a.inner_span_mod(m);
        if len_a >= m {
            return false;
        }
        let len_b = b.inner_span_mod(m);
        if len_b >= m {
            return false;
        }
        circular_intervals_disjoint(a.start % m, len_a, b.start % m, len_b, m)
    };

    // Test each individual stride and each suffix gcd.
    let mut suffix_gcd = 0usize;
    for &s in strides.iter().rev() {
        if test_modulus(s) {
            return true;
        }
        suffix_gcd = gcd(suffix_gcd, s);
        if suffix_gcd != s && test_modulus(suffix_gcd) {
            return true;
        }
    }
    false
}

/// Whether two non-empty circular intervals `[a0, a0 + len_a)` and
/// `[b0, b0 + len_b)` modulo `m` (with `len_a < m`, `len_b < m`) are disjoint.
fn circular_intervals_disjoint(a0: usize, len_a: usize, b0: usize, len_b: usize, m: usize) -> bool {
    if a0 == b0 {
        return false;
    }
    let dist_ab = if b0 >= a0 { b0 - a0 } else { m - (a0 - b0) };
    let dist_ba = if a0 >= b0 { a0 - b0 } else { m - (b0 - a0) };
    dist_ab >= len_a && dist_ba >= len_b
}

/// Exact segment-by-segment leapfrog for two Contiguous/Hierarchical blocks.
fn hierarchical_overlap(a: &BlockGeom, b: &BlockGeom) -> bool {
    let mut cursor = a.start.max(b.start);
    while let Some((a0, a1)) = a.next_segment_ge(cursor) {
        if a0 >= b.end {
            return false;
        }
        let Some((b0, _b1)) = b.next_segment_ge(a0) else {
            return false;
        };
        if b0 < a1 {
            return true;
        }
        if b0 >= a.end {
            return false;
        }
        cursor = b0;
    }
    false
}

/// Two-pointer intersection test on two sorted slices.
fn sorted_slices_intersect(a: &[usize], b: &[usize]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            core::cmp::Ordering::Equal => return true,
            core::cmp::Ordering::Less => i += 1,
            core::cmp::Ordering::Greater => j += 1,
        }
    }
    false
}

/// Test whether any element in sorted slice `elems` lies in hierarchical block `b`.
fn sorted_elements_overlap_hierarchical(elems: &[usize], b: &BlockGeom) -> bool {
    let mut idx = elems.partition_point(|&x| x < b.start);
    while idx < elems.len() {
        let x = elems[idx];
        if x >= b.end {
            return false;
        }
        let Some((b0, b1)) = b.next_segment_ge(x) else {
            return false;
        };
        if b0 <= x && x < b1 {
            return true;
        }
        idx += elems[idx..].partition_point(|&v| v < b0);
    }
    false
}

const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}
