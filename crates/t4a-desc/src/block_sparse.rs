//! A block-sparse tensor descriptor in NVIDIA cuTENSOR's block-sparse model.
//!
//! Each mode of a tensor is partitioned into sections with given extents. A
//! descriptor lists the non-zero blocks by their section coordinates (in
//! caller-chosen block order), each block's element offset into one base
//! buffer, optional per-block element strides (packed column-major when
//! omitted), and the shared [`ScalarKind`](crate::ScalarKind).
//!
//! Like [`gemm`](crate::gemm), operands are **element offsets into one base
//! buffer**, not pointers, so the CPU API stays safe. A GPU backend turns
//! `base + offset` into per-block pointers once at its own prepare time.
//!
//! [`BlockSparseDesc::new`] validates the descriptor once before any consumer
//! reads or writes:
//!
//! - section counts, extent counts, coordinate counts, and stride counts match;
//! - every section coordinate is in range and no two blocks share identical
//!   coordinates;
//! - every offset, stride, span, end, and byte end is checked against overflow
//!   and `isize::MAX`;
//! - every non-empty block is self-injective (no aliasing strides), and
//!   distinct non-empty blocks touch **pairwise disjoint sets of buffer
//!   elements** (interleaved windows of a shared sector matrix are accepted);
//! - every error names the **lowest offending block index**.
//!
//! # Mapping to cuTENSOR
//!
//! Follows the cuTENSOR 2.7.0 data model (provisionally
//! `cutensorCreateBlockSparseTensorDescriptor`); C header signatures and
//! parameter spellings were not verified locally (`cutensor.h` is absent on
//! this host) and unverified alignment parameters are omitted. Treat the C
//! symbol and parameter spellings in the table below as provisional rather than
//! verified header names. As noted on `tensor4all/cpueinsum-rs#81`, cuTENSOR's
//! block-sparse API is beta and may change; this module follows its data model
//! rather than mirroring exact C symbol names.
//!
//! | Here | cuTENSOR 2.7.0 data model (provisional C spellings) |
//! | --- | --- |
//! | [`BlockSparseDesc::num_modes`] | `numModes` |
//! | [`BlockSparseDesc::sections_per_mode`] | `numSectionsPerMode[mode]` |
//! | [`BlockSparseDesc::section_extents`] | `sectionExtents` (all modes concatenated in order) |
//! | [`BlockSparseDesc::num_blocks`] | `numNonZeroBlocks` |
//! | [`BlockSparseDesc::non_zero_coordinates`] | `nonZeroCoordinates` (`numModes × numNonZeroBlocks`, block order) |
//! | [`BlockSparseDesc::block_offsets`] | per-block data pointers (`base + offset`, converted at GPU prepare time) |
//! | [`BlockSparseDesc::all_block_strides`] | `strides` (`NULL` = packed column-major) |
//! | [`BlockSparseDesc::scalar`] | `dataType` (`CUDA_R_32F`, `CUDA_R_64F`, `CUDA_C_32F`, `CUDA_C_64F`) |
//!
//! # Examples
//!
//! A 2-mode block-sparse tensor with two packed column-major diagonal blocks:
//!
//! ```
//! use t4a_desc::block_sparse::BlockSparseDesc;
//! use t4a_desc::ScalarKind;
//!
//! // Mode 0 has sections of extent [2, 3]; mode 1 has sections of extent [2, 3].
//! // Block 0 at (0, 0) is 2×2 at offset 0; block 1 at (1, 1) is 3×3 at offset 4.
//! let desc = BlockSparseDesc::new(
//!     ScalarKind::F64,
//!     vec![2, 2],
//!     vec![2, 3, 2, 3],
//!     vec![0, 0, 1, 1],
//!     vec![0, 4],
//!     None,
//! )?;
//! assert_eq!(desc.num_modes(), 2);
//! assert_eq!(desc.num_blocks(), 2);
//! assert_eq!(desc.required_len(), 13);
//! desc.check_len(13)?;
//! # Ok::<(), t4a_desc::block_sparse::BlockSparseError>(())
//! ```

mod desc;
mod error;
mod overlap;

pub use desc::BlockSparseDesc;
pub use error::BlockSparseError;

#[cfg(test)]
mod tests;
