//! Unit tests of the block-sparse tensor descriptor, split by concern.

use super::{BlockSparseDesc, BlockSparseError};
use crate::ScalarKind;

mod overlap;
mod validation;

const BIG: usize = isize::MAX as usize;
