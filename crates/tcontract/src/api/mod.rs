//! The public description of a contraction: front ends, the validated
//! [`Problem`], the error type and the whole-backend trait.

mod backend;
mod dot_general;
#[cfg(feature = "xprec")]
mod double_double;
mod error;
mod fusion;
mod labels;
pub(crate) mod problem;
mod rank_k;
pub(crate) mod scalar;
mod validate;

pub use backend::{
    AccumulationSource, BoxedPlan, ContractionBackend, Diagnostics, PlanningBudget,
    PreparedContraction, Requirements,
};
pub use dot_general::{DotGeneral, DotShape};
#[cfg(feature = "xprec")]
pub use double_double::DoubleDouble;
pub use error::{
    AliasError, ConfigError, Error, LayoutError, OperandId, Result, ShapeError, Unsupported,
    ValueError,
};
pub use fusion::{fuse_axes, sort_by_stride};
pub use labels::Labels;
pub use problem::{
    CRef, CSpec, ContractionRef, DType, LayoutRef, LayoutSpec, Op, OperandSpec, Problem,
    ProblemRef, RoleAxis, Roles, Span,
};
pub use rank_k::{RankK, RankKOp, RankKProblem, Triangle};
pub use scalar::Scalar;
pub use validate::is_injective_layout;
