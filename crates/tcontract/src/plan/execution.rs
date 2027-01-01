//! Safe buffer boundaries and observable execution routes.

use core::mem::MaybeUninit;

use super::{Plan, Strategy};
use crate::api::{CSpec, LayoutError, OperandId, Result, Scalar, ShapeError, Unsupported};
use crate::strategy::elementwise::CRead;
use tcontract_exec::{Exec, WorkspaceReq};
use tcontract_kernel::Element;

/// Failure to initialize and publish a complete destination.
///
/// Errors never contain destination storage. See [`execute_uninit_with`] for
/// the initialization contract and an executable example.
///
/// # Examples
/// ```
/// use tcontract::UninitOutputError;
/// let error = UninitOutputError::Execution("kernel failed");
/// assert!(matches!(error, UninitOutputError::Execution("kernel failed")));
/// ```
#[derive(Debug, thiserror::Error)]
pub enum UninitOutputError<E> {
    /// The callback failed; some destination slots may have been written.
    #[error("fresh output execution failed: {0}")]
    Execution(#[source] E),
    /// Initialized sub-slices do not exactly cover the original destination.
    #[error("initialized output slices must exactly cover the destination")]
    Coverage,
}

/// Execute a fresh-output operation and publish its complete initialized slice.
///
/// `execute` receives only `MaybeUninit` storage. It must return initialized
/// destination sub-slices obtained from safe full-write operations, such as
/// [`Plan::execute_uninit_slices`], plus an arbitrary result (for example a
/// scheduler route). Sub-slices may arrive in any order; empty slices are ignored.
/// This helper neither fills nor copies the destination.
///
/// # Errors
///
/// Returns [`UninitOutputError::Execution`] when the callback fails, preserving
/// its error, or [`UninitOutputError::Coverage`] when the returned initialized
/// slices leave holes, overlap, or name other storage. Both errors contain no
/// output slice. Callback writes are not rolled back. Callers that promise
/// unchanged output on invalid geometry, beta, bounds or routes must validate
/// those conditions **before** invoking a writing callback.
///
/// # Safety
///
/// This is a safe API: documented promises alone cannot establish initialization.
/// Valid initialized mutable sub-slices, checked to cover exactly the original
/// allocation, prove that every destination slot holds a valid `T` on success.
/// No initialized reference to unwritten storage is constructed. The higher-ranked
/// callback borrow prevents destination references escaping through its result
/// or error. Panic unwinding also publishes no initialized destination.
///
/// # Examples
/// ```
/// use core::mem::MaybeUninit;
/// use tcontract::execute_uninit_with;
/// let mut storage = [MaybeUninit::<f64>::uninit(); 3];
/// let (out, route) = execute_uninit_with(&mut storage, |slots| {
///     let (left, right) = slots.split_at_mut(1);
///     // Safe writes stand in for independent full-write kernels.
///     let left = core::slice::from_mut(left[0].write(2.0));
///     let (r0, r1) = right.split_at_mut(1);
///     let r0 = core::slice::from_mut(r0[0].write(3.0));
///     let r1 = core::slice::from_mut(r1[0].write(4.0));
///     Ok::<_, core::convert::Infallible>((vec![r1, left, r0], "serial"))
/// })?;
/// assert_eq!(out, &[2.0, 3.0, 4.0]);
/// assert_eq!(route, "serial");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
/// Destination storage cannot escape through the auxiliary result:
/// ```compile_fail
/// use core::mem::MaybeUninit;
/// use tcontract::execute_uninit_with;
/// let mut storage = [MaybeUninit::<f64>::uninit()];
/// let _ = execute_uninit_with(&mut storage, |slots| {
///     Ok::<_, ()>((Vec::new(), slots))
/// });
/// ```
/// Nor through a callback error:
/// ```compile_fail
/// use core::mem::MaybeUninit;
/// use tcontract::execute_uninit_with;
/// let mut storage = [MaybeUninit::<f64>::uninit()];
/// let _ = execute_uninit_with(&mut storage, |slots| {
///     Err::<(Vec<&mut [f64]>, ()), _>(slots)
/// });
/// ```
pub fn execute_uninit_with<'d, T: Scalar, R, E>(
    out: &'d mut [MaybeUninit<T>],
    execute: impl for<'a> FnOnce(
        &'a mut [MaybeUninit<T>],
    ) -> core::result::Result<(Vec<&'a mut [T]>, R), E>,
) -> core::result::Result<(&'d mut [T], R), UninitOutputError<E>> {
    let ptr = out.as_mut_ptr().cast::<T>();
    let len = out.len();
    let (mut initialized, result) = execute(out).map_err(UninitOutputError::Execution)?;
    initialized.sort_unstable_by_key(|slice| slice.as_ptr());
    let mut covered = 0;
    for slice in &initialized {
        if slice.is_empty() {
            continue;
        }
        if slice.len() > len - covered || slice.as_ptr() != ptr.wrapping_add(covered) {
            return Err(UninitOutputError::Coverage);
        }
        covered += slice.len();
    }
    if covered != len {
        return Err(UninitOutputError::Coverage);
    }
    drop(initialized);
    // Reborrow after the callback: its mutable borrows invalidate the old tag.
    let ptr = out.as_mut_ptr().cast::<T>();
    // SAFETY: valid initialized sub-slices proved exact, nonoverlapping coverage
    // above. Their borrows have ended; this pointer is freshly derived from the
    // original unique output, including for an empty output.
    let out = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
    Ok((out, result))
}

/// The storage guarantee of a destination, not a provider selection.
///
/// # Examples
/// ```
/// use tcontract::OutputContract;
/// assert_ne!(OutputContract::Initialized, OutputContract::Fresh);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputContract {
    /// Every destination value is already initialized.
    Initialized,
    /// No old destination value may be read or referenced before writing.
    Fresh,
}

/// A packed call's scheduling shape, chosen before writes.
///
/// # Examples
/// ```
/// use tcontract::PackedRoute;
/// assert_ne!(PackedRoute::Serial, PackedRoute::Spmd);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedRoute {
    /// One caller thread.
    Serial,
    /// Barrier-free lanes over the contraction's batch axis.
    BatchLanes,
    /// Barrier-free output cells.
    Cells,
    /// A co-scheduled, barrier-bearing team.
    Spmd,
}

/// The chosen numerical route. Packed widths are active widths, not budgets.
/// For the width a plan takes on a lane narrower than its context — including
/// the Faer route — see [`Plan::execution_width`].
///
/// # Examples
/// ```
/// use tcontract::{ExecutionRoute, PackedRoute};
/// let route = ExecutionRoute::Packed { kind: PackedRoute::Serial, width: 1 };
/// assert_ne!(route, ExecutionRoute::Empty);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExecutionRoute {
    /// No output elements.
    Empty,
    /// Alpha zero or empty K; includes an in-place identity no-op.
    OutputOnly,
    /// Prepared elementwise product.
    Elementwise,
    /// Prepared copy-free Faer contraction, potentially with a C output pass.
    Faer,
    /// Prepared batched inner product: one pass over the batch axis per
    /// contracted element, or one reduction per batch item.
    InnerProduct,
    /// The reference rank-k kernel (#175): serial on the calling thread, one
    /// participant, no workspace. Reported for a rank-k plan that has no packed
    /// family (below the size threshold), and for `k == 0` or `alpha == 0` on
    /// any rank-k plan, because that kernel itself scales the requested
    /// triangle. A packed rank-k call reports [`ExecutionRoute::Packed`].
    RankKReference,
    /// Prepared packed contraction and its exact scheduling width.
    Packed {
        /// Scheduling shape.
        kind: PackedRoute,
        /// Active participants (batch lanes for BatchLanes).
        width: usize,
    },
    /// Fused grouped GEMM ([`FusedGemmPlan`](crate::FusedGemmPlan)): `width`
    /// barrier-free workers claimed the work items of every job from one
    /// counter (1 = on the calling thread, no claims).
    FusedTiles {
        /// Active workers.
        width: usize,
    },
}

/// A slice-based accumulation source with runtime element origins.
///
/// # Examples
/// ```
/// use tcontract::SliceAccumulationSource;
/// let c = [3.0_f64];
/// let source = SliceAccumulationSource::Separate((&c, 0));
/// assert!(matches!(source, SliceAccumulationSource::Separate(_)));
/// ```
#[derive(Clone, Copy, Debug)]
pub enum SliceAccumulationSource<'a, T> {
    /// No C term; requires beta zero.
    Absent,
    /// Previous destination values; requires a prepared Output C mode.
    Output,
    /// Separate initialized C and its logical origin.
    Separate((&'a [T], isize)),
}

impl<T: Scalar> Plan<T> {
    /// A conservative upper bound on the workspace one execution through this
    /// plan needs, for a caller that owns a
    /// [`Workspace`](tcontract_exec::Workspace) and runs
    /// [`Plan::execute_raw_in`] (#121).
    ///
    /// It is computed from the same packed geometry the driver resolves, widened
    /// to the widest grid and lane count. A Faer plan's fresh-output alternative
    /// is included; an elementwise route and an initialized Faer route take no
    /// workspace, so their request is zero. A `Workspace` sized to this bound and
    /// used through `execute_raw_in` grows the arena for none of the buffers.
    ///
    /// # Examples
    /// ```
    /// use tcontract::{OutputContract, Plan, PlanConfig};
    /// use tcontract::api::{CSpec, DType, Labels, LayoutSpec, OperandSpec, Problem};
    /// use tcontract_exec::Exec;
    /// let l = OperandSpec::new(LayoutSpec::new(&[1], &[1], 0)?);
    /// let p = Problem::from_labels(DType::F64, l.clone(), l.clone(), CSpec::Absent,
    ///     l, &Labels::new(&[0], &[0], &[0]))?;
    /// // The packed driver owns a workspace; a fusable plan runs on faer and
    /// // needs none.
    /// let plan = Plan::<f64>::new(&p, &PlanConfig::packed())?;
    /// let req = plan.workspace_req(&mut Exec::serial(), OutputContract::Initialized);
    /// assert!(req.a_bytes > 0);
    /// # Ok::<(), tcontract::Error>(())
    /// ```
    pub fn workspace_req(&self, exec: &Exec<'_>, output: OutputContract) -> WorkspaceReq {
        let packed = match (&self.strategy, output) {
            (Strategy::Packed(pk), _) => Some(pk.as_ref()),
            _ => None,
        };
        match packed {
            Some(pk) => crate::driver::call_workspace_req::<T>(&pk.plan, &pk.rg, exec),
            None => WorkspaceReq::default(),
        }
    }

    /// Resolve the numerical route on the current calling thread without
    /// taking a workspace or writing. This is not a reservation. Buffer and
    /// C-mode validation belongs to execution; fresh storage cannot accumulate
    /// from the previous destination. Requery if caller/executor changes.
    ///
    /// The reported width is the one this call will run at: when the token
    /// cannot co-schedule a barrier team (it was produced by `fork`, or the
    /// caller is a worker of the pool), the same barrier-free fallback
    /// execution takes is applied here, so a grid that would have been `Spmd`
    /// is reported as `Cells` with its narrower width; see [`PackedRoute`]. For
    /// a lane narrower than this context, ask [`Plan::execution_width`].
    ///
    /// # Errors
    /// Returns `Error::Exec` when a forced batch strategy cannot be honoured by
    /// the packed route, before any write.
    ///
    /// # Examples
    /// ```
    /// use tcontract::{ExecutionRoute, OutputContract, Plan, PlanConfig};
    /// use tcontract::api::{CSpec, DType, Labels, LayoutSpec, OperandSpec, Problem};
    /// use tcontract_exec::Exec;
    /// let l = OperandSpec::new(LayoutSpec::new(&[1], &[1], 0)?);
    /// let p = Problem::from_labels(DType::F64, l.clone(), l.clone(), CSpec::Absent,
    ///     l, &Labels::new(&[0], &[0], &[0]))?;
    /// let plan = Plan::<f64>::new(&p, &PlanConfig::default())?;
    /// assert_eq!(plan.execution_route(&mut Exec::serial(), 0.0, OutputContract::Fresh)?, ExecutionRoute::OutputOnly);
    /// # Ok::<(), tcontract::Error>(())
    /// ```
    pub fn execution_route(
        &self,
        exec: &Exec<'_>,
        alpha: T,
        output: OutputContract,
    ) -> Result<ExecutionRoute> {
        self.route_within(exec, exec.budget(), alpha, output)
    }

    /// The participants a resolved plan occupies on `min(budget, exec.budget())`
    /// slots of `exec`, for a caller that partitions one engine into lanes and
    /// has to know what each plan would take on a lane ([#176]).
    ///
    /// `budget` has the semantics of [`tcontract_exec::batch::batch_decision_within`]:
    /// the width is the one this plan takes as if the context were narrowed to
    /// that many slots, keeping the token's dispatch costs, its team kind, its
    /// batch policy and the plan's own work estimate. That is what
    /// [`Plan::execution_route`] answers on an `exec.limit(budget)`, without
    /// needing a `&mut Exec` per candidate lane. Nothing is allocated and no
    /// width is reserved.
    ///
    /// `Some` is the width the call runs at, after the same barrier-free
    /// fallback `execution_route` applies; `None` says this route does not
    /// decide a width from the plan — `Empty` and `OutputOnly` run an
    /// output-sized pass, `Elementwise` hands the token to strided, which splits
    /// by its own loop-length rule, and `InnerProduct` splits by its own
    /// streaming-rate rule on the token it is given. A scheduler that gets
    /// `None` must reserve the width it asks for rather than assume one.
    /// [`Plan::estimate`] is not a placement answer and must not be read as one.
    ///
    /// # Errors
    /// Returns `Error::Exec` when a forced batch strategy cannot be honoured by
    /// the packed route.
    ///
    /// # Examples
    /// ```
    /// use tcontract::{ExecutionRoute, OutputContract, Plan, PlanConfig};
    /// use tcontract::api::{CSpec, DType, Labels, LayoutSpec, OperandSpec, Problem};
    /// use tcontract_exec::Exec;
    /// let l = OperandSpec::new(LayoutSpec::new(&[1], &[1], 0)?);
    /// let p = Problem::from_labels(DType::F64, l.clone(), l.clone(), CSpec::Absent,
    ///     l, &Labels::new(&[0], &[0], &[0]))?;
    /// let plan = Plan::<f64>::new(&p, &PlanConfig::default())?;
    /// let exec = Exec::serial();
    /// // Every operand carries every axis, so this is a Hadamard product: the
    /// // token goes to strided, which splits by its own loop length, and the
    /// // plan publishes no width for it.
    /// assert_eq!(plan.execution_route(&exec, 1.0, OutputContract::Fresh)?, ExecutionRoute::Elementwise);
    /// assert_eq!(plan.execution_width(&exec, 4, 1.0, OutputContract::Fresh)?, None);
    /// # Ok::<(), tcontract::Error>(())
    /// ```
    pub fn execution_width(
        &self,
        exec: &Exec<'_>,
        budget: usize,
        alpha: T,
        output: OutputContract,
    ) -> Result<Option<core::num::NonZeroUsize>> {
        // `batch_decision_within`'s clamp: at least one slot, never past the token's.
        let budget = budget.clamp(1, exec.budget());
        match self.route_within(exec, budget, alpha, output)? {
            // INVARIANT: a packed geometry's width is at least one
            // (`driver::Geometry::width` is a lane count or a grid product).
            ExecutionRoute::Packed { width, .. } => Ok(core::num::NonZeroUsize::new(width)),
            ExecutionRoute::Faer => {
                let Strategy::Faer(f) = &self.strategy else {
                    unreachable!("the route reports Faer only for a Faer strategy")
                };
                // `execute` hands faer a context narrowed to the plan's own
                // stage-one budget (`Plan::batch_context`), not the whole lane:
                // the query has to apply the same narrowing or it reports the
                // lanes a wider budget would fork, which never run.
                let narrowed = self.batch_budget(exec, budget);
                Ok(core::num::NonZeroUsize::new(
                    f.width_within::<T>(exec, narrowed),
                ))
            }
            // The reference rank-k kernel is serial on the calling thread.
            ExecutionRoute::RankKReference => Ok(core::num::NonZeroUsize::new(1)),
            ExecutionRoute::FusedTiles { .. } => {
                unreachable!("a Plan never reports the fused grouped-GEMM route")
            }
            ExecutionRoute::Empty
            | ExecutionRoute::OutputOnly
            | ExecutionRoute::Elementwise
            | ExecutionRoute::InnerProduct => Ok(None),
        }
    }

    /// [`Plan::execution_route`] as if the context were narrowed to `budget`
    /// slots: one route decision, shared by the two queries so they cannot
    /// disagree about the same lane.
    fn route_within(
        &self,
        exec: &Exec<'_>,
        budget: usize,
        alpha: T,
        output: OutputContract,
    ) -> Result<ExecutionRoute> {
        if self.problem.out_empty() {
            return Ok(ExecutionRoute::Empty);
        }
        // Before the output-only shortcut: that pass writes the whole output,
        // and the rank-k kernel applies `beta` to the requested triangle itself.
        // `k == 0` and `alpha == 0` take the reference kernel even when a packed
        // family was planned (`Plan::execute_rank_k`).
        if let Strategy::RankK(_, packed) = &self.strategy {
            return match packed {
                Some(pk) if !self.problem.k_empty() && alpha != <T as Element>::zero() => {
                    self.packed_route(pk, exec, budget)
                }
                _ => Ok(ExecutionRoute::RankKReference),
            };
        }
        if self.problem.k_empty() || alpha == <T as Element>::zero() {
            return Ok(ExecutionRoute::OutputOnly);
        }
        // Fresh and initialized outputs take the same route: neither changes
        // the strategy's route.
        let pk = match (&self.strategy, output) {
            (Strategy::Packed(pk), _) => pk.as_ref(),
            (Strategy::Faer(_), _) => return Ok(ExecutionRoute::Faer),
            (Strategy::InnerProduct(_), _) => return Ok(ExecutionRoute::InnerProduct),
            (Strategy::Elementwise, _) => return Ok(ExecutionRoute::Elementwise),
            (Strategy::RankK(..), _) => unreachable!("served above"),
        };
        self.packed_route(pk, exec, budget)
    }

    /// The packed driver's route for `pk` at `budget` slots of `exec`.
    fn packed_route(
        &self,
        pk: &super::Packed<T>,
        exec: &Exec<'_>,
        budget: usize,
    ) -> Result<ExecutionRoute> {
        let budget = self.batch_budget(exec, budget);
        if let Some((kind, width)) =
            crate::driver::fast_path_route::<T>(&pk.plan, &pk.rg, exec, budget)
        {
            return Ok(ExecutionRoute::Packed { kind, width });
        }
        let mut geometry = crate::driver::execution_geometry::<T>(
            &pk.plan,
            &pk.rg,
            exec,
            budget,
            exec.batch_policy(),
            true,
        )?;
        // The fallback execution itself takes (`driver::execute_packed`): a
        // token that cannot broadcast cannot honour a barrier team, and the
        // barrier-free grid is narrower. Reporting the team width here would
        // over-report exactly for the callers that schedule sub-teams.
        if geometry.pm > 1 && !exec.token_ref().can_broadcast() {
            geometry = crate::driver::execution_geometry::<T>(
                &pk.plan,
                &pk.rg,
                exec,
                budget,
                exec.batch_policy(),
                false,
            )?;
        }
        Ok(ExecutionRoute::Packed {
            kind: geometry.kind(),
            width: geometry.width(),
        })
    }

    pub(crate) fn validate_c_beta(&self, beta: T, source: CRead<T>) -> Result<()> {
        if beta != <T as Element>::zero()
            && (matches!(self.problem.c_spec(), CSpec::Absent) || matches!(source, CRead::None))
        {
            return Err(LayoutError::CMode.into());
        }
        Ok(())
    }

    fn slice_c(&self, beta: T, source: SliceAccumulationSource<'_, T>) -> Result<CRead<T>> {
        let c = match (self.problem.c_spec(), source) {
            (_, SliceAccumulationSource::Absent) => CRead::None,
            (CSpec::Output(_), SliceAccumulationSource::Output) => CRead::InPlace,
            (CSpec::Separate(_), SliceAccumulationSource::Separate((c, origin))) => {
                CRead::Separate(self.slice_origin(OperandId::C, c.as_ptr(), c.len(), origin)?)
            }
            _ => return Err(LayoutError::CMode.into()),
        };
        self.validate_c_beta(beta, c)?;
        Ok(c)
    }

    /// Execute an initialized slice update using the prepared layouts.
    /// No per-operand view metadata is constructed. Explicit source metadata
    /// is validated even when beta is zero; zero beta reads no C value.
    ///
    /// # Errors
    /// `Error::Layout` for bounds/C-mode errors and `Error::Exec` for unavailable
    /// routes, before any write. Backend failure may partially write D.
    ///
    /// # Examples
    /// ```
    /// use tcontract::{Plan, PlanConfig, SliceAccumulationSource};
    /// use tcontract::api::{CSpec, DType, Labels, LayoutSpec, OperandSpec, Problem};
    /// use tcontract_exec::Exec;
    /// let l = OperandSpec::new(LayoutSpec::new(&[1], &[1], 0)?);
    /// let p = Problem::from_labels(DType::F64, l.clone(), l.clone(), CSpec::Absent,
    ///     l, &Labels::new(&[0], &[0], &[0]))?;
    /// let plan = Plan::<f64>::new(&p, &PlanConfig::default())?;
    /// let mut d = [0.0];
    /// plan.execute_slices_accum(&mut Exec::serial(), 2.0, (&[3.0], 0), (&[4.0], 0),
    ///     0.0, SliceAccumulationSource::Absent, (&mut d, 0))?;
    /// assert_eq!(d, [24.0]);
    /// # Ok::<(), tcontract::Error>(())
    /// ```
    pub fn execute_slices_accum(
        &self,
        exec: &mut Exec<'_>,
        alpha: T,
        (a, ao): (&[T], isize),
        (b, bo): (&[T], isize),
        beta: T,
        source: SliceAccumulationSource<'_, T>,
        (d, do_): (&mut [T], isize),
    ) -> Result<()> {
        let a = self.slice_origin(OperandId::A, a.as_ptr(), a.len(), ao)?;
        let b = self.slice_origin(OperandId::B, b.as_ptr(), b.len(), bo)?;
        let dp = self.slice_origin(OperandId::D, d.as_mut_ptr(), d.len(), do_)?;
        let c = self.slice_c(beta, source)?;
        self.execution_route(exec, alpha, OutputContract::Initialized)?;
        // SAFETY: validated slice spans and modes; the unique mutable D borrow
        // excludes aliasing inputs. D values are initialized.
        unsafe { self.run(exec, alpha, a, b, beta, c, dp.cast_mut()) }
    }

    /// Execute into fresh storage and return initialized values only on success.
    /// D must have dense exact physical coverage (no holes or extra backing
    /// elements). Reduced output labels, not original axis products, prove
    /// coverage. Negative strides and dense permutations are supported.
    /// Output/nonzero beta is forbidden; Separate C may be read instead.
    ///
    /// # Errors
    /// `Error::Layout` for bounds/C-mode errors, `Error::Unsupported` for
    /// incomplete physical coverage, `Error::Shape` on count overflow, and
    /// `Error::Exec` for unavailable execution, all before writes. Backend
    /// failures may leave some slots written but expose no initialized slice.
    ///
    /// # Examples
    /// ```
    /// use core::mem::MaybeUninit;
    /// use tcontract::{Plan, PlanConfig, SliceAccumulationSource};
    /// use tcontract::api::{CSpec, DType, Labels, LayoutSpec, OperandSpec, Problem};
    /// use tcontract_exec::Exec;
    /// let l = OperandSpec::new(LayoutSpec::new(&[1], &[1], 0)?);
    /// let p = Problem::from_labels(DType::F64, l.clone(), l.clone(), CSpec::Absent,
    ///     l, &Labels::new(&[0], &[0], &[0]))?;
    /// let plan = Plan::<f64>::new(&p, &PlanConfig::default())?;
    /// let mut d = [MaybeUninit::uninit()];
    /// let initialized = plan.execute_uninit_slices(&mut Exec::serial(), 1.0,
    ///     (&[3.0], 0), (&[4.0], 0), 0.0, SliceAccumulationSource::Absent,
    ///     (&mut d, 0))?;
    /// assert_eq!(initialized, &[12.0]);
    /// # Ok::<(), tcontract::Error>(())
    /// ```
    pub fn execute_uninit_slices<'d>(
        &self,
        exec: &mut Exec<'_>,
        alpha: T,
        (a, ao): (&[T], isize),
        (b, bo): (&[T], isize),
        beta: T,
        source: SliceAccumulationSource<'_, T>,
        (d, do_): (&'d mut [MaybeUninit<T>], isize),
    ) -> Result<&'d mut [T]> {
        let a = self.slice_origin(OperandId::A, a.as_ptr(), a.len(), ao)?;
        let b = self.slice_origin(OperandId::B, b.as_ptr(), b.len(), bo)?;
        let dp = self.slice_origin(OperandId::D, d.as_mut_ptr().cast::<T>(), d.len(), do_)?;
        let c = self.slice_c(beta, source)?;
        if beta != <T as Element>::zero() && matches!(c, CRead::InPlace) {
            return Err(LayoutError::CMode.into());
        }
        self.check_fresh_coverage(d.len(), do_)?;
        self.execution_route(exec, alpha, OutputContract::Fresh)?;
        // SAFETY: validated slices; old D is never required. The prepared fresh
        // strategy writes without forming initialized references first.
        unsafe {
            self.run_storage(exec, alpha, a, b, beta, c, dp.cast_mut(), true)?;
        }
        // SAFETY: check_fresh_coverage proves every slot is written once over
        // the reduced injective output domain; successful run proves completion.
        Ok(unsafe { core::slice::from_raw_parts_mut(d.as_mut_ptr().cast::<T>(), d.len()) })
    }

    fn check_fresh_coverage(&self, len: usize, origin: isize) -> Result<()> {
        let roles = self.problem.roles();
        let count = if self.problem.out_empty() {
            0
        } else {
            roles
                .m()
                .iter()
                .chain(roles.n())
                .chain(roles.h())
                .try_fold(1usize, |n, axis| {
                    n.checked_mul(axis.extent()).ok_or(ShapeError::Overflow {
                        what: "fresh output count",
                    })
                })?
        };
        let full_span = match self.problem.span(OperandId::D) {
            None => len == 0,
            Some(span) => {
                let shift = origin as i128 - self.problem.d().layout().offset() as i128;
                span.lo() + shift == 0 && span.hi() + shift + 1 == len as i128
            }
        };
        if count != len || !full_span {
            return Err(Unsupported::Reason("fresh output needs dense exact physical coverage; use initialized output for padding or diagonal-only writes").into());
        }
        Ok(())
    }
}
