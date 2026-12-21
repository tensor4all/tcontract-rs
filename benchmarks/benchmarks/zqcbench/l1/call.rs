//! One call of a row with its operands made, as the engines take it.
//!
//! An operand is stored row-major in the order of its *equation* labels:
//! that is what the generator's row-major output is taken as (a tensor's
//! own labels only name its stored axes; the row's labels say what each
//! axis means in the contraction).
//!
//! Every row runs on the seed generator ([`seeded`]): the recorded operands
//! of the application are external statistical evidence in the corpus
//! repository, not an input of the suite.  A realized row's operands are
//! not whole tensors: the row's realization says which part of which parent
//! a call reads at its metadata, and the operands are generated from that,
//! run by run of the parents' canonical index, without the parents being
//! held.  The data path reads the runtime manifest and the generator
//! contract alone; what a call is called in a report comes from the runtime
//! too ([`call_name`]).

use std::time::Instant;

use tcontract::api::Op;
use tcontract::Plan;
use tcontract_bench::seed::generator::{
    generate_operands, DType, SeedElem, TensorRequest, DEFAULT_CHUNK_ELEMS,
};
use tcontract_bench::seed::manifest::{
    Equation, Realization, Role, Row, SeedManifest, SitePlan, Structure, View,
};
use tcontract_bench::seed::realize;
use tcontract_bench::seed::scope::ScopeSpec;
use tcontract_exec::Exec;
use tcontract_kernel::Element;

use super::control::{base_order, Control};
use crate::corpus::{Case, Extents, Family, Layout, Sized};
use crate::engines::{problem_with, BenchElem, Inputs};
use crate::layout::LayoutOrder;

/// Where the values of a call's operands come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The seed generator, on the scope tables of the row's tensors, at the
    /// reference extents.
    Seeded,
    /// The seed generator at other extents than the reference: the L2
    /// path's shapes over L1's tensors.  Seeded against real was not
    /// measured there (`away_from_reference_extents` is unverified).
    OtherExtents,
    /// The arrays another implementation formed and the output it found on
    /// them: the routes' fixture, in the tests of the realizations only.
    #[cfg(test)]
    Fixture,
}

impl Source {
    /// The name the reports use.
    pub fn name(self) -> &'static str {
        match self {
            Source::Seeded => "seeded",
            Source::OtherExtents => "seeded at other extents",
            #[cfg(test)]
            Source::Fixture => "the routes' fixture",
        }
    }
}

/// The name a call's reports use, from the runtime manifest alone:
/// `corpus/case` for a call of whole tensors, `corpus/case@<metadata>` for a
/// realized row's call at the k-points `metadata` gives the call's metadata
/// names (`q=13`, `ki=0,kj=1,...`).
pub fn call_name(row: &Row, metadata: &[u64]) -> String {
    match &row.realization {
        Some(Realization::Realized(realized)) => {
            format!("{}@{}", row.name(), realized.tag(metadata))
        }
        _ => row.name().to_string(),
    }
}

/// One call, with its operands.
pub struct Call<T> {
    /// `corpus/case`, or `corpus/case@<metadata>` for a realized row's call.
    pub name: String,
    pub source: Source,
    pub sized: Sized,
    /// The distinct arrays, in order of first use.
    pub arrays: Vec<Vec<T>>,
    /// Which array A and B are: equal in an alias row, which hands the
    /// engines one buffer twice.
    pub a: usize,
    pub b: usize,
    /// Whether A is read conjugated: the row's view, taken by the engines
    /// on the array itself.
    pub conj_a: bool,
    /// Whether B is read conjugated: the row's view, taken by the engines
    /// on the array itself.
    pub conj_b: bool,
    /// An output another implementation found on these operands, where one
    /// is held: the routes' fixture, in the tests of the realizations.
    pub recorded: Option<Vec<T>>,
    /// The bytes of A and B.
    pub bytes: u64,
    /// The elementwise rounding allowance of the call's contraction, once
    /// it was evaluated ([`Call::with_rounding_bound`]).
    pub allowance: Option<Vec<f64>>,
    /// For a seeded call: the seconds making its operands took, and their
    /// elements.  Outside anything timed.
    pub generation: Option<(f64, u64)>,
}

/// A rounding allowance is this many times the textbook bound for a dot
/// product of the call's depth, `gamma_(2k + 2) (|A||B|)_i`: room for the
/// blocked and fused evaluations an engine makes and for the application's
/// own, each of which sits within a small multiple of that bound.
pub const ROUNDING_FACTOR: f64 = 8.0;

/// `gamma_n = n u / (1 - n u)`: the rounding bound of a sum of `n` binary64
/// products, `u` the unit roundoff.
fn gamma(n: u64) -> f64 {
    let n = n as f64;
    let u = f64::EPSILON / 2.0;
    n * u / (1.0 - n * u)
}

impl<T> Call<T> {
    /// What the engines take.
    pub fn inputs(&self) -> Inputs<'_, T> {
        Inputs {
            a: &self.arrays[self.a],
            b: &self.arrays[self.b],
            conj_a: self.conj_a,
            conj_b: self.conj_b,
            recorded: self.recorded.as_deref(),
            allowance: self.allowance.as_deref(),
        }
    }

    /// Whether A and B are one buffer.
    pub fn alias(&self) -> bool {
        self.a == self.b
    }

    /// The same call with every conjugate view written out: each
    /// conjugated role then reads an array of its own whose bytes are the
    /// conjugate, and no view is left to an engine.  The conjugate views
    /// are checked against this.
    ///
    /// A buffer that one role reads conjugated and another reads directly
    /// (an alias row whose operands name one array with one view) gives the
    /// conjugated role a copy of its own, so the direct role's values stay;
    /// a buffer every reader reads conjugated has the conjugate written
    /// over it once.
    pub fn materialized(&self) -> Call<T>
    where
        T: SeedElem,
    {
        let mut out = Call {
            name: self.name.clone(),
            source: self.source,
            sized: self.sized.clone(),
            arrays: self.arrays.clone(),
            a: self.a,
            b: self.b,
            conj_a: false,
            conj_b: false,
            recorded: self.recorded.clone(),
            bytes: self.bytes,
            allowance: self.allowance.clone(),
            generation: self.generation,
        };
        for index in 0..out.arrays.len() {
            let conj_a_here = self.conj_a && self.a == index;
            let conj_b_here = self.conj_b && self.b == index;
            if !conj_a_here && !conj_b_here {
                continue;
            }
            let conjugated = |values: &mut [T]| {
                for value in values {
                    let (re, im) = value.as_parts();
                    *value = T::parts(re, -im);
                }
            };
            if self.alias() && conj_a_here != conj_b_here {
                // The shared buffer: the other role reads it directly, so
                // the conjugated role takes a copy of its own and the
                // direct values stay.
                out.arrays.push(out.arrays[index].clone());
                let copy = out.arrays.len() - 1;
                if conj_a_here {
                    out.a = copy;
                } else {
                    out.b = copy;
                }
                conjugated(&mut out.arrays[copy]);
            } else {
                // The buffer is read conjugated by every role that reads it
                // (one role, or both of an alias pair): write the conjugate
                // over it once.
                conjugated(&mut out.arrays[index]);
            }
        }
        out
    }
}

impl<T> Call<T>
where
    T: BenchElem + SeedElem,
{
    /// The call with its rounding allowance evaluated: its contraction run
    /// by this library's planner on the operands' moduli, which bounds the
    /// absolute error of every element of the output, times the textbook
    /// bound for a sum of the call's depth.
    ///
    /// Two outputs that are not close relatively (their sums cancel) are
    /// agreed when they lie within this allowance elementwise
    /// ([`crate::engines::Distance`]).
    pub fn with_rounding_bound(mut self, exec: &mut Exec<'_>) -> Result<Self, String> {
        let name = self.name.clone();
        let modulus = |value: &T| {
            let (re, im) = value.as_parts();
            T::parts((re * re + im * im).sqrt(), 0.0)
        };
        let moduli: Vec<Vec<T>> = self
            .arrays
            .iter()
            .map(|array| array.iter().map(modulus).collect())
            .collect();
        let problem = problem_with::<T>(&self.sized, Op::Identity, Op::Identity)
            .map_err(|error| format!("{name}: {error}"))?;
        let plan = Plan::<T>::new(&problem, &crate::knobs::get().config())
            .map_err(|error| format!("{name}: {error}"))?;
        let mut sums = vec![T::parts(0.0, 0.0); self.sized.elems_c()];
        // SAFETY: the buffers are sized by the layouts, `D` is exclusive and
        // `beta = 0` reads no previous value.
        unsafe {
            plan.execute_raw(
                exec,
                Element::one(),
                moduli[self.a].as_ptr(),
                moduli[self.b].as_ptr(),
                Element::zero(),
                std::ptr::null(),
                sums.as_mut_ptr(),
            )
        }
        .map_err(|error| format!("{name}: {error}"))?;
        // An output element sums the products over every label the output
        // does not carry.
        let depth = (self.sized.macs() / self.sized.elems_c() as u64).max(1);
        let bound = gamma(2 * depth + 2) * ROUNDING_FACTOR;
        self.allowance = Some(
            sums.iter()
                .map(|sum| {
                    let (re, _) = sum.as_parts();
                    re * bound
                })
                .collect(),
        );
        Ok(self)
    }
}

/// What `seeded` needs of a selected call besides where its operands come
/// from.
pub struct CallSpec<'a> {
    pub row: &'a Row,
    pub plan: &'a SitePlan,
    pub metadata: &'a [u64],
    pub name: &'a str,
}

/// The call on the operands the seed generator makes for the row, at the
/// extents of `plan` and with the diagnostic's absolute layout. A realized
/// Rule 2A call refuses every diagnostic before generating any parent block.
pub fn seeded<T: SeedElem>(
    manifest: &SeedManifest,
    base_seed: u64,
    spec: CallSpec<'_>,
    exec: &mut Exec<'_>,
    diagnostic: Option<(&Control, &LayoutOrder)>,
) -> Result<Call<T>, String> {
    let CallSpec {
        row,
        plan,
        metadata,
        name,
    } = spec;
    let name = name.to_string();
    let default_order;
    let order = match diagnostic {
        Some((_, order)) => order,
        None => {
            default_order = base_order(&plan_case(plan));
            &default_order
        }
    };
    let start = Instant::now();
    let (arrays, at) = match &row.realization {
        Some(Realization::Realized(realized)) => {
            if let Some((control, _)) = diagnostic {
                return Err(format!(
                    "{name}: a realized Rule 2A call has the route's reference shape; {} is not applicable",
                    control.id(Some(order), &plan_case(plan))
                ));
            }
            let operands = realize::operands::<T>(realized, metadata, manifest, base_seed, exec)
                .map_err(|error| format!("{name}: {error}"))?;
            let at = [operands.array_index(0), operands.array_index(1)];
            (operands.into_arrays(), at)
        }
        _ => seeded_whole::<T>(manifest, base_seed, &name, plan, exec, order)?,
    };
    let elements = arrays.iter().try_fold(0u64, |total, array| {
        let len = u64::try_from(array.len())
            .map_err(|_| format!("{name}: array length overflows u64"))?;
        total
            .checked_add(len)
            .ok_or_else(|| format!("{name}: generated element count overflows u64"))
    })?;
    let generation = (start.elapsed().as_secs_f64(), elements);
    let [a, b, c] = [Role::A, Role::B, Role::C].map(|role| plan.extents(role));
    let mut sized = sized(plan, [&c, &a, &b], Some(order))?;
    if diagnostic.is_some() {
        sized.layout = Some(order.tag(&plan_case(plan)));
    }
    check_lengths(&name, &sized, &arrays, at, None)?;
    let element = u64::try_from(std::mem::size_of::<T>())
        .map_err(|_| format!("{name}: element size overflows u64"))?;
    let bytes = elements
        .checked_mul(element)
        .ok_or_else(|| format!("{name}: generated bytes overflow u64"))?;
    Ok(Call {
        name,
        source: if diagnostic.is_some_and(|(control, _)| control.extent_target().is_some()) {
            Source::OtherExtents
        } else {
            Source::Seeded
        },
        sized,
        arrays,
        a: at[0],
        b: at[1],
        conj_a: conj(Role::A, row),
        conj_b: conj(Role::B, row),
        recorded: None,
        bytes,
        allowance: None,
        generation: Some(generation),
    })
}

/// The call on arrays another implementation formed, and the output it
/// found on them: what the route-level check of the realizations holds of a
/// call.  A and B are the two arrays, as their labels store them, and no
/// view is taken of either; the call counts as recorded.
///
/// # Errors
///
/// An array is not the length its labels call for.
#[cfg(test)]
pub(super) fn given<T>(
    name: &str,
    plan: &SitePlan,
    arrays: [Vec<T>; 2],
    output: Option<Vec<T>>,
) -> Result<Call<T>, String> {
    let extents = [Role::C, Role::A, Role::B].map(|role| plan.extents(role));
    let [c, a, b] = &extents;
    let sized = sized(plan, [c, a, b], None)?;
    let arrays: Vec<Vec<T>> = arrays.into();
    check_lengths(name, &sized, &arrays, [0, 1], output.as_deref())?;
    let bytes = (arrays.iter().map(Vec::len).sum::<usize>() * std::mem::size_of::<T>()) as u64;
    Ok(Call {
        name: name.to_string(),
        source: Source::Fixture,
        sized,
        arrays,
        a: 0,
        b: 1,
        conj_a: false,
        conj_b: false,
        recorded: output,
        bytes,
        allowance: None,
        generation: None,
    })
}

type Generated<T> = (Vec<Vec<T>>, [usize; 2]);

fn seeded_whole<T: SeedElem>(
    manifest: &SeedManifest,
    base_seed: u64,
    name: &str,
    plan: &SitePlan,
    exec: &mut Exec<'_>,
    order: &LayoutOrder,
) -> Result<Generated<T>, String> {
    let extents: [Vec<u64>; 2] = [Role::A, Role::B].map(|role| plan.extents(role));
    let base = base_order(&plan_case(plan));
    // The generator lists slowest axes first; LayoutOrder lists fastest first.
    // None retains the reference row-major request and its alias identity.
    let storage = [Role::A, Role::B].map(|role| {
        let fastest = match role {
            Role::A => &order.a,
            Role::B => &order.b,
            Role::C => unreachable!("whole generation has inputs A and B"),
        };
        let reference = match role {
            Role::A => &base.a,
            Role::B => &base.b,
            Role::C => unreachable!("whole generation has inputs A and B"),
        };
        (fastest != reference).then(|| fastest.iter().rev().copied().collect::<Vec<_>>())
    });
    // The scopes, extents and storage orders outlive their borrowed requests.
    let mut owned: Vec<(&'static str, &[u64], ScopeSpec)> = Vec::with_capacity(2);
    for (i, role) in [Role::A, Role::B].into_iter().enumerate() {
        let operand = plan.operands[role.index()]
            .as_ref()
            .ok_or_else(|| format!("{name}: no {} operand", role.name()))?;
        let spec = manifest.tensors[operand.tensor]
            .scope_spec()
            .map_err(|error| format!("{name}: {error}"))?;
        owned.push((operand.tensor, extents[i].as_slice(), spec));
    }
    let mut requests = Vec::with_capacity(2);
    for (i, (tensor, extent, spec)) in owned.iter().enumerate() {
        let request = TensorRequest::new(tensor, extent, spec);
        requests.push(match storage[i].as_deref() {
            Some(order) => request.with_layout(order),
            None => request,
        });
    }
    let operands = generate_operands(&requests, base_seed, exec, DEFAULT_CHUNK_ELEMS)
        .map_err(|error| error.to_string())?;
    let at = [operands.array_index(0), operands.array_index(1)];
    Ok((operands.into_arrays(), at))
}

/// The k-points of a call's metadata from `--call name=k, ...`: a name the
/// row's realization does not give its metadata is refused, and a name not
/// given is the Gamma point.  Whether the k-points are of the mesh and
/// conserve momentum is checked where the operands are made.
pub fn metadata(row: &Row, given: &[(String, u64)]) -> Result<Vec<u64>, String> {
    let Some(Realization::Realized(realized)) = row.realization.as_ref() else {
        return match given.first() {
            Some((name, _)) => Err(format!(
                "--call {name}: {} takes no call metadata",
                row.name()
            )),
            None => Ok(Vec::new()),
        };
    };
    for (name, _) in given {
        if !realized.metadata.contains(&name.as_str()) {
            return Err(format!(
                "--call {name}: not a name of the call's metadata of {} ({})",
                row.name(),
                realized.metadata.join(",")
            ));
        }
    }
    Ok(realized
        .metadata
        .iter()
        .map(|name| {
            given
                .iter()
                .find(|(given, _)| given.as_str() == *name)
                .map_or(0, |(_, k)| *k)
        })
        .collect())
}

/// The placeholder extents of a manifest-driven `Case`: the extents live in
/// the `Sized` layouts, not in the `Case`.
static NONE_EXTENTS: Extents = Extents { o: 0, v: 0, k: 0.0 };

pub(super) fn case_of(name: &'static str, equation: Equation) -> Case {
    Case {
        name,
        group: "",
        c: equation.c,
        a: equation.a,
        b: equation.b,
        extents: &NONE_EXTENTS,
        family: Family::Spatial,
        doms: &[],
    }
}

pub(super) fn plan_case(plan: &SitePlan) -> Case {
    case_of(plan.name, plan.equation)
}

pub(super) fn row_case(row: &Row) -> Case {
    case_of(row.name, row.equation)
}

type PermutedRole = (Vec<i64>, Vec<i64>, Vec<char>);

/// The `Sized` of a call. Canonical extents are C, A, B in equation order;
/// `LayoutOrder` then permutes each role's labels, extents and strides together.
fn sized(
    plan: &SitePlan,
    extents: [&[u64]; 3],
    order: Option<&LayoutOrder>,
) -> Result<Sized, String> {
    let [c, a, b] = extents;
    let case = plan_case(plan);
    let default;
    let order = match order {
        Some(order) => order,
        None => {
            default = base_order(&case);
            &default
        }
    };
    if !order.is_valid(&case) {
        return Err(format!(
            "{}: layout is not a per-operand permutation",
            plan.name
        ));
    }

    // Global labels stay in the plan's order for MAC/GEMM derivation.
    let mut labels: Vec<char> = Vec::new();
    let mut sizes: Vec<i64> = Vec::new();
    let roles = [
        plan.equation.text(Role::C),
        plan.equation.text(Role::A),
        plan.equation.text(Role::B),
    ];
    for (text, extents) in roles.into_iter().zip([c, a, b]) {
        for (label, &extent) in text.chars().zip(extents) {
            if !labels.contains(&label) {
                labels.push(label);
                sizes.push(i64::try_from(extent).map_err(|_| {
                    format!("{}: extent {extent} of {label} does not fit i64", plan.name)
                })?);
            }
        }
    }
    let permuted = |role: Role, canonical: &[u64]| -> Result<PermutedRole, String> {
        let positions = match role {
            Role::A => &order.a,
            Role::B => &order.b,
            Role::C => &order.c,
        };
        let mut shape = Vec::with_capacity(positions.len());
        let mut indices = Vec::with_capacity(positions.len());
        let mut text = Vec::with_capacity(positions.len());
        for &axis in positions {
            let label =
                plan.equation.text(role).chars().nth(axis).ok_or_else(|| {
                    format!("{}: layout axis is outside {}", plan.name, role.name())
                })?;
            let extent = canonical.get(axis).ok_or_else(|| {
                format!(
                    "{}: layout axis has no extent for {}",
                    plan.name,
                    role.name()
                )
            })?;
            shape.push(i64::try_from(*extent).map_err(|_| {
                format!("{}: extent {extent} of {label} does not fit i64", plan.name)
            })?);
            indices.push(label as i64);
            text.push(label);
        }
        Ok((shape, indices, text))
    };
    let (shape_a, idx_a, _text_a) = permuted(Role::A, a)?;
    let (shape_b, idx_b, _text_b) = permuted(Role::B, b)?;
    let (shape_c, idx_c, _text_c) = permuted(Role::C, c)?;
    #[cfg(feature = "tblis")]
    let (labels_a, labels_b, labels_c) = (
        _text_a.iter().collect::<String>(),
        _text_b.iter().collect::<String>(),
        _text_c.iter().collect::<String>(),
    );
    Ok(Sized {
        case,
        layout: None,
        #[cfg(feature = "tblis")]
        labels_a,
        #[cfg(feature = "tblis")]
        labels_b,
        #[cfg(feature = "tblis")]
        labels_c,
        labels,
        extents: sizes,
        la: Layout::col_major(&shape_a),
        lb: Layout::col_major(&shape_b),
        lc: Layout::col_major(&shape_c),
        idx_a,
        idx_b,
        idx_c,
    })
}

/// The declared base cell of a row, for the standard census.
pub(super) fn declared(row: &Row) -> crate::corpus::Declared {
    let case = row_case(row);
    let order = crate::layout::LayoutOrder::base(&case);
    crate::corpus::Declared::new(case, order)
}

/// A diagnostic cell, distinct from the published L1 cell even at reference
/// extents. Only a resolved order contributes an actual layout tag.
pub(super) fn declared_control(
    row: &Row,
    control: &super::control::Control,
    order: Option<&crate::layout::LayoutOrder>,
) -> crate::corpus::Declared {
    let case = row_case(row);
    let tag = control.layout_evidence(order, &case);
    let control_id = control.id(order, &case);
    // INVARIANT: an unresolved diagnostic is blocked and never reaches an engine;
    // this placeholder exists only because DeclaredCase carries a required order.
    let order = order.cloned().unwrap_or_else(|| base_order(&case));
    let mut declared = crate::corpus::Declared::new(case, order).identified(format!(
        "{}@{}",
        row.name(),
        control_id
    ));
    declared.layout = Some(tag);
    declared
}

/// Whether what was loaded or generated is what the labels call for.
fn check_lengths<T>(
    name: &str,
    sized: &Sized,
    arrays: &[Vec<T>],
    at: [usize; 2],
    recorded: Option<&[T]>,
) -> Result<(), String> {
    for (what, got, wanted) in [
        ("A", arrays[at[0]].len(), sized.elems_a()),
        ("B", arrays[at[1]].len(), sized.elems_b()),
    ] {
        if got != wanted {
            return Err(format!(
                "{name}: operand {what} holds {got} elements, its labels {wanted}"
            ));
        }
    }
    if let Some(recorded) = recorded {
        if recorded.len() != sized.elems_c() {
            return Err(format!(
                "{name}: the recorded output holds {} elements, the output's labels {}",
                recorded.len(),
                sized.elems_c()
            ));
        }
    }
    Ok(())
}

/// Whether a role is read conjugated: its operand's `view: "conj"`.
fn conj(role: Role, row: &Row) -> bool {
    row.operands[role.index()]
        .as_ref()
        .is_some_and(|operand| operand.view == Some(View::Conj))
}

/// Whether every input of a call is a float64 tensor of an exactly-real
/// scope: the row then runs in the real type, end to end.  A float64 tensor
/// among complex128 operands is read as the real elements of the complex
/// type instead.
pub fn all_real(manifest: &SeedManifest, plan: &SitePlan) -> bool {
    [Role::A, Role::B].into_iter().all(|role| {
        plan.operands[role.index()].as_ref().is_some_and(|operand| {
            let tensor = &manifest.tensors[operand.tensor];
            tensor.storage_dtype == Some(DType::F64) && tensor.structure == Structure::ExactlyReal
        })
    })
}

fn planner_route<T: BenchElem>(
    sized: &Sized,
    conj_a: bool,
    conj_b: bool,
) -> Result<String, String> {
    let op = |conj: bool| {
        if conj {
            Op::Conjugate
        } else {
            Op::Identity
        }
    };
    let problem =
        problem_with::<T>(sized, op(conj_a), op(conj_b)).map_err(|error| error.to_string())?;
    let plan = Plan::<T>::new(&problem, &crate::knobs::get().config())
        .map_err(|error| error.to_string())?;
    let report = plan.report();
    Ok(match &report.packed {
        Some(packed) => format!(
            "packed:{}:{}x{}:{}",
            packed.family_id,
            packed.mr,
            packed.nr,
            if packed.swapped { "BA" } else { "AB" }
        ),
        None => report.algorithm.name().to_string(),
    })
}

/// Whether this library plans the call with the declared conjugate views.
pub(super) fn conjugate_view_plans<T: BenchElem>(
    sized: &Sized,
    conj_a: bool,
    conj_b: bool,
) -> Result<(), String> {
    planner_route::<T>(sized, conj_a, conj_b).map(|_| ())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RouteEvidence {
    pub base: String,
    pub selected: String,
    pub changed: bool,
}

impl RouteEvidence {
    pub(super) fn note_for(&self, engine: &str) -> String {
        if engine == "plan" {
            format!(
                "planner_route_base={}; planner_route_selected={}; planner_route_changed={}",
                self.base, self.selected, self.changed
            )
        } else {
            "planner_route_base=not_applicable; planner_route_selected=not_applicable; planner_route_changed=not_applicable".to_string()
        }
    }
}

/// Plan the same extents at base and selected layouts, outside any timed call.
pub(super) fn route_evidence<T: BenchElem>(
    plan: &SitePlan,
    order: &LayoutOrder,
    conj_a: bool,
    conj_b: bool,
) -> Result<RouteEvidence, String> {
    let extents = [Role::C, Role::A, Role::B].map(|role| plan.extents(role));
    let [c, a, b] = &extents;
    let selected = sized(plan, [c, a, b], Some(order))?;
    let base_order = base_order(&plan_case(plan));
    let base = sized(plan, [c, a, b], Some(&base_order))?;
    let base_route = planner_route::<T>(&base, conj_a, conj_b)?;
    let selected_route = planner_route::<T>(&selected, conj_a, conj_b)?;
    Ok(RouteEvidence {
        changed: base_route != selected_route,
        base: base_route,
        selected: selected_route,
    })
}

#[cfg(test)]
mod tests;
