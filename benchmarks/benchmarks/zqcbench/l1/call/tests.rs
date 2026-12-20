//! The shape a call is given: its labels, extents, layouts, GEMM sides and
//! rounding allowance.

use num_complex::Complex;
use tcontract::api::Op;
use tcontract_bench::seed::manifest::{
    Equation, Gemm, LabelRole, Numbers, PlannedOperand, Role, SeedManifest, SitePlan, View,
};
use tcontract_exec::Exec;

use super::{sized, Call, Source, L2, ROUNDING_FACTOR};
use crate::engines::problem_with;

/// Runs `f` with an `Exec` of one thread.
fn with_exec<R>(f: impl FnOnce(&mut Exec<'_>) -> R) -> R {
    tcontract_bench::threads::BenchThreads::new(1, |_| ()).with_exec(|exec, _| f(exec))
}

/// The manifest's own GEMM sides of a row.
fn sides(row: &tcontract_bench::seed::manifest::Row) -> Gemm {
    row.numbers.gemm
}

/// The `Sized` of a plan at its own extents, as `seeded` builds it.
fn sized_of(plan: &SitePlan, b_order: Option<&[usize]>) -> crate::corpus::Sized {
    let extents = [Role::C, Role::A, Role::B].map(|role| plan.extents(role));
    let [c, a, b] = &extents;
    sized(plan, [c, a, b], b_order)
}

fn operand(tensor: &'static str, view: Option<View>, extents: &[u64]) -> Option<PlannedOperand> {
    Some(PlannedOperand {
        tensor,
        view,
        extents: extents.to_vec(),
    })
}

/// A plan of a synthetic equation: its labels take the extent of the first
/// operand that carries them.
fn plan_of(
    name: &'static str,
    equation: Equation,
    operands: [Option<PlannedOperand>; 3],
) -> SitePlan {
    let mut labels: Vec<(char, u64)> = Vec::new();
    for role in [Role::C, Role::A, Role::B] {
        let Some(operand) = &operands[role.index()] else {
            continue;
        };
        for (label, extent) in equation.text(role).chars().zip(&operand.extents) {
            if !labels.iter().any(|&(seen, _)| seen == label) {
                labels.push((label, *extent));
            }
        }
    }
    let numbers = Numbers::of(&equation, &labels).expect("the plan's numbers");
    SitePlan {
        name,
        equation,
        labels,
        operands,
        numbers,
    }
}

/// `rPiu,rPiv->uv`: an alias row that reads B conjugated, as
/// `pbc_r_ri_gdf_hf_corpus/exchange.matrix`.
fn alias_plan() -> SitePlan {
    plan_of(
        "alias",
        Equation::split("rPiu,rPiv->uv").expect("a well-formed equation"),
        [
            operand("p_iu", None, &[27, 168, 4, 58]),
            operand("p_iu", Some(View::Conj), &[27, 168, 4, 58]),
            operand("k_matrix", None, &[58, 58]),
        ],
    )
}

#[test]
fn every_call_that_plans_has_the_manifest_s_sides_and_macs() {
    let manifest = SeedManifest::corpus();
    let (mut planned, mut refused) = (0, 0);
    for (index, row) in manifest.rows.iter().enumerate() {
        let name = row.name();
        let Ok(plan) = manifest.plan(index) else {
            refused += 1;
            continue;
        };
        planned += 1;
        let sized = sized_of(&plan, None);
        assert_eq!(sized.gemm(), sides(row), "{name}");
        assert_eq!(sized.macs(), row.numbers.macs, "{name}");
        // What an engine is given describes the call: every label of
        // every operand has an axis, the output's among them.
        problem_with::<Complex<f64>>(&sized, Op::Identity, Op::Identity)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
    }
    assert_eq!((planned, refused), (68, 2));
}

/// The plan of a row of the manifest that plans at the reference extents.
fn manifest_plan(row_name: &str) -> (SitePlan, usize) {
    let manifest = SeedManifest::corpus();
    let index = manifest
        .rows
        .iter()
        .position(|row| row.name() == row_name)
        .expect("a row of the manifest");
    let plan = manifest
        .plan(index)
        .expect("a row that plans at the reference extents");
    (plan, index)
}

#[test]
fn an_output_that_names_no_tensor_has_the_extents_of_its_labels() {
    // Most rows name no tensor for their output: its shape is its labels'.
    // (`o` is 50 and `v` 302 on this system.)
    let (plan, _) = manifest_plan("cd_x2camf_eom_ccsd_corpus/sigma1.wovvo");
    assert_eq!(plan.equation.text(Role::C), "ia");
    assert!(plan.operands[Role::C.index()].is_none());
    assert_eq!(plan.extents(Role::C), [50, 302]);
    let sized = sized_of(&plan, None);
    assert_eq!(sized.elems_c(), 50 * 302);
    assert_eq!(sized.lc.extents(), [50, 302]);
    assert_eq!(sized.idx_c.len(), 2);
    problem_with::<Complex<f64>>(&sized, Op::Identity, Op::Identity)
        .expect("the engines take the call");

    // A scalar output has no axis and one element.
    let (plan, _) = manifest_plan("cd_x2camf_ccsd_corpus/energy.tau_oovv");
    assert_eq!(plan.equation.text(Role::C), "");
    assert!(plan.operands[Role::C.index()].is_none());
    assert!(plan.extents(Role::C).is_empty());
    let sized = sized_of(&plan, None);
    assert_eq!(sized.elems_c(), 1);
    problem_with::<Complex<f64>>(&sized, Op::Identity, Op::Identity)
        .expect("the engines take the call");
}

#[test]
fn a_label_takes_the_extent_of_its_first_role_with_the_output_first() {
    let sized = sized_of(&alias_plan(), None);
    assert_eq!(sized.labels.iter().collect::<String>(), "uvrPi");
    assert_eq!(sized.extents, vec![58, 58, 27, 168, 4]);
    assert_eq!(sized.macs(), 27 * 168 * 4 * 58 * 58);
    assert_eq!(
        sized.gemm(),
        Gemm {
            m: 58,
            n: 58,
            k: 27 * 168 * 4,
            batch: 1
        }
    );
    assert_eq!(sized.elems_a(), 27 * 168 * 4 * 58);
    assert_eq!(sized.elems_c(), 58 * 58);
    // Row-major, in the order of the equation's labels: the last is contiguous.
    assert_eq!(sized.la.strides(), &[168 * 4 * 58, 4 * 58, 58, 1]);
    assert_eq!(sized.lb.strides(), sized.la.strides());
    assert_eq!(sized.lc.strides(), &[58, 1]);
    assert_eq!(
        sized.idx_a,
        vec![b'r' as i64, b'P' as i64, b'i' as i64, b'u' as i64]
    );
    assert_eq!(sized.idx_c, vec![b'u' as i64, b'v' as i64]);
}

#[test]
fn a_scalar_output_is_one_element_and_every_label_is_contracted() {
    let plan = plan_of(
        "scalar",
        Equation::split("ruv,rvu->").expect("a well-formed equation"),
        [
            operand("density_r", None, &[27, 58, 58]),
            operand("j_matrix", None, &[27, 58, 58]),
            None,
        ],
    );
    let sized = sized_of(&plan, None);
    assert!(sized.lc.extents().is_empty());
    assert!(sized.idx_c.is_empty());
    assert_eq!(sized.elems_c(), 1);
    assert_eq!(sized.macs(), 27 * 58 * 58);
    assert_eq!(
        sized.gemm(),
        Gemm {
            m: 1,
            n: 1,
            k: 27 * 58 * 58,
            batch: 1
        }
    );
}

#[test]
fn a_reversed_b_has_its_first_axis_contiguous_and_leaves_a_alone() {
    let order = L2::b_order(4);
    assert_eq!(order, vec![3, 2, 1, 0]);
    let plain = sized_of(&alias_plan(), None);
    let reversed = sized_of(&alias_plan(), Some(&order));
    assert_eq!(reversed.la.strides(), plain.la.strides());
    assert_eq!(reversed.lb.strides(), &[1, 27, 27 * 168, 27 * 168 * 4]);
    assert_eq!(reversed.elems_b(), 27 * 168 * 4 * 58);
    assert_eq!(reversed.macs(), plain.macs());
    assert_eq!(reversed.gemm(), plain.gemm());
}

#[test]
fn a_scaled_extent_is_rounded_and_keeps_at_least_one() {
    let l2 = L2 {
        factor: 0.5,
        reverse_b: true,
    };
    assert_eq!(l2.of(27), 14);
    assert_eq!(l2.of(58), 29);
    assert_eq!(l2.of(3), 2);
    assert_eq!(l2.of(1), 1);
}

#[test]
fn the_rounding_allowance_is_the_textbook_bound_over_the_moduli() {
    let plan = plan_of(
        "bound",
        Equation::split("ij,j->i").expect("a well-formed equation"),
        [
            operand("a", None, &[2, 2]),
            operand("b", None, &[2]),
            operand("c", None, &[2]),
        ],
    );
    let call = Call::<f64> {
        name: "bound".to_string(),
        source: Source::Seeded,
        sized: sized_of(&plan, None),
        arrays: vec![vec![1.0, 1.0, 1.0, -1.0], vec![1.0, 1.0]],
        a: 0,
        b: 1,
        conj_a: false,
        conj_b: false,
        recorded: None,
        bytes: 6 * 8,
        allowance: None,
        generation: None,
    };
    let call =
        with_exec(|exec| call.with_rounding_bound(exec)).expect("the planner takes the call");
    let allowance = call.allowance.expect("the allowance was evaluated");
    // Both rows sum to moduli of 2 (the second row cancels to 0), over a
    // depth of 2: `gamma_6 * ROUNDING_FACTOR * 2`.
    let u = f64::EPSILON / 2.0;
    let textbook = 6.0 * u / (1.0 - 6.0 * u) * ROUNDING_FACTOR * 2.0;
    assert_eq!(allowance.len(), 2);
    for allowance in allowance {
        assert!(
            (allowance - textbook).abs() < 1e-15,
            "{allowance} against {textbook}"
        );
    }
}

#[test]
fn every_case_borrows_the_static_text() {
    let manifest = SeedManifest::corpus();
    for row in &manifest.rows {
        let reference = &manifest.systems[&row.system];
        let plan = row
            .at(|domain| reference.get(domain).copied())
            .expect("a row plans at its reference extents");
        let sized = sized_of(&plan, None);
        let name = row.name();
        assert_eq!(sized.case.name, name);
        assert_eq!(sized.case.name.as_ptr(), name.as_ptr(), "{name}");
        assert_eq!(sized.case.a, row.equation.a);
        assert_eq!(sized.case.a.as_ptr(), row.equation.a.as_ptr(), "{name}");
        assert_eq!(sized.case.b, row.equation.b);
        assert_eq!(sized.case.b.as_ptr(), row.equation.b.as_ptr(), "{name}");
        assert_eq!(sized.case.c, row.equation.c);
        assert_eq!(sized.case.c.as_ptr(), row.equation.c.as_ptr(), "{name}");
    }
}

#[test]
fn a_labels_role_and_the_sides_are_the_derive_roles() {
    let equation = Equation::split("abex,bcx->acx").expect("a well-formed equation");
    assert_eq!(LabelRole::of('a', &equation), LabelRole::M);
    assert_eq!(LabelRole::of('b', &equation), LabelRole::K);
    assert_eq!(LabelRole::of('c', &equation), LabelRole::N);
    assert_eq!(LabelRole::of('x', &equation), LabelRole::Batch);
    assert_eq!(LabelRole::of('e', &equation), LabelRole::Summed);
    let labels = [('a', 2), ('b', 3), ('c', 5), ('x', 7), ('e', 11)];
    let gemm = Gemm::of(&equation, &labels).expect("the sides");
    assert_eq!(
        gemm,
        Gemm {
            m: 2,
            n: 5,
            k: 3,
            batch: 7
        }
    );
    let numbers = Numbers::of(&equation, &labels).expect("the numbers");
    assert_eq!(numbers.gemm, gemm);
    assert_eq!(numbers.macs, 2 * 3 * 5 * 7 * 11);
    assert_eq!(
        numbers.operand_bytes,
        [2 * 3 * 11 * 7 * 16, 3 * 5 * 7 * 16, 2 * 5 * 7 * 16]
    );
    // A scalar output has no C: A and B's common labels are K; a label of
    // one operand only is summed inside it and on no side.
    let scalar = Equation::split("abx,bx->").expect("a scalar equation");
    assert_eq!(LabelRole::of('a', &scalar), LabelRole::Summed);
    assert_eq!(LabelRole::of('b', &scalar), LabelRole::K);
    assert_eq!(LabelRole::of('x', &scalar), LabelRole::K);
    let labels = [('a', 2), ('b', 3), ('x', 7)];
    let gemm = Gemm::of(&scalar, &labels).expect("scalar sides");
    assert_eq!(
        gemm,
        Gemm {
            m: 1,
            n: 1,
            k: 21,
            batch: 1
        }
    );
    let numbers = Numbers::of(&scalar, &labels).expect("scalar numbers");
    assert_eq!(numbers.gemm, gemm);
    assert_eq!(numbers.macs, 2 * 3 * 7);
    assert_eq!(numbers.operand_bytes, [2 * 3 * 7 * 16, 3 * 7 * 16, 16]);
}

#[test]
fn sized_sides_are_the_derive_roles() {
    let sized = sized_of(&alias_plan(), None);
    let gemm = Gemm::of(
        &Equation::split("rPiu,rPiv->uv").expect("a well-formed equation"),
        &sized
            .labels
            .iter()
            .copied()
            .zip(sized.extents.iter().map(|&n| n as u64))
            .collect::<Vec<_>>(),
    )
    .expect("the sides");
    assert_eq!(sized.gemm(), gemm);
    assert_eq!(sized.mnk(), (gemm.m, gemm.n, gemm.k));
}
