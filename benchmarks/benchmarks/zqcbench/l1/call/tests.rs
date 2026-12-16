//! The shape a call is given: its labels, extents, layouts, GEMM sides and
//! rounding allowance.

use num_complex::Complex;
use tcontract::api::Op;
use tcontract_bench::seed::manifest::{
    Equation, PlannedOperand, Role, SeedManifest, SitePlan, View,
};
use tcontract_exec::Exec;

use super::{gemm, sized, Call, Source, L2, ROUNDING_FACTOR};
use crate::engines::problem_with;

/// Runs `f` with an `Exec` of one thread.
fn with_exec<R>(f: impl FnOnce(&mut Exec<'_>) -> R) -> R {
    tcontract_bench::threads::BenchThreads::new(1, |_| ()).with_exec(|exec, _| f(exec))
}

/// The manifest's own GEMM sides of a row.
fn sides(row: &tcontract_bench::seed::manifest::Row) -> (u64, u64, u64, u64) {
    (row.gemm.m, row.gemm.n, row.gemm.k, row.gemm.batch)
}

/// The `Sized` of a plan at its own extents, as `recorded` and `seeded`
/// build it.
fn sized_of(name: &str, plan: &SitePlan, b_order: Option<&[usize]>) -> crate::corpus::Sized {
    let extents = [Role::C, Role::A, Role::B].map(|role| plan.extents(role));
    let [c, a, b] = &extents;
    sized(name, plan, [c, a, b], b_order)
}

fn operand(tensor: &str, view: Option<View>, extents: &[u64]) -> Option<PlannedOperand> {
    Some(PlannedOperand {
        tensor: tensor.to_string(),
        view,
        extents: extents.to_vec(),
    })
}

/// `rPiu,rPiv->uv`: an alias row that reads B conjugated, as
/// `pbc_r_ri_gdf_hf_corpus/exchange.matrix`.
fn alias_plan() -> SitePlan {
    SitePlan {
        equation: Equation::parse("rPiu,rPiv->uv").expect("a well-formed equation"),
        labels: Vec::new(),
        operands: [
            operand("p_iu", None, &[27, 168, 4, 58]),
            operand("p_iu", Some(View::Conj), &[27, 168, 4, 58]),
            operand("k_matrix", None, &[58, 58]),
        ],
    }
}

#[test]
fn every_call_that_plans_has_the_manifest_s_sides_and_macs() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let (mut planned, mut refused) = (0, 0);
    for (index, row) in manifest.rows.iter().enumerate() {
        let site = manifest.canonical_site(index);
        {
            let Ok(plan) = manifest.plan(&site) else {
                refused += 1;
                continue;
            };
            planned += 1;
            let sized = sized_of(&site.name(row), &plan, None);
            assert_eq!(gemm(&sized), sides(row), "{}", site.name(row));
            assert_eq!(sized.macs(), row.gemm.macs(), "{}", site.name(row));
            // What an engine is given describes the call: every label of
            // every operand has an axis, the output's among them.
            problem_with::<Complex<f64>>(&sized, Op::Identity, Op::Identity)
                .unwrap_or_else(|error| panic!("{}: {error}", site.name(row)));
        }
    }
    assert_eq!((planned, refused), (68, 2));
}

/// The plan of a row of the manifest that plans at the reference extents.
fn plan_of(row_name: &str) -> (SitePlan, usize) {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let index = manifest
        .rows
        .iter()
        .position(|row| row.name() == row_name)
        .expect("a row of the manifest");
    let plan = manifest
        .plan(&manifest.canonical_site(index))
        .expect("a row that plans at the reference extents");
    (plan, index)
}

#[test]
fn an_output_that_names_no_tensor_has_the_extents_of_its_labels() {
    // Most rows name no tensor for their output: its shape is its labels'.
    // (`o` is 50 and `v` 302 on this system.)
    let (plan, _) = plan_of("cd_x2camf_eom_ccsd_corpus/sigma1.wovvo");
    assert_eq!(plan.equation.text(Role::C), "ia");
    assert!(plan.operands[Role::C.index()].is_none());
    assert_eq!(plan.extents(Role::C), [50, 302]);
    let sized = sized_of("sigma1.wovvo", &plan, None);
    assert_eq!(sized.elems_c(), 50 * 302);
    assert_eq!(sized.lc.extents(), [50, 302]);
    assert_eq!(sized.idx_c.len(), 2);
    problem_with::<Complex<f64>>(&sized, Op::Identity, Op::Identity)
        .expect("the engines take the call");

    // A scalar output has no axis and one element.
    let (plan, _) = plan_of("cd_x2camf_ccsd_corpus/energy.tau_oovv");
    assert_eq!(plan.equation.text(Role::C), "");
    assert!(plan.operands[Role::C.index()].is_none());
    assert!(plan.extents(Role::C).is_empty());
    let sized = sized_of("energy.tau_oovv", &plan, None);
    assert_eq!(sized.elems_c(), 1);
    problem_with::<Complex<f64>>(&sized, Op::Identity, Op::Identity)
        .expect("the engines take the call");
}

#[test]
fn a_label_takes_the_extent_of_its_first_role_with_the_output_first() {
    let sized = sized_of("alias", &alias_plan(), None);
    assert_eq!(sized.labels.iter().collect::<String>(), "uvrPi");
    assert_eq!(sized.extents, vec![58, 58, 27, 168, 4]);
    assert_eq!(sized.macs(), 27 * 168 * 4 * 58 * 58);
    assert_eq!(gemm(&sized), (58, 58, 27 * 168 * 4, 1));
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
    let plan = SitePlan {
        equation: Equation::parse("ruv,rvu->").expect("a well-formed equation"),
        labels: Vec::new(),
        operands: [
            operand("density_r", None, &[27, 58, 58]),
            operand("j_matrix", None, &[27, 58, 58]),
            None,
        ],
    };
    let sized = sized_of("scalar", &plan, None);
    assert!(sized.lc.extents().is_empty());
    assert!(sized.idx_c.is_empty());
    assert_eq!(sized.elems_c(), 1);
    assert_eq!(sized.macs(), 27 * 58 * 58);
    assert_eq!(gemm(&sized), (1, 1, 27 * 58 * 58, 1));
}

#[test]
fn a_reversed_b_has_its_first_axis_contiguous_and_leaves_a_alone() {
    let order = L2::b_order(4);
    assert_eq!(order, vec![3, 2, 1, 0]);
    let plain = sized_of("plain", &alias_plan(), None);
    let reversed = sized_of("reversed", &alias_plan(), Some(&order));
    assert_eq!(reversed.la.strides(), plain.la.strides());
    assert_eq!(reversed.lb.strides(), &[1, 27, 27 * 168, 27 * 168 * 4]);
    assert_eq!(reversed.elems_b(), 27 * 168 * 4 * 58);
    assert_eq!(reversed.macs(), plain.macs());
    assert_eq!(gemm(&reversed), gemm(&plain));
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
    let plan = SitePlan {
        equation: Equation::parse("ij,j->i").expect("a well-formed equation"),
        labels: Vec::new(),
        operands: [
            operand("a", None, &[2, 2]),
            operand("b", None, &[2]),
            operand("c", None, &[2]),
        ],
    };
    let call = Call::<f64> {
        name: "bound".to_string(),
        source: Source::Seeded,
        sized: sized_of("bound", &plan, None),
        arrays: vec![vec![1.0, 1.0, 1.0, -1.0], vec![1.0, 1.0]],
        a: 0,
        b: 1,
        conj_b: false,
        recorded: None,
        provenance: "measured_reference",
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
