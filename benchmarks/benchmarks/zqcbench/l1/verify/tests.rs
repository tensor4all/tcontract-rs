//! The outputs of a call's arms that [`super::measure`] keeps: one per arm,
//! in the order the arms ran, each what its arm writes when it runs alone,
//! and the first of them what the rest are compared with.

use std::collections::BTreeMap;
use std::process::ExitCode;

use num_complex::Complex;
use tcontract_bench::seed::manifest::{Realization, SeedManifest, View};
use tcontract_bench::seed::solver::{self, Difference, ExtentTarget};
use tcontract_exec::Exec;

use super::super::call::{self, Source};
use super::{agreement, measure, Agreement, TOLERANCE};
use crate::engines::distance;
use crate::Options as BenchOptions;

/// The engines this binary has, in their declared order.
const ENGINES: &[&str] = crate::ENGINE_ORDER;

/// Runs `f` with an `Exec` of one thread.
fn with_exec<R>(f: impl FnOnce(&mut Exec<'_>) -> R) -> R {
    tcontract_bench::threads::BenchThreads::new(1, |_| ()).with_exec(|exec, _| f(exec))
}

/// One execution of each of `engines`, in the order a rotation by `rotate`
/// gives.
fn options(engines: &[&str], rotate: usize) -> BenchOptions {
    BenchOptions {
        size_mib: 0.0,
        n_spec: String::new(),
        reps: 1,
        prime_ms: 0,
        dtypes: Vec::new(),
        case_filter: None,
        families: Vec::new(),
        engines: engines.iter().map(|engine| engine.to_string()).collect(),
        rotate,
        statistic: crate::Statistic::Best,
        regime: "zqcbench-seed-test".to_string(),
        batch: "1".to_string(),
        csv: None,
        census_csv: None,
        stress: crate::corpus::Stress::None,
        permute: crate::corpus::Permute::None,
    }
}

/// A seeded call of a small row, with its rounding allowance evaluated.
fn seeded() -> call::Call<Complex<f64>> {
    let manifest = SeedManifest::corpus();
    let index = manifest
        .rows
        .iter()
        .position(|row| row.name() == "pbc_r_ri_gdf_hf_corpus/coulomb.matrix")
        .expect("a row of the manifest");
    let row = &manifest.rows[index];
    let plan = manifest
        .plan(index)
        .expect("a row that plans at the reference extents");
    let name = call::call_name(row, &[]);
    let made = with_exec(|exec| {
        call::seeded::<Complex<f64>>(
            manifest,
            manifest.base_seed_default,
            call::CallSpec {
                row,
                plan: &plan,
                metadata: &[],
                name: &name,
            },
            exec,
            None,
        )
    })
    .and_then(|call| with_exec(|exec| call.with_rounding_bound(exec)));
    let call = made.expect("the call is made");
    assert_eq!(call.source, Source::Seeded);
    call
}

/// The engines of what a run kept, in order.
fn kept<T>(measured: &crate::engines::Measured<T>) -> Vec<&str> {
    measured
        .outputs
        .iter()
        .map(|(engine, _)| engine.as_str())
        .collect()
}

#[test]
fn a_kept_output_is_what_its_arm_writes_when_it_runs_alone() {
    let call = seeded();
    let both = with_exec(|exec| measure(&call, &options(ENGINES, 0), exec));
    assert_eq!(kept(&both), ENGINES);
    assert_eq!(both.outputs.len(), both.rows.len());
    for (engine, output) in &both.outputs {
        let alone = with_exec(|exec| measure(&call, &options(&[engine], 0), exec));
        assert_eq!(kept(&alone), [engine.as_str()]);
        assert_eq!(alone.agreement.len(), 0, "one arm alone compares nothing");
        assert_eq!(alone.outputs[0].1.len(), call.sized.elems_c());
        assert_eq!(
            alone.outputs[0].1, *output,
            "{engine}: the output kept with the other arms is not what it writes alone"
        );
    }
}

#[test]
fn the_first_arm_run_is_what_the_rest_are_compared_with() {
    let call = seeded();
    let allowance = call.allowance.as_deref();
    let declared = with_exec(|exec| measure(&call, &options(ENGINES, 0), exec));
    for (engine, output) in &declared.outputs {
        let apart = distance(output, &declared.outputs[0].1, allowance);
        let reported = declared
            .agreement
            .iter()
            .find(|(other, _)| other == engine)
            .map(|(_, apart)| apart.relative);
        if engine == &declared.outputs[0].0 {
            assert_eq!(reported, None, "the first arm is not compared with itself");
        } else {
            assert_eq!(reported, Some(apart.relative));
            assert!(apart.relative <= TOLERANCE, "{engine}: {apart:?}");
        }
    }

    // The other order: the last arm of each order keeps the buffer it wrote,
    // and neither order changes what an arm's output is.
    if ENGINES.len() < 2 {
        return;
    }
    let rotated = with_exec(|exec| measure(&call, &options(ENGINES, 1), exec));
    let order = options(ENGINES, 1).exec_order();
    assert_eq!(kept(&rotated), order);
    for (engine, output) in &rotated.outputs {
        let declared = &declared
            .outputs
            .iter()
            .find(|(other, _)| other == engine)
            .expect("an arm of the declared order")
            .1;
        assert_eq!(
            output, declared,
            "{engine}: its output depends on the order"
        );
    }
    let compared = rotated
        .agreement
        .iter()
        .map(|(engine, _)| engine.as_str())
        .collect::<Vec<_>>();
    assert_eq!(compared, order[1..]);
    assert_eq!(
        rotated.agreement[0].1.relative,
        distance(&rotated.outputs[1].1, &rotated.outputs[0].1, allowance).relative
    );
}

/// An array of the record, `[re, im, ...]`, as the engines take it.
fn values(held: &[f64]) -> Vec<Complex<f64>> {
    assert_eq!(held.len() % 2, 0, "[re, im, ...]");
    held.chunks_exact(2)
        .map(|pair| Complex::new(pair[0], pair[1]))
        .collect()
}

#[test]
fn the_engines_find_the_route_s_output_on_the_route_s_operands() {
    // The record's fixture holds the two operands of 20 captured calls and
    // what the application's route found on them: every call of every
    // realized periodic CCSD row on a small system, and one call of each (T)
    // row.  Given an operand as the route stored it, an engine must find the
    // route's output.  That is what says a realization's labels are stored
    // in the order of its equation, with the conjugate the route handed, and
    // that its equation is the contraction the route made.  The fixture is
    // the one place the harness hands an engine arrays it did not generate.
    let manifest = SeedManifest::corpus();
    // The record is read by the lib's reader
    // (`tcontract_bench::seed::record`): held to the corpus's binding, and
    // whole, before any of its systems or calls is looked at.
    let fixture = tcontract_bench::seed::record::external();
    let system_fixture = |name: &str| -> &'static tcontract_bench::seed::record::System {
        fixture
            .record
            .system(name)
            .unwrap_or_else(|| panic!("no fixture system {name}"))
    };
    let (checked, worst) = with_exec(|exec| {
        let (mut checked, mut worst) = (0usize, 0f64);
        for (name, held) in [("ccsd-nk2", 17), ("he2-112", 3)] {
            let system = system_fixture(name);
            let extents = [
                ("nk", u64::try_from(system.nk).expect("k-points")),
                ("o", system.o),
                ("v", system.v),
            ]
            .into_iter()
            .map(|(domain, extent)| (domain.to_string(), extent))
            .collect::<BTreeMap<_, _>>();
            let with_output: Vec<_> = system
                .calls
                .iter()
                .filter(|call| call.c.is_some() && call.a.is_some() && call.b.is_some())
                .collect();
            assert_eq!(with_output.len(), held, "{name}");
            for captured in with_output {
                let index = manifest
                    .rows
                    .iter()
                    .position(|row| row.name() == captured.row)
                    .unwrap_or_else(|| panic!("{}: no row of the manifest", captured.row));
                let row = &manifest.rows[index];
                let Some(Realization::Realized(realized)) = &row.realization else {
                    panic!("{} is not realized", captured.row)
                };
                let plan = manifest.rows[index]
                    .at(|d| extents.get(d).copied())
                    .unwrap_or_else(|problems| panic!("{} {}: {problems:?}", name, captured.row));
                let output = values(captured.c.as_deref().expect("an output was held"));
                let operands = [
                    values(captured.a.as_deref().expect("an operand was held")),
                    values(captured.b.as_deref().expect("an operand was held")),
                ];
                let call = format!("{}@{}", captured.row, realized.tag(&captured.metadata));
                let call = call::given(&call, &plan, operands, Some(output.clone()))
                    .and_then(|call| call.with_rounding_bound(exec))
                    .unwrap_or_else(|error| panic!("{name} {}: {error}", captured.row));
                let measured = measure(&call, &options(ENGINES, 0), exec);
                assert_eq!(kept(&measured), ENGINES, "{name} {}", captured.row);
                for (arm, (_, got)) in measured.rows.iter().zip(&measured.outputs) {
                    let apart = distance(got, &output, call.allowance.as_deref());
                    assert_eq!(
                        agreement(apart),
                        Agreement::Tight,
                        "{name} {} {}: {} ({})",
                        captured.row,
                        arm.engine,
                        arm.notes,
                        apart.apart()
                    );
                    worst = worst.max(apart.relative);
                }
                checked += 1;
            }
        }
        (checked, worst)
    });
    assert_eq!(checked, 20);
    println!(
        "{checked} captured calls with their output, {ENGINES:?}: the engines are at worst \
         {worst:.2e} from the route"
    );
    assert!(
        worst <= TOLERANCE,
        "the engines are {worst:.2e} from the route"
    );
}

#[test]
fn a_scaled_plan_uses_the_l2_extents_in_verify_and_run() {
    let manifest = SeedManifest::corpus();
    let row = manifest
        .rows
        .iter()
        .find(|row| row.name() == "pbc_r_ri_gdf_hf_corpus/coulomb.matrix")
        .expect("a row of the manifest");
    let opts = crate::l1::standard_options(&["--l2", "0.5", "--threads", "1"].map(String::from), 1);
    let reference = row
        .at(|d| manifest.systems[&row.system].get(d).copied())
        .expect("reference plan");
    let want = solver::solve(
        &reference,
        &row.labels,
        &crate::l1::control::ZQC_POLICY,
        16,
        ExtentTarget::Scale(0.5),
    )
    .expect("scaled plan")
    .plan;
    assert_ne!(want, reference);
    for registry in [true, false] {
        with_exec(|exec| {
            let selection = super::Selection::new(manifest, &opts, exec, registry);
            let selected = selection
                .calls
                .iter()
                .find(|call| call.row.name() == row.name())
                .expect("the row is selected");
            assert_eq!(selected.plan.as_ref(), Some(&want));
            let plan = selected.plan.as_ref().expect("a scaled plan");
            assert_eq!(plan.labels.len(), reference.labels.len());
            for (&(label, extent), &(seen, wanted)) in plan.labels.iter().zip(&want.labels) {
                assert_eq!(label, seen);
                assert_eq!(extent, wanted, "{label}");
            }
        });
    }
}

#[test]
fn every_arm_is_compared_with_the_recorded_output() {
    let mut call = seeded();
    let both = with_exec(|exec| measure(&call, &options(ENGINES, 0), exec));
    call.recorded = Some(both.outputs[0].1.clone());
    let compared = with_exec(|exec| measure(&call, &options(ENGINES, 0), exec));
    assert_eq!(compared.rows.len(), ENGINES.len());
    for row in &compared.rows {
        assert!(
            row.notes.contains("recorded="),
            "{}: {}",
            row.engine,
            row.notes
        );
        assert!(
            !row.notes.contains("MISMATCH"),
            "{}: {}",
            row.engine,
            row.notes
        );
    }
    // An output that is not the call's is refused, by every arm.
    let mut other = both.outputs[0].1.clone();
    other[0] += Complex::new(1.0, 0.0);
    call.recorded = Some(other);
    let refused = with_exec(|exec| measure(&call, &options(ENGINES, 0), exec));
    for row in &refused.rows {
        assert!(
            row.notes.contains("MISMATCH(recorded)"),
            "{}: {}",
            row.engine,
            row.notes
        );
    }
}

#[test]
fn every_arm_keeps_its_output_and_names_the_buffer_it_wrote() {
    // With the outputs kept: one per arm in execution order, the last of them
    // the caller's buffer itself (moved, not copied), and `written` naming,
    // for every arm, the address of the buffer it wrote: the one buffer the
    // arms share.  Into a view the caller keeps: nothing is kept, the
    // addresses are, and the view holds the last arm's output.
    let call = seeded();
    let both = with_exec(|exec| measure(&call, &options(ENGINES, 0), exec));
    let names: Vec<&str> = both
        .outputs
        .iter()
        .map(|(engine, _)| engine.as_str())
        .collect();
    assert_eq!(names, ENGINES);
    for (engine, output) in &both.outputs {
        assert_eq!(output.len(), call.sized.elems_c(), "{engine}");
    }
    let written: Vec<&str> = both
        .written
        .iter()
        .map(|(engine, _)| engine.as_str())
        .collect();
    assert_eq!(written, ENGINES);
    let last = &both.outputs[ENGINES.len() - 1].1;
    for (engine, at) in &both.written {
        assert_eq!(*at, last.as_ptr() as usize, "{engine}: the shared buffer");
    }

    let mut d = vec![Complex::new(0.0, 0.0); call.sized.elems_c()];
    let given = with_exec(|exec| {
        crate::engines::run::run_operands_into(
            &call.sized,
            &options(ENGINES, 0),
            exec,
            &call.inputs(),
            None,
            &mut d,
        )
    });
    assert!(given.outputs.is_empty());
    let ran: Vec<&str> = given.rows.iter().map(|row| row.engine.as_str()).collect();
    assert_eq!(ran, ENGINES);
    assert_eq!(given.written.len(), ENGINES.len());
    assert!(given
        .written
        .iter()
        .all(|(_, at)| *at == d.as_ptr() as usize));
    assert_eq!(d, *last, "the view holds the last arm's output");
}

/// A scaled plan is the row's own plan at the scaled extents; the L2
/// transform `with_extents` gives it for an ordinary row and a realized one,
/// up (`2.0`) as well as down (`0.5`), and refuses extents whose derived
/// numbers cannot fit 64 bits, naming the row.  The refusals stay on the
/// reference row: under a 2 GiB cap at `--l2 0.5`, `AboveCap` names the
/// reference bytes and cap though the scaled plan itself fits, a plan-only
/// row is never planned, and the registry keeps the reference shapes
/// whatever `--l2` scales.
#[test]
fn the_l2_transform_refusals_and_reference_row_blockers() {
    let manifest = SeedManifest::corpus();
    let index_of = |name: &str| {
        manifest
            .rows
            .iter()
            .position(|row| row.name() == name)
            .expect("a row of the manifest")
    };
    for name in [
        "pbc_r_ri_gdf_hf_corpus/exchange.matrix",
        "pbc_rccsd_corpus/tau.t1_outer",
    ] {
        let index = index_of(name);
        let row = &manifest.rows[index];
        let scale = |extent| ((extent as f64 * 2.0).round() as u64).max(1);
        let want = row
            .at(|d| manifest.systems[&row.system].get(d).map(|&n| scale(n)))
            .expect("the scaled plan");
        assert_eq!(
            manifest
                .plan(index)
                .expect("the reference plan")
                .with_extents(scale)
                .expect("the transformed plan"),
            want,
            "{name}"
        );
    }
    let error = manifest
        .plan(index_of("pbc_r_ri_gdf_hf_corpus/coulomb.matrix"))
        .expect("the reference plan")
        .with_extents(|_| u64::MAX)
        .expect_err("the derived numbers do not fit 64 bits");
    assert_eq!(error.len(), 1, "{error:?}");
    assert!(
        error[0].contains("pbc_r_ri_gdf_hf_corpus/coulomb.matrix") && error[0].contains("64 bits"),
        "{error:?}"
    );
    // Every row is selected (`--rows all`); the two are asserted by name.
    let opts = crate::l1::standard_options(
        &["--l2", "0.5", "--max-gib", "2", "--tiers", "1,2"].map(String::from),
        1,
    );
    let capped_index = index_of("complex_jk_response_corpus/response.coulomb.matrix");
    let plan_only_index = index_of("pbc_rccsd_corpus/t2.vvvv");
    let reference = manifest.plan(capped_index).expect("the reference plan");
    for registry in [true, false] {
        with_exec(|exec| {
            let selection = super::Selection::new(manifest, &opts, exec, registry);
            let selected = |name: &str| {
                selection
                    .calls
                    .iter()
                    .find(|call| call.row.name() == name)
                    .expect("a selected row of the case")
            };
            let capped = selected("complex_jk_response_corpus/response.coulomb.matrix");
            let scaled = capped.plan.as_ref().expect("the scaled plan");
            assert!(
                scaled.numbers.footprint as f64 / (1u64 << 30) as f64 <= opts.max_gib,
                "the scaled plan fits under the cap"
            );
            assert!(
                capped.row.numbers.footprint as f64 / (1u64 << 30) as f64 > opts.max_gib,
                "the reference footprint is above the cap"
            );
            match &capped.blocker {
                Some(super::Blocker::AboveCap { bytes, cap_gib }) => {
                    assert_eq!(*bytes, capped.row.numbers.footprint, "the reference bytes");
                    assert_eq!(*cap_gib, 2.0, "the cap");
                }
                _ => panic!("response.coulomb.matrix: not AboveCap naming the reference bytes"),
            }
            let plan_only = selected("pbc_rccsd_corpus/t2.vvvv");
            assert!(plan_only.plan.is_none(), "plan-only is never planned");
            assert!(matches!(
                plan_only.blocker,
                Some(super::Blocker::PlanOnly { .. })
            ));
            let control = capped.control.as_ref().expect("a legacy L2 call");
            assert!(control.is_legacy());
            assert_eq!(control.extent_target(), Some(ExtentTarget::Scale(0.5)));
            assert!(matches!(
                &control.layout,
                crate::l1::control::LayoutRequest::ReverseB
            ));
            // The registry keeps the reference shapes whatever `--l2`
            // scales: the capped row's is its reference plan, not the
            // L2-scaled one, and the plan-only row stays unplanned.
            if registry {
                let (shape_plan, shape_blocker) = &selection.shapes()[capped_index];
                assert_eq!(shape_plan.as_ref(), Some(&reference), "the reference plan");
                assert_ne!(shape_plan.as_ref(), Some(scaled), "not the scaled plan");
                assert!(matches!(
                    shape_blocker,
                    Some(super::Blocker::AboveCap { .. })
                ));
                let (plan_only_plan, _) = &selection.shapes()[plan_only_index];
                assert!(plan_only_plan.is_none(), "plan-only is never planned");
            }
        });
    }
}

/// `bse.coulomb` seeded at unit extents -- the A-conjugate alias row the
/// review found.  The row's own views are A conj, B direct; `conj_a`/
/// `conj_b` override the call's views when given, for the materialized
/// cases.
fn bse_coulomb_call(conj_a: Option<bool>, conj_b: Option<bool>) -> call::Call<Complex<f64>> {
    let manifest = SeedManifest::corpus();
    let index = manifest
        .rows
        .iter()
        .position(|row| row.name() == "pbc_r_ri_bse_corpus/bse.coulomb")
        .expect("a row of the manifest");
    let row = &manifest.rows[index];
    let plan = manifest
        .plan(index)
        .expect("the row plans")
        .with_extents(|_| 1)
        .expect("unit extents");
    with_exec(|exec| {
        call::seeded(
            manifest,
            manifest.base_seed_default,
            call::CallSpec {
                row,
                plan: &plan,
                metadata: &[],
                name: "bse.coulomb@unit-extents",
            },
            exec,
            None,
        )
    })
    .map(|mut call| {
        if let Some(conj_a) = conj_a {
            call.conj_a = conj_a;
        }
        if let Some(conj_b) = conj_b {
            call.conj_b = conj_b;
        }
        call
    })
    .expect("the call is made")
}

/// The engines must find conj(A)*B on the A-conjugate alias row, computed
/// here from the raw operands independently of every engine, and the plain
/// A*B must differ so the check is sensitive to the view being dropped.
#[test]
fn an_a_conjugate_alias_row_runs_conj_a_times_b() {
    let row = SeedManifest::corpus()
        .rows
        .iter()
        .find(|row| row.name() == "pbc_r_ri_bse_corpus/bse.coulomb")
        .expect("a row of the manifest");
    let a_operand = row.operands[0].as_ref().expect("an A operand");
    let b_operand = row.operands[1].as_ref().expect("a B operand");
    assert_eq!(a_operand.tensor, b_operand.tensor, "A and B are one array");
    assert_eq!(a_operand.view, Some(View::Conj), "A carries the conj view");
    assert_eq!(b_operand.view, None, "B reads the array directly");
    let call = bse_coulomb_call(None, None);
    assert!(call.alias(), "A and B are one buffer");
    assert!(call.conj_a, "A's conj view becomes the call's flag");
    assert!(!call.conj_b, "B has no view");
    let (a0, b0) = (call.arrays[call.a][0], call.arrays[call.b][0]);
    let conj_a_times_b = a0.conj() * b0;
    let plain_a_times_b = a0 * b0;
    assert_ne!(
        conj_a_times_b, plain_a_times_b,
        "the call's data must distinguish the conjugate view"
    );
    let measured = with_exec(|exec| measure(&call, &options(ENGINES, 0), exec));
    assert_eq!(kept(&measured), ENGINES);
    for (engine, output) in &measured.outputs {
        assert_eq!(output.len(), 1, "{engine}");
        let apart = distance(output, &[conj_a_times_b], call.allowance.as_deref());
        assert_eq!(
            agreement(apart),
            Agreement::Tight,
            "{engine}: found {:?}, not conj(A)*B = {conj_a_times_b} ({} from it)",
            output.first(),
            apart.apart()
        );
    }
    // The written-out comparison the verify command makes for a conjugated
    // row: the view's outputs must equal the conjugate-written-out call's
    // outputs, engine by engine.  Dropping the A op would leave the view at
    // plain A*B, which neither the oracle above nor the written-out call
    // accepts.
    let materialized = call.materialized();
    assert_ne!(
        materialized.a, materialized.b,
        "A's conjugate is written out into an array of its own"
    );
    let measured_written = with_exec(|exec| measure(&materialized, &options(ENGINES, 0), exec));
    assert_eq!(kept(&measured_written), ENGINES);
    for (engine, output) in &measured.outputs {
        let written = measured_written
            .outputs
            .iter()
            .find(|(other, _)| other == engine)
            .map(|(_, out)| out)
            .expect("the engine ran on the written-out conjugate");
        let apart = distance(output, written, call.allowance.as_deref());
        assert_eq!(
            agreement(apart),
            Agreement::Tight,
            "{engine}: the conjugate view disagrees with the written-out conjugate"
        );
    }
}

/// Materializing a conjugate must not cross the shared array: on the alias
/// pair the conjugated role takes a copy of its own and the other role's
/// direct values stay the array's, both conjugated writes the conjugate
/// over the one buffer once, and the established B-conjugate case is what
/// it was.
#[test]
fn materialized_conjugates_do_not_cross_the_shared_array() {
    let shared_of = |call: &call::Call<Complex<f64>>| call.arrays[call.a].clone();
    let conjugate_of = |value: &Complex<f64>| Complex::new(value.re, -value.im);

    // A conjugated on the shared buffer: A's conjugate is a copy of its
    // own, and B keeps the direct values of the array.
    let call = bse_coulomb_call(Some(true), Some(false));
    let shared = shared_of(&call);
    let materialized = call.materialized();
    assert_ne!(
        materialized.a, materialized.b,
        "A's conjugate takes an array of its own"
    );
    assert_eq!(materialized.b, call.b, "B keeps the shared array");
    assert_eq!(
        materialized.arrays[materialized.b], shared,
        "B's direct values are untouched"
    );
    assert_eq!(
        materialized.arrays[materialized.a][0],
        conjugate_of(&shared[0]),
        "A's copy is the conjugate"
    );
    assert!(
        !materialized.conj_a && !materialized.conj_b,
        "no view is left"
    );

    // The mirror, B conjugated on the same alias (the established case):
    // A keeps the tensor, B takes the conjugated copy, A's values stay.
    let mirrored = bse_coulomb_call(Some(false), Some(true));
    let shared = shared_of(&mirrored);
    let materialized = mirrored.materialized();
    assert_eq!(materialized.a, mirrored.a, "A keeps the tensor");
    assert_ne!(materialized.b, materialized.a, "B takes a copy of its own");
    assert_eq!(
        materialized.arrays[materialized.a], shared,
        "A's direct values are untouched"
    );
    assert_eq!(
        materialized.arrays[materialized.b][0],
        conjugate_of(&shared[0]),
        "B's copy is the conjugate"
    );

    // Both conjugated on the one buffer: the conjugate is written over it
    // once, and both roles read it directly.
    let both = bse_coulomb_call(Some(true), Some(true));
    let shared = shared_of(&both);
    let materialized = both.materialized();
    assert_eq!(materialized.a, both.a, "one buffer, no copy for A");
    assert_eq!(materialized.b, both.b, "one buffer, no copy for B");
    assert_eq!(
        materialized.arrays[materialized.a][0],
        conjugate_of(&shared[0]),
        "the conjugate, written once"
    );
    assert!(!materialized.conj_a && !materialized.conj_b);
}

/// An engine that cannot run is not a silent skip: the failures are named
/// per engine, no arm's row exists, and the caller can count them -- a call
/// whose engines all failed is a failure, never an empty success.
#[test]
fn engines_that_cannot_run_are_recorded_as_failures() {
    let call = bse_coulomb_call(None, None);
    // The seam: an output view of another size is refused before any arm
    // runs, so every selected engine fails.
    let sized = call.sized.clone();
    let mut d = vec![Complex::new(0.0, 0.0); sized.elems_c() + 1];
    let measured = with_exec(|exec| {
        crate::engines::run::run_operands_into(
            &sized,
            &options(ENGINES, 0),
            exec,
            &call.inputs(),
            None,
            &mut d,
        )
    });
    assert!(measured.rows.is_empty(), "no arm ran");
    assert_eq!(
        measured.failed.len(),
        ENGINES.len(),
        "every selected engine failed: {:?}",
        measured.failed
    );
    for (engine, reason) in &measured.failed {
        assert!(ENGINES.contains(&engine.as_str()), "{engine}");
        assert_eq!(reason, "output view of another size", "{engine}");
    }
}

/// The census cells of a blocked row carry the blocker's own words, as the
/// run command's skips do.
#[test]
fn a_blocked_row_s_census_cells_carry_the_blocker_s_note() {
    let manifest = SeedManifest::corpus();
    let opts = crate::l1::standard_options(
        &[
            "--max-gib".to_string(),
            "2".to_string(),
            "--family".to_string(),
            "pbc_rccsd_corpus/t1.svovv".to_string(),
            "--tiers".to_string(),
            "1,2".to_string(),
            "--threads".to_string(),
            "1".to_string(),
        ],
        1,
    );
    with_exec(|exec| {
        let mut selection = super::Selection::new(manifest, &opts, exec, false);
        let blocked = selection
            .calls
            .iter()
            .find(|call| call.row.name() == "pbc_rccsd_corpus/t1.svovv")
            .expect("the capped row is selected")
            .clone();
        let note = blocked
            .blocker
            .as_ref()
            .expect("the row is blocked")
            .detail();
        selection.skip(&blocked, &opts, &note);
        for dtype in &opts.bench.dtypes {
            for engine in opts.bench.exec_order() {
                assert_eq!(
                    selection.census.note_of(blocked.row.name(), dtype, &engine),
                    Some(("skipped", note.as_str())),
                    "{dtype}/{engine}: the blocker's note"
                );
            }
        }
    });
}

/// A failed engine's census note survives the call's finalization, and the
/// generic note appears only for a call whose engines neither ran nor
/// failed.
#[test]
fn a_failed_engine_s_note_survives_the_census_finalization() {
    let manifest = SeedManifest::corpus();
    let opts = crate::l1::standard_options(
        &[
            "--max-gib".to_string(),
            "2".to_string(),
            "--family".to_string(),
            "pbc_rccsd_corpus/t1.svovv".to_string(),
            "--tiers".to_string(),
            "1,2".to_string(),
            "--threads".to_string(),
            "1".to_string(),
        ],
        1,
    );
    with_exec(|exec| {
        let mut selection = super::Selection::new(manifest, &opts, exec, false);
        let blocked = selection
            .calls
            .iter()
            .find(|call| call.row.name() == "pbc_rccsd_corpus/t1.svovv")
            .expect("the capped row is selected")
            .clone();
        let failed = [("plan".to_string(), "planning failed".to_string())];
        selection.finish_call_census(&blocked, &opts, blocked.dtype, &[], &failed, None, None);
        assert_eq!(
            selection.census.note_of(blocked.row.name(), "c64", "plan"),
            Some(("skipped", "planning failed")),
            "the failed engine's own note"
        );
        assert_eq!(
            selection.census.note_of(blocked.row.name(), "f64", "plan"),
            Some(("skipped", "planning failed")),
            "the failed engine's note on the other dtype too"
        );
        assert_ne!(
            selection.census.note_of(blocked.row.name(), "c64", "tblis"),
            Some(("skipped", "no call went through the engines")),
            "the generic skip must not overwrite a named failure"
        );

        // Neither ran nor failed: the generic note is the one that remains.
        let mut selection = super::Selection::new(manifest, &opts, exec, false);
        let blocked = selection
            .calls
            .iter()
            .find(|call| call.row.name() == "pbc_rccsd_corpus/t1.svovv")
            .expect("the capped row is selected")
            .clone();
        selection.finish_call_census(&blocked, &opts, blocked.dtype, &[], &[], None, None);
        assert_eq!(
            selection.census.note_of(blocked.row.name(), "c64", "plan"),
            Some(("skipped", "no call went through the engines")),
            "the generic note for a call nothing reached"
        );
    });
}

fn control_options(control: &str, family: &str, max_gib: &str) -> crate::l1::SeedOptions {
    crate::l1::standard_options(
        &[
            "--control".to_string(),
            control.to_string(),
            "--family".to_string(),
            family.to_string(),
            "--tiers".to_string(),
            "2".to_string(),
            "--max-gib".to_string(),
            max_gib.to_string(),
        ],
        1,
    )
}

#[test]
fn default_tiers_keep_ordinary_tier_two_blocked_as_tier_two() {
    let manifest = SeedManifest::corpus();
    let family = "cd_x2camf_ccsd_t_corpus/T.connected.cd_direct_inner";
    let index = manifest
        .rows
        .iter()
        .position(|row| row.name() == family)
        .expect("a row of the manifest");
    let row = &manifest.rows[index];
    let opts = crate::l1::standard_options(&[], 1);
    assert_eq!(opts.tiers, [1]);
    assert!(opts.control.is_none());

    let (plan, blocker) = super::plan_and_blocker(manifest, index, row, &opts);
    assert!(plan.is_some(), "the reference shape still plans");
    assert!(matches!(
        blocker.as_ref(),
        Some(super::Blocker::Tier2 { bytes, .. }) if *bytes == row.numbers.footprint
    ));
    assert_eq!(
        blocker.as_ref().map(super::Blocker::short),
        Some("NOT RUN: tier 2")
    );

    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &opts, exec, true);
        assert!(selection.calls.iter().all(|call| call.row.tier == 1));
        assert!(matches!(
            selection.shapes()[index].1,
            Some(super::Blocker::Tier2 { .. })
        ));
    });
}

#[test]
fn explicit_tiers_two_without_control_passes_tier_two_to_normal_above_cap() {
    let manifest = SeedManifest::corpus();
    let family = "cd_x2camf_ccsd_t_corpus/T.connected.cd_direct_inner";
    let index = manifest
        .rows
        .iter()
        .position(|row| row.name() == family)
        .expect("a row of the manifest");
    let row = &manifest.rows[index];
    let reference = manifest.plan(index).expect("the reference plan");
    let reference_gib = row.numbers.footprint as f64 / (1u64 << 30) as f64;
    assert!(
        reference_gib > 48.0 && reference_gib < 4096.0,
        "the fixture's reference footprint straddles the caps used below: {reference_gib} GiB"
    );

    for tiers in ["2", "1,2"] {
        let opts = crate::l1::standard_options(
            &[
                "--tiers".to_string(),
                tiers.to_string(),
                "--family".to_string(),
                family.to_string(),
            ],
            1,
        );
        assert!(opts.control.is_none());
        let (plan, blocker) = super::plan_and_blocker(manifest, index, row, &opts);
        assert_eq!(plan.as_ref(), Some(&reference), "reference extents kept");
        assert!(matches!(
            blocker.as_ref(),
            Some(super::Blocker::AboveCap { bytes, cap_gib })
                if *bytes == row.numbers.footprint && *cap_gib == opts.max_gib
        ));
        assert_eq!(
            blocker.as_ref().map(super::Blocker::short),
            Some("NOT RUN: above --max-gib")
        );

        with_exec(|exec| {
            let selection = super::Selection::new(manifest, &opts, exec, true);
            let selected = selection
                .calls
                .iter()
                .find(|call| call.row.name() == family)
                .expect("the ordinary tier-2 row is selected");
            assert!(selected.reference_plan.is_some());
            assert_eq!(selected.plan.as_ref(), selected.reference_plan.as_ref());
            assert!(matches!(
                selected.blocker.as_ref(),
                Some(super::Blocker::AboveCap { bytes, cap_gib })
                    if *bytes == row.numbers.footprint && *cap_gib == 48.0
            ));
            assert!(matches!(
                selected.reference_blocker.as_ref(),
                Some(super::Blocker::AboveCap { .. })
            ));
            assert!(matches!(
                selection.shapes()[index].1,
                Some(super::Blocker::AboveCap { .. })
            ));
        });
    }

    let roomy = crate::l1::standard_options(
        &[
            "--tiers".to_string(),
            "2".to_string(),
            "--family".to_string(),
            family.to_string(),
            "--max-gib".to_string(),
            "4096".to_string(),
        ],
        1,
    );
    let (plan, blocker) = super::plan_and_blocker(manifest, index, row, &roomy);
    assert_eq!(plan.as_ref(), Some(&reference));
    assert!(blocker.is_none(), "{blocker:?}");
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &roomy, exec, false);
        assert_eq!(selection.calls.len(), 1);
        assert!(selection.calls[0].blocker.is_none());
    });
}

#[test]
fn explicit_tiers_two_with_control_keeps_tier_two_reference_blocker() {
    let manifest = SeedManifest::corpus();
    let family = "cd_x2camf_ccsd_t_corpus/T.energy.w_v";
    let index = manifest
        .rows
        .iter()
        .position(|row| row.name() == family)
        .expect("a row of the manifest");
    let row = &manifest.rows[index];

    let controlled = control_options("work=1", family, "2");
    let (plan, blocker) = super::plan_and_blocker(manifest, index, row, &controlled);
    assert_eq!(
        plan.as_ref(),
        manifest.plan(index).ok().as_ref(),
        "reference plan, not the L2 plan"
    );
    assert!(matches!(
        blocker.as_ref(),
        Some(super::Blocker::Tier2 { .. })
    ));
    assert_eq!(
        blocker.as_ref().map(super::Blocker::short),
        Some("NOT RUN: tier 2")
    );
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &controlled, exec, true);
        assert!(matches!(
            selection.shapes()[index].1,
            Some(super::Blocker::Tier2 { .. })
        ));
        let selected = &selection.calls[0];
        assert!(matches!(
            selected.reference_blocker.as_ref(),
            Some(super::Blocker::Tier2 { .. })
        ));
        assert!(
            selected.blocker.is_none(),
            "a realized L2 control still clears it"
        );
        assert_ne!(selected.plan, selected.reference_plan);
    });

    let capped = control_options("work=1", family, "1e-12");
    let (_, blocker) = super::plan_and_blocker(manifest, index, row, &capped);
    assert!(matches!(
        blocker.as_ref(),
        Some(super::Blocker::Tier2 { .. })
    ));
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &capped, exec, false);
        let selected = &selection.calls[0];
        match selected.blocker.as_ref() {
            Some(super::Blocker::AboveCap { bytes, cap_gib }) => {
                assert_eq!(*bytes, selected.plan.as_ref().unwrap().numbers.footprint);
                assert_eq!(*cap_gib, 1e-12);
            }
            _ => panic!("the L2 realized-footprint cap still applies"),
        }
    });

    let legacy = crate::l1::standard_options(
        &[
            "--l2".to_string(),
            "0.5".to_string(),
            "--tiers".to_string(),
            "2".to_string(),
            "--family".to_string(),
            family.to_string(),
        ],
        1,
    );
    let (_, blocker) = super::plan_and_blocker(manifest, index, row, &legacy);
    assert!(matches!(
        blocker.as_ref(),
        Some(super::Blocker::Tier2 { .. })
    ));
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &legacy, exec, false);
        assert!(matches!(
            selection.calls[0].blocker,
            Some(super::Blocker::Tier2 { .. })
        ));
    });
}

#[test]
fn plan_only_reference_rows_stay_blocked_without_an_abstract_extent_diagnostic() {
    let manifest = SeedManifest::corpus();
    for family in ["pbc_rccsd_corpus/t2.vvvv", "pbc_rccsd_corpus/wvvvv.t1"] {
        for control in [None, Some("scale=1"), Some("layout=reverse")] {
            let mut args = vec![
                "--tiers".to_string(),
                "2".to_string(),
                "--family".to_string(),
                family.to_string(),
                "--max-gib".to_string(),
                "1024".to_string(),
            ];
            if let Some(control) = control {
                args.extend(["--control".to_string(), control.to_string()]);
            }
            let opts = crate::l1::standard_options(&args, 1);
            with_exec(|exec| {
                let selected = &super::Selection::new(manifest, &opts, exec, false).calls[0];
                assert!(matches!(
                    selected.blocker,
                    Some(super::Blocker::PlanOnly { .. })
                ));
                if control.is_none() {
                    assert!(selected.plan.is_none());
                    assert!(selected.solution.is_none());
                } else {
                    assert_eq!(selected.plan, selected.reference_plan);
                    assert!(selected
                        .evidence(&opts)
                        .contains("away_from_reference_extents=no"));
                    assert_eq!(selected.solution.is_some(), control == Some("scale=1"));
                }
            });
        }
    }
}

#[test]
fn explicit_plan_only_work_is_an_abstract_equation_diagnostic() {
    let manifest = SeedManifest::corpus();
    for family in ["pbc_rccsd_corpus/t2.vvvv", "pbc_rccsd_corpus/wvvvv.t1"] {
        let opts = control_options("work=1", family, "2");
        with_exec(|exec| {
            let selection = super::Selection::new(manifest, &opts, exec, false);
            let selected = &selection.calls[0];
            assert!(selected.blocker.is_none(), "{:?}", selected.blocker);
            let reference = selected
                .reference_plan
                .as_ref()
                .expect("abstract reference");
            let plan = selected.plan.as_ref().expect("abstract unit plan");
            assert_ne!(plan.labels, reference.labels);
            assert!(plan.labels.iter().all(|&(_, extent)| extent == 1));
            assert_eq!(plan.numbers.macs, 1);
            let evidence = selected.evidence(&opts);
            for fact in [
                "diagnostic_basis=abstract_equation_not_route_slice",
                "away_from_reference_extents=yes",
                "value_source=seeded",
                "mac=1",
            ] {
                assert!(evidence.contains(fact), "{family}: {fact}: {evidence}");
            }
        });
        let status = with_exec(|exec| super::run(&opts, manifest, exec));
        assert_eq!(status, ExitCode::SUCCESS, "{family}");
    }
}

#[test]
fn only_a_new_explicit_control_realizes_an_ordinary_tier_two_row() {
    let manifest = SeedManifest::corpus();
    let family = "cd_x2camf_ccsd_t_corpus/T.energy.w_v";
    let opts = control_options("work=1", family, "2");
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &opts, exec, true);
        let selected = selection
            .calls
            .iter()
            .find(|call| call.row.name() == family)
            .expect("the tier-2 row is selected");
        assert!(selected.blocker.is_none(), "{:?}", selected.blocker);
        assert!(matches!(
            selected.reference_blocker.as_ref(),
            Some(super::Blocker::Tier2 { .. })
        ));
        let plan = selected.plan.as_ref().expect("the transformed plan");
        assert!(plan.labels.iter().all(|&(_, extent)| extent == 1));
        assert_eq!(plan.numbers.macs, 1);
        assert!(selected.id().contains("@l2=work:1"));
        let evidence = selected.evidence(&opts);
        for fact in [
            "l2_evidence=2",
            "diagnostic_basis=whole_tensor",
            "execution_status=ok",
            "control=work",
            "target=1",
            "reference_tier=2",
            "reference_blocker=NOT RUN: tier 2",
            "cap_policy=realized",
            "cap_basis=operand_footprint_ABC",
            "away_from_reference_extents=yes",
            "realized_extents=",
            "footprint=",
            "peak=",
            "intensity=",
            "layout=",
            "value_source=",
        ] {
            assert!(evidence.contains(fact), "{fact}: {evidence}");
        }
        let index = manifest
            .rows
            .iter()
            .position(|row| row.name() == family)
            .unwrap();
        assert!(matches!(
            selection.shapes()[index].1.as_ref(),
            Some(super::Blocker::Tier2 { .. })
        ));
        assert_eq!(
            selection.shapes()[index]
                .0
                .as_ref()
                .unwrap()
                .numbers
                .footprint,
            manifest.rows[index].numbers.footprint,
            "the registry retains its reference shape"
        );
    });
}

#[test]
fn plan_only_scale_accepts_an_integer_nk_without_a_mesh_factor_rule() {
    let manifest = SeedManifest::corpus();
    let opts = control_options("scale=0.2", "pbc_rccsd_corpus/t2.vvvv", "2");
    with_exec(|exec| {
        let selected = &super::Selection::new(manifest, &opts, exec, false).calls[0];
        assert!(selected.blocker.is_none(), "{:?}", selected.blocker);
        let labels = &selected.plan.as_ref().unwrap().labels;
        for label in ['r', 's', 't'] {
            assert_eq!(
                labels.iter().find(|&&(seen, _)| seen == label),
                Some(&(label, 5))
            );
        }
    });
    let status = with_exec(|exec| super::run(&opts, manifest, exec));
    assert_eq!(status, ExitCode::SUCCESS);
}

#[test]
fn legacy_l2_and_plan_only_keep_their_reference_tier_two_blockers() {
    let manifest = SeedManifest::corpus();
    let ordinary = "cd_x2camf_ccsd_t_corpus/T.energy.w_v";
    let legacy = crate::l1::standard_options(
        &[
            "--l2".to_string(),
            "0.5".to_string(),
            "--family".to_string(),
            ordinary.to_string(),
            "--tiers".to_string(),
            "2".to_string(),
        ],
        1,
    );
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &legacy, exec, false);
        let selected = selection
            .calls
            .iter()
            .find(|call| call.row.name() == ordinary)
            .unwrap();
        assert!(matches!(
            selected.blocker.as_ref(),
            Some(super::Blocker::Tier2 { .. })
        ));
        assert!(
            selected.plan.is_some(),
            "legacy planning still solves the shape"
        );
    });

    let plan_only = crate::l1::standard_options(
        &[
            "--l2".to_string(),
            "0.5".to_string(),
            "--family".to_string(),
            "pbc_rccsd_corpus/t2.vvvv".to_string(),
            "--tiers".to_string(),
            "2".to_string(),
        ],
        1,
    );
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &plan_only, exec, false);
        let selected = selection
            .calls
            .iter()
            .find(|call| call.row.name() == "pbc_rccsd_corpus/t2.vvvv")
            .unwrap();
        assert!(selected.plan.is_none());
        assert!(selected.solution.is_none());
        assert!(matches!(
            selected.blocker,
            Some(super::Blocker::PlanOnly { .. })
        ));
        let evidence = selected.evidence(&plan_only);
        assert!(evidence.contains("diagnostic_basis=reference_declaration"));
        assert!(evidence.contains("away_from_reference_extents=unavailable"));
    });
}

#[test]
fn tier_two_reference_scale_is_refused_and_realized_cap_is_checked() {
    let manifest = SeedManifest::corpus();
    let family = "cd_x2camf_ccsd_t_corpus/T.energy.w_v";
    let reference_scale = control_options("scale=1", family, "1024");
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &reference_scale, exec, false);
        let selected = selection
            .calls
            .iter()
            .find(|call| call.row.name() == family)
            .unwrap();
        assert!(
            selected.blocker.is_some(),
            "scale=1 must not run reference tier 2"
        );
    });
    let capped = control_options("work=1", family, "1e-12");
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &capped, exec, false);
        let selected = selection
            .calls
            .iter()
            .find(|call| call.row.name() == family)
            .unwrap();
        match selected.blocker.as_ref() {
            Some(super::Blocker::AboveCap { bytes, cap_gib }) => {
                assert_eq!(*bytes, selected.plan.as_ref().unwrap().numbers.footprint);
                assert_eq!(*cap_gib, 1e-12);
            }
            _ => panic!("the realized footprint, not reference tier size, controls the cap"),
        }
    });
}

#[test]
fn explicit_tier_two_reference_layout_uses_the_realized_cap() {
    let manifest = SeedManifest::corpus();
    let family = "cd_x2camf_ccsd_t_corpus/T.energy.w_v";
    let admitted = control_options("layout=reverse", family, "200000");
    with_exec(|exec| {
        let selected = &super::Selection::new(manifest, &admitted, exec, false).calls[0];
        assert!(selected.blocker.is_none(), "{:?}", selected.blocker);
        assert_eq!(selected.plan, selected.reference_plan);
        assert!(selected
            .evidence(&admitted)
            .contains("away_from_reference_extents=no"));
    });
    let capped = control_options("layout=reverse", family, "2");
    with_exec(|exec| {
        let selected = &super::Selection::new(manifest, &capped, exec, false).calls[0];
        assert!(matches!(
            selected.blocker.as_ref(),
            Some(super::Blocker::AboveCap { bytes, .. })
                if *bytes == selected.reference_plan.as_ref().unwrap().numbers.footprint
        ));
    });
}

#[test]
fn an_unsolvable_or_unclassified_control_is_a_named_blocker() {
    let manifest = SeedManifest::corpus();
    let family = "cd_x2camf_ccsd_t_corpus/T.energy.w_v";
    let opts = control_options("work=0", family, "2");
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &opts, exec, false);
        let selected = selection
            .calls
            .iter()
            .find(|call| call.row.name() == family)
            .unwrap();
        assert!(matches!(
            selected.blocker.as_ref(),
            Some(super::Blocker::Control { .. })
        ));
        assert!(selected.plan.is_none());
        assert!(selected.evidence(&opts).contains("reference_tier=2"));
    });
}

#[test]
fn dtype_condition_promotes_only_an_exactly_real_row() {
    let manifest = SeedManifest::corpus();
    let real = "complex_ri_ghf_gks_corpus/coulomb.metric";
    let ordinary = crate::l1::standard_options(&["--family".to_string(), real.to_string()], 1);
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &ordinary, exec, false);
        assert_eq!(
            selection.calls[0].dtype,
            Some("f64"),
            "the intrinsic real row"
        );
    });
    let promoted = crate::l1::standard_options(
        &[
            "--control".to_string(),
            "dtype=c64".to_string(),
            "--family".to_string(),
            real.to_string(),
        ],
        1,
    );
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &promoted, exec, false);
        let selected = &selection.calls[0];
        assert!(selected.blocker.is_none());
        assert_eq!(selected.dtype, Some("c64"));
        assert_eq!(selected.plan, selected.reference_plan);
        let evidence = selected.evidence(&promoted);
        assert!(evidence.contains("control=dtype"));
        assert!(evidence.contains("target=c64"));
        assert!(evidence.contains("away_from_reference_extents=no"));
        assert!(evidence.contains("value_source=seeded"));
    });

    for (control, family) in [
        ("dtype=f64", "pbc_r_ri_gdf_hf_corpus/coulomb.matrix"),
        ("dtype=c64", "pbc_r_ri_gdf_hf_corpus/coulomb.matrix"),
    ] {
        let opts = crate::l1::standard_options(
            &[
                "--control".to_string(),
                control.to_string(),
                "--family".to_string(),
                family.to_string(),
            ],
            1,
        );
        with_exec(|exec| {
            let selection = super::Selection::new(manifest, &opts, exec, false);
            let selected = &selection.calls[0];
            assert!(matches!(
                selected.blocker.as_ref(),
                Some(super::Blocker::Control { .. })
            ));
            assert_eq!(selected.dtype, Some("c64"), "keep the intrinsic dtype");
            let evidence = selected.evidence(&opts);
            assert!(evidence.contains("dtype=c64"), "{evidence}");
            assert!(evidence.contains("footprint=245601600"), "{evidence}");
            assert!(!evidence.contains("footprint=122800800"), "{evidence}");
        });
    }
}

#[test]
fn cross_layout_output_comparison_uses_logical_c_order() {
    let manifest = SeedManifest::corpus();
    let index = manifest
        .rows
        .iter()
        .position(|row| row.name() == "cd_x2camf_eom_ccsd_corpus/sigma1.wovvo")
        .unwrap();
    let plan = manifest
        .plan(index)
        .unwrap()
        .with_extents(|_| 2)
        .expect("a 2x2 output");
    let mut order = crate::l1::control::base_order(&call::plan_case(&plan));
    order.c = vec![0, 1];
    let stored = [0.0, 2.0, 1.0, 3.0];
    let logical = super::canonical_output(&stored, &plan, &order).expect("logical C order");
    assert_eq!(logical.as_ref(), [0.0, 1.0, 2.0, 3.0]);

    let base = crate::l1::control::base_order(&call::plan_case(&plan));
    let borrowed = super::canonical_output(&stored, &plan, &base).expect("base C order");
    assert!(matches!(borrowed, std::borrow::Cow::Borrowed(_)));
}

#[test]
fn a_control_error_cannot_be_filtered_into_success_by_dtype() {
    let manifest = SeedManifest::corpus();
    let opts = crate::l1::standard_options(
        &[
            "--control".to_string(),
            "work=0".to_string(),
            "--family".to_string(),
            "pbc_r_ri_gdf_hf_corpus/coulomb.matrix".to_string(),
            "--dtype".to_string(),
            "f64".to_string(),
        ],
        1,
    );
    let status = with_exec(|exec| super::run(&opts, manifest, exec));
    assert_eq!(status, ExitCode::from(crate::l1::INCOMPLETE));
}

#[test]
fn an_explicit_tier_two_work_diagnostic_verifies_at_unit_extents() {
    let manifest = SeedManifest::corpus();
    let opts = control_options("work=1", "cd_x2camf_ccsd_t_corpus/T.energy.w_v", "2");
    let status = with_exec(|exec| super::run(&opts, manifest, exec));
    assert_eq!(status, ExitCode::SUCCESS);
}

#[test]
fn a_diagnostic_with_no_executable_dtype_is_incomplete() {
    let manifest = SeedManifest::corpus();
    let opts = crate::l1::standard_options(
        &[
            "--control".to_string(),
            "layout=base".to_string(),
            "--family".to_string(),
            "complex_ri_ghf_gks_corpus/coulomb.metric".to_string(),
            "--dtype".to_string(),
            "c64".to_string(),
        ],
        1,
    );
    let status = with_exec(|exec| super::run(&opts, manifest, exec));
    assert_eq!(status, ExitCode::from(crate::l1::INCOMPLETE));
}

#[test]
fn abstract_plan_only_diagnostics_still_check_the_realized_cap() {
    let manifest = SeedManifest::corpus();
    let opts = control_options("work=1", "pbc_rccsd_corpus/t2.vvvv", "1e-12");
    with_exec(|exec| {
        let selected = &super::Selection::new(manifest, &opts, exec, false).calls[0];
        let footprint = selected.storage_numbers().unwrap().unwrap().footprint;
        assert!(matches!(
            selected.blocker.as_ref(),
            Some(super::Blocker::AboveCap { bytes, .. }) if *bytes == footprint
        ));
        let evidence = selected.evidence(&opts);
        assert!(
            evidence.contains("execution_status=above_cap"),
            "{evidence}"
        );
        assert!(evidence.contains("cap_basis=operand_footprint_ABC"));
        assert!(!evidence.contains("verdict="));
    });
}

#[test]
fn realized_rule_2a_reference_layout_remains_not_applicable() {
    let manifest = SeedManifest::corpus();
    let opts = control_options("layout=reverse", "pbc_rccsd_corpus/t2.wvoov_exchange", "2");
    with_exec(|exec| {
        let selected = &super::Selection::new(manifest, &opts, exec, false).calls[0];
        assert!(matches!(
            selected.blocker.as_ref(),
            Some(super::Blocker::Control {
                status: super::ExecutionStatus::NotApplicable,
                reason,
            }) if reason.contains("realized Rule 2A")
        ));
        assert!(selected.solution.is_none());
    });
}

#[test]
fn footprint_guard_uses_the_selected_dtype_width() {
    let manifest = SeedManifest::corpus();
    let family = "complex_ri_ghf_gks_corpus/coulomb.metric";
    let mut footprints = Vec::new();
    for dtype in ["f64", "c64"] {
        let opts = crate::l1::standard_options(
            &[
                "--control".to_string(),
                format!("dtype={dtype}"),
                "--base".to_string(),
                "work=1000".to_string(),
                "--family".to_string(),
                family.to_string(),
                "--max-gib".to_string(),
                "1e-12".to_string(),
            ],
            1,
        );
        with_exec(|exec| {
            let selected = &super::Selection::new(manifest, &opts, exec, false).calls[0];
            let footprint = selected.storage_numbers().unwrap().unwrap().footprint;
            assert!(matches!(
                selected.blocker.as_ref(),
                Some(super::Blocker::AboveCap { bytes, .. }) if *bytes == footprint
            ));
            assert!(selected
                .evidence(&opts)
                .contains("cap_basis=operand_footprint_ABC"));
            footprints.push(footprint);
        });
    }
    assert_eq!(footprints[1], 2 * footprints[0]);
}

#[test]
fn default_reference_representatives_keep_their_l1_selection_contract() {
    let manifest = SeedManifest::corpus();
    let opts = crate::l1::standard_options(&[], 1);
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &opts, exec, false);
        for (family, dtype) in [
            ("pbc_r_ri_gdf_hf_corpus/coulomb.matrix", "c64"),
            ("complex_ri_ghf_gks_corpus/coulomb.metric", "f64"),
            ("pbc_rccsd_corpus/energy.w", "c64"),
        ] {
            let selected = selection
                .calls
                .iter()
                .find(|call| call.row.name() == family)
                .unwrap();
            assert_eq!(selected.id(), family);
            assert_eq!(selected.dtype, Some(dtype));
            assert_eq!(selected.plan, selected.reference_plan);
            assert!(selected.blocker.is_none());
            assert!(selected.evidence(&opts).is_empty());
            assert_eq!(
                selected.layout,
                Some(crate::l1::control::base_order(&call::row_case(
                    selected.row
                )))
            );
        }
    });
}

#[test]
fn default_selection_has_only_the_original_l1_cells() {
    let manifest = SeedManifest::corpus();
    let opts = crate::l1::standard_options(&[], 1);
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &opts, exec, false);
        assert_eq!(selection.calls.len(), 55);
        assert!(selection.calls.iter().all(|call| call.control.is_none()));
        assert!(selection
            .calls
            .iter()
            .all(|call| call.id() == call.row.name()));
        assert!(selection.calls.iter().all(|call| call.row.tier == 1));
    });
}

#[test]
fn successful_diagnostic_census_records_planner_route_by_engine() {
    let manifest = SeedManifest::corpus();
    let census = std::env::temp_dir().join(format!(
        "zqcbench-route-evidence-{}.csv",
        std::process::id()
    ));
    let mut opts = crate::l1::standard_options(
        &[
            "--control".to_string(),
            "layout=a=nlm;b=m;c=ln".to_string(),
            "--base".to_string(),
            "scale=0.25".to_string(),
            "--family".to_string(),
            "pbc_r_ri_gw_corpus/sigma.green".to_string(),
            "--dtype".to_string(),
            "c64".to_string(),
            "--max-gib".to_string(),
            "2".to_string(),
        ],
        1,
    );
    opts.bench.census_csv = Some(census.to_string_lossy().into_owned());
    let status = with_exec(|exec| super::run(&opts, manifest, exec));
    assert_eq!(status, ExitCode::SUCCESS);
    let text = std::fs::read_to_string(&census).expect("the diagnostic census");
    let _ = std::fs::remove_file(census);
    for &engine in ENGINES {
        let line = text
            .lines()
            .find(|line| line.contains(&format!(",{engine},")) && line.contains(",ok,"))
            .unwrap_or_else(|| panic!("{engine}: no successful census cell\n{text}"));
        if engine == "plan" {
            for field in [
                "planner_route_base=",
                "planner_route_selected=",
                "planner_route_changed=",
            ] {
                assert!(line.contains(field), "plan: missing {field}: {line}");
            }
            assert!(
                !line.contains("planner_route_base=not_applicable"),
                "{line}"
            );
        } else {
            for field in [
                "planner_route_base=not_applicable",
                "planner_route_selected=not_applicable",
                "planner_route_changed=not_applicable",
            ] {
                assert!(line.contains(field), "{engine}: missing {field}: {line}");
            }
        }
    }
}

#[test]
fn successful_and_failed_diagnostic_census_cells_both_carry_evidence() {
    let manifest = SeedManifest::corpus();
    let family = "cd_x2camf_ccsd_t_corpus/T.energy.w_v";
    let opts = control_options("work=1", family, "2");
    with_exec(|exec| {
        let mut selection = super::Selection::new(manifest, &opts, exec, false);
        let selected = selection.calls[0].clone();
        let id = selected.id();
        let route = call::RouteEvidence {
            base: "base".to_string(),
            selected: "selected".to_string(),
            changed: true,
        };
        selection.finish_call_census(
            &selected,
            &opts,
            Some("c64"),
            &["plan".to_string()],
            &[],
            Some(&route),
            None,
        );
        let (status, note) = selection.census.note_of(&id, "c64", "plan").unwrap();
        assert_eq!(status, "ok");
        assert!(note.contains("l2_evidence=2"), "{note}");
        assert!(note.contains("reference_tier=2"), "{note}");
        assert!(note.contains("realized_extents="), "{note}");

        selection.finish_call_census(
            &selected,
            &opts,
            Some("c64"),
            &[],
            &[("plan".to_string(), "synthetic engine failure".to_string())],
            None,
            None,
        );
        let (status, note) = selection.census.note_of(&id, "c64", "plan").unwrap();
        assert_eq!(status, "skipped");
        assert!(note.contains("l2_evidence=2"), "{note}");
        assert!(note.contains("execution_status=failed"), "{note}");
        assert!(note.contains("reason=synthetic engine failure"), "{note}");
    });
}

#[test]
fn footprint_control_targets_the_intrinsic_f64_storage_bytes() {
    let manifest = SeedManifest::corpus();
    let opts = crate::l1::standard_options(
        &[
            "--control".to_string(),
            "footprint=1000000".to_string(),
            "--family".to_string(),
            "complex_ri_ghf_gks_corpus/coulomb.metric".to_string(),
        ],
        1,
    );
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &opts, exec, false);
        let selected = &selection.calls[0];
        let numbers = selected.storage_numbers().unwrap().unwrap();
        let solution = selected.solution.as_ref().unwrap();
        let Difference::Footprint(difference) = solution.difference else {
            panic!("footprint difference")
        };
        assert_eq!(
            difference,
            i128::from(numbers.footprint) - 1_000_000,
            "the difference and evidence must use the same f64 footprint"
        );
        assert!(
            numbers.footprint > 900_000 && numbers.footprint < 1_100_000,
            "the realized f64 footprint must track, not halve, the target: {numbers:?}"
        );
    });
}

fn selected_cell(family: &str, control: &str, base: Option<&str>) -> (String, String) {
    let manifest = SeedManifest::corpus();
    let mut args = vec![
        "--family".to_string(),
        family.to_string(),
        "--control".to_string(),
        control.to_string(),
    ];
    if let Some(base) = base {
        args.extend(["--base".to_string(), base.to_string()]);
    }
    let opts = crate::l1::standard_options(&args, 1);
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &opts, exec, false);
        let selected = &selection.calls[0];
        (selected.id(), selected.evidence(&opts))
    })
}

fn layout_cell_id(layout: &str, base: Option<&str>) -> String {
    selected_cell("pbc_r_ri_gw_corpus/sigma.green", layout, base).0
}

#[test]
fn diagnostic_ids_include_the_resolved_layout_and_fixed_base() {
    let a = layout_cell_id("layout=a=nlm;b=m;c=ln", Some("scale=0.25"));
    let b = layout_cell_id("layout=a=lnm;b=m;c=nl", Some("scale=0.25"));
    assert_ne!(a, b, "explicit orders need distinct cell ids");
    assert!(a.contains("A=nlm;B=m;C=ln"), "{a}");
    assert!(b.contains("A=lnm;B=m;C=nl"), "{b}");
    assert!(a.contains("base=scale=0.25"), "{a}");

    let reference = layout_cell_id("layout=reverse", None);
    let scaled = layout_cell_id("layout=reverse", Some("scale=0.2"));
    assert_ne!(reference, scaled, "fixed bases need distinct cell ids");
    assert!(reference.contains("base=reference"), "{reference}");
    assert!(scaled.contains("base=scale=0.2"), "{scaled}");
}

#[test]
fn unresolved_layouts_have_distinct_ids_and_no_false_layout_evidence() {
    let family = "pbc_r_ri_gw_corpus/sigma.contract";
    let (base_id, base_evidence) = selected_cell(family, "layout=base", None);
    let (grouped_id, grouped_evidence) = selected_cell(family, "layout=grouped:0", None);
    let (canonical_id, canonical_evidence) = selected_cell(family, "layout=canonical", None);
    assert_ne!(grouped_id, base_id);
    assert_ne!(canonical_id, base_id);
    assert_ne!(grouped_id, canonical_id);
    assert!(grouped_id.contains("unresolved=grouped:0"), "{grouped_id}");
    assert!(
        canonical_id.contains("unresolved=canonical"),
        "{canonical_id}"
    );
    for evidence in [grouped_evidence, canonical_evidence] {
        assert!(evidence.contains("layout=not_applicable"), "{evidence}");
        assert!(
            evidence.contains("execution_status=not_applicable"),
            "{evidence}"
        );
        assert!(!evidence.contains("verdict="), "{evidence}");
        assert!(!evidence.contains("layout=A="), "{evidence}");
        assert!(
            evidence.contains("realized_extents=unavailable"),
            "{evidence}"
        );
        assert!(!evidence.contains("mac="), "{evidence}");
    }
    assert!(base_evidence.contains("layout=A="), "{base_evidence}");

    let (x_id, _) = selected_cell(
        "pbc_r_ri_gw_corpus/sigma.green",
        "layout=a=nlmX;b=m;c=ln",
        Some("scale=0.25"),
    );
    let (y_id, _) = selected_cell(
        "pbc_r_ri_gw_corpus/sigma.green",
        "layout=a=nlmY;b=m;c=ln",
        Some("scale=0.25"),
    );
    assert_ne!(x_id, y_id, "distinct invalid declarations remain distinct");
}

#[test]
fn duplicate_layout_cells_remain_declared_with_an_explicit_relation() {
    for family in [
        "pbc_r_ri_bse_corpus/screened.left",
        "complex_ri_ghf_gks_corpus/coulomb.metric",
    ] {
        let (base_id, _) = selected_cell(family, "layout=base", None);
        let (duplicate_id, evidence) = selected_cell(family, "layout=grouped:7", None);
        assert_ne!(base_id, duplicate_id);
        assert!(
            evidence.contains("layout_relation=same_as_base"),
            "{evidence}"
        );
        assert!(evidence.contains("execution_status=ok"), "{evidence}");
        assert!(!evidence.contains("verdict="), "{evidence}");
    }
}

#[test]
fn value_source_and_extent_departure_are_independent_facts() {
    let family = "pbc_r_ri_gdf_hf_corpus/coulomb.matrix";
    for (control, base, away) in [
        ("work=15259104", None, "no"),
        ("layout=reverse", None, "no"),
        ("layout=reverse", Some("work=1000"), "yes"),
    ] {
        let (_, evidence) = selected_cell(family, control, base);
        assert!(evidence.contains("value_source=seeded"), "{evidence}");
        assert!(
            evidence.contains(&format!("away_from_reference_extents={away}")),
            "{control} {base:?}: {evidence}"
        );
        assert!(!evidence.contains("seeded at other extents"), "{evidence}");
        assert!(!evidence.contains("verdict="), "{evidence}");
    }
}

#[test]
fn blocked_diagnostics_have_an_execution_status_and_no_verdict() {
    for (family, control, status) in [
        (
            "cd_x2camf_ccsd_t_corpus/T.energy.w_v",
            "work=1",
            "above_cap",
        ),
        (
            "pbc_r_ri_gw_corpus/sigma.contract",
            "layout=canonical",
            "not_applicable",
        ),
        (
            "pbc_r_ri_gdf_hf_corpus/coulomb.matrix",
            "work=0",
            "unsolvable",
        ),
    ] {
        let mut opts = control_options(control, family, "2");
        if status == "above_cap" {
            opts.max_gib = 1e-12;
        } else {
            opts.tiers = vec![1];
        }
        with_exec(|exec| {
            let selected =
                &super::Selection::new(SeedManifest::corpus(), &opts, exec, false).calls[0];
            let evidence = selected.evidence(&opts);
            assert!(
                evidence.contains(&format!("execution_status={status}")),
                "{evidence}"
            );
            assert!(!evidence.contains("verdict="), "{evidence}");
        });
    }
}

#[test]
fn legacy_and_new_scale_controls_have_distinct_policy_identities() {
    let manifest = SeedManifest::corpus();
    let family = "pbc_r_ri_gdf_hf_corpus/coulomb.matrix";
    let id_of = |legacy: bool| {
        let args = if legacy {
            vec!["--l2".to_string(), "0.5".to_string()]
        } else {
            vec!["--control".to_string(), "scale=0.5".to_string()]
        };
        let mut args = args;
        args.extend(["--family".to_string(), family.to_string()]);
        let opts = crate::l1::standard_options(&args, 1);
        with_exec(|exec| super::Selection::new(manifest, &opts, exec, false).calls[0].id())
    };
    let legacy = id_of(true);
    let new = id_of(false);
    assert_ne!(legacy, new, "legacy and realized-cap diagnostics differ");
    assert!(legacy.contains("policy=legacy-reference"), "{legacy}");
    assert!(new.contains("policy=realized"), "{new}");
}

#[test]
fn layout_resolution_precedes_unrelated_control_blockers() {
    let (id, evidence) = selected_cell(
        "pbc_r_ri_gdf_hf_corpus/coulomb.matrix",
        "layout=reverse",
        Some("footprint=1"),
    );
    assert!(id.contains("resolved=A=P;B=rPuv;C=ruv"), "{id}");
    assert!(evidence.contains("layout=A=P;B=rPuv;C=ruv"), "{evidence}");
    assert!(!evidence.contains("layout=not_applicable"), "{evidence}");

    let manifest = SeedManifest::corpus();
    let opts = crate::l1::standard_options(
        &[
            "--family".to_string(),
            "pbc_rccsd_corpus/t2.vvvv".to_string(),
            "--tiers".to_string(),
            "2".to_string(),
            "--control".to_string(),
            "layout=reverse".to_string(),
        ],
        1,
    );
    with_exec(|exec| {
        let selection = super::Selection::new(manifest, &opts, exec, false);
        let selected = &selection.calls[0];
        assert!(selected.layout.is_some());
        assert!(matches!(
            selected.blocker.as_ref(),
            Some(super::Blocker::PlanOnly { .. })
        ));
        let evidence = selected.evidence(&opts);
        assert!(
            evidence.contains("layout=A=rsabcd;B=tsijcd;C=trijab"),
            "{evidence}"
        );
        assert!(!evidence.contains("layout=not_applicable"), "{evidence}");
    });
}

#[test]
fn legacy_realized_rows_are_incomplete_with_matching_or_filtered_dtype() {
    let manifest = SeedManifest::corpus();
    let family = "pbc_rccsd_corpus/energy.w";
    let index = manifest
        .rows
        .iter()
        .position(|row| row.name() == family)
        .unwrap();
    let reference = manifest.plan(index).unwrap();
    for dtype in ["f64", "c64"] {
        let args = [
            "--l2".to_string(),
            "0.5".to_string(),
            "--family".to_string(),
            family.to_string(),
            "--max-gib".to_string(),
            "32".to_string(),
            "--dtype".to_string(),
            dtype.to_string(),
            "--engines".to_string(),
            "plan".to_string(),
        ];
        let opts = crate::l1::standard_options(&args, 1);
        with_exec(|exec| {
            let selection = super::Selection::new(manifest, &opts, exec, false);
            let selected = &selection.calls[0];
            assert!(matches!(
                selected.blocker.as_ref(),
                Some(super::Blocker::Control { reason, .. }) if reason.contains("realized Rule 2A")
            ));
            assert!(selected.solution.is_none());
            assert_eq!(selected.plan.as_ref().unwrap().labels, reference.labels);
            assert!(selected
                .evidence(&opts)
                .contains("requested_extents=reference"));
        });
        let status = with_exec(|exec| super::run(&opts, manifest, exec));
        assert_eq!(status, ExitCode::from(crate::l1::INCOMPLETE), "{dtype}");
    }
}
