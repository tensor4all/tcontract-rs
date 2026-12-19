//! The outputs of a call's arms that [`super::measure`] keeps: one per arm,
//! in the order the arms ran, each what its arm writes when it runs alone,
//! and the first of them what the rest are compared with.

use std::collections::BTreeMap;

use num_complex::Complex;
use tcontract_bench::seed::manifest::{Realization, SeedManifest};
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
    let l2 = call::L2 {
        factor: 0.5,
        reverse_b: true,
    };
    let reference = row
        .at(|d| manifest.systems[&row.system].get(d).copied())
        .expect("reference plan");
    let want = row
        .at(|d| manifest.systems[&row.system].get(d).map(|&n| l2.of(n)))
        .expect("scaled plan");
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
            for (&(label, extent), &(seen, reference_extent)) in
                plan.labels.iter().zip(&reference.labels)
            {
                assert_eq!(label, seen);
                assert_eq!(extent, l2.of(reference_extent), "{label}");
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
        let l2 = call::L2 {
            factor: 2.0,
            reverse_b: true,
        };
        let want = row
            .at(|d| manifest.systems[&row.system].get(d).map(|&n| l2.of(n)))
            .expect("the scaled plan");
        assert_eq!(
            manifest
                .plan(index)
                .expect("the reference plan")
                .with_extents(|extent| l2.of(extent))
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
    let capped_index = index_of("pbc_rccsd_corpus/t1.svovv");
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
            let capped = selected("pbc_rccsd_corpus/t1.svovv");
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
                _ => panic!("t1.svovv: not AboveCap naming the reference bytes"),
            }
            let plan_only = selected("pbc_rccsd_corpus/t2.vvvv");
            assert!(plan_only.plan.is_none(), "plan-only is never planned");
            assert!(matches!(
                plan_only.blocker,
                Some(super::Blocker::PlanOnly { .. })
            ));
            let l2 = capped.l2().expect("an L2 call");
            assert_eq!((l2.factor, l2.reverse_b), (0.5, true), "reverse B selected");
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
