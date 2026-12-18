//! The outputs of a call's arms that [`super::measure`] keeps: one per arm,
//! in the order the arms ran, each what its arm writes when it runs alone,
//! and the first of them what the rest are compared with.

use std::collections::BTreeMap;

use num_complex::Complex;
use tcontract_bench::seed::manifest::{Realization, Row, SeedManifest};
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
    // The record is read by the lib's reader, compiled into these tests too
    // (`crate::record`): held to the corpus's binding, and whole, before any
    // of its systems or calls is looked at.
    let fixture = crate::record::fixture::external();
    let system_fixture = |name: &str| -> &'static crate::record::fixture::System {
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

/// The L2 selection transforms the reference plan for an ordinary row and a
/// realized one -- the transformed plan is the row's own scaled plan,
/// operands included -- and leaves a plan-only row unplanned with its
/// blocker.  The registry's shapes are the rows' reference plans whatever
/// `--l2` says, and the plan-only shape is never a plan.
#[test]
fn the_l2_selection_transforms_the_reference_plan() {
    let manifest = SeedManifest::corpus();
    let opts = crate::l1::standard_options(
        &[
            "--l2",
            "2",
            "--family",
            "pbc_r_ri_gdf_hf_corpus/exchange.matrix,pbc_rccsd_corpus/tau.t1_outer,\
             pbc_rccsd_corpus/t2.vvvv",
            "--tiers",
            "1,2",
            "--threads",
            "1",
        ]
        .map(String::from),
        1,
    );
    let l2 = call::L2 {
        factor: 2.0,
        reverse_b: true,
    };
    let scaled = |row: &Row| {
        let reference = &manifest.systems[&row.system];
        row.at(|domain| reference.get(domain).map(|&extent| l2.of(extent)))
    };
    for registry in [true, false] {
        with_exec(|exec| {
            let selection = super::Selection::new(manifest, &opts, exec, registry);
            for name in [
                "pbc_r_ri_gdf_hf_corpus/exchange.matrix",
                "pbc_rccsd_corpus/tau.t1_outer",
            ] {
                let row = manifest
                    .rows
                    .iter()
                    .find(|row| row.name() == name)
                    .expect("a row of the manifest");
                let selected = selection
                    .calls
                    .iter()
                    .find(|call| call.row.name() == name)
                    .expect("the row is selected");
                assert_eq!(
                    selected.plan.as_ref(),
                    Some(&scaled(row).expect("the scaled plan")),
                    "{name}: the transformed plan is the scaled plan"
                );
            }
            let plan_only = selection
                .calls
                .iter()
                .find(|call| call.row.name() == "pbc_rccsd_corpus/t2.vvvv")
                .expect("the plan-only row is selected");
            assert!(plan_only.plan.is_none(), "plan-only is never planned");
            assert!(matches!(
                plan_only.blocker,
                Some(super::Blocker::PlanOnly { .. })
            ));
            if registry {
                let shapes = selection.shapes();
                assert_eq!(shapes.len(), manifest.rows.len());
                let exchange = manifest
                    .rows
                    .iter()
                    .position(|row| row.name() == "pbc_r_ri_gdf_hf_corpus/exchange.matrix")
                    .expect("a position");
                let want = manifest.plan(exchange).expect("the reference plan");
                assert_eq!(
                    shapes[exchange].0.as_ref(),
                    Some(&want),
                    "the registry shape is the reference plan, not the L2 one"
                );
            }
        });
    }
}

/// With `--l2 0.5`, a row whose reference footprint is above `--max-gib`
/// stays blocked with `AboveCap` naming the reference bytes and the cap,
/// even though a scaled plan exists and its own footprint is below the
/// cap.  The registry's shape is still the reference plan.
#[test]
fn an_l2_downscale_keeps_the_reference_cap_blocker() {
    let manifest = SeedManifest::corpus();
    // t1.svovv: A+B+C 7.3 GiB at the reference extents; halving three axes
    // leaves about 0.92 GiB, below the 2 GiB cap.
    let name = "pbc_rccsd_corpus/t1.svovv";
    let opts = crate::l1::standard_options(
        &[
            "--l2",
            "0.5",
            "--max-gib",
            "2",
            "--family",
            name,
            "--threads",
            "1",
        ]
        .map(String::from),
        1,
    );
    assert_eq!(opts.max_gib, 2.0);
    let row = manifest
        .rows
        .iter()
        .find(|row| row.name() == name)
        .expect("a row of the manifest");
    for registry in [true, false] {
        with_exec(|exec| {
            let selection = super::Selection::new(manifest, &opts, exec, registry);
            let selected = selection
                .calls
                .iter()
                .find(|call| call.row.name() == name)
                .expect("the row is selected");
            // The scaled plan exists: a scaled plan alone would be below
            // the cap.
            let plan = selected.plan.as_ref().expect("a scaled plan");
            assert!(
                (plan.numbers.footprint as f64 / (1u64 << 30) as f64) <= opts.max_gib,
                "the scaled footprint {} GiB is not below the cap",
                plan.numbers.footprint as f64 / (1u64 << 30) as f64
            );
            // The reference footprint is above it.
            assert!(
                (row.numbers.footprint as f64 / (1u64 << 30) as f64) > opts.max_gib,
                "the reference footprint {} GiB is not above the cap",
                row.numbers.footprint as f64 / (1u64 << 30) as f64
            );
            // The cap decision keeps the reference bytes and the cap.
            match &selected.blocker {
                Some(super::Blocker::AboveCap { bytes, cap_gib }) => {
                    assert_eq!(
                        *bytes, row.numbers.footprint,
                        "the cap names the reference bytes"
                    );
                    assert_eq!(*cap_gib, 2.0, "the cap");
                }
                other => panic!(
                    "the blocker is not AboveCap: {}",
                    match other {
                        Some(super::Blocker::Tier2 { bytes, .. }) => {
                            format!("Tier2 {bytes}")
                        }
                        Some(super::Blocker::PlanOnly { reason, .. }) => {
                            format!("PlanOnly {reason}")
                        }
                        Some(super::Blocker::NoPlan(problem)) => {
                            format!("NoPlan {problem}")
                        }
                        Some(super::Blocker::AboveCap { .. }) => "AboveCap".to_string(),
                        None => "none".to_string(),
                    }
                ),
            };
            if registry {
                let index = manifest
                    .rows
                    .iter()
                    .position(|row| row.name() == name)
                    .expect("a position");
                let want = manifest.plan(index).expect("the reference plan");
                assert_eq!(
                    selection.shapes()[index].0.as_ref(),
                    Some(&want),
                    "the registry shape is the reference plan"
                );
            }
        });
    }
}

/// The L2 call built from the transformed plan -- through the real
/// `call::seeded` path, reverse-B included -- has the same layout, strides,
/// indices, generated stream and conjugate view as the call the old
/// `row.at`-scaled plan builds.
#[test]
fn the_l2_call_matches_the_row_at_plan_s_layout_and_stream() {
    let manifest = SeedManifest::corpus();
    let row = manifest
        .rows
        .iter()
        .find(|row| row.name() == "pbc_r_ri_gdf_hf_corpus/coulomb.matrix")
        .expect("a row of the manifest");
    let l2 = call::L2 {
        factor: 0.5,
        reverse_b: true,
    };
    let scaled = |row: &Row| {
        let reference = &manifest.systems[&row.system];
        row.at(|domain| reference.get(domain).map(|&extent| l2.of(extent)))
    };
    let want = scaled(row).expect("the scaled plan");
    let index = manifest
        .rows
        .iter()
        .position(|candidate| candidate.name() == row.name())
        .expect("a position");
    let transformed = manifest
        .plan(index)
        .expect("the reference plan")
        .with_extents(|extent| l2.of(extent))
        .expect("the transformed plan");
    let base_seed = manifest.base_seed_default;
    with_exec(|exec| {
        let from_transformed = call::seeded::<Complex<f64>>(
            manifest,
            base_seed,
            call::CallSpec {
                row,
                plan: &transformed,
                metadata: &[],
                name: "layout-transformed",
            },
            exec,
            Some(l2),
        )
        .expect("the transformed call");
        let from_at = call::seeded::<Complex<f64>>(
            manifest,
            base_seed,
            call::CallSpec {
                row,
                plan: &want,
                metadata: &[],
                name: "layout-at",
            },
            exec,
            Some(l2),
        )
        .expect("the scaled call");
        // Reverse-B: B's first logical axis is contiguous (the storage
        // order is B's axes reversed); A keeps its canonical layout; C's
        // layout follows.
        assert_eq!(
            from_transformed.sized.lb.strides(),
            from_at.sized.lb.strides(),
            "B's layout"
        );
        assert_eq!(
            from_transformed.sized.lb.strides().first(),
            Some(&1),
            "B's first logical axis is contiguous: reverse-B took effect"
        );
        assert_eq!(
            from_transformed.sized.la.strides(),
            from_at.sized.la.strides(),
            "A's layout"
        );
        assert_eq!(
            from_transformed.sized.lc.strides(),
            from_at.sized.lc.strides(),
            "C's layout"
        );
        assert_eq!(from_transformed.sized.extents, from_at.sized.extents);
        assert_eq!(from_transformed.sized.labels, from_at.sized.labels);
        assert_eq!(from_transformed.a, from_at.a, "A's array");
        assert_eq!(from_transformed.b, from_at.b, "B's array");
        assert_eq!(
            from_transformed.arrays, from_at.arrays,
            "the generated tensor stream"
        );
        assert_eq!(
            from_transformed.conj_b, from_at.conj_b,
            "the conjugate view"
        );
        assert_eq!(
            from_transformed.sized.macs(),
            from_at.sized.macs(),
            "the MACs at the transformed extents"
        );
    });
}
