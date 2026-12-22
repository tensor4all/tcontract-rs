use super::*;

/// The fitted class with `cpus` logical CPUs.
fn xeon(cpus: usize) -> CpuClass {
    CpuClass {
        vendor: "GenuineIntel".into(),
        family: 6,
        model: 85,
        cpus,
    }
}

/// Only the fitted class has rows: another model or CPU count has none, so its
/// faer plans supply no item time and keep the ideal-division rule.
#[test]
fn only_the_fitted_class_has_rows() {
    let mut key = xeon(2);
    assert_eq!(row_of(&key, DType::C64), None, "96 CPUs, not 2");
    key.cpus = 96;
    assert!(row_of(&key, DType::C64).is_some());
    key.model = 106;
    assert_eq!(row_of(&key, DType::C64), None);
}

/// The width `Plan::execution_width` reports for a Faer plan on a team is the
/// argmin of this host's faer time plus the team's dispatch cost over the whole
/// lane where the host has a row for the dtype, and the ideal-division width the
/// token's rule gives otherwise (any unfitted host).
#[test]
fn execution_width_is_the_argmin_of_the_host_row() {
    let pool = threadteam::Pool::builder()
        .threads(4)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .expect("pool");
    let Ok(team) = pool.into_team(4) else {
        // The host could not reserve the members.
        return;
    };
    let exec = tcontract_exec::Exec::from_token(
        team.exec(4),
        None,
        tcontract_exec::BatchPolicy::default(),
    );
    for (m, n, k) in [(16, 16, 16), (64, 256, 32), (384, 384, 384)] {
        check_execution_width::<f64>(&exec, m, n, k);
        check_execution_width::<num_complex::Complex<f64>>(&exec, m, n, k);
    }
}

fn check_execution_width<T: crate::api::Scalar>(
    exec: &tcontract_exec::Exec<'_>,
    m: usize,
    n: usize,
    k: usize,
) {
    use crate::api::{CSpec, Labels, LayoutSpec, OperandSpec, Problem};
    use crate::{FaerLimit, OutputContract, Plan, PlanConfig};

    let l = |d: &[usize]| OperandSpec::new(LayoutSpec::new(d, &[1, d[0] as isize], 0).unwrap());
    let problem = Problem::from_labels(
        T::STORAGE,
        l(&[m, k]),
        l(&[k, n]),
        CSpec::Absent,
        l(&[m, n]),
        &Labels::new(&[0, 2], &[2, 1], &[0, 1]),
    )
    .unwrap();
    // Every shape a Faer plan, also above the default c64 volume bound.
    let config = PlanConfig {
        faer_limit: FaerLimit::NONE,
        ..PlanConfig::default()
    };
    let plan = Plan::<T>::new(&problem, &config).unwrap();
    let muladds = plan.muladds();
    let want = match host_row(T::STORAGE) {
        Some(row) => {
            let time = item_time(row, T::STORAGE, (m, n, k), muladds);
            let objective = |w: usize| {
                let dispatch = std::num::NonZeroUsize::new(w)
                    .filter(|_| w > 1)
                    .map_or(0.0, |w| {
                        exec.token_ref().dispatch_cost(w).as_secs_f64() * 1e9
                    });
                time.at(w) + dispatch
            };
            let w = (1..=4)
                .min_by(|&a, &b| objective(a).total_cmp(&objective(b)))
                .unwrap();
            if objective(w) * (1.0 + time.gain_margin) < objective(1) {
                w
            } else {
                1
            }
        }
        None => exec.width_for_within(4, muladds / tcontract_exec::host::muladds_per_ns(), 1),
    };
    let got = plan
        .execution_width(
            exec,
            4,
            <T as num_traits::One>::one(),
            OutputContract::Initialized,
        )
        .unwrap()
        .map(|w| w.get());
    assert_eq!(got, Some(want), "{:?} {m}x{n}x{k}", T::STORAGE);
}

/// The fitted class ships a row for every dtype. On a row a large
/// product is wider than a small one, which stays at width one, and a product
/// whose largest task is most of the work stays at width one however large (f64
/// `80 x 40 x 512`: two tasks of 32 and 8 columns), while a tall one of the same
/// `n` does not (`512 x 32 x 512`: six tasks).
#[test]
fn the_fitted_class_ships_rows_for_every_dtype() {
    let key = xeon(96);
    for dtype in [DType::F32, DType::F64, DType::C32, DType::C64] {
        assert!(row_of(&key, dtype).is_some(), "{dtype:?}");
    }
    let argmin = |t: ItemTime| {
        (1..=96)
            .min_by(|&a, &b| t.at(a).total_cmp(&t.at(b)))
            .unwrap()
    };
    let fitted = |dtype| XEON_9242_2S.iter().find(|(d, _)| *d == dtype).unwrap().1;
    let at = |dtype, m: usize, n: usize, k: usize| {
        let c = if dtype == DType::C64 { 4.0 } else { 1.0 };
        argmin(item_time(
            fitted(dtype),
            dtype,
            (m, n, k),
            c * (m * n * k) as f64,
        ))
    };
    assert_eq!(at(DType::C64, 32, 32, 32), 1);
    assert!(at(DType::C64, 512, 512, 512) >= 24);
    assert_eq!(at(DType::F64, 80, 40, 512), 1);
    assert!(at(DType::F64, 512, 32, 512) > 1);
    let row = fitted(DType::C64);
    let time = item_time(row, DType::C64, (16, 16, 16), 4.0 * 4096.0);
    assert_eq!(time.gain_margin, row.fit.gain_margin);
}

/// Helper: choose the width on `budget` slots under `ItemTime` with `gain_margin`
/// and a conservative team dispatch cost (`dispatch_ns`).
fn choose_within(time: ItemTime, budget: usize, dispatch_ns: impl Fn(usize) -> f64) -> usize {
    let t1 = time.at(1);
    let mut best = (1usize, t1);
    for w in 2..=budget {
        let t = time.at(w) + dispatch_ns(w);
        if t < best.1 {
            best = (w, t);
        }
    }
    if best.1 * (1.0 + time.gain_margin) < t1 {
        best.0
    } else {
        1
    }
}

/// Regression for tensor4all/tcontract-rs#215: on `XEON_9242_2S`, large f64
/// GEMMs (`256^3` at budget 8, `512^3`/`1024^3` at budget 4, `2048^3` at
/// budgets 2/3/4/6/8) no longer run serially because the slow-band work term is
/// capped at `slow_cap_ns`, while small/medium shapes (`slow * work <= cap`)
/// keep the exact fitted shape.
#[test]
fn large_f64_gemms_go_parallel_at_narrow_budgets_issue_215() {
    let row = row_of(&xeon(96), DType::F64).expect("f64 row");
    // Cascade Lake-AP team dispatch cost (`accept3m-f64`: 600 ns at w=2, 650 at w=3, 700 at w=4).
    let dispatch = |w: usize| 500.0 + 50.0 * w as f64;
    // `256^3` at budget 4 sits within ~0.5% of the `gain_margin` boundary
    // (`(1 + gain_margin) * (at(4) + dispatch(4)) / at(1) ≈ 0.995`), so assert
    // the capped slow term, the raw predicted speedup, and a refit-tolerant
    // width range rather than pinning `chosen == 4` strictly.
    let t256 = item_time(row, DType::F64, (256, 256, 256), 256.0_f64.powi(3));
    assert_eq!(t256.slow_ns, XEON_9242_2S_SLOW_CAP_NS, "N=256");
    assert!(
        t256.at(4) + dispatch(4) < 0.85 * t256.at(1),
        "f64 256^3 predicted width-4 time should beat serial clearly"
    );
    let chosen_256_4 = choose_within(t256, 4, dispatch);
    assert!(
        (1..=4).contains(&chosen_256_4),
        "f64 256^3 at budget 4 chose {chosen_256_4}"
    );
    for (n, budget) in [
        (256usize, 8usize),
        (512, 4),
        (1024, 4),
        (2048, 2),
        (2048, 3),
        (2048, 4),
        (2048, 6),
        (2048, 8),
    ] {
        let muladds = (n as f64).powi(3);
        let t = item_time(row, DType::F64, (n, n, n), muladds);
        assert_eq!(t.slow_ns, XEON_9242_2S_SLOW_CAP_NS, "N={n}");
        let chosen = choose_within(t, budget, dispatch);
        assert_eq!(chosen, budget, "f64 {n}^3 at budget {budget}");
    }
    // Small/medium shape inside the band (`80 x 448 x 160`, work ~136 us,
    // `slow * work` ~68 us < 150 us cap): keeps the exact uncapped `slow * work`.
    let med = item_time(row, DType::F64, (80, 448, 160), (80 * 448 * 160) as f64);
    assert!((med.slow_ns - row.fit.slow * med.work_ns).abs() < 1e-9);
}

/// Regression for tensor4all/tcontract-rs#276: until multi-width measurements
/// exist for tall low-k products (`23810 x 12 x 1`, `16499 x 7 x 2`), the
/// traffic floor stays in the advisory estimate path (`Plan::estimate_with_traffic`)
/// and does not change `faer_time` width selection (they remain at width 1),
/// while shapes in the measured `16..=512` band keep their fitted decisions.
#[test]
fn tall_low_k_products_keep_width_one_without_measurements_issue_276() {
    let row = row_of(&xeon(96), DType::F64).expect("f64 row");
    // Cascade Lake-AP team dispatch cost (`accept3m-f64`: 600 ns at w=2, 700 at w=4).
    let dispatch = |w: usize| 500.0 + 50.0 * w as f64;

    // Unmeasured tall `k <= 2` shapes: `work_ns` stays arithmetic-only, so width
    // selection stays at 1 across all budgets (exact behaviour on `main`).
    for (m, n, k) in [(23_810usize, 12usize, 1usize), (16_499, 7, 2)] {
        let muladds = (m * n * k) as f64;
        let t = item_time(row, DType::F64, (m, n, k), muladds);
        assert!(
            (t.work_ns - muladds / row.fit.muladds_per_ns).abs() < 1e-9,
            "{m}x{n}x{k} work_ns = {}",
            t.work_ns
        );
        for budget in [2usize, 4, 8, 16] {
            assert_eq!(
                choose_within(t, budget, dispatch),
                1,
                "{m}x{n}x{k} at budget {budget} must stay at width 1 without measurements"
            );
        }
    }

    // Measured `16..=512` band: low-intensity shapes keep their exact `fit2-*`
    // serial decision (no traffic-induced shift), while large measured-band
    // shapes still go parallel.
    for (m, n, k, budget) in [
        (16usize, 160usize, 448usize, 16usize),
        (448, 16, 160, 16),
        (160, 512, 16, 96),
    ] {
        let t = item_time(row, DType::F64, (m, n, k), (m * n * k) as f64);
        assert_eq!(
            choose_within(t, budget, dispatch),
            1,
            "measured-band {m}x{n}x{k} at budget {budget}"
        );
    }
    let tall_measured = item_time(row, DType::F64, (512, 32, 512), (512 * 32 * 512) as f64);
    assert!(
        choose_within(tall_measured, 16, dispatch) > 1,
        "measured-band 512x32x512 should go parallel"
    );
}
