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
/// GEMMs (`256^3` at budgets 4/8, `512^3`/`1024^3` at budget 4, `2048^3` at
/// budgets 2/3/4) no longer run serially because the slow-band work term is
/// capped at `slow_cap_ns`, while small/medium shapes (`slow * work <= cap`)
/// keep the exact fitted shape.
#[test]
fn large_f64_gemms_go_parallel_at_narrow_budgets_issue_215() {
    let row = row_of(&xeon(96), DType::F64).expect("f64 row");
    // Cascade Lake-AP team dispatch cost (`accept3m-f64`: 600 ns at w=2, 650 at w=3, 700 at w=4).
    let dispatch = |w: usize| 500.0 + 50.0 * w as f64;
    for (n, budget) in [
        (256usize, 4usize),
        (256, 8),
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

/// Regression for tensor4all/tcontract-rs#276: tall low-k f64 products
/// (`23810 x 12 x 1`, `16499 x 7 x 2`) are priced by operand/output traffic
/// rather than multiply-adds alone, matching the Xeon 9242 serial measurements
/// (102-116 us and 55 us) and unlocking parallel widths at budgets >= 2.
#[test]
fn tall_low_k_products_are_priced_by_traffic_issue_276() {
    let row = row_of(&xeon(96), DType::F64).expect("f64 row");
    // Cascade Lake-AP team dispatch cost (`accept3m-f64`: 600 ns at w=2, 700 at w=4).
    let dispatch = |w: usize| 500.0 + 50.0 * w as f64;

    // 23810 x 12 x 1 (measured 1T: 102-116 us; flop-only was 7.1 us).
    let t1 = item_time(row, DType::F64, (23_810, 12, 1), (23_810 * 12) as f64);
    assert!(
        (100_000.0..=125_000.0).contains(&t1.at(1)),
        "23810x12x1 at(1) = {} ns",
        t1.at(1)
    );
    for budget in [2usize, 4, 8, 16] {
        assert!(
            choose_within(t1, budget, dispatch) > 1,
            "23810x12x1 at budget {budget}"
        );
    }

    // 16499 x 7 x 2 (measured 1T: 55 us; flop-only was 5.8 us).
    let t2 = item_time(row, DType::F64, (16_499, 7, 2), (16_499 * 7 * 2) as f64);
    assert!(
        (45_000.0..=65_000.0).contains(&t2.at(1)),
        "16499x7x2 at(1) = {} ns",
        t2.at(1)
    );
    for budget in [2usize, 4, 8, 16] {
        assert!(
            choose_within(t2, budget, dispatch) > 1,
            "16499x7x2 at budget {budget}"
        );
    }
}
