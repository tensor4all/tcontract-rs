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
    // Every shape a Faer plan (the default FaerLimit is unbounded since #304).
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

/// A column-major f64 `m x n x k` GEMM problem that the faer strategy plans.
fn f64_faer_problem(m: usize, n: usize, k: usize) -> crate::api::Problem {
    use crate::api::{CSpec, Labels, LayoutSpec, OperandSpec, Problem};

    let l = |d: &[usize]| OperandSpec::new(LayoutSpec::new(d, &[1, d[0] as isize], 0).unwrap());
    Problem::from_labels(
        DType::F64,
        l(&[m, k]),
        l(&[k, n]),
        CSpec::Absent,
        l(&[m, n]),
        &Labels::new(&[0, 2], &[2, 1], &[0, 1]),
    )
    .unwrap()
}

/// The width the production Faer decision (`batch_decision_within`) gives a
/// column-major f64 `m x n x k` product under `row`, on `budget` slots of `exec`.
fn decided_width(
    exec: &tcontract_exec::Exec<'_>,
    row: Row,
    (m, n, k): (usize, usize, usize),
    budget: usize,
) -> usize {
    let problem = f64_faer_problem(m, n, k);
    crate::strategy::faer::plan(&problem)
        .expect("faer plan")
        .width_within_row::<f64>(exec, budget, row)
}

/// The slow band's share of the work is bounded on f64, the one dtype with
/// parallel rows above 512, and `slow * work` at every size on the others
/// (tensor4all/tcontract-rs#215). Below the bound f64 is priced as before.
#[test]
fn slow_band_work_term_is_capped_on_f64_only_issue_215() {
    let time = |dtype, n: usize| {
        let row = row_of(&xeon(96), dtype).expect("row");
        (row, item_time(row, dtype, (n, n, n), (n as f64).powi(3)))
    };
    for dtype in [DType::F32, DType::C32, DType::C64] {
        let (row, t) = time(dtype, 2048);
        assert_eq!(t.slow_ns, row.fit.slow * t.work_ns, "{dtype:?}");
    }
    let (row, large) = time(DType::F64, 2048);
    assert_eq!(large.slow_ns, row.slow_cap_ns);
    let (row, small) = time(DType::F64, 192);
    assert_eq!(small.slow_ns, row.fit.slow * small.work_ns);
}

/// A team token of eight slots priced and rated as host class `class`, so a width
/// does not depend on the machine that runs the test.
fn with_class_exec<R>(
    class: tcontract_exec::host::HostClass,
    f: impl FnOnce(&tcontract_exec::Exec<'_>) -> R,
) -> R {
    use tcontract_exec::{BatchPolicy, WorkModel};

    let pool = threadteam::Pool::builder()
        .threads(8)
        .dispatch_costs(threadteam::DispatchCosts::for_class(class))
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .expect("pool");
    let team = pool.into_team(8).expect("team");
    let model =
        WorkModel::default().with_muladds_per_ns(tcontract_exec::host::muladds_per_ns_of(class));
    let policy = BatchPolicy::default().with_model(model);
    let exec = tcontract_exec::Exec::from_token(team.exec(8), None, policy);
    f(&exec)
}

/// The item width and the predicted nanoseconds at widths one and `budget`
/// (dispatch included) of an f64 `n^3` product on a host of class `key`.
fn cube_prediction(
    exec: &tcontract_exec::Exec<'_>,
    key: &CpuClass,
    n: usize,
    budget: usize,
) -> (usize, f64, f64) {
    let row = row_of(key, DType::F64);
    let width = crate::strategy::faer::plan(&f64_faer_problem(n, n, n))
        .expect("faer plan")
        .decision_with_row::<f64>(exec, budget, row)
        .item_threads;
    let muladds = (n as f64).powi(3);
    let at = |w: usize| match row {
        Some(row) => item_time(row, DType::F64, (n, n, n), muladds).at(w),
        None => muladds / exec.batch_policy().model.muladds_per_ns / w as f64,
    };
    let dispatch = std::num::NonZeroUsize::new(budget)
        .filter(|w| w.get() > 1)
        .map_or(0.0, |w| {
            exec.token_ref().dispatch_cost(w).as_secs_f64() * 1e9
        });
    (width, at(1), at(budget) + dispatch)
}

/// tensor4all/tcontract-rs#215: on the fitted Xeon class an f64 `N^3` product
/// uses its whole budget wherever that was measured faster, and the predicted
/// parallel time at `N >= 512` is within 1.25x of the measured one. The rows are
/// those of `experiments/faer-item-width/results/issue215-f64/square.csv`.
#[test]
fn large_f64_products_use_narrow_budgets_on_the_fitted_class_issue_215() {
    // (N, [(budget, measured ms at the full budget)])
    const MEASURED: [(usize, [(usize, f64); 5]); 4] = [
        (
            256,
            [(2, 0.213), (3, 0.159), (4, 0.115), (6, 0.0819), (8, 0.0658)],
        ),
        (
            512,
            [(2, 1.94), (3, 1.28), (4, 1.01), (6, 0.684), (8, 0.554)],
        ),
        (1024, [(2, 15.8), (3, 10.4), (4, 7.93), (6, 5.37), (8, 4.4)]),
        (
            2048,
            [(2, 132.0), (3, 89.5), (4, 68.2), (6, 43.0), (8, 34.7)],
        ),
    ];
    with_class_exec(tcontract_exec::host::HostClass::X86_64Avx512, |exec| {
        for (n, rows) in MEASURED {
            for (budget, measured_ms) in rows {
                let (width, _, parallel) = cube_prediction(exec, &xeon(96), n, budget);
                // 256^3 at two threads is the one row left serial: the band
                // still prices products of this size from the 2026-11 sweeps.
                let want = if (n, budget) == (256, 2) { 1 } else { budget };
                assert_eq!(width, want, "{n}^3 at budget {budget}");
                if n >= 512 {
                    let ratio = parallel * 1e-6 / measured_ms;
                    assert!(
                        (0.8..=1.25).contains(&ratio),
                        "{n}^3 at budget {budget}: predicted / measured {ratio}"
                    );
                }
            }
        }
    });
}

/// The CPU and dispatch classes of two hosts without a fitted row: evo2 (Ryzen AI
/// MAX+ 395) and keyaki (EPYC 7702P).
fn unfitted_hosts() -> [(&'static str, CpuClass, tcontract_exec::host::HostClass); 2] {
    use tcontract_exec::host::HostClass;

    let amd = |family, model, cpus| CpuClass {
        vendor: "AuthenticAMD".into(),
        family,
        model,
        cpus,
    };
    [
        ("evo2", amd(26, 112, 32), HostClass::X86_64Avx512),
        ("keyaki", amd(23, 49, 64), HostClass::X86_64Avx2),
    ]
}

/// A host without a row does not read the fitted terms at all: its width is the
/// token's ideal-division rule, so no change of a row can move it
/// (tensor4all/tcontract-rs#215).
#[test]
fn hosts_without_a_row_keep_ideal_division_issue_215() {
    for (host, key, class) in unfitted_hosts() {
        for dtype in [DType::F32, DType::F64, DType::C32, DType::C64] {
            assert_eq!(row_of(&key, dtype), None, "{host} {dtype:?}");
        }
        with_class_exec(class, |exec| {
            for n in [64_usize, 256, 512, 1024, 2048] {
                for budget in 1..=8 {
                    let (width, serial, _) = cube_prediction(exec, &key, n, budget);
                    assert_eq!(
                        width,
                        exec.width_for_within(budget, serial, 1),
                        "{host}: {n}^3 at budget {budget}"
                    );
                }
            }
        });
    }
}

/// Prints the item width and the predicted times of f64 `N^3` products at budgets
/// 1 to 8, for the fitted class, evo2 and keyaki (computed from their classes, on
/// any machine) and for the host that runs it:
/// `cargo test -p tcontract --lib print_item_width_tables -- --ignored --nocapture`.
#[test]
#[ignore = "prints tables for a report"]
fn print_item_width_tables() {
    use tcontract_exec::host::HostClass;

    let mut hosts = vec![("Xeon 9242", xeon(96), HostClass::X86_64Avx512)];
    hosts.extend(unfitted_hosts());
    if let Some(key) = CpuClass::detect() {
        hosts.push(("this host", key.clone(), HostClass::detect()));
    }
    for (host, key, class) in hosts {
        let row = match row_of(&key, DType::F64) {
            Some(_) => "fitted row",
            None => "no row, ideal division",
        };
        println!("\n{host}: {key:?}, {}, {row}", class.name());
        println!("| N | budget | execution_width | predicted w=1 / w=b (ms) |");
        println!("| ---: | ---: | ---: | ---: |");
        with_class_exec(class, |exec| {
            for n in [256, 512, 1024, 2048] {
                for budget in 1..=8 {
                    let (width, serial, parallel) = cube_prediction(exec, &key, n, budget);
                    println!(
                        "| {n} | {budget} | {width} | {:.4} / {:.4} |",
                        serial * 1e-6,
                        parallel * 1e-6
                    );
                }
            }
        });
    }
}

/// Regression for tensor4all/tcontract-rs#276: forced widths above one are not
/// measured for tall low-k products (`23810 x 12 x 1`, `16499 x 7 x 2`), so the
/// traffic floor stays in the advisory estimate (`Plan::estimate_with_traffic`)
/// and the production decision keeps them at width 1.
#[test]
fn tall_low_k_products_keep_width_one_without_measurements_issue_276() {
    let row = row_of(&xeon(96), DType::F64).expect("f64 row");
    let pool = threadteam::Pool::builder()
        .threads(4)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .expect("pool");
    let team = pool.into_team(4).expect("team");
    let exec = tcontract_exec::Exec::from_token(
        team.exec(4),
        None,
        tcontract_exec::BatchPolicy::default(),
    );

    // Control: the same path goes parallel on a product that pays.
    assert!(decided_width(&exec, row, (512, 32, 512), 4) > 1);
    for shape in [(23_810, 12, 1), (16_499, 7, 2)] {
        for budget in [2, 4] {
            assert_eq!(
                decided_width(&exec, row, shape, budget),
                1,
                "{shape:?} at budget {budget}"
            );
        }
    }
    // Low-intensity shapes inside the fitted `16..=512` band stay serial.
    for shape in [(16, 160, 448), (448, 16, 160), (160, 512, 16)] {
        assert_eq!(decided_width(&exec, row, shape, 4), 1, "{shape:?}");
    }
}

/// The fitted-row lookup is skipped where the decision does not use the row:
/// a forced strategy, a one-slot budget or a token without a team. A test spy
/// proves the lookup is not called and the decision matches the no-row one.
#[test]
fn decision_skips_the_fitted_row_lookup_when_the_row_is_unused() {
    use std::cell::Cell;
    use tcontract_exec::{BatchPolicy, BatchStrategy, Exec};

    let problem = f64_faer_problem(512, 32, 512);
    let plan = crate::strategy::faer::plan(&problem).expect("faer plan");
    let row = row_of(&xeon(96), DType::F64).expect("f64 row");

    let plain_pool = threadteam::Pool::builder()
        .threads(4)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .expect("pool");
    let plain = tcontract_exec::Pool::borrow(&plain_pool);
    let plain_exec = Exec::new(&plain, 4).expect("exec");

    let team_pool = threadteam::Pool::builder()
        .threads(4)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .expect("pool");
    let team = team_pool.into_team(4).expect("team");

    let check_skipped = |exec: &Exec<'_>, budget: usize| {
        let calls = Cell::new(0);
        let got = plan.decision_with_lookup::<f64>(exec, budget, || {
            calls.set(calls.get() + 1);
            Some(row)
        });
        assert_eq!(calls.get(), 0, "the fitted row was looked up");
        let explicit = plan.decision_with_row::<f64>(exec, budget, Some(row));
        assert_eq!(got, explicit);
    };

    // A plain token has no team, so faer runs every item serially.
    check_skipped(&plain_exec, 4);
    // A one-slot budget cannot give faer a team width.
    check_skipped(
        &Exec::from_token(team.exec(4), None, BatchPolicy::default()),
        1,
    );
    // Forced strategies never consult the item time.
    for strategy in [
        BatchStrategy::Sequential,
        BatchStrategy::Outer,
        BatchStrategy::Inner,
        BatchStrategy::Split {
            lanes: std::num::NonZeroUsize::new(2).unwrap(),
        },
    ] {
        let exec = Exec::from_token(team.exec(4), None, BatchPolicy::new(strategy));
        check_skipped(&exec, 4);
    }

    // Auto on a team of at least two slots reads the row.
    let auto = Exec::from_token(team.exec(4), None, BatchPolicy::default());
    let calls = Cell::new(0);
    let got = plan.decision_with_lookup::<f64>(&auto, 4, || {
        calls.set(calls.get() + 1);
        Some(row)
    });
    assert_eq!(calls.get(), 1, "Auto on a team must read the fitted row");
    assert_eq!(got, plan.decision_with_row::<f64>(&auto, 4, Some(row)));
}

/// [`Plan::batch_budget`] also skips the fitted-row lookup where the row is
/// unused: a forced strategy, a one-slot budget or a token without a team.
#[test]
fn batch_budget_skips_the_fitted_row_lookup_when_the_row_is_unused() {
    use std::cell::Cell;
    use tcontract_exec::{BatchPolicy, BatchStrategy, Exec};

    let problem = f64_faer_problem(64, 256, 32);
    let plan = crate::Plan::<f64>::new(&problem, &crate::PlanConfig::default()).unwrap();
    let row = row_of(&xeon(96), DType::F64).expect("f64 row");

    let plain_pool = threadteam::Pool::builder()
        .threads(4)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .expect("pool");
    let plain = tcontract_exec::Pool::borrow(&plain_pool);
    let plain_exec = Exec::new(&plain, 4).expect("exec");

    let team_pool = threadteam::Pool::builder()
        .threads(4)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .expect("pool");
    let team = team_pool.into_team(4).expect("team");

    let check_skipped = |exec: &Exec<'_>, budget: usize, expected: usize| {
        let calls = Cell::new(0);
        let got = plan.batch_budget_with_row_lookup(exec, budget, || {
            calls.set(calls.get() + 1);
            Some(row)
        });
        assert_eq!(calls.get(), 0, "the fitted row was looked up");
        assert_eq!(got, expected);
        let none = plan.batch_budget_with_row_lookup(exec, budget, || None);
        assert_eq!(got, none);
    };

    let plain_expected = plan.batch_budget(&plain_exec, 4);
    assert!((1..=4).contains(&plain_expected));
    check_skipped(&plain_exec, 4, plain_expected);
    check_skipped(
        &Exec::from_token(team.exec(4), None, BatchPolicy::default()),
        1,
        1,
    );
    for (strategy, expected) in [
        (BatchStrategy::Sequential, 1),
        (BatchStrategy::Outer, 4),
        (BatchStrategy::Inner, 4),
        (
            BatchStrategy::Split {
                lanes: std::num::NonZeroUsize::new(2).unwrap(),
            },
            4,
        ),
    ] {
        let exec = Exec::from_token(team.exec(4), None, BatchPolicy::new(strategy));
        check_skipped(&exec, 4, expected);
    }

    let auto = Exec::from_token(team.exec(4), None, BatchPolicy::default());
    let calls = Cell::new(0);
    let budget = plan.batch_budget_with_row_lookup(&auto, 4, || {
        calls.set(calls.get() + 1);
        Some(row)
    });
    assert_eq!(calls.get(), 1, "Auto on a team must read the fitted row");
    assert_eq!(budget, 4, "a fitted faer team keeps its budget");
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn host_row_affinity_child() {
    let Some(expected_row) = std::env::var_os("T4A_ROW_AFFINITY_EXPECT") else {
        return;
    };
    let expected_class = std::env::var_os("T4A_CLASS_AFFINITY_EXPECT").expect("class expectation");
    assert_eq!(
        format!("{:?}", host_row(DType::F64)),
        expected_row.to_string_lossy()
    );
    assert_eq!(
        format!("{:?}", CpuClass::detect()),
        expected_class.to_string_lossy()
    );
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn allowed_cpus() -> Option<Vec<usize>> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?
        .trim();
    let mut cpus = Vec::new();
    for part in line.split(',') {
        let part = part.trim();
        if let Some((lo, hi)) = part.split_once('-') {
            let lo: usize = lo.trim().parse().ok()?;
            let hi: usize = hi.trim().parse().ok()?;
            cpus.extend(lo..=hi);
        } else {
            cpus.push(part.parse().ok()?);
        }
    }
    (!cpus.is_empty()).then_some(cpus)
}

/// The fitted row is the same when the process is restricted to a subset of its
/// allowed CPUs (`taskset`): the class counts online CPUs, not the affinity set.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn host_row_is_unchanged_under_a_restricted_affinity() {
    let expected_row = format!("{:?}", host_row(DType::F64));
    let expected_class = format!("{:?}", CpuClass::detect());
    let cpus = allowed_cpus().expect("Cpus_allowed_list");
    let cpu = cpus[0].to_string();
    let exe = std::env::current_exe().expect("test binary");
    let out = std::process::Command::new("taskset")
        .args(["-c", &cpu])
        .arg(&exe)
        .args([
            "--exact",
            "strategy::faer_time::tests::host_row_affinity_child",
            "--nocapture",
        ])
        .env("T4A_ROW_AFFINITY_EXPECT", &expected_row)
        .env("T4A_CLASS_AFFINITY_EXPECT", &expected_class)
        .output();
    match out {
        Ok(out) if out.status.success() => {}
        Ok(out) => panic!(
            "restricted-affinity child failed: {}\nstdout: {}\nstderr: {}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => panic!("taskset: {err}"),
    }
}
