//! The other entry points on a persistent `Team` token (tcontract-rs#239
//! review): `Plan::execute_raw_in` with a caller-owned `Workspace` and
//! `FusedGemmPlan` keep their worker buffers in the team's workspace, so they
//! need no provider worker slot warmed and create none.
//!
//! Inputs are small integers, so every sum is exact whatever the order and the
//! results are asserted equal to an integer reference.
use t4a_desc::gemm::{GemmBatch, GemmJob, GemmOps, Trans};
use t4a_desc::ScalarKind;
use tcontract::{FusedGemmPlan, OutputContract, Plan, PlanConfig};
use tcontract_exec::{ArenaProvider, BatchPolicy, BatchStrategy, Exec, Workspace};

mod common;
use common::plans::matmul_problem;

const WIDTH: usize = 4;

fn team() -> Option<threadteam::Team> {
    threadteam::Pool::builder()
        .threads(WIDTH)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .ok()?
        .into_team(WIDTH)
        .ok()
}

/// A team of `WIDTH` over CPUs `0..4` with the injected L3 domains `caches`,
/// so the placement under test does not depend on the host's caches. `None`
/// when the host cannot pin the team there.
fn team_on(caches: &[&[usize]]) -> Option<threadteam::Team> {
    use threadteam::{CoreId, Topology};
    let ids = |s: &[usize]| s.iter().map(|&c| CoreId::new(c)).collect::<Vec<_>>();
    let all = ids(&[0, 1, 2, 3]);
    let cache_sets: Vec<Vec<CoreId>> = caches.iter().map(|c| ids(c)).collect();
    let cache_sets: Vec<&[CoreId]> = cache_sets.iter().map(Vec::as_slice).collect();
    let cores: Vec<Vec<CoreId>> = (0..WIDTH).map(|c| ids(&[c])).collect();
    let cores: Vec<&[CoreId]> = cores.iter().map(Vec::as_slice).collect();
    let topology = Topology::from_cpu_sets(&[&all], &[&all], &cache_sets, &cores, &[]).ok()?;
    let pool = threadteam::Pool::builder()
        .threads(WIDTH)
        .topology(topology)
        .cpus(&all)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .ok()?;
    let team = pool.into_team(WIDTH).ok()?;
    let want = caches.len();
    let got = team.exec(WIDTH).domains().len();
    if got != want {
        eprintln!("skipped: the team reports {got} domains, not the injected {want}");
        return None;
    }
    Some(team)
}

/// Column-major `A` (`m x k`), `B` (`k x n`) of small integers and their exact
/// product.
fn operands(m: usize, n: usize, k: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let a: Vec<f64> = (0..m * k).map(|i| (i % 5) as f64 - 2.0).collect();
    let b: Vec<f64> = (0..k * n).map(|i| (i % 7) as f64 - 3.0).collect();
    let mut d = vec![0.0; m * n];
    for j in 0..n {
        for i in 0..m {
            let s: i64 = (0..k)
                .map(|l| a[i + l * m] as i64 * b[l + j * k] as i64)
                .sum();
            d[i + j * m] = s as f64;
        }
    }
    (a, b, d)
}

/// A workspace sized by `workspace_req` on a Team token runs without
/// `prepare_for`; `prepare_for` on that token warms no provider worker slot.
#[test]
fn execute_raw_in_on_a_team_needs_no_provider_worker_slots() {
    let Some(team) = team_on(&[&[0, 1, 2, 3]]) else {
        eprintln!("skipped: CPUs 0..4 are not available to pin a one-domain team");
        return;
    };
    let (m, n, k) = (203usize, 157usize, 311usize);
    let plan = Plan::<f64>::new(&matmul_problem(m, n, k), &PlanConfig::packed()).unwrap();
    let arena = ArenaProvider::new();
    let mut exec = Exec::from_token(
        team.exec(WIDTH),
        Some(&arena),
        BatchPolicy::new(BatchStrategy::Inner),
    );
    let mut ws = Workspace::with_req(&plan.workspace_req(&exec, OutputContract::Initialized));
    assert_eq!(ws.slots(), 1);
    let before = ws.retained_bytes();
    ws.prepare_for(&mut exec);
    assert_eq!(ws.slots(), 1, "prepare_for warmed slots on a team token");
    assert_eq!(
        ws.retained_bytes(),
        before,
        "prepare_for grew the workspace"
    );

    let (a, b, want) = operands(m, n, k);
    let mut d = vec![f64::NAN; m * n];
    // SAFETY: the buffers cover the plan's column-major ranges; D is exclusive.
    unsafe {
        plan.execute_raw_in(
            &mut ws,
            &mut exec,
            1.0,
            a.as_ptr(),
            b.as_ptr(),
            0.0,
            core::ptr::null(),
            d.as_mut_ptr(),
            OutputContract::Initialized,
        )
    }
    .expect("a workspace_req-sized workspace serves a team token");
    assert_eq!(d, want);
    assert_eq!(
        arena.worker_slots(),
        0,
        "a provider worker slot was created"
    );
    assert!(
        team.workspace_stats().entries > 0,
        "the team's workspace was unused"
    );
}

/// An underfilled shape (fewer whole `MR` panels than the team width) keeps
/// the planner's `pm x pn` grid on the team route: `execute_raw_in` on a
/// `workspace_req`-sized workspace creates no provider worker slot and no
/// arena panel for the call.
#[test]
fn execute_raw_in_on_an_underfilled_team_shape_stays_on_the_team_route() {
    let Some(team) = team_on(&[&[0, 1, 2, 3]]) else {
        eprintln!("skipped: CPUs 0..4 are not available to pin a one-domain team");
        return;
    };
    let (m, n, k) = (48usize, 256usize, 256usize);
    let plan = Plan::<f64>::new(&matmul_problem(m, n, k), &PlanConfig::packed()).unwrap();
    let arena = ArenaProvider::new();
    let mut exec = Exec::from_token(
        team.exec(WIDTH),
        Some(&arena),
        BatchPolicy::new(BatchStrategy::Inner),
    );
    let mut ws = Workspace::with_req(&plan.workspace_req(&exec, OutputContract::Initialized));
    let before = ws.retained_bytes();
    ws.prepare_for(&mut exec);
    assert_eq!(ws.slots(), 1, "prepare_for warmed slots on a team token");
    assert_eq!(
        ws.retained_bytes(),
        before,
        "prepare_for grew the workspace"
    );

    let (a, b, want) = operands(m, n, k);
    let mut d = vec![f64::NAN; m * n];
    // SAFETY: the buffers cover the plan's column-major ranges; D is exclusive.
    unsafe {
        plan.execute_raw_in(
            &mut ws,
            &mut exec,
            1.0,
            a.as_ptr(),
            b.as_ptr(),
            0.0,
            core::ptr::null(),
            d.as_mut_ptr(),
            OutputContract::Initialized,
        )
    }
    .expect("a workspace_req-sized workspace serves an underfilled team shape");
    assert_eq!(d, want);
    assert_eq!(
        arena.worker_slots(),
        0,
        "a provider worker slot was created"
    );
    assert!(
        ws.retained_bytes().saturating_sub(before) < 4096,
        "the underfilled team call grew the workspace by {} bytes",
        ws.retained_bytes().saturating_sub(before)
    );
    assert!(
        team.workspace_stats().entries > 0,
        "the team's workspace was unused"
    );
}

/// A team spanning several L3 domains packs an underfilled planner grid in
/// the lease's shared panel; `prepare_for` warms that shared team set, so the
/// first `execute_raw_in` within the bound does not grow the workspace.
#[test]
fn execute_raw_in_on_a_multi_domain_team_warms_the_shared_panel() {
    let Some(team) = team_on(&[&[0, 1, 2], &[3]]) else {
        eprintln!("skipped: CPUs 0..4 are not available to pin a multi-domain team");
        return;
    };
    let (m, n, k) = (48usize, 256usize, 256usize);
    let plan = Plan::<f64>::new(&matmul_problem(m, n, k), &PlanConfig::packed()).unwrap();
    let arena = ArenaProvider::new();
    let mut exec = Exec::from_token(
        team.exec(WIDTH),
        Some(&arena),
        BatchPolicy::new(BatchStrategy::Inner),
    );
    let mut ws = Workspace::with_req(&plan.workspace_req(&exec, OutputContract::Initialized));
    let before = ws.retained_bytes();
    ws.prepare_for(&mut exec);
    assert_eq!(ws.slots(), 1, "prepare_for warmed slots on a team token");
    assert!(
        ws.retained_bytes() > before,
        "prepare_for did not warm the shared team set for a multi-domain team"
    );
    let prepared = ws.retained_bytes();

    let (a, b, want) = operands(m, n, k);
    let mut d = vec![f64::NAN; m * n];
    // SAFETY: the buffers cover the plan's column-major ranges; D is exclusive.
    unsafe {
        plan.execute_raw_in(
            &mut ws,
            &mut exec,
            1.0,
            a.as_ptr(),
            b.as_ptr(),
            0.0,
            core::ptr::null(),
            d.as_mut_ptr(),
            OutputContract::Initialized,
        )
    }
    .expect("a workspace_req-sized workspace serves a multi-domain team");
    assert_eq!(d, want);
    assert_eq!(
        arena.worker_slots(),
        0,
        "a provider worker slot was created"
    );
    assert!(
        ws.retained_bytes().saturating_sub(prepared) < 4096,
        "the multi-domain team call grew the workspace by {} bytes",
        ws.retained_bytes().saturating_sub(prepared)
    );
    assert!(
        team.workspace_stats().entries > 0,
        "the team's workspace was unused"
    );
}

/// The fused grouped GEMM on a Team token runs its workers on the team's
/// per-member slots: no provider worker slot, and the exact result, including
/// the `k == 0` job's output-only pass.
#[test]
fn fused_gemm_on_a_team_uses_the_team_workspace() {
    let Some(team) = team() else {
        eprintln!("skipped: no idle pool for a team of {WIDTH}");
        return;
    };
    let ops = GemmOps {
        a: Trans::N,
        b: Trans::N,
    };
    let shapes = [(64usize, 64usize, 64usize), (32, 32, 32), (4, 4, 0)];
    let mut jobs = Vec::new();
    let (mut ao, mut bo, mut co) = (0, 0, 0);
    for &(m, n, k) in &shapes {
        jobs.push(GemmJob::compact(ops, [ao, bo, co], m, n, k));
        (ao, bo, co) = (ao + m * k, bo + k * n, co + m * n);
    }
    let plan = FusedGemmPlan::<f64>::new(
        GemmBatch::new(ScalarKind::F64, ops, jobs).unwrap(),
        &PlanConfig::default(),
    )
    .unwrap();
    let (mut a, mut b, mut want) = (Vec::new(), Vec::new(), Vec::new());
    for &(m, n, k) in &shapes {
        let (aj, bj, dj) = operands(m, n, k);
        a.extend(aj);
        b.extend(bj);
        want.extend(dj);
    }
    let arena = ArenaProvider::new();
    let mut exec = Exec::from_token(team.exec(WIDTH), Some(&arena), BatchPolicy::default());
    let mut c = vec![7.0; co];
    plan.execute_into(&mut exec, 1.0, &a, &b, &mut c).unwrap();
    assert_eq!(c, want);
    assert_eq!(
        arena.worker_slots(),
        0,
        "a provider worker slot was created"
    );
    assert!(
        team.workspace_stats().entries > 0,
        "the team's workspace was unused"
    );
}
