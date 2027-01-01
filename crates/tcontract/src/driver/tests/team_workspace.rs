//! The persistent-Team route (tcontract-rs#239, numa-workspace-v1 section 7):
//! worker buffers in the team's per-member slots, the packed `B` panel in its
//! per-domain storage, the column groups following the L3 domains.
//!
//! The domain map is injected: each pool is built over CPUs `0..4` with a
//! synthetic [`threadteam::Topology`] that cuts them into one or two L3
//! domains, so the placement under test does not depend on the host's caches.
//! A host whose mask lacks those CPUs cannot pin to them; the tests then say
//! so and return, rather than test an unplaced team.
use std::collections::{HashMap, HashSet};

use super::compat::{execute_resolved, Layout, Operand, Plan};
use crate::api::Scalar;
use crate::driver::team_trace;
use tcontract_exec::{ArenaProvider, BatchPolicy, Exec, Pool, WorkspaceProvider};
use tcontract_kernel::{
    Element, Families, KernelChoice, PartitionOpts, PartitionPolicy, Real, ResolvedGemm, C64,
};

const WIDTH: usize = 4;

/// The trace is process-wide and these are the lib's only team-route calls:
/// the module's tests run one at a time so a recording sees its own call.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

/// A team of four over CPUs `0..4`, with the L3 domains `caches`. `None`
/// when the host cannot place it there (fewer CPUs, or a mask without them).
fn team(caches: &[&[usize]]) -> Option<threadteam::Team> {
    use threadteam::{CoreId, Topology};
    let ids = |s: &[usize]| s.iter().map(|&c| CoreId::new(c)).collect::<Vec<_>>();
    let all = ids(&[0, 1, 2, 3]);
    let caches: Vec<Vec<CoreId>> = caches.iter().map(|c| ids(c)).collect();
    let caches: Vec<&[CoreId]> = caches.iter().map(Vec::as_slice).collect();
    let cores: Vec<Vec<CoreId>> = (0..4).map(|c| ids(&[c])).collect();
    let cores: Vec<&[CoreId]> = cores.iter().map(Vec::as_slice).collect();
    let topology = Topology::from_cpu_sets(&[&all], &[&all], &caches, &cores, &[]).ok()?;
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

/// A batched `ij,jk->ik` problem and its data.
#[derive(Clone, Copy, Debug)]
struct Case {
    id: &'static str,
    m: usize,
    n: usize,
    k: usize,
    batch: usize,
    beta: bool,
    dynamic: bool,
}

const fn case(id: &'static str, m: usize, n: usize, k: usize) -> Case {
    Case {
        id,
        m,
        n,
        k,
        batch: 1,
        beta: false,
        dynamic: false,
    }
}

fn value<T: Element>(i: usize) -> T {
    let r = T::Real::from_f64((i % 97) as f64 * 0.13 - 3.0);
    let im = T::Real::from_f64((i % 31) as f64 * 0.07 - 1.0);
    T::from_parts(r, if T::IS_COMPLEX { im } else { T::Real::ZERO })
}

/// `D = A B + beta C` of `c` on `exec`, returned as `D`.
fn run<T: Scalar + Families>(
    c: Case,
    exec: &mut Exec<'_>,
    ws: Option<&dyn WorkspaceProvider>,
) -> Vec<T> {
    let (m, n, k, h) = (c.m as i64, c.n as i64, c.k as i64, c.batch as i64);
    let la = Layout::col_major(&[m, k, h]);
    let lb = Layout::col_major(&[k, n, h]);
    let ld = Layout::col_major(&[m, n, h]);
    let (ia, ib, id) = (vec![0i64, 2, 3], vec![2i64, 1, 3], vec![0i64, 1, 3]);
    let a: Vec<T> = (0..la.storage_len() as usize).map(value).collect();
    let b: Vec<T> = (0..lb.storage_len() as usize)
        .map(|i| value(i + 7))
        .collect();
    let cv: Vec<T> = (0..ld.storage_len() as usize)
        .map(|i| value(i + 3))
        .collect();
    let mut d = vec![<T as Element>::zero(); ld.storage_len() as usize];
    let choice = KernelChoice::Id(c.id.into());
    let lc = c.beta.then(|| Operand::new(&ld, &id));
    let plan = Plan::new(
        Operand::new(&la, &ia),
        Operand::new(&lb, &ib),
        lc,
        Operand::new(&ld, &id),
    )
    .unwrap()
    .with_kernel(choice.clone())
    .unwrap()
    .with_threads(WIDTH);
    let rg = match c.dynamic {
        true => ResolvedGemm::<T::Real>::resolve_with::<T>(
            &choice,
            WIDTH,
            PartitionPolicy::DynamicTiles { job_m: 8, job_n: 8 },
            PartitionOpts::default(),
        )
        .unwrap(),
        false => plan.resolved::<T>().unwrap(),
    };
    let beta = match c.beta {
        true => value::<T>(5),
        false => <T as Element>::zero(),
    };
    // SAFETY: every buffer is sized by its layout and `D` is exclusive here.
    unsafe {
        execute_resolved(
            &plan,
            &rg,
            exec,
            ws,
            value::<T>(1),
            a.as_ptr(),
            b.as_ptr(),
            beta,
            if c.beta {
                cv.as_ptr()
            } else {
                std::ptr::null()
            },
            d.as_mut_ptr(),
        )
    }
    .expect("the driver serves this case");
    d
}

fn bits<T: Scalar>(v: &[T]) -> Vec<u8> {
    // SAFETY: `T` is a plain float or a pair of them; reading its bytes is fine.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
        .to_vec()
}

/// The plain-`Pool` route at `WIDTH` (the code path #239 leaves unchanged).
fn on_pool<T: Scalar + Families>(c: Case) -> Vec<T> {
    let tp = threadteam::Pool::builder()
        .threads(WIDTH)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap();
    let pool = Pool::borrow(&tp);
    let mut exec = Exec::new(&pool, WIDTH).unwrap();
    run::<T>(c, &mut exec, None)
}

fn on_team<T: Scalar + Families>(
    c: Case,
    team: &threadteam::Team,
    arena: &ArenaProvider,
) -> Vec<T> {
    let mut exec = Exec::from_token(team.exec(WIDTH), Some(arena), BatchPolicy::default());
    run::<T>(c, &mut exec, None)
}

/// The barrier-bearing team case: enough rows for `pm > 1` at width four.
const SPMD: Case = case("ref.f64.real.4x4", 203, 157, 311);

#[test]
fn two_domain_panels_are_written_only_by_their_own_members() {
    let _serial = serial();
    let Some(team) = team(&[&[0, 1], &[2, 3]]) else {
        eprintln!("skipped: CPUs 0..4 are not available to pin a two-domain team");
        return;
    };
    let arena = ArenaProvider::new();
    let mut got = Vec::new();
    let (cells, packs) = team_trace::record(|| got = on_team::<f64>(SPMD, &team, &arena));

    // Every participant ran one cell, from its own thread.
    assert_eq!(cells.len(), WIDTH, "one cell per participant: {cells:?}");
    let threads: HashSet<_> = cells.iter().map(|c| c.0).collect();
    assert_eq!(threads.len(), WIDTH, "four distinct threads");
    // Two domains, two members each, each with a panel of its own.
    let mut domain_of_thread = HashMap::new();
    let mut panel_of_domain: HashMap<usize, (usize, usize)> = HashMap::new();
    let mut key_of_domain = HashMap::new();
    for &(thread, _, ord, place, base, len) in &cells {
        assert_eq!(place.domain_width, 2, "{place:?}");
        assert!(len > 0, "a packing call has a panel");
        domain_of_thread.insert(thread, ord);
        assert_eq!(
            *key_of_domain.entry(ord).or_insert(place.domain),
            place.domain
        );
        let panel = *panel_of_domain.entry(ord).or_insert((base, len));
        assert_eq!(
            panel,
            (base, len),
            "one panel per domain, the same for its members"
        );
    }
    assert_eq!(panel_of_domain.len(), 2, "two domains: {cells:?}");
    let panels: Vec<_> = panel_of_domain.values().copied().collect();
    let disjoint = |(a, la): (usize, usize), (b, lb): (usize, usize)| a + la <= b || b + lb <= a;
    assert!(
        disjoint(panels[0], panels[1]),
        "the domains' panels overlap"
    );

    // Every packed slice lies in the packing thread's own domain's panel, and
    // each domain's panel was packed (by its members only, by the above).
    assert!(!packs.is_empty(), "the call packed B");
    let mut packed = HashSet::new();
    for (thread, ptr) in &packs {
        let ord = domain_of_thread[thread];
        let (base, len) = panel_of_domain[&ord];
        assert!(
            (base..base + len).contains(ptr),
            "a thread of domain {ord} wrote {ptr:#x} outside its panel {base:#x}+{len}"
        );
        for (&other, &(b, l)) in &panel_of_domain {
            if other != ord {
                assert!(
                    !(b..b + l).contains(ptr),
                    "domain {ord} wrote domain {other}'s panel"
                );
            }
        }
        packed.insert(ord);
    }
    assert_eq!(packed.len(), 2, "both domains packed their own panel");

    // The worker buffers came from the team, not from the provider.
    assert_eq!(
        arena.worker_slots(),
        0,
        "no provider worker slot on the team route"
    );
    // And the answer is the plain pool's, bit for bit.
    assert_eq!(
        bits(&got),
        bits(&on_pool::<f64>(SPMD)),
        "two domains change the result"
    );
}

/// The cases the bitwise checks run: the static team, a direct-`B` family, a
/// complex 1m-style family, `beta != 0`, the dynamic route, batch lanes and a
/// call too small to split (serial on the team).
fn cases() -> Vec<Case> {
    vec![
        SPMD,
        case("ref.f64.direct-b.4x4", 203, 157, 311),
        Case {
            beta: true,
            ..case("ref.f64.real.4x4", 61, 45, 37)
        },
        Case {
            dynamic: true,
            ..case("ref.f64.real.4x4", 70, 21, 45)
        },
        Case {
            batch: 256,
            ..case("ref.f64.real.4x4", 8, 8, 8)
        },
        case("ref.f64.real.4x4", 3, 2, 2),
    ]
}

fn assert_team_is_pool_bitwise(team: &threadteam::Team, what: &str) {
    let arena = ArenaProvider::new();
    for c in cases() {
        let want = on_pool::<f64>(c);
        let got = on_team::<f64>(c, team, &arena);
        assert_eq!(bits(&got), bits(&want), "{what}: {c:?}");
    }
    for c in [
        case("ref.c64.native.4x4", 26, 38, 21),
        Case {
            beta: true,
            ..case("ref.c64.i1m.2x4", 26, 38, 21)
        },
    ] {
        let want = on_pool::<C64>(c);
        let got = on_team::<C64>(c, team, &arena);
        assert_eq!(bits(&got), bits(&want), "{what}: {c:?}");
    }
    assert_eq!(
        arena.worker_slots(),
        0,
        "{what}: a provider worker slot was created"
    );
}

#[test]
fn one_domain_team_is_bitwise_the_pool_route() {
    let _serial = serial();
    let Some(team) = team(&[&[0, 1, 2, 3]]) else {
        eprintln!("skipped: CPUs 0..4 are not available to pin a one-domain team");
        return;
    };
    assert_team_is_pool_bitwise(&team, "one domain");
}

#[test]
fn one_domain_team_keeps_the_planner_grid_when_row_panels_are_fewer_than_the_team() {
    let _serial = serial();
    let Some(team) = team(&[&[0, 1, 2, 3]]) else {
        eprintln!("skipped: CPUs 0..4 are not available to pin a one-domain team");
        return;
    };
    let arena = ArenaProvider::new();
    // 8 rows are two 4-row MR panels at width 4: the planner chooses a 2 x 2
    // grid so every participant gets work, while a domain-based 4 x 1 row
    // split leaves half the row strips empty.
    let c = case("ref.f64.real.4x4", 8, 256, 256);
    let (cells, packs) = team_trace::record(|| {
        let got = on_team::<f64>(c, &team, &arena);
        let want = on_pool::<f64>(c);
        assert_eq!(
            bits(&got),
            bits(&want),
            "the planner grid changed the result"
        );
    });
    assert_eq!(cells.len(), WIDTH, "one cell per participant: {cells:?}");
    let threads: HashSet<_> = cells.iter().map(|c| c.0).collect();
    assert_eq!(threads.len(), WIDTH, "four distinct team threads");
    let pack_threads: HashSet<_> = packs.iter().map(|p| p.0).collect();
    assert_eq!(
        pack_threads.len(),
        WIDTH,
        "the 2 x 2 grid left a participant without packing work: {cells:?}"
    );
    let packed_slices: HashSet<_> = packs.iter().map(|p| p.1).collect();
    assert_eq!(
        packed_slices.len(),
        2,
        "the 2 x 2 grid should pack two distinct column-group slices: {packs:?}"
    );
    assert_eq!(
        arena.worker_slots(),
        0,
        "the underfilled grid left the team route"
    );
    assert!(
        team.workspace_stats().entries > 0,
        "the team's workspace was unused"
    );
}

#[test]
fn multi_domain_underfilled_team_uses_the_planner_grid() {
    let _serial = serial();
    let Some(team) = team(&[&[0, 1, 2], &[3]]) else {
        eprintln!("skipped: CPUs 0..4 are not available to pin a multi-domain team");
        return;
    };
    let arena = ArenaProvider::new();
    let c = case("ref.f64.real.4x4", 8, 256, 256);
    let (cells, _) = team_trace::record(|| {
        let got = on_team::<f64>(c, &team, &arena);
        let want = on_pool::<f64>(c);
        assert_eq!(
            bits(&got),
            bits(&want),
            "the multi-domain grid changed the result"
        );
    });
    assert_eq!(cells.len(), WIDTH, "one cell per participant: {cells:?}");
    assert_eq!(
        arena.worker_slots(),
        0,
        "the underfilled multi-domain grid left the team route"
    );
    assert!(
        arena.retained_panel_bytes() > 0,
        "the multi-domain planner grid did not use the lease panel"
    );
}

#[test]
fn multi_domain_underfilled_dynamic_team_runs_the_dynamic_jobs() {
    let _serial = serial();
    let Some(team) = team(&[&[0, 1, 2], &[3]]) else {
        eprintln!("skipped: CPUs 0..4 are not available to pin a multi-domain team");
        return;
    };
    let arena = ArenaProvider::new();
    let c = Case {
        dynamic: true,
        ..case("ref.f64.real.4x4", 8, 256, 256)
    };
    let (cells, _) = team_trace::record(|| {
        let got = on_team::<f64>(c, &team, &arena);
        let want = on_pool::<f64>(c);
        assert_eq!(
            bits(&got),
            bits(&want),
            "the multi-domain dynamic team changed the result"
        );
    });
    assert_eq!(cells.len(), WIDTH, "one cell per participant: {cells:?}");
    assert_eq!(
        arena.worker_slots(),
        0,
        "the underfilled dynamic team left the team route"
    );
    assert!(
        arena.retained_panel_bytes() > 0,
        "the multi-domain dynamic team did not use the lease panel"
    );
}

#[test]
fn two_domain_team_is_bitwise_the_pool_route() {
    let _serial = serial();
    let Some(team) = team(&[&[0, 1], &[2, 3]]) else {
        eprintln!("skipped: CPUs 0..4 are not available to pin a two-domain team");
        return;
    };
    assert_team_is_pool_bitwise(&team, "two domains");
}

#[test]
fn a_warm_team_creates_no_worker_slot_and_grows_nothing() {
    let _serial = serial();
    let Some(team) = team(&[&[0, 1], &[2, 3]]) else {
        eprintln!("skipped: CPUs 0..4 are not available to pin a two-domain team");
        return;
    };
    let arena = ArenaProvider::new();
    let warm = |c: Case| {
        // Two calls warm the team's entries and the lease's capacity.
        on_team::<f64>(c, &team, &arena);
        on_team::<f64>(c, &team, &arena);
        let before = (team.workspace_stats(), arena.stats(), arena.worker_slots());
        for _ in 0..5 {
            on_team::<f64>(c, &team, &arena);
        }
        let after = (team.workspace_stats(), arena.stats(), arena.worker_slots());
        assert_eq!(before, after, "a warm call grew something: {c:?}");
        assert_eq!(after.2, 0, "a provider worker slot was created: {c:?}");
    };
    for c in cases() {
        warm(c);
    }
    assert!(
        team.workspace_stats().entries > 0,
        "the team's workspace was used"
    );
}

#[test]
fn the_plain_pool_route_still_uses_the_provider() {
    let _serial = serial();
    let tp = threadteam::Pool::builder()
        .threads(WIDTH)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap();
    let pool = Pool::borrow(&tp);
    let mut exec = Exec::new(&pool, WIDTH).unwrap();
    let (cells, _) = team_trace::record(|| {
        run::<f64>(SPMD, &mut exec, None);
    });
    assert!(cells.is_empty(), "a plain token took the team route");
    assert!(
        pool.workspace().worker_slots() >= 1,
        "the provider lent no worker slot"
    );
}
