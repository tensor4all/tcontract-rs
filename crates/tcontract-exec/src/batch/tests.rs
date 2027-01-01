use super::*;

fn budget(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

/// Dispatch cost of the test rule: 500 ns per participant, so wider teams cost
/// more and a batch does not always fill the budget.
fn test_cost_ns(width: usize) -> u64 {
    500 * width as u64
}

/// The test width rule: `threadteam`'s own pure rule over a flat cost.
fn test_width(serial_ns: f64, sections: u32, budget: usize) -> usize {
    threadteam::width_for_by(
        core::time::Duration::from_nanos(serial_ns.max(0.0) as u64),
        sections,
        NonZeroUsize::new(budget.max(1)).unwrap(),
        |w| core::time::Duration::from_nanos(test_cost_ns(w.get())),
    )
    .get()
}

/// `batch_decision` over the test rule, on `budget` slots.
fn bd(policy: &BatchPolicy, budget: NonZeroUsize, query: &BatchQuery) -> BatchDecision {
    let b = budget.get();
    decide(
        policy,
        b,
        &Rules {
            widths: &|ns, sections| test_width(ns, sections, b),
            dispatch_ns: &|w| test_cost_ns(w) as f64,
        },
        query,
    )
}

/// Independent copy of the legacy packed computation.
///
/// `plan/mod.rs:641` narrows the `Exec` with `width_for(total_ns)`, then
/// `driver/batch.rs:38` recomputes the width against that narrowed budget
/// and applies the tiny/balanced rule. Returns `(lanes, item_threads)` where
/// `item_threads` is the narrowed team width the route uses with one lane.
fn legacy_packed(items: usize, item_muladds: f64, host_budget: usize) -> (usize, usize) {
    // `ns_per_flop()` applies to flops, and the packed driver counts two flops
    // per multiply-add.
    let item_ns = item_muladds / crate::host::muladds_per_ns();
    let total_ns = item_ns * items as f64;
    let narrowed = legacy_width_for(total_ns, host_budget);
    if items < 2 || narrowed < 2 {
        return (1, narrowed);
    }
    let width = legacy_width_for(total_ns, narrowed);
    if width < 2 {
        return (1, narrowed);
    }
    let tiny = legacy_width_for(item_ns, host_budget) < 2;
    let lanes = items.min(width);
    let balanced = 10 * items >= 9 * lanes * items.div_ceil(lanes);
    let lanes = if tiny || (items >= narrowed && balanced) {
        lanes
    } else {
        1
    };
    (lanes, if lanes > 1 { 1 } else { narrowed })
}

/// The test rule, written out: the least objective among widths that pay.
fn legacy_width_for(serial_ns: f64, budget: usize) -> usize {
    let mut best = (1usize, serial_ns);
    for k in 2..=budget {
        let d = test_cost_ns(k) as f64;
        if serial_ns >= threadteam::PAYS * d {
            let obj = d + serial_ns / k as f64;
            if obj < best.1 {
                best = (k, obj);
            }
        }
    }
    best.0
}

#[test]
fn auto_matches_legacy_packed_table() {
    let policy = BatchPolicy::default();
    let items = [0usize, 1, 2, 3, 7, 8, 9, 16, 64, 512];
    let muladds = [
        1.0,
        64.0,
        4_096.0,
        32_768.0,
        262_144.0,
        1_000_000.0,
        8_000_000.0,
    ];
    let budgets = [1usize, 2, 3, 4, 8, 16];
    for &h in &items {
        for &m in &muladds {
            for &b in &budgets {
                let query = BatchQuery::new(h, m).with_balanced_lanes(true);
                let got = bd(&policy, budget(b), &query);
                let want = legacy_packed(h, m, b);
                assert_eq!(
                    (got.lanes, got.item_threads),
                    (want.0, want.1),
                    "items={h} item_muladds={m} budget={b}"
                );
            }
        }
    }
}

#[test]
fn generic_auto_matches_tenferro_auto_lanes_table() {
    // tenferro's `CpuBatchThresholds` defaults: 50 ns per item, 16
    // multiply-adds per ns, 8 us per lane. This is the table at
    // tenferro-rs `dot_runtime/tests.rs:3025` (`auto_lane_count_needs_enough_work_per_lane`).
    let model = WorkModel::default()
        .with_item_overhead_ns(50.0)
        .with_muladds_per_ns(16.0)
        .with_min_work_per_lane_ns(8_000.0);
    let policy = BatchPolicy::new(BatchStrategy::Auto).with_model(model);
    let lanes = |item_muladds: f64, batch: usize, threads: usize| {
        bd(
            &policy,
            budget(threads),
            &BatchQuery::new(batch, item_muladds),
        )
        .lanes
    };
    // 4^3 = 64 multiply-adds: per-call overhead dominates, so many items
    // fill a lane.
    assert_eq!(lanes(64.0, 1024, 4), 4);
    assert_eq!(lanes(64.0, 64, 4), 1);
    // Larger items need fewer per lane (16^3 is 306 ns, so 27 per lane);
    // lanes never exceed the threads.
    assert_eq!(lanes(32_768.0, 8, 16), 2);
    assert_eq!(lanes(4_096.0, 128, 8), 4);
    // One lane of work is no fan-out.
    assert_eq!(lanes(4_096.0, 32, 8), 1);
    // Two items of tiny work still pass the item gate but not the work
    // gate: zero minimum work lets the item thresholds decide alone.
    let no_work_gate =
        BatchPolicy::new(BatchStrategy::Auto).with_model(model.with_min_work_per_lane_ns(0.0));
    assert_eq!(
        bd(&no_work_gate, budget(4), &BatchQuery::new(64, 64.0)).lanes,
        4
    );
    assert_eq!(
        bd(&no_work_gate, budget(4), &BatchQuery::new(1, 64.0)).lanes,
        1
    );
}

/// Independent copy of the pre-#123 faer schedule.
///
/// `strategy/faer.rs` computed `inner = width_for(item_ns)` and
/// `total = width_for(item_ns * count)` and picked outer lanes only when
/// `inner == 1 && total > 1 && count > 1`. Returns `(lanes, item_threads)`.
fn legacy_faer(count: usize, item_muladds: f64, budget: usize) -> (usize, usize) {
    let item_ns = item_muladds / crate::host::muladds_per_ns();
    let total_ns = item_ns * count as f64;
    let inner = legacy_width_for(item_ns, budget);
    let total = legacy_width_for(total_ns, budget);
    if inner == 1 && total > 1 && count > 1 {
        (total.min(count), 1)
    } else {
        (1, inner)
    }
}

/// Where only one faer route is possible (one item, one slot, no width the
/// item or the batch pays for, or an item no width divides) the new rule keeps
/// the old route unchanged.
#[test]
fn faer_auto_keeps_the_single_possible_route() {
    let policy = BatchPolicy::default();
    let items = [1usize, 2, 3, 8, 16, 64, 512];
    let muladds = [
        1.0,
        64.0,
        4_096.0,
        32_768.0,
        262_144.0,
        1_000_000.0,
        8_000_000.0,
    ];
    let budgets = [1usize, 2, 3, 4, 8, 16];
    let mut checked = 0usize;
    for &count in &items {
        for &m in &muladds {
            for &b in &budgets {
                let item_ns = m / crate::host::muladds_per_ns();
                let inner = legacy_width_for(item_ns, b);
                let total = legacy_width_for(item_ns * count as f64, b);
                if inner > 1 && count > 1 && total > 1 {
                    continue;
                }
                let query = BatchQuery::new(count, m).with_outer_only_when_item_serial(true);
                let got = bd(&policy, budget(b), &query);
                let want = legacy_faer(count, m, b);
                assert_eq!(
                    (got.lanes, got.item_threads),
                    (want.0, want.1),
                    "count={count} item_muladds={m} budget={b}"
                );
                checked += 1;
            }
        }
    }
    assert!(
        checked > 100,
        "the single-route table checked only {checked} cases"
    );
}

/// The production faer query on a team token of `class` and `budget` slots,
/// with the shared cost model of that class and the measured dispatch row.
/// Returns the decision after `Plan::batch_budget`'s stage-one narrowing.
fn faer_decision_for_class(
    class: crate::host::HostClass,
    budget: usize,
    items: usize,
    item_muladds: f64,
) -> BatchDecision {
    let rate = crate::host::muladds_per_ns_of(class);
    let costs = threadteam::DispatchCosts::for_class(class);
    let kind = threadteam::DispatchKind::Team;
    let dispatch = |w: usize| {
        let d = costs.cost(kind, NonZeroUsize::new(w).unwrap_or(NonZeroUsize::MIN));
        if d == core::time::Duration::MAX {
            f64::INFINITY
        } else {
            d.as_secs_f64() * 1e9
        }
    };
    let widths = |ns: f64, sections: u32| {
        let d = if ns.is_nan() || ns <= 0.0 {
            core::time::Duration::ZERO
        } else {
            core::time::Duration::from_secs_f64(ns * 1e-9)
        };
        threadteam::width_for_by(d, sections, NonZeroUsize::new(budget).unwrap(), |w| {
            costs.cost(kind, w)
        })
        .get()
    };
    let rules = Rules {
        widths: &widths,
        dispatch_ns: &dispatch,
    };
    let policy = BatchPolicy::default().with_model(WorkModel::default().with_muladds_per_ns(rate));
    let item_ns = item_muladds / rate;
    // No fitted row on these classes: `Plan::batch_budget` narrows Auto over
    // the whole batch with one section before the faer decision.
    let narrowed = widths(item_ns * items as f64, 1);
    let query = BatchQuery::new(items, item_muladds)
        .with_item_parallel(true)
        .with_outer_only_when_item_serial(true)
        .with_item_sections(1);
    decide(&policy, narrowed, &rules, &query)
}

/// #308: the faer chooser compares the predicted time of the items over lanes
/// (`ceil(items / lanes)` item times plus one dispatch) with the team route
/// (`items` times one item at its team width plus a dispatch per item). Fixed
/// cases on the measured x86_64-avx512 row at 8 threads: `b = 16` and `b = 64`
/// take lanes, `b = 12` takes the team; the Apple row at 4 threads takes lanes
/// for the gate batches `b = 16, 32, 64`.
#[test]
fn faer_auto_chooses_lanes_or_team_by_predicted_time() {
    let c64_n64 = 4.0 * 64.0 * 64.0 * 64.0;
    for &(items, lanes) in &[(16usize, true), (64, true), (32, true), (12, false)] {
        let d = faer_decision_for_class(crate::host::HostClass::X86_64Avx512, 8, items, c64_n64);
        if lanes {
            assert_eq!(
                d,
                BatchDecision {
                    lanes: 8,
                    item_threads: 1
                },
                "x86 b={items}"
            );
        } else {
            assert_eq!(d.lanes, 1, "x86 b={items}: {d:?}");
            assert_eq!(d.item_threads, 8, "x86 b={items}: {d:?}");
        }
    }
    for items in [16usize, 32, 64] {
        let d = faer_decision_for_class(crate::host::HostClass::Aarch64Apple, 4, items, c64_n64);
        assert_eq!(
            d,
            BatchDecision {
                lanes: 4,
                item_threads: 1
            },
            "apple b={items}"
        );
    }
    // One item, and a batch with only one lane available, stay on the team.
    let one = faer_decision_for_class(crate::host::HostClass::X86_64Avx512, 8, 1, c64_n64);
    assert_eq!((one.lanes, one.item_threads), (1, 8));
    let one_slot = faer_decision_for_class(crate::host::HostClass::X86_64Avx512, 1, 16, c64_n64);
    assert_eq!((one_slot.lanes, one_slot.item_threads), (1, 1));
}

/// Count before you time: prints the route the default faer chooser takes for
/// the 0.24.0 gate shapes (c64 64^3 batches) on both host rows, with the
/// dispatch and serial rate of each class. Run with `--nocapture`.
#[test]
fn faer_auto_gate_shape_choices() {
    let c64_n64 = 4.0 * 64.0 * 64.0 * 64.0;
    for (name, class, budget) in [
        ("x86_64-avx512", crate::host::HostClass::X86_64Avx512, 8),
        ("aarch64-apple", crate::host::HostClass::Aarch64Apple, 4),
    ] {
        for items in [12usize, 16, 32, 64] {
            let d = faer_decision_for_class(class, budget, items, c64_n64);
            let route = if d.lanes > 1 { "lanes" } else { "team" };
            println!(
                "count: {name} {budget}T c64 64x64x64 b={items}: {route} \
                 (lanes={}, item_threads={})",
                d.lanes, d.item_threads
            );
        }
    }
}

#[test]
fn faer_auto_keeps_one_item_on_the_team() {
    // A large item: the inner route, with the width of one item.
    let query = BatchQuery::new(4, 1_000_000.0).with_outer_only_when_item_serial(true);
    let d = bd(&BatchPolicy::default(), budget(8), &query);
    assert!(d.item_threads > 1, "{d:?}");
    assert_eq!(d.lanes, 1);
}

#[test]
fn exec_carries_the_policy_and_budget_keeps_it() {
    let sp = threadteam::Pool::builder().threads(4).build().unwrap();
    let pool = crate::Pool::borrow(&sp);
    let exec = crate::Exec::new(&pool, 4)
        .unwrap()
        .with_batch_policy(BatchPolicy::new(BatchStrategy::Outer));
    assert_eq!(exec.batch_policy().strategy, BatchStrategy::Outer);
    let narrowed = exec.limit(2.try_into().unwrap());
    assert_eq!(narrowed.budget(), 2);
    assert_eq!(narrowed.batch_policy().strategy, BatchStrategy::Outer);
    assert_eq!(
        crate::Exec::serial().batch_policy().strategy,
        BatchStrategy::Auto
    );
}

#[test]
fn forced_strategies_are_clamped_not_fallen_back() {
    let query = BatchQuery::new(3, 1_000.0);
    // Sequential ignores the budget and the item count.
    assert_eq!(
        bd(
            &BatchPolicy::new(BatchStrategy::Sequential),
            budget(8),
            &query
        ),
        BatchDecision {
            lanes: 1,
            item_threads: 1
        }
    );
    // Outer uses min(items, budget), each item serial.
    assert_eq!(
        bd(&BatchPolicy::new(BatchStrategy::Outer), budget(8), &query),
        BatchDecision {
            lanes: 3,
            item_threads: 1
        }
    );
    // Inner is one lane with the whole budget.
    assert_eq!(
        bd(&BatchPolicy::new(BatchStrategy::Inner), budget(8), &query),
        BatchDecision {
            lanes: 1,
            item_threads: 8
        }
    );
    // Split is clamped to the items and the budget, then shares the rest.
    assert_eq!(
        bd(
            &BatchPolicy::new(BatchStrategy::Split { lanes: budget(8) }),
            budget(8),
            &query
        ),
        BatchDecision {
            lanes: 3,
            item_threads: 2
        }
    );
    // A split wider than the budget clamps to the budget.
    let many = BatchQuery::new(64, 1_000.0);
    assert_eq!(
        bd(
            &BatchPolicy::new(BatchStrategy::Split { lanes: budget(64) }),
            budget(4),
            &many
        ),
        BatchDecision {
            lanes: 4,
            item_threads: 1
        }
    );
    // Empty items clamp to one lane, never zero.
    let empty = BatchQuery::new(0, 1.0);
    assert_eq!(
        bd(&BatchPolicy::new(BatchStrategy::Outer), budget(4), &empty),
        BatchDecision {
            lanes: 1,
            item_threads: 1
        }
    );
    assert_eq!(
        bd(
            &BatchPolicy::new(BatchStrategy::Split { lanes: budget(2) }),
            budget(4),
            &empty
        ),
        BatchDecision {
            lanes: 1,
            item_threads: 4
        }
    );
}

#[test]
fn every_decision_fits_the_budget() {
    // A route that honours a decision runs `lanes` lanes of `item_threads`
    // item threads (faer does), so the split must never exceed the budget the
    // route was given: that is what keeps the call inside the host's pool.
    let budgets = [1usize, 2, 3, 4, 8, 16];
    let items = [0usize, 1, 2, 3, 7, 8, 16, 64];
    let policies = [
        BatchStrategy::Auto,
        BatchStrategy::Sequential,
        BatchStrategy::Outer,
        BatchStrategy::Inner,
        BatchStrategy::Split { lanes: budget(1) },
        BatchStrategy::Split { lanes: budget(2) },
        BatchStrategy::Split { lanes: budget(8) },
    ];
    for &b in &budgets {
        for &n in &items {
            for strategy in policies {
                let d = bd(
                    &BatchPolicy::new(strategy),
                    budget(b),
                    &BatchQuery::new(n, 512.0),
                );
                assert!(
                    d.lanes >= 1 && d.lanes * d.item_threads <= b,
                    "strategy {strategy:?}, budget {b}, items {n}: {d:?}"
                );
            }
        }
    }
}

#[test]
fn forced_strategies_use_the_original_budget() {
    // Auto narrows the whole batch to five lanes (the width its total work
    // pays for), but Outer is evaluated against the original host budget of eight.
    // The item is 40 000 multiply-adds at the 27 per ns of the `generic` row (about 1.5 us),
    // scaled to this host class's rate so that its serial time does not depend on the class.
    let query = BatchQuery::new(9, 40_000.0 * crate::host::muladds_per_ns() / 27.0)
        .with_balanced_lanes(true);
    let auto = bd(&BatchPolicy::default(), budget(8), &query);
    assert_eq!((auto.lanes, auto.item_threads), (5, 1));
    let outer = bd(&BatchPolicy::new(BatchStrategy::Outer), budget(8), &query);
    assert_eq!((outer.lanes, outer.item_threads), (8, 1));
}

#[test]
fn item_parallel_capability_keeps_item_threads_one() {
    // A moderate single item widens the narrow route to the team budget; a
    // route that forbids item parallelism keeps one thread.
    let query = BatchQuery::new(1, 1_000_000.0);
    let allowed = bd(&BatchPolicy::default(), budget(8), &query);
    assert!(allowed.item_threads > 1, "{allowed:?}");
    let forbidden = query.with_item_parallel(false);
    let d = bd(&BatchPolicy::default(), budget(8), &forbidden);
    assert_eq!((d.lanes, d.item_threads), (1, 1));
}

#[test]
fn work_gate_reduces_lanes_and_disabling_it_does_not() {
    let query = BatchQuery::new(8, 8_000_000.0).with_balanced_lanes(true);
    let disabled = WorkModel::default();
    let enabled = WorkModel::default().with_min_work_per_lane_ns(1_000_000.0);
    let d0 = bd(
        &BatchPolicy::new(BatchStrategy::Auto).with_model(disabled),
        budget(8),
        &query,
    );
    let d1 = bd(
        &BatchPolicy::new(BatchStrategy::Auto).with_model(enabled),
        budget(8),
        &query,
    );
    assert!(d0.lanes > d1.lanes, "{d0:?} vs {d1:?}");
}

#[test]
fn balanced_lanes_can_hold_a_lane_back() {
    // Nine items on eight lanes leave one lane with two: the packed rule
    // keeps the team instead of cutting an unbalanced batch.
    let query = BatchQuery::new(9, 1_000_000.0).with_item_parallel(true);
    let packed = bd(
        &BatchPolicy::new(BatchStrategy::Auto).with_model(WorkModel::default()),
        budget(8),
        &query.with_balanced_lanes(true),
    );
    let generic = bd(
        &BatchPolicy::new(BatchStrategy::Auto).with_model(WorkModel::default()),
        budget(8),
        &query.with_balanced_lanes(false),
    );
    assert_eq!(packed.lanes, 1);
    assert!(generic.lanes > 1, "{generic:?}");
}

/// With an item time, the item width is the argmin of `at(w) + D(w)` over the
/// budget, not the ideal-division width. Hand values: 64 µs of work as 4 equal
/// tasks, 2 µs of parallel setup, D(w) = 500 w ns:
/// w=1: 64000; w=2: 2000 + 32000 + 1000 = 35000; w=3 (two rounds):
/// 2000 + 32000 + 1500 = 35500; w=4: 2000 + 16000 + 2000 = 20000;
/// w=5..8: 2000 + 16000 + 500 w > 20000.
#[test]
fn an_item_time_is_minimised_over_the_budget() {
    let time = ItemTime::new(0.0, 64_000.0).with_parallel(2_000.0, 4, 0.0);
    let policy = BatchPolicy::default();
    for strategy_query in [
        BatchQuery::new(1, 1.0).with_outer_only_when_item_serial(true),
        BatchQuery::new(1, 1.0),
    ] {
        let query = strategy_query.with_item_time(time);
        assert_eq!(bd(&policy, budget(8), &query).item_threads, 4);
        assert_eq!(bd(&policy, budget(3), &query).item_threads, 2);
    }
    // The ideal rule would take the whole budget for the same 64 µs.
    let ideal = BatchQuery::new(1, 64_000.0 * crate::host::muladds_per_ns())
        .with_outer_only_when_item_serial(true);
    assert_eq!(bd(&policy, budget(8), &ideal).item_threads, 8);
}

/// A width above one must beat width one by more than the time's gain margin.
/// Hand values as above: w=4 is 20000 against 64000. A margin of 2 keeps it
/// (20000 * 3 = 60000 < 64000), one of 2.2 does not (20000 * 3.2 = 64000).
#[test]
fn a_gain_margin_keeps_width_one_unless_the_gain_exceeds_it() {
    let time = ItemTime::new(0.0, 64_000.0).with_parallel(2_000.0, 4, 0.0);
    let query = |margin| {
        BatchQuery::new(1, 1.0)
            .with_outer_only_when_item_serial(true)
            .with_item_time(time.with_gain_margin(margin))
    };
    let policy = BatchPolicy::default();
    assert_eq!(bd(&policy, budget(8), &query(2.0)).item_threads, 4);
    assert_eq!(bd(&policy, budget(8), &query(2.2)).item_threads, 1);
}

/// A slow regime below a width moves the argmin past it.
#[test]
fn a_slow_regime_below_a_width_is_skipped() {
    let time = ItemTime::new(0.0, 64_000.0)
        .with_parallel(0.0, 8, 0.0)
        .with_slow_below(8, 64_000.0, 0.0);
    let query = BatchQuery::new(1, 1.0)
        .with_outer_only_when_item_serial(true)
        .with_item_time(time);
    assert_eq!(
        bd(&BatchPolicy::default(), budget(8), &query).item_threads,
        8
    );
    assert_eq!(
        bd(&BatchPolicy::default(), budget(7), &query).item_threads,
        1
    );
}

/// The slow path's per-participant term moves the argmin to the narrower end of
/// the slow band: 64 µs as 8 equal tasks, slow below 8 by 4 µs per participant
/// beyond the first, D(w) = 500 w ns. w=2: 32000 + 4000 + 1000 = 37000;
/// w=3 (three rounds): 24000 + 8000 + 1500 = 33500; w=4: 16000 + 12000 + 2000 =
/// 30000; w=5 (two rounds): 16000 + 16000 + 2500 = 34500; w=8: 8000 + 4000 = 12000.
#[test]
fn a_slow_path_growing_with_the_width_is_priced_per_participant() {
    let time = ItemTime::new(0.0, 64_000.0)
        .with_parallel(0.0, 8, 0.0)
        .with_slow_below(8, 0.0, 4_000.0);
    let query = BatchQuery::new(1, 1.0)
        .with_outer_only_when_item_serial(true)
        .with_item_time(time);
    assert_eq!(
        bd(&BatchPolicy::default(), budget(7), &query).item_threads,
        4
    );
    assert_eq!(
        bd(&BatchPolicy::default(), budget(8), &query).item_threads,
        8
    );
}

/// An item time no width divides keeps width one however large the item, and a
/// batch of such items still takes lanes (the lanes divide independent items
/// ideally).
#[test]
fn an_undivided_item_time_keeps_width_one_and_leaves_the_lanes_alone() {
    let item_muladds = 1e9;
    let serial = ItemTime::new(0.0, item_muladds / crate::host::muladds_per_ns());
    let one = BatchQuery::new(1, item_muladds)
        .with_outer_only_when_item_serial(true)
        .with_item_time(serial);
    let d = bd(&BatchPolicy::default(), budget(8), &one);
    assert_eq!((d.lanes, d.item_threads), (1, 1));
    let many = BatchQuery::new(16, item_muladds)
        .with_outer_only_when_item_serial(true)
        .with_item_time(serial);
    let d = bd(&BatchPolicy::default(), budget(8), &many);
    assert_eq!((d.lanes, d.item_threads), (8, 1));
}
