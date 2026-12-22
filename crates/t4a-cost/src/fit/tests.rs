use super::*;

const ROW: ItemFit = ItemFit {
    fixed_ns: 100.0,
    muladds_per_ns: 50.0,
    parallel_ns: 1_000.0,
    per_width_ns: 10.0,
    slow: 0.5,
    slow_per_width_ns: 2_000.0,
    gain_margin: 0.25,
};

/// The row prices the fit's model: the work at the fitted rate in rounds of
/// its largest task, a cost per round, the slow band's fixed part a share of
/// the work and its per-participant part in nanoseconds.
#[test]
fn a_row_prices_the_fit_model() {
    // 4e5 muladds at 50 per nanosecond is 8 µs of work, as 4 tasks, the
    // largest 0.4 of it, 300 ns per round.
    let t = ROW.item_time(4e5, 4, 0.4, 300.0, 6);
    assert_eq!(t.work_ns, 8_000.0);
    assert_eq!(t.gain_margin, 0.25);
    assert_eq!(t.at(1), 8_100.0);
    // Width 3: two rounds, capped at the whole work; in the slow band.
    assert_eq!(
        t.at(3),
        100.0 + 1_000.0 + 8_000.0 * 0.8 + 2.0 * 300.0 + 10.0 * 2.0 + 0.5 * 8_000.0 + 2_000.0 * 2.0
    );
    // Width 4: one round of the largest task, still in the band.
    assert_eq!(
        t.at(4),
        100.0 + 1_000.0 + 8_000.0 * 0.4 + 300.0 + 10.0 * 3.0 + 0.5 * 8_000.0 + 2_000.0 * 3.0
    );
    // Width 6 leaves the band; width 8 only adds participants.
    assert_eq!(
        t.at(6),
        100.0 + 1_000.0 + 8_000.0 * 0.4 + 300.0 + 10.0 * 5.0
    );
    assert_eq!(
        t.at(8),
        100.0 + 1_000.0 + 8_000.0 * 0.4 + 300.0 + 10.0 * 7.0
    );
}

/// A zero slow band never adds its costs, whatever the width.
#[test]
fn a_row_without_a_slow_band_stays_off_it() {
    let row = ItemFit {
        slow: 2.0,
        slow_per_width_ns: 1e6,
        ..ROW
    };
    let t = row.item_time(4e5, 4, 0.25, 0.0, 0);
    assert_eq!(t.slow_below, 0);
    assert_eq!(t.at(4), 100.0 + 1_000.0 + 8_000.0 / 4.0 + 10.0 * 3.0);
}

/// `item_time_with_bounds` keeps the exact existing shape inside the
/// small/medium band, caps `slow * work` above `slow_cap_ns` (#215), and lifts
/// `work_ns` to `traffic_ns` when memory traffic dominates multiply-adds (#276).
#[test]
fn item_time_with_bounds_caps_slow_band_and_applies_traffic_floor() {
    // Small/medium item: slow * work (4_000) <= cap (150_000), traffic below
    // arithmetic -> identical to `item_time`.
    let small_plain = ROW.item_time(4e5, 4, 0.4, 300.0, 6);
    let small_bounded = ROW.item_time_with_bounds(4e5, 1_000.0, 4, 0.4, 300.0, 6, 150_000.0);
    assert_eq!(small_bounded, small_plain);

    // Large item: slow * work (500_000) exceeds cap (150_000), so `slow_ns`
    // saturates at the cap instead of growing with work.
    let large = ROW.item_time_with_bounds(5e7, 0.0, 16, 0.0625, 0.0, 8, 150_000.0);
    assert_eq!(large.work_ns, 1_000_000.0);
    assert_eq!(large.slow_ns, 150_000.0);
    assert_eq!(
        large.at(4),
        100.0 + 1_000.0 + 250_000.0 + 10.0 * 3.0 + 150_000.0 + 2_000.0 * 3.0
    );

    // Tall low-intensity item: traffic_ns (100_000) exceeds arithmetic
    // (200_000 / 50 = 4_000), so work_ns becomes 100_000 and divides over tasks.
    let tall = ROW.item_time_with_bounds(2e5, 100_000.0, 4, 0.25, 0.0, 1, 150_000.0);
    assert_eq!(tall.work_ns, 100_000.0);
    assert_eq!(tall.at(1), 100_100.0);
    assert_eq!(tall.at(4), 100.0 + 1_000.0 + 25_000.0 + 10.0 * 3.0);
}
