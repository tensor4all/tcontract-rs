"""Fit the cap of the f64 row's slow band from the rows of tcontract-rs#215.

The row of `fit.py` prices the packing band at `Q0 * work`, fitted on extents up
to 512. It makes the parallel time of a large product 1.7 to 4.9 times too long
(`results/issue215-f64`). Here every parameter of the row stays and the band's
share of the work gets an upper bound `X` (`ItemFit::item_time_with_bounds`):

    slow(w) = min(Q0 * work, X) + Q1 * (w - 1)        if n > 3 nr w

`X` is the smallest grid value, hence the closest to the #215 rows, for which no
product of the 2026-11 sweeps goes above 1.25 x width 1 that the uncapped row
keeps below, and no budget's geo-mean t(chosen)/t(1) gets worse. Those sweeps are
of an older kernel (t4a-private-gemm-x86 0.1.28), whose parallel calls are slower
than today's; they are the only f64 rows with rectangles and widths above 2.
Products with `Q0 * work <= X` keep their decision by construction.

The acceptance sweeps `accept3-old`, `accept3` and `accept3m` are pooled (forced
rows do not depend on the model). Width-2 rows of round 2 are dropped for
one-row-block shapes (m <= 2 mr): page placement, not kernel time (#215,
t4a-private-gemm-x86#13).

usage: python3 slow_cap.py            (in experiments/faer-item-width)
"""
import csv, glob, math, statistics as st
from load import load

F, R, O, C, E, Q0, Q1, MARGIN = 254.0, 41.994, 13000.0, 200.0, 0.1, 0.5, 6000.0, 0.264
CAPS = [0, 25e3, 50e3, 75e3, 100e3, 125e3, 150e3, 200e3, math.inf]
BUDGETS = [2, 3, 4, 6, 8, 16, 96]
SWEEPS = {
    'fit2': ['results/fit2-f64'],
    'accept3*': ['results/accept3-old-f64', 'results/accept3-f64', 'results/accept3m-f64'],
}

def tile(m):
    return (48, 4) if m > 48 else (24, 8)

def at(cap, shape, w, D):
    """Model time of one item at width w plus the dispatch cost, in ns."""
    m, n, k = shape
    mr, nr = tile(m)
    work = m * n * k / R
    if w == 1:
        return F + work
    rows, cols = min(m, 2 * mr), min(n, 32)
    rounds = math.ceil(math.ceil(m / (2 * mr)) * math.ceil(n / 32) / w)
    t = F + O + work * min(1, rounds * rows * cols / (m * n)) + C * (w - 1) + D[w]
    t += rounds * E * (rows + cols) * k
    if n > 3 * nr * w:
        t += min(Q0 * work, cap) + Q1 * (w - 1)
    return t

def choose(cap, shape, widths, D):
    t, w = min((at(cap, shape, w, D), w) for w in widths)
    return w if w > 1 and t * (1 + MARGIN) < at(cap, shape, 1, D) else 1

def sweep(dirs):
    """shape -> {width: ns}, the median over the rounds kept, and the dispatch row."""
    rows, D = {}, {}
    for path in sorted(p for d in dirs for p in glob.glob(f'{d}/round*.csv.gz')):
        T, _, D = load([path])
        for (_, m, n, k, w), t in T.items():
            if 'round2' in path and w == 2 and m <= 2 * tile(m)[0]:
                continue
            rows.setdefault((m, n, k), {}).setdefault(w, []).append(t)
    return {s: {w: st.median(v) for w, v in ts.items()} for s, ts in rows.items()}, D

def ratios(cap, T, D, budget):
    out = {}
    for s, ts in T.items():
        out[s] = ts[choose(cap, s, [w for w in ts if w <= budget], D)] / ts[1]
    return out

def geo(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))

def main():
    data = {name: sweep(dirs) for name, dirs in SWEEPS.items()}
    D = data['fit2'][1]
    square = [(int(r['n']), int(r['budget']), float(r['tb_ms']) * 1e6)
              for r in csv.DictReader(open('results/issue215-f64/square.csv'))]
    base = {(name, b): ratios(math.inf, T, Dn, b) for name, (T, Dn) in data.items() for b in BUDGETS}
    fitted = None
    print('| cap (us) | predicted / measured at N = 256 | N >= 512 | serial rows of 20 | sweep | '
          + ' | '.join(f'budget {b}' for b in BUDGETS) + ' | gate |')
    print('| ---: | --- | --- | ---: | --- |' + ' --- |' * (len(BUDGETS) + 1))
    for cap in CAPS:
        err = {(n, b): at(cap, (n, n, n), b, D) / t for n, b, t in square}
        small = [e for (n, _), e in err.items() if n == 256]
        large = [e for (n, _), e in err.items() if n > 256]
        serial = sum(choose(cap, (n, n, n), range(1, b + 1), D) == 1 for n, b, _ in square)
        oks = []
        for name, (T, Dn) in data.items():
            cells, ok = [], True
            for b in BUDGETS:
                r, r0 = ratios(cap, T, Dn, b), base[name, b]
                new = [s for s in r if r[s] > 1.25 and r0[s] <= 1.25]
                ok &= not new and geo(r.values()) <= geo(r0.values()) + 1e-12
                cells.append(f'{geo(r.values()):.3f}, max {max(r.values()):.2f}, {len(new)} new')
            oks.append(ok)
            print(f"| {cap / 1e3:g} | {min(small):.2f}-{max(small):.2f} | {min(large):.2f}-{max(large):.2f} "
                  f"| {serial} | {name} | " + ' | '.join(cells) + f" | {'pass' if ok else 'fail'} |")
        if all(oks) and fitted is None:
            fitted = cap
    print(f'\ncells: geo-mean t(chosen)/t(1), its maximum, products newly above 1.25 x width 1')
    print(f'fitted cap: {fitted:g} ns')
    # The gain margin of `item_fit.py` under the fitted cap, on its own grid and budgets.
    T, Dn = data['fit2']
    for cap in (math.inf, fitted):
        errs = []
        for b in (16, 96):
            for s, ts in T.items():
                w = min((at(cap, s, w, Dn), w) for w in ts if w <= b)[1]
                if w > 1:
                    errs.append(abs(at(cap, s, w, Dn) / ts[w] - 1))
        print(f'gain margin at cap {cap:g}: {st.median(errs):.3f}')

if __name__ == '__main__':
    main()
