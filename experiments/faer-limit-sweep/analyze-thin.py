#!/usr/bin/env python3
"""Summarise thin-session*.csv: packed vs faer_forced per cell, 1T and 4T."""
import csv, json, pathlib, statistics, sys

here = pathlib.Path(__file__).resolve().parent
out = here / "results"
sessions = sorted(out.glob("thin-session*.csv"))
if not sessions:
    sys.exit("no thin-session*.csv under results/")

runs = {}
meta = {}
for p in sessions:
    for r in csv.DictReader(p.open()):
        if r["arm"] not in ("packed", "faer_forced"):
            continue
        key = (int(r["threads"]), r["dtype"], r["class"], r["params"], r["arm"])
        runs.setdefault(key, []).append(float(r["ns"]))
        meta[key] = r

def stat(vals):
    return min(vals), statistics.median(vals), max(vals)

cells = []
seen = set()
for r in csv.DictReader(sessions[0].open()):
    if r["arm"] != "packed":
        continue
    row = (int(r["threads"]), r["dtype"], r["class"], r["params"])
    if row in seen:
        continue
    seen.add(row)
    pk = (row[0], row[1], row[2], row[3], "packed")
    fa = (row[0], row[1], row[2], row[3], "faer_forced")
    if pk not in runs or fa not in runs:
        continue
    pmin, pmed, pmax = stat(runs[pk])
    fmin, fmed, fmax = stat(runs[fa])
    ratio = pmed / fmed  # >1 means faer faster
    per_session = [p / f for p, f in zip(runs[pk], runs[fa])]
    cells.append({
        "threads": row[0], "dtype": row[1], "class": row[2], "params": row[3],
        "mnk": meta[pk]["mnk"], "batch": meta[pk]["batch"],
        "m": meta[pk]["m"], "n": meta[pk]["n"], "k": meta[pk]["k"],
        "packed_min": pmin, "packed_med": pmed, "packed_max": pmax,
        "faer_min": fmin, "faer_med": fmed, "faer_max": fmax,
        "ratio": ratio,
        "ratio_min": min(per_session), "ratio_max": max(per_session),
        "sessions": len(runs[pk]),
    })

path = out / "thin-summary.json"
path.write_text(json.dumps(cells, indent=2) + "\n")

# Crossover table: thin_m / thin_n per dtype and threads.
print("dtype,threads,class,s,mnk,packed_med_ns,faer_med_ns,packed/faer,ratio_range,packed_range_pct,faer_range_pct")
for dtype in ("f64", "f32", "c64", "c32"):
    for threads in (1, 4):
        for cls in ("thin_m", "thin_n"):
            rows = [c for c in cells if c["dtype"] == dtype and c["threads"] == threads and c["class"] == cls]
            rows.sort(key=lambda c: int(c["params"].split()[0].split("=")[1]))
            for c in rows:
                s = c["params"].split()[0].split("=")[1]
                pr = (c["packed_max"] - c["packed_min"]) / c["packed_med"] * 100
                fr = (c["faer_max"] - c["faer_min"]) / c["faer_med"] * 100
                print(f"{dtype},{threads},{cls},{s},{c['mnk']},{c['packed_med']:.0f},{c['faer_med']:.0f},"
                      f"{c['ratio']:.3f},{c['ratio_min']:.3f}-{c['ratio_max']:.3f},{pr:.0f}%,{fr:.0f}%")

# Controls.
print("\nCONTROLS")
print("dtype,threads,class,params,mnk,packed_med_ns,faer_med_ns,packed/faer,ratio_range")
for c in cells:
    if not c["class"].startswith("control"):
        continue
    print(f"{c['dtype']},{c['threads']},{c['class']},{c['params']},{c['mnk']},"
          f"{c['packed_med']:.0f},{c['faer_med']:.0f},{c['ratio']:.3f},"
          f"{c['ratio_min']:.3f}-{c['ratio_max']:.3f}")
