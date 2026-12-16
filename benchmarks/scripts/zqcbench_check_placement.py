#!/usr/bin/env python3
"""Where the output of every cell was written, read off the raw CSVs of a run.

    python3 benchmarks/scripts/zqcbench_check_placement.py RUN_DIRECTORY            exit 1 unless one address per cell
    python3 benchmarks/scripts/zqcbench_check_placement.py RUN_DIRECTORY --as-it-is a run of the old gate: report, exit 0

Independent of the stage script and of the summarizer: reads gate-{1,4}-r*.csv
of RUN_DIRECTORY, and nothing else.  A cell is a (call, engine); its addresses
are the `output_*` of the four arms of every row of a round (the `round = all`
row repeats no measurement and carries none).  Prints, a process at a time,
what its rows declare; a call at a time, its output's size and where it sat in
each process; and says whether anything moved, went unsaid, or two calls of one
process were given the same buffer.

Exit status: 0 one address for the output of every cell in every process read,
every measurement saying so, under `one_buffer` (with `--as-it-is`: whatever
the rows say); 1 otherwise, when a run directory holds no gate CSV to read, or
when a CSV cannot be read; 2 usage.  Standard library only.
"""
import argparse
import csv
import sys
from pathlib import Path

ARMS = ("real", "seeded", "real_again", "real_third")
THREADS = (1, 4)


def report(run: Path, as_it_is: bool) -> int:
    """What the run's rows declare; 1 unless one address per cell was asked
    for and found."""
    bad = 0
    sizes = {}
    calls = []
    for t in THREADS:
        raws = sorted(run.glob(f"gate-{t}-r*.csv"), key=lambda p: int(p.stem.rsplit("r", 1)[1]))
        if not raws:
            print(f"zqcbench_check_placement: {run}: no gate-{t}-r*.csv; {t} thread(s) not read", file=sys.stderr)
            continue
        where = {}
        for raw in raws:
            r = raw.stem.rsplit("r", 1)[1]
            with raw.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            rounds = [x for x in rows if x["round"] != "all"]
            policies = sorted({x.get("output_policy", "not declared") for x in rows})
            declared = sorted({x["rounds"] for x in rows})
            per_cell = sorted({(x["call"], x["engine"]) for x in rounds})
            addresses = {}
            unsaid = 0
            a_round = {}
            for x in rounds:
                a_round.setdefault((x["call"], x["engine"]), []).append(x["round"])
                for arm in ARMS:
                    at = x[f"output_{arm}"]
                    if at:
                        addresses.setdefault((x["call"], x["engine"]), set()).add(at)
                    else:
                        unsaid += 1
            for x in rows:
                sizes.setdefault(x["call"], set()).add(x.get("output_elements", "not stated"))
            for call in dict.fromkeys(x["call"] for x in rounds):
                if call not in calls:
                    calls.append(call)
            per_call = {}
            for (call, _engine), found in addresses.items():
                per_call.setdefault(call, set()).update(found)
            where[r] = per_call
            shared = {}
            for call, found in per_call.items():
                for at in found:
                    shared.setdefault(at, []).append(call)
            together = [ats for ats in shared.values() if len(ats) > 1]
            moved = sorted(call for call, found in per_call.items() if len(found) != 1)
            whole = all(len(found) == 1 for found in per_call.values())
            rounds_ok = all(len(v) == len(set(v)) for v in a_round.values()) and \
                all(len(v) == int(declared[0]) for v in a_round.values()) if declared else False
            print(f"{t} thread(s), process {r}: {len(per_cell)} cell(s), {declared} round(s) a cell "
                  f"({sum(len(v) for v in a_round.values())} cell round(s)); output_policy {policies}; "
                  f"{sum(len(v) for v in addresses.values())} cell address(es) for {len(per_cell)} cell(s); "
                  f"one address a call: {'yes' if whole else 'NO'}; {unsaid} measurement(s) of a round without an address; "
                  f"{len(shared)} buffer(s) for {len(per_call)} call(s)"
                  + (f"; rounds of one cell not each there once: {'yes' if not rounds_ok else 'no'}" if not rounds_ok else ""))
            if together:
                print(f"   NOT ONE BUFFER A CALL: {'; '.join(' and '.join(ats) for ats in together)}")
            for call in moved:
                print(f"   moved: {call} at {sorted(per_call[call])}")
            if not as_it_is and not (policies == ["one_buffer"] and whole and unsaid == 0 and not together and rounds_ok):
                bad += 1
        if raws:
            for call in calls:
                line = []
                for r in sorted(where, key=int):
                    found = where[r].get(call, set())
                    line.append(next(iter(found)) if len(found) == 1 else f"{len(found)} addresses")
                size = "/".join(sorted(sizes[call]))
                distinct = len(set(line))
                if distinct == 1:
                    how = "the same address in every process"
                elif distinct == len(line):
                    how = "one address in each process, another from process to process"
                else:
                    how = f"{distinct} address(es) over {len(line)} process(es)"
                print(f"   `{call.split('/')[-1]}`: {size} element(s); {how}")
                print("      " + ", ".join(line))
    print("one address for the output of every cell in every process, every measurement saying so, under one_buffer: "
          + ("yes" if bad == 0 and not as_it_is else ("not asked" if as_it_is else "NO")))
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("run", type=Path, help="a run directory holding gate-{1,4}-r*.csv")
    parser.add_argument("--as-it-is", action="store_true",
                        help="a run of the old gate, whose output was allocated afresh: report, exit 0")
    args = parser.parse_args(argv)
    # A run with nothing to read is not a run where nothing moved.
    if not any(True for t in THREADS for _ in args.run.glob(f"gate-{t}-r*.csv")):
        print(f"zqcbench_check_placement: {args.run}: no gate-{',gate-'.join(map(str, THREADS))}-r*.csv to read",
              file=sys.stderr)
        return 1
    try:
        return report(args.run, args.as_it_is)
    except KeyError as missing:
        print(f"zqcbench_check_placement: {args.run}: no column {missing} in a gate CSV", file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError) as error:
        print(f"zqcbench_check_placement: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
