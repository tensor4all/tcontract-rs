#!/usr/bin/env python3
"""Read several runs of `zqcbench seed-gate` and say what they measured together.

One process of the gate sees the scatter of its own samples and of its rounds.
What it cannot see is the placement a new process is given, so the gate is run
again, and this script reads the runs together:

    zqcbench_gate_summary.py run-1.csv run-2.csv ... [--out summary.csv]

Per call and engine it pools, in each run, the raw samples of each measurement
over the rounds and takes the run's declared statistic of them (the
`statistic` column, Median or Best).  Of those times it forms the gate's ratios
-- seeded/real, the null again/real, third/real and seeded/again -- and applies
the gate's predeclared rule to each run exactly as the gate does: a cell departs
when |seeded/real - 1| exceeds twice |again/real - 1| and at least 5%.  Across
runs it gives the median of each ratio with its least and greatest value (the
run-to-run spread), in how many runs a cell departs, the run-to-run spread of
each measurement's time beside the largest spread within one run, the engines'
agreement, and where each run's output was written.  A run says how its output
was placed in its `output_policy` column: `one_buffer` is the gate since the
output became the call's own, one buffer for every engine, every measurement
and every round, and the runs are refused if their rows show the output of a
cell at any other count of addresses.  A run without the column (the gate
before that) had the allocator place the output afresh for each measurement;
its runs are read as `allocator`, are reported as they are, and are not read
together with runs of another policy, or if a measurement's row does not say
where it wrote.

From the same `output_*` columns the script also reports, per cell and run,
where the output sat.  Each recorded hexadecimal address's residues modulo
16, 32 and 64 and its offset in its page are read, and a class of them:
`aligned_64`; `aligned_32_not_64`; `aligned_16_only`; `unaligned` (not even
16-byte aligned); `mixed` (several classes among the addresses -- a run
whose own arms wrote at classes apart names, in its token, which arm held
which); `unknown` (the row did not say, or said something that is not an
address).  The runs' classes of a cell are its `output_alignment_runs`
column, `|`-joined in the order the runs were given, `+N` on a token
counting that run's measurements which recorded no readable address; a cell
whose runs share one class, with no measurement unaccounted for, is that
class in `output_alignment`, and when its every measurement recorded one and
the same address, that address's residues and page offset are
`output_mod16`, `output_mod32`, `output_mod64` and `output_page`.  A run in
which every arm spanned classes itself says plain `mixed`; the per-arm
detail is only named where it says something.  The
alignment is read from the record and is a condition of nothing: it changes
no ratio, no null, no departure and no exit status.  It is reported because
an absolute time can be a time at an alignment even where the seeded/real
ratios are not.

Nothing is averaged into one number that hides a departing run: a cell that
departs in one run and not in another is reported as departing in that run.
The rule is not a parameter.

Exit status: 0 written; 1 a run cannot be read, is not a gate's CSV, the runs
did not measure the same thing or did not place the output the same way, or
the rows of a run contradict the output policy it declares; 2 usage.  Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

ARMS = ("real", "seeded", "real_again", "real_third")
# (ratio, numerator, denominator), as the gate's CSV names them.
RATIOS = (
    ("seeded_over_real", "seeded", "real"),
    ("real_again_over_real", "real_again", "real"),
    ("real_third_over_real", "real_third", "real"),
    ("seeded_over_real_again", "seeded", "real_again"),
)
# The gate's LEAST_DEPARTURE.  A number here so the rule reads in one place;
# it is what the gate applies, not a parameter of this script.
LEAST_DEPARTURE = 0.05
# What must be the same in every row of a run, and in every run.
RUN_FACTS = ("threads", "statistic", "rounds", "reps", "prime_ms", "order", "base_seed")
# What must be the same in every row of a call, and in every run.
CALL_FACTS = ("real_sha256", "seeded_sha256", "buffer_bytes", "b_conjugate")
# What is reported of a call's placement, and may differ from run to run.
PLACED = ("buffer_anon_huge_kb", "buffer_numa")
# How the gate placed a call's output, in the CSVs that say: the elements of
# the call's output buffer, and the policy its rows declare.
PLACEMENT = ("output_elements", "output_policy")
# Every engine wrote every measurement's output into one buffer of the call's.
ONE_BUFFER = "one_buffer"
# What a run without `output_policy` did: the runner allocated the output for
# each measurement, and the allocator chose its address.
ALLOCATOR = "allocator"
# What alignment is read out of an output address, and the page an offset is
# read in.  Alignment is reported from the record; it is a condition of no
# gate, and a missing or unreadable address is unknown, never a default.
PAGE_BYTES = 4096
UNKNOWN = "unknown"
MIXED = "mixed"
UNALIGNED = "unaligned"
# The columns that carry an engine's distance from the first one, per arm.
COMPARED = {"seeded": "seeded", "real_again": "real_again", "real_third": "real_third"}
NEEDED = (
    "call",
    "engine",
    "dtype",
    "round",
    "mismatch",
    "buffer_a",
    "buffer_b",
    "buffer_anon_huge_kb",
    "buffer_numa",
    *RUN_FACTS,
    *CALL_FACTS,
    *(f"samples_{arm}" for arm in ARMS),
    *(f"output_{arm}" for arm in ARMS),
    *(f"{what}_{suffix}" for suffix in COMPARED.values() for what in ("agreement", "allowance")),
    *(f"{source}_{what}" for source in ("real", "seeded") for what in ("elements", "zero", "subnormal")),
)


class Failure(Exception):
    """The script cannot do what was asked; the message is the whole output."""


def departs(ratio: float, null: float) -> bool:
    """The gate's predeclared rule, as `seed-gate` applies it."""
    return abs(ratio - 1.0) > max(2.0 * abs(null - 1.0), LEAST_DEPARTURE)


def statistic(name: str, samples: list[float]) -> float:
    """A run's declared statistic of samples; an even count's median is the
    mean of the two central samples, as it is in the gate."""
    if name == "Median":
        return statistics.median(samples)
    if name == "Best":
        return min(samples)
    raise Failure(f"statistic {name!r} is neither Median nor Best")


def spread(values: list[float], middle: float) -> float:
    """(greatest - least) / middle; 0 for nothing or a zero middle."""
    return (max(values) - min(values)) / middle if values and middle > 0.0 else 0.0


def parse_address(text: str) -> int | None:
    """The hexadecimal address a row records, or None when it does not say
    one the script can read: an empty cell, or one that is not an address.
    Nothing is guessed from what cannot be read."""
    digits = text.strip().replace("_", "").lower()
    if digits.startswith("0x"):
        digits = digits[2:]
    if digits and all(letter in "0123456789abcdef" for letter in digits):
        return int(digits, 16)
    return None


def alignment_class(address: int) -> str:
    """What one address is aligned to, read off its residues."""
    if address % 64 == 0:
        return "aligned_64"
    if address % 32 == 0:
        return "aligned_32_not_64"
    if address % 16 == 0:
        return "aligned_16_only"
    return UNALIGNED


class Call:
    """One call and engine of one run: its samples, and what was measured."""

    def __init__(self, key: tuple[str, str, str, int]) -> None:
        self.key = key
        self.samples: dict[str, list[float]] = {arm: [] for arm in ARMS}
        self.agreement: dict[str, float] = {}
        self.bounded = False
        self.mismatch = False
        self.outputs: set[str] = set()
        # The address each arm's measurement recorded, parsed, None where the
        # row did not say one the script could read; the alignment is read
        # from these, and nothing else.
        self.arm_addresses: dict[str, list[int | None]] = {arm: [] for arm in ARMS}
        # The measurements whose row does not say where the output was.
        self.unsaid = 0
        self.facts: dict[str, str] = {}

    def add(self, row: dict[str, str], where: str, placed: bool) -> None:
        for arm in ARMS:
            self.samples[arm].extend(float(value) for value in row[f"samples_{arm}"].split())
        for arm, suffix in COMPARED.items():
            apart = row[f"agreement_{suffix}"]
            if apart:
                self.agreement[arm] = max(self.agreement.get(arm, 0.0), float(apart))
            self.bounded |= bool(row[f"allowance_{suffix}"])
        self.mismatch |= row["mismatch"] == "yes"
        self.outputs.update(row[f"output_{arm}"] for arm in ARMS if row[f"output_{arm}"])
        self.unsaid += sum(not row[f"output_{arm}"] for arm in ARMS)
        for arm in ARMS:
            self.arm_addresses[arm].append(parse_address(row[f"output_{arm}"]))
        facts = {
            column: row[column]
            for column in (*CALL_FACTS, *PLACED, *(PLACEMENT if placed else ()))
        }
        if self.facts and self.facts != facts:
            raise Failure(f"{where}: {self.key[0]} is not the same call in every row")
        self.facts = facts

    def times(self, statistic_name: str) -> dict[str, float]:
        for arm in ARMS:
            if not self.samples[arm]:
                raise Failure(f"{self.key[0]} {self.key[1]}: no sample of {arm}")
        return {arm: statistic(statistic_name, self.samples[arm]) for arm in ARMS}


def run_alignment(call: Call) -> tuple[str, set[str], int]:
    """What one run's rows say of a cell's output: a token naming the class
    of the addresses it recorded (which arm held which, when the run's own
    arms were at two classes), the classes it did record, and the count of
    its measurements that recorded no readable address.  A run in which
    every arm spanned classes itself says plain `mixed`; the per-arm detail
    is only named where it says something."""
    classes: set[str] = set()
    arms = []
    by_arm: list[str] = []
    unread = 0
    for arm in ARMS:
        addresses = call.arm_addresses[arm]
        read = [address for address in addresses if address is not None]
        unread += len(addresses) - len(read)
        seen = {alignment_class(address) for address in read}
        classes |= seen
        value = MIXED if len(seen) > 1 else (next(iter(seen)) if seen else UNKNOWN)
        by_arm.append(value)
        arms.append(f"{arm}={value}")
    if not classes:
        return UNKNOWN, classes, unread
    if len(classes) == 1:
        token = next(iter(classes))
    elif set(by_arm) == {MIXED}:
        token = MIXED
    else:
        token = f"{MIXED}({','.join(arms)})"
    if unread:
        token += f"+{unread}"
    return token, classes, unread


def read_run(path: Path) -> dict:
    """One run: what every row of it shares, and its calls."""
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in NEEDED if column not in (reader.fieldnames or [])]
        if missing:
            raise Failure(
                f"{path}: not a seed-gate CSV of this harness: no column {', '.join(missing)}"
            )
        placed = "output_policy" in (reader.fieldnames or [])
        run: dict = {"path": str(path), "facts": None, "policy": None, "calls": {}}
        for row in reader:
            if row["round"] == "all":
                continue
            facts = {column: row[column] for column in RUN_FACTS}
            if run["facts"] is None:
                run["facts"] = facts
            elif run["facts"] != facts:
                raise Failure(f"{path}: the rows do not share {', '.join(RUN_FACTS)}")
            if placed:
                if run["policy"] is None:
                    run["policy"] = row["output_policy"]
                elif run["policy"] != row["output_policy"]:
                    raise Failure(
                        f"{path}: the rows do not all declare the output policy {run['policy']}"
                    )
            key = (row["call"], row["engine"], row["dtype"], int(row["threads"]))
            run["calls"].setdefault(key, Call(key)).add(row, str(path), placed)
    if run["facts"] is None:
        raise Failure(f"{path}: no row of a round")
    # A CSV from before the output was the call's: allocated per measurement.
    run["policy"] = run["policy"] or ALLOCATOR
    return run


def check_together(runs: list[dict]) -> None:
    """The runs measured the same calls on the same operands the same way."""
    first = runs[0]
    for run in runs[1:]:
        if run["facts"] != first["facts"]:
            raise Failure(
                f"{run['path']} and {first['path']} did not measure the same way: "
                f"{run['facts']} is not {first['facts']}"
            )
        if run["policy"] != first["policy"]:
            raise Failure(
                f"{run['path']} and {first['path']} did not place the output the same way: "
                f"{run['policy']} is not {first['policy']}"
            )
        if run["calls"].keys() != first["calls"].keys():
            raise Failure(f"{run['path']} and {first['path']} did not measure the same calls")
        # The output of a call is one buffer of so many elements, or it is not said.
        same = (*CALL_FACTS, *(PLACEMENT if first["policy"] != ALLOCATOR else ()))
        for key, call in run["calls"].items():
            if [call.facts[column] for column in same] != [
                first["calls"][key].facts[column] for column in same
            ]:
                raise Failure(f"{run['path']}: {key[0]} is not the call of {first['path']}")


def summarize(runs: list[dict]) -> list[dict]:
    """One row per call and engine, over every run."""
    name = runs[0]["facts"]["statistic"]
    rows = []
    for key in sorted(runs[0]["calls"]):
        per_run = [run["calls"][key].times(name) for run in runs]
        row: dict = {
            "call": key[0],
            "engine": key[1],
            "dtype": key[2],
            "threads": key[3],
            "runs": len(runs),
        }
        for arm in ARMS:
            times = [times[arm] for times in per_run]
            middle = statistics.median(times)
            row[f"{arm}_s"] = middle
            row[f"{arm}_run_spread"] = spread(times, middle)
            row[f"{arm}_within_spread"] = max(
                spread(run["calls"][key].samples[arm], times[arm])
                for run, times in zip(runs, per_run)
            )
        for ratio, numerator, denominator in RATIOS:
            values = [times[numerator] / times[denominator] for times in per_run]
            row[ratio] = statistics.median(values)
            row[f"{ratio}_least"], row[f"{ratio}_greatest"] = min(values), max(values)
        row["departs"] = sum(
            departs(times["seeded"] / times["real"], times["real_again"] / times["real"])
            for times in per_run
        )
        row["departs_per_run"] = "".join(
            "1" if departs(times["seeded"] / times["real"], times["real_again"] / times["real"])
            else "0" for times in per_run
        )
        calls = [run["calls"][key] for run in runs]
        row["agreement"] = max((call.agreement.get(arm, 0.0) for call in calls for arm in COMPARED), default=0.0)
        row["compared"] = any(call.agreement for call in calls)
        row["bounded"] = any(call.bounded for call in calls)
        row["mismatch"] = any(call.mismatch for call in calls)
        row["output_buffers"] = max(len(call.outputs) for call in calls)
        row["output_unsaid"] = sum(call.unsaid for call in calls)
        row["output_policy"] = runs[0]["policy"]
        if runs[0]["policy"] != ALLOCATOR:
            row["output_elements"] = int(calls[0].facts["output_elements"])
        for column in PLACED:
            row[column] = "|".join(sorted({call.facts[column] for call in calls}))
        # The alignment, reported and never decided on: one class a run, the
        # cell's only when its runs share one and nothing is unaccounted for.
        tokens = []
        classes: set[str] = set()
        unread = 0
        for call in calls:
            token, seen, missed = run_alignment(call)
            tokens.append(token)
            classes |= seen
            unread += missed
        if len(classes) > 1:
            row["output_alignment"] = MIXED
        elif not classes or unread:
            row["output_alignment"] = UNKNOWN
        else:
            row["output_alignment"] = next(iter(classes))
        row["output_alignment_runs"] = "|".join(tokens)
        row["output_mod16"] = row["output_mod32"] = row["output_mod64"] = row["output_page"] = ""
        recorded = [address for call in calls for arm in ARMS for address in call.arm_addresses[arm]]
        if not unread and len(set(recorded)) == 1:
            address = recorded[0]
            row["output_mod16"] = address % 16
            row["output_mod32"] = address % 32
            row["output_mod64"] = address % 64
            row["output_page"] = address % PAGE_BYTES
        rows.append(row)
    return rows


def secs(value: float) -> str:
    return f"{value * 1e6:.1f} us" if value < 1e-3 else f"{value * 1e3:.3f} ms"


def text(rows: list[dict], runs: list[dict]) -> str:
    facts = runs[0]["facts"]
    lines = [
        f"== {len(runs)} run(s) of the gate, {len(rows)} cell(s): {facts['threads']} thread(s), "
        f"statistic {facts['statistic']}, {facts['rounds']} round(s) of {facts['reps']} sample(s) "
        f"after {facts['prime_ms']} ms of priming; base seed {facts['base_seed']}",
        "",
        f"{'call':<44} {'engine':<6} {'real':>10} {'seeded':>10} {'again':>10} {'third':>10} "
        f"{'seeded/real':>11} {'least':>6} {'great':>6} {'null':>6} {'great':>6} {'dep':>7} "
        f"{'run r,s':>13} {'within r,s':>13} {'agree':>8} {'out':>3}",
    ]
    for row in rows:
        lines.append(
            f"{row['call'][:44]:<44} {row['engine']:<6} {secs(row['real_s']):>10} "
            f"{secs(row['seeded_s']):>10} {secs(row['real_again_s']):>10} "
            f"{secs(row['real_third_s']):>10} {row['seeded_over_real']:>11.3f} "
            f"{row['seeded_over_real_least']:>6.3f} {row['seeded_over_real_greatest']:>6.3f} "
            f"{row['real_again_over_real']:>6.3f} {row['real_again_over_real_greatest']:>6.3f} "
            f"{row['departs']}/{row['runs']}{'':<4} "
            f"{row['real_run_spread']:.3f},{row['seeded_run_spread']:.3f} "
            f"{row['real_within_spread']:.3f},{row['seeded_within_spread']:.3f} "
            + (f"{row['agreement']:>8.0e}" if row["compared"] else f"{'-':>8}")
            + f" {row['output_buffers']:>3}"
        )
    lines.append("")
    lines.append(
        "   run r,s: (greatest - least) / median of a measurement's time over the runs; "
        "within r,s: the largest (greatest - least) / statistic over one run's samples; "
        "agree: the engines' largest relative distance from the first one"
    )
    return "\n".join(lines)


def verdicts(rows: list[dict], runs: list[dict]) -> list[str]:
    facts = runs[0]["facts"]
    always = [row for row in rows if row["departs"] == row["runs"]]
    never = [row for row in rows if row["departs"] == 0]
    lines = [
        f"   {len(always)} of {len(rows)} cell(s) depart in every run, "
        f"{len(rows) - len(always) - len(never)} in some, {len(never)} in none; "
        f"{sum(row['mismatch'] for row in rows)} with an output that did not agree"
    ]
    for row in rows:
        if row["departs"]:
            lines.append(
                f"   DEPARTS {row['call']} {row['engine']} in {row['departs']} of {row['runs']} "
                f"run(s) ({row['departs_per_run']}): seeded/real {row['seeded_over_real_least']:.3f} "
                f"to {row['seeded_over_real_greatest']:.3f}, the null up to "
                f"{row['real_again_over_real_greatest']:.3f}"
            )
    if never:
        lines.append(
            f"   of the cells that depart in no run, the largest |seeded/real - 1| is "
            f"{100 * max(abs(row['seeded_over_real'] - 1) for row in never):.1f}% against nulls of "
            f"at most {100 * max(abs(row['real_again_over_real'] - 1) for row in never):.1f}%.  That is "
            f"the bound measured under these conditions -- {facts['threads']} thread(s), statistic "
            f"{facts['statistic']}, {len(runs)} run(s) of {facts['rounds']} round(s) of "
            f"{facts['reps']} sample(s), these operands on this machine -- and not a claim for "
            f"other conditions"
        )
    moved = [row for row in rows if row["output_buffers"] != 1]
    if runs[0]["policy"] != ALLOCATOR:
        lines.append(
            f"   the output policy is {runs[0]['policy']}: every engine wrote every measurement's "
            f"output of every cell into the call's one buffer, at one address in every run"
            + (
                ""
                if not moved
                else f"; NOT carried by the rows of: {', '.join(row['call'] for row in moved)}"
            )
        )
    else:
        lines.append(
            f"   the output policy is {ALLOCATOR} (a run from before the output was the call's): "
            f"the output stayed at one address in every run of {len(rows) - len(moved)} cell(s)"
            + (f"; it moved in: {', '.join(row['call'] for row in moved)}" if moved else "")
        )
    return lines


ALIGNMENT_ORDER = ("aligned_64", "aligned_32_not_64", "aligned_16_only", UNALIGNED, MIXED, UNKNOWN)


def alignment_lines(rows: list[dict]) -> list[str]:
    """What the record says of the output's alignment, beside the rule's
    verdict: a class a cell, and where a cell's runs differed, each run's
    class -- a run whose arms were at two classes naming which held which."""
    counts = {name: sum(row["output_alignment"] == name for row in rows) for name in ALIGNMENT_ORDER}
    lines = [
        "",
        "== the output's alignment, read from the runs' output_* addresses: reported, "
        "never a condition of the gate; an absolute time can be a time at an alignment "
        "even where the seeded/real ratios are not",
        "   " + ", ".join(f"{name} {counts[name]}" for name in ALIGNMENT_ORDER)
        + f" cell(s) of {len(rows)}; a run's `+N` is N of its measurements that "
        "recorded no readable address",
    ]
    differ = [
        row for row in rows
        if row["output_alignment"] in (MIXED, UNKNOWN)
        or len(set(row["output_alignment_runs"].split("|"))) > 1
    ]
    if differ:
        lines.append("   the runs' classes of those that do not share one:")
        lines.extend(
            f"      {row['call']} {row['engine']}: {row['output_alignment_runs']}" for row in differ
        )
    return lines


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["call"])
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("runs", nargs="+", type=Path, help="a CSV of one run of seed-gate")
    parser.add_argument("--out", type=Path, help="write one row per cell here")
    args = parser.parse_args(argv)
    try:
        if len(args.runs) < 2:
            raise Failure("give at least two runs: one run's own report says what it measured")
        runs = [read_run(path) for path in args.runs]
        check_together(runs)
        if runs[0]["policy"] not in (ALLOCATOR, ONE_BUFFER):
            raise Failure(
                f"{runs[0]['path']}: an output policy this script does not know, "
                f"{runs[0]['policy']!r}"
            )
        rows = summarize(runs)
        if not rows:
            raise Failure("the runs measured no call")
        if runs[0]["policy"] == ONE_BUFFER:
            moved = [
                f"{row['call']} {row['engine']} ({row['output_buffers']} address(es), "
                f"{row['output_unsaid']} not recorded)"
                for row in rows
                if row["output_buffers"] != 1 or row["output_unsaid"]
            ]
            if moved:
                raise Failure(
                    "the runs declare one_buffer and their rows do not carry it; cell(s) whose "
                    "output was not at one recorded address in every measurement: " + "; ".join(moved)
                )
        print(text(rows, runs))
        print("\n== what the runs say together")
        for line in verdicts(rows, runs):
            print(line)
        for line in alignment_lines(rows):
            print(line)
        if args.out:
            write_csv(args.out, rows)
            print(f"\nwrote {args.out}")
    except Failure as failure:
        print(f"zqcbench_gate_summary: {failure}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"zqcbench_gate_summary: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
