#!/usr/bin/env python3
"""The planner's report of every call, from three builds: the same or not.

PROTOCOL.md (beside the scripts, in `zqcbench-seed-alignment/`), section
4(D).  *Unchanged* when the reports are equal, text for text, per call.  The
reports come from

  --exp FILE     the `*.plans.txt` beside the experiment's CSV: a line a call,
                 `call`, `plan_id`, `plan_report`, separated by tabs
  --old FILE     the standard error of a probe built on the old commit, which
                 prints `ZQCPLAN<TAB>call<TAB>dtype<TAB>report` wherever the
                 runner builds a plan
  --new FILE     the same of a probe built on the new commit

A report that differs is printed whole, from each build, under its call.

    zqcbench_plans_compare.py --calls CALL,... --exp FILE --old FILE --new FILE --out FILE

`--out` is written, and beside it `OUT.whole.txt` with the reports that
differ; both belong outside the checkout.

Exit status: 0 the reports were compared, whatever they say (a report that
differs is a finding, printed); 1 a call asked for has no report from every
build, or an input cannot be read; 2 usage.  Standard library only.
"""
import argparse
import collections
import pathlib
import sys


class Failure(Exception):
    """An input cannot be read; the message is the whole output."""


def read_exp(path):
    found = {}
    for line in pathlib.Path(path).read_text().splitlines()[1:]:
        parts = line.split("\t", 2)
        if len(parts) != 3:
            raise Failure("%s: not a line `call, plan_id, plan_report` in tabs: %r" % (path, line[:80]))
        call, _plan_id, report = parts
        found.setdefault(call, set()).add(report)
    return found


def read_probe(path):
    found = collections.defaultdict(set)
    lines = 0
    for line in pathlib.Path(path).read_text(errors="replace").splitlines():
        if not line.startswith("ZQCPLAN\t"):
            continue
        parts = line.split("\t", 3)
        if len(parts) != 4:
            raise Failure("%s: not a line `ZQCPLAN, call, dtype, report` in tabs: %r" % (path, line[:80]))
        lines += 1
        _, call, _dtype, report = parts
        found[call].add(report)
    return found, lines


def compare(args) -> int:
    """The comparison, written and printed; 1 when a call asked for was not read."""
    exp = read_exp(args.exp)
    old, old_lines = read_probe(args.old)
    new, new_lines = read_probe(args.new)
    out = []
    say = out.append
    say("the planner's report of each call, from three builds (PROTOCOL.md 4D)")
    say("exp: %s; old: %s (%d line(s) printed); new: %s (%d line(s) printed)" % (args.exp, args.old, old_lines, args.new, new_lines))
    whole = []
    same = 0
    calls = [c for c in args.calls.split(",") if c]
    for call in calls:
        e, o, n = exp.get(call, set()), old.get(call, set()), new.get(call, set())
        one = lambda s: len(s) == 1
        if one(e) and one(o) and one(n) and e == o == n:
            same += 1
            say("   UNCHANGED  %s: one report in each build, the same text in all three (%d character(s))" % (call, len(next(iter(e)))))
        else:
            say("   DIFFERENT  %s: exp %d report(s), old %d, new %d" % (call, len(e), len(o), len(n)))
            if not (one(e) and one(o) and one(n)):
                say("      (a build printed more than one report for the call, or none: the probes print at every plan the gate builds)")
            for name, reports in (("exp", e), ("old", o), ("new", n)):
                for report in sorted(reports):
                    whole.append("== %s, from %s\n%s\n" % (call, name, report))
    say("%d of %d call(s) with the same report in the three builds" % (same, len(calls)))
    text = "\n".join(out) + "\n"
    pathlib.Path(args.out).write_text(text)
    pathlib.Path(str(args.out) + ".whole.txt").write_text("\n".join(whole) + ("\n" if whole else ""))
    sys.stdout.write(text)
    # A report that differs is a finding to be reported on its own, not an
    # error of the record.
    missing = [c for c in calls if not (exp.get(c) and old.get(c) and new.get(c))]
    if missing:
        print("NOT READ: no report from every build for %s" % ", ".join(missing), file=sys.stderr)
        return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--calls", required=True, help="the calls, comma-separated")
    parser.add_argument("--exp", required=True)
    parser.add_argument("--old", required=True)
    parser.add_argument("--new", required=True)
    parser.add_argument("--out", required=True, help="written here (and OUT.whole.txt), outside the checkout")
    args = parser.parse_args(argv)
    try:
        return compare(args)
    except Failure as failure:
        print("zqcbench_plans_compare: %s" % failure, file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print("zqcbench_plans_compare: %s" % error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
