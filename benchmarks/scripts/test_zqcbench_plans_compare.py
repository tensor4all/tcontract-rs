#!/usr/bin/env python3
"""Tests for zqcbench_plans_compare.py, on records written for the purpose.

The records are what the reader is given: the experiment's `*.plans.txt` (a
header, then `call`, `plan_id`, `plan_report` in tabs) and the standard error
of a probe built on a commit (`ZQCPLAN`, the call, the dtype and the report in
tabs, wherever the runner builds a plan, among the other lines a run prints).
The calls and the shape of the reports are the recorded experiment's.  Every
record is written to a temporary directory outside the checkout.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import pathlib
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "zqcbench_plans_compare", Path(__file__).with_name("zqcbench_plans_compare.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

C1 = "pbc_r_ri_gw_corpus/sigma.green@call001"
C2 = "pbc_r_ri_gdf_hf_corpus/exchange.matrix@k0"
C3 = "pbc_r_ri_gdf_hf_corpus/energy.coulomb@"
C4 = "cd_ri_ao2mo_corpus/df.mo_vo_right@k0-1"
CALLS = (C1, C2, C3, C4)
# What is said of a call a build printed two reports of, or none.
TWICE_OR_NONE = ("(a build printed more than one report for the call, or none: "
                 "the probes print at every plan the gate builds)")
VOLUME = {C1: 195112, C2: 61036416, C3: 55793952, C4: 31980544}
DTYPE = {C1: "c64", C2: "c64", C3: "c64", C4: "c128"}
NOISE = ["pinned.sh: cpus=0 idle_window=3s max_busy=0.05 retries=3", "cpu0 busy=0.000", "",
         "ZQCPLAN  exchange.matrix@k0  c64  not in tabs: a line to pass over", "warning: a line of the run"]


def report(call, volume=None, family="avx2.c64.planar.4x5"):
    """A planner's report, as the probe prints it."""
    return ("PlanReport { algorithm: Packed, reason: AboveFaerLimit { volume: %d, limit: 131072 }, "
            "materialized: [false, false, false], packed: Some(PackedReport { family_id: \"%s\", "
            "tuning_class: Avx2, origin: Tensorcontract, complex: Some(Struct { lhs: Interleaved, "
            "rhs: Planar, out: Planar }), preferred_reps: 20 }), loops: LoopNestReport { m: 5, n: 4, k: 16 } }"
            % (VOLUME[call] if volume is None else volume, family))


def experiment(path, reports):
    """The `*.plans.txt` beside the experiment's CSV: a call a line, its plan
    id and its report, in tabs."""
    lines = ["call\tplan_id\tplan_report"]
    for call, text in reports:
        lines.append("%s\t%s\t%s" % (call, "0123456789abcdef" if text is not None else "fedcba9876543210", text))
    pathlib.Path(path).write_text("\n".join(lines) + "\n")


def probe(path, printed, times=2):
    """The standard error of a probe: `printed` is a call's list of reports
    (a list of one printed `times` times, as the gate builds a plan more than
    once); none, the call is not printed at all."""
    lines = list(NOISE)
    for call in CALLS:
        for text in (printed.get(call) or []) * (times if len(printed.get(call) or []) == 1 else 1):
            lines.append("ZQCPLAN\t%s\t%s\t%s" % (call, DTYPE[call], text))
    lines.append("cpu0 busy=0.000")
    pathlib.Path(path).write_text("\n".join(lines) + "\n")


def records(where, exp=None, old=None, new=None, times=2):
    """The three records of one comparison: a build's reports default to the
    experiment's, which default to one each; a call a record has not is left
    out of it.  A probe prints a report `times` times.  Their paths."""
    exp = {call: [report(call)] for call in CALLS} if exp is None else exp
    old = exp if old is None else old
    new = exp if new is None else new
    paths = [where / name for name in ("plans-exp.csv.plans.txt", "plans-probe-old.err", "plans-probe-new.err")]
    experiment(paths[0], [(call, exp[call][0]) for call in CALLS if exp.get(call)])
    probe(paths[1], old, times)
    probe(paths[2], new, times)
    return paths


def run(*argv):
    """The command as it is run: its status, its output and its errors."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = m.main([str(a) for a in argv])
    return status, out.getvalue(), err.getvalue()


def compare(where, calls=",".join(CALLS), **given):
    """The comparison of records made by `records(where, **given)`."""
    exp, old, new = records(where, **given)
    out = where / "plans.txt"
    status, text, err = run("--calls", calls, "--exp", exp, "--old", old, "--new", new, "--out", out)
    whole = pathlib.Path(str(out) + ".whole.txt").read_text()
    written = out.read_text() if out.exists() else None
    return (status, text, err), written, whole


def read(where, exp, old, new, calls=",".join(CALLS), out=None):
    """The comparison of the records as they are: its result, and what was
    written (None: nothing)."""
    out = out or (where / "plans.txt")
    status, text, err = run("--calls", calls, "--exp", exp, "--old", old, "--new", new, "--out", out)
    return (status, text, err), (out.read_text() if out.exists() else None)


def test_one_report_the_same_in_the_three_builds_is_unchanged():
    with tempfile.TemporaryDirectory() as where_:
        where = pathlib.Path(where_)
        # A probe prints at every plan the gate builds: the same report more than once.
        (status, text, err), written, whole = compare(where, times=3)
        assert (status, err) == (0, "")
        assert written == text and whole == ""
        lines = text.splitlines()
        assert lines[0] == "the planner's report of each call, from three builds (PROTOCOL.md 4D)"
        names = ("plans-exp.csv.plans.txt", "plans-probe-old.err", "plans-probe-new.err")
        exp, old, new = (where / name for name in names)
        assert lines[1] == ("exp: %s; old: %s (%d line(s) printed); new: %s (%d line(s) printed)"
                            % (exp, old, 3 * len(CALLS), new, 3 * len(CALLS))), lines[1]   # one a plan the gate builds
        same = "   UNCHANGED  %s: one report in each build, the same text in all three (%d character(s))"
        assert lines[2:-1] == [same % (call, len(report(call))) for call in CALLS], lines[2:-1]
        assert lines[-1] == "4 of 4 call(s) with the same report in the three builds"
        assert sorted(p.name for p in where.iterdir()) == ["plans-exp.csv.plans.txt", "plans-probe-new.err",
                                                           "plans-probe-old.err", "plans.txt", "plans.txt.whole.txt"]


def test_a_report_that_differs_is_a_finding_written_whole():
    with tempfile.TemporaryDirectory() as where_:
        where = pathlib.Path(where_)
        base = {call: [report(call)] for call in CALLS}
        # new plans another volume of C3; old another family of C4.
        new = dict(base, **{C3: [report(C3, volume=55793953)]})
        old = dict(base, **{C4: [report(C4, family="avx2.c64.interleaved.4x5")]})
        (status, text, err), written, whole = compare(where, old=old, new=new)
        # A report that differs is printed, not an error of the record.
        assert (status, err) == (0, "") and written == text
        lines = text.splitlines()
        assert [line.split(":")[0] for line in lines[2:-1]] == [
            "   UNCHANGED  " + C1, "   UNCHANGED  " + C2, "   DIFFERENT  " + C3, "   DIFFERENT  " + C4], lines[2:-1]
        assert "   DIFFERENT  %s: exp 1 report(s), old 1, new 1" % C3 in text
        assert "(a build printed more than one report" not in text
        assert lines[-1] == "2 of 4 call(s) with the same report in the three builds"
        # Beside OUT: a call that differs, its report from each of the three builds, whole, a blank line after each.
        assert whole == ("== %s, from exp\n%s\n\n== %s, from old\n%s\n\n== %s, from new\n%s\n\n"
                         "== %s, from exp\n%s\n\n== %s, from old\n%s\n\n== %s, from new\n%s\n\n"
                         % (C3, report(C3), C3, report(C3), C3, report(C3, volume=55793953),
                            C4, report(C4), C4, report(C4, family="avx2.c64.interleaved.4x5"), C4, report(C4))), whole
        assert whole.count("== ") == 6


def test_a_build_printing_two_reports_of_a_call():
    with tempfile.TemporaryDirectory() as where_:
        where = pathlib.Path(where_)
        base = {call: [report(call)] for call in CALLS}
        two = dict(base, **{C2: [report(C2), report(C2, family="avx512.c64.planar.4x5")]})
        (status, text, err), written, whole = compare(where, old=two)
        # Every build printed a report: said, and exit 0.
        assert (status, err) == (0, "")
        assert "   DIFFERENT  %s: exp 1 report(s), old 2, new 1" % C2 in text
        assert TWICE_OR_NONE in text
        assert "3 of 4 call(s) with the same report in the three builds" in text
        assert whole.count("== %s, from old" % C2) == 2 and whole.count("== ") == 4
        assert "avx512.c64.planar.4x5" in whole and "avx512" not in text


def test_a_call_without_a_report_from_every_build_is_not_read():
    with tempfile.TemporaryDirectory() as where_:
        where = pathlib.Path(where_)
        base = {call: [report(call)] for call in CALLS}
        (status, text, err), written, whole = compare(where, new=dict(base, **{C1: [], C4: []}))
        assert status == 1 and err.strip() == "NOT READ: no report from every build for %s, %s" % (C1, C4), err
        assert "   DIFFERENT  %s: exp 1 report(s), old 1, new 0" % C1 in text
        assert TWICE_OR_NONE in text
        assert "2 of 4 call(s) with the same report in the three builds" in text
        # What there is of the call is written whole all the same.
        assert whole.count("== %s, from exp" % C1) == 1 and ("== %s, from new" % C1) not in whole
        # The experiment's record without the call, the probes with it: the same reading.
        (status, text, err), _, _ = compare(where, exp=dict(base, **{C2: []}), old=base, new=base)
        assert status == 1 and err.strip() == "NOT READ: no report from every build for %s" % C2, err
        assert "   DIFFERENT  %s: exp 0 report(s), old 1, new 1" % C2 in text


def test_the_calls_asked_for():
    with tempfile.TemporaryDirectory() as where_:
        where = pathlib.Path(where_)
        # A part of the calls, in the order given; an empty item is nothing; none, none.
        same = "   UNCHANGED  %s: one report in each build, the same text in all three (%d character(s))"
        (status, text, err), _, whole = compare(where, calls="%s,%s" % (C4, C1))
        assert (status, err) == (0, "")
        assert text.splitlines()[2:-1] == [same % (call, len(report(call))) for call in (C4, C1)]
        assert "2 of 2 call(s) with the same report in the three builds" in text
        (status, text, err), _, whole = compare(where, calls="%s,,%s," % (C3, C3))
        assert (status, err) == (0, "") and "2 of 2 call(s) with the same report in the three builds" in text
        (status, text, err), written, whole = compare(where, calls="")
        assert (status, err) == (0, "") and whole == ""
        assert written.endswith("0 of 0 call(s) with the same report in the three builds\n")


def test_malformed_and_missing_records_are_refused():
    with tempfile.TemporaryDirectory() as where_:
        where = pathlib.Path(where_)
        exp, old, new = records(where)
        # A line of the experiment's record that is not `call, plan_id, report` in tabs.
        keep, keep_old = exp.read_text(), old.read_text()
        exp.write_text(keep + "a line of two fields\tonly\n")
        (status, text, err), written = read(where, exp, old, new)
        assert (status, text, written) == (1, "", None)
        assert err.strip() == ("zqcbench_plans_compare: %s: not a line `call, plan_id, plan_report` in tabs: "
                               "'a line of two fields\\tonly'") % exp, err
        # A probe's line with too few fields; one that begins with ZQCPLAN and
        # a space is another line of the run, passed over.
        exp.write_text(keep)
        old.write_text(old.read_text() + "ZQCPLAN\t%s\t%s\n" % (C1, DTYPE[C1]))
        (status, text, err), written = read(where, exp, old, new)
        assert (status, text, written) == (1, "", None)
        assert err.strip() == ("zqcbench_plans_compare: %s: not a line `ZQCPLAN, call, dtype, report` in tabs: "
                               "'ZQCPLAN\\t%s\\t%s'" % (old, C1, DTYPE[C1])), err
        old.write_text(keep_old)
        # A record that is not there.
        new.unlink()
        (status, text, err), written = read(where, exp, old, new, calls=C1)
        assert (status, text, written) == (1, "", None)
        assert err.startswith("zqcbench_plans_compare: ") and "No such file or directory" in err, err
        # An output that cannot be written: the records read, nothing written.
        exp, old, new = records(where)
        (status, text, err), written = read(where, exp, old, new, calls=C1, out=where / "not-there" / "plans.txt")
        assert (status, text) == (1, ""), (status, text)
        assert err.startswith("zqcbench_plans_compare: ") and "No such file or directory" in err, err
        assert not (where / "not-there").exists()


def test_an_empty_experiment_record():
    with tempfile.TemporaryDirectory() as where_:
        where = pathlib.Path(where_)
        exp, old, new = records(where)
        exp.write_text("")   # no header, no call
        out = where / "plans.txt"
        status, text, err = run("--calls", C1, "--exp", exp, "--old", old, "--new", new, "--out", out)
        assert status == 1 and err.strip() == "NOT READ: no report from every build for %s" % C1
        assert "   DIFFERENT  %s: exp 0 report(s), old 1, new 1" % C1 in text and "0 of 1 call(s)" in text


def test_usage():
    whole = ["--calls", "a", "--exp", "e", "--old", "o", "--new", "n", "--out", "x"]
    for argv in ([], whole[:-2], whole[:-4], whole[:-6], whole[:-8], whole[:-1]):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                m.main(list(argv))
            except SystemExit as usage:
                assert usage.code == 2, (argv, usage.code)
            else:
                raise AssertionError("accepted: %r" % (argv,))
        assert out.getvalue() == "" and err.getvalue(), (argv, err.getvalue())


def test_run_from_the_repository_root():
    # The command line as the usage document gives it, from the repository's root.
    import subprocess
    import sys
    with tempfile.TemporaryDirectory() as where_:
        where = pathlib.Path(where_)
        base = {call: [report(call)] for call in CALLS}
        exp, old, new = records(where, new=dict(base, **{C3: [report(C3, volume=1)]}))
        out = where / "plans.txt"
        done = subprocess.run(
            [sys.executable, "-B", "benchmarks/scripts/zqcbench_plans_compare.py", "--calls", ",".join(CALLS),
             "--exp", str(exp), "--old", str(old), "--new", str(new), "--out", str(out)],
            capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[2]))
        assert (done.returncode, done.stderr) == (0, ""), done.stderr
        assert out.read_text() == done.stdout
        assert "3 of 4 call(s) with the same report in the three builds" in done.stdout
        assert "== %s, from new\n%s\n" % (C3, report(C3, volume=1)) in pathlib.Path(str(out) + ".whole.txt").read_text()


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in tests:
        f()
    print(f"test_zqcbench_plans_compare: {len(tests)} tests passed")
