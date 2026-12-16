#!/usr/bin/env python3
"""Tests for zqcbench_check_placement.py, on run directories written for the
purpose.

Each CSV is what `zqcbench seed-gate` writes of a process: a row a call, an
engine and a round, and a `round = all` row that repeats no measurement and
carries no address.  The columns are those of the recorded gate's CSV that the
checker reads, in their order (the first gate's CSV has neither
`output_elements` nor `output_policy`, and allocated its output afresh).
Every run directory is written to a temporary directory outside the checkout.
"""
from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import pathlib
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "zqcbench_check_placement", Path(__file__).with_name("zqcbench_check_placement.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

ARMS = ("real", "seeded", "real_again", "real_third")
# The first gate's columns, then the two the placed gate added.
OLD_COLUMNS = ("call engine dtype threads real_s seeded_s real_again_s real_third_s mismatch tcontract_rs_commit "
               "round rounds order output_real output_seeded output_real_again output_real_third "
               "buffer_a buffer_b buffer_bytes").split()
AT = OLD_COLUMNS.index("buffer_a")
NEW_COLUMNS = OLD_COLUMNS[:AT] + ["output_elements", "output_policy"] + OLD_COLUMNS[AT:]
CALLS = ("corpus/exchange.matrix@k0", "corpus/energy.coulomb@", "corpus/df.mo_vo_right@k0-1")
ENGINES = ("plan", "tblis")
BASE = 0x560120000000
SAID = "one address for the output of every cell in every process, every measurement saying so, under one_buffer: "


def record(path, threads, base=None, calls=CALLS, engines=ENGINES, rounds=8, policy="one_buffer", elements=1052352,
           old=False, address=None, skip=(), twice=()):
    """One process's gate CSV at `threads`.  `address(call, engine, round,
    arm)` says where the output of an arm was written in a round: None, the
    process's own one address a call (`base`, and the call's place in it; the
    engines of a cell share it); "", nowhere (the row says nothing).  `old`:
    the first gate's columns, which declared neither a policy nor a size.  A
    round in `skip` has no row, a round in `twice` has two."""
    def own(call):
        return "%#x" % ((BASE if base is None else base) + calls.index(call) * 0x1000)

    columns = list(OLD_COLUMNS if old else NEW_COLUMNS)
    text = io.StringIO()
    writer = csv.writer(text)   # as the gate writes a CSV: `order` holds commas, and is quoted
    writer.writerow(columns)
    for call in calls:
        for engine in engines:
            for r in ["%d" % i for i in range(rounds) if "%d" % i not in skip] + ["all"]:
                cells = dict.fromkeys(columns, "")
                cells.update(call=call, engine=engine, dtype="c64", threads=str(threads), real_s="1.409897100e-2",
                             seeded_s="1.408429400e-2", real_again_s="1.408321200e-2", real_third_s="1.409479900e-2",
                             mismatch="no", tcontract_rs_commit="6dc9a12fea4fdd36f065de23030f53a7c76978bb",
                             round=r, rounds=str(rounds), order="recorded,seeded,recorded_again,recorded_third",
                             buffer_a="0x1535007c3000", buffer_b="", buffer_bytes="1773568")
                if not old:
                    cells.update(output_elements=str(elements), output_policy=policy)
                if r != "all":
                    for arm in ARMS:
                        said = (address or (lambda *_: None))(call, engine, r, arm)
                        cells["output_" + arm] = own(call) if said is None else said
                row = [cells[c] for c in columns]
                writer.writerow(row)
                if r in twice:
                    writer.writerow(row)
    pathlib.Path(path).write_text(text.getvalue())


def placed(where, name="run", processes=(1, 2), threads=(1, 4), own=True, **given):
    """A run directory: a gate CSV of each process at each thread count.  With
    `own`, a process's block of addresses is its own (without: the same in
    every process).  The directory, as a path."""
    run_ = pathlib.Path(where) / name
    run_.mkdir()
    for t in threads:
        for p in processes:
            record(run_ / ("gate-%d-r%d.csv" % (t, p)), t, base=(BASE + p * 0x100000) if own else None, **given)
    return run_


def afresh(call, engine, r, arm):
    """The output allocated afresh a measurement, as the first gate's binary
    did: an address of each call, engine, round and arm."""
    return "%#x" % (BASE + CALLS.index(call) * 0x1000 + ENGINES.index(engine) * 0x800 + int(r) * 0x40 + ARMS.index(arm))


def rewrite(path, change):
    """The CSV at `path` with `change(rows)` applied, the rows lists of cells."""
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    change(rows)
    text = io.StringIO()
    csv.writer(text).writerows(rows)
    path.write_text(text.getvalue())


def said_in(path, column, value):
    """Every row of the CSV at `path`: `column` says `value`."""
    def change(rows):
        at = rows[0].index(column)
        for cells in rows[1:]:
            cells[at] = value
    rewrite(path, change)


def run(*argv):
    """The command as it is run: its status, its output and its errors."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = m.main([str(a) for a in argv])
    return status, out.getvalue(), err.getvalue()


def processes(text):
    """The lines said of a process each, their spaces one apart."""
    return [" ".join(line.split()) for line in text.splitlines() if "thread(s), process " in line]


def last(text):
    """The line that says whether one address was found."""
    return text.splitlines()[-1]


def noted(run_):
    """The error said of a run that was read at one thread count only."""
    return "zqcbench_check_placement: %s: no gate-4-r*.csv; 4 thread(s) not read\n" % run_


def said_of(text, call):
    """The line said of a call: its size and how its address sits over the processes."""
    found = [line for line in text.splitlines() if line.startswith("   `%s`: " % call.split("/")[-1])]
    assert len(found) == 1, (call, text)
    return found[0]


def moved(text):
    """The lines that say a call's output moved."""
    return [line for line in text.splitlines() if line.startswith("   moved: ")]


# What is said of a process: its cells and rounds, then its policy, an address
# a cell, none unsaid, a buffer a call.
HEAD = "%(t)d thread(s), process %(p)d: %(cells)d cell(s), %(declared)s round(s) a cell (%(rounds)d cell round(s))"
TAIL = ("; output_policy %(policy)s; %(at)d cell address(es) for %(cells)d cell(s); one address a call: %(one)s; "
        "%(unsaid)d measurement(s) of a round without an address; %(buffers)d buffer(s) for %(calls)d call(s)")
WHOLE = HEAD + TAIL
ONE = dict(cells=6, declared="['8']", rounds=48, at=6, unsaid=0, calls=3)
# What is said of a call: its size and how its address sits over the processes, then its addresses.
EACH = "1052352 element(s); one address in each process, another from process to process"
SAME = "1052352 element(s); the same address in every process"


def call_said(name, how, addresses):
    return "   `%s`: %s\n      %s" % (name, how, addresses)


def test_one_address_a_call_in_every_process_is_yes():
    with tempfile.TemporaryDirectory() as where:
        status, text, err = run(placed(where))
    assert (status, err) == (0, "")
    assert last(text) == SAID + "yes"
    assert processes(text) == [WHOLE % dict(ONE, t=t, p=p, policy="['one_buffer']", one="yes", buffers=3)
                               for t in (1, 4) for p in (1, 2)], text
    # A call: said after the processes of each thread count; one address in a process, the process's own.
    assert text.count(call_said("exchange.matrix@k0", EACH, "0x560120100000, 0x560120200000")) == 2
    assert text.count("      0x560120101000, 0x560120201000") == 2   # energy.coulomb@: the second call's place
    assert text.count("   `") == 6 and len(text.splitlines()) == 4 + 12 + 1
    assert not moved(text) and "NOT ONE BUFFER" not in text and "not each there once" not in text


def test_the_same_address_in_every_process_is_said_so():
    with tempfile.TemporaryDirectory() as where:
        same = placed(where, "same", own=False, threads=(1,))
        status, text, err = run(same)
        assert (status, err) == (0, noted(same)) and last(text) == SAID + "yes"
        for call in CALLS:
            assert said_of(text, call).endswith("; the same address in every process"), said_of(text, call)
        assert text.count("      0x560120000000, 0x560120000000") == 1
        # Two processes at one address, a third at its own.
        mixed = placed(where, "mixed", processes=(1, 2, 3), threads=(1,))
        record(mixed / "gate-1-r3.csv", 1, base=BASE + 0x100000)   # the third where the first is
        status, text, err = run(mixed)
        assert (status, err) == (0, noted(mixed)) and last(text) == SAID + "yes"
        for call in CALLS:
            assert said_of(text, call).endswith("; 2 address(es) over 3 process(es)"), said_of(text, call)
        assert text.count("      0x560120100000, 0x560120200000, 0x560120100000") == 1


def test_a_call_written_at_more_than_one_address_is_no():
    with tempfile.TemporaryDirectory() as where:
        # One buffer an engine, where one_buffer asks one a call: the call at two addresses.
        per_engine = placed(where, "per-engine", processes=(1,), threads=(1,), address=lambda call, engine, r, arm: (
            "%#x" % (BASE + 0x110000 + ENGINES.index(engine) * 0x1000) if call == CALLS[0] else None))
        status, text, err = run(per_engine)
        assert (status, err) == (1, noted(per_engine)) and last(text) == SAID + "NO"
        assert processes(text) == [WHOLE % dict(ONE, t=1, p=1, policy="['one_buffer']", one="NO", buffers=4)]
        assert moved(text) == ["   moved: corpus/exchange.matrix@k0 at ['0x560120110000', '0x560120111000']"]
        assert "NOT ONE BUFFER A CALL" not in text
        # Of one process nothing can be said but what it holds: two addresses.
        assert call_said("exchange.matrix@k0", SAME, "2 addresses") in text, text
        # One measurement of one arm at another address is enough.
        slipped = placed(where, "slipped", processes=(1,), threads=(1,))
        record(slipped / "gate-1-r1.csv", 1, address=lambda call, engine, r, arm: (
            "%#x" % (BASE + 0x800) if (call, engine, r, arm) == (CALLS[2], "tblis", "5", "seeded") else None))
        status, text, err = run(slipped)
        assert (status, err) == (1, noted(slipped)) and last(text) == SAID + "NO"
        # The call's own address, and the slip's: 7 addresses of 6 cells, 4 buffers of 3 calls.
        assert processes(text) == [WHOLE % dict(ONE, at=7, t=1, p=1, policy="['one_buffer']", one="NO", buffers=4)]
        assert moved(text) == ["   moved: corpus/df.mo_vo_right@k0-1 at ['0x560120000800', '0x560120002000']"]
        assert "NOT ONE BUFFER A CALL" not in text
        # One process of a run allocating afresh a measurement, as the first gate's binary did.
        whole = placed(where, "whole", processes=(1,))
        for t in (1, 4):
            record(whole / ("gate-%d-r2.csv" % t), t, base=BASE + 0x200000, address=afresh)
        status, text, err = run(whole)
        assert (status, err) == (1, "") and last(text) == SAID + "NO"
        said = processes(text)
        assert [line.split("; output_policy")[0] for line in said] == [
            HEAD % dict(ONE, t=t, p=p) for t in (1, 4) for p in (1, 2)]
        assert said[0].endswith(TAIL % dict(ONE, policy="['one_buffer']", one="yes", buffers=3))
        # Afresh a measurement: an address of each call, engine, round and arm.
        assert said[1].endswith(TAIL % dict(ONE, policy="['one_buffer']", one="NO", at=192, buffers=192))
        assert len(moved(text)) == 6, len(moved(text))   # the 3 calls of process 2, at each thread count
        exchange = moved(text)[2]   # a call's line, the calls in order of their names
        assert exchange.startswith("   moved: corpus/exchange.matrix@k0 at ['0x560120000000', '0x560120000001'")
        assert exchange.endswith("'0x5601200009c3']") and exchange.count("0x") == 64   # 8 rounds x 4 arms x 2 engines
        assert call_said("exchange.matrix@k0", EACH, "0x560120100000, 64 addresses") in text
        assert "NOT ONE BUFFER A CALL" not in text


def test_a_measurement_without_an_address_is_no():
    with tempfile.TemporaryDirectory() as where:
        lost = placed(where, "lost", processes=(1,), threads=(1,), address=lambda call, engine, r, arm: (
            "" if (call, engine, r, arm) in ((CALLS[1], "plan", "3", "real_third"),
                                             (CALLS[1], "plan", "4", "real")) else None))
        status, text, err = run(lost)
        assert (status, err) == (1, noted(lost)) and last(text) == SAID + "NO"
        assert processes(text) == [WHOLE % dict(ONE, t=1, p=1, policy="['one_buffer']", one="yes", unsaid=2, buffers=3)]
        assert not moved(text)
        # A call of which no measurement says an address: 8 rounds x 2 engines x 4 arms.
        unsaid = placed(where, "unsaid", processes=(1,), threads=(1,), address=lambda call, engine, r, arm: (
            "" if call == CALLS[1] else None))
        status, text, err = run(unsaid)
        assert (status, err) == (1, noted(unsaid)) and last(text) == SAID + "NO"
        # The call without an address has no buffer, and is not counted.
        assert processes(text)[0].endswith(TAIL % dict(
            ONE, policy="['one_buffer']", one="yes", at=4, unsaid=64, buffers=2, calls=2)), processes(text)[0]
        assert call_said("energy.coulomb@", SAME, "0 addresses") in text, text


def test_two_calls_of_one_process_at_one_buffer_are_no():
    with tempfile.TemporaryDirectory() as where:
        shared = placed(where, "shared", processes=(1,), threads=(1,), address=lambda call, engine, r, arm: (
            "%#x" % (BASE + 0x9000) if call in (CALLS[0], CALLS[1]) else None))
        status, text, err = run(shared)
        assert (status, err) == (1, noted(shared)) and last(text) == SAID + "NO"
        assert processes(text) == [WHOLE % dict(ONE, t=1, p=1, policy="['one_buffer']", one="yes", buffers=2)]
        assert "   NOT ONE BUFFER A CALL: corpus/exchange.matrix@k0 and corpus/energy.coulomb@" in text
        assert not moved(text)
        # Said, not asked for, under --as-it-is.
        status, said, err = run(shared, "--as-it-is")
        assert (status, err) == (0, noted(shared)) and last(said) == SAID + "not asked"
        assert said == text.replace(SAID + "NO", SAID + "not asked")


def test_rounds_of_a_cell_not_each_there_once_are_no():
    with tempfile.TemporaryDirectory() as where:
        # A round missing, a round twice, and one round less than the count the rows declare.
        for name, given, cell_rounds in (("short", {"skip": ("3",)}, 42), ("twice", {"twice": ("3",)}, 54),
                                         ("seven", {"rounds": 7}, 42)):
            odd = placed(where, name, processes=(1,), threads=(1,), **given)
            if name == "seven":
                said_in(odd / "gate-1-r1.csv", "rounds", "8")
            status, text, err = run(odd)
            assert (status, err) == (1, noted(odd)), (name, err)
            assert last(text) == SAID + "NO", name
            assert processes(text) == [(WHOLE + "; rounds of one cell not each there once: yes")
                                       % dict(ONE, t=1, p=1, rounds=cell_rounds, policy="['one_buffer']", one="yes",
                                              buffers=3)], (name, processes(text))
            assert not moved(text)


def test_the_first_gate_s_records_are_reported_as_they_are():
    # The first gate's binary allocated its output afresh and declared no policy.
    def first(run_, processes_):
        for t in (1, 4):
            for p in processes_:
                record(run_ / ("gate-%d-r%d.csv" % (t, p)), t, base=BASE + p * 0x100000, old=True, address=afresh)

    with tempfile.TemporaryDirectory() as where:
        old = pathlib.Path(where) / "first"
        old.mkdir()
        first(old, (1,))
        status, text, err = run(old)
        # Not what was asked for: no process says one_buffer.
        assert (status, err) == (1, "") and last(text) == SAID + "NO"
        assert "output_policy ['not declared']; " in text and "`exchange.matrix@k0`: not stated element(s);" in text
        assert "output_elements" not in text and "   moved: " in text
        status, said, err = run(old, "--as-it-is")
        assert (status, err) == (0, "") and last(said) == SAID + "not asked"
        assert said == text.replace(SAID + "NO", SAID + "not asked")
        # The placed gate's records under --as-it-is: the same report, nothing asked.
        new = placed(where, "new")
        status, text, err = run(new)
        assert (status, err) == (0, "") and last(text) == SAID + "yes"
        status, said, err = run(new, "--as-it-is")
        assert (status, err) == (0, "") and said == text.replace(SAID + "yes", SAID + "not asked")
        # One process of the first gate beside one of the placed gate: two policies in a run.
        mixed = pathlib.Path(where) / "mixed"
        mixed.mkdir()
        first(mixed, (1,))
        for t in (1, 4):
            record(mixed / ("gate-%d-r2.csv" % t), t, base=BASE + 0x200000)
        status, text, err = run(mixed)
        assert (status, err) == (1, "") and last(text) == SAID + "NO"
        assert TAIL % dict(ONE, policy="['not declared']", one="NO", at=192, buffers=192) in processes(text)[0]
        assert processes(text)[1] == WHOLE % dict(ONE, t=1, p=2, policy="['one_buffer']", one="yes", buffers=3)
        status, said, err = run(mixed, "--as-it-is")
        assert (status, err) == (0, "") and last(said) == SAID + "not asked"
        assert said == text.replace(SAID + "NO", SAID + "not asked")
        # A policy that is not one_buffer, said by a placed gate's record.
        other = placed(where, "other", processes=(1,), threads=(1,), policy="page")
        status, text, err = run(other)
        assert (status, err) == (1, noted(other)) and last(text) == SAID + "NO"
        assert processes(text)[0] == WHOLE % dict(ONE, t=1, p=1, policy="['page']", one="yes", buffers=3)


def test_nothing_to_read_is_refused():
    with tempfile.TemporaryDirectory() as where:
        tmp = pathlib.Path(where)
        # An empty directory, one that is not there, and one that holds no gate CSV.
        empty = tmp / "empty"
        empty.mkdir()
        for run_ in (empty, tmp / "absent"):
            status, text, err = run(run_)
            assert (status, text) == (1, "")
            assert err.strip() == "zqcbench_check_placement: %s: no gate-1,gate-4-r*.csv to read" % run_, err
        other = tmp / "other"
        other.mkdir()
        (other / "gate-1-summary.csv").write_text("call,engine,round\n")
        (other / "gate-2-r1.csv").write_text("call,engine,round\n")
        (other / "accept-1.out").write_text("")
        status, text, err = run(other)
        assert (status, text) == (1, "") and err.strip().endswith("no gate-1,gate-4-r*.csv to read")


def test_a_thread_count_without_its_records_is_noted():
    with tempfile.TemporaryDirectory() as where:
        one = placed(where, "one", threads=(1,))
        status, text, err = run(one)
        assert status == 0 and last(text) == SAID + "yes"
        assert err.strip() == "zqcbench_check_placement: %s: no gate-4-r*.csv; 4 thread(s) not read" % one, err
        assert len(processes(text)) == 2 and text.count("   `") == 3
        # The status is what was read.
        record(one / "gate-1-r3.csv", 1, address=afresh)
        status, text, err = run(one)
        assert status == 1 and last(text) == SAID + "NO" and err.strip().endswith("4 thread(s) not read")


def test_a_csv_that_cannot_be_read_is_refused():
    with tempfile.TemporaryDirectory() as where:
        run_ = placed(where, processes=(1,), threads=(1,))
        path = run_ / "gate-1-r1.csv"
        good = path.read_text()
        whole = run(run_)
        assert (whole[0], whole[2]) == (0, noted(run_)) and last(whole[1]) == SAID + "yes"
        # Without the column the checker reads.
        def without(rows):
            at = rows[0].index("output_real")
            for cells in rows:
                del cells[at]
        rewrite(path, without)
        status, text, err = run(run_)
        assert (status, text) == (1, "")
        assert err.strip() == "zqcbench_check_placement: %s: no column 'output_real' in a gate CSV" % run_, err
        # A declared count of rounds that is not a number.
        path.write_text(good)
        said_in(path, "rounds", "eight")
        status, text, err = run(run_)
        assert (status, text) == (1, "")
        assert err.strip() == "zqcbench_check_placement: invalid literal for int() with base 10: 'eight'", err
        # A row shorter than its header: nothing is said of what is not there.
        rewrite(path, lambda rows: rows[1].__delitem__(slice(-3, None)))
        status, text, err = run(run_)
        assert (status, text) == (1, "") and err.strip().startswith("zqcbench_check_placement: "), err
        # A name whose process is not a number: nothing is read of the thread count.
        # A file that is a directory: what was read before it was said.
        path.write_text(good)
        for made, message, said in ((run_ / "gate-1-rx.csv", "invalid literal for int() with base 10: 'x'", []),
                                    (run_ / "gate-1-r2.csv", "Is a directory", processes(whole[1])[:1])):
            made.mkdir()
            status, text, err = run(run_)
            assert (status, processes(text)) == (1, said) and message in err, (made, err)
            made.rmdir()
        # An empty file: nothing found in it, which is not one address a call.
        (run_ / "gate-1-r0.csv").write_text("")
        status, text, err = run(run_)
        assert (status, err) == (1, noted(run_))
        nothing = (WHOLE + "; rounds of one cell not each there once: yes") % dict(
            t=1, p=0, cells=0, declared="[]", rounds=0, policy="[]", at=0, one="yes", unsaid=0, buffers=0, calls=0)
        assert last(text) == SAID + "NO"
        assert processes(text) == [nothing] + processes(whole[1])   # then the run as it was


def test_the_processes_are_read_in_number_order():
    with tempfile.TemporaryDirectory() as where:
        run_ = placed(where, processes=(1, 2, 10), threads=(1,))
        status, text, err = run(run_)
        assert (status, err) == (0, noted(run_))
        assert [line.split(":")[0] for line in processes(text)] == [
            "1 thread(s), process 1", "1 thread(s), process 2", "1 thread(s), process 10"]
        assert text.count("      0x560120100000, 0x560120200000, 0x560120a00000") == 1


def test_usage():
    with tempfile.TemporaryDirectory() as where:
        for argv in ((), ("--as-it-is",), (where, "--nonsense"), (where, where)):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    m.main([str(a) for a in argv])
                except SystemExit as usage:
                    assert usage.code == 2, (argv, usage.code)
                else:
                    raise AssertionError("accepted: %r" % (argv,))
            assert out.getvalue() == "" and err.getvalue(), (argv, err.getvalue())


def test_run_from_the_repository_root():
    # The command line as the usage document gives it, from the repository's root.
    import subprocess
    import sys
    with tempfile.TemporaryDirectory() as where:
        run_ = placed(where)
        done = subprocess.run([sys.executable, "-B", "benchmarks/scripts/zqcbench_check_placement.py", str(run_)],
                              capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[2]))
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert last(done.stdout) == SAID + "yes" and len(processes(done.stdout)) == 4


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in tests:
        f()
    print(f"test_zqcbench_check_placement: {len(tests)} tests passed")
