#!/usr/bin/env python3
"""Tests for zqcbench_shift_summary.py, on records written for the purpose.

Each record is what `zqcbench seed-gate` writes, with the times the test chose:
the calls, the commits of the two recorded binaries and the times around them
are the placement worklog's.  The readings expected are those PROTOCOL.md
declares (`benchmarks/scripts/zqcbench-seed-alignment/`).  Every record is
written to a temporary directory outside the checkout.
"""
from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import pathlib
import random
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "zqcbench_shift_summary", Path(__file__).with_name("zqcbench_shift_summary.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

COLUMNS = ("call engine threads round real_s real_again_over_real real_third_over_real seeded_over_real "
           "mismatch real_sha256 buffer_a buffer_b tcontract_rs_commit output_real output_seeded "
           "output_real_again output_real_third output_policy").split()
C1 = "pbc_r_ri_gdf_hf_corpus/energy.coulomb@"
C2 = "cd_ri_ao2mo_corpus/df.mo_vo_right@k0-1"
C3 = "pbc_r_ri_gw_corpus/sigma.green@call001"
C4 = "pbc_r_ri_gdf_hf_corpus/exchange.matrix@k0"   # an alias row: one buffer read twice
# The two recorded binaries' commits; the others are of no record.
COMMITS = {"old": "8d6ab6d7", "new": "6dc9a12f", "exp": "0000000", "pad16": "0000000", "pad32": "0000000",
           "pad48": "0000000", "first": "1111111"}
BASE = {(C1, "plan"): 935.2e-6, (C1, "tblis"): 678.2e-6, (C2, "plan"): 998.6e-6,
        (C2, "tblis"): 2613.6e-6, (C3, "plan"): 363.2e-6, (C3, "tblis"): 107.8e-6,
        (C4, "plan"): 612.4e-6, (C4, "tblis"): 118.9e-6}


def record(path, binary, threads, seed, factor=None, noise=0.001, calls=(C1, C2, C3),
           digest="ab" * 32, per_arm=False, mismatch=False, two_pairs=False, alias=(), policy=None):
    """One process's CSV.  `factor` maps `(call, engine)` of this binary to a
    multiplier of the base time.  A call in `alias` is an alias row: one
    buffer read twice, as the gate's CSV leaves buffer_b empty for one.  With
    `per_arm`, every arm of a process writes its own buffer, as the first
    gate's binary allocated afresh a measurement.  `policy` is what the
    CSV's output_policy says (None: the first gate's binary said nothing, the
    others `one_buffer`)."""
    rng = random.Random(seed * 100 + threads * 10 + len(binary))
    lines = [",".join(COLUMNS)]
    for call in calls:
        base_a = 0x7F0000000000 + seed * 0x1000000 + calls.index(call) * 0x100000
        pair = [(hex(base_a), "" if call in alias else hex(base_a + 0x321000))]
        if two_pairs and call == calls[0]:
            pair.append((hex(base_a + 0x1000), hex(base_a + 0x322000)))
        for engine in ("plan", "tblis"):
            time = BASE[(call, engine)] * (factor or {}).get((call, engine), 1.0)
            # Every process allocates its buffer for itself: the address is
            # the process's own, as in a real record.
            at = hex(0x7f1000001000 + seed * 0x100000)
            own = [hex(int(at, 16) + 0x40 * i) for i in range(4)] if per_arm else [at] * 4

            def row(round_, arm_at):
                null = 1.0 + rng.gauss(0, noise)
                cells = dict.fromkeys(COLUMNS, "")
                cells.update(
                    call=call, engine=engine, threads=str(threads), round=round_,
                    real_s="%.9e" % (time * (1.0 + rng.gauss(0, noise))),
                    real_again_over_real="%.9f" % null, real_third_over_real="%.9f" % (1.0 + rng.gauss(0, noise)),
                    seeded_over_real="%.9f" % (1.0 + rng.gauss(0, noise)),
                    mismatch="yes" if (mismatch and call == calls[0] and engine == "plan"
                                       and round_ == "all") else "no",
                    real_sha256=digest, buffer_a=pair[len(pair) - 1 if two_pairs and round_ == "0" else 0][0],
                    buffer_b=pair[len(pair) - 1 if two_pairs and round_ == "0" else 0][1],
                    tcontract_rs_commit=COMMITS[binary],
                    output_policy=("one_buffer" if binary != "old" else "") if policy is None else policy,
                    output_real=own[0], output_seeded=own[1], output_real_again=own[2], output_real_third=own[3],
                )
                if round_ == "all":
                    cells.update(output_real="", output_seeded="", output_real_again="", output_real_third="")
                lines.append(",".join(cells[c] for c in COLUMNS))
            row("0", at)
            row("all", "")
    pathlib.Path(path).write_text("\n".join(lines) + "\n")


def run(*args):
    """The command as it is run: its status, its output and its errors."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = m.main(list(args))
    return status, out.getvalue(), err.getvalue()


def processes(tmp, group, binaries, count, factor_of=lambda binary, threads, run: {}, **given):
    """`count` processes of each binary at each thread count."""
    files = []
    for threads in (1, 4):
        for run in range(count):
            for binary in binaries:
                path = str(tmp / ("%s-%d-k%d-%s.csv" % (group, threads, run + 1, binary)))
                record(path, binary, threads, run, factor=factor_of(binary, threads, run), **given)
                files.append(path)
    return files


def line(text, call, engine, threads):
    """The first line that reads the cell of `call` at `threads`."""
    head = "   %-44s %d thr " % ("%s %s" % (call.split("/")[-1], engine), threads)
    found = [line for line in text.splitlines() if line.startswith(head)]
    assert len(found) == 1, (head, text[:600])
    return found[0]


def reading(worded):
    """The word a line reads off a cell: before `null` on the first cells'
    lines, last in the table."""
    words = worded.split()
    at = words.index("null") - 1 if "null" in words else len(words) - 1
    if words[at] == "reproduced" and words[at - 1] == "not":
        return "not reproduced"
    if words[at] == "differ" and words[at - 1] == "not":
        return "does not differ"
    return words[at]


def every_cell(text):
    """The rows of the table of every cell, both thread counts."""
    part = text.split("-- every cell")[1]
    found = [l for l in part.splitlines()[1:] if l.strip() and "thread(s):" not in l]
    assert len(found) == 12, found
    return found


def placed(text):
    """The lines that say, per binary, where the output of a cell was written."""
    return [l for l in text.splitlines()
            if l.startswith("   ") and "address(es)" in l and l.split()[0] in COMMITS]


def test_the_two_recorded_shifts_are_reproduced():
    # new against old, without overlap: both reproduced; TBLIS and the third
    # cell not.
    with tempfile.TemporaryDirectory() as where:
        shifts = {(C1, "plan"): 0.9465, (C2, "plan"): 1.0412}
        files = processes(Path(where), "shift", ("old", "new"), 4, lambda b, t, r: shifts if b == "new" else {})
        status, text, err = run(*files)
    assert status == 0 and err == ""
    assert "reproduced" in line(text, C1, "plan", 1) and "reproduced" in line(text, C1, "plan", 4), text[-1500:]
    assert "-5.350%" in line(text, C1, "plan", 1) and "+4.120%" in line(text, C2, "plan", 4)
    # The table of every cell: six a thread count, the two shifts among them.
    rows = every_cell(text)
    assert len(rows) == 12 and sum(r.split()[-2:] == ["not", "reproduced"] for r in rows) == 8, rows
    assert sum(r.split()[-2] != "not" and r.split()[-1] == "reproduced" for r in rows) == 4
    assert {r.split()[1] for r in rows} == {"plan", "tblis"}
    assert {r.split()[0] for r in rows} == {"df.mo_vo_right@k0-1", "energy.coulomb@", "sigma.green@call001"}
    assert "one digest of each over every process of every binary" in text
    # The first gate's binary says no output policy.
    assert "output policy: new ['one_buffer'], old ['(no output_policy column)']" in text, text[:900]
    assert ("operand addresses: B - A is the same in every process of every binary for 3 of 3 call(s) "
            "with two buffers; 0 alias call(s) read one buffer twice, no distance") in text
    where_ = placed(text)
    assert len(where_) == 2 and all("[1] address(es)" in l for l in where_), where_
    # One address in every process of `new` (four processes a cell, four
    # buffers of its own: compared within a process, not across); the
    # addresses of `old` are reported only: one within each of its
    # processes (the synthetic record gives a process one), four over the
    # four processes of a cell.
    assert "in every process" in where_[0] and where_[0].split()[0] == "new", where_
    assert where_[1].split()[0] == "old" and "allocated afresh" in where_[1], where_[1]
    assert "[4] over its processes" in where_[1], where_[1]
    assert "THE OUTPUT MOVED" not in text and "NOT AS THE PROTOCOL NEEDS" not in text
    # The table of every cell has the third cell, not the first two again.
    assert "sigma.green@call001" in "\n".join(every_cell(text))
    # The two cells the protocol asks about are read first, at both thread
    # counts, one line a pair (two binaries: one pair).
    assert text.count("-- the cells read first") == 1 and text.count(" null at most ") == 4


def test_overlapping_ranges_beyond_the_floor_are_inconclusive():
    with tempfile.TemporaryDirectory() as where:
        files = processes(Path(where), "over", ("old", "new"), 4,
                          lambda b, t, r: {(C1, "plan"): [0.90, 0.96, 1.02, 1.04][r]} if b == "new" else {})
        status, text, err = run(*files)
    assert status == 0 and err == ""
    assert "inconclusive" in line(text, C1, "plan", 1), line(text, C1, "plan", 1)


def test_one_process_a_side_is_printed_and_not_read():
    with tempfile.TemporaryDirectory() as where:
        status, text, err = run(*processes(Path(where), "gate", ("new", "exp"), 1))
    assert status == 0 and err == ""
    assert "not read (1 and 1 process(es))" in line(text, C1, "plan", 1)
    assert "1 thread(s): exp against new" in text and "does not differ" not in text, text
    assert "differs" not in text.split("-- the cells read first")[1], text


def test_operands_that_differ_between_binaries_are_not_as_the_protocol_needs():
    # Said in the text of the group; the reading of the record is not an error.
    with tempfile.TemporaryDirectory() as where:
        tmp = Path(where)
        files = processes(tmp, "dig", ("old", "new"), 4)
        record(files[1], "new", 1, 0, digest="cd" * 32)
        status, text, err = run(*files)
    assert (status, err) == (0, "")
    assert "NOT AS THE PROTOCOL NEEDS" in text and "2 digest(s)" in text, text[:500]
    assert "energy.coulomb" not in text.split("-- the cells read first")[0]
    assert "-- the cells read first" not in text and "-- every cell" not in text


def test_an_output_that_moved_within_a_process_is_said():
    # Every arm its own buffer, as `old` allocated afresh: said of any binary
    # but `old`.
    with tempfile.TemporaryDirectory() as where:
        tmp = Path(where)
        files = processes(tmp, "moved", ("old", "new"), 4)
        record(files[0], "old", 1, 0, per_arm=True)
        record(files[1], "new", 1, 0, per_arm=True)
        status, text, err = run(*files)
    assert status == 0 and err == ""
    moved = [l for l in text.splitlines() if "THE OUTPUT MOVED" in l]
    # Six cells (a cell is a call and an engine) of the one process: only `new` is named.
    assert len(moved) == 6 and all("from new (" in l for l in moved), moved
    assert all("4 address(es)" in moved_line for moved_line in moved), moved
    assert "at [1, 4] address(es) within a process" in text
    assert "NOT AS THE PROTOCOL NEEDS" not in text   # where the output went is not section 4(E)'s operands


def test_a_disagreement_and_two_pairs_of_operand_addresses():
    with tempfile.TemporaryDirectory() as where:
        tmp = Path(where)
        files = processes(tmp, "bad", ("old", "new"), 4)
        record(files[1], "new", 1, 0, mismatch=True)
        status, text, err = run(*files)
        assert (status, err) == (0, "") and "did not agree" in text
        files = processes(tmp, "pairs", ("old", "new"), 4)
        record(files[0], "old", 1, 0, two_pairs=True)
        status, text, err = run(*files)
    assert (status, err) == (0, "") and "2 pair(s) of addresses" in text


def test_a_pad_against_the_experiment_build():
    # The same rule, other words: `differs` and `does not differ`, never
    # `reproduced`.
    with tempfile.TemporaryDirectory() as where:
        tmp = Path(where)
        files = []
        for threads in (1, 4):
            for p in range(4):
                for binary, factor in (("exp", {}), ("pad16", {(C1, "plan"): 0.97}), ("pad32", {}),
                                       ("pad48", {(C2, "plan"): 1.03})):
                    path = str(tmp / ("pad-%d-p%d-%s.csv" % (threads, p, binary)))
                    record(path, binary, threads, p, factor=factor, calls=(C1, C2))
                    files.append(path)
        text = run("--first", C1 + ":plan," + C2 + ":plan", *files)[1]

        def lines(call, engine, threads):
            head = "   %-44s %d thr " % ("%s %s" % (call.split("/")[-1], engine), threads)
            found = [l for l in text.splitlines() if l.startswith(head)]
            assert len(found) == 6, found
            return found

        first = lines(C1, "plan", 1)
        # exp against pad16, which is 3% the faster on the first call.
        words = first[0].split()
        shift = float(words[words.index("differs") - 1].rstrip("%")) / 100.0
        # (within 0.1 percentage point: four samples with 0.1% noise)
        assert abs(shift - (1.0 / 0.97 - 1.0)) < 0.001 and reading(first[0]) == "differs", first[0]
        assert sum(reading(l) == "differs" for l in first) == 3, first
        assert sum(reading(l) == "does not differ" for l in first) == 3, first
        second = lines(C2, "plan", 4)
        # pad48 is 3% the slower there, and is the second of each of its pairs.
        assert [reading(l) for l in second] == ["does not differ", "does not differ", "differs",
                                                 "does not differ", "differs", "differs"], second
        assert all("-2.91" in l for l in second if reading(l) == "differs"), second
        assert "reproduced" not in text
        out = str(tmp / "cells.csv")
        status, text, err = run("--out", out, *files)
        assert (status, err) == (0, "")
        rows = [l.split(",") for l in pathlib.Path(out).read_text().splitlines()]
    assert rows[0][:4] == ["group", "threads", "call", "engine"] and len(rows) > 4
    # The two cells read first are in the table before every cell, and again with them.
    assert [r[2] for r in rows[1:5]] == [C1, C1, C2, C2] and [r[1] for r in rows[1:5]] == ["1", "4", "1", "4"]


def test_an_alias_row_and_a_row_without_an_operand_address():
    # The gate's CSV leaves buffer_b empty for an alias row (as the recorded
    # gates' do for exchange.matrix@k0).  The record is read; the call has no
    # distance to compare.
    with tempfile.TemporaryDirectory() as where:
        tmp = pathlib.Path(where)
        files = []
        for binary in ("new", "exp"):
            path = str(tmp / ("alias-1-r1-%s.csv" % binary))
            record(path, binary, 1, 0, calls=(C1, C4), alias=(C4,))
            files.append(path)
        status, text, err = run(*files)
        assert (status, err) == (0, "") and "NOT AS THE PROTOCOL NEEDS" not in text, text[:600]
        assert ("for 1 of 1 call(s) with two buffers; "
                "1 alias call(s) read one buffer twice, no distance") in text, text[:900]
        # Its two cells are in the table of every cell like any other's.
        assert sum("exchange.matrix@k0" in l for l in text.split("-- every cell")[1].splitlines()) == 2
        # A record that names no operand address at all is not read.
        record(files[0], "new", 1, 0, calls=(C1, C4), alias=(C1, C4))
        text = pathlib.Path(files[0]).read_text().replace("0x7f0000000000", "")
        pathlib.Path(files[0]).write_text(text)
        status, text, err = run(*files)
    assert (status, err) == (0, "") and "no operand address recorded" in text


def test_only_the_binary_called_old_is_not_held_to_one_address():
    # Another binary that says no policy and moved its output is reported as
    # having moved; the policies are listed per binary.
    with tempfile.TemporaryDirectory() as where:
        tmp = Path(where)
        files = []
        for threads in (1, 4):
            for p in range(2):
                path = str(tmp / ("mix-%d-k%d-first.csv" % (threads, p + 1)))
                record(path, "first", threads, p, policy="", per_arm=(p == 0))
                files.append(path)
                path = str(tmp / ("mix-%d-k%d-new.csv" % (threads, p + 1)))
                record(path, "new", threads, p)
                files.append(path)
        status, text, err = run(*files)
    assert (status, err) == (0, "")
    assert "output policy: first ['(no output_policy column)'], new ['one_buffer']" in text, text[:900]
    moved = [l for l in text.splitlines() if "THE OUTPUT MOVED" in l]
    # One process of `first` at each thread count moved: its six cells, twice.
    assert len(moved) == 12 and all("from first (" in l for l in moved), moved
    assert all("4 address(es), none missing" in l for l in moved), moved
    assert ("   first    the output of a cell was written at [1, 4] address(es) in every process"
            "  -- NOT ONE, see below") in text
    assert "NOT AS THE PROTOCOL NEEDS" not in text


def test_a_policy_that_is_not_one_buffer_is_said_as_it_is():
    with tempfile.TemporaryDirectory() as where:
        files = processes(Path(where), "page", ("new", "exp"), 2, policy="page")
        status, text, err = run(*files)
    assert (status, err) == (0, "")
    assert "output policy: exp ['page'], new ['page']" in text, text[:900]
    assert "THE OUTPUT MOVED" not in text   # one address is all that is required of the output


def test_the_words_of_a_shift():
    same = [1.0, 1.0, 1.0, 1.0]
    # Beyond one another: every process of one beyond every process of the other.
    shift, beyond, big = m.verdict([1.05, 1.06, 1.07, 1.08], same)
    assert beyond and big and abs(shift - 0.065) < 1e-12
    shift, beyond, big = m.verdict([0.95, 0.96, 0.97, 0.98], same)
    assert beyond and big and abs(shift + 0.035) < 1e-12
    # Overlapping ranges: not beyond, whatever the shift.
    shift, beyond, big = m.verdict([0.99, 1.05, 1.06, 1.07], [1.0, 1.01, 1.02, 1.03])
    assert not beyond and big
    # The floor of 1%, strictly.
    assert m.verdict([1.011] * 4, same)[2] and not m.verdict([1.009] * 4, same)[2]
    assert m.verdict([0.989] * 4, same)[2] and not m.verdict([0.991] * 4, same)[2]
    assert m.FLOOR == 0.01 and m.LEAST == 4
    # The words: `new` against `old` reproduces; any other pair differs.
    assert m.words(("new", "old"), True, True, (4, 4), True) == "reproduced"
    assert m.words(("new", "old"), False, False, (4, 4), True) == "not reproduced"
    assert m.words(("new", "old"), True, False, (4, 4), True) == "inconclusive"
    assert m.words(("new", "old"), False, True, (4, 4), True) == "inconclusive"
    assert m.words(("exp", "new"), True, True, (4, 4), True) == "differs"
    assert m.words(("exp", "new"), False, False, (4, 4), True) == "does not differ"
    assert m.words(("exp", "new"), True, False, (4, 4), True) == "inconclusive"
    # Fewer than four processes on a side: printed, not read.
    assert m.words(("new", "old"), True, True, (3, 4), False) == "not read (3 and 4 process(es))"
    assert m.words(("exp", "new"), False, False, (4, 1), False) == "not read (4 and 1 process(es))"
    assert m.pct(0.0535) == "+5.350%" and m.pct(-0.0105) == "-1.050%"


def test_the_record_names_are_read_off_the_file_names():
    for name, want in (("shift-1-k2-new.csv", ("shift", "1", "new")), ("pad-4-p1-pad16.csv", ("pad", "4", "pad16")),
                       ("gate-1-r5-exp.csv", ("gate", "1", "exp")),
                       ("gate-4-r5-binary-a128-a3ff93568bd4.csv", ("gate", "4", "binary-a128-a3ff93568bd4"))):
        found = m.NAME.match(name[:-4])   # as `read`: off the stem
        assert found and (found["group"], found["threads"], found["binary"]) == want, name
    for name in ("new.csv", "shift-new.csv", "shift-k2-new.csv", "shift-1-x2-new.csv", "shift-1-k2.csv", "shift-1-k2"):
        assert m.NAME.match(name[:-4] if name.endswith(".csv") else name) is None, name


def test_missing_and_malformed_records_are_refused():
    with tempfile.TemporaryDirectory() as where:
        tmp = pathlib.Path(where)
        files = processes(tmp, "ok", ("old", "new"), 1)
        # Not named as the records are.
        other = tmp / "new.csv"
        other.write_text(pathlib.Path(files[1]).read_text())
        status, text, err = run(str(other), *files)
        assert (status, text) == (1, "")
        assert err.strip() == "zqcbench_shift_summary: %s: not named GROUP-THREADS-RUN-BINARY.csv" % other
        # Not a seed-gate CSV.
        other = tmp / "gate-1-r1-other.csv"
        other.write_text("call,engine\n%s,plan\n" % C1)
        status, text, err = run(str(other))
        assert (status, text) == (1, "") and err.strip() == "zqcbench_shift_summary: %s: not a seed-gate CSV" % other
        # The time's column, and none of the rest the reading needs: nothing is read of it.
        other.write_text("call,engine,real_s\n%s,plan,1e-3\n" % C1)
        status, text, err = run(str(other))
        assert (status, text) == (1, "=" * 110 + "\nthe group gate: 1 file(s)\n"), text
        assert err.strip() == "zqcbench_shift_summary: no column 'mismatch'", err
        # No record at all.
        status, _, err = run(str(tmp / "gate-1-r1-absent.csv"))
        assert status == 1 and "No such file" in err
        # A CSV without a column the reading needs.
        broken = tmp / "gate-1-r1-broken.csv"
        broken.write_text(pathlib.Path(files[1]).read_text().replace("tcontract_rs_commit,", "", 1))
        status, _, err = run(str(broken))
        assert status == 1 and err.strip() == "zqcbench_shift_summary: no column 'tcontract_rs_commit'", err
        # Whole-run rows whose times are not numbers: refused, with Python's word for it.
        lines = pathlib.Path(files[1]).read_text().splitlines()
        head = lines[0].split(",")
        for column, value, message in (("real_s", "", "could not convert string to float: ''"),
                                       ("real_again_over_real", "1e", "could not convert string to float: '1e'")):
            rows = [line.split(",") for line in lines]
            for cells in rows[1:]:
                if cells[head.index("round")] == "all":
                    cells[head.index(column)] = value
            path = tmp / ("gate-1-r1-broken-%s.csv" % column)
            path.write_text("\n".join(",".join(cells) for cells in rows) + "\n")
            status, text, err = run(str(path))
            # The group's record was described before; no cell was read.
            assert status == 1 and err.strip() == "zqcbench_shift_summary: %s" % message, (column, err)
            assert "the group gate: 1 file(s)" in text and "-- the cells read first" not in text, text
        # The thread count is read off the name, not the column: a column that
        # is not a number changes nothing of the reading.
        rows = [line.split(",") for line in lines]
        for cells in rows[1:]:
            cells[head.index("threads")] = "one"
        other = tmp / "gate-1-r1-said.csv"
        other.write_text("\n".join(",".join(cells) for cells in rows) + "\n")
        said = run(str(other))
        other.write_text(pathlib.Path(files[1]).read_text())   # the same name, the column as it was
        assert said == run(str(other)) and said[0] == 0


def test_usage():
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            m.main([])
        except SystemExit as usage:
            assert usage.code == 2
        else:
            raise AssertionError("accepted: no record")
    assert out.getvalue() == "" and err.getvalue()


def test_run_from_the_repository_root():
    # The command line as the usage document gives it, on one record.
    import subprocess
    import sys
    with tempfile.TemporaryDirectory() as where:
        files = processes(pathlib.Path(where), "cli", ("old", "new"), 4)
        run_ = subprocess.run([sys.executable, "-B", "benchmarks/scripts/zqcbench_shift_summary.py", *files],
                              capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[2]))
    assert run_.returncode == 0 and run_.stderr == "", run_.stderr
    assert "the group cli: 16 file(s)" in run_.stdout and "-- the cells read first" in run_.stdout


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in tests:
        f()
    print(f"test_zqcbench_shift_summary: {len(tests)} tests passed")
