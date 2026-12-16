#!/usr/bin/env python3
"""Tests for zqcbench_align_summary.py, on records written for the purpose.

Each record is what `zqcbench seed-align` writes, with samples drawn around a
time the test chose; the readings expected are those PROTOCOL.md declares
(`benchmarks/scripts/zqcbench-seed-alignment/`).  Every record is written to a
temporary directory outside the checkout.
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
    "zqcbench_align_summary", Path(__file__).with_name("zqcbench_align_summary.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

COLUMNS = """experiment call engine dtype threads process round arm position offset_bytes secs spread samples
output_at output_mod16 output_mod32 output_mod64 output_class output_page output_in_page output_sha256 agreement
allowance_used mismatch notes output_elements arena_at arena_bytes held_buffers output_mode buffer_a buffer_b
buffer_bytes real_census real_sha256 b_conjugate plan_id prime_ms reps statistic rounds offsets order_rule
tcontract_rs_commit cpu core_set build_flags profile""".split()
assert len(COLUMNS) == 48, len(COLUMNS)
CALL = "corpus/case@tag"
BASE = {"plan": 1e-3, "tblis": 1e-4}


def record(path, threads, process, base, factor=None, offsets=None, rounds=2, engines=("plan", "tblis"),
           noise=0.004, seed=1, mismatch_one=False, digest="ab" * 32, held=0, mode="arena",
           arena_moved=False, null_factor=None):
    """One process's CSV.  `factor` maps `(engine, threads, offset)` to a
    multiplier of `base[engine]`; `null_factor` the same of the null arm's
    samples (None: the same time as the offset arm's)."""
    rng = random.Random(seed * 1000 + process * 10 + threads)
    # A fresh output has one place a round, as the command has it.
    places = [0] if mode != "arena" else list(offsets or m.OFFSETS)
    n = len(places)
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(COLUMNS)

    def add(round_, arm, position, place, engine):
        offset = places[place] if mode == "arena" else 0
        at = 0x7F0000000000 + process * 0x100000 + offset
        time = base[engine] * (factor or {}).get((engine, threads, offset), 1.0)
        if arm == "null" and null_factor:
            time *= null_factor.get((engine, threads, offset), 1.0)
        samples = [time * (1 + rng.gauss(0, noise)) for _ in range(5)]
        row = dict.fromkeys(COLUMNS, "")
        row.update(
            experiment="seed-align", call=CALL, engine=engine, dtype="c64", threads=str(threads),
            process=str(process), round=round_, arm=arm, position=str(position),
            offset_bytes=str(offset) if mode == "arena" else "",
            secs="%.9e" % m.median(samples), spread="0.001",
            samples=" ".join("%.9e" % s for s in samples), output_at="0x%x" % at,
            output_mod16=str(at % 16), output_mod32=str(at % 32), output_mod64=str(at % 64),
            output_class=m.aligned_to(offset), output_page=str(at // 4096),
            output_in_page=str(at % 4096), output_sha256="0" * 64,
            agreement="" if engine == engines[0] else "1.0e-16", allowance_used="",
            mismatch="yes" if (mismatch_one and engine == engines[0] and round_ == "0") else "no",
            notes="", output_elements="1",
            arena_at="" if mode != "arena" else "0x%x" % (
                0x7F0000000000 + (0x1000 if arena_moved and round_ == "1" else 0) + process * 0x100000),
            arena_bytes="" if mode != "arena" else "8192", held_buffers=str(held), output_mode=mode,
            buffer_a="0x7f1000000000", buffer_b="0x7f1000001000", buffer_bytes="65536",
            real_census="1/0/0", real_sha256=digest, b_conjugate="none", plan_id="0123456789abcdef",
            prime_ms="1500", reps="5", statistic="Median", rounds=str(rounds),
            offsets=" ".join(map(str, m.OFFSETS)),
            order_rule="(process * rounds + round) mod offsets, then ascending",
        )
        # As the command writes a CSV: a field with a comma in it is quoted.
        writer.writerow([row[c] for c in COLUMNS])

    for position in range(n):
        for engine in engines:
            add("settle", "offset", position, position % n, engine)
    for r in range(rounds):
        start = (process * rounds + r) % n
        for position in range(n):
            for arm in ("offset", "null"):
                for engine in engines:
                    add(str(r), arm, position, (start + position) % n, engine)
    pathlib.Path(path).write_text(text.getvalue())


def run(*argv):
    """The command as it is run: its status, its output and its errors."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = m.main(list(argv))
    return status, out.getvalue(), err.getvalue()


def processes(tmp, name, **given):
    """Eight processes at each thread count; the paths, as `p-t`."""
    return {(p, t): str(tmp / ("%s-%d-%d.csv" % (name, p, t)))
            for p in range(8) for t in (1, 4)
            if record(tmp / ("%s-%d-%d.csv" % (name, p, t)), t, p, BASE, seed=t, **given) is None}


def cells(text):
    """The last table: a cell's line each, its words one space apart."""
    return [" ".join(line.split()) for line in text.split("== the cells")[1].splitlines() if "thread(s):" in line]


def block(text, engine, threads):
    """The lines of one cell's table: from its heading to the next."""
    head = "== %s %s at %d thread(s)" % (CALL, engine, threads)
    part = text.split(head, 1)[1]
    return part.split("\n== ", 1)[0].splitlines()


def offset_line(lines, offset):
    found = [line for line in lines if line.startswith("   %-8d" % offset)]
    assert len(found) == 1, (offset, lines[:6])
    return found[0]


def verdict(line):
    """YES, no or - : the reading of a row of a table."""
    found = [tok for tok in line.split() if tok in ("YES", "no", "-")]
    assert len(found) == 1, line
    return found[0]


# The 16-byte-only offsets of TBLIS 5% slower at 1 thread: the effect the
# experiment was made to reproduce.
EDGE = {(e, t, o): 1.05 for e in ("tblis",) for t in (1,) for o in m.A16}


def test_noise_alone_changes_nothing():
    with tempfile.TemporaryDirectory() as where:
        status, text, err = run("alignment", *processes(Path(where), "flat").values())
    assert status == 0 and err == ""
    got = cells(text)
    assert len(got) == 4 and all("does not change the time" in g for g in got), got
    assert "no offset differs from 0" in text and "the bound measured here" in text
    assert "16 valid, 0 excluded" in text
    assert [verdict(offset_line(block(text, "tblis", 1), o)) for o in m.OFFSETS] == ["-"] + ["no"] * 7
    assert "ALIGNMENT DOES NOT CHANGE THE TIME" in text and "ALIGNMENT CHANGES THE TIME" not in text


def test_the_16_byte_only_offsets_read_as_a_16_32_boundary():
    with tempfile.TemporaryDirectory() as where:
        text = run("alignment", *processes(Path(where), "edge", factor=EDGE).values())[1]
    assert cells(text) == [
        "%s plan 1 thread(s): alignment does not change the time" % CALL,
        "%s tblis 1 thread(s): alignment CHANGES the time" % CALL,
        "%s plan 4 thread(s): alignment does not change the time" % CALL,
        "%s tblis 4 thread(s): alignment does not change the time" % CALL,
    ]
    assert "a 16/32 boundary" in text and "a 32/64 boundary" not in text
    table = block(text, "tblis", 1)
    read = [verdict(offset_line(table, o)) for o in m.OFFSETS]
    assert read == ["-", "YES", "no", "YES", "no", "YES", "no", "YES"], table
    # Only the cell that changes says so above its table.
    assert text.count("ALIGNMENT CHANGES THE TIME of this cell") == 1


def test_a_slow_32_byte_offset_reads_as_a_32_64_boundary():
    edge32 = dict(EDGE)
    edge32[("tblis", 1, 32)] = 1.05
    with tempfile.TemporaryDirectory() as where:
        text = run("alignment", *processes(Path(where), "edge32", factor=edge32).values())[1]
    assert "a 32/64 boundary" in text and "a 16/32 boundary" not in text
    table = block(text, "tblis", 1)
    assert [verdict(offset_line(table, o)) for o in m.OFFSETS] == ["-", "YES", "YES", "YES", "no", "YES", "no", "YES"]


def test_a_class_that_is_not_one_reads_as_continuous_with_the_address():
    cont = dict(EDGE)
    cont.update({("tblis", 1, 0): 1.05, ("tblis", 1, 64): 1.0, ("tblis", 1, 4096): 1.05})
    with tempfile.TemporaryDirectory() as where:
        text = run("alignment", *processes(Path(where), "cont", factor=cont).values())[1]
    assert "continuous with the address mod 64 (0 vs 64 differ within one class)" in text, text[-900:]
    assert "a 16/32 boundary" not in text and "a 32/64 boundary" not in text


def test_the_effect_must_be_beyond_the_floor():
    # Beyond the floor of 1%: yes; 0.5%, with no null at all: no.
    with tempfile.TemporaryDirectory() as where:
        tmp = Path(where)
        half = {(e, t, o): 1.005 for (e, t, o) in EDGE}
        status, text, _ = run("alignment", *processes(tmp, "half", factor=half, noise=0.0).values())
        assert status == 0
        assert all("does not change the time" in g for g in cells(text))
        assert "the bound measured here: |E| at most 0.500%" in text
        beyond = {(e, t, o): 1.02 for (e, t, o) in EDGE}
        text = run("alignment", *processes(tmp, "beyond", factor=beyond, noise=0.0).values())[1]
    assert "ALIGNMENT CHANGES THE TIME of this cell" in text and "a 16/32 boundary" in text
    table = block(text, "tblis", 1)
    assert [verdict(offset_line(table, o)) for o in m.OFFSETS] == ["-", "YES", "no", "YES", "no", "YES", "no", "YES"]
    assert "+2.000%" in offset_line(table, 16)


def test_an_effect_within_twice_the_null_does_not_count():
    # 1.5% at the 16-byte-only offsets against a null of 1.0%: the floor is
    # twice the null, 2.0%, and the effect is within it.
    effect = {(e, t, o): 1.015 for (e, t, o) in EDGE}
    with tempfile.TemporaryDirectory() as where:
        tmp = Path(where)
        wide = {(e, t, o): 1.010 for (e, t, o) in EDGE}
        text = run("alignment", *processes(tmp, "wide", factor=effect, null_factor=wide, noise=0.0).values())[1]
        table = block(text, "tblis", 1)
        assert "the run's null 1.000%: an offset differs when |E| is beyond 2.00%" in "\n".join(table)
        assert [verdict(offset_line(table, o)) for o in m.OFFSETS] == ["-", "no", "no", "no", "no", "no", "no", "no"]
        assert "alignment does not change the time" in cells(text)[1]
        # The same effect against a null of 0.7%: the floor is 1.4%.
        narrow = {(e, t, o): 1.007 for (e, t, o) in EDGE}
        text = run("alignment", *processes(tmp, "narrow", factor=effect, null_factor=narrow, noise=0.0).values())[1]
    table = block(text, "tblis", 1)
    assert "the run's null 0.700%: an offset differs when |E| is beyond 1.40%" in "\n".join(table)
    assert [verdict(offset_line(table, o)) for o in m.OFFSETS] == ["-", "YES", "no", "YES", "no", "YES", "no", "YES"]


def test_six_of_the_eight_processes_must_agree():
    # The same 5% in five processes of eight: beyond the floor, but five do
    # not agree; in six: a reading.
    with tempfile.TemporaryDirectory() as where:
        tmp = Path(where)

        def group(name, moved):
            files = []
            for t in (1, 4):
                for p in range(8):
                    path = tmp / ("%s-%d-%d.csv" % (name, p, t))
                    record(path, t, p, BASE, seed=t, noise=0.0, factor=EDGE if (t == 1 and p in moved) else None)
                    files.append(str(path))
            return files

        text = run("alignment", *group("five", set(range(5))))[1]
        table = block(text, "tblis", 1)
        line = offset_line(table, 16)
        assert "+5.000%" in line and "5 of 8" in line and verdict(line) == "no", line
        assert "alignment does not change the time" in cells(text)[1]
        text = run("alignment", *group("six", set(range(6))))[1]
    table = block(text, "tblis", 1)
    line = offset_line(table, 16)
    assert "6 of 8" in line and verdict(line) == "YES", line
    assert "alignment CHANGES the time" in cells(text)[1]


def test_a_process_whose_engines_disagreed_is_excluded_and_listed():
    # Seven remain, which is enough.
    with tempfile.TemporaryDirectory() as where:
        tmp = Path(where)
        files = processes(tmp, "broken")
        record(files[(0, 1)], 1, 0, BASE, mismatch_one=True)
        status, text, err = run("alignment", *files.values())
    assert status == 0 and err == ""
    assert "15 valid, 1 excluded" in text
    assert "EXCLUDED %s at 1 thread(s), process 0: " % CALL in text, text[:600]
    assert " %s plan mismatch yes" % CALL in text, text[:600]
    assert all("INCONCLUSIVE" not in g for g in cells(text))


def test_fewer_than_six_valid_processes_is_no_reading():
    # Fewer than six valid processes at a thread count: inconclusive there,
    # whatever is seen; the other thread count is read.
    with tempfile.TemporaryDirectory() as where:
        tmp = Path(where)
        files = processes(tmp, "few", factor=EDGE)
        kept = [path for (p, t), path in files.items() if t == 1 or p < 6]
        text = run("alignment", *kept)[1]
        got = cells(text)
        assert got[1].endswith("CHANGES the time") and all("INCONCLUSIVE" not in g for g in got), got
        assert "NO READING of this cell" not in text
        assert "14 valid, 0 excluded" in text
        # Five is not enough.
        kept = [path for (p, t), path in files.items() if t == 1 or p < 5]
        text = run("alignment", *kept)[1]
    got = cells(text)
    assert "13 valid, 0 excluded" in text
    assert got[2].endswith("no reading)") and got[3].endswith("no reading)"), got
    assert "INCONCLUSIVE" not in got[0] + got[1], got
    # The cells without a reading do not say the time is unchanged, and what
    # they show is not called a bound.  (At 1 thread: plan does not change,
    # TBLIS changes; at 4: no reading.)
    assert text.count("NO READING of this cell") == 2 and text.count("ALIGNMENT DOES NOT CHANGE THE TIME") == 1 \
        and text.count("ALIGNMENT CHANGES THE TIME") == 1, text[-1500:]
    assert text.count("not a bound (fewer than 6 processes)") == 2 and text.count("the bound measured here") == 1


def test_operands_not_the_gate_s_or_a_moved_block_are_not_valid():
    with tempfile.TemporaryDirectory() as where:
        tmp = pathlib.Path(where)
        files = processes(tmp, "digest")
        (tmp / "gate-1-r1.csv").write_text("call,dtype,real_sha256\n%s,c64,%s\n" % (CALL, "ab" * 32))
        status, text, _ = run("alignment", "--gate-glob", str(tmp / "gate-*-r*.csv"), *files.values())
        assert status == 0
        assert "16 valid, 0 excluded" in text and "the same as the recorded gate's" in text
        (tmp / "gate-1-r1.csv").write_text("call,dtype,real_sha256\n%s,c64,%s\n" % (CALL, "cd" * 32))
        status, text, _ = run("alignment", "--gate-glob", str(tmp / "gate-*-r*.csv"), *files.values())
        # Nothing valid is reported, and is not an error of the reading.
        assert status == 0
        assert "0 valid, 16 excluded" in text and "nothing valid" in text, text[:300]
        assert text.count("operands sha256 abababababababab, the recorded gate's cdcdcdcdcdcdcdcd") == 16
        files = processes(tmp, "moved")
        record(files[(0, 1)], 1, 0, BASE, arena_moved=True)
        status, text, err = run("alignment", *files.values())
        assert status == 0 and err == "" and "15 valid, 1 excluded" in text
        # (The fixture moves the block without the addresses written in it, so
        # the first gate to fail is the write's: it is not the view's.)
        assert "EXCLUDED %s at 1 thread(s), process 0: " % CALL in text and "wrote at" in text, text[:600]
        files = processes(tmp, "other")
        record(files[(0, 1)], 1, 0, BASE, digest="ef" * 32)
        status, text, err = run("alignment", *files.values())
        assert status == 0 and err == ""
        assert "15 valid, 1 excluded" in text and "the other processes'" in text, text[:600]


def shift_block(rows, rounds, by=0x1000):
    """Move a record's block (and with it every address written in it)."""
    for row in rows:
        if row["round"] in rounds:
            row["arena_at"] = hex(int(row["arena_at"], 16) + by)
            row["output_at"] = hex(int(row["output_at"], 16) + by)


def test_the_block_is_one_and_at_a_page_boundary():
    # The write is where the offset says in both cases; the block is not one
    # at a page boundary throughout the process.
    with tempfile.TemporaryDirectory() as where:
        files = processes(Path(where), "block")
        rewrite(Path(files[(0, 1)]), lambda rows: shift_block(rows, ("1",)))
        status, text, err = run("alignment", *files.values())
        assert status == 0 and err == "" and "15 valid, 1 excluded" in text
        assert "EXCLUDED %s at 1 thread(s), process 0: " % CALL in text, text[:600]
        assert "the output's block at ['0x7f0000000000', '0x7f0000001000']" in text, text[:600]
        record(files[(0, 1)], 1, 0, BASE, seed=1)
        # One block throughout the process, 256 bytes past a page boundary: the
        # residues the offsets say still hold, the page boundary does not.
        rewrite(Path(files[(0, 1)]), lambda rows: shift_block(rows, ("settle", "0", "1"), by=0x100))
        status, text, err = run("alignment", *files.values())
        assert status == 0 and err == "" and "15 valid, 1 excluded" in text
        assert "the output's block at ['0x7f0000000100']" in text, text[:600]
        # The operands at two pairs of addresses in one process.
        files = processes(Path(where), "pair")
        rewrite(Path(files[(0, 1)]), lambda rows: rows[16].update(buffer_b="0x7f1000002000"))
        status, text, err = run("alignment", *files.values())
        assert status == 0 and err == "" and "15 valid, 1 excluded" in text and "operands at [" in text, text[:600]


def test_modes_held_buffers():
    # Milestone 2 (C): held buffers that move the plan engine by 4%.
    with tempfile.TemporaryDirectory() as where:
        tmp = pathlib.Path(where)
        files = []
        for p in range(2):
            for t in (1, 4):
                for held, factor in ((0, {}), (15, {("plan", t, o): 1.04 for o in m.OFFSETS})):
                    path = tmp / ("mode-%d-%d-%d.csv" % (p, t, held))
                    record(path, t, p, BASE, factor=factor, held=held)
                    files.append(str(path))
        out = tmp / "modes-cells.csv"
        status, text, err = run("modes", "--out", str(out), *files)
        assert "wrote %s" % out not in text   # `modes` says nothing of its file
        with out.open(newline="") as handle:
            written = list(csv.reader(handle))
    assert status == 0 and err == ""
    held_lines = [l for l in text.splitlines() if "15 held" in l]
    assert len(held_lines) == 4, held_lines
    assert [verdict(l) for l in held_lines] == ["YES", "no", "YES", "no"], held_lines
    assert all("4.000%" in l for l in held_lines[::2]), held_lines
    assert all("0 of 2 processes on the same side" in l for l in held_lines[1::2]), held_lines
    assert "the operands of %s: one digest over every mode" % CALL in text, text[-600:]
    # A row a mode of a cell: 2 thread counts x 2 engines x the 2 modes held.
    assert written[0] == ["call", "threads", "engine", "mode", "held", "median_s", "null", "ratio", "differs",
                          "processes_same_side", "processes"], written[0]
    assert len(written) == 1 + 2 * 2 * 2, written
    assert [(row[1], row[2], row[3], row[4]) for row in written[1:]] == [
        (t, e, "arena", h) for t in ("1", "4") for e in ("plan", "tblis") for h in ("0", "15")]
    # arena/0 is the reference of its cell; the held buffers move the plan engine only.
    assert [row[8] for row in written[1:]] == ["-", "YES", "-", "no", "-", "YES", "-", "no"], written[1:]
    # The processes on the side of the cell's median: none where there is no
    # effect (the reference itself, whose ratio is 0), every one where it is YES.
    sides = [(row[9], row[10]) for row in written[1:]]
    assert sides == [("0", "2"), ("2", "2"), ("0", "2"), ("0", "2")] * 2, written[1:]
    assert all(row[6] == "" or float(row[6]) < 0.01 for row in written[1:])   # the null, under the floor


def test_modes_fresh_against_the_block():
    with tempfile.TemporaryDirectory() as where:
        tmp = pathlib.Path(where)
        files = []
        for p in range(2):
            for mode, factor in (("arena", {}), ("fresh", {("plan", 1, 0): 0.96})):
                path = tmp / ("fresh-%d-%s.csv" % (p, mode))
                record(path, 1, p, BASE, factor=factor, mode=mode)
                files.append(str(path))
        status, text, err = run("modes", *files)
        assert status == 0 and err == ""
        fresh = [l for l in text.splitlines() if "fresh/0 held" in l]
        assert len(fresh) == 2 and [verdict(l) for l in fresh] == ["YES", "no"], fresh
        ratio = float(fresh[0].split()[-2].rstrip("%"))
        assert -4.5 < ratio < -3.5, fresh[0]
        # The operands' digest against the recorded gate's.
        (tmp / "gate-1-r1.csv").write_text("call,dtype,real_sha256\n%s,c64,%s\n" % (CALL, "cd" * 32))
        status, text, err = run("modes", "--gate-glob", str(tmp / "gate-1-r1.csv"), *files)
    # Every process excluded, each line saying why; still not an error.
    assert status == 0 and err == ""
    assert "0 valid process(es), 4 excluded" in text, text[:400]
    assert text.count("operands sha256 abababababababab, the recorded gate's cdcdcdcdcdcdcdcd") == 4, text[-700:]


def test_a_mode_without_the_reference_has_nothing_to_compare_with():
    with tempfile.TemporaryDirectory() as where:
        tmp = pathlib.Path(where)
        files = []
        for p in range(2):
            path = tmp / ("held-%d.csv" % p)
            record(path, 1, p, BASE, held=15)
            files.append(str(path))
        status, text, err = run("modes", *files)
    assert status == 0 and err == ""
    assert "no valid arena/0 process: nothing to compare with" in text


def rewrite(path, change):
    """Read a record the generator wrote, change one row, write it back."""
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    change(rows)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def test_missing_data_excludes_the_process():
    # A row that counts with fewer than five samples, or a non-positive one.
    # (Row 16 of a record is the first that counts: round 0, plan, offset arm;
    # the sixteen before it are the settle round's, which is not read.)
    with tempfile.TemporaryDirectory() as where:
        tmp = Path(where)
        files = processes(tmp, "short")
        rewrite(Path(files[(2, 4)]), lambda rows: rows[16].update(samples="1e-3 1e-3 1e-3"))
        status, text, err = run("alignment", *files.values())
        assert status == 0 and err == ""
        assert "15 valid, 1 excluded" in text
        assert "EXCLUDED %s at 4 thread(s), process 2: " % CALL in text, text[:600]
        assert " %s plan round 0 has 3 sample(s)" % CALL in text, text[:600]
        assert all("INCONCLUSIVE" not in g for g in cells(text))   # seven remain, which is enough
        files = processes(tmp, "zero")
        rewrite(Path(files[(3, 1)]), lambda rows: rows[16].update(samples="0 1e-3 1e-3 1e-3 1e-3"))
        status, text, err = run("alignment", *files.values())
        assert status == 0 and err == "" and "15 valid, 1 excluded" in text
        # The message names the count; a non-positive sample is refused by the same gate.
        assert "EXCLUDED %s at 1 thread(s), process 3: " % CALL in text, text[:600]
        assert " %s plan round 0 has 5 sample(s)" % CALL in text, text[:600]
        # A measurement of a round that is not there: not every (engine,
        # offset, arm) measured once a round.
        files = processes(tmp, "absent")
        rewrite(Path(files[(0, 1)]), lambda rows: rows.pop(40))
        status, text, err = run("alignment", *files.values())
        assert status == 0 and err == "" and "15 valid, 1 excluded" in text
        assert "measured 1 time(s), 2 round(s)" in text, text[:700]


def test_malformed_records_are_refused():
    with tempfile.TemporaryDirectory() as where:
        tmp = Path(where)
        good = processes(tmp, "good")
        # Not a seed-align CSV.
        other = tmp / "other.csv"
        other.write_text("call,engine,real_s\n%s,plan,1e-3\n" % CALL)
        status, text, err = run("alignment", str(other))
        assert (status, text) == (1, "") and err.strip() == "zqcbench_align_summary: %s: not a seed-align CSV" % other
        status, _, err = run("modes", str(other))
        assert status == 1 and "not a seed-align CSV" in err
        # No record at all.
        status, _, err = run("alignment", str(tmp / "absent.csv"))
        assert status == 1 and err.startswith("zqcbench_align_summary: ") and "No such file" in err
        # A record that is whole but empty: read, and nothing is valid.
        empty = tmp / "empty.csv"
        empty.write_text(",".join(COLUMNS) + "\n")
        status, text, err = run("alignment", str(empty))
        assert (status, err) == (0, "") and "0 process(es) read, 0 valid, 0 excluded" in text
        assert "nothing valid" in text
        # A row without the column the reader needs.
        broken = tmp / "broken.csv"
        broken.write_text(Path(good[(0, 1)]).read_text().replace("held_buffers,", "", 1))
        status, _, err = run("alignment", str(broken), *good.values())
        assert status == 1 and err.strip() == "zqcbench_align_summary: no column 'held_buffers'"
        # An offset that is not a number.
        files = processes(tmp, "number")
        rewrite(Path(files[(0, 1)]), lambda rows: rows[9].update(offset_bytes="sixteen"))
        status, _, err = run("alignment", *files.values())
        assert status == 1 and "invalid literal for int()" in err and "sixteen" in err
        # A comparison that is not a number: the process, not the run, is
        # excluded.  (Row 9 is a settle row of the second engine: the
        # agreement is read of every row, the settle round's too.)
        files = processes(tmp, "agreement")
        rewrite(Path(files[(0, 1)]), lambda rows: rows[9].update(agreement="close"))
        status, text, err = run("alignment", *files.values())
        assert status == 0 and err == ""
        assert "15 valid, 1 excluded" in text and "agreement is 'close', not a number" in text, text[:600]
        # An output that is not where its offset says: the process is excluded.
        files = processes(tmp, "elsewhere")
        rewrite(Path(files[(1, 1)]), lambda rows: rows[16].update(output_at="0x7f0000010000"))
        status, text, err = run("alignment", *files.values())
        assert status == 0 and err == "" and "15 valid, 1 excluded" in text
        assert "wrote at 0x7f0000010000, the block and the offset say" in text, text[:600]


def test_usage():
    for argv in ((), ("alignment",), ("modes",), ("alignment", "--gate-glob"), ("nothing", "a.csv")):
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
    with tempfile.TemporaryDirectory() as where:
        files = processes(Path(where), "cli", factor=EDGE)
        command = [sys.executable, "-B", "benchmarks/scripts/zqcbench_align_summary.py", "alignment", *files.values()]
        run_ = subprocess.run(command, capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[2]))
    assert run_.returncode == 0 and run_.stderr == "", run_.stderr
    assert cells(run_.stdout) == [
        "%s plan 1 thread(s): alignment does not change the time" % CALL,
        "%s tblis 1 thread(s): alignment CHANGES the time" % CALL,
        "%s plan 4 thread(s): alignment does not change the time" % CALL,
        "%s tblis 4 thread(s): alignment does not change the time" % CALL,
    ]


def test_the_small_helpers():
    assert m.aligned_to(0) == "64" and m.aligned_to(64) == "64" and m.aligned_to(4096) == "64"
    assert m.aligned_to(32) == "32"
    assert all(m.aligned_to(o) == "16" for o in (16, 48, 80, 4112)) and m.aligned_to(8) == "other"
    assert (m.sign(0.3), m.sign(0.0), m.sign(-0.3)) == (1, 0, -1)
    assert m.median([3.0, 1.0]) == 2.0 and m.OFFSETS == [0, 16, 32, 48, 64, 80, 4096, 4112]
    assert m.FLOOR == 0.01 and m.LEAST_PROCESSES == 6 and m.SAMPLES == 5 and m.TOLERANCE == 1e-10


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in tests:
        f()
    print(f"test_zqcbench_align_summary: {len(tests)} tests passed")
