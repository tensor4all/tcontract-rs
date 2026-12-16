#!/usr/bin/env python3
"""Tests for zqcbench_gate_summary.py, on runs written for the purpose."""
from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "zqcbench_gate_summary", Path(__file__).with_name("zqcbench_gate_summary.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

CALL = "corpus/case"


def row(round_: str, samples: dict[str, str], **cells) -> dict:
    """A per-round row of the gate's CSV with empty cells everywhere else."""
    out = {column: "" for column in m.NEEDED}
    out.update(
        call=CALL, engine="plan", dtype="c64", round=round_, threads="1",
        statistic="Median", rounds="2", reps="2", prime_ms="0",
        order="recorded,seeded,recorded_again,recorded_third", base_seed="0x5eed",
        mismatch="no", real_sha256="a", seeded_sha256="b", buffer_bytes="4096",
        b_conjugate="none", buffer_a="0x1000", buffer_b="0x2000",
    )
    for arm in m.ARMS:
        out[f"output_{arm}"] = "0x7000"
    out.update({f"samples_{arm}": value for arm, value in samples.items()})
    out.update(cells)
    return out


# A run whose seeded operands take 1.25 times the recorded ones.
SLOW = {
    "real": "2.0 2.0 2.0 2.0",
    "seeded": "2.5 2.5 2.5 2.5",
    "real_again": "2.0 2.0 2.0 2.0",
    "real_third": "2.0 2.0 2.0 2.0",
}
# One where they take the same time.
SAME = {
    "real": "2.0 2.0 2.0 2.0",
    "seeded": "2.0 2.0 2.0 2.0",
    "real_again": "2.0 2.0 2.0 2.0",
    "real_third": "2.0 2.0 2.0 2.0",
}


def write(path: Path, rounds: list[dict], whole: dict | None = None) -> Path:
    rows = rounds + ([dict(whole or rounds[0], round="all", samples_real="")] if rounds else [])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def run_of(path: Path, samples: dict[str, str], **cells) -> Path:
    return write(path, [row("0", samples, **cells), row("1", samples, **cells)])


def placed(round_: str, samples: dict[str, str], **cells) -> dict:
    """A per-round row of a run that says how it placed its output."""
    out = row(round_, samples, output_policy="one_buffer", output_elements="6")
    # Every measurement of the call wrote into the call's one buffer.
    for arm in m.ARMS:
        out[f"output_{arm}"] = "0x7f00_1000"
    out.update(cells)
    return out


def one_buffer(path: Path, samples: dict[str, str], **cells) -> Path:
    return write(path, [placed("0", samples, **cells), placed("1", samples, **cells)])


def at(path: Path, address: str, samples: dict[str, str] | None = None, **cells) -> Path:
    """A one-buffer run whose whole output sits at one address."""
    outs = {f"output_{arm}": address for arm in m.ARMS}
    outs.update(cells)
    return one_buffer(path, samples or SLOW, **outs)


class Rule(unittest.TestCase):
    def test_the_rule_is_the_gate_s(self):
        self.assertFalse(m.departs(1.0, 1.0))
        self.assertFalse(m.departs(1.049, 1.0))
        self.assertTrue(m.departs(1.051, 1.0))
        # A null more than half as large as the ratio covers it.
        self.assertFalse(m.departs(1.10, 1.055))
        self.assertTrue(m.departs(1.10, 1.045))
        self.assertFalse(m.departs(0.90, 0.945))
        self.assertFalse(m.departs(1.10, 0.945))

    def test_the_statistics_are_the_gate_s(self):
        self.assertEqual(m.statistic("Median", [3.0, 1.0, 2.0, 5.0, 9.0, 7.0]), 4.0)
        self.assertEqual(m.statistic("Median", [1.0, 2.0, 3.0]), 2.0)
        self.assertEqual(m.statistic("Best", [3.0, 1.0, 2.0]), 1.0)
        with self.assertRaises(m.Failure):
            m.statistic("Mean", [1.0])
        self.assertEqual(m.spread([1.0, 9.0], 4.0), 2.0)
        self.assertEqual(m.spread([], 4.0), 0.0)
        self.assertEqual(m.spread([0.0], 0.0), 0.0)


class Runs(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_a_run_pools_the_samples_of_its_rounds(self):
        # Round by round the medians are 2.0 and 2.0; pooled over the six
        # samples of a measurement they are what the gate reports.
        first = {arm: "2.0 2.0" for arm in m.ARMS}
        second = {"real": "1.0 9.0", "seeded": "3.0 3.0", "real_again": "2.0 2.0", "real_third": "2.0 2.0"}
        path = write(self.dir / "a.csv", [row("0", first), row("1", second)])
        run = m.read_run(path)
        [call] = run["calls"].values()
        self.assertEqual(call.samples["real"], [2.0, 2.0, 1.0, 9.0])
        times = call.times("Median")
        self.assertEqual(times["real"], 2.0)
        self.assertEqual(times["seeded"], 2.5)
        self.assertEqual(call.times("Best")["real"], 1.0)

    def test_runs_are_read_together_and_no_run_is_hidden(self):
        a = run_of(self.dir / "a.csv", SLOW)
        b = run_of(self.dir / "b.csv", SAME)
        runs = [m.read_run(a), m.read_run(b)]
        m.check_together(runs)
        [summary] = m.summarize(runs)
        # 1.25 departs in the first run, 1.0 does not in the second.
        self.assertEqual((summary["departs"], summary["departs_per_run"]), (1, "10"))
        self.assertEqual(summary["seeded_over_real_least"], 1.0)
        self.assertEqual(summary["seeded_over_real_greatest"], 1.25)
        self.assertEqual(summary["real_run_spread"], 0.0)
        # (2.5 - 2.0) / 2.25, the median of the two runs' times.
        self.assertAlmostEqual(summary["seeded_run_spread"], 0.5 / 2.25)
        self.assertEqual(summary["output_buffers"], 1)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = m.main([str(a), str(b), "--out", str(self.dir / "summary.csv")])
        self.assertEqual(status, 0)
        self.assertIn("0 of 1 cell(s) depart in every run, 1 in some, 0 in none", out.getvalue())
        self.assertIn("DEPARTS corpus/case plan in 1 of 2 run(s) (10)", out.getvalue())
        self.assertIn("-" , out.getvalue())
        with (self.dir / "summary.csv").open(newline="") as handle:
            written = list(csv.DictReader(handle))
        self.assertEqual(len(written), 1)
        self.assertEqual(written[0]["departs"], "1")

    def test_the_engines_agreement_and_a_moved_output_are_kept(self):
        cells = {
            "agreement_seeded": "3e-13", "agreement_real_again": "2e-14",
            "allowance_real_third": "1e-3", "output_real_third": "0x9000",
            "buffer_numa": "N0=8 N1=0",
        }
        a = run_of(self.dir / "a.csv", SLOW, **cells)
        b = run_of(self.dir / "b.csv", SLOW, **dict(cells, buffer_numa="N0=0 N1=8"))
        runs = [m.read_run(a), m.read_run(b)]
        [summary] = m.summarize(runs)
        self.assertEqual(summary["agreement"], 3e-13)
        self.assertTrue(summary["compared"] and summary["bounded"])
        self.assertFalse(summary["mismatch"])
        self.assertEqual(summary["output_buffers"], 2)
        self.assertEqual(summary["buffer_numa"], "N0=0 N1=8|N0=8 N1=0")
        # Such a run is from before the output was the call's: it is read as
        # it is, said to be so, and not refused.
        self.assertEqual(summary["output_policy"], "allocator")
        self.assertNotIn("output_elements", summary)
        said = "\n".join(m.verdicts([summary], runs))
        self.assertIn("the output policy is allocator (a run from before the output was the call's)", said)
        self.assertIn("it moved in: corpus/case", said)

    def test_a_run_that_declares_one_buffer_is_held_to_it(self):
        a = one_buffer(self.dir / "a.csv", SLOW)
        b = one_buffer(self.dir / "b.csv", SAME)
        runs = [m.read_run(a), m.read_run(b)]
        m.check_together(runs)
        [summary] = m.summarize(runs)
        self.assertEqual(summary["output_policy"], "one_buffer")
        self.assertEqual(summary["output_elements"], 6)
        self.assertEqual(summary["output_buffers"], 1)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = m.main([str(a), str(b), "--out", str(self.dir / "summary.csv")])
        self.assertEqual(status, 0)
        self.assertIn(
            "the output policy is one_buffer: every engine wrote every measurement's output of "
            "every cell into the call's one buffer, at one address in every run",
            out.getvalue(),
        )
        with (self.dir / "summary.csv").open(newline="") as handle:
            written = list(csv.DictReader(handle))
        self.assertEqual(written[0]["output_policy"], "one_buffer")

    def test_one_buffer_whose_rows_show_another_address_is_refused(self):
        # The output of job 14477915, 4 threads, process 3: the recorded
        # measurements at one address, the seeded one at another.
        a = one_buffer(self.dir / "a.csv", SLOW)
        b = one_buffer(
            self.dir / "b.csv", SLOW, output_seeded="0x7f3c_3338", output_real_third="0x7f3c_3338"
        )
        runs = [m.read_run(a), m.read_run(b)]
        m.check_together(runs)
        [summary] = m.summarize(runs)
        self.assertEqual(summary["output_buffers"], 2)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            status = m.main([str(a), str(b)])
        self.assertEqual(status, 1)
        self.assertIn("the runs declare one_buffer and their rows do not carry it", out.getvalue())
        self.assertIn("corpus/case plan (2 address(es), 0 not recorded)", out.getvalue())
        self.assertNotIn("no call departs", out.getvalue())
        # An address not recorded at all is not one address either.
        c = one_buffer(self.dir / "c.csv", SLOW, output_real_third="")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            status = m.main([str(a), str(c)])
        self.assertEqual(status, 1)
        self.assertIn("corpus/case plan (1 address(es), 2 not recorded)", out.getvalue())

    def test_runs_that_did_not_place_the_output_the_same_way_are_refused(self):
        allocated = run_of(self.dir / "allocated.csv", SLOW)
        buffer = one_buffer(self.dir / "buffer.csv", SLOW)
        with self.assertRaises(m.Failure) as refused:
            m.check_together([m.read_run(allocated), m.read_run(buffer)])
        self.assertIn("did not place the output the same way", str(refused.exception))
        # The output of a call is one size, in every run.
        other = one_buffer(self.dir / "other.csv", SLOW, output_elements="7")
        with self.assertRaises(m.Failure) as refused:
            m.check_together([m.read_run(buffer), m.read_run(other)])
        self.assertIn("is not the call of", str(refused.exception))
        # Nor rows of one run among themselves.
        mixed = write(self.dir / "mixed.csv", [placed("0", SLOW), placed("1", SLOW, output_policy="page")])
        with self.assertRaises(m.Failure) as refused:
            m.read_run(mixed)
        self.assertIn("do not all declare the output policy one_buffer", str(refused.exception))
        # A policy this script does not know is not read as anything.
        unknown = write(self.dir / "unknown.csv", [placed("0", SLOW, output_policy="page"), placed("1", SLOW, output_policy="page")])
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            status = m.main([str(unknown), str(unknown)])
        self.assertEqual(status, 1)
        self.assertIn("an output policy this script does not know, 'page'", out.getvalue())

    def test_runs_that_did_not_measure_the_same_thing_are_refused(self):
        a = run_of(self.dir / "a.csv", SLOW)
        for name, other in (
            ("statistic", run_of(self.dir / "b.csv", SLOW, statistic="Best")),
            ("seeded_sha256", run_of(self.dir / "c.csv", SLOW, seeded_sha256="another")),
            ("call", write(self.dir / "d.csv", [dict(row("0", SLOW), call="another/call")])),
        ):
            runs = [m.read_run(a), m.read_run(other)]
            with self.assertRaises(m.Failure, msg=name):
                m.check_together(runs)
        # Nor rows of one run among themselves.
        mixed = write(self.dir / "e.csv", [row("0", SLOW), row("1", SLOW, reps="9")])
        with self.assertRaises(m.Failure):
            m.read_run(mixed)

    def test_what_is_not_the_gate_s_is_refused(self):
        with self.assertRaises(OSError):
            m.read_run(self.dir / "absent.csv")
        out = io.StringIO()
        with contextlib.redirect_stderr(out):
            self.assertEqual(m.main([str(self.dir / "absent.csv"), str(self.dir / "b.csv")]), 1)
        self.assertIn("No such file", out.getvalue())
        old = self.dir / "old.csv"
        old.write_text("call,engine,real_s,seeded_s\n")
        with self.assertRaises(m.Failure) as refused:
            m.read_run(old)
        self.assertIn("no column dtype", str(refused.exception))
        whole = write(self.dir / "whole.csv", [row("all", SLOW)])
        with self.assertRaises(m.Failure) as refused:
            m.read_run(whole)
        self.assertIn("no row of a round", str(refused.exception))

    def test_one_run_is_not_enough(self):
        a = run_of(self.dir / "a.csv", SLOW)
        out = io.StringIO()
        with contextlib.redirect_stderr(out):
            self.assertEqual(m.main([str(a)]), 1)
        self.assertIn("at least two runs", out.getvalue())


NEW_COLUMNS = (
    "output_alignment", "output_alignment_runs",
    "output_mod16", "output_mod32", "output_mod64", "output_page",
)


class Alignment(unittest.TestCase):
    """The output's alignment, read from the record: reported, never decided on."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_an_address_is_parsed_and_classed(self):
        self.assertEqual(m.parse_address("0x7000"), 0x7000)
        self.assertEqual(m.parse_address("7000"), 0x7000)
        self.assertEqual(m.parse_address("0X7F00_1000"), 0x7F001000)
        self.assertEqual(m.parse_address(" 0x7f00fff0 "), 0x7F00FFF0)
        # An empty cell, a half one, and something that is not an address
        # are unknown, never zero or a default.
        self.assertIsNone(m.parse_address(""))
        self.assertIsNone(m.parse_address("0x"))
        self.assertIsNone(m.parse_address("not an address"))
        self.assertEqual(m.alignment_class(0x7000), "aligned_64")
        self.assertEqual(m.alignment_class(0x7020), "aligned_32_not_64")
        self.assertEqual(m.alignment_class(0x7010), "aligned_16_only")
        self.assertEqual(m.alignment_class(0x7018), "unaligned")
        # The first byte of a page is aligned to everything on it.
        self.assertEqual(m.alignment_class(0x7F00_F000), "aligned_64")
        self.assertEqual(m.alignment_class(0x7F00_FFF0), "aligned_16_only")

    def test_a_cell_at_one_address_is_classed_with_its_residues(self):
        a = at(self.dir / "a.csv", "0x7f00_1000")
        b = at(self.dir / "b.csv", "0x7f00_1000")
        [summary] = m.summarize([m.read_run(a), m.read_run(b)])
        self.assertEqual(summary["output_alignment"], "aligned_64")
        self.assertEqual(summary["output_alignment_runs"], "aligned_64|aligned_64")
        self.assertEqual((summary["output_mod16"], summary["output_mod32"],
                          summary["output_mod64"], summary["output_page"]), (0, 0, 0, 0))
        # The same record with the buffer 16 bytes on (the experiment's
        # offset 4112): the class and the page move with the address.
        c = at(self.dir / "c.csv", "0x7f00_1010")
        d = at(self.dir / "d.csv", "0x7f00_1010")
        [summary] = m.summarize([m.read_run(c), m.read_run(d)])
        self.assertEqual(summary["output_alignment"], "aligned_16_only")
        self.assertEqual(summary["output_alignment_runs"], "aligned_16_only|aligned_16_only")
        self.assertEqual((summary["output_mod16"], summary["output_mod32"],
                          summary["output_mod64"], summary["output_page"]), (0, 16, 16, 16))
        # And 32 bytes on, at a page boundary of its own in the fixture.
        e = at(self.dir / "e.csv", "0x7f00_f020")
        f = at(self.dir / "f.csv", "0x7f00_f020")
        [summary] = m.summarize([m.read_run(e), m.read_run(f)])
        self.assertEqual(summary["output_alignment"], "aligned_32_not_64")
        self.assertEqual((summary["output_mod16"], summary["output_mod32"],
                          summary["output_mod64"], summary["output_page"]), (0, 0, 32, 32))

    def test_each_class_is_reported_across_runs_that_differ_in_address(self):
        # Processes are given different addresses of one class; the class is
        # the cell's, the residues of no one address are not.
        for want, first, second in (
            ("aligned_64", "0x7000", "0x7100"),
            ("aligned_32_not_64", "0x7020", "0x7120"),
            ("aligned_16_only", "0x7010", "0x7110"),
        ):
            runs = [m.read_run(at(self.dir / f"{first}.csv", first)),
                    m.read_run(at(self.dir / f"{second}.csv", second))]
            [summary] = m.summarize(runs)
            self.assertEqual(summary["output_alignment"], want, msg=want)
            self.assertEqual(summary["output_alignment_runs"], f"{want}|{want}")
            self.assertEqual(summary["output_mod16"], "")
            self.assertEqual(summary["output_page"], "")

    def test_an_allocator_cell_at_several_addresses_is_mixed(self):
        # The first gate's pattern, job 14477915, 4 threads, process 3: the
        # recorded arms at one address, the seeded and the third at another.
        # Never the first address's class as if it were all arms'.
        a = run_of(self.dir / "a.csv", SLOW)
        b = run_of(
            self.dir / "b.csv", SLOW,
            output_real="0x7f3c_0dfb0", output_real_again="0x7f3c_0dfb0",
            output_seeded="0x7f3c_33380", output_real_third="0x7f3c_33380",
        )
        runs = [m.read_run(a), m.read_run(b)]
        [summary] = m.summarize(runs)
        self.assertEqual(summary["output_alignment"], "mixed")
        self.assertNotEqual(summary["output_alignment"], m.alignment_class(0x7f3c0dfb0))
        self.assertIn(
            "mixed(real=aligned_16_only,seeded=aligned_64,"
            "real_again=aligned_16_only,real_third=aligned_64)",
            summary["output_alignment_runs"],
        )
        self.assertEqual(summary["output_mod16"], "")
        # Several addresses a round, as the one-element output had: where an
        # arm held one class between rounds the breakdown names it, and
        # where every arm spanned classes itself the run says plain mixed.
        addresses = ("0x7000", "0x7020", "0x7010", "0x7018")
        spans = write(self.dir / "spans.csv", [
            row("0", SLOW, output_real="0x7000", output_seeded="0x7020",
                output_real_again="0x7000", output_real_third="0x7018"),
            row("1", SLOW, output_real="0x7000", output_seeded="0x7010",
                output_real_again="0x7000", output_real_third="0x7000"),
        ])
        [summary] = m.summarize([m.read_run(a), m.read_run(spans)])
        self.assertEqual(summary["output_alignment"], "mixed")
        self.assertIn(
            "mixed(real=aligned_64,seeded=mixed,real_again=aligned_64,real_third=mixed)",
            summary["output_alignment_runs"],
        )
        every = write(self.dir / "every.csv", [
            row(str(n), SLOW, **{f"output_{arm}": addresses[(n + i) % 4]
                                 for i, arm in enumerate(m.ARMS)})
            for n in range(2)
        ])
        [summary] = m.summarize([m.read_run(a), m.read_run(every)])
        self.assertEqual(summary["output_alignment"], "mixed")
        self.assertEqual(summary["output_alignment_runs"], "aligned_64|mixed")

    def test_missing_addresses_are_unknown_not_a_default(self):
        empty = run_of(self.dir / "empty.csv", SLOW, **{f"output_{arm}": "" for arm in m.ARMS})
        full = run_of(self.dir / "full.csv", SLOW)
        [summary] = m.summarize([m.read_run(empty), m.read_run(full)])
        self.assertEqual(summary["output_alignment"], "unknown")
        self.assertEqual(summary["output_alignment_runs"], "unknown|aligned_64")
        self.assertEqual(summary["output_mod16"], "")
        # A cell partly recorded is not a classified cell: what the runs did
        # record stays in the runs column, `+N` counting what did not.
        partial = write(self.dir / "partial.csv", [
            row("0", SLOW, output_seeded="", output_real_third=""), row("1", SLOW),
        ])
        [summary] = m.summarize([m.read_run(full), m.read_run(partial)])
        self.assertEqual(summary["output_alignment"], "unknown")
        self.assertEqual(summary["output_alignment_runs"], "aligned_64|aligned_64+2")
        # An address that cannot be read is not an address; both rounds of
        # the run said it, and neither is counted as known.
        bad = run_of(self.dir / "bad.csv", SLOW, output_real="said, not an address")
        [summary] = m.summarize([m.read_run(bad), m.read_run(full)])
        self.assertEqual(summary["output_alignment"], "unknown")
        self.assertEqual(summary["output_alignment_runs"], "aligned_64+2|aligned_64")

    def test_a_one_buffer_record_at_two_addresses_is_refused_and_read_mixed(self):
        # A record that declares one_buffer and shows two addresses is
        # refused, as before; the alignment columns read the same rows as
        # mixed, and no class claims the cell.
        a = at(self.dir / "a.csv", "0x7f00_1000")
        b = at(self.dir / "b.csv", "0x7f00_1000",
               output_seeded="0x7f3c_33390", output_real_third="0x7f3c_33390")
        runs = [m.read_run(a), m.read_run(b)]
        m.check_together(runs)
        [summary] = m.summarize(runs)
        self.assertEqual(summary["output_buffers"], 2)
        self.assertEqual(summary["output_alignment"], "mixed")
        self.assertIn("seeded=aligned_16_only", summary["output_alignment_runs"])
        self.assertEqual(summary["output_mod16"], "")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            status = m.main([str(a), str(b)])
        self.assertEqual(status, 1)
        self.assertIn("the runs declare one_buffer and their rows do not carry it", out.getvalue())

    def test_old_records_still_parse_and_summarize_with_the_new_columns(self):
        a = run_of(self.dir / "a.csv", SLOW)
        b = run_of(self.dir / "b.csv", SAME)
        runs = [m.read_run(a), m.read_run(b)]
        m.check_together(runs)
        [summary] = m.summarize(runs)
        # Every field the summariser reported before, exactly as before.
        self.assertEqual(summary["departs"], 1)
        self.assertEqual(summary["departs_per_run"], "10")
        self.assertEqual(summary["seeded_over_real_least"], 1.0)
        self.assertEqual(summary["seeded_over_real_greatest"], 1.25)
        self.assertEqual(summary["seeded_over_real"], 1.125)
        self.assertEqual(summary["real_run_spread"], 0.0)
        self.assertAlmostEqual(summary["seeded_run_spread"], 0.5 / 2.25)
        self.assertEqual(summary["output_buffers"], 1)
        self.assertEqual(summary["output_policy"], "allocator")
        self.assertNotIn("output_elements", summary)
        # The new fields are additive and last.
        self.assertEqual(list(summary)[-len(NEW_COLUMNS):], list(NEW_COLUMNS))
        self.assertEqual(summary["output_alignment"], "aligned_64")  # 0x7000 in both runs
        self.assertEqual(summary["output_alignment_runs"], "aligned_64|aligned_64")
        self.assertEqual(summary["output_mod16"], 0)
        # And the decisions are the same lines as before.
        self.assertEqual(
            m.verdicts([summary], runs)[0],
            "   0 of 1 cell(s) depart in every run, 1 in some, 0 in none; "
            "0 with an output that did not agree",
        )

    def test_the_report_says_the_alignment_is_not_a_condition(self):
        a = at(self.dir / "a.csv", "0x7f00_1000")
        b = at(self.dir / "b.csv", "0x7f00_1020")  # the second process at another class
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = m.main([str(a), str(b), "--out", str(self.dir / "summary.csv")])
        self.assertEqual(status, 0)
        said = out.getvalue()
        self.assertIn("the output's alignment", said)
        self.assertIn("never a condition of the gate", said)
        # The cell itself is mixed, and each run's class is named beside it.
        self.assertIn("mixed 1, unknown 0 cell(s) of 1", said)
        self.assertIn("corpus/case plan: aligned_64|aligned_32_not_64", said)
        # One buffer at one address a run: the cell's class is the class.
        c = at(self.dir / "c.csv", "0x7f00_1000")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = m.main([str(a), str(c)])
        self.assertEqual(status, 0)
        self.assertIn("aligned_64 1, aligned_32_not_64 0", out.getvalue())
        self.assertNotIn("the runs' classes of those that do not share one", out.getvalue())


if __name__ == "__main__":
    unittest.main()
