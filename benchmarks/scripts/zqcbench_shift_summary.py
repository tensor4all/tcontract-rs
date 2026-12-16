#!/usr/bin/env python3
"""The predeclared reading of the gate's records made by more than one binary.

PROTOCOL.md (beside the scripts, in `zqcbench-seed-alignment/`), sections
4(A) and 4(G), written before any record was made.  The rules are there; this
applies them and changes nothing by what it finds.  The protocol and the
records it was declared for are described in that directory's README.

  zqcbench_shift_summary.py [--out CSV] [--first CALL:ENGINE,...] CSV...

A CSV is one process of `seed-gate`, named GROUP-THREADS-RUN-BINARY.csv
(`shift-1-k2-new.csv`: the group `shift`, 1 thread, the second cycle, the
binary `new`; `pad-4-p1-pad16.csv`: the group `pad`, 4 threads, the first
process, the build `pad16`).  A binary's processes of a group at a thread
count are pooled.

Per cell (call, engine) and thread count, for two binaries `a` and `b`: each
process's `real_s`; the median of a binary's processes and their least and
greatest; the shift `median(a) / median(b) - 1`.  The ranges lie *beyond* one
another when every process of one is beyond every process of the other.  For
`new` against `old` the shift is *reproduced* when they do and |shift| > 1%;
*not reproduced* when they overlap and |shift| <= 1%; otherwise
inconclusive.  Any other pair (a pad against `exp`, `exp` against `new`)
*differs* under the same two conditions and *does not differ* under their
negations.  Fewer than four processes on a side: the shift is printed and
nothing is read off it.  `real_again_over_real` is each process's own null.

What is checked, per group (PROTOCOL.md, section 4(E)): no output the engines
did not agree on; the operands of a call one digest over every process of
every binary; one pair of operand addresses for a call within a process; the
commit each binary's CSV says it is.  An alias row reads one buffer twice:
its CSV leaves buffer_b empty, and it has no distance B - A to compare.  The
binary called `old` allocated its output afresh for each measurement: where
it wrote is reported, not required to be one address.  For any other binary
the output of a cell must have been written at one address in every
measurement of the process, as the CSV's output_policy says (the first
gate's binary has no such column: nothing is required of where it wrote).
(Every process allocates the call's buffer for itself: an address is compared
within its process, never with another process's.)

Exit status: 0 the records were read, whatever they say (a group that is NOT
AS THE PROTOCOL NEEDS, or an output that moved, is said in the text and is not
an error of the reading); 1 a record is not named as the records are, is not a
seed-gate CSV, cannot be read or is malformed; 2 usage.  Standard library only.
"""
import argparse
import collections
import csv
import os
import re
import statistics
import sys

ARMS = ("real", "seeded", "real_again", "real_third")
FLOOR = 0.01
LEAST = 4
NAME = re.compile(r"^(?P<group>.+)-(?P<threads>\d+)-(?:[kp]\d+|r\d+)-(?P<binary>.+)$")


def median(values):
    return statistics.median(values)


def pct(x):
    return "%+.3f%%" % (100.0 * x)


class Problem(Exception):
    """A record is not as the protocol needs it to be read."""


class Failure(Exception):
    """A record cannot be read as the gate writes it; the message is the whole output."""


def read(paths):
    """Every row of the CSVs, each with the name it was read under."""
    rows = []
    for path in paths:
        stem = os.path.basename(path)
        stem = stem[:-4] if stem.endswith(".csv") else stem
        found = NAME.match(stem)
        if not found:
            raise Failure("%s: not named GROUP-THREADS-RUN-BINARY.csv" % path)
        with open(path, newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "real_s" not in reader.fieldnames:
                raise Failure("%s: not a seed-gate CSV" % path)
            for row in reader:
                row.update(found.groupdict())
                row["_file"] = str(path)
                rows.append(row)
    return rows


def check(rows):
    """Section 4(E), on what a group's records say; what is found of the
    operands, for the summary to say.  Raises Problem on a failure."""
    files = collections.defaultdict(list)
    for row in rows:
        if row["mismatch"] != "no":
            raise Problem("%s: %s %s round %s: the engines did not agree (%s)"
                          % (row["_file"], row["call"], row["engine"], row["round"], row["mismatch"]))
        files[row["_file"]].append(row)
    # Within a process: one pair of operand addresses for a call.
    for file, part in sorted(files.items()):
        for call in {r["call"] for r in part}:
            pair = {(r["buffer_a"], r["buffer_b"]) for r in part if r["call"] == call}
            if len(pair) != 1:
                raise Problem("%s: %s: the operands at %d pair(s) of addresses" % (file, call, len(pair)))
    # Over every process of every binary: one digest of a call's operands.
    digests = collections.defaultdict(set)
    commits = collections.defaultdict(set)
    for row in rows:
        digests[row["call"]].add(row["real_sha256"])
        commits[row["binary"]].add(row["tcontract_rs_commit"])
    for call, said in sorted(digests.items()):
        if len(said) != 1:
            raise Problem("%s: the operands have %d digest(s) over the processes and the binaries"
                          % (call, len(said)))
    for binary, said in sorted(commits.items()):
        if len(said) != 1:
            raise Problem("binary %s: its CSVs say %d commit(s): %s" % (binary, len(said), sorted(said)))
    # How far apart the two operands of a call are, in bytes: what is the
    # same in every process and every binary when the addresses are not (the
    # pages are the kernel's to place).  An alias row reads one buffer twice:
    # the gate writes its address in buffer_a and leaves buffer_b empty, and
    # there is no distance to compare.
    apart = collections.defaultdict(set)
    alias = set()
    for file, part in sorted(files.items()):
        for call in {r["call"] for r in part}:
            row = next(r for r in part if r["call"] == call)
            if not row["buffer_a"]:
                raise Problem("%s: %s: no operand address recorded" % (file, call))
            if row["buffer_b"]:
                apart[call].add(int(row["buffer_b"], 16) - int(row["buffer_a"], 16))
            else:
                alias.add(call)
    return digests, commits, apart, alias


def placement(rows):
    """Where the output of each cell was written, per binary: within each
    process one address?; the policies; and what is wrong if anything.  Every
    process allocates the call's buffer for itself, so an address is compared
    with the others of its process, never with another process's."""
    seen = collections.defaultdict(set)
    policies = collections.defaultdict(set)
    unsaid = 0
    for row in rows:
        if row["round"] == "all":
            continue
        # The first gate's binary has no output_policy column: none is said.
        policies[row["binary"]].add(row.get("output_policy", "") or "(no output_policy column)")
        for arm in ARMS:
            at = row.get("output_" + arm, "")
            if not at:
                unsaid += 1
            seen[(row["binary"], row["threads"], row["call"], row["engine"], row["_file"])].add(at)
    wrong = []
    for (binary, threads, call, engine, file), at in sorted(seen.items()):
        # `old` allocated afresh for each measurement: where is reported only.
        if binary == "old" or (len(at) == 1 and "" not in at):
            continue
        wrong.append("%s %s at %s thread(s) from %s (%s): %d address(es), %s"
                     % (call, engine, threads, binary, os.path.basename(file), len(at),
                        "one measurement with none recorded" if "" in at else "none missing"))
    return seen, policies, unsaid, wrong


def verdict(a, b):
    """The shift of `a` against `b`, whether their ranges lie beyond one
    another, and whether the shift is beyond the floor."""
    shift = median(a) / median(b) - 1.0
    beyond = min(a) > max(b) or max(a) < min(b)
    return shift, beyond, abs(shift) > FLOOR


def words(pair, beyond, big, count, enough):
    if not enough:
        return "not read (%d and %d process(es))" % count
    if beyond and big:
        return "reproduced" if pair == ("new", "old") else "differs"
    if not beyond and not big:
        return "not reproduced" if pair == ("new", "old") else "does not differ"
    return "inconclusive"


def report(args):
    """The reading of every group.  What a group's record says is printed:
    `NOT AS THE PROTOCOL NEEDS` and `THE OUTPUT MOVED` are findings, not
    errors of the reading."""
    rows = read(args.csv)
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    table = []
    for group, part in sorted(groups.items()):
        print("=" * 110)
        print("the group %s: %d file(s)" % (group, len({r["_file"] for r in part})))
        try:
            digests, commits, apart, alias = check(part)
        except Problem as problem:
            print("NOT AS THE PROTOCOL NEEDS: %s" % problem)
            table.append(dict(group=group, problem=str(problem)))
            continue
        binaries = sorted(commits)
        threads_all = sorted({int(r["threads"]) for r in part})
        for binary in binaries:
            print("binary %-8s %s; %s" % (binary, next(iter(commits[binary])), "; ".join(
                "%d process(es) at %s thread(s)" % (len({r["_file"] for r in part if r["binary"] == binary and int(r["threads"]) == threads}), threads)
                for threads in threads_all)))
        print("operands: %d call(s), one digest of each over every process of every binary" % len(digests))
        same = [call for call, said in sorted(apart.items()) if len(said) == 1]
        print("operand addresses: B - A is the same in every process of every binary for %d of %d call(s) with two buffers%s; %d alias call(s) read one buffer twice, no distance"
              % (len(same), len(apart), "" if len(same) == len(apart)
                 else "; NOT for " + ", ".join("%s (%s)" % (call, sorted(said)) for call, said in sorted(apart.items()) if len(said) != 1),
                 len(alias)))
        seen, policies, unsaid, wrong = placement(part)
        print("output policy: %s; %d measurement(s) with no address recorded" % (
            ", ".join("%s %s" % (b, sorted(p)) for b, p in sorted(policies.items())), unsaid))
        for binary in binaries:
            mine = [(key, at) for key, at in sorted(seen.items()) if key[0] == binary]
            within = sorted({len(at - {""}) for _, at in mine})
            if binary == "old":
                # Over the processes of a cell: how many addresses in all.
                over = sorted({len({a for key, at in mine if key[1:4] == cell for a in at if a})
                               for cell in {key[1:4] for key, _ in mine}})
                print("   %-8s the output of a cell: allocated afresh a measurement -- at %s address(es) within a process, at %s over its processes (reported, not required)"
                      % (binary, within, over))
            else:
                print("   %-8s the output of a cell was written at %s address(es) in every process%s"
                      % (binary, within, "" if within == [1] else "  -- NOT ONE, see below"))
        for line in wrong:
            print("   THE OUTPUT MOVED: " + line)

        cells = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(dict)))
        for row in part:
            if row["round"] == "all":
                one = cells[(int(row["threads"]), row["call"], row["engine"])][row["binary"]][row["_file"]]
                one["real_s"] = float(row["real_s"])
                one["null"] = abs(float(row["real_again_over_real"]) - 1.0)
        pairs = [(a, b) for i, a in enumerate(binaries) for b in binaries[i + 1:]]

        def read_cell(key):
            one = cells.get(key)
            if not one:
                return None
            out = collections.OrderedDict(group=group, threads=key[0], call=key[1], engine=key[2])
            out["said"] = []
            for a, b in pairs:
                va = [v["real_s"] for v in one.get(a, {}).values()]
                vb = [v["real_s"] for v in one.get(b, {}).values()]
                if not va or not vb:
                    continue
                shift, beyond, big = verdict(va, vb)
                nulls = [v["null"] for v in one.get(a, {}).values()] + [v["null"] for v in one.get(b, {}).values()]
                name = "%s/%s" % (a, b)
                out[name] = shift
                out[name + " read"] = words((a, b), beyond, big, (len(va), len(vb)),
                                            len(va) >= LEAST and len(vb) >= LEAST)
                out["null"] = max(nulls + [out.get("null", 0.0)])
                out["said"].append(
                    "   %-44s %d thr  %s %9.1f us (%.1f .. %.1f, n=%d)   %s %9.1f us (%.1f .. %.1f, n=%d)   %s  %s   null at most %.3f%%"
                    % ("%s %s" % (key[1].split("/")[-1], key[2]), key[0],
                       a, 1e6 * median(va), 1e6 * min(va), 1e6 * max(va), len(va),
                       b, 1e6 * median(vb), 1e6 * min(vb), 1e6 * max(vb), len(vb),
                       pct(shift), out[name + " read"], 100.0 * out["null"]))
            return out

        first = [tuple(item.split(":", 1)) for item in args.first.split(",")]
        print("-- the cells read first")
        for call, engine in first:
            for threads in threads_all:
                out = read_cell((threads, call, engine))
                if out:
                    print("\n".join(out["said"]))
                    table.append(dict(out))
        print("-- every cell, the shift of one binary against another (the median over the processes; the cells above included)")
        for threads in threads_all:
            print("   %d thread(s): %s" % (threads, "   ".join("%s against %s" % pair for pair in pairs)))
            for key in sorted(cells):
                if key[0] != threads:
                    continue
                out = read_cell(key)
                table.append(dict(out))
                print("   %-34s %-5s" % (key[1].split("/")[-1], key[2]) + "".join(
                    "   %s %s" % (pct(out["%s/%s" % pair]), out["%s/%s read" % pair]) for pair in pairs if ("%s/%s" % pair) in out))
    if args.out:
        columns = ["group", "threads", "call", "engine"]
        for row in table:
            columns += [k for k in row if k not in columns and k != "said"]
        with open(args.out, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in table:
                writer.writerow(row)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", help="a CSV of every cell read, written outside the checkout")
    parser.add_argument("--first", default="pbc_r_ri_gdf_hf_corpus/energy.coulomb@:plan,"
                        "cd_ri_ao2mo_corpus/df.mo_vo_right@k0-1:plan",
                        help="cells read first, as CALL:ENGINE,... (the default: the two the protocol asks about)")
    parser.add_argument("csv", nargs="+")
    args = parser.parse_args(argv)
    try:
        report(args)
    except Failure as failure:
        print("zqcbench_shift_summary: %s" % failure, file=sys.stderr)
        return 1
    except KeyError as missing:
        print("zqcbench_shift_summary: no column %s" % missing, file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print("zqcbench_shift_summary: %s" % error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
