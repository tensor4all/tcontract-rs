#!/usr/bin/env python3
"""The predeclared reading of `zqcbench seed-align` records.

PROTOCOL.md (beside the scripts, in `zqcbench-seed-alignment/`), sections 3
and 4(C), written before any record was made.  The rules are there; this
applies them and changes nothing by what it finds.  The protocol and the
records it was declared for are described in that directory's README.

  zqcbench_align_summary.py alignment [--gate-glob PATTERN] [--out CSV] CSV...
      Milestone 1: does the output's offset alone change a call's time?
  zqcbench_align_summary.py modes [--gate-glob PATTERN] [--out CSV] CSV...
      Milestone 2 (C): does `fresh` against `arena`, or a held buffer, differ?

A CSV is one process of the experiment (one call set, one thread count).
Samples of the offset arm and of the null arm are pooled over the processes
and rounds that count; the dropped round (`round` is `settle`) is not read.
A process that fails a validity gate is excluded and listed; with fewer than
six valid at a thread count the reading there is INCONCLUSIVE.

Exit status: 0 the records were read, whatever they say (an excluded process,
an inconclusive cell or no valid process is reported, not an error); 1 a
record is not a seed-align CSV, cannot be read or is malformed; 2 usage.
Standard library only.
"""
import argparse
import collections
import csv
import glob
import statistics
import sys

OFFSETS = [0, 16, 32, 48, 64, 80, 4096, 4112]
A64 = {0, 64, 4096}
A32 = {32}
A16 = {16, 48, 80, 4112}
FLOOR = 0.01
LEAST_PROCESSES = 6
SAMPLES = 5
TOLERANCE = 1e-10
PAGE = 4096
ARMS = ("offset", "null")


def median(values):
    return statistics.median(values)


def sign(x):
    return (x > 0) - (x < 0)


class Invalid(Exception):
    """A process fails a validity gate."""


class Failure(Exception):
    """A record cannot be read as the experiment writes it; the message is the whole output."""


def number(text, what):
    try:
        return float(text)
    except ValueError:
        raise Invalid("%s is %r, not a number" % (what, text))


def read(paths):
    """Every row of the CSVs, as dictionaries with the columns as read."""
    rows = []
    for path in paths:
        with open(path, newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "experiment" not in reader.fieldnames:
                raise Failure("%s: not a seed-align CSV" % path)
            for row in reader:
                row["_file"] = str(path)
                rows.append(row)
    return rows


def valid_process(rows, reference):
    """Whether the rows of one process of one call at one thread count are
    valid (PROTOCOL.md, section 3).  Raises Invalid with the first failure."""
    for row in rows:
        where = "%s process %s" % (row["_file"], row["process"])
        if row["mismatch"] != "no":
            raise Invalid("%s: %s %s mismatch %s" % (where, row["call"], row["engine"], row["mismatch"]))
        if row["agreement"]:
            relative = number(row["agreement"], "agreement")
            used = row["allowance_used"]
            within = relative <= TOLERANCE or (used != "" and number(used, "allowance_used") <= 1.0)
            if not within:
                raise Invalid("%s: %s %s agreement %s" % (where, row["call"], row["engine"], row["agreement"]))
        if row["output_mode"] != "arena":
            if row["offset_bytes"] != "" or row["arena_at"] != "":
                raise Invalid("%s: a fresh output with an offset or a block" % where)
        else:
            offset = int(row["offset_bytes"])
            at = int(row["output_at"], 16)
            base = int(row["arena_at"], 16)
            if at != base + offset:
                raise Invalid("%s: %s wrote at %#x, the block and the offset say %#x"
                              % (where, row["engine"], at, base + offset))
            if [int(row["output_mod16"]), int(row["output_mod32"]), int(row["output_mod64"])] != [offset % 16, offset % 32, offset % 64]:
                raise Invalid("%s: %s at %#x is not where the offset says" % (where, row["engine"], at))
        if row["round"] == "settle":
            continue
        samples = row["samples"].split()
        if len(samples) != SAMPLES or any(float(s) <= 0.0 for s in samples):
            raise Invalid("%s: %s %s round %s has %s sample(s)"
                          % (where, row["call"], row["engine"], row["round"], len(samples)))
    # Every measurement that counts is there, as many as the rounds say.
    counted = collections.Counter((r["engine"], r["offset_bytes"], r["arm"]) for r in rows if r["round"] != "settle")
    rounds = int(rows[0]["rounds"])
    for (engine, offset, arm), n in sorted(counted.items()):
        if n != rounds:
            raise Invalid("%s: %s offset %s arm %s measured %d time(s), %d round(s)"
                          % (rows[0]["_file"], engine, offset or "-", arm, n, rounds))
    # One block at a page boundary; one pair of operand addresses.
    if rows[0]["output_mode"] == "arena":
        bases = {r["arena_at"] for r in rows}
        if len(bases) != 1 or int(next(iter(bases)), 16) % PAGE != 0:
            raise Invalid("%s: the output's block at %s" % (rows[0]["_file"], sorted(bases)))
    pair = {(r["buffer_a"], r["buffer_b"]) for r in rows}
    if len(pair) != 1:
        raise Invalid("%s: operands at %s" % (rows[0]["_file"], sorted(pair)))
    digest = {r["real_sha256"] for r in rows}
    if len(digest) != 1:
        raise Invalid("%s: operands with %d digest(s)" % (rows[0]["_file"], len(digest)))
    wanted = reference.get((rows[0]["call"], rows[0]["dtype"]))
    if wanted is not None and wanted != next(iter(digest)):
        raise Invalid("%s: %s operands sha256 %s, the recorded gate's %s"
                      % (rows[0]["_file"], rows[0]["call"], next(iter(digest))[:16], wanted[:16]))


def gate_digests(pattern):
    """`real_sha256` per call and dtype, of the recorded gate's CSVs."""
    reference = {}
    for path in sorted(glob.glob(pattern)):
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                reference[(row["call"], row["dtype"])] = row["real_sha256"]
    return reference


def split_valid(rows, reference):
    """The valid processes by `(call, dtype, threads, process, mode, held)`,
    and the excluded ones with why.  A process is one CSV: at one thread
    count, in one output mode, with one number of held buffers."""
    by = collections.defaultdict(list)
    for row in rows:
        by[(row["call"], row["dtype"], int(row["threads"]), int(row["process"]),
            row["output_mode"], int(row["held_buffers"]))].append(row)
    valid, excluded = {}, []
    for key in sorted(by):
        try:
            valid_process(by[key], reference)
            valid[key] = by[key]
        except Invalid as why:
            excluded.append((key, str(why)))
    # The operands of a call are one set over every process: a process whose
    # digest is not the others' (or the recorded gate's) is not valid either.
    by_call = collections.defaultdict(list)
    for key in sorted(valid):
        by_call[key[0]].append((key, valid[key][0]["real_sha256"]))
    for call, found in sorted(by_call.items()):
        counted = collections.Counter(digest for _, digest in found)
        wanted = reference.get(next(k for k in valid if k[0] == call))
        if wanted is None:
            wanted = counted.most_common(1)[0][0] if len(counted) > 1 else None
        for key, digest in found:
            if (wanted is not None and digest != wanted) or counted[digest] * 2 <= len(found):
                del valid[key]
                others = sorted(d[:16] for d in counted if d != digest)
                excluded.append((key, "operands sha256 %s, the other processes' %s" % (digest[:16], " ".join(others) or "none")))
    return valid, excluded


def samples_of(rows, engine, offset, arm):
    """The samples that count: of `engine`, at `offset` (any, when `None`),
    of `arm`."""
    return [float(s) for r in rows
            if r["engine"] == engine and r["round"] != "settle" and r["arm"] == arm
            and (offset is None or int(r["offset_bytes"]) == offset)
            for s in r["samples"].split()]


def aligned_to(offset):
    return "64" if offset in A64 else "32" if offset in A32 else "16" if offset in A16 else "other"


def alignment(rows, reference, out):
    valid, excluded = split_valid(rows, reference)
    calls = sorted({(k[0], k[1]) for k in valid})
    threads = sorted({k[2] for k in valid})
    print("== the alignment experiment: %d process(es) read, %d valid, %d excluded" % (len(valid) + len(excluded), len(valid), len(excluded)))
    for key, why in excluded:
        print("   EXCLUDED %s at %d thread(s), process %d: %s" % (key[0], key[2], key[3], why))
    if not valid:
        print("   nothing valid")
        return
    digests = collections.defaultdict(set)
    for key, prows in valid.items():
        digests[key[0]].add(prows[0]["real_sha256"])
    for call in calls:
        name = call[0]
        want = reference.get(call)
        if want is None:
            same = "no recorded gate to compare with"
        elif want in digests[name]:
            same = "the same as the recorded gate's"
        else:
            same = "NOT the recorded gate's (%s)" % want[:16]
        print("   %s: operands sha256 %s, %s" % (name, " ".join(sorted(d[:16] for d in digests[name])), same))
    verdicts, table = [], []
    for call in calls:
        for t in threads:
            mine = {k: v for k, v in valid.items() if k[0] == call[0] and k[2] == t}
            if not mine:
                continue
            engines = sorted({r["engine"] for prows in mine.values() for r in prows})
            for engine in engines:
                all_rows = [r for prows in mine.values() for r in prows]
                offset_of = sorted({int(r["offset_bytes"]) for r in all_rows if r["engine"] == engine and r["offset_bytes"] != ""})
                if not offset_of:
                    continue
                enough = len(mine) >= LEAST_PROCESSES
                pooled = {o: {arm: samples_of(all_rows, engine, o, arm) for arm in ARMS} for o in offset_of}
                T = {o: median(pooled[o]["offset"]) for o in offset_of}
                N = {o: median(pooled[o]["null"]) for o in offset_of}
                E = {o: T[o] / T[offset_of[0]] - 1.0 for o in offset_of}
                nu = {o: N[o] / T[o] - 1.0 for o in offset_of}
                run_null = max(abs(v) for v in nu.values())
                per = {}
                for key, prows in sorted(mine.items()):
                    Tp = {o: median(samples_of(prows, engine, o, "offset")) for o in offset_of}
                    Np = {o: median(samples_of(prows, engine, o, "null")) for o in offset_of}
                    per[key[3]] = ({o: Tp[o] / Tp[offset_of[0]] - 1.0 for o in offset_of},
                                   {o: Np[o] / Tp[o] - 1.0 for o in offset_of})

                def differs(a, b):
                    """Whether offset `b` differs from `a` (the rule, declared)."""
                    ratio = T[b] / T[a] - 1.0
                    agree = sum(1 for p, (Ep, Np) in per.items()
                                if sign(Ep[b] - Ep[a]) == sign(ratio) and abs(Ep[b] - Ep[a]) > abs(Np[b]))
                    beyond = abs(ratio) > max(2.0 * run_null, FLOOR)
                    return ratio, agree, beyond and agree >= LEAST_PROCESSES

                first = offset_of[0]
                print("\n== %s %s at %d thread(s): %d valid process(es)%s; %d sample(s) an arm and an offset"
                      % (call[0], engine, t, len(mine), "" if enough else " (INCONCLUSIVE: fewer than %d)" % LEAST_PROCESSES,
                         len(pooled[first]["offset"])))
                print("   %-8s %-8s %12s %12s %10s %10s %-11s %s" % ("offset", "aligned", "T (offset)", "N (null)", "E", "null", "agreeing", "differs from %d" % first))
                row = {"call": call[0], "engine": engine, "threads": t, "processes": len(mine), "samples": len(pooled[first]["offset"])}
                changed = False
                for o in offset_of:
                    ratio, agree, ok = differs(first, o) if o != first else (0.0, len(per), False)
                    changed |= ok
                    print("   %-8d %-8s %12.6g %12.6g %+9.3f%% %+9.3f%% %4d of %-3d %s"
                          % (o, aligned_to(o), T[o], N[o], 100 * E[o], 100 * nu[o], agree, len(per),
                             "YES" if ok else ("-" if o == first else "no")))
                    row["T_%d" % o], row["N_%d" % o], row["E_%d" % o] = T[o], N[o], E[o]
                shown = []
                for process, (Ep, Np) in per.items():
                    shown.append("p%d: %s" % (process, " ".join(
                        "%+.2f%%/%.2f%%" % (100 * Ep[o], 100 * Np[o]) for o in offset_of)))
                print("   per process, E_p(o)/null_p(o): " + "; ".join(shown))
                print("   the run's null %.3f%%: an offset differs when |E| is beyond %.2f%% and %d processes agree"
                      % (100 * run_null, 100 * max(2.0 * run_null, FLOOR), LEAST_PROCESSES))
                apart = [o for o in offset_of if o != first and differs(first, o)[2]]
                if set(offset_of) != set(OFFSETS):
                    reading = "the offsets are not the declared list, so no category is read"
                elif not apart:
                    reading = "no offset differs from %d" % first
                else:
                    found = []
                    all16 = all(differs(first, o)[2] for o in A16)
                    d32 = differs(first, 32)[2]
                    any64 = any(differs(first, o)[2] for o in (64, 4096))

                    def pairs(listed):
                        return ["%d vs %d" % (a, b) for a, b in listed if differs(a, b)[2]]

                    within = pairs([(0, 64), (16, 48), (16, 80), (48, 80)])
                    page = pairs([(0, 4096), (16, 4112)])
                    if all16 and not d32 and not any64:
                        found.append("a 16/32 boundary (every 16-byte-only offset differs, the 32-byte one does not)")
                    if all16 and d32 and not any64:
                        found.append("a 32/64 boundary (32 and the 16-byte-only offsets differ, 64 and 4096 do not)")
                    if within:
                        found.append("continuous with the address mod 64 (%s differ within one class)" % ", ".join(within))
                    if page and not within:
                        found.append("depends on the page (%s differ)" % ", ".join(page))
                    reading = "; ".join(found) if found else "not one of the declared readings: the offsets that differ are %s" % ", ".join(map(str, apart))
                if enough:
                    print("   ALIGNMENT %s THE TIME of this cell: %s" % ("CHANGES" if changed else "DOES NOT CHANGE", reading))
                else:
                    # Fewer processes than the rule needs: whatever the table
                    # shows, it is no reading (a smoke's short record is one).
                    print("   NO READING of this cell (INCONCLUSIVE: fewer than %d valid processes); the table is a description"
                          % LEAST_PROCESSES)
                if set(offset_of) == set(OFFSETS):
                    # The effect first seen between processes, read here: the
                    # 16-byte-only offsets against the 32-byte one and against
                    # the 64-byte ones (a description; the rule is above).
                    print("   the 16-byte-only offsets against 32: %s; against the 64-byte ones: %s" % (
                        " ".join("%d: %+.2f%%" % (o, 100 * (T[o] / T[32] - 1.0)) for o in sorted(A16)),
                        " ".join("%d: %+.2f%%" % (o, 100 * (T[o] / T[0] - 1.0)) for o in sorted(A16))))
                if len(offset_of) > 1:
                    if enough and not changed:
                        print("   the bound measured here: |E| at most %.3f%% over the other offsets, the null %.3f%%"
                              % (100 * max(abs(E[o]) for o in offset_of), 100 * run_null))
                    elif not enough:
                        print("   not a bound (fewer than %d processes): |E| at most %.3f%% over the other offsets, the null %.3f%%"
                              % (LEAST_PROCESSES, 100 * max(abs(E[o]) for o in offset_of), 100 * run_null))
                verdicts.append((call[0], engine, t, "CHANGES" if changed else "does not change", enough))
                table.append(row)
    print("\n== the cells")
    for call, engine, t, verdict, enough in verdicts:
        if enough:
            print("   %-52s %-6s %d thread(s): alignment %s the time" % (call, engine, t, verdict))
        else:
            print("   %-52s %-6s %d thread(s): INCONCLUSIVE (fewer than %d valid processes: no reading)"
                  % (call, engine, t, LEAST_PROCESSES))
    if out:
        names = ["call", "engine", "threads", "processes", "samples"]
        names += ["%s_%d" % (k, o) for o in OFFSETS for k in ("T", "N", "E")]
        with open(out, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=names)
            writer.writeheader()
            for row in table:
                writer.writerow({k: ("%.9e" % v if isinstance(v, float) else v) for k, v in row.items()})
        print("wrote %s" % out)


def modes(rows, reference=None, out=None):
    """Milestone 2 (C): `fresh` against `arena`, and held buffers.

    Each mode is a process of its own (`seed-align --output M --held N`), so
    the operands' absolute addresses differ between modes as they do between
    any two processes; what is required is one pair within a process and,
    with `reference`, the recorded gate's digest of the operands.
    """
    valid, excluded = split_valid(rows, reference or {})
    table = []
    print("== the output path and the held buffers: %d valid process(es), %d excluded" % (len(valid), len(excluded)))
    for key, why in excluded:
        print("   EXCLUDED %s at %d thread(s), process %d: %s" % (key[0], key[2], key[3], why))
    seen = sorted({(k[0], k[2], v[0]["output_mode"], int(v[0]["held_buffers"])) for k, v in valid.items()})
    base_mode = ("arena", 0)
    for call, t in sorted({(c, tt) for c, tt, _, _ in seen}):
        for engine in sorted({r["engine"] for k, v in valid.items() if k[0] == call and k[2] == t for r in v}):
            print("\n== %s %s at %d thread(s)" % (call, engine, t))
            data = {}
            for mode in sorted({(m, h) for c, tt, m, h in seen if c == call and tt == t}):
                mine = {k: v for k, v in valid.items()
                        if k[0] == call and k[2] == t and (v[0]["output_mode"], int(v[0]["held_buffers"])) == mode}
                rows_of = [r for v in mine.values() for r in v]
                offset = samples_of(rows_of, engine, None, "offset")
                null = samples_of(rows_of, engine, None, "null")
                if not offset:
                    continue
                per = {k[3]: median(samples_of(v, engine, None, "offset")) for k, v in mine.items()}
                data[mode] = (median(offset), abs(median(null) / median(offset) - 1.0), per)
            base = data.get(base_mode)
            if base is None:
                print("   no valid arena/0 process: nothing to compare with")
                continue
            print("   %-14s %12s %10s %11s %s" % ("mode", "median", "null", "vs arena/0", "differs"))
            for mode, (med, nu, per) in sorted(data.items()):
                ratio = med / base[0] - 1.0
                floor = max(2.0 * max(nu, base[1]), FLOOR)
                same = sum(1 for p, mp in per.items()
                           if p in base[2] and sign(ratio) != 0 and sign(mp / base[2][p] - 1.0) == sign(ratio))
                ok = mode != base_mode and abs(ratio) > floor and same == len(per)
                if mode == base_mode:
                    reading = "-"
                elif ok:
                    reading = "YES"
                else:
                    reading = "no (%d of %d processes on the same side; the floor %.2f%%)" % (same, len(per), 100 * floor)
                print("   %-14s %12.6g %+9.3f%% %+10.3f%% %s"
                      % ("%s/%d held" % (mode[0], mode[1]), med, 100 * nu, 100 * ratio, reading))
                table.append((call, t, engine, mode[0], mode[1], med, nu, ratio,
                              "-" if mode == base_mode else ("YES" if ok else "no"), same, len(per)))
    # The operands: one digest of a call over every mode, and the recorded
    # gate's where it is given.
    digests = collections.defaultdict(set)
    for key, part in valid.items():
        digests[key[0]].add(part[0]["real_sha256"])
    for call, said in sorted(digests.items()):
        wanted = (reference or {}).get((call, valid[next(k for k in valid if k[0] == call)][0]["dtype"]))
        if len(said) != 1:
            print("\nTHE OPERANDS DIFFER between the modes: %s has %d digest(s)" % (call, len(said)))
        elif wanted is not None and wanted != next(iter(said)):
            print("\nTHE OPERANDS ARE NOT THE RECORDED GATE'S: %s is %s there" % (call, wanted[:16]))
        else:
            print("\nthe operands of %s: one digest over every mode%s" % (
                call, "" if wanted is None else ", the same as the recorded gate's"))
    if out:
        import csv
        with open(out, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["call", "threads", "engine", "mode", "held", "median_s", "null", "ratio", "differs",
                             "processes_same_side", "processes"])
            writer.writerows(table)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="what", required=True)
    a = sub.add_parser("alignment")
    a.add_argument("--gate-glob", help="the recorded gate's CSVs, for the operands' digests")
    a.add_argument("--out", help="write one row per cell here, outside the checkout")
    a.add_argument("csv", nargs="+")
    m = sub.add_parser("modes")
    m.add_argument("--gate-glob", help="the recorded gate's CSVs, for the operands' digests")
    m.add_argument("--out", help="write one row per cell and mode here, outside the checkout")
    m.add_argument("csv", nargs="+")
    args = parser.parse_args(argv)
    try:
        rows = read(args.csv)
        gate = gate_digests(args.gate_glob) if args.gate_glob else {}
        if args.what == "alignment":
            alignment(rows, gate, args.out)
        else:
            modes(rows, gate, args.out)
    except Failure as failure:
        print("zqcbench_align_summary: %s" % failure, file=sys.stderr)
        return 1
    except KeyError as missing:
        print("zqcbench_align_summary: no column %s" % missing, file=sys.stderr)
        return 1
    except (OSError, ValueError, IndexError) as error:
        print("zqcbench_align_summary: %s" % error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
