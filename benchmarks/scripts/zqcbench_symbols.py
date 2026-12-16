#!/usr/bin/env python3
"""Where the code of builds lies: the symbols of binaries in address order,
compared two by two.  A description for the record, not a proof: that the
code of two builds does not lie at the same addresses says nothing by itself
about why their times differ (PROTOCOL.md, beside the scripts in
`zqcbench-seed-alignment/`, sections 4 and 8).

  zqcbench_symbols.py --out OUT.txt [--nm-dir DIR] [--grep REGEX ...] NAME:BIN [NAME:BIN ...]

`nm -C -n -S --defined-only` of each binary (demangled, with sizes), written
to DIR/nm-NAME.txt.gz when DIR is given and the file is not there.  What is
written:

1. Of each binary: its sha256, its bytes, how many symbols lie in its code
   (types t and T), the first and the last of their addresses.
2. Of each pair of binaries (a, b), in the order given: the symbols of the
   code both have by name; how many lie at the same address; how far the
   others moved (b - a), as the commonest distances; and, of all the common
   symbols, how many moved by a distance that is a multiple of 64 bytes and
   how many by one of each other class modulo 64 -- a function that moved by
   16, 32 or 48 modulo 64 starts at another place in a cache line.  A name
   that more than one symbol carries in either binary is not compared: there
   is no saying which of one build's is which of the other's.
3. By family (the first four `::`-separated parts of a symbol's name, its
   hash suffix dropped): how many symbols each pair has in common and, of
   those, how many moved to another class modulo 64.
4. For every `--grep REGEX`: the symbols whose name matches, with their size,
   their address in each binary, and how far and to what class modulo 64 they
   moved from the first binary.

Exit status: 0 written, whatever it says; 1 a binary is not there, `nm` fails
or a listing cannot be read; 2 usage.  `nm` of binutils must be on PATH unless
every listing is already in `--nm-dir`.  Standard library only.
"""
import argparse
import collections
import gzip
import hashlib
import itertools
import os
import re
import subprocess
import sys

HASH = re.compile(r"::h[0-9a-f]{16}$")
CODE = {"t", "T"}


class Failure(Exception):
    """A build cannot be read; the message is the whole output."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse(text):
    """{demangled name: [(address, size), ...]} of an `nm` listing: the
    symbols of the code (types t and T).  A name that more than one symbol
    carries (a generic body that the build put into two objects, say) is
    kept with all of them, and is not compared two by two: there is no
    saying which of one build's is which of the other's."""
    found = collections.defaultdict(list)
    for line in text.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4 or parts[2] not in CODE:
            continue
        try:
            address, size = int(parts[0], 16), int(parts[1], 16)
        except ValueError:
            continue
        found[parts[3]].append((address, size))
    return dict(found)


def symbols(name, binary, nm_dir):
    """{demangled name: [(address, size), ...]} of the binary's code symbols."""
    if nm_dir:
        os.makedirs(nm_dir, exist_ok=True)
        path = os.path.join(nm_dir, "nm-%s.txt.gz" % name)
        if not os.path.exists(path):
            text = subprocess.run(["nm", "-C", "-n", "-S", "--defined-only", binary],
                                  capture_output=True, text=True, check=True).stdout
            with gzip.open(path, "wt") as handle:
                handle.write(text)
        with gzip.open(path, "rt") as handle:
            text = handle.read()
    else:
        text = subprocess.run(["nm", "-C", "-n", "-S", "--defined-only", binary],
                              capture_output=True, text=True, check=True).stdout
    return parse(text)


def family(name):
    parts = HASH.sub("", name).split("::")
    return "::".join(parts[:4])


def classes(delta):
    """The distance's class modulo 64, as a word."""
    low = delta % 64
    if low == 0:
        return "0"
    return str(low) if low in (8, 16, 24, 32, 40, 48, 56) else "other"


def describe(args) -> None:
    """The comparison of the builds given, written to `--out` and to stdout."""
    given = []
    for item in args.binaries:
        name, _, binary = item.partition(":")
        if not binary or not os.path.exists(binary):
            raise Failure("%s: no binary" % item)
        given.append((name, binary))
    # What is compared two by two: the names of one symbol each.
    every = collections.OrderedDict((name, symbols(name, binary, args.nm_dir)) for name, binary in given)
    several = {name: sorted(n for n, at in table.items() if len(at) > 1) for name, table in every.items()}
    tables = collections.OrderedDict((name, {n: at[0] for n, at in table.items() if len(at) == 1}) for name, table in every.items())
    out = []
    # An nm that does not demangle Rust's v0 names leaves them mangled
    # (`_R...`): two builds are still compared name by name, but no family is
    # read off such a name, and a pattern is to be written for the mangled
    # form.
    names = [n for table in every.values() for n in table]
    mangled = names and sum(n.startswith("_R") for n in names) > len(names) // 2

    def say(line=""):
        out.append(line)

    say("where the code of %d build(s) lies (nm -C -n -S --defined-only; the symbols of the code, types t and T)" % len(given))
    if mangled:
        say("the names are mangled here: this nm does not demangle Rust's v0 names.  Two builds are compared name by name all the same; no family is read off a mangled name, and a name asked for below is to be asked for as it is mangled")
    say()
    say("1. each binary")
    for (name, binary) in given:
        table = every[name]
        at = sorted(address for places in table.values() for address, _ in places)
        say("   %-8s %s  %d bytes  %d code symbol(s) in %d name(s), from %#x to %#x  (%d bytes of code as the sizes say)"
            % (name, sha256(binary)[:16], os.path.getsize(binary), sum(len(v) for v in table.values()), len(table), at[0], at[-1],
               sum(size for places in table.values() for _, size in places)))
        if several[name]:
            say("            %d name(s) carried by more than one symbol: not compared two by two (the first: %s)"
                % (len(several[name]), "; ".join(n[:60] for n in several[name][:2])))
    for (a, _), (b, _) in itertools.combinations(given, 2):
        ta, tb = tables[a], tables[b]
        common = sorted(set(ta) & set(tb))
        same = [n for n in common if ta[n][0] == tb[n][0]]
        moved = [tb[n][0] - ta[n][0] for n in common if ta[n][0] != tb[n][0]]
        deltas = collections.Counter(moved)
        by_class = collections.Counter(classes(d) for d in moved)
        say()
        say("2. %s against %s: %d code symbol(s) of one name each in %s and %d in %s; %d in common by name; %d of those at the same address, %d at another"
            % (b, a, len(ta), a, len(tb), b, len(common), len(same), len(moved)))
        say("   the commonest distances of the %d that moved (b - a, in bytes): %s"
            % (len(moved), ", ".join("%+d x%d" % (d, n) for d, n in deltas.most_common(10))))
        say("   of those, by class of the distance modulo 64: " + ", ".join(
            "%s: %d" % (c, by_class[c]) for c in ("0", "16", "32", "48", "8", "24", "40", "56", "other") if by_class[c]))
        only_a = sorted(set(ta) - set(tb))
        only_b = sorted(set(tb) - set(ta))
        if only_a or only_b:
            say("   not in both: %d only in %s, %d only in %s" % (len(only_a), a, len(only_b), b))
            for n in only_a[:12]:
                say("      only %s: %s" % (a, n[:150]))
            for n in only_b[:12]:
                say("      only %s: %s" % (b, n[:150]))
        # By family.
        fam = collections.defaultdict(lambda: [0, 0, collections.Counter()])
        for n in common:
            f = fam[family(n)][2]
            fam[family(n)][0] += 1
            if ta[n][0] != tb[n][0]:
                fam[family(n)][1] += 1
                f[classes(tb[n][0] - ta[n][0])] += 1
        if mangled:
            say("   by family: not read, the names are mangled")
            continue
        say("   by family (the first four parts of a symbol's name): in common; of those, moved to another class modulo 64")
        order = sorted(fam.items(), key=lambda item: (-item[1][1], -item[1][0], item[0]))
        for name_, (count, changed, counter) in order[:40]:
            say("      %-70s %6d  %6d   %s" % (name_[:70], count, changed, " ".join(
                "%s:%d" % (c, counter[c]) for c in ("16", "32", "48", "8", "24", "40", "56", "other") if counter[c])))
        rest = order[40:]
        if rest:
            say("      ... %d family(ies) more, %d symbol(s) in common, %d moved to another class modulo 64"
                % (len(rest), sum(v[0] for _, v in rest), sum(v[1] for _, v in rest)))
        if rest or order:
            changed_all = sum(v[1] for _, v in order) + sum(v[1] for _, v in rest)
            say("   families with every common symbol still in its class modulo 64 (the distance a multiple of 64): %d of %d"
                % (sum(1 for _, v in order + rest if v[1] == 0), len(order) + len(rest)))
    for pattern in args.grep:
        rx = re.compile(pattern)
        first = given[0][0]
        names = sorted(n for n in every[first] if rx.search(n))
        say()
        say("4. the symbols of %s matching /%s/: %d name(s) (size and address in each build; for the others the distance from %s and its class modulo 64)"
            % (first, pattern, len(names), first))
        for n in names:
            places = {name: every[name].get(n, []) for name, _ in given}
            width = max(len(places[first]), 1)
            for i in range(width):
                cells = []
                a0 = places[first][i][0] if i < len(places[first]) else None
                for name, _ in given:
                    at_list = places[name]
                    if a0 is None or i >= len(at_list):
                        cells.append("%s:-" % name)
                    else:
                        at, size = at_list[i]
                        d = at - a0
                        cells.append("%s:%#x(%d)" % (name, at, size) if d == 0 else "%s:%#x(%d) %+d mod64=%s" % (name, at, size, d, classes(d)))
                say("   %-110s %s" % (n[:110] if i == 0 else "", "  ".join(cells)))
    text = "\n".join(out) + "\n"
    with open(args.out, "w") as handle:
        handle.write(text)
    sys.stdout.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, help="written here, outside the checkout")
    parser.add_argument("--nm-dir", help="the `nm` listings are kept here as nm-NAME.txt.gz")
    parser.add_argument("--grep", action="append", default=[])
    parser.add_argument("binaries", nargs="+", metavar="NAME:BIN")
    args = parser.parse_args(argv)
    try:
        describe(args)
    except Failure as failure:
        print("zqcbench_symbols: %s" % failure, file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as error:
        print("zqcbench_symbols: %s: exit %d" % (error.cmd[0], error.returncode), file=sys.stderr)
        return 1
    except (OSError, EOFError, ValueError) as error:
        print("zqcbench_symbols: %s" % error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
