#!/usr/bin/env python3
"""The instructions of every function of builds, compared two by two.

PROTOCOL.md (beside the scripts, in `zqcbench-seed-alignment/`), section 4
and section 9, where counting is refused on the node: what can be said
without a counter is whether the code is the same.  A description for the
record, not a proof: that two builds hold the same instructions says nothing
by itself about why their times differ.

  zqcbench_disasm_compare.py --out OUT.txt [--grep REGEX ...] [--list N] [--without-module-number] NAME:BIN [NAME:BIN ...]

`objdump -d -C` of each binary, read once.  A function is what objdump lists
under one `<name>:` heading; of every instruction are taken its bytes and its
text with what must differ when code only moves taken out: the address, the
displacement of a rip-relative reference, the target of a jump or a call
beyond the function (its name is kept).  What is written:

1. Of each binary: how many functions objdump lists, how many instructions
   and bytes in them.
2. Of each pair of binaries (a, b), in the order given: the functions both
   list under a name that each carries once; of those, how many hold the
   same number of instructions, how many the same text instruction for
   instruction (a digest of the text; the instructions themselves are held
   only for the names asked for by `--grep`); how many lie at the same
   address; and the names of the rest (mangled where the objdump of the node
   does not demangle), the first `--list` of them per class.
3. For every `--grep REGEX`: the functions whose name matches, in every
   build: address, bytes, instructions, whether the text is the first
   build's, and the first instruction where it is not.

With `--without-module-number`, a function's own name and the name of a
jump's or a call's target lose `.llvm.<digits>` before anything is compared:
LLVM gives that number to a symbol of its own from what the module holds, so
two builds of one source whose modules differ hold the same function under
two names (PROTOCOL.md, section 9).  Names made one by it are of more than
one function, and are not compared.

A name that more than one function carries is not compared: there is no
saying which of one build's is which of the other's.

Exit status: 0 written, whatever it says; 1 a binary is not there, `objdump`
fails or the listing cannot be read; 2 usage.  `objdump` of binutils must be
on PATH.  Standard library only.  The text of a large binary is read once and
held as digests, except for the names `--grep` asks for.
"""
import argparse
import collections
import hashlib
import itertools
import os
import re
import subprocess
import sys

HEAD = re.compile(r"^([0-9a-f]+) <(.+)>:$")
INSN = re.compile(r"^\s*([0-9a-f]+):\t([0-9a-f ]+)\t(.*)$")
RIP = re.compile(r"0x[0-9a-f]+\(%rip\)")
TARGET = re.compile(r"^(\S+\s+)[0-9a-f]+\s+(<.*>)$")
COMMENT = re.compile(r"\s#")
# What fills the bytes between a function's last instruction and the next
# function's start (objdump lists them as instructions of the first).
PADDING = re.compile(r"^(int3|nop\w*|xchg\s+%ax,%ax|(cs\s+|data16\s+)*nop\w*)\b")
MODULE_NUMBER = re.compile(r"\.llvm\.\d+")


class Failure(Exception):
    """A build cannot be read; the message is the whole output."""


def normal(text):
    """An instruction's text without what changes when code only moves."""
    # objdump's comment begins at a ` #`; a name may hold a `#` of its own
    # (`{closure#0}`).
    text = COMMENT.split(text, 1)[0].rstrip()
    text = RIP.sub("RIP(%rip)", text)
    found = TARGET.match(text)
    if found:
        # A jump or a call to another place: its name is kept, its address
        # is not.  Within the function the offset from the name is kept.
        text = found.group(1) + found.group(2)
    return WITHOUT_MODULE_NUMBER(text)


WITHOUT_MODULE_NUMBER = lambda text: text  # noqa: E731  (compare() sets it for its comparison)


def padding(text):
    """Whether an instruction is fill: it executes in no path of the function."""
    return PADDING.match(normal(text)) is not None


def read(binary, keep):
    """{name: [address, bytes, instructions, digest, text]} of the functions
    objdump lists: the digest of the instructions' text as `normal` makes it,
    and the text itself only for a name that `keep` matches (millions of
    instructions are not held in memory for one comparison).  A name of more
    than one function is not compared: its value is None."""
    found = collections.OrderedDict()
    at = None
    proc = subprocess.Popen(["objdump", "-d", "-C", binary], stdout=subprocess.PIPE,
                            text=True, errors="replace", bufsize=1 << 20)
    for line in proc.stdout:
        head = HEAD.match(line)
        if head:
            name = WITHOUT_MODULE_NUMBER(head.group(2))
            if name in found:
                found[name] = None
            else:
                found[name] = [int(head.group(1), 16), 0, 0, hashlib.sha256(),
                               [] if keep(name) else None, []]
            at = found[name]
            continue
        if at is None:
            continue
        insn = INSN.match(line)
        if not insn:
            continue
        length = len(insn.group(2).split())
        text = normal(insn.group(3))
        if padding(text):
            # Kept apart until an instruction follows: fill between two
            # instructions of a function is part of its code; fill after its
            # last instruction is the next function's alignment, and is not.
            at[5].append((length, text))
            continue
        for fill_length, fill_text in at[5]:
            at[1] += fill_length
            at[2] += 1
            at[3].update((fill_text + "\n").encode())
            if at[4] is not None:
                at[4].append(fill_text)
        del at[5][:]
        at[1] += length
        at[2] += 1
        at[3].update((text + "\n").encode())
        if at[4] is not None:
            at[4].append(text)
    proc.wait()
    if proc.returncode != 0:
        raise Failure("objdump -d %s: exit %d" % (binary, proc.returncode))
    for f in found.values():
        if f is not None:
            f[3] = f[3].hexdigest()
            del f[5:]
    return found


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compare(args) -> None:
    """The comparison of the builds given, written to `--out` and to stdout."""
    global WITHOUT_MODULE_NUMBER
    # Set for this comparison only: an option given once does not stay.
    WITHOUT_MODULE_NUMBER = (lambda text: MODULE_NUMBER.sub("", text) if args.without_module_number
                             else text)  # noqa: E731
    given = []
    for item in args.binaries:
        name, _, binary = item.partition(":")
        if not binary or not os.path.exists(binary):
            raise Failure("%s: no binary" % item)
        given.append((name, binary))
    keeps = [re.compile(pattern) for pattern in args.grep]
    every = collections.OrderedDict((name, read(binary, lambda n: any(rx.search(n) for rx in keeps)))
                                    for name, binary in given)
    tables = collections.OrderedDict((name, {n: f for n, f in found.items() if f is not None})
                                     for name, found in every.items())
    out = []

    def say(line=""):
        out.append(line)

    say("the instructions of %d build(s), function by function (objdump -d -C)" % len(given))
    say()
    say("1. each binary")
    for name, binary in given:
        table = tables[name]
        count = sum(f[2] for f in table.values())
        size = sum(f[1] for f in table.values())
        say("   %-8s %s  %d bytes  %d function(s) of one name each (%d name(s) of more than one), %d instruction(s), %d bytes in them"
            % (name, sha256(binary)[:16], os.path.getsize(binary), len(table),
               sum(1 for f in every[name].values() if f is None), count, size))
    for (a, _), (b, _) in itertools.combinations(given, 2):
        ta, tb = tables[a], tables[b]
        common = sorted(set(ta) & set(tb))
        same_count = [n for n in common if ta[n][2] == tb[n][2]]
        same_text = [n for n in common if ta[n][3] == tb[n][3]]
        same_at = [n for n in common if ta[n][0] == tb[n][0]]
        say()
        say("2. %s against %s: %d function(s) of one name each in %s and %d in %s; %d in common by name"
            % (b, a, len(ta), a, len(tb), b, len(common)))
        say("   of those: %d with the same number of instructions, %d with another; %d with the same text instruction for instruction, %d with another; %d at the same address, %d at another"
            % (len(same_count), len(common) - len(same_count), len(same_text), len(common) - len(same_text),
               len(same_at), len(common) - len(same_at)))
        other_count = [n for n in common if ta[n][2] != tb[n][2]]
        say("   the functions with another number of instructions (%s against %s), the first %d of %d: instructions and bytes in %s, then in %s; their addresses"
            % (b, a, min(args.list, len(other_count)), len(other_count), a, b))
        for n in other_count[:args.list]:
            say("      %-84s %6d %6d  ->  %6d %6d   %#x -> %#x"
                % (n[:84], ta[n][2], ta[n][1], tb[n][2], tb[n][1], ta[n][0], tb[n][0]))
        other_text = [n for n in common if ta[n][2] == tb[n][2] and ta[n][3] != tb[n][3]]
        say("   the functions with the same number of instructions and another text, the first %d of %d (bytes in %s, in %s):"
            % (min(args.list, len(other_text)), len(other_text), a, b))
        for n in other_text[:args.list]:
            fa, fb = ta[n][4], tb[n][4]
            where = ""
            if fa is not None and fb is not None:
                first = next((i for i, (x, y) in enumerate(zip(fa, fb)) if x != y), None)
                where = "; first apart at instruction %s: %s  |  %s" % (
                    first, fa[first][:70] if first is not None else "-", fb[first][:70] if first is not None else "-")
            say("      %-84s %6d %6d%s" % (n[:84], ta[n][1], tb[n][1], where))
        only_a = sorted(set(ta) - set(tb))
        only_b = sorted(set(tb) - set(ta))
        if only_a or only_b:
            say("   not in both: %d only in %s, %d only in %s; the first of each:" % (len(only_a), a, len(only_b), b))
            for n in only_a[:args.list]:
                say("      only %s: %s (%d instruction(s), %d byte(s))" % (a, n[:130], ta[n][2], ta[n][1]))
            for n in only_b[:args.list]:
                say("      only %s: %s (%d instruction(s), %d byte(s))" % (b, n[:130], tb[n][2], tb[n][1]))
    first_name = given[0][0]
    for pattern in args.grep:
        rx = re.compile(pattern)
        names = sorted(n for n in tables[first_name] if rx.search(n))
        say()
        say("3. the functions of %s matching /%s/: %d (address, bytes, instructions; the text the first build's, and where it is not)"
            % (first_name, pattern, len(names)))
        for n in names:
            fa = tables[first_name][n]
            cells = []
            for name, _ in given:
                f = tables[name].get(n)
                if f is None:
                    cells.append("%s:-" % name)
                    continue
                cell = "%s:%#x(%dB,%di)" % (name, f[0], f[1], f[2])
                if f[3] != fa[3]:
                    first = None
                    if f[4] is not None and fa[4] is not None:
                        first = next((i for i, (x, y) in enumerate(zip(fa[4], f[4])) if x != y), None)
                    cell += " another text" + (" (first apart at instruction %s)" % first if first is not None else "")
                cells.append(cell)
            say("   %-84s %s" % (n[:84], "  ".join(cells)))
    text = "\n".join(out) + "\n"
    with open(args.out, "w") as handle:
        handle.write(text)
    sys.stdout.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, help="written here, outside the checkout")
    parser.add_argument("--grep", action="append", default=[])
    parser.add_argument("--list", type=int, default=40, help="how many names to list per class")
    parser.add_argument("--without-module-number", action="store_true",
                        help="names lose `.llvm.<digits>` before anything is compared")
    parser.add_argument("binaries", nargs="+", metavar="NAME:BIN")
    args = parser.parse_args(argv)
    try:
        compare(args)
    except Failure as failure:
        print("zqcbench_disasm_compare: %s" % failure, file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print("zqcbench_disasm_compare: %s" % error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
