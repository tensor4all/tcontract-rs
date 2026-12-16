#!/usr/bin/env python3
"""Tests for zqcbench_symbols.py, on listings made to be read one way or
another.

The listings are what `nm -C -n -S --defined-only` writes; the test puts
them where the reader keeps its own (`--nm-dir`), so no binary is run against
nm: the "binaries" are files of bytes.  Where nm itself is to be seen to run,
it is answered in its place.  Every file is written to a temporary directory
outside the checkout.
"""
from __future__ import annotations

import contextlib
import gzip
import importlib.util
import io
import pathlib
import tempfile
import types
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "zqcbench_symbols", Path(__file__).with_name("zqcbench_symbols.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

FAMILY = "tcontract_kernel::kernels::x86::avx2_complex::tile_c64_avx2"
CORE = "<core::iter::adapters::map<mpl::core::counter::Counter> as core::iter::traits::iterator::Iterator>::next"
SAME = 0x1000
MOVED16 = 0x2000
MOVED64 = 0x3000
OTHER = 0x3808
DUPLICATE = 0x5000

# Three builds, as the investigation's did: one unmoved symbol, one 16 bytes
# on, one 64 bytes on, one by 8 (a class modulo 64 that is not a 16-byte
# boundary), a name that two symbols carry, and a name only one build has.
A = [
    (SAME, 100, "T", FAMILY + "::h1111111111111111"),
    (MOVED16, 2493, "T", FAMILY + "::h2222222222222222"),
    (MOVED64, 50, "t", FAMILY + "::{closure#0}::h3333333333333333"),
    (OTHER, 40, "T", CORE + "::h4444444444444444"),
    (DUPLICATE, 10, "T", "<alloc::string::String>::len::h5555555555555555"),
    (DUPLICATE + 0x100, 10, "T", "<alloc::string::String>::len::h5555555555555555"),
]
B = [
    (SAME, 100, "T", FAMILY + "::h1111111111111111"),
    (MOVED16 + 16, 2493, "T", FAMILY + "::h2222222222222222"),
    (MOVED64 + 64, 50, "t", FAMILY + "::{closure#0}::h3333333333333333"),
    (DUPLICATE + 0x2000, 10, "T", "<alloc::string::String>::len::h5555555555555555"),
    (DUPLICATE + 0x2100, 10, "T", "<alloc::string::String>::len::h5555555555555555"),
    (OTHER + 8, 40, "T", CORE + "::h4444444444444444"),
    (0x9000, 8, "T", "only_in_b::f::h6666666666666666"),
]
C = [
    (SAME, 100, "T", FAMILY + "::h1111111111111111"),
    (MOVED16 + 16, 2493, "T", FAMILY + "::h2222222222222222"),
    (MOVED64 + 64, 50, "t", FAMILY + "::{closure#0}::h3333333333333333"),
    (OTHER, 40, "T", CORE + "::h4444444444444444"),
]


def listing(symbols):
    """The lines of nm, in address order: address, size, type, name."""
    lines = []
    for address, size, kind, name in sorted(symbols):
        lines.append("%016x %08x %s %s" % (address, size, kind, name))
        lines.append("")   # nm's blank line between symbols
    return "\n".join(lines)


def build(where, name, symbols):
    """A "binary" of bytes, and the listing nm is supposed to write of it."""
    binary = where / ("bin-" + name)
    binary.write_bytes(b"\x7fELF" + name.encode() * 8)
    with gzip.open(str(where / ("nm-%s.txt.gz" % name)), "wt") as handle:
        handle.write(listing(symbols))


def run(*argv):
    """The command as it is run: its status, its output and its errors."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = m.main([str(a) for a in argv])
    return status, out.getvalue(), err.getvalue()


@contextlib.contextmanager
def nm_answer(calls, text="", fail=None):
    """Within: the reader's nm answers `text`, or fails with `fail`; every
    command it is given is kept in `calls`."""
    class Done:
        returncode = 0

        def __init__(self, stdout):
            self.stdout = stdout

    def run_(command, **given):
        calls.append(command)
        if fail is not None:
            raise real.CalledProcessError(fail, command)   # as subprocess.run raises it: the command, whole
        return Done(text)

    real = m.subprocess
    m.subprocess = types.SimpleNamespace(run=run_, CalledProcessError=real.CalledProcessError)
    try:
        yield
    finally:
        m.subprocess = real


def test_the_small_helpers():
    assert m.classes(64) == "0" and m.classes(-48) == "16" and m.classes(16) == "16"
    assert m.classes(7) == "other" and m.classes(8) == "8"
    assert m.family(FAMILY + "::h0123456789abcdef") == "tcontract_kernel::kernels::x86::avx2_complex"
    assert m.family("<&str as core::fmt::Display>::fmt::h0123456789abcdef") == "<&str as core::fmt::Display>::fmt"
    parsed = m.parse("0000000000001000 0000000000000020 T a::b::c::d::h0123456789abcdef\n"
                     "0000000000002000 0000000000000004 t local\n"
                     "0000000000002004          d data\n"
                     "0000000000002008 0000000000000002 T a::b::c::d::h0123456789abcdef\n")
    # A name of two symbols keeps both; data is not code.
    assert parsed == {"a::b::c::d::h0123456789abcdef": [(0x1000, 0x20), (0x2008, 2)], "local": [(0x2000, 4)]}
    # A line that is not a symbol's (nm's blank line, a heading) is passed over.
    assert m.parse("\n\nsome heading:\n") == {}


def test_pairs_families_and_names_asked_for():
    with tempfile.TemporaryDirectory() as where_:
        where = pathlib.Path(where_)
        build(where, "a", A)
        build(where, "b", B)
        build(where, "c", C)
        builds = ["a:" + str(where / "bin-a"), "b:" + str(where / "bin-b"), "c:" + str(where / "bin-c")]
        out = str(where / "symbols.txt")
        status, text, err = run("--out", out, "--nm-dir", str(where), "--grep", "avx2_complex", *builds)
        assert (status, err) == (0, "")
        assert pathlib.Path(out).read_text() == text
        lines = text.splitlines()
        # 1. each binary: the symbols, the names, and the names not compared.
        first = [l for l in lines if l.startswith("   a ")][0]
        assert "6 code symbol(s) in 5 name(s)" in first and "from 0x1000 to 0x5100" in first, first
        assert "1 name(s) carried by more than one symbol: not compared two by two" in text
        assert text.count("name(s) carried by more than one symbol") == 2   # a and b, not c
        # 2. the pairs, in the order given: (a, b), (a, c), (b, c).
        pair_ab = [l for l in lines if l.startswith("2. b against a: ")][0]
        # Four names of one symbol each in a, five in b: the duplicated name
        # is left out of every pair.
        assert ("4 code symbol(s) of one name each in a and 5 in b; 4 in common by name; "
                "1 of those at the same address, 3 at another") in pair_ab, pair_ab
        distances = [l for l in lines if "commonest distances of the 3 that moved" in l][0]
        assert "+8 x1, +16 x1, +64 x1" in distances, distances
        assert "by class of the distance modulo 64: 0: 1, 16: 1, 8: 1" in text, text
        pair_ac = [l for l in lines if l.startswith("2. c against a: ")][0]
        assert ("4 code symbol(s) of one name each in a and 4 in c; 4 in common by name; "
                "2 of those at the same address, 2 at another") in pair_ac, pair_ac
        pair_bc = [l for l in lines if l.startswith("2. c against b: ")][0]
        # c against b: the core symbol 8 bytes apart (-8: the class 56), one name only in b.
        assert ("5 code symbol(s) of one name each in b and 4 in c; 4 in common by name; "
                "3 of those at the same address, 1 at another") in pair_bc, pair_bc
        assert "-8 x1" in text and "56: 1" in text and "not in both: 1 only in b, 0 only in c" in text, text
        assert "      only b: only_in_b::f::h6666666666666666" in text
        # Per pair, the families with every common symbol still in its class:
        # none in (a, b); the core family in (a, c); the kernel's in (b, c).
        every = "families with every common symbol still in its class modulo 64 (the distance a multiple of 64): "
        assert text.count(every + "0 of 2") == 1 and text.count(every + "1 of 2") == 2 and text.count(every) == 3, text
        assert "tcontract_kernel::kernels::x86::avx2_complex" in text and "16:1" in text
        # 4. the names asked for: size and address in each build, the
        # distance from a and its class modulo 64.
        part = text.split("4. the symbols of a matching /avx2_complex/: 3 name(s)")[1]
        rows = [l for l in part.splitlines() if "avx2_complex" in l]
        assert len(rows) == 3, part
        by_name = {l.split()[0]: l for l in rows}
        one = by_name[FAMILY + "::h1111111111111111"]
        assert "a:0x1000(100)  b:0x1000(100)  c:0x1000(100)" in one, one
        two = by_name[FAMILY + "::h2222222222222222"]
        assert "b:0x2010(2493) +16 mod64=16" in two and "c:0x2010(2493) +16 mod64=16" in two, two
        three = by_name[FAMILY + "::{closure#0}::h3333333333333333"]
        assert "b:0x3040(50) +64 mod64=0" in three, three
        # A name asked for is looked for in the first build: one only another
        # build has is none; a name two symbols carry has its places side by
        # side, and a build without it says so.
        status, text, err = run("--out", out, "--nm-dir", str(where), "--grep", "only_in_b",
                                "--grep", "String>::len", *builds)
        assert (status, err) == (0, "")
        assert "4. the symbols of a matching /only_in_b/: 0 name(s)" in text
        assert "4. the symbols of a matching /String>::len/: 1 name(s)" in text
        rows = [l for l in text.split("/String>::len/: 1 name(s)")[1].splitlines() if "0x" in l]
        assert len(rows) == 2, rows
        name = "<alloc::string::String>::len::h5555555555555555"
        assert rows[0].split() == [name, "a:0x5000(10)", "b:0x7000(10)", "+8192", "mod64=0", "c:-"], rows[0]
        # The name is said once, on the first row.
        assert rows[1].split() == ["a:0x5100(10)", "b:0x7100(10)", "+8192", "mod64=0", "c:-"], rows[1]
        # No name asked for: said so, nothing listed.
        status, text, err = run("--out", out, "--nm-dir", str(where), "--grep", "nothing_of_this", *builds[:2])
        assert (status, err) == (0, "")
        assert "4. the symbols of a matching /nothing_of_this/: 0 name(s)" in text
        assert "2. b against a: 4 code symbol(s) of one name each in a and 5 in b" in text
        # A name that is not a file: said, and nothing read.
        status, text, err = run("--out", out, "a:" + str(where / "not-there"))
        assert (status, text) == (1, "")
        assert err.strip() == "zqcbench_symbols: a:%s: no binary" % (where / "not-there"), err
        # A build named without a binary.
        status, text, err = run("--out", out, "a")
        assert (status, text) == (1, "") and err.strip() == "zqcbench_symbols: a: no binary", err
        assert pathlib.Path(out).read_text()   # what was written before stays as it was


def test_names_an_nm_did_not_demangle():
    # An nm that leaves Rust's v0 names mangled: compared name by name all the
    # same, no family read off such a name, and a name asked for as it is mangled.
    v0 = "_RINvMs0_NtNtCsaiHOwq3XtQ3_16tcontract_kernel3stre12trim_matches"
    second = "_RINvNtB4e_10alloc7raw_vec12RawVec"
    with tempfile.TemporaryDirectory() as where_:
        where = pathlib.Path(where_)
        build(where, "a", [(0x1000, 16, "T", v0 + ".llvm.15832962000666044963"),
                          (0x2000, 4, "t", second), (0x3000, 4, "t", "plain")])
        build(where, "b", [(0x1010, 16, "T", v0 + ".llvm.2572825711644302020"),
                          (0x2000, 4, "t", second), (0x3000, 4, "t", "plain")])
        status, text, err = run("--out", str(where / "symbols.txt"), "--nm-dir", str(where), "--grep", "trim_matches",
                                "a:" + str(where / "bin-a"), "b:" + str(where / "bin-b"))
        assert (status, err) == (0, "")
        assert "the names are mangled here: this nm does not demangle Rust's v0 names." in text
        assert ("2. b against a: 3 code symbol(s) of one name each in a and 3 in b; 2 in common by name; "
                "2 of those at the same address, 0 at another") in text
        assert "   by family: not read, the names are mangled" in text
        assert "families with every common symbol" not in text
        assert "not in both: 1 only in a, 1 only in b" in text
        assert "4. the symbols of a matching /trim_matches/: 1 name(s)" in text
        # Most of the names demangled: read as families, as everywhere else.
        build(where, "c", [(0x1000, 16, "T", v0)] + C)
        build(where, "d", [(0x1000, 16, "T", v0)] + [(a + 16 if a == MOVED16 else a, s, k, n) for a, s, k, n in C])
        status, text, err = run("--out", str(where / "symbols.txt"), "--nm-dir", str(where),
                                "c:" + str(where / "bin-c"), "d:" + str(where / "bin-d"))
        assert (status, err) == (0, "")
        assert "mangled" not in text and "by family (the first four parts of a symbol's name)" in text


def test_nm_is_run_once_a_binary_and_its_listing_kept():
    calls = []
    with tempfile.TemporaryDirectory() as where_, nm_answer(calls, listing(A)):
        where = pathlib.Path(where_)
        binary = where / "bin-a"
        binary.write_bytes(b"\x7fELF" + b"a" * 8)
        out = str(where / "symbols.txt")
        # No listing yet: nm is run, and what it says is kept.
        status, text, err = run("--out", out, "--nm-dir", str(where), "a:" + str(binary))
        assert (status, err) == (0, "") and "1. each binary" in text and "from 0x1000 to 0x5100" in text
        assert calls == [["nm", "-C", "-n", "-S", "--defined-only", str(binary)]]
        assert (where / "nm-a.txt.gz").exists()
        # The listing there: read from it, nm not run again.
        status, again, err = run("--out", out, "--nm-dir", str(where), "a:" + str(binary))
        assert (status, err) == (0, "") and again == text and len(calls) == 1
        # Without --nm-dir: nm is run again, nothing kept.
        status, plain, err = run("--out", out, "a:" + str(binary))
        assert (status, err) == (0, "") and plain == text and len(calls) == 2
        assert sorted(p.name for p in where.iterdir()) == ["bin-a", "nm-a.txt.gz", "symbols.txt"]


def test_nm_failing_is_refused():
    with tempfile.TemporaryDirectory() as where_:
        where = pathlib.Path(where_)
        binary = where / "bin-a"
        binary.write_bytes(b"\x7fELF" + b"a" * 8)
        out = str(where / "symbols.txt")
        with nm_answer([], fail=1):
            status, text, err = run("--out", out, "--nm-dir", str(where), "a:" + str(binary))
            assert (status, text) == (1, "") and err.strip() == "zqcbench_symbols: nm: exit 1", err
        # Nothing half-written is kept of a listing nm did not give.
        assert not (where / "nm-a.txt.gz").exists() and not pathlib.Path(out).exists()
        # The order given is kept, and nothing is read of a binary that is not there.
        with nm_answer([], listing(A)):
            status, text, err = run("--out", out, "a:" + str(binary), "b:" + str(where / "not-there"))
        assert (status, text) == (1, "") and err.strip() == "zqcbench_symbols: b:%s: no binary" % (where / "not-there")


def test_usage():
    for argv in ((), ("--out", "x"), ("a", "b"), ("--grep", "x", "a")):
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
        build(where, "a", A)
        build(where, "b", B)
        out = where / "symbols.txt"
        done = subprocess.run(
            [sys.executable, "-B", "benchmarks/scripts/zqcbench_symbols.py", "--out", str(out), "--nm-dir", str(where),
             "a:" + str(where / "bin-a"), "b:" + str(where / "bin-b")],
            capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[2]))
        assert (done.returncode, done.stderr) == (0, ""), done.stderr
        assert out.read_text() == done.stdout
        assert "2. b against a: 4 code symbol(s) of one name each in a and 5 in b" in done.stdout


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in tests:
        f()
    print(f"test_zqcbench_symbols: {len(tests)} tests passed")
