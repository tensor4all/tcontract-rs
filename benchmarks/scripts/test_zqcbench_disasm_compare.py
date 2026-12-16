#!/usr/bin/env python3
"""Tests for zqcbench_disasm_compare.py, on lines made to be read one way or
another: the lines are what `objdump -d -C` writes, as the release binaries of
the investigation gave them (a name with a `#` of its own; a rip-relative
reference with objdump's comment; the fill after a function's last
instruction).  objdump is answered in its place, and the "binaries" are files
of bytes, so none is disassembled; every file is written to a temporary
directory outside the checkout.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import pathlib
import re
import shutil
import tempfile
import types
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "zqcbench_disasm_compare", Path(__file__).with_name("zqcbench_disasm_compare.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

LONG = "threadteam::team::section::slot_call::<<threadteam::team::TeamExec>::run_with_pin"
V0 = "_RINvMs0_NtNtCsaiHOwq3XtQ3_16tcontract_kernel3stre12trim_matches"

# A function as objdump lists it: two instructions, fill between them that is
# the function's (an alignment inside a loop) and fill after the last that is
# the next function's.
LISTING = "\n".join([
    "0000000000001000 <f>:", "   1000:\t48 85 ff              \ttest   %rdi,%rdi",
    "   1003:\t74 05                 \tje     100a <f+0xa>",
    "   1005:\t0f 1f 00              \tnopl   (%rax)",
    "   1008:\tc3                    \tret",
    "   1009:\tcc cc cc cc cc cc cc cc cc cc cc cc cc cc cc   \tint3",
    "0000000000001018 <g>:", "   1018:\tc3                    \tret",
    "",
])
# The same code at another address, with other fill after it.
MOVED = "\n".join([
    "0000000000002000 <f>:", "   2000:\t48 85 ff              \ttest   %rdi,%rdi",
    "   2003:\t74 05                 \tje     200a <f+0xa>",
    "   2005:\t0f 1f 00              \tnopl   (%rax)",
    "   2008:\tc3                    \tret",
    "   2009:\t0f 1f 80 00 00 00 00  \tnopl   0x0(%rax,%rax,1)",
    "   2010:\t66 2e 0f 1f 84 00 00 00 00 00  \tnopw   %cs:0x0(%rax,%rax,1)",
    "0000000000002020 <g>:", "   2020:\tc3                    \tret",
    "",
])
# One instruction otherwise, `g` with another instruction, and a function the
# first build has not.
CHANGED = "\n".join([
    "0000000000002000 <f>:", "   2000:\t48 89 f8              \tmov    %rdi,%rax",
    "   2003:\t74 05                 \tje     200a <f+0xa>",
    "   2005:\t0f 1f 80 00 00 00 00  \tnopl   0x0(%rax,%rax,1)",
    "   2008:\tc3                    \tret",
    "0000000000002020 <g>:", "   2020:\tc3                    \tret", "   2021:\tc3                    \tret",
    "0000000000002040 <k>:", "   2040:\tc3                    \tret",
    "",
])
# A function under two module numbers (PROTOCOL.md, section 9), in two builds.
NUMBERED = "\n".join([
    "0000000000003000 <h.llvm.1>:", "   3000:\tc3                    \tret", "",
    "0000000000003010 <h.llvm.2>:", "   3010:\tc3                    \tret", "",
    "0000000000003020 <k.llvm.1>:", "   3020:\tc3                    \tret", "",
])
OTHER_NUMBER = "\n".join([
    "0000000000003000 <h.llvm.2>:", "   3000:\tc3                    \tret", "",
    "0000000000003020 <k.llvm.2>:", "   3020:\tc3                    \tret", "",
])


def run(*argv):
    """The command as it is run: its status, its output and its errors."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = m.main([str(a) for a in argv])
    return status, out.getvalue(), err.getvalue()


def one_space(text):
    """The text with its runs of spaces made one."""
    return " ".join(text.split())


class Fake:
    """What `objdump` answers: its lines, and its exit status."""

    def __init__(self, text, code=0):
        self.stdout = iter(text.splitlines(True))
        self.returncode = code

    def wait(self):
        return self.returncode


@contextlib.contextmanager
def objdump_answers(text_of, code=0):
    """Within: the reader's objdump answers what `text_of(binary)` gives, of
    the binary it was asked of, exiting with `code`."""
    def popen(command, **given):
        assert command[:3] == ["objdump", "-d", "-C"], command
        return Fake(text_of(command[-1]), code)

    real = m.subprocess
    m.subprocess = types.SimpleNamespace(Popen=popen, PIPE=real.PIPE)
    try:
        yield
    finally:
        m.subprocess = real


def read(text, keep=lambda name: False):
    """What the reader reads off `text`."""
    with objdump_answers(lambda binary: text):
        return m.read("nothing", keep)


def build(where, name, text):
    """A "binary" of bytes, and the listing objdump is supposed to write of it."""
    binary = where / ("bin-" + name)
    binary.write_bytes(b"\x7fELF" + name.encode() * 8)
    return str(binary), text


def test_an_instruction_s_text_without_what_changes_when_code_only_moves():
    # A jump or a call: the address goes, the name and its offset stay.
    line = ("   3a4355:\te8 56 df ff ff      \tcall   3a22b0 "
            "<<std::sync::once::Once>::call_once::<num_cpus::linux::init_cgroups>::{closure#0}>")
    insn = m.INSN.match(line)
    assert insn and len(insn.group(2).split()) == 5
    text = m.normal(insn.group(3))
    assert text == "call   <<std::sync::once::Once>::call_once::<num_cpus::linux::init_cgroups>::{closure#0}>", text
    assert m.normal("jae    2d5a31 <%s+0x11>" % LONG) == "jae    <%s+0x11>" % LONG
    assert m.normal("jmp    9d7360 <tcontract_kernel::kernels::x86::avx2_complex::tile_c64+0x10>") == \
        "jmp    <tcontract_kernel::kernels::x86::avx2_complex::tile_c64+0x10>"
    # A rip-relative reference: its displacement and the comment go.
    assert m.normal("lea    0x1a0f2a(%rip),%rax        # 3a2280 <zqcbench::l1::NAME>") == "lea    RIP(%rip),%rax"
    assert m.normal("mov    0x1234(%rip),%rsi") == "mov    RIP(%rip),%rax".replace("%rax", "%rsi")
    # What is not an address stays: a constant, a displacement from a register.
    assert m.normal("cmp    $0x2a,%eax") == "cmp    $0x2a,%eax"
    assert m.normal("mov    0x2c8(%rbx),%r14") == "mov    0x2c8(%rbx),%r14"


def test_the_fill_is_recognised_and_counted_only_between_instructions():
    for fill in ("int3", "nop", "xchg   %ax,%ax", "cs nopw 0x0(%rax,%rax,1)", "data16 nopw %cs:0x0(%rax,%rax,1)",
                 "nopb   (%rax)", "nopl   (%rax)", "nopq   0x0(%rax,%rax,1)"):
        assert m.padding(fill), fill
    for code in ("mov    %rax,(%rsp)", "ret", "push   %rax", "vxorpd %xmm0,%xmm0,%xmm0"):
        assert not m.padding(code), code


def test_what_is_read_of_a_listing():
    found = read(LISTING, lambda name: name == "f")
    assert list(found) == ["f", "g"]
    f = found["f"]
    # address, bytes (3 + 2 + 3 + 1), instructions (4), a digest, the text kept.
    assert f[:3] == [0x1000, 9, 4], f[:3]
    assert f[4] == ["test   %rdi,%rdi", "je     <f+0xa>", "nopl   (%rax)", "ret"], f[4]
    g = found["g"]
    assert g[:3] == [0x1018, 1, 1] and g[4] is None
    # The same code at another address, with other fill after it: the same
    # text, so the same digest.
    other = read(MOVED)
    assert other["f"][3] == f[3] and other["f"][:3] == [0x2000, 9, 4], (other["f"][:3], f[3])
    # One instruction otherwise: another digest.
    third = read(MOVED.replace("48 85 ff              \ttest   %rdi,%rdi", "48 89 f8              \tmov    %rdi,%rax"))
    assert third["f"][3] != f[3] and third["f"][2] == 4
    # A function asked for has its text kept; the others have not.
    kept = read(LISTING, lambda name: name == "g")
    assert kept["f"][4] is None and kept["g"][4] == ["ret"]


def test_a_module_number():
    # By default it is part of a name, so a call to the function under another
    # number is another text; with the option, the number goes from a call's
    # target and from a function's own name, and two functions so made one are
    # not compared.
    call = "call   9d62d0 <%s.llvm.%%s>" % V0
    assert m.normal(call % 15832962000666044963) != m.normal(call % 2572825711644302020)
    assert m.normal(call % 15832962000666044963) == "call   <%s.llvm.15832962000666044963>" % V0
    keep = m.WITHOUT_MODULE_NUMBER
    m.WITHOUT_MODULE_NUMBER = lambda text: m.MODULE_NUMBER.sub("", text)
    try:
        assert m.normal(call % 15832962000666044963) == m.normal(call % 2572825711644302020) == "call   <%s>" % V0
        assert m.normal("cmp    $0x2a,%eax") == "cmp    $0x2a,%eax"
        found = read(NUMBERED)
    finally:
        m.WITHOUT_MODULE_NUMBER = keep
    assert list(found) == ["h", "k"] and found["h"] is None and found["k"][2] == 1, found


def test_two_builds_function_by_function():
    with tempfile.TemporaryDirectory() as where_:
        where = pathlib.Path(where_)
        a, b, c = (build(where, *item) for item in (("a", LISTING), ("b", MOVED), ("c", CHANGED)))
        listings = {a[0]: a[1], b[0]: b[1], c[0]: c[1]}
        out = where / "disasm.txt"
        with objdump_answers(listings.__getitem__):
            status, text, err = run("--out", str(out), "a:" + a[0], "b:" + b[0])
            assert (status, err) == (0, "")
            assert out.read_text() == text
            lines = text.splitlines()
            assert lines[0] == "the instructions of 2 build(s), function by function (objdump -d -C)"
            assert lines[1:3] == ["", "1. each binary"]
            # Of a binary: its sha256, its bytes (4 of the magic, 8 of the name), its functions, the instructions.
            for line, (name, binary, _listing) in zip(lines[3:5], (("a",) + a, ("b",) + b)):
                cells = line.split()
                assert cells[:3] == [name, m.sha256(binary)[:16], "12"], line
                assert cells[-6:] == ["5", "instruction(s),", "10", "bytes", "in", "them"], line
                assert "2 function(s) of one name each (0 name(s) of more than one)," in line, line
            assert lines[5] == ""
            assert lines[6] == "2. b against a: 2 function(s) of one name each in a and 2 in b; 2 in common by name"
            assert lines[7] == ("   of those: 2 with the same number of instructions, 0 with another; 2 with the same "
                                "text instruction for instruction, 0 with another; 0 at the same address, 2 at another")
            # The classes follow, each said to be empty: the first 0 of 0 names.
            assert [one_space(line) for line in lines[8:]] == [
                "the functions with another number of instructions (b against a), the first 0 of 0: "
                "instructions and bytes in a, then in b; their addresses",
                "the functions with the same number of instructions and another text, "
                "the first 0 of 0 (bytes in a, in b):"]
            assert "->" not in text and "not in both" not in text
            # The third build: one instruction otherwise, another number of instructions, a function not in both.
            status, text, err = run("--out", str(out), "a:" + a[0], "c:" + c[0], "--grep", "^f$")
            assert (status, err) == (0, "")
            assert text.count("\n2. ") == 1 and text.count("\n3. ") == 1
            assert ("3. the functions of a matching /^f$/: 1 (address, bytes, instructions; the text the first "
                    "build's, and where it is not)") in text
            # The first build's text kept, and where the other's is apart from it.
            assert one_space(text.splitlines()[-1]) == ("f a:0x1000(9B,4i) c:0x2000(13B,4i) "
                                                        "another text (first apart at instruction 0)")
            assert "2. c against a: 2 function(s) of one name each in a and 3 in c; 2 in common by name" in text
            assert ("   of those: 1 with the same number of instructions, 1 with another; 0 with the same text "
                    "instruction for instruction, 2 with another; 0 at the same address, 2 at another") in text
            said = one_space(text)
            # Instructions and bytes in the first build, then in the second; their addresses.
            assert ("the functions with another number of instructions (c against a), the first 1 of 1: instructions "
                    "and bytes in a, then in c; their addresses g 1 1 -> 2 2 0x1018 -> 0x2020") in said, said
            # The first instruction where the texts are apart: the first build's, then the second's.
            assert ("the first 1 of 1 (bytes in a, in c): f 9 13; first apart at instruction 0: "
                    "test %rdi,%rdi | mov %rdi,%rax") in said, said
            assert ("not in both: 0 only in a, 1 only in c; the first of each: "
                    "only c: k (1 instruction(s), 1 byte(s))") in said
            assert "only a:" not in said
            # The names asked for are looked for in the first build.
            assert "3. the functions of a matching /^f$/: 1" in text and "matching /^g$" not in text
            # --list: how many names a class lists.
            status, text, err = run("--out", str(out), "--list", "0", "a:" + a[0], "c:" + c[0])
            assert (status, err) == (0, "") and "the first 0 of 1: instructions and bytes" in text
            assert "->" not in text and "first apart" not in text and "only c:" not in text
            assert "3. the functions" not in text


def test_the_module_number_option():
    with tempfile.TemporaryDirectory() as where_:
        where = pathlib.Path(where_)
        x, y = build(where, "x", NUMBERED), build(where, "y", OTHER_NUMBER)
        listings = {x[0]: x[1], y[0]: y[1]}
        out = where / "disasm.txt"
        with objdump_answers(listings.__getitem__):
            # By default a function under another number is another name.
            status, plain, err = run("--out", str(out), "x:" + x[0], "y:" + y[0])
            assert (status, err) == (0, "")
            assert "2. y against x: 3 function(s) of one name each in x and 2 in y; 1 in common by name" in plain
            assert "(0 name(s) of more than one)" in plain
            assert "not in both: 2 only in x, 1 only in y; the first of each:" in plain
            # With the option: one name, compared; and two functions so made one are not compared.
            status, said, err = run("--out", str(out), "--without-module-number", "x:" + x[0], "y:" + y[0])
            assert (status, err) == (0, "") and said != plain
            assert "2. y against x: 1 function(s) of one name each in x and 2 in y; 1 in common by name" in said
            assert "1 function(s) of one name each (1 name(s) of more than one)," in said   # x: h twice, not compared
            assert "not in both: 0 only in x, 1 only in y; the first of each:" in said
            # The option does not stay with the module once given.
            status, again, err = run("--out", str(out), "x:" + x[0], "y:" + y[0])
            assert (status, err) == (0, "") and again == plain


def test_objdump_failing_or_nothing_to_disassemble_is_refused():
    with tempfile.TemporaryDirectory() as where_:
        where = pathlib.Path(where_)
        binary = build(where, "a", LISTING)[0]
        out = where / "disasm.txt"
        with objdump_answers(lambda _: "", code=1):
            status, text, err = run("--out", str(out), "a:" + binary)
        assert (status, text) == (1, "")
        assert err.strip() == "zqcbench_disasm_compare: objdump -d %s: exit 1" % binary, err
        assert not out.exists()
        # A binary that is not there; a build named without one.
        for item in ("a:" + str(where / "not-there"), "a"):
            with objdump_answers(lambda _: LISTING):
                status, text, err = run("--out", str(out), item)
            assert (status, text) == (1, "") and err.strip() == "zqcbench_disasm_compare: %s: no binary" % item, err
        assert not out.exists()


def test_usage():
    for argv in ((), ("a:b",), ("--out", "x"), ("--out", "x", "--grep", "(")):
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
    command = [sys.executable, "-B", "benchmarks/scripts/zqcbench_disasm_compare.py"]
    root = str(Path(__file__).resolve().parents[2])
    done = subprocess.run(command, capture_output=True, text=True, cwd=root)
    assert (done.returncode, done.stdout) == (2, "") and "usage:" in done.stderr
    # Where objdump of binutils is: the same binary as two builds agrees with itself.
    true, objdump = shutil.which("true"), shutil.which("objdump")
    if not (true and objdump):
        return
    with tempfile.TemporaryDirectory() as where_:
        out = pathlib.Path(where_) / "disasm.txt"
        done = subprocess.run(command + ["--out", str(out), "a:" + true, "b:" + true],
                              capture_output=True, text=True, cwd=root)
        assert (done.returncode, done.stderr) == (0, ""), done.stderr
        assert out.read_text() == done.stdout
        assert done.stdout.startswith("the instructions of 2 build(s), function by function (objdump -d -C)\n"
                                      "\n1. each binary\n")
        # In common by name: as many with the same number of instructions, the same text, the same address.
        agree = re.search(r"of those: (\d+) with the same number of instructions, 0 with another; "
                          r"\1 with the same text instruction for instruction, 0 with another; "
                          r"\1 at the same address, 0 at another", done.stdout)
        assert agree and int(agree.group(1)) > 0, done.stdout


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in tests:
        f()
    print(f"test_zqcbench_disasm_compare: {len(tests)} tests passed")
