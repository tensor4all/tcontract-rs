#!/usr/bin/env python3
"""Tests for zqcbench_oracle_digests.py; standard library only, no package needed."""
from __future__ import annotations

import importlib.util
import re
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location(
    "zqcbench_oracle_digests", Path(__file__).with_name("zqcbench_oracle_digests.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

HEX64 = re.compile(r"[0-9a-f]{64}")


def test_the_rust_tables_parse() -> None:
    philox = m.read_philox(m.PHILOX_RS.read_text(encoding="utf-8"))
    assert len(philox["groups"]) == 4, philox["groups"]
    assert len(philox["draws"]) == 7, philox["draws"]
    assert philox["indices"] == 5, philox["indices"]
    assert len(philox["digests"]) == 4, len(philox["digests"])
    assert all(len(row) == 7 for row in philox["digests"]), [len(r) for r in philox["digests"]]
    assert all(HEX64.fullmatch(d) for row in philox["digests"] for d in row)
    assert len(m.ranges(philox)) == 28

    tables = m.read_scope(m.SCOPE_RS.read_text(encoding="utf-8"))
    assert len(tables) == 13, len(tables)
    assert sum(1 for kind, _, _ in tables if kind == "golden") == 7, tables
    assert sum(1 for kind, _, _ in tables if kind == "tensor") == 6, tables
    identities = ["golden:%s" % name if kind == "golden" else name
                  for kind, name, _ in tables]
    assert len(set(identities)) == 13, identities
    assert all(HEX64.fullmatch(digest) for _, _, digest in tables)


def test_the_messages_lay_the_numbers_out_as_documented() -> None:
    assert m.philox_message([[1, 2, 3, 4], [5, 6, 7, 8]]) == struct.pack(
        "<8Q", 1, 2, 3, 4, 5, 6, 7, 8)
    assert m.philox_message([1, 2, 3, 4]) == struct.pack("<4Q", 1, 2, 3, 4)
    try:
        m.philox_message([1, 2, 3])
    except m.Failure as exc:
        assert "not a multiple of 4" in str(exc), str(exc)
    else:
        raise AssertionError("a three-word message was accepted")

    zero = SimpleNamespace(real_only=True, imag_weight=0.0, floor_zero_mass=0.0,
                           all_zero=True, quantile_log2=None, slope=None)
    message, compared = m.scope_message(zero, 1.0, -511.0)
    expected = bytes([1]) + struct.pack("<d", 0.0) + struct.pack("<d", 0.0) \
        + struct.pack("<d", 1.0) + bytes([1])
    assert message == expected, message.hex()
    assert len(message) == 26, len(message)
    assert compared == 4, compared

    full = SimpleNamespace(
        real_only=False, imag_weight=0.25, floor_zero_mass=0.125, all_zero=False,
        quantile_log2=[float(level) for level in range(21)],
        slope=[0.5] * 20,
        mass_below=lambda level: 2.0 * level + 1.0)
    message, compared = m.scope_message(full, 0.3, -511.0)
    expected = bytearray([0])
    for value in (0.25, 0.125, 0.3):
        expected.extend(struct.pack("<d", value))
    expected.append(0)
    for level in (-511.0, 0.0, -1.0, 20.0):
        expected.extend(struct.pack("<d", 2.0 * level + 1.0))
    for _ in range(20):
        expected.extend(struct.pack("<d", 0.5))
    for i in range(20):
        expected.extend(struct.pack("<d", 2.0 * (i + 0.5) + 1.0))
    assert message == bytes(expected), message.hex()
    assert len(message) == 378, len(message)
    assert compared == 48, compared


def test_a_drifted_digest_is_named() -> None:
    identity = "base=20261128|tensor=golden:wide|start=0|attempt=0"
    a, b, c = "a" * 64, "b" * 64, "c" * 64
    named = [(identity, a), ("base=0|tensor=|start=0|attempt=0", c)]
    computed = [(identity, b), ("base=0|tensor=|start=0|attempt=0", c)]
    problems = m.mismatches(named, computed)
    assert len(problems) == 1, problems
    assert problems[0].startswith(identity), problems[0]
    assert problems[0] == "%s: the Rust table holds %s, the package gives %s" % (
        identity, a, b), problems[0]


def test_update_rewrites_only_the_digests() -> None:
    old = ["0" * 64, "1" * 64]
    new = ["a" * 64, "b" * 64]
    text = (
        'const BEFORE: [&str; 1] = ["%s"];\n'
        "\n"
        "const THING: [(u32, &str); 2] = [\n"
        '    (1, "%s"),\n'
        '    (2, "%s"),\n'
        "];\n"
        "\n"
        'const AFTER: &str = "%s";\n' % ("f" * 64, old[0], old[1], "e" * 64)
    )
    with tempfile.TemporaryDirectory() as t:
        path = Path(t) / "synthetic.rs"
        path.write_text(text, encoding="utf-8")
        rewritten = m.rewrite(path.read_text(encoding="utf-8"), "const THING:", new)
    expected = text.replace(old[0], new[0]).replace(old[1], new[1])
    assert rewritten == expected, rewritten
    assert ("f" * 64) in rewritten and ("e" * 64) in rewritten
    try:
        m.rewrite(text, "const THING:", new + ["c" * 64])
    except m.Failure as exc:
        assert "2 digest literals" in str(exc), str(exc)
    else:
        raise AssertionError("a wrong digest count was accepted")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in tests:
        f()
    print(f"test_zqcbench_oracle_digests: {len(tests)} tests passed")
