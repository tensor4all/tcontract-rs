#!/usr/bin/env python3
"""Oracle digests for the ZQCBench seed unit tests, from the normative package itself.

`benchmarks/src/seed/philox/tests.rs` and `benchmarks/src/seed/scope/tests.rs`
hold the expected values of their oracle tests as SHA-256 digests.  This script
recomputes those digests from the package (`rng.py`, `scope.py`) in
`corpus/seed_generator/` of the corpus repository and compares them with the
digests in the Rust tables:

    python3 benchmarks/scripts/zqcbench_oracle_digests.py --check
    python3 benchmarks/scripts/zqcbench_oracle_digests.py --update

The message a digest is taken over is the same in Python and Rust:

  philox  a sampled range of `INDICES` consecutive canonical indices from
          `start` wrapping at 2**64, each its four words at `attempt`, each
          word a little-endian u64 (5 * 4 * 8 = 160 bytes);
  scope   real_only (1 byte), the exact bits of imag_weight, floor_zero_mass
          and effective_zero_frac (each a little-endian f64), all_zero (1
          byte), and unless the table is all-zero: the bits of mass_below at
          the denormal floor, at 0, below the smallest quantile and at the
          largest, of the 20 slopes and of mass_below at the 20 segment
          midpoints (378 bytes; an all-zero table's message is 26 bytes).

`--output FILE` writes the package's digests as `<sha256> TAB <bytes> TAB
<identity>`, the lines `oracle_bridge.sh` compares with the literals of the
starting commit; `--check --output FILE` writes only when every digest is
equal.  `--update` rewrites the digest literals in the two Rust files; never
edit a digest by hand.

The package is checked to be the vendored revision: the golden fixture and
the generator contract must be the vendored bytes, and the manifest's SHA-256
must be `static_corpus::CORPUS_SOURCE_SHA256`.  The package directory is
`../tcontract-qcbench/corpus/seed_generator` unless `--package DIR` or
`$ZQCBENCH_CORPUS` (the corpus repository) names another; it needs numpy.

Exit status: 0 in order, 1 a mismatch or a package/table/output failure, 2 usage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PHILOX_RS = REPO / "benchmarks/src/seed/philox/tests.rs"
SCOPE_RS = REPO / "benchmarks/src/seed/scope/tests.rs"
VENDORED = REPO / "benchmarks/benchmarks/zqcbench/seed"
STATIC_RS = REPO / "benchmarks/src/seed/static_corpus.rs"
SOURCE_DIR = "corpus/seed_generator"
GOLDEN = "golden_generator.json"
CONTRACT = "generator_contract.json"
MANIFEST = "zqcbench_seed_manifest.json"
DIGEST = re.compile(r"[0-9a-f]{64}")
QUOTED_DIGEST = re.compile(r'"[0-9a-f]{64}"')


class Failure(Exception):
    """The script cannot do what was asked; the message is the whole output."""


def _block_span(text: str, decl: str) -> tuple[int, int]:
    """The character span from the line starting with `decl` to the line before
    the first later line that is exactly `];`."""
    pos = 0
    start = None
    for line in text.splitlines(keepends=True):
        if start is None:
            if line.startswith(decl):
                start = pos
        elif line.rstrip("\r\n") == "];":
            return start, pos
        pos += len(line)
    if start is None:
        raise Failure("no declaration line starting with %r" % decl)
    raise Failure("no line `];` closes the block starting with %r" % decl)


def block(text: str, decl: str) -> str:
    """The lines of a top-level declaration from its declaration line to the
    line before its closing `];` (the closing line is not included)."""
    start, end = _block_span(text, decl)
    return text[start:end]


def _body(block_text: str) -> str:
    """`block_text` without its declaration line, which starts the table."""
    newline = block_text.find("\n")
    return block_text[newline + 1:] if newline >= 0 else ""


def read_philox(text: str) -> dict:
    """The `GROUPS`, `DRAWS`, `INDICES` and `DIGESTS` tables of philox/tests.rs:
    `{"groups": [(base, id), ...], "draws": [(start, attempt), ...],
    "indices": int, "digests": [[digest, ...], ...]}`.  Declared lengths must
    equal the parsed counts."""
    groups_text = block(text, "const GROUPS:")
    found = re.search(r"const GROUPS:\s*\[\(u64,\s*&str\);\s*(\d+)\]\s*=", groups_text)
    if not found:
        raise Failure("const GROUPS: no declared length")
    groups = [(int(base), tid) for base, tid in
              re.findall(r'\(\s*(\d+)\s*,\s*"([^"]*)"\s*\)', _body(groups_text))]
    if len(groups) != int(found.group(1)):
        raise Failure("const GROUPS: declares %s entries, parsed %d"
                      % (found.group(1), len(groups)))

    draws_text = block(text, "const DRAWS:")
    found = re.search(r"const DRAWS:\s*\[\(u64,\s*u32\);\s*(\d+)\]\s*=", draws_text)
    if not found:
        raise Failure("const DRAWS: no declared length")
    draws = [(int(start), int(attempt)) for start, attempt in
             re.findall(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", _body(draws_text))]
    if len(draws) != int(found.group(1)):
        raise Failure("const DRAWS: declares %s entries, parsed %d"
                      % (found.group(1), len(draws)))

    found = re.search(r"const INDICES:\s*usize\s*=\s*(\d+)\s*;", text)
    if not found:
        raise Failure("const INDICES: no declaration")
    indices = int(found.group(1))

    digests_text = block(text, "const DIGESTS:")
    found = re.search(r"const DIGESTS:\s*\[\[&str;\s*(\d+)\]\s*;\s*(\d+)\]\s*=", digests_text)
    if not found:
        raise Failure("const DIGESTS: no declared shape")
    inner, outer = int(found.group(1)), int(found.group(2))
    body = _body(digests_text)
    rows = [DIGEST.findall(row) for row in re.findall(r"\[([^\[\]]*)\]", body, re.S)]
    rows = [row for row in rows if row]
    if len(rows) != outer:
        raise Failure("const DIGESTS: declares %d rows, parsed %d" % (outer, len(rows)))
    if any(len(row) != inner for row in rows):
        raise Failure("const DIGESTS: declares %d digests per row, parsed %s"
                      % (inner, [len(row) for row in rows]))
    if len(QUOTED_DIGEST.findall(body)) != outer * inner:
        raise Failure("const DIGESTS: %d digests in the block, not %d"
                      % (len(QUOTED_DIGEST.findall(body)), outer * inner))
    return {"groups": groups, "draws": draws, "indices": indices, "digests": rows}


def read_scope(text: str) -> list[tuple[str, str, str]]:
    """The `PACKAGE` table of scope/tests.rs, as `(kind, name, digest)` where
    `kind` is `"golden"` or `"tensor"`.  The declared length must equal the
    parsed count, and nothing but the entries' brackets, commas and whitespace
    may follow the declaration line."""
    block_text = block(text, "const PACKAGE:")
    found = re.search(r"const PACKAGE:\s*\[\(Table,\s*&str\);\s*(\d+)\]\s*=", block_text)
    if not found:
        raise Failure("const PACKAGE: no declared length")
    pattern = re.compile(
        r'\(\s*Table::(Golden|Tensor)\("([^"]*)"\)\s*,\s*"([0-9a-f]{64})"\s*,?\s*\)')
    body = _body(block_text)
    tables = [(kind.lower(), name, digest) for kind, name, digest in pattern.findall(body)]
    residue = pattern.sub("", body)
    if re.search(r"[^\[\],\s]", residue):
        raise Failure("const PACKAGE: unrecognized text after the table entries: %r"
                      % residue.strip()[:120])
    if len(tables) != int(found.group(1)):
        raise Failure("const PACKAGE: declares %s tables, parsed %d"
                      % (found.group(1), len(tables)))
    identities = ["golden:%s" % name if kind == "golden" else name
                  for kind, name, _ in tables]
    if len(set(identities)) != len(identities):
        raise Failure("const PACKAGE: two tables share an identity")
    return tables


def ranges(philox: dict) -> list[tuple[int, str, int, int, int]]:
    """Every sampled range, group-major: `(base seed, tensor id, start, attempt,
    indices)`."""
    return [(base, tid, start, attempt, philox["indices"])
            for base, tid in philox["groups"]
            for start, attempt in philox["draws"]]


def philox_identity(base: int, tid: str, start: int, attempt: int) -> str:
    return "base=%d|tensor=%s|start=%d|attempt=%d" % (
        int(base), tid, int(start), int(attempt))


def philox_message(words) -> bytes:
    """The words of a range as the digest's message: `n` rows of four `u64`,
    each little-endian (32 bytes per row).  Accepts a `(n, 4)` array or list,
    or a flat sequence whose length is a multiple of four."""
    rows = list(words)
    if not rows:
        return b""
    if not hasattr(rows[0], "__iter__"):
        flat = [int(word) for word in rows]
        if len(flat) % 4:
            raise Failure("philox_message: %d words is not a multiple of 4" % len(flat))
        return struct.pack("<%dQ" % len(flat), *flat)
    flat = []
    for row in rows:
        values = list(row)
        if len(values) != 4:
            raise Failure("philox_message: a row has %d words, not 4" % len(values))
        flat.extend(int(word) for word in values)
    return struct.pack("<%dQ" % len(flat), *flat)


def _scope_parts(spec, effective_zero_frac: float, floor_exp: float):
    """The digest message of one scope table and its coverage counts."""
    message = bytearray([1 if bool(spec.real_only) else 0])
    for value in (spec.imag_weight, spec.floor_zero_mass, effective_zero_frac):
        message.extend(struct.pack("<d", float(value)))
    all_zero = bool(spec.all_zero)
    message.append(1 if all_zero else 0)
    counts = {"scalars": 4, "mass_below": 0, "slopes": 0, "probes": 0, "none": 0}
    if all_zero:
        if spec.quantile_log2 is not None or spec.slope is not None:
            raise Failure("an all-zero scope table has quantiles or a slope")
        counts["none"] = 2
        return bytes(message), counts
    if spec.quantile_log2 is None or spec.slope is None:
        raise Failure("a scope table with quantiles has no quantile_log2 or no slope")
    q = [float(level) for level in spec.quantile_log2]
    for level in (float(floor_exp), 0.0, q[0] - 1.0, q[-1]):
        message.extend(struct.pack("<d", float(spec.mass_below(level))))
        counts["mass_below"] += 1
    for value in spec.slope:
        message.extend(struct.pack("<d", float(value)))
        counts["slopes"] += 1
    for left, right in zip(q, q[1:]):
        message.extend(struct.pack("<d", float(spec.mass_below((left + right) / 2.0))))
        counts["probes"] += 1
    return bytes(message), counts


def scope_message(spec, effective_zero_frac: float, floor_exp: float) -> tuple[bytes, int]:
    """The derived numbers of one table as the digest's message, and how many
    numbers were compared: the 4 scalars, plus the 4 `mass_below` values, 20
    slopes and 20 midpoint probes of a table with quantiles (48); an all-zero
    table compares its 4 scalars and two `None`s and its message is 26 bytes."""
    message, counts = _scope_parts(spec, effective_zero_frac, floor_exp)
    return message, counts["scalars"] + counts["mass_below"] + counts["slopes"] + counts["probes"]


def vendored_revision() -> dict:
    """The identity the package must have: the vendored golden fixture and
    generator contract bytes, and the manifest's SHA-256 as the static corpus
    pins it."""
    golden = (VENDORED / GOLDEN).read_bytes()
    contract = (VENDORED / CONTRACT).read_bytes()
    static = STATIC_RS.read_text(encoding="utf-8")
    found = re.search(r'CORPUS_SOURCE_SHA256\s*:\s*&str\s*=\s*"([0-9a-f]{64})"', static)
    if not found:
        raise Failure("%s does not state CORPUS_SOURCE_SHA256" % STATIC_RS)
    return {"golden": golden, "contract": contract, "manifest_sha256": found.group(1)}


def _package_tables(package: Path) -> tuple[dict, dict]:
    """The package's golden fixture and manifest, after checking its identity
    against the vendored revision."""
    revision = vendored_revision()
    paths = {name: package / name for name in (GOLDEN, CONTRACT, MANIFEST)}
    for name, path in paths.items():
        if not path.is_file():
            raise Failure("the package has no %s at %s" % (name, package))
    golden_bytes = paths[GOLDEN].read_bytes()
    if golden_bytes != revision["golden"]:
        raise Failure("the package's %s is not the vendored one (sha256 %s)"
                      % (GOLDEN, hashlib.sha256(golden_bytes).hexdigest()))
    contract_bytes = paths[CONTRACT].read_bytes()
    if contract_bytes != revision["contract"]:
        raise Failure("the package's %s is not the vendored one (sha256 %s)"
                      % (CONTRACT, hashlib.sha256(contract_bytes).hexdigest()))
    manifest_bytes = paths[MANIFEST].read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_sha != revision["manifest_sha256"]:
        raise Failure("the package's %s hashes to %s, not the static corpus's "
                      "CORPUS_SOURCE_SHA256 %s" % (MANIFEST, manifest_sha,
                                                  revision["manifest_sha256"]))
    return json.loads(golden_bytes.decode("utf-8")), json.loads(manifest_bytes.decode("utf-8"))


def _evaluate(package: Path, philox: dict, tables: list) -> tuple[list, dict]:
    """Every digest the package gives for the Rust tables, and the counts of
    what was hashed: entries are `(identity, bytes, digest)` with the philox
    ranges first (group-major) and the scope tables after (in table order)."""
    golden, manifest = _package_tables(package)
    sys.path.insert(0, str(package))
    import rng  # noqa: E402  (the package is imported from where it is)
    import scope  # noqa: E402

    entries = []
    stats = {"ranges": 0, "indices": 0, "words": 0, "tables": 0, "all_zero": 0,
             "compared": 0, "none": 0, "mass_below": 0, "slopes": 0, "probes": 0}
    for base, tid, start, attempt, count in ranges(philox):
        key = rng.tensor_key(int(base), tid)
        indices = [(int(start) + i) % 2**64 for i in range(int(count))]
        message = philox_message(rng.words_at(key, indices, int(attempt)))
        entries.append((philox_identity(base, tid, start, attempt), len(message),
                        hashlib.sha256(message).hexdigest()))
        stats["ranges"] += 1
        stats["indices"] += len(indices)
        stats["words"] += len(message) // 8
    for kind, name, _ in tables:
        if kind == "golden":
            raw = golden["tables"][name]
            identity = "golden:%s" % name
        elif kind == "tensor":
            raw = manifest["tensors"][name]["scope"]
            identity = name
        else:
            raise Failure("unknown table kind %r" % kind)
        spec = scope.ScopeSpec(raw)
        message, counts = _scope_parts(spec, scope.effective_zero_frac(spec), scope.FLOOR_EXP)
        entries.append((identity, len(message), hashlib.sha256(message).hexdigest()))
        stats["tables"] += 1
        stats["all_zero"] += 1 if bool(spec.all_zero) else 0
        stats["compared"] += (counts["scalars"] + counts["mass_below"]
                              + counts["slopes"] + counts["probes"])
        stats["none"] += counts["none"]
        stats["mass_below"] += counts["mass_below"]
        stats["slopes"] += counts["slopes"]
        stats["probes"] += counts["probes"]
    return entries, stats


def package_digests(package: Path, philox: dict, tables: list) -> list[tuple[str, int, str]]:
    """The package's digests for the Rust tables as `(identity, bytes, digest)`,
    in the order the tables hold ranges and tables."""
    entries, _ = _evaluate(package, philox, tables)
    return entries


def mismatches(named: list, computed: list) -> list[str]:
    """One message per identity whose digest differs, or that one side names
    and the other does not; empty when every identity agrees."""
    by_identity = {identity: digest for identity, digest in computed}
    problems = []
    seen = set()
    for identity, wanted in named:
        seen.add(identity)
        got = by_identity.get(identity)
        if got is None:
            problems.append("%s: the Rust table names it, the package gives nothing" % identity)
        elif wanted != got:
            problems.append("%s: the Rust table holds %s, the package gives %s"
                            % (identity, wanted, got))
    for identity, got in computed:
        if identity not in seen:
            problems.append("%s: the package gives %s, the Rust table names nothing"
                            % (identity, got))
    return problems


def rewrite(text: str, decl: str, digests: list[str]) -> str:
    """`text` with the quoted 64-digit hex literals of the `decl` block
    replaced, in order, by `digests`; every other byte is kept."""
    for digest in digests:
        if not DIGEST.fullmatch(digest):
            raise Failure("rewrite: %r is not a 64-digit hex digest" % digest)
    start, end = _block_span(text, decl)
    segment = text[start:end]
    found = list(QUOTED_DIGEST.finditer(segment))
    if len(found) != len(digests):
        raise Failure("%s: %d digest literals, %d digests to write"
                      % (decl, len(found), len(digests)))
    pieces = []
    pos = 0
    for match, digest in zip(found, digests):
        pieces.append(segment[pos:match.start()])
        pieces.append('"%s"' % digest)
        pos = match.end()
    pieces.append(segment[pos:])
    return text[:start] + "".join(pieces) + text[end:]


def _write_tsv(path: Path, entries: list) -> None:
    path.write_text("".join("%s\t%d\t%s\n" % (digest, nbytes, identity)
                            for identity, nbytes, digest in entries), encoding="utf-8")


def _ok_line(stats: dict) -> str:
    return ("ok: %d ranges, %d indices, %d words; %d tables (%d all-zero), %d compared "
            "numbers, %d None; %d mass-below probes, %d slopes, %d midpoint probes; the "
            "package is the vendored revision"
            % (stats["ranges"], stats["indices"], stats["words"], stats["tables"],
               stats["all_zero"], stats["compared"], stats["none"], stats["mass_below"],
               stats["slopes"], stats["probes"]))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="verify the digests in the Rust tables (the default)")
    mode.add_argument("--update", action="store_true",
                      help="rewrite the digest literals in the Rust tables from the package")
    parser.add_argument("--package", help="the package directory (default: ../tcontract-qcbench/%s, "
                        "or $ZQCBENCH_CORPUS/%s)" % (SOURCE_DIR, SOURCE_DIR))
    parser.add_argument("--output", type=Path, help="write the package's digests as a TSV")
    parser.add_argument("--philox-rs", type=Path, help="the philox test file (default: %s)" % PHILOX_RS)
    parser.add_argument("--scope-rs", type=Path, help="the scope test file (default: %s)" % SCOPE_RS)
    args = parser.parse_args(argv)
    if args.package:
        package = Path(args.package)
    else:
        named = os.environ.get("ZQCBENCH_CORPUS")
        corpus = Path(named) if named else REPO.parent / "tcontract-qcbench"
        package = corpus / SOURCE_DIR
    philox_path = args.philox_rs or PHILOX_RS
    scope_path = args.scope_rs or SCOPE_RS
    checking = args.check or (not args.update and args.output is None)
    try:
        philox_text = philox_path.read_text(encoding="utf-8")
        scope_text = scope_path.read_text(encoding="utf-8")
        philox = read_philox(philox_text)
        tables = read_scope(scope_text)
        entries, stats = _evaluate(package, philox, tables)
        if args.update:
            philox_digests = [digest for _, _, digest in entries[:stats["ranges"]]]
            scope_digests = [digest for _, _, digest in entries[stats["ranges"]:]]
            new_philox = rewrite(philox_text, "const DIGESTS:", philox_digests)
            new_scope = rewrite(scope_text, "const PACKAGE:", scope_digests)
            philox_path.write_text(new_philox, encoding="utf-8")
            scope_path.write_text(new_scope, encoding="utf-8")
            if args.output:
                _write_tsv(args.output, entries)
            print("updated %s and %s: %d ranges, %d tables"
                  % (philox_path, scope_path, stats["ranges"], stats["tables"]))
            return 0
        if checking:
            named = []
            for group, (base, tid) in enumerate(philox["groups"]):
                for draw, (start, attempt) in enumerate(philox["draws"]):
                    named.append((philox_identity(base, tid, start, attempt),
                                  philox["digests"][group][draw]))
            for kind, name, digest in tables:
                named.append(("golden:%s" % name if kind == "golden" else name, digest))
            computed = [(identity, digest) for identity, _, digest in entries]
            problems = mismatches(named, computed)
            if problems:
                for problem in problems:
                    print("error: %s" % problem, file=sys.stderr)
                return 1
            if args.output:
                _write_tsv(args.output, entries)
            print(_ok_line(stats))
            return 0
        _write_tsv(args.output, entries)
        print("wrote %s: %d ranges, %d tables" % (args.output, stats["ranges"], stats["tables"]))
        return 0
    except (Failure, ImportError, OSError, ValueError, KeyError, TypeError, IndexError,
            AttributeError, struct.error) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
