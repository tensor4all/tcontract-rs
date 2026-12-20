#!/usr/bin/env python3
"""Check or refresh the vendored ZQCBench seed package against its corpus repository.

`benchmarks/benchmarks/zqcbench/seed/` holds verbatim copies of two files of
the corpus repository (tcontract-qcbench): the golden fixture and the
generator contract; its README records the source commit and the SHA-256 of
each file, the call realizations' included -- the record is the corpus's to
keep and is not vendored here (the tests read it from a checkout through
ZQCBENCH_CALL_REALIZATIONS). The runtime manifest is NOT vendored as JSON:
`benchmarks/src/seed/static_corpus.rs` is generated from it, as reviewed Rust
source. The corpus keeps the provenance evidence; the harness vendors none of
it. This script keeps the copies in step mechanically:

    zqcbench_seed_sync.py --check                  # vendored files == README pins
                                                   # == the bytes of the pinned commit
                                                   # static_corpus.rs == what the pinned
                                                   #   commit's manifest generates
    zqcbench_seed_sync.py --update --commit SHA    # copy the vendored files from SHA,
                                                   #   regenerate static_corpus.rs,
                                                   #   rewrite README

The corpus checkout is the sibling directory `../tcontract-qcbench` unless
`--corpus DIR` or `ZQCBENCH_CORPUS` names it. `--check` passes without one and
then verifies the pins alone (refusing a vendored record); with one, it also
compares the pinned blobs with the checkout's and reports when the checkout's
HEAD has moved past the pinned commit (a stale baseline is not an error).

Exit status: 0 in order, 1 out of order or the copy cannot be made, 2 usage.
Standard library only; `git` must be on PATH for everything but the pins.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

FILES = (
    "golden_generator.json",
    "call_realizations.json",
    "generator_contract.json",
)
# Bound but not vendored: the corpus keeps the Rule 2A record, and the tests
# read it from a checkout (ZQCBENCH_CALL_REALIZATIONS).
RECORD = "call_realizations.json"
VENDORED = tuple(name for name in FILES if name != RECORD)
SOURCE_DIR = "corpus/seed_generator"
SOURCE_MANIFEST = "zqcbench_seed_manifest.json"
STATIC_RS = Path("benchmarks/src/seed/static_corpus.rs")
REPO = Path(__file__).resolve().parents[2]
SEED_DIR = REPO / "benchmarks" / "benchmarks" / "zqcbench" / "seed"
COMMIT_LINE = re.compile(r"at commit `([0-9a-f]{40})`")
DIGEST = re.compile(r"[0-9a-f]{64}")


class Failure(Exception):
    """The script cannot do what was asked; the message is the whole output."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pins(readme: str) -> dict[str, str]:
    """The `sha256  file` lines of the README: file name -> digest."""
    out: dict[str, str] = {}
    for line in readme.splitlines():
        digest, sep, name = line.partition("  ")
        if sep and DIGEST.fullmatch(digest):
            out[name] = digest
    return out


def pinned_commit(readme: str) -> str:
    found = COMMIT_LINE.search(readme)
    if not found:
        raise Failure("the README does not name a 40-digit source commit")
    return found.group(1)


def git(repo: Path, *args: str) -> bytes:
    run = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=False)
    if run.returncode != 0:
        raise Failure(
            "git -C %s %s failed:\n%s"
            % (repo, " ".join(args), run.stderr.decode(errors="replace").strip())
        )
    return run.stdout


def blob_at(corpus: Path, commit: str, name: str) -> bytes:
    return git(corpus, "show", "%s:%s/%s" % (commit, SOURCE_DIR, name))


def source_manifest_at(corpus: Path, commit: str) -> bytes:
    """The corpus's runtime manifest at `commit`: the development source the
    static corpus is generated from."""
    return git(corpus, "show", "%s:%s/%s" % (commit, SOURCE_DIR, SOURCE_MANIFEST))


def check(seed_dir: Path, corpus: Path | None, static_path: Path | None = None) -> list[str]:
    """Everything that is out of order; empty when the copies are the pinned bytes."""
    readme = (seed_dir / "README.md").read_text(encoding="utf-8")
    problems: list[str] = []
    try:
        commit = pinned_commit(readme)
    except Failure as exc:
        return [str(exc)]
    recorded = pins(readme)
    if sorted(recorded) != sorted(FILES):
        problems.append("the README pins %s, not %s" % (sorted(recorded), list(FILES)))
    # The record is the corpus's to keep and is not vendored here; a copy left in
    # the seed directory is refused with or without a corpus checkout (before the
    # early return below).
    if (seed_dir / RECORD).exists():
        problems.append("%s is the corpus's to keep and is not vendored here; the tests read it "
                        "from a checkout through ZQCBENCH_CALL_REALIZATIONS" % RECORD)
    for name in VENDORED:
        path = seed_dir / name
        if not path.is_file():
            problems.append("%s is not vendored" % name)
        elif name in recorded and sha256(path) != recorded[name]:
            problems.append("%s differs from the README pin %s" % (name, recorded[name]))
    if corpus is None or problems:
        return problems
    for name in FILES:
        digest = recorded.get(name)
        if digest is None:
            continue  # the pin set above already reported it
        if hashlib.sha256(blob_at(corpus, commit, name)).hexdigest() != digest:
            problems.append("%s is not the file of commit %s" % (name, commit))
    # The static corpus: exactly what the pinned commit's manifest generates.
    static_path = static_path or REPO / STATIC_RS
    if not static_path.is_file():
        problems.append("%s is missing; run --update to generate it" % STATIC_RS)
    else:
        generated = rustfmt_normalize(static_rust(commit, source_manifest_at(corpus, commit)))
        if static_path.read_text(encoding="utf-8") != generated:
            problems.append("%s is not what the manifest of commit %s generates; run "
                            "--update to regenerate it" % (STATIC_RS, commit))
    return problems


def moved_on(seed_dir: Path, corpus: Path) -> str | None:
    """How the corpus checkout stands to the pinned commit; None when it is at it."""
    readme = (seed_dir / "README.md").read_text(encoding="utf-8")
    commit = pinned_commit(readme)
    head = git(corpus, "rev-parse", "HEAD").decode().strip()
    if head == commit:
        return None
    ancestor = subprocess.run(
        ["git", "-C", str(corpus), "merge-base", "--is-ancestor", commit, "HEAD"],
        capture_output=True,
        check=False,
    )
    where = "contains" if ancestor.returncode == 0 else "does not contain"
    changed = git(
        corpus, "diff", "--name-only", commit, "HEAD", "--", *["%s/%s" % (SOURCE_DIR, n) for n in FILES]
    ).decode().split()
    return "corpus HEAD %s (%s the pinned commit %s); seed files changed since the pin: %s" % (
        head[:12], where, commit[:12], [Path(c).name for c in changed] or "none")


def update(seed_dir: Path, corpus: Path, commit: str, static_path: Path | None = None) -> None:
    """Copy the vendored files from `commit` and rewrite the README's commit and pins.

    A file the README does not pin yet is pinned after the last pinned line;
    a pin of a file the harness no longer vendors is removed (the corpus
    owns the provenance evidence); a README that pins none is refused, since
    where the pins belong is then not this script's to say.  The record is
    pinned but not copied (the corpus keeps it), and a copy left in the seed
    directory is refused by --check.
    """
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise Failure("--commit takes a full 40-digit commit id")
    readme_path = seed_dir / "README.md"
    blobs = {name: blob_at(corpus, commit, name) for name in FILES}
    for name in VENDORED:
        (seed_dir / name).write_bytes(blobs[name])
    lines = []
    pinned_at = None
    for line in readme_path.read_text(encoding="utf-8").splitlines():
        digest, sep, name = line.partition("  ")
        if sep and name in blobs and DIGEST.fullmatch(digest):
            pinned_at = len(lines)
            line = "%s  %s" % (hashlib.sha256(blobs[name]).hexdigest(), name)
        elif sep and DIGEST.fullmatch(digest):
            continue  # a pin of a file outside FILES: stale, dropped
        else:
            line = COMMIT_LINE.sub("at commit `%s`" % commit, line)
        lines.append(line)
    if pinned_at is None:
        raise Failure("the README pins none of %s: add their `sha256  file` lines first" % ", ".join(FILES))
    pinned = set(pins("\n".join(lines)))
    for name in FILES:
        if name not in pinned:
            pinned_at += 1
            lines.insert(pinned_at, "%s  %s" % (hashlib.sha256(blobs[name]).hexdigest(), name))
    readme_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # The static corpus from the same commit's manifest, rustfmt-clean.
    static_path = static_path or REPO / STATIC_RS
    static_path.parent.mkdir(parents=True, exist_ok=True)
    static_path.write_text(
        rustfmt_normalize(static_rust(commit, source_manifest_at(corpus, commit))),
        encoding="utf-8")


# ----------------------------------------------------------- static Rust corpus --

def _bits(value: float) -> str:
    """A float's exact IEEE-754 double bits, as a Rust hexadecimal literal."""
    return "0x%016x" % struct.unpack("<Q", struct.pack("<d", value))[0]


def _rust_str(text: str) -> str:
    out = text.replace("\\", "\\\\").replace('"', '\\"')
    return '"%s"' % out


def _expr_rust(expr) -> str:
    """An index expression as a Rust `SpecExpr` literal: the stored JSON's
    shapes, `["K", a, b, c]` and names, verbatim."""
    if isinstance(expr, list):
        parts = ", ".join(_expr_rust(part) for part in expr)
        return "K(&[%s])" % parts
    return "Name(%s)" % _rust_str(expr)


def _read_rust(read: dict, indent: int) -> list[str]:
    """A read's fields at `indent` spaces (`S::SpecRead {` sits 4 less)."""
    pad = " " * indent
    momenta = ", ".join(_expr_rust(e) for e in read["momenta"])
    return [
        "%stensor: %s," % (pad, _rust_str(read["tensor"])),
        "%sconj: %s," % (pad, "true" if read["conj"] else "false"),
        "%smomenta: &[%s]," % (pad, momenta),
        "%saxes: %s," % (pad, _rust_str(read["axes"])),
    ]


def _realization_rust(realization: dict) -> list[str]:
    """A realization as `Some(S::SpecRealization::…` at the row field's
    position (8 spaces), in rustfmt's layout."""
    if "plan_only" in realization["status"]:
        out = [
            "Some(S::SpecRealization::PlanOnly {",
            "            metadata: &[%s]," % ", ".join(
                _rust_str(n) for n in realization["metadata"]),
            "            reason: %s," % _rust_str(realization["reason"]),
            "            sites: &[",
        ]
        for site in realization["sites"]:
            equation = ("Some(%s)" % _rust_str(site["equation"])
                        if site.get("equation") else "None")
            metadata = ", ".join(_rust_str(n) for n in site["metadata"])
            out.append("                S::SpecSite {")
            out.append("                    equation: %s," % equation)
            out.append("                    metadata: &[%s]," % metadata)
            out.append("                    a: S::SpecRead {")
            out.extend(_read_rust(site["A"], 24))
            out.append("                    },")
            out.append("                    b: S::SpecRead {")
            out.extend(_read_rust(site["B"], 24))
            out.append("                    },")
            out.append("                },")
        out.append("            ],")
        out.append("        }),")
        return out
    kc = ("Some(&%s)" % _expr_rust(realization["kc"])
          if realization.get("kc") is not None else "None")
    out = [
        "Some(S::SpecRealization::Realized {",
        "            metadata: &[%s]," % ", ".join(
            _rust_str(n) for n in realization["metadata"]),
        "            r#loop: %s," % _rust_str(realization["loop"]),
        "            coefficient: %s," % _rust_str(realization["coefficient"]),
        "            a: S::SpecRead {",
        *_read_rust(realization["A"], 16),
        "            },",
        "            b: S::SpecRead {",
        *_read_rust(realization["B"], 16),
        "            },",
        "            alias: %s," % ("true" if realization["alias"] else "false"),
        "            kc: %s," % kc,
        "        }),",
    ]
    return out


def _quantiles_rust(scope: dict) -> str:
    quantiles = scope.get("abs_quantiles_log2")
    if quantiles is None:
        return "None"
    bits = "\n".join("            %s," % _bits(value) for value in quantiles)
    return "Some(&[\n%s\n        ])" % bits


def _scope_key(scope: dict) -> tuple:
    """A scope's full bit pattern, as the Rust literals carry it: what two
    tensors must share to share one table -- zero_frac, im_frac, exactly_real
    and every quantile (`-0.0` and `0.0` are different bits)."""
    quantiles = scope.get("abs_quantiles_log2")
    return (
        _bits(scope["zero_frac"]),
        _bits(scope["im_frac"]),
        bool(scope["exactly_real"]),
        None if quantiles is None else tuple(_bits(value) for value in quantiles),
    )


def _scope_rust(scope: dict) -> list[str]:
    """A scope table as `S::SpecScope {` (4 spaces), in rustfmt's layout."""
    return [
        "    S::SpecScope {",
        "        zero_bits: %s," % _bits(scope["zero_frac"]),
        "        im_bits: %s," % _bits(scope["im_frac"]),
        "        exactly_real: %s," % ("true" if scope["exactly_real"] else "false"),
        "        quantiles: %s," % _quantiles_rust(scope),
        "    },"]


def _tensor_rust(tid: str, tensor: dict, scope: int) -> list[str]:
    labels = ("Some(%s)" % _rust_str(tensor["labels"])
              if tensor.get("labels") is not None else "None")
    domains = ("Some(%s)" % _rust_str(tensor["index_domains"])
               if tensor.get("index_domains") is not None else "None")
    storage = ("Some(%s)" % _rust_str(tensor["storage_dtype"])
               if tensor.get("storage_dtype") is not None else "None")
    extents = ", ".join(str(extent) for extent in tensor.get("extents", []))
    return [
        "    S::TensorSpec {",
        "        id: %s," % _rust_str(tid),
        "        labels: %s," % labels,
        "        domains: %s," % domains,
        "        extents: &[%s]," % extents,
        "        storage: %s," % storage,
        "        scope: %d," % scope,
        "    },"]


def static_rust(commit: str, source: bytes) -> str:
    """The checked-in static corpus as reviewed Rust source, from the corpus's
    runtime manifest at `commit`: every tensor and row, every scope table
    deduplicated by its exact bit pattern and numbered by first use, every
    scope float as exact `f64` bits, nothing the runtime derives."""
    manifest = json.loads(source)
    out = [
        "//! The ZQCBench seed corpus, generated: the runtime contract the harness",
        "//! compiles in, as static reviewed Rust. GENERATED by",
        "//! benchmarks/scripts/zqcbench_seed_sync.py --update from the corpus",
        "//! repository's runtime manifest; do not edit by hand, and do not vendor",
        "//! the JSON: a change to the corpus is a new commit there and a",
        "//! regenerated copy of this file.",
        "//!",
        "//! Source: corpus commit %s;" % commit,
        "//! source manifest SHA-256 %s;" % hashlib.sha256(source).hexdigest(),
        "//! the provenance evidence and the anchor bundle stay in the corpus",
        "//! repository, which alone owns them.  Every scope float is the exact",
        "//! IEEE-754 double of the source (`f64::from_bits` of these bits), and",
        "//! the derived numbers (extents, bytes, GEMM sides) are computed, not",
        "//! stored.",
        "",
        "use super::manifest as S;",
        "use super::manifest::SpecExpr::{K, Name};",
        "use super::manifest::View;",
        "",
        "/// The corpus commit this corpus was generated from.",
        "pub const CORPUS_SOURCE_COMMIT: &str = %s;" % _rust_str(commit),
        "",
        "/// The SHA-256 of the source manifest's bytes: the fingerprint a",
        "/// reference-vector file must name to be compared with this corpus.",
        "pub const CORPUS_SOURCE_SHA256: &str = %s;"
        % _rust_str(hashlib.sha256(source).hexdigest()),
        "",
        "/// The default base seed.",
        "pub const BASE_SEED_DEFAULT: u64 = %d;" % manifest["base_seed_default"],
        "",
        "// ---- the reference mesh ------------------------------------------------",
        "",
        "pub const MOMENTUM_DOMAIN: &str = %s;" % _rust_str(manifest["momentum"]["domain"]),
        "pub const MOMENTUM_NK: usize = %d;" % manifest["momentum"]["nk"],
        "pub const MOMENTUM_MESH: &[usize] = &[%s];"
        % ", ".join(str(n) for n in manifest["momentum"]["mesh"]),
        "pub const MOMENTUM_GAMMA_INDEX: usize = %d;" % manifest["momentum"]["gamma_index"],
        "",
        "/// The binding of the executable Rule 2A contract to the record that",
        "/// accepted it: names, schema and digest only -- the record's bytes are",
        "/// test fixtures, not runtime data.",
        "pub const MOMENTUM_RECORD: S::RecordBindingSpec = S::RecordBindingSpec {",
        "    file: %s," % _rust_str(manifest["momentum"]["record"]["file"]),
        "    schema: %s," % _rust_str(manifest["momentum"]["record"]["schema"]),
        "    sha256: %s," % _rust_str(manifest["momentum"]["record"]["sha256"]),
        "};",
        "",
        "// ---- the shared tensor registry ---------------------------------------",
        "",
        "pub const SYSTEMS: &[S::SystemSpec] = &[",
    ]
    for system, raw in manifest["systems"].items():
        extents = ", ".join(
            "(%s, %d)" % (_rust_str(domain), extent)
            for domain, extent in raw["extents"].items())
        out.append("    (%s, &[%s])," % (_rust_str(system), extents))
    out.append("];")
    # The scope tables, deduplicated by their exact bits and numbered by first
    # use: a tensor names its table's position.  Only the table is shared: a
    # tensor's stream is keyed by its own id.
    tables: dict[tuple, dict] = {}
    positions: dict[tuple, int] = {}
    for tid, tensor in manifest["tensors"].items():
        key = _scope_key(tensor["scope"])
        if key not in tables:
            tables[key] = {"scope": tensor["scope"], "tensors": []}
            positions[key] = len(tables) - 1
        tables[key]["tensors"].append(tid)
    out += [
        "",
        "// ---- the scope tables -------------------------------------------------",
        "/// The scope tables of the registry, deduplicated: %d tables for %d"
        % (len(tables), len(manifest["tensors"])),
        "/// tensors, numbered by first use.  A tensor whose four generator inputs",
        "/// are the bits of another's names the same table.  A table is shared,",
        "/// never a stream: a tensor's seed is keyed by its own id.",
        "pub const SCOPES: &[S::SpecScope] = &[",
    ]
    for table in tables.values():
        lines = _scope_rust(table["scope"])
        if len(table["tensors"]) > 1:
            lines[0] += "  // shared: %s" % ", ".join(table["tensors"])
        out.extend(lines)
    out.append("];")
    out.append("")
    out.append("pub const TENSORS: &[S::TensorSpec] = &[")
    for tid, tensor in manifest["tensors"].items():
        out.extend(_tensor_rust(tid, tensor, positions[_scope_key(tensor["scope"])]))
    out.append("];")
    out.append("")
    out.append("pub const ROWS: &[S::RowSpec] = &[")
    for row in manifest["rows"]:
        operands = []
        for role in ("A", "B", "C"):
            operand = row["operands"].get(role)
            if operand is None:
                operands.append("None")
            else:
                view = "Some(View::Conj)" if operand.get("view") == "conj" else "None"
                operands.append("Some(S::SpecOperand { tensor: %s, view: %s })"
                                % (_rust_str(operand["tensor"]), view))
        corpus, case = row["corpus"], row["case"]
        if not corpus or not case or "/" in corpus or "/" in case:
            raise Failure(
                "row %r/%r: `corpus/case` must be two non-empty parts with no `/`"
                % (corpus, case))
        out.append("    S::RowSpec {")
        out.append("        name: %s," % _rust_str("%s/%s" % (corpus, case)))
        out.append("        equation: %s," % _rust_str(row["equation"]))
        out.append("        domains: %s," % _rust_str(row["index_domains"]))
        out.append("        tier: %d," % row["tier"])
        out.append("        operands: [%s]," % ", ".join(operands))
        realization = row.get("realization")
        if realization is None:
            out.append("        realization: None,")
        else:
            out.append("        realization: "
                       + "\n".join(_realization_rust(realization)))
        out.append("    },")
    out.append("];")
    return "\n".join(out) + "\n"


def rustfmt_normalize(text: str) -> str:
    """The generated source as `rustfmt` writes it, so the checked-in file is
    rustfmt-clean and the regeneration check compares like with like.  Without
    `rustfmt` on PATH, the text is used as generated."""
    try:
        run = subprocess.run(["rustfmt", "--edition", "2021", "--emit", "stdout"],
                             input=text.encode(), capture_output=True, check=False)
    except FileNotFoundError:
        return text
    if run.returncode != 0:
        raise Failure("rustfmt refused the generated source:\n%s"
                      % run.stderr.decode(errors="replace")[:2000])
    return run.stdout.decode()


def main(argv: list[str], seed_dir: Path = SEED_DIR) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify the pins (the default)")
    mode.add_argument("--update", action="store_true", help="copy from --commit, rewrite the README")
    parser.add_argument("--corpus", help="corpus repository (default: ../tcontract-qcbench, or $ZQCBENCH_CORPUS)")
    parser.add_argument("--commit", help="the commit --update copies from")
    args = parser.parse_args(argv)
    named = args.corpus or os.environ.get("ZQCBENCH_CORPUS")
    corpus = Path(named) if named else REPO.parent / "tcontract-qcbench"
    if not (corpus / ".git").exists():
        if named or args.update:
            parser.error("no corpus repository at %s" % corpus)
        print("note: no corpus checkout at %s; checked the pins only" % corpus)
        corpus = None
    try:
        if args.update:
            if not args.commit:
                parser.error("--update needs --commit")
            update(seed_dir, corpus, args.commit)
            print("updated %s; review the diff of %s" % (", ".join(FILES), seed_dir))
            print("note: the commit the README quotes is prose: check its quoted subject")
            return 0
        problems = check(seed_dir, corpus)
        for problem in problems:
            print("error: %s" % problem, file=sys.stderr)
        if problems:
            return 1
        print("ok: %s are the pinned files" % ", ".join(FILES))
        if corpus is not None:
            note = moved_on(seed_dir, corpus)
            if note:
                print("note: %s" % note)
        return 0
    except Failure as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
