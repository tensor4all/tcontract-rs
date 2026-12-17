#!/usr/bin/env python3
"""Check or refresh the vendored ZQCBench seed package against its corpus repository.

`benchmarks/benchmarks/zqcbench/seed/` holds verbatim copies of four files of
the corpus repository (tcontract-qcbench): the runtime manifest, the golden
fixture, the call realizations and the generator contract; its README records
the source commit and the SHA-256 of each file. The corpus keeps the
provenance evidence; the harness vendors none of it. This script keeps the
copies in step mechanically:

    zqcbench_seed_sync.py --check                  # vendored files == README pins
                                                   # == the bytes of the pinned commit
    zqcbench_seed_sync.py --update --commit SHA    # copy the files from SHA, rewrite README

The corpus checkout is the sibling directory `../tcontract-qcbench` unless
`--corpus DIR` or `ZQCBENCH_CORPUS` names it. `--check` passes without one and
then verifies the pins alone; with one, it also reports when the checkout's HEAD
has moved past the pinned commit (a stale baseline is not an error).

Exit status: 0 in order, 1 out of order or the copy cannot be made, 2 usage.
Standard library only; `git` must be on PATH for everything but the pins.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

FILES = (
    "zqcbench_seed_manifest.json",
    "golden_generator.json",
    "call_realizations.json",
    "generator_contract.json",
)
SOURCE_DIR = "corpus/seed_generator"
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


def check(seed_dir: Path, corpus: Path | None) -> list[str]:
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
    for name in FILES:
        path = seed_dir / name
        if not path.is_file():
            problems.append("%s is not vendored" % name)
        elif name in recorded and sha256(path) != recorded[name]:
            problems.append("%s differs from the README pin %s" % (name, recorded[name]))
    if corpus is None or problems:
        return problems
    for name in FILES:
        if blob_at(corpus, commit, name) != (seed_dir / name).read_bytes():
            problems.append("%s is not the file of commit %s" % (name, commit))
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


def update(seed_dir: Path, corpus: Path, commit: str) -> None:
    """Copy the files from `commit` and rewrite the README's commit and pins.

    A file the README does not pin yet is pinned after the last pinned line;
    a pin of a file the harness no longer vendors is removed (the corpus
    owns the provenance evidence); a README that pins none is refused, since
    where the pins belong is then not this script's to say.
    """
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise Failure("--commit takes a full 40-digit commit id")
    readme_path = seed_dir / "README.md"
    blobs = {name: blob_at(corpus, commit, name) for name in FILES}
    for name, blob in blobs.items():
        (seed_dir / name).write_bytes(blob)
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
