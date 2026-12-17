#!/usr/bin/env python3
"""Tests for zqcbench_seed_sync.py against a synthetic corpus repository."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import subprocess
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "zqcbench_seed_sync", Path(__file__).with_name("zqcbench_seed_sync.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

MANIFEST, GOLDEN, RECORD, CONTRACT = m.FILES
README = (
    "# vendored\n"
    "\n"
    "copied verbatim at commit `%s`\n"
    "<https://example.invalid/tcontract-qcbench>.\n"
    "\n"
    "```\n"
    "%s  %s\n"
    "%s  %s\n"
    "%s  %s\n"
    "%s  %s\n"
    "```\n"
)
# What the four files hold: the manifest, the golden fixture, the record and
# the generator contract.
A, B, C = b'{"a": 1}\n', b'{"b": 2}\n', b'{"a": 3}\n'
D, E = b'{"c": 4}\n', b'{"c": 5}\n'
F = b'{"d": 6}\n'


def sha(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def git(repo: Path, *args: str) -> bytes:
    run = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@invalid", *args],
        capture_output=True,
        check=True,
    )
    return run.stdout


def commit_files(repo: Path, manifest: bytes, golden: bytes, record: bytes, message: str,
                 contract: bytes = F) -> str:
    (repo / m.SOURCE_DIR).mkdir(parents=True, exist_ok=True)
    for name, blob in ((MANIFEST, manifest), (GOLDEN, golden), (RECORD, record),
                       (CONTRACT, contract)):
        (repo / m.SOURCE_DIR / name).write_bytes(blob)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return git(repo, "rev-parse", "HEAD").decode().strip()


def vendored(
    root: Path,
    commit: str,
    manifest: bytes,
    golden: bytes,
    record: bytes,
    readme: str | None = None,
    contract: bytes = F,
) -> Path:
    seed = root / "seed"
    seed.mkdir()
    for name, blob in ((MANIFEST, manifest), (GOLDEN, golden), (RECORD, record),
                       (CONTRACT, contract)):
        (seed / name).write_bytes(blob)
    (seed / "README.md").write_text(
        readme if readme is not None else
        README % (commit, sha(manifest), MANIFEST, sha(golden), GOLDEN, sha(record), RECORD,
                  sha(contract), CONTRACT),
        encoding="utf-8")
    return seed


def test_pins_are_the_digest_lines_and_nothing_else() -> None:
    readme = README % ("0" * 40, sha(A), MANIFEST, sha(B), GOLDEN, sha(D), RECORD,
                       sha(F), CONTRACT)
    assert m.pins(readme) == {MANIFEST: sha(A), GOLDEN: sha(B), RECORD: sha(D),
                              CONTRACT: sha(F)}
    # A short hash, a hash without its file and plain text are no pins.
    assert m.pins("abcd  %s\n%s\njust text\n" % (MANIFEST, sha(A))) == {}
    # Any digest line is read as a pin, of whatever file; `check` then refuses
    # a README that pins something else.
    assert m.pins("%s  notes.md\n" % sha(A)) == {"notes.md": sha(A)}


def test_the_commit_line_is_read_or_refused() -> None:
    assert m.pinned_commit(README % ("1" * 40, *[""] * 8)) == "1" * 40
    try:
        m.pinned_commit("no commit here")
    except m.Failure as exc:
        assert "40-digit" in str(exc)
    else:
        raise AssertionError("a README without a commit was accepted")


def test_the_vendored_package_is_in_order() -> None:
    assert m.check(m.SEED_DIR, None) == []
    assert sorted(m.pins((m.SEED_DIR / "README.md").read_text(encoding="utf-8"))) == sorted(m.FILES)


def test_a_copy_that_drifted_from_its_pin_is_named() -> None:
    with tempfile.TemporaryDirectory() as t:
        seed = vendored(Path(t), "2" * 40, A, B, D)
        (seed / MANIFEST).write_bytes(C)
        (seed / RECORD).write_bytes(E)
        problems = m.check(seed, None)
        assert sorted(problem.split(" ")[0] for problem in problems) == sorted([MANIFEST, RECORD]), problems
        (seed / MANIFEST).unlink()
        (seed / RECORD).unlink()
        assert m.check(seed, None) == [
            "%s is not vendored" % MANIFEST, "%s is not vendored" % RECORD]


def test_a_readme_that_pins_a_file_outside_the_package_is_refused() -> None:
    with tempfile.TemporaryDirectory() as t:
        seed = vendored(Path(t), "2" * 40, A, B, D)
        # The corpus's provenance evidence is not among the four files: a
        # README that still pins it is refused by --check.
        provenance, provenance_blob = "zqcbench_seed_provenance.json", b'{"provenance": true}\n'
        readme = (seed / "README.md").read_text(encoding="utf-8")
        stale = readme.replace(
            "%s  %s\n```\n" % (sha(F), CONTRACT),
            "%s  %s\n%s  %s\n```\n" % (sha(F), CONTRACT, sha(provenance_blob), provenance))
        assert stale != readme
        (seed / "README.md").write_text(stale, encoding="utf-8")
        problems = m.check(seed, None)
        assert problems == ["the README pins %s, not %s" % (
            sorted(m.pins(stale)), list(m.FILES))], problems


def test_a_checkout_at_the_pin_passes_and_one_that_moved_is_reported() -> None:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        repo = root / "corpus"
        repo.mkdir()
        git(repo, "init", "-q")
        first = commit_files(repo, A, B, D, "the seed package")
        seed = vendored(root, first, A, B, D)
        assert m.check(seed, repo) == []
        assert m.moved_on(seed, repo) is None

        # A later commit that touches one of the four files: the baseline is
        # stale, which is a note and not an error.
        commit_files(repo, C, B, D, "refresh the manifest")
        assert m.check(seed, repo) == []
        note = m.moved_on(seed, repo)
        assert note and "contains the pinned commit %s" % first[:12] in note, note
        assert "seed files changed since the pin: ['%s']" % MANIFEST in note, note

        # A history that never had the commit.
        git(repo, "checkout", "-q", "--orphan", "other")
        commit_files(repo, A, B, D, "an unrelated history")
        note = m.moved_on(seed, repo)
        assert note and "does not contain the pinned commit" in note, note


def test_update_copies_the_commit_and_rewrites_the_pins() -> None:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        repo = root / "corpus"
        repo.mkdir()
        git(repo, "init", "-q")
        first = commit_files(repo, A, B, D, "the seed package")
        seed = vendored(root, first, A, B, D)
        second = commit_files(repo, C, A, E, "move the baseline")

        m.update(seed, repo, second)
        assert (seed / MANIFEST).read_bytes() == C
        assert (seed / GOLDEN).read_bytes() == A
        assert (seed / RECORD).read_bytes() == E
        readme = (seed / "README.md").read_text(encoding="utf-8")
        assert m.pinned_commit(readme) == second
        assert m.pins(readme) == {MANIFEST: sha(C), GOLDEN: sha(A), RECORD: sha(E),
                                  CONTRACT: sha(F)}
        assert m.check(seed, repo) == []
        assert m.moved_on(seed, repo) is None
        # Everything else in the README is as it was.
        assert "example.invalid" in readme and readme.count("```\n") == 2

        # A copy that drifted from its pin is refused by the pin alone.
        (seed / MANIFEST).write_bytes(A)
        problems = m.check(seed, None)
        assert len(problems) == 1 and problems[0].startswith("%s differs from the README pin" % MANIFEST)

        # A copy whose pin was rewritten to match it, but that is not the file
        # of the commit the README names, is refused against the checkout.
        readme = (seed / "README.md").read_text(encoding="utf-8")
        (seed / "README.md").write_text(readme.replace(sha(C), sha(A)), encoding="utf-8")
        assert m.check(seed, None) == []
        problems = m.check(seed, repo)
        assert problems == ["%s is not the file of commit %s" % (MANIFEST, second)], problems

        try:
            m.update(seed, repo, "abc")
        except m.Failure as exc:
            assert "40-digit" in str(exc)
        else:
            raise AssertionError("a short commit id was accepted")


def test_update_pins_a_file_the_readme_does_not_pin_yet() -> None:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        repo = root / "corpus"
        repo.mkdir()
        git(repo, "init", "-q")
        first = commit_files(repo, A, B, D, "the seed package")
        # A README of the three-file package, as it was before the contract.
        three = "\n".join(line for line in (README % (first, sha(A), MANIFEST, sha(B), GOLDEN, sha(D), RECORD, "", "")).splitlines() if not line.endswith("  "))
        seed = vendored(root, first, A, B, D, readme=three)
        assert m.pins(three) == {MANIFEST: sha(A), GOLDEN: sha(B), RECORD: sha(D)}
        second = commit_files(repo, C, A, E, "move the baseline")

        # The contract is pinned after the last pinned line, inside the fence.
        m.update(seed, repo, second)
        readme = (seed / "README.md").read_text(encoding="utf-8")
        assert m.pins(readme) == {MANIFEST: sha(C), GOLDEN: sha(A), RECORD: sha(E),
                                  CONTRACT: sha(F)}
        lines = readme.splitlines()
        at = lines.index("%s  %s" % (sha(E), RECORD))
        assert lines[at + 1] == "%s  %s" % (sha(F), CONTRACT)
        assert m.check(seed, repo) == []

        # A README that pins none is refused: where the pins belong is not
        # the script's to say.
        (seed / "README.md").write_text("# no pins\n", encoding="utf-8")
        try:
            m.update(seed, repo, second)
        except m.Failure as exc:
            assert "pins none" in str(exc)
        else:
            raise AssertionError("a README without pins was rewritten")


def test_update_drops_the_pin_of_a_file_outside_the_package() -> None:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        repo = root / "corpus"
        repo.mkdir()
        git(repo, "init", "-q")
        first = commit_files(repo, A, B, D, "the seed package")
        # A README of the old five-file package, still pinning the corpus's
        # provenance evidence.
        provenance, provenance_blob = "zqcbench_seed_provenance.json", b'{"provenance": true}\n'
        five = README % (first, sha(A), MANIFEST, sha(B), GOLDEN, sha(D), RECORD,
                         sha(F), CONTRACT)
        head, _, _ = five.rpartition("```\n")
        five = head + "%s  %s\n```\n" % (sha(provenance_blob), provenance)
        seed = vendored(root, first, A, B, D, readme=five)
        assert m.pins(five) == {MANIFEST: sha(A), GOLDEN: sha(B), RECORD: sha(D),
                                CONTRACT: sha(F), provenance: sha(provenance_blob)}
        second = commit_files(repo, C, A, E, "move the baseline")

        m.update(seed, repo, second)
        readme = (seed / "README.md").read_text(encoding="utf-8")
        assert m.pins(readme) == {MANIFEST: sha(C), GOLDEN: sha(A), RECORD: sha(E),
                                  CONTRACT: sha(F)}
        assert provenance not in readme
        assert m.check(seed, repo) == []


def test_main_exits_by_what_it_found() -> None:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        assert m.main(["--check"]) == 0
    assert "ok:" in out.getvalue(), out.getvalue()
    with tempfile.TemporaryDirectory() as t:
        seed = vendored(Path(t), "3" * 40, A, B, D)
        (seed / GOLDEN).write_bytes(C)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            assert m.main(["--check"], seed_dir=seed) == 1
            try:
                m.main(["--update"], seed_dir=seed)
            except SystemExit as exc:
                assert exc.code == 2
            else:
                raise AssertionError("--update without --commit was accepted")
        assert "differs from the README pin" in err.getvalue(), err.getvalue()


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in tests:
        f()
    print(f"test_zqcbench_seed_sync: {len(tests)} tests passed")
