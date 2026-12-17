#!/usr/bin/env python3
"""Tests for zqcbench_seed_sync.py against a synthetic corpus repository."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import subprocess
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "zqcbench_seed_sync", Path(__file__).with_name("zqcbench_seed_sync.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

GOLDEN, RECORD, CONTRACT = m.FILES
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
    "```\n"
)
# What the three files hold: the golden fixture, the record and the generator
# contract.
A, B, C = b'{"a": 1}\n', b'{"b": 2}\n', b'{"a": 3}\n'
D, E = b'{"c": 4}\n', b'{"c": 5}\n'
F = b'{"d": 6}\n'


def sha(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def manifest_scope() -> dict:
    """The scope of demo:a: complex, half imaginary, quantiles at -1 .. -21."""
    return {
        "zero_frac": 0.0,
        "im_frac": 0.5,
        "exactly_real": False,
        "abs_quantiles_log2": [float(-(i + 1)) for i in range(21)],
    }


def manifest_blob() -> bytes:
    """A minimal valid runtime manifest: the development source the static
    corpus is generated from."""
    manifest = {
        "schema": "zqcbench-seed-manifest/2",
        "base_seed_default": 20261128,
        "systems": {"demo": {"extents": {"o": 4, "v": 8}}},
        "momentum": {
            "domain": "nk",
            "nk": 27,
            "mesh": [3, 3, 3],
            "gamma_index": 0,
            "record": {
                "file": "call_realizations.json",
                "schema": "zqcbench-call-realizations/2",
                "sha256": "48f5239236cb3e3c916e5b6c9eafdf77b691fa795e7d75be6fa211de46d5e103",
            },
        },
        "tensors": {
            "demo:a": {"index_domains": "i:o,a:v", "scope": manifest_scope()},
            # A tensor of demo:a's scope: the two share one table.
            "demo:b": {"index_domains": "i:o,a:v", "scope": manifest_scope()},
            # The same scope except one quantile: another table.
            "demo:c": {
                "index_domains": "i:o,a:v",
                "scope": {
                    **manifest_scope(),
                    "abs_quantiles_log2": manifest_scope()["abs_quantiles_log2"][:-1] + [-0.5],
                },
            },
        },
        "rows": [
            {
                "corpus": "demo",
                "case": "contract",
                "equation": "ia,ia->",
                "index_domains": "i:o,a:v",
                "tier": 1,
                "operands": {"A": {"tensor": "demo:a"}, "B": {"tensor": "demo:a"}},
            },
        ],
    }
    return (json.dumps(manifest, indent=1) + "\n").encode()


def git(repo: Path, *args: str) -> bytes:
    run = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@invalid", *args],
        capture_output=True,
        check=True,
    )
    return run.stdout


def commit_files(repo: Path, golden: bytes, record: bytes, message: str,
                 contract: bytes = F, manifest: bytes | None = None) -> str:
    (repo / m.SOURCE_DIR).mkdir(parents=True, exist_ok=True)
    for name, blob in ((GOLDEN, golden), (RECORD, record), (CONTRACT, contract)):
        (repo / m.SOURCE_DIR / name).write_bytes(blob)
    (repo / m.SOURCE_DIR / m.SOURCE_MANIFEST).write_bytes(
        manifest if manifest is not None else manifest_blob())
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return git(repo, "rev-parse", "HEAD").decode().strip()


def vendored(
    root: Path,
    commit: str,
    golden: bytes,
    record: bytes,
    readme: str | None = None,
    contract: bytes = F,
) -> Path:
    seed = root / "seed"
    seed.mkdir()
    for name, blob in ((GOLDEN, golden), (CONTRACT, contract)):
        (seed / name).write_bytes(blob)
    (seed / "README.md").write_text(
        readme if readme is not None else
        README % (commit, sha(golden), GOLDEN, sha(record), RECORD, sha(contract), CONTRACT),
        encoding="utf-8")
    return seed


def test_pins_are_the_digest_lines_and_nothing_else() -> None:
    readme = README % ("0" * 40, sha(A), GOLDEN, sha(D), RECORD, sha(F), CONTRACT)
    assert m.pins(readme) == {GOLDEN: sha(A), RECORD: sha(D), CONTRACT: sha(F)}
    # A short hash, a hash without its file and plain text are no pins.
    assert m.pins("abcd  %s\n%s\njust text\n" % (GOLDEN, sha(A))) == {}
    # Any digest line is read as a pin, of whatever file; `check` then refuses
    # a README that pins something else.
    assert m.pins("%s  notes.md\n" % sha(A)) == {"notes.md": sha(A)}


def test_the_commit_line_is_read_or_refused() -> None:
    assert m.pinned_commit(README % ("1" * 40, *[""] * 6)) == "1" * 40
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
        seed = vendored(Path(t), "2" * 40, A, D)
        (seed / GOLDEN).write_bytes(C)
        problems = m.check(seed, None)
        assert problems == [
            "%s differs from the README pin %s" % (GOLDEN, sha(A))], problems
        (seed / GOLDEN).unlink()
        assert m.check(seed, None) == ["%s is not vendored" % GOLDEN]
        # A record copied into the seed directory is refused: the corpus keeps it.
        (seed / RECORD).write_bytes(D)
        problems = m.check(seed, None)
        assert len(problems) == 2 and problems[0].startswith(
            "%s is the corpus's to keep and is not vendored here" % RECORD), problems
        assert problems[1] == "%s is not vendored" % GOLDEN


def test_a_readme_that_pins_a_file_outside_the_package_is_refused() -> None:
    with tempfile.TemporaryDirectory() as t:
        seed = vendored(Path(t), "2" * 40, A, D)
        # The corpus's runtime manifest is a development source, never
        # vendored: a README that still pins it is refused by --check.
        stale_name = "zqcbench_seed_manifest.json"
        stale = (seed / "README.md").read_text(encoding="utf-8").replace(
            "%s  %s\n```\n" % (sha(F), CONTRACT),
            "%s  %s\n%s  %s\n```\n" % (sha(F), CONTRACT, sha(B), stale_name))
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
        first = commit_files(repo, A, D, "the seed package")
        seed = vendored(root, first, A, D)
        static = root / "static_corpus.rs"
        # The static corpus as the pinned commit's manifest generates it.
        static.write_text(
            m.rustfmt_normalize(m.static_rust(first, m.source_manifest_at(repo, first))),
            encoding="utf-8")
        assert m.check(seed, repo, static_path=static) == []
        assert m.moved_on(seed, repo) is None

        # A later commit that touches one of the three files: the baseline is
        # stale, which is a note and not an error.
        commit_files(repo, C, D, "refresh the golden fixture")
        assert m.check(seed, repo, static_path=static) == []
        note = m.moved_on(seed, repo)
        assert note and "contains the pinned commit %s" % first[:12] in note, note
        assert "seed files changed since the pin: ['%s']" % GOLDEN in note, note

        # A later commit on another branch that touches the record: named too.
        git(repo, "checkout", "-q", "-b", "record-only", first)
        commit_files(repo, A, E, "refresh the record")
        note = m.moved_on(seed, repo)
        assert note and "seed files changed since the pin: ['%s']" % RECORD in note, note

        # A history that never had the commit.
        git(repo, "checkout", "-q", "--orphan", "other")
        commit_files(repo, A, D, "an unrelated history")
        note = m.moved_on(seed, repo)
        assert note and "does not contain the pinned commit" in note, note


def test_update_copies_the_commit_rewrites_the_pins_and_generates_the_static() -> None:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        repo = root / "corpus"
        repo.mkdir()
        git(repo, "init", "-q")
        first = commit_files(repo, A, D, "the seed package")
        seed = vendored(root, first, A, D)
        static = root / "seed" / "static_corpus.rs"
        second = commit_files(repo, C, E, "move the baseline")

        m.update(seed, repo, second, static_path=static)
        assert (seed / GOLDEN).read_bytes() == C
        assert not (seed / RECORD).exists()
        readme = (seed / "README.md").read_text(encoding="utf-8")
        assert m.pinned_commit(readme) == second
        assert m.pins(readme) == {GOLDEN: sha(C), RECORD: sha(E), CONTRACT: sha(F)}
        assert m.check(seed, repo, static_path=static) == []
        assert m.moved_on(seed, repo) is None
        # Everything else in the README is as it was.
        assert "example.invalid" in readme and readme.count("```\n") == 2

        # The static corpus is written, rustfmt-clean, and carries the source
        # identity: the commit and the digest of the manifest it was made of.
        generated = static.read_text(encoding="utf-8")
        assert "CORPUS_SOURCE_COMMIT: &str = \"%s\"" % second in generated
        source_sha = m.__dict__["hashlib"].sha256(
            m.source_manifest_at(repo, second)).hexdigest()
        # rustfmt wraps the long digest onto its own line.
        assert "CORPUS_SOURCE_SHA256" in generated and source_sha in generated
        assert "pub const SCOPES: &[S::SpecScope] = &[" in generated
        assert "pub const TENSORS: &[S::TensorSpec] = &[" in generated
        assert "pub const ROWS: &[S::RowSpec] = &[" in generated

        # A copy that drifted from its pin is refused by the pin alone.
        (seed / GOLDEN).write_bytes(A)
        problems = m.check(seed, None)
        assert len(problems) == 1 and problems[0].startswith("%s differs from the README pin" % GOLDEN)

        # A copy whose pin was rewritten to match it, but that is not the file
        # of the commit the README names, is refused against the checkout.
        readme = (seed / "README.md").read_text(encoding="utf-8")
        (seed / "README.md").write_text(readme.replace(sha(C), sha(A)), encoding="utf-8")
        assert m.check(seed, None) == []
        problems = m.check(seed, repo, static_path=static)
        assert problems == ["%s is not the file of commit %s" % (GOLDEN, second)], problems

        # A static corpus that is not what the pinned commit generates is
        # named.  The golden fixture and its pin are restored first.
        (seed / GOLDEN).write_bytes(C)
        readme = (seed / "README.md").read_text(encoding="utf-8")
        (seed / "README.md").write_text(readme.replace(sha(A), sha(C)), encoding="utf-8")
        static.write_text("// another file\n")
        problems = m.check(seed, repo, static_path=static)
        assert problems == ["%s is not what the manifest of commit %s generates; run "
                            "--update to regenerate it" % (m.STATIC_RS, second)], problems

        try:
            m.update(seed, repo, "abc", static_path=static)
        except m.Failure as exc:
            assert "40-digit" in str(exc)
        else:
            raise AssertionError("a short commit id was accepted")


def test_a_row_name_is_corpus_slash_case() -> None:
    generated = m.static_rust("3" * 40, manifest_blob())
    assert 'name: "demo/contract",' in generated
    manifest = json.loads(manifest_blob())
    manifest["rows"][0]["case"] = "bad/case"
    try:
        m.static_rust("3" * 40, (json.dumps(manifest, indent=1) + "\n").encode())
    except m.Failure as exc:
        assert "corpus/case" in str(exc) and "bad/case" in str(exc), exc
    else:
        raise AssertionError("a row case containing `/` was accepted")


def test_scopes_are_shared_by_exact_bits_and_numbered_by_first_use() -> None:
    generated = m.static_rust("4" * 40, manifest_blob())
    tables, _, tensors = generated.partition("pub const TENSORS:")
    assert "pub const SCOPES: &[S::SpecScope] = &[" in tables
    # demo:a and demo:b hold one bit pattern; demo:c differs in one quantile.
    assert tables.count("    S::SpecScope {") == 2
    assert "// shared: demo:a, demo:b" in tables and "demo:c" not in tables
    for tid, position in (("demo:a", 0), ("demo:b", 0), ("demo:c", 1)):
        block = tensors.partition('id: "%s",' % tid)[2].partition("    },")[0]
        assert "        scope: %d,\n" % position in block, (tid, block)
        assert "zero_bits" not in block and "quantiles" not in block
    # The key is the full bit pattern: a quantile, exactly_real, the sign of
    # a zero and a missing quantile list each make another table.
    scope = manifest_scope()
    key = m._scope_key
    assert key(scope) == key(dict(scope))
    assert key({**scope, "abs_quantiles_log2": scope["abs_quantiles_log2"][:-1] + [-0.5]}) != key(scope)
    assert key({**scope, "exactly_real": True}) != key(scope)
    assert key({**scope, "zero_frac": -0.0}) != key(scope)
    assert key({**scope, "abs_quantiles_log2": None}) != key(scope)


def test_a_static_corpus_whose_scope_reference_or_table_drifted_is_named() -> None:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        repo = root / "corpus"
        repo.mkdir()
        git(repo, "init", "-q")
        commit = commit_files(repo, A, D, "the seed package")
        seed = vendored(root, commit, A, D)
        static = root / "static_corpus.rs"
        m.update(seed, repo, commit, static_path=static)
        good = static.read_text(encoding="utf-8")
        refused = ["%s is not what the manifest of commit %s generates; run "
                   "--update to regenerate it" % (m.STATIC_RS, commit)]
        for old, new in (
            ("        scope: 0,", "        scope: 1,"),
            ("        im_bits: 0x3fe0000000000000,", "        im_bits: 0x3fe0000000000001,"),
            ("// shared: demo:a, demo:b", "// shared: demo:a"),
        ):
            assert old in good, old
            static.write_text(good.replace(old, new, 1), encoding="utf-8")
            assert m.check(seed, repo, static_path=static) == refused, (old, new)
        static.write_text(good, encoding="utf-8")
        assert m.check(seed, repo, static_path=static) == []


def test_update_pins_a_file_the_readme_does_not_pin_yet() -> None:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        repo = root / "corpus"
        repo.mkdir()
        git(repo, "init", "-q")
        first = commit_files(repo, A, D, "the seed package")
        # A README of the two-file package, as it was before the contract.
        two = "\n".join(line for line in (README % (first, sha(A), GOLDEN, sha(D), RECORD, "", "")).splitlines() if not line.endswith("  "))
        seed = vendored(root, first, A, D, readme=two)
        assert m.pins(two) == {GOLDEN: sha(A), RECORD: sha(D)}
        second = commit_files(repo, C, E, "move the baseline")
        static = root / "static.rs"

        # The contract is pinned after the last pinned line, inside the fence.
        m.update(seed, repo, second, static_path=static)
        readme = (seed / "README.md").read_text(encoding="utf-8")
        assert m.pins(readme) == {GOLDEN: sha(C), RECORD: sha(E), CONTRACT: sha(F)}
        lines = readme.splitlines()
        at = lines.index("%s  %s" % (sha(E), RECORD))
        assert lines[at + 1] == "%s  %s" % (sha(F), CONTRACT)
        assert m.check(seed, repo, static_path=static) == []

        # A README that pins none is refused: where the pins belong is not
        # the script's to say.
        (seed / "README.md").write_text("# no pins\n", encoding="utf-8")
        try:
            m.update(seed, repo, second, static_path=static)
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
        first = commit_files(repo, A, D, "the seed package")
        # A README of the old four-file package, still pinning the corpus's
        # runtime manifest, a development source the harness never vendors.
        stale, stale_blob = "zqcbench_seed_manifest.json", b'{"stale": true}\n'
        four = README % (first, sha(A), GOLDEN, sha(D), RECORD, sha(F), CONTRACT)
        head, _, _ = four.rpartition("```\n")
        four = head + "%s  %s\n```\n" % (sha(stale_blob), stale)
        seed = vendored(root, first, A, D, readme=four)
        assert m.pins(four) == {GOLDEN: sha(A), RECORD: sha(D), CONTRACT: sha(F),
                                stale: sha(stale_blob)}
        second = commit_files(repo, C, E, "move the baseline")
        static = root / "static.rs"

        m.update(seed, repo, second, static_path=static)
        readme = (seed / "README.md").read_text(encoding="utf-8")
        assert m.pins(readme) == {GOLDEN: sha(C), RECORD: sha(E), CONTRACT: sha(F)}
        assert stale not in readme
        assert m.check(seed, repo, static_path=static) == []


def test_main_exits_by_what_it_found() -> None:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        assert m.main(["--check"]) == 0
    assert "ok:" in out.getvalue(), out.getvalue()
    with tempfile.TemporaryDirectory() as t:
        seed = vendored(Path(t), "3" * 40, A, D)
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
