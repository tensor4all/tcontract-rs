#!/usr/bin/env python3
"""Reference vectors for the ZQCBench seed generator, from the normative package itself.

The Rust port (`benchmarks/src/seed/generator.rs`) is compared with the
package's own bytes when `ZQCBENCH_REFERENCE_VECTORS` names the file this
script writes:

    python3 benchmarks/scripts/zqcbench_reference_vectors.py vectors.json
    ZQCBENCH_REFERENCE_VECTORS=vectors.json cargo test --release -p tcontract-bench --lib seed::

The package is read and never written: the script imports `rng`, `generator`
and `scope` from `corpus/seed_generator/` of the corpus repository, which
needs numpy, and records what they produced:

  package  the SHA-256 of the package's manifest and golden fixture and its
           default base seed, so a vectors file is compared only with the
           vendored files it was made from;
  windows  of every tensor of the manifest (121), the SHA-256 of a first,
           a middle and a last window of 4096 elements, in complex128 and in
           float64, each from `generate_range`;
  full     of every tensor of at most 128 MiB in complex128 (69), the
           SHA-256 of the whole tensor generated row-major in both storages,
           and of the same tensor with its axes stored reversed: in memory
           order, and in logical order.
  l2       of every tensor of the manifest (121), at deterministic
           non-reference extents (the L2 shapes: each axis `max(1, min(6,
           (e + 1) // 2))`, so an arbitrary solver-chosen shape, never the
           reference one unless the reference axis is 1), the SHA-256 of the
           whole tensor generated row-major in complex128 and in float64:
           the value at an index depends on the extents not at all.

A tensor's extents are its index domains on its system's extents, or the
explicit extents of a side file without domains, as the runtime manifest
(schema 2) gives them and its reader derives them.

The package directory is `../tcontract-qcbench/corpus/seed_generator` unless
`--package DIR` or `$ZQCBENCH_CORPUS` (the corpus repository) names another.

Exit status: 0 written, 1 the package cannot be read, 2 usage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SOURCE_DIR = "corpus/seed_generator"
WINDOW = 4096
WHOLE_LIMIT_BYTES = 128 * 2**20

# The package files the identity digests cover: the corpus checkout's
# development-source manifest (compared against
# static_corpus::CORPUS_SOURCE_SHA256) and the vendored golden fixture.
FILES = ("zqcbench_seed_manifest.json", "golden_generator.json")
STORAGES = ("complex128", "float64")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def runtime_extents(runtime: dict, tid: str) -> list:
    """A runtime tensor's extents: its index domains on its system's extents, or
    the explicit extents of a side file without domains."""
    tensor = runtime["tensors"][tid]
    if "index_domains" not in tensor:
        return list(tensor["extents"])
    base = runtime["systems"][tid.split(":", 1)[0]]["extents"]
    return [base[part.split(":", 1)[1]] for part in tensor["index_domains"].split(",")]


def vectors(package: Path) -> dict:
    """Runs the package's generator over the manifest's tensors and hashes what it wrote."""
    sys.path.insert(0, str(package))
    import generator  # noqa: E402  (the package is imported from where it is)

    manifest_path, golden_path = (package / name for name in FILES)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest["base_seed_default"]

    out = {
        "package": {
            "manifest_sha256": digest(manifest_path.read_bytes()),
            "golden_sha256": digest(golden_path.read_bytes()),
            "base_seed": "%d" % base,
        },
        "windows": [],
        "full": [],
        "l2": [],
    }
    for tid, tensor in manifest["tensors"].items():
        extents = runtime_extents(manifest, tid)
        scope = tensor["scope"]
        elements = 1
        for extent in extents:
            elements *= extent

        windows = []
        for j0 in (0, elements * 618 // 1000, max(0, elements - WINDOW)):
            take = min(WINDOW, elements - j0)
            row = {"j0": j0, "take": take}
            for storage in STORAGES:
                values = generator.generate_range(tid, scope, base, j0, take, dtype=storage)
                row[storage] = digest(values.tobytes())
            windows.append(row)
        out["windows"].append({"tid": tid, "extents": extents, "windows": windows})

        if elements * 16 > WHOLE_LIMIT_BYTES:
            continue
        whole = {"tid": tid, "extents": extents, "elements": elements}
        for storage in STORAGES:
            values = generator.generate(
                tid, extents, scope, base, None, storage, chunk_elems=1 << 18)
            whole[storage] = digest(values.tobytes())
        # The axes stored slowest first, through a small slab: another memory
        # order of the same tensor.
        layout = list(reversed(range(len(extents))))
        stored = generator.allocate(extents, layout)
        generator.generate(
            tid, extents, scope, base, layout, "complex128", chunk_elems=1009, out=stored)
        whole["rev_layout_logical"] = digest(stored.tobytes())
        whole["rev_layout_memory"] = digest(stored.base.tobytes())
        out["full"].append(whole)

    # Every tensor at deterministic non-reference extents (the L2 shapes an
    # arbitrary solver would pick): the value at an index is independent of
    # the extents, so the port must reproduce these byte for byte too.
    for tid, tensor in manifest["tensors"].items():
        extents = runtime_extents(manifest, tid)
        scope = tensor["scope"]
        l2 = [max(1, min(6, (e + 1) // 2)) for e in extents]
        row = {"tid": tid, "extents": l2}
        for storage in STORAGES:
            values = generator.generate(
                tid, l2, scope, base, None, storage, chunk_elems=1 << 12)
            row[storage] = digest(values.tobytes())
        out["l2"].append(row)
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("output", type=Path, help="the JSON file to write")
    parser.add_argument(
        "--package",
        help="the package directory (default: ../tcontract-qcbench/%s, or $ZQCBENCH_CORPUS/%s)"
             % (SOURCE_DIR, SOURCE_DIR),
    )
    args = parser.parse_args(argv)
    if args.package:
        package = Path(args.package)
    else:
        named = os.environ.get("ZQCBENCH_CORPUS")
        corpus = Path(named) if named else REPO.parent / "tcontract-qcbench"
        package = corpus / SOURCE_DIR
    try:
        if not (package / "generator.py").is_file():
            raise FileNotFoundError("no generator.py in %s" % package)
        out = vectors(package)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
        print("error: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1
    args.output.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "wrote %s: %d windows of %d tensors, %d whole tensors, %d L2 tensors; "
        "manifest %s"
        % (
            args.output,
            sum(len(t["windows"]) for t in out["windows"]),
            len(out["windows"]),
            len(out["full"]),
            len(out["l2"]),
            out["package"]["manifest_sha256"][:16],
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
