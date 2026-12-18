#!/usr/bin/env python3
"""Thin wrapper: the tool moved to `crates/tcontract-testkit/tools/`.

The generation logic is single-owned there; this delegate exists so the
recorded commands (verify_gate.sh, CI, local invocations) keep their paths.
`runpy` executes the tool as `__main__` with this process's argv, so its
exit status and output are the tool's.
"""
import runpy
from pathlib import Path

TOOL = Path(__file__).resolve().parents[2] / "crates/tcontract-testkit/tools/zqcbench_reference_vectors.py"

runpy.run_path(str(TOOL), run_name="__main__")
