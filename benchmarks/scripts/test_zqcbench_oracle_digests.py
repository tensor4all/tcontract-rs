#!/usr/bin/env python3
"""Thin wrapper: the tests moved to `crates/tcontract-testkit/tools/`.

This delegate exists so the recorded commands (verify_gate.sh, CI, local
invocations) keep their paths; the tests themselves are single-owned there
and importlib-load the sibling tool.
"""
import runpy
from pathlib import Path

TOOL = Path(__file__).resolve().parents[2] / "crates/tcontract-testkit/tools/test_zqcbench_oracle_digests.py"

runpy.run_path(str(TOOL), run_name="__main__")
