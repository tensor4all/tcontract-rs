#!/usr/bin/env python3
"""Protocol tests for pinned.sh, using a synthetic idle gate and taskset."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("pinned.sh")


class PinnedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.script = self.root / "pinned.sh"
        shutil.copyfile(SCRIPT, self.script)
        self.gate_log = self.root / "gates.log"
        (self.root / "idle_cpus.py").write_text(
            "import os, sys\n"
            "fd = os.environ.get('PINNED_TEST_BOUNDARY_FD')\n"
            "state = 'no-channel'\n"
            "if fd is not None:\n"
            "    try:\n"
            "        os.fstat(int(fd))\n"
            "    except OSError:\n"
            "        state = 'closed-unset' if 'PINNED_BOUNDARY_FD' not in os.environ else 'closed-set'\n"
            "    else:\n"
            "        state = 'open'\n"
            "with open(os.environ['PINNED_TEST_GATE_LOG'], 'a') as log:\n"
            "    log.write(state + '\\n')\n"
            "sys.exit(0)\n"
        )
        self.bin = self.root / "bin"
        self.bin.mkdir()
        taskset = self.bin / "taskset"
        taskset.write_text("#!/usr/bin/env bash\nset -e\n[[ $1 == -c ]]\nshift 2\nexec \"$@\"\n")
        taskset.chmod(0o755)
        self.env = {
            **os.environ,
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "PINNED_IDLE_SECONDS": "0",
            "PINNED_RETRIES": "1",
            "PINNED_WAIT": "0",
            "PINNED_TEST_GATE_LOG": str(self.gate_log),
        }
        self.env.pop("PINNED_BOUNDARY_FD", None)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def run_legacy(self, command: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(self.script), "0", "--", *command],
            env=self.env,
            capture_output=True,
            text=True,
            timeout=5,
        )

    def run_b1(
        self, command: list[str], acknowledgement: str | None = "ok"
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        parent, child = socket.socketpair()
        env = {
            **self.env,
            "PINNED_BOUNDARY_FD": str(child.fileno()),
            "PINNED_TEST_BOUNDARY_FD": str(child.fileno()),
        }
        process = subprocess.Popen(
            ["bash", str(self.script), "0", "--", *command],
            env=env,
            pass_fds=(child.fileno(),),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        child.close()
        markers: list[str] = []

        def observe() -> None:
            with parent.makefile("rb") as incoming:
                while True:
                    line = incoming.readline()
                    if not line:
                        return
                    markers.append(line.decode().rstrip("\n"))
                    if acknowledgement is None:
                        parent.shutdown(socket.SHUT_RDWR)
                        return
                    parent.sendall(f"{acknowledgement}\n".encode())

        observer = threading.Thread(target=observe)
        observer.start()
        try:
            stdout, stderr = process.communicate(timeout=5)
            observer.join(timeout=5)
            self.assertFalse(observer.is_alive(), "boundary observer did not stop")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            parent.close()
        return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr), markers

    def test_legacy_invocation_without_channel_succeeds(self) -> None:
        result = self.run_legacy([sys.executable, "-c", "print('legacy')"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "legacy\n")
        self.assertIn("idle before and after", result.stderr)

    def test_b1_start_stop_accept_and_private_channel(self) -> None:
        child = (
            "import os\n"
            "if 'PINNED_BOUNDARY_FD' in os.environ:\n"
            "    raise AssertionError('boundary variable leaked into measured child')\n"
            "fd = int(os.environ['PINNED_TEST_BOUNDARY_FD'])\n"
            "try:\n"
            "    os.fstat(fd)\n"
            "except OSError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('boundary descriptor leaked into measured child')\n"
            "print('child-ok')\n"
        )
        result, markers = self.run_b1([sys.executable, "-c", child])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(markers, ["start", "stop", "accept"])
        self.assertEqual(result.stdout, "child-ok\n")
        self.assertEqual(self.gate_log.read_text().splitlines(), ["closed-unset", "closed-unset"])
        self.assertIn("# boundary-protocol: b1\n", SCRIPT.read_text())

    def test_b1_failure_discards_and_preserves_command_status(self) -> None:
        result, markers = self.run_b1([sys.executable, "-c", "raise SystemExit(23)"])
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertEqual(markers, ["start", "stop", "discard"])
        self.assertEqual(result.stdout, "")
        self.assertEqual(self.gate_log.read_text().splitlines(), ["closed-unset"])

    def test_b1_wrong_or_missing_acknowledgement_exits_74(self) -> None:
        for acknowledgement in ("no", None):
            with self.subTest(acknowledgement=acknowledgement):
                result, markers = self.run_b1([sys.executable, "-c", "pass"], acknowledgement)
                self.assertEqual(result.returncode, 74, result.stderr)
                self.assertEqual(markers, ["start"])
                self.assertIn("boundary protocol b1 acknowledgement failed", result.stderr)

    def test_b1_refuses_unpinned_fallback(self) -> None:
        uname = self.bin / "uname"
        uname.write_text("#!/usr/bin/env bash\necho Darwin\n")
        uname.chmod(0o755)
        result, markers = self.run_b1([sys.executable, "-c", "print('must not run')"])
        self.assertEqual(result.returncode, 74, result.stderr)
        self.assertEqual(markers, [])
        self.assertEqual(result.stdout, "")
        self.assertIn("requires CPU pinning", result.stderr)


if __name__ == "__main__":
    unittest.main()
