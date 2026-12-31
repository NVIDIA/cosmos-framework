# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU lifecycle tests for session-affinity launch and teardown scripts."""

import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
LAUNCH = SKILL / "scripts" / "launch_local.sh"
TEARDOWN = SKILL / "scripts" / "teardown_local.sh"

MOCK_DOCKER = """#!{python}
import json, os, sys
from pathlib import Path

path = Path(os.environ["MOCK_DOCKER_STATE"])
state = json.loads(path.read_text()) if path.exists() else {{"containers": {{}}, "volumes": {{}}}}
save = lambda: path.write_text(json.dumps(state))
args = sys.argv[1:]
cmd = args[0]

def inspect_obj(bucket, rest):
    fmt = rest[1] if rest[0] == "-f" else None
    name = rest[2] if fmt else rest[0]
    if name not in state[bucket]:
        sys.exit(1)
    if fmt:
        if "State.Running" in fmt:
            print("true" if state[bucket][name]["running"] else "false")
        else:
            print(state[bucket][name]["labels"].get(fmt.split('"')[1], ""))

if cmd == "info":
    pass
elif cmd == "image" and args[1] == "inspect":
    print("sha256:mockimage")
elif cmd == "container" and args[1] == "inspect":
    inspect_obj("containers", args[2:])
elif cmd == "inspect":
    inspect_obj("containers", args[1:])
elif cmd == "volume":
    sub = args[1]
    if sub == "inspect":
        inspect_obj("volumes", args[2:])
    elif sub == "create":
        k, v = args[args.index("--label") + 1].split("=", 1)
        state["volumes"].setdefault(args[-1], {{"labels": {{k: v}}}})
        save()
    elif sub == "rm":
        state["volumes"].pop(args[-1], None)
        save()
elif cmd == "run":
    if "--rm" in args:
        if "--query-gpu=memory.total" in args:
            print("81920")
    else:
        k, v = args[args.index("--label") + 1].split("=", 1)
        name = args[args.index("--name") + 1]
        state["containers"][name] = {{"labels": {{k: v}}, "running": name != os.environ.get("MOCK_FAIL_CONTAINER")}}
        save()
elif cmd == "stop":
    if args[-1] in state["containers"]:
        state["containers"][args[-1]]["running"] = False
        save()
elif cmd == "logs":
    print(f"log {{args[-1]}}")
elif cmd == "rm":
    state["containers"].pop(args[-1], None)
    save()
"""

MOCK_CURL = """#!{python}
import json, os, sys
from pathlib import Path

url = sys.argv[-1]
path = Path(os.environ["MOCK_DOCKER_STATE"])
state = json.loads(path.read_text()) if path.exists() else {{"containers": {{}}}}
workers = [k for k, v in state["containers"].items() if "worker-" in k and v["running"]]
if url.endswith("/health"):
    print(json.dumps({{"instances": [{{"endpoint": "generate"}} for _ in workers]}}))
elif url.endswith("/v1/models"):
    print(json.dumps({{"data": [{{"id": "nvidia/Cosmos3-Nano-Reasoner"}}]}}))
"""


def write_bin(path: Path, content: str) -> None:
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class SessionAffinityLifecycleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        write_bin(self.bin_dir / "docker", MOCK_DOCKER.format(python=sys.executable))
        write_bin(self.bin_dir / "curl", MOCK_CURL.format(python=sys.executable))
        write_bin(self.bin_dir / "sleep", "#!/usr/bin/env bash\nexit 0\n")
        self.docker_state = self.root / "docker_state.json"

    def run_script(self, script: Path, args=(), extra_env=None):
        env = {
            **os.environ,
            "PATH": f"{self.bin_dir}:{os.environ['PATH']}",
            "MOCK_DOCKER_STATE": str(self.docker_state),
            "STATE_DIR": str(self.root / "launches"),
            **(extra_env or {}),
        }
        return subprocess.run(["bash", str(script), *args], cwd=self.root, env=env, capture_output=True, text=True)

    def test_failed_retry_preserves_active_latest_record(self):
        first = self.run_script(LAUNCH, extra_env={"RUN_ID": "run-1"})
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertRegex(first.stdout, r"STATE_FILE=\S+run-1\.env bash scripts/teardown_local\.sh")
        latest = self.root / "launches" / "latest"
        run1_state = str(self.root / "launches" / "run-1.env")
        self.assertEqual(latest.read_text().strip(), run1_state)

        retry = self.run_script(LAUNCH, extra_env={"RUN_ID": "run-2"})
        self.assertNotEqual(retry.returncode, 0)
        self.assertEqual(latest.read_text().strip(), run1_state)
        self.assertFalse((self.root / "launches" / "run-2.env").exists())

        logs_dir = self.root / "logs"
        teardown = self.run_script(TEARDOWN, args=[str(logs_dir)])
        self.assertEqual(teardown.returncode, 0, teardown.stderr)
        self.assertEqual(json.loads(self.docker_state.read_text()), {"containers": {}, "volumes": {}})
        self.assertFalse(latest.exists())
        self.assertTrue((logs_dir / "cosmos3-sa-frontend.log").exists())

    def test_partial_launch_cleanup_via_printed_state_file(self):
        failed = self.run_script(
            LAUNCH, extra_env={"RUN_ID": "run-partial", "MOCK_FAIL_CONTAINER": "cosmos3-sa-worker-0"}
        )
        self.assertNotEqual(failed.returncode, 0)
        match = re.search(r"STATE_FILE=(\S+)\s+bash scripts/teardown_local\.sh", failed.stdout)
        self.assertIsNotNone(match, failed.stdout)

        teardown = self.run_script(TEARDOWN, args=[str(self.root / "logs")], extra_env={"STATE_FILE": match.group(1)})
        self.assertEqual(teardown.returncode, 0, teardown.stderr)
        self.assertEqual(json.loads(self.docker_state.read_text()), {"containers": {}, "volumes": {}})


if __name__ == "__main__":
    unittest.main()
