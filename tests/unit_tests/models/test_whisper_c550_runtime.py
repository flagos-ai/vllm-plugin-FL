# SPDX-License-Identifier: Apache-2.0
"""Exercise the in-container entry points without an accelerator or network."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


APP = Path(__file__).resolve().parents[3] / "examples/whisper_c550"


class TestWhisperRuntime(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.example = self.root / "examples/whisper_c550"
        self.example.mkdir(parents=True)
        for script in ("install.sh", "runtime.sh"):
            shutil.copy(APP / script, self.example)
        (self.example / "launch.sh").write_text(
            'echo "$GPU $PORT $@" > "$TEST_ROOT/server"\n'
            'trap \'echo stopped > "$TEST_ROOT/stopped"; exit 0\' TERM\n'
            'while :; do sleep 0.05; done\n'
        )

    def invoke(self, *args, **overrides):
        # Shadow Python and curl in this shell; never run pip or make requests.
        mocks = r"""
python() {
    if [[ $1 == - ]]; then cat >/dev/null; return 0; fi
    echo "$*" >> "$TEST_ROOT/pip"
    [[ "$*" != *example.invalid* ]]
}
curl() {
    for i in {1..100}; do
        if [[ -s "$TEST_ROOT/server" ]]; then echo 200; return; fi
        sleep 0.01
    done
    return 1
}
source "$0" "$@"
"""
        env = dict(
            PATH=os.environ["PATH"],
            PORT="18783",
            MODEL_PATH=str(self.root),
            OUTPUT_DIR=str(self.root / "runs"),
            TEST_ROOT=str(self.root),
        )
        env.update(overrides)
        return subprocess.run(
            ["bash", "-c", mocks, str(self.example / args[0]), *args[1:]],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )

    def test_check_stops_after_health(self):
        result = self.invoke("runtime.sh", "check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("HTTP 200 /health", result.stdout)
        self.assertEqual((self.root / "server").read_text().strip(), "0 18783")
        self.assertTrue((self.root / "stopped").exists())

    def test_reject_invalid_input_before_launch(self):
        for arg, env in [
            ("benchmark", {}),
            ("serve", {"PORT": "0"}),
            ("serve", {"MODEL_PATH": "relative"}),
        ]:
            self.assertNotEqual(self.invoke("runtime.sh", arg, **env).returncode, 0)
        self.assertFalse((self.root / "server").exists())

    def test_hash_lock_survives_fallback(self):
        result = self.invoke(
            "install.sh", WHISPER_PIP_MIRROR="https://example.invalid/simple"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = (self.root / "pip").read_text().splitlines()
        self.assertIn("uninstall -y torchcodec", calls[0])
        self.assertIn("example.invalid", calls[1])
        self.assertIn("https://pypi.org/simple", calls[2])
        for call in calls[1:3]:
            self.assertIn("--require-hashes", call)
            self.assertIn("examples/whisper_c550/requirements.txt", call)
        self.assertIn("--no-build-isolation", calls[-1])

    def test_offline_skips_mirrors(self):
        result = self.invoke(
            "install.sh",
            PIP_NO_INDEX="1",
            WHISPER_PIP_MIRROR="https://example.invalid/simple",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("--index-url", (self.root / "pip").read_text())


if __name__ == "__main__":
    unittest.main()
