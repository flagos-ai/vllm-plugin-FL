# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Exercise the public staging step without Docker, network or model files."""

import hashlib
import io
import runpy
import tarfile
import tempfile
import unittest
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
FETCH = runpy.run_path(str(ROOT / "examples/cosyvoice3_r11/fetch.py"))


class TestCosyVoiceBuild(unittest.TestCase):
    @patch("time.sleep")
    @patch("urllib.request.urlopen")
    def test_retry_incomplete_read(self, request, sleep):
        response = request.return_value.__enter__.return_value
        response.read.side_effect = [IncompleteRead(b"partial"), b"complete"]
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "archive"
            expected = hashlib.sha256(b"complete").hexdigest()
            FETCH["fetch"](target, "test-url", expected)
            self.assertEqual(target.read_bytes(), b"complete")
        self.assertEqual(request.call_count, 2)
        self.assertEqual(request.call_args_list[0], request.call_args_list[1])
        sleep.assert_called_once_with(1)

    @patch("time.sleep")
    @patch("urllib.request.urlopen")
    def test_partial_archive_never_published(self, request, sleep):
        response = request.return_value.__enter__.return_value
        response.read.side_effect = IncompleteRead(b"partial")
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "archive"
            with self.assertRaises(IncompleteRead):
                FETCH["fetch"](target, "test-url", "missing")
            self.assertFalse(target.exists())
        self.assertEqual(request.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_digest_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "file"
            sha = hashlib.sha256(b"valid").hexdigest()
            with patch.dict(FETCH["fetch"].__globals__, download=lambda url: b"bad"):
                with self.assertRaises(ValueError):
                    FETCH["fetch"](target, "unused", sha)
                self.assertFalse(target.exists())
                target.write_bytes(b"valid")
                FETCH["fetch"](target, "unused", sha)
                self.assertEqual(target.read_bytes(), b"valid")

    @unittest.skipUnless(hasattr(tarfile, "data_filter"), "build uses Python 3.12")
    def test_training_symlink_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            path = dest / "Test.tar.gz"
            with tarfile.open(path, "w:gz") as src:
                item = tarfile.TarInfo("Test-abc/model.py")
                item.size = 4
                src.addfile(item, io.BytesIO(b"pass"))
                link = tarfile.TarInfo("Test-abc/data")
                link.type = tarfile.SYMTYPE
                link.linkname = "/unused/training"
                src.addfile(link)
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest = {"Repo": ("Example/Test", "abc", expected)}
            with patch.dict(FETCH["sources"].__globals__, ARCHIVES=manifest):
                FETCH["sources"](dest)
            self.assertEqual((dest / "Repo/model.py").read_text(), "pass")
            self.assertFalse((dest / "Repo/data").is_symlink())

    def test_checkpoint_hashes_and_publish(self):
        tool = runpy.run_path(str(ROOT / "examples/cosyvoice3_c550_prepare.py"))
        fetch = tool["fetch_model"]
        self.assertEqual(len(tool["PUBLIC_FILES"]), 13)

        def download(args, check):
            self.assertTrue(check)
            self.assertTrue(args[-1].startswith(tool["MODEL_URL"]))
            Path(args[-2]).write_bytes(b"fixture")

        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.run", download):
            target = Path(tmp) / "checkpoint"
            manifest = {"llm.pt": "0" * 64}
            with patch.dict(fetch.__globals__, PUBLIC_FILES=manifest):
                with self.assertRaises(ValueError):
                    fetch(target)
                self.assertFalse(target.exists())
                manifest["llm.pt"] = hashlib.sha256(b"fixture").hexdigest()
                fetch(target)
                self.assertEqual((target / "llm.pt").read_bytes(), b"fixture")
                with self.assertRaises(FileExistsError):
                    fetch(target)

    def test_operator_tree_is_checked_independently_of_version(self):
        tool = runpy.run_path(str(ROOT / "examples/cosyvoice3_c550_prepare.py"))
        digest = tool["python_digest"]
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp)
            kernel = package / "kernel.py"
            kernel.write_bytes(b"before")
            expected = digest(package, operators=True)
            (package / "_version.py").write_bytes(b"generated")
            self.assertEqual(digest(package, operators=True), expected)
            kernel.write_bytes(b"after")
            self.assertNotEqual(digest(package, operators=True), expected)

    def test_lockfiles_are_disjoint(self):
        lock = {}
        for suffix in ("metax", "public"):
            path = ROOT / f"requirements/cosyvoice3-{suffix}.txt"
            for line in path.read_text().splitlines():
                if not line or line.startswith("#"):
                    continue
                name, version = line.split("==")
                key = name.lower().replace("_", "-")
                self.assertNotIn(key, lock)
                self.assertTrue(version)
                lock[key] = version
        self.assertIn("apache-tvm-ffi", lock)
        self.assertIn("huggingface-hub", lock)


if __name__ == "__main__":
    unittest.main()
