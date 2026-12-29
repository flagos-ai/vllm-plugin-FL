# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Run the checkpoint selection and publication paths with tiny CPU fixtures."""

import hashlib
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock


def write_files(root, files):
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def digests(files):
    return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


class TestPreparation(unittest.TestCase):
    def setUp(self):
        repo = Path(__file__).resolve().parents[3]
        tool = runpy.run_path(str(repo / "examples/cosyvoice3_c550_prepare.py"))
        self.prepare = tool["prepare_model"]
        self.raw = {name: name.encode() for name in tool["CHECKSUMS"]}
        self.assertEqual(len(self.raw), 12)
        self.assertEqual(
            set(tool["PUBLIC_FILES"]) - self.raw.keys(), {"configuration.json"}
        )
        self.speech = {"config.json": b"5.17.0", "model.safetensors": b"speech"}
        self.fetch = Mock(side_effect=lambda dest: write_files(dest, self.raw))
        self.export = Mock(
            side_effect=lambda dest: write_files(dest / "vllm", self.speech)
        )
        self.prepare.__globals__.update(
            CHECKSUMS=digests(self.raw),
            EXPORTED=digests(self.speech),
            fetch_model=self.fetch,
            export_model=self.export,
            check_environment=Mock(),
        )
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / "model"
        self.model.mkdir()
        self.work = Path(tmp.name) / "work"
        self.marker = self.work / "results/verified-model-dir"
        self.marker.parent.mkdir(parents=True)
        self.marker.write_text("/stale\n")

    def select(self, model=None):
        self.prepare(model or self.model, "source", self.work, self.model)
        selected = Path(self.marker.read_text().strip())
        if selected != self.model:
            self.assertEqual(selected.parent, self.work)
            self.assertRegex(selected.name, r"^model-[a-z0-9_]{8}$")
        return selected

    def test_valid_export_without_optional_configuration(self):
        write_files(self.model, self.raw)
        write_files(self.model / "vllm", self.speech)
        self.assertEqual(self.select(), self.model)
        self.fetch.assert_not_called()
        self.export.assert_not_called()

    def test_old_config_is_rebuilt_once_without_replacing_the_original(self):
        write_files(self.model, self.raw)
        write_files(self.model / "vllm", {**self.speech, "config.json": b"5.15.0"})
        chosen = self.select()
        self.assertEqual((self.model / "vllm/config.json").read_bytes(), b"5.15.0")
        self.assertEqual((chosen / "vllm/config.json").read_bytes(), b"5.17.0")
        self.assertEqual(self.select(), chosen)
        self.fetch.assert_not_called()
        self.export.assert_called_once()

    def test_custom_source_and_conflicting_legacy_export(self):
        legacy = self.work / "model"
        write_files(legacy, self.raw)
        (legacy / "vllm").write_text("leave in place")
        chosen = self.select(legacy)
        self.assertEqual((legacy / "vllm").read_text(), "leave in place")
        self.assertEqual(self.select(), chosen)
        self.fetch.assert_not_called()
        self.export.assert_called_once()

    def test_valid_custom_export_is_copied_once_to_a_shared_path(self):
        custom = self.model.parent / "provided"
        write_files(custom, self.raw)
        write_files(custom / "vllm", self.speech)
        chosen = self.select(custom)
        self.assertEqual(chosen.parent, self.work)
        self.assertEqual(self.select(custom), chosen)
        self.fetch.assert_not_called()
        self.export.assert_not_called()

    def test_corrupt_tokenizer_and_broken_links_never_trigger_download(self):
        write_files(self.model, self.raw)
        write_files(self.model / "vllm", self.speech)
        tokenizer = self.model / "CosyVoice-BlankEN/vocab.json"
        tokenizer.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            self.select()
        tokenizer.unlink()
        tokenizer.symlink_to("missing")
        with self.assertRaisesRegex(ValueError, "Missing or broken"):
            self.select()
        self.fetch.assert_not_called()
        self.export.assert_not_called()
        self.assertFalse(self.marker.exists())

    def test_incomplete_cached_source_stops_download(self):
        write_files(self.work / "model", {"llm.pt": b"partial"})
        with self.assertRaisesRegex(ValueError, "complete 2512"):
            self.select()
        self.assertFalse(self.marker.exists())
        self.fetch.assert_not_called()

    def test_download_and_reuse(self):
        chosen = self.select()
        self.assertEqual(self.select(), chosen)
        self.fetch.assert_called_once()
        self.export.assert_called_once()

    def test_failed_download_invalidates_the_marker(self):
        self.fetch.side_effect = ValueError("Incomplete download")
        with self.assertRaisesRegex(ValueError, "Incomplete download"):
            self.select()
        self.export.assert_not_called()
        self.assertFalse(self.marker.exists())
        self.assertEqual(list(self.work.iterdir()), [self.marker.parent])

    def test_failed_export_publishes_nothing(self):
        self.export.side_effect = lambda dest: write_files(
            dest / "vllm", {"config.json": b"bad"}
        )
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            self.select()
        self.assertFalse(self.marker.exists())
        self.assertEqual(list(self.work.iterdir()), [self.marker.parent])
