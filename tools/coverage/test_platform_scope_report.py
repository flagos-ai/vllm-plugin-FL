# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import platform_scope_report as scope


def entry(hits, misses):
    return {
        "executed_lines": hits,
        "missing_lines": misses,
        "excluded_lines": [],
        "summary": scope.summary(len(hits), len(misses), 0),
    }


def report(files):
    return {
        "meta": {"branch_coverage": False, "show_contexts": False},
        "files": files,
        "totals": {},
    }


class TestScope(unittest.TestCase):
    def test_paths_and_aliases(self):
        files = {
            scope.VENDOR + "__init__.py": entry([1], []),
            scope.VENDOR + "cuda/ops.py": entry([1], [2]),
            scope.VENDOR + "gcu/ops.py": entry([1], []),
            r"C:\repo\vllm_fl\worker\nvidia_worker.py": entry([1], [2]),
            "vllm_fl/kv_cache/ascend/cache.py": entry([], [1]),
            "vllm_fl/shared.py": entry([], [1]),
        }
        for vendor, counts in [
            ("nvidia", (3, 6)),
            ("enflame", (2, 3)),
            ("hygon", (1, 2)),
        ]:
            with self.subTest(vendor=vendor):
                data = report(files)
                scope.scope_report(data, vendor)
                self.assertEqual(
                    data["totals"], scope.summary(counts[0], counts[1] - counts[0], 0)
                )

    def test_only_exclusive_bodies_leave_scope(self):
        source = """if device_type == "cuda":
    shared()
if vendor_name in ("iluvatar", "hygon"):
    shared_by_two()
if vendor_name != "hygon":
    foreign()
if device_type == "cuda" and vendor_name == "nvidia":
    foreign()
elif vendor_name == "hygon":
    local()
if vendor_name == "nvidia" or override:
    possible()
if vendor_name == "unknown":
    unknown()
x = a if vendor_name == "nvidia" else b
if vendor_name == "nvidia": single_line()
"""
        self.assertEqual(scope.foreign_lines(source, "hygon"), {6, 8})
        self.assertEqual(scope.foreign_lines(source, "cuda"), {4, 10})

    def test_tensor_fallbacks_remain_applicable(self):
        # Graph helpers can receive CPU tensors on accelerator platforms.
        source = """if value.device.type != "cuda":
    return_cpu_value()
if value.device.type not in ("gcu", "npu"):
    return_cpu_value()
if current_platform.device_type != "cuda":
    non_cuda_platform()
if value.device.type == "npu":
    npu_tensor()
"""
        for vendor in ("metax", "cuda", "hygon"):
            self.assertEqual(scope.foreign_lines(source, vendor), {6, 8})
        self.assertEqual(scope.foreign_lines(source, "gcu"), {8})
        self.assertEqual(scope.foreign_lines(source, "ascend"), set())

    def test_file_regions_and_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = "vllm_fl/platform.py"
            (root / path).parent.mkdir()
            (root / path).write_text(
                'if vendor_name == "hygon":\n    hit()\n    miss()\nshared()\n'
            )
            file = entry([1, 2], [3, 4])
            file["functions"] = {"": entry([1, 2], [3, 4])}
            file["classes"] = {"": entry([1, 2], [3, 4])}
            data = report({path: file})
            scope.scope_report(data, "nvidia", root)
            self.assertEqual(data["totals"]["percent_covered"], 50)
            for region in (file, file["functions"][""], file["classes"][""]):
                self.assertEqual(region["executed_lines"], [1])
                self.assertEqual(region["missing_lines"], [4])
                self.assertEqual(region["summary"], data["totals"])

    def test_reject_invalid_scope(self):
        for platform in ("unknown", "nvidia"):
            with self.assertRaises(ValueError):
                scope.scope_report(
                    report({scope.VENDOR + "gcu/a.py": entry([1], [])}), platform
                )

    def test_cli_preserves_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.json"
            output = Path(tmp) / "applicable.json"
            data = report(
                {
                    "vllm_fl/shared.py": entry([1], [2]),
                    scope.VENDOR + "musa/a.py": entry([1], []),
                }
            )
            data["totals"] = scope.summary(2, 1, 0)
            original = json.dumps(data)
            raw.write_text(original)
            cmd = [sys.executable, scope.__file__, "nvidia", str(raw)]
            subprocess.run([*cmd, str(output)], check=True, capture_output=True)
            self.assertEqual(
                json.loads(output.read_text())["totals"]["num_statements"], 2
            )
            self.assertNotEqual(
                subprocess.run([*cmd, str(raw)], capture_output=True).returncode, 0
            )
            self.assertEqual(raw.read_text(), original)
