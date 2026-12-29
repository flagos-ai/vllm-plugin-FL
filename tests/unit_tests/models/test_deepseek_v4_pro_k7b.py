# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""CPU-only regressions for the K7b launcher, scheduler controls and clients."""

import json
import runpy
import shlex
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "examples/deepseek_v4_pro_metax.py"
RUNTIME = ROOT / "vllm_fl/models/deepseek_v4_k7b"
CLIENTS = EXAMPLE.parent / "deepseek_v4_pro_k7b"


def load():
    with patch.object(sys, "path", [str(RUNTIME), *sys.path]):
        prepare = runpy.run_path(str(RUNTIME / "prepare.py"))
        from k7b_adapter import compose

        return prepare, compose


def launcher(profile, rank):
    import io
    from contextlib import redirect_stdout

    args = [
        str(EXAMPLE),
        "--mode",
        "k7b",
        "--dry-run",
        "--model",
        "/model",
        "--profile",
        profile,
        "--node-ip",
        f"pp{rank}",
        "--master-addr",
        "pp0",
        "--node-rank",
        str(rank),
    ]
    output = io.StringIO()
    with patch.object(sys, "argv", args), redirect_stdout(output):
        runpy.run_path(str(EXAMPLE), run_name="__main__")
    return shlex.split(output.getvalue())


class TestK7b(unittest.TestCase):
    def test_component_and_native_images_are_pinned(self):
        recipes = (CLIENTS / "Dockerfile").read_text().splitlines()
        names = [line.split("=", 1)[0] for line in recipes if line.startswith("ARG ")]
        self.assertEqual(names, ["ARG FLAGOS_IMAGE", "ARG METAX_IMAGE"])
        for line in recipes:
            if line.startswith("ARG "):
                self.assertRegex(line, r"@sha256:[a-f0-9]{64}$")

    def test_plan(self):
        for profile, ctx in (("short", 8192), ("mid", 17408), ("long", 66560)):
            for rank in range(4):
                with self.subTest(profile=profile, rank=rank):
                    argv = launcher(profile, rank)

                    def opt(n, argv=argv):
                        return argv[argv.index("--" + n) + 1]

                    self.assertEqual(opt("max-num-seqs"), "64")
                    self.assertEqual(opt("max-num-batched-tokens"), "1024")
                    self.assertEqual(opt("long-prefill-token-threshold"), "128")
                    self.assertEqual(opt("pipeline-parallel-size"), "4")
                    self.assertEqual(opt("tensor-parallel-size"), "8")
                    self.assertEqual(opt("max-model-len"), str(ctx))
                    self.assertEqual("--headless" in argv, rank != 0)
                    self.assertEqual("--kv-cache-memory-bytes" in argv, ctx == 66560)
                    self.assertNotIn("--hf-overrides", argv)
                    self.assertNotIn("--enforce-eager", argv)
                    self.assertNotIn("--trust-remote-code", argv)
                    graph = json.loads(opt("compilation-config"))
                    self.assertEqual(
                        graph["cudagraph_capture_sizes"],
                        [*range(1, 17), 24, 29, 32, 48, 64],
                    )
                    self.assertEqual(graph["cudagraph_mode"], "FULL_DECODE_ONLY")

    def test_controls(self):
        prep, _ = load()
        for profile in ("short", "mid", "long"):
            with TemporaryDirectory() as temp:
                controls = prep["controls"](Path(temp), profile)

                def number(k, controls=controls):
                    return int(Path(controls[f"DSV4_{k}_FILE"]).read_text())

                self.assertEqual(number("PP_PREFILL_LIMIT"), 256)
                self.assertEqual(number("PP_DECODE_BATCH"), 16)
                self.assertEqual(number("PP_DEPTH"), 4)
                self.assertEqual(number("METADATA_GRAPH"), 2)
                self.assertEqual(
                    "DSV4_64K_ADMISSION_FILE" in controls, profile == "long"
                )
                if profile == "long":
                    self.assertEqual(number("64K_ADMISSION"), 18)

    def test_native_source_guard(self):
        _, module = load()
        with self.assertRaises(ValueError):
            module.build_decode.build_overlay(b"unreviewed source")
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "original.py"
            source.write_bytes(b"x=1")
            destination = root / "composed.py"
            module._copy_source(source, destination)
            destination.write_bytes(b"x=2")
            self.assertEqual(source.read_bytes(), b"x=1")

    def test_hook_position(self):
        _, module = load()
        source = (
            "class GPUModelRunner:\n    @dec\n    def load_model(self):\n        pass\n"
        )
        modified = module._decorate_load_model(source)
        self.assertIn("    @_k7b_after_load\n    @dec", modified)
        compile(modified, "worker.py", "exec")

    def test_group_contract(self):
        worker = runpy.run_path(str(RUNTIME / "worker.py"))
        groups = worker["GROUPS"]
        self.assertEqual(len(set(groups)), 24)
        for required in ("cpp_dispatch", "metadata", "mhc_mix", "serving_tuners"):
            self.assertIn(required, groups)

    def test_workers(self):
        verify = runpy.run_path(str(CLIENTS / "verify.py"))
        with TemporaryDirectory() as temp:
            folders = [Path(temp) / str(i) for i in range(4)]
            for root in folders:
                root.mkdir()
            for rank in range(32):
                record = {
                    "rank": rank,
                    "world_size": 32,
                    "groups": list(range(24)),
                    "source_sha256": {"a": "a", "b": "b", "c": "c", "d": "d"},
                    "pid": rank + 10,
                    "profile": "short",
                }
                file = folders[rank // 8] / f"rank-{rank}.json"
                file.write_text(json.dumps(record))
            verify["check"](folders)
            record["rank"] = 0
            file.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                verify["check"](folders)

    def test_eval_boundary(self):
        client = runpy.run_path(str(CLIENTS / "accuracy.py"))
        self.assertEqual(
            client["budget"]("gpqa_diamond_generative_cot", 127, 2729), 63831
        )
        with self.assertRaises(ValueError):
            client["budget"]("math_500", 127, 2729)
        self.assertEqual(client["budget"]("math_500", 3, 2560), 64000)

    def test_round_audit(self):
        client = runpy.run_path(str(CLIENTS / "benchmark.py"))
        args = SimpleNamespace(
            host="127.0.0.1", port=8000, model="example", tokenizer="/model"
        )
        cmd = client["build_command"](args, 4096, "out", "file", 64)
        self.assertEqual(cmd[cmd.index("--num-prompts") + 1], "64")
        raw = dict.fromkeys(client["METRICS"], 1)
        raw.update(
            model_id=args.model,
            tokenizer_id=args.tokenizer,
            num_prompts=64,
            max_concurrency=64,
            completed=64,
            failed=0,
            total_output_tokens=65536,
            total_input_tokens=65536,
            output_lens=[1024] * 64,
            input_lens=[1024] * 64,
            errors=[""] * 64,
            ttfts=[0.001] * 64,
            itls=[[1.023]] * 64,
            duration=64,
            output_throughput=1024,
            total_token_throughput=2048,
        )
        with TemporaryDirectory() as temp:
            f = Path(temp) / "result.json"
            f.write_text(json.dumps(raw))
            self.assertEqual(client["read_round"](f, args, 1024, 64)["completed"], 64)
            raw["mean_tpot_ms"] = 1.25
            f.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):
                client["read_round"](f, args, 1024, 64)
