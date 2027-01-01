# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU contracts and an optional C550 write check."""

import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "vllm_fl/models/qwen3_vl_embedding.py"
KERNEL = ROOT / (
    "vllm_fl/dispatch/backends/vendor/metax/impl/attention/ops/qwen3_vl_embedding.py"
)
LAUNCH = ROOT / "examples/qwen3_vl_embedding_metax/launch.sh"


def load(path):
    spec = importlib.util.spec_from_file_location("embedding_test_target", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


profile = load(MODEL)
evaluate = load(LAUNCH.with_name("evaluate.py"))
retrieval = load(LAUNCH.with_name("retrieval.py"))
with patch.dict(sys.modules, {"evaluate": evaluate}):
    service = load(LAUNCH.with_name("prepare_service.py"))


class Tensor:
    device = SimpleNamespace(type="cuda")
    layout = "strided"

    def __init__(self, shape, stride, ptr, offset=0, dtype="bf16"):
        self.shape = shape
        self.ndim = len(shape)
        self.steps = stride
        self.ptr = ptr
        self.offset = offset
        self.dtype = dtype

    def stride(self, axis=None):
        return self.steps if axis is None else self.steps[axis]

    def numel(self):
        return math.prod(self.shape)

    def storage_offset(self):
        return self.offset

    def untyped_storage(self):
        return SimpleNamespace(data_ptr=lambda: self.ptr)

    def is_contiguous(self):
        return self.steps == (1,)

    def is_neg(self):
        return False

    def is_conj(self):
        return False


class ProfileTests(unittest.TestCase):
    def test_pinned_torch_runtime(self):
        check = load(LAUNCH.with_name("preflight.py")).check_torch
        primary = "2.10.0+metax3.9.0.8"
        other = "2.10.0+metax3.8.1.0"
        with patch.dict(os.environ, clear=True):
            check(primary)
            for bad in (other, "2.10.0", "2.10.0+cpu"):
                with self.assertRaisesRegex(RuntimeError, "Expected torch"):
                    check(bad)
            os.environ["E1_TORCH_VERSION"] = other
            check(other)
            with self.assertRaisesRegex(RuntimeError, "Expected torch"):
                check(primary)
            os.environ["E1_TORCH_VERSION"] = "2.10.0+cpu"
            with self.assertRaisesRegex(RuntimeError, "Unsupported"):
                check("2.10.0+cpu")

    def test_container_local_launcher(self):
        script = LAUNCH.with_name("serve.sh")
        for args, env in (
            (["native"], {}),
            (["archive", "retrieval"], {}),
            ([], {"GPU": "0,1"}),
            ([], {"PORT": "65536"}),
        ):
            result = subprocess.run(
                ["bash", str(script), *args],
                env={**os.environ, **env},
                capture_output=True,
            )
            self.assertEqual(result.returncode, 2)

    def test_installed_plugin_and_distribution(self):
        preflight = load(LAUNCH.with_name("preflight.py"))
        site = ROOT / ".qwen-e1"
        path = site / "vllm_fl/__init__.py"
        plugin = SimpleNamespace(
            __file__=str(path), register=object(), register_model=object()
        )
        functions = {
            "vllm.platform_plugins": plugin.register,
            "vllm.general_plugins": plugin.register_model,
        }

        def entries(group):
            return [SimpleNamespace(name="fl", load=lambda: functions[group])]

        with (
            patch.dict(os.environ, {"E1_SITE": str(site)}),
            patch.dict(sys.modules, {"vllm_fl": plugin}),
            patch.object(preflight.metadata, "entry_points", entries),
            patch.object(preflight.metadata, "distribution") as dist,
        ):
            dist.return_value.locate_file.return_value = site
            self.assertEqual(preflight.fl(), path)
            dist.return_value.locate_file.return_value = ROOT
            with self.assertRaisesRegex(RuntimeError, "distribution"):
                preflight.fl()
            plugin.__file__ = str(ROOT / "vllm_fl/__init__.py")
            with self.assertRaisesRegex(RuntimeError, "Wrong plugin"):
                preflight.fl()

    def test_prepare_pinned_inputs(self):
        prepare = load(LAUNCH.with_name("prepare.py"))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(prepare, "fetch") as fetch,
        ):
            folder = Path(tmp)
            prepare.model(folder, True)
            self.assertEqual(fetch.call_count, 19)
            prepare.retrieval(folder, True)
            self.assertEqual(fetch.call_count, 25)
            for call in fetch.call_args_list:
                url, path, sha, check = call.args
                self.assertTrue(check)
                self.assertRegex(
                    url, r"^https://huggingface.co/.+/resolve/[a-f0-9]{40}/"
                )
                self.assertRegex(sha, r"^[a-f0-9]{64}$")
                self.assertTrue(path.is_relative_to(folder))
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            prepare.model(Path(tmp), True)

    def test_opt_in(self):
        with patch.object(profile, "E1_ENABLED", False):
            self.assertFalse(profile.use_text_profile(None, None))

    def test_worker_scope(self):
        text = SimpleNamespace(hidden_size=4096, num_key_value_heads=8)
        model = SimpleNamespace(
            hf_text_config=text,
            hf_config=SimpleNamespace(model_type="qwen3_vl"),
            runner_type="pooling",
            dtype="torch.bfloat16",
        )
        parallel = SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1
        )
        config = SimpleNamespace(
            model_config=model, parallel_config=parallel, use_v2_model_runner=False
        )
        platform = SimpleNamespace(vendor_name="metax")
        plugin = ModuleType("vllm_fl")
        plugin.envs = SimpleNamespace(USE_FLAGGEMS=True)
        with (
            patch.object(profile, "E1_ENABLED", True),
            patch.dict(sys.modules, {"vllm_fl": plugin}),
        ):
            self.assertTrue(profile.use_text_profile(config, platform))
            for obj, attr, val in (
                (model, "runner_type", "generate"),
                (platform, "vendor_name", "nvidia"),
                (parallel, "tensor_parallel_size", 2),
                (config, "use_v2_model_runner", True),
                (plugin.envs, "USE_FLAGGEMS", False),
            ):
                with patch.object(obj, attr, val), self.assertRaises(ValueError):
                    profile.use_text_profile(config, platform)

    def test_layout_and_fallback(self):
        torch = SimpleNamespace(
            Tensor=Tensor,
            strided="strided",
            bfloat16="bf16",
            float32="fp32",
            int64="i64",
        )
        key = Tensor((304, 8, 128), (6144, 128, 1), 50)
        value = Tensor(key.shape, key.steps, 50, 1024)
        kc = Tensor((20, 16, 8, 128), (33024, 2048, 256, 1), 100)
        vc = Tensor(kc.shape, kc.steps, 100, 128)
        scale = Tensor((), (), 500, dtype="fp32")
        slots = Tensor((297,), (1,), 120, dtype="i64")

        def valid(mode="auto"):
            return profile.can_write_packed(
                key, value, kc, vc, slots, mode, scale, scale, torch
            )

        self.assertTrue(valid())
        self.assertFalse(valid("fp8"))
        with patch.object(slots, "shape", (0,)):
            self.assertTrue(valid())
        for obj, attr, val in (
            (vc, "ptr", 101),
            (vc, "offset", 64),
            (kc, "steps", (32768, 1024, 128, 1)),
            (value, "ptr", 100),
            (value, "dtype", "fp16"),
            (slots, "dtype", "i32"),
            (slots, "steps", (2,)),
            (slots, "shape", (305,)),
            (key, "steps", (512, 128, 1)),
            (key, "device", SimpleNamespace(type="cpu")),
        ):
            with patch.object(obj, attr, val):
                self.assertFalse(valid(), attr)

    def test_launcher(self):
        env = dict(
            os.environ, MODEL_DIR="/checkpoint with space", GPU="1", PORT="18091"
        )
        args = ["bash", str(LAUNCH), "--dry-run"]
        command = shlex.split(subprocess.check_output(args, env=env, text=True))
        self.assertIn(env["MODEL_DIR"], command)
        self.assertEqual(command[command.index("--port") + 1], "18091")
        self.assertEqual(command[command.index("--runner") + 1], "pooling")
        graph = json.loads(command[command.index("--compilation-config") + 1])
        sizes = graph["cudagraph_capture_sizes"]
        self.assertEqual(len(set(sizes)), 51)
        self.assertEqual(max(sizes), 512)
        limits = json.loads(command[command.index("--limit-mm-per-prompt") + 1])
        self.assertEqual(limits, {"image": 0, "video": 0})
        for invalid in ({"GPU": "0,1"}, {"PORT": "65536"}):
            result = subprocess.run(args, env={**env, **invalid}, capture_output=True)
            self.assertEqual(result.returncode, 2)

    def test_trace_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            logs = root / "traces"
            logs.mkdir()
            profile_dir = root / "results/profile"
            checks = []
            for size in evaluate.RATES:
                folder = profile_dir / str(size)
                folder.mkdir(parents=True)
                trace = logs / f"{size}.json"
                trace.write_text("trace")
                item = dict(
                    length=size,
                    mode="native",
                    trace=trace.name,
                    requests=16,
                    sha256=evaluate.digest(trace),
                )
                for name, count in (("warmup", 8), ("requests", 16)):
                    receipt = folder / f"{name}.json"
                    receipt.write_text(
                        json.dumps(
                            [dict(index=i, request=str(i)) for i in range(count)]
                        )
                    )
                    item[name + "_sha256"] = evaluate.digest(receipt)
                checks.append(item)
            (profile_dir / "summary.json").write_text(json.dumps(checks))
            self.assertEqual(len(evaluate.verify_capture(root, "native")), 72)
            with self.assertRaises(ValueError):
                evaluate.verify_capture(root, "archive")
            receipt.write_text("[]")
            with self.assertRaises(ValueError):
                evaluate.verify_capture(root, "native")

    def test_presets(self):
        args = ["bash", str(LAUNCH), "--dry-run"]
        for preset, model in (
            ("archive", evaluate.MODEL),
            ("native", evaluate.MODEL),
            ("retrieval", "Qwen/" + evaluate.MODEL),
        ):
            env = dict(
                os.environ,
                MODEL_DIR="/model",
                PORT="12345",
                GPU="0",
                E1_PRESET=preset,
                E1_TRACE_DIR="/work/traces",
            )
            command = shlex.split(subprocess.check_output(args, env=env, text=True))
            self.assertEqual(command[command.index("--served-model-name") + 1], model)
            self.assertEqual(
                json.loads(command[command.index("--limit-mm-per-prompt") + 1]),
                dict(image=2, video=1),
            )
            self.assertEqual(
                json.loads(command[command.index("--profiler-config") + 1])[
                    "torch_profiler_dir"
                ],
                "/work/traces",
            )
            self.assertEqual(
                command[command.index("--max-num-batched-tokens") + 1], "2048"
            )

    def test_prepare_service_receipts(self):
        for options, lengths in (
            ([], list(evaluate.RATES)),
            (["--lengths", "1024", "4096"], [1024, 4096]),
        ):
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.object(evaluate, "RESULTS", Path(tmp)),
                patch.object(evaluate, "request") as request,
                patch.object(evaluate, "payloads") as payloads,
                patch.object(evaluate, "replay") as replay,
                patch.dict(os.environ, E1_PRESET="archive"),
                patch.object(sys, "argv", ["prepare", *options]),
                patch("builtins.print"),
            ):
                request.side_effect = [
                    b"",
                    json.dumps({"data": [{"id": evaluate.MODEL}]}),
                ]
                payloads.side_effect = lambda length, phase: (
                    [b"request"] * (8 if phase == "warmup" else 16)
                )
                replay.side_effect = lambda length, bodies: [
                    {"index": i} for i in range(len(bodies))
                ]
                service.main()
                self.assertEqual(
                    [c.args for c in request.call_args_list],
                    [("health",), ("v1/models",)],
                )
                folder = Path(tmp) / "startup-preparation"
                data = json.loads((folder / "summary.json").read_bytes())
                self.assertEqual(data["completed"], len(lengths) * 24)
                self.assertFalse(data["profiler_enabled"])
                self.assertGreater(data["elapsed_s"], 0)
                self.assertFalse((Path(tmp) / "bench").exists())
                self.assertEqual(
                    [(x["length"], x["requests"]) for x in data["preparation"]],
                    [(length, count) for length in lengths for count in (8, 16)],
                )
                for item in data["preparation"]:
                    n, phase = item["length"], item["input_set"]
                    receipt = folder / f"{n}-{phase}.json"
                    self.assertEqual(item["receipt_sha256"], evaluate.digest(receipt))
                    self.assertEqual(
                        item["input_sha256"],
                        evaluate.REFERENCE["workloads"][str(n)][phase],
                    )
                    self.assertEqual(
                        len(json.loads(receipt.read_bytes())), item["requests"]
                    )

    def test_prepare_service_failure(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(evaluate, "RESULTS", Path(tmp)),
            patch.object(evaluate, "request") as request,
            patch.object(evaluate, "payloads", return_value=[b"test"] * 8),
            patch.object(evaluate, "replay", return_value=[]),
        ):
            with (Path(tmp) / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    service.prepare([1024])
            request.assert_not_called()
            request.side_effect = [
                b"",
                b'{"data":[]}',
                b"",
                json.dumps({"data": [{"id": evaluate.MODEL}]}),
            ]
            with self.assertRaisesRegex(RuntimeError, "archive"):
                service.prepare([1024])
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                service.prepare([1024])
            self.assertFalse((Path(tmp) / "startup-preparation/summary.json").exists())
            (Path(tmp) / "bench").mkdir()
            with self.assertRaises(FileExistsError):
                service.prepare([1024])

    def test_bench_length_selection(self):
        for action, options, expected in (
            ("bench", [], [1024, 4096, 16384]),
            ("bench", ["--lengths", "1024", "4096"], [1024, 4096]),
            ("bench", ["--lengths", "4096", "1024"], [4096, 1024]),
            ("profile", [], [1024, 4096, 16384]),
        ):
            with (
                self.subTest(action=action, options=options),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(evaluate, "RESULTS", Path(tmp)),
                patch.object(evaluate, "request") as request,
                patch.object(evaluate, "bench") as bench,
                patch.object(evaluate, "capture") as capture,
                patch.dict(os.environ, E1_PRESET="archive"),
                patch.object(sys, "argv", ["evaluate", action, *options]),
                patch("builtins.print"),
            ):
                request.return_value = json.dumps({"data": [{"id": evaluate.MODEL}]})
                bench.side_effect = lambda n, out: dict(length=n, passed=True)
                capture.side_effect = lambda n, out: dict(length=n)
                self.assertEqual(evaluate.main(), 0)
                (capture if action == "bench" else bench).assert_not_called()
                request.assert_called_once_with("v1/models")
                out = Path(tmp) / action
                rows = json.loads((out / "summary.json").read_bytes())
                self.assertEqual([r["length"] for r in rows], expected)
                self.assertEqual(
                    {int(d.name) for d in out.iterdir() if d.is_dir()}, set(expected)
                )

    def test_length_errors_before_requests(self):
        for args in (
            ["bench", "--lengths"],
            ["bench", "--lengths", "512"],
            ["bench", "--lengths", "1024", "1024"],
            ["bench", "--lengths", "4096", "--lengths", "4096"],
            ["prepare", "--lengths", "4096", "4096"],
            ["profile", "--lengths", "1024"],
            ["retrieval", "--lengths", "4096"],
            ["review", "--lengths", "16384"],
        ):
            prepare = args[0] == "prepare"
            argv = args if prepare else ["evaluate", *args]
            with (
                self.subTest(args=args),
                patch.dict(os.environ, E1_PRESET="archive"),
                patch.object(sys, "argv", argv),
                patch.object(sys, "stderr"),
                patch.object(evaluate, "request") as request,
            ):
                with self.assertRaises(SystemExit) as error:
                    (service if prepare else evaluate).main()
                self.assertEqual(error.exception.code, 2)
                request.assert_not_called()

    def test_workload_checks(self):
        for length in (1024, 4096, 16384):
            with patch.dict(os.environ, PORT="12345"):
                cmd = evaluate.benchmark_command(length, Path("/results"))
            for flag, expected in (
                ("--max-concurrency", "8"),
                ("--random-input-len", str(length)),
                ("--num-prompts", "1024"),
                ("--num-warmups", "0"),
            ):
                self.assertEqual(cmd[cmd.index(flag) + 1], expected)
        sizes = [1043] * 1024
        sizes[0] -= 1
        ref = dict(
            total=sum(sizes), lengths=hashlib.sha256(evaluate.encode(sizes)).hexdigest()
        )
        response = dict(
            num_prompts=1024,
            completed=1024,
            max_concurrency=8,
            model_id=evaluate.MODEL,
            tokenizer_id="/model",
            total_input_tokens=sum(sizes),
            errors=[""] * 1024,
            backend=evaluate.BACKEND,
            input_lens=sizes,
            latencies=[0.125] * 1024,
            duration=16,
            mean_e2el_ms=125,
            p99_e2el_ms=125,
            total_token_throughput=sum(sizes) / 16,
        )
        with patch.dict(evaluate.REFERENCE["workloads"], {"1024": ref}):
            self.assertTrue(evaluate.benchmark_metrics(1024, response)["passed"])
            for invalid in (
                dict(input_lens=sizes[::-1]),
                dict(completed=1023),
                dict(mean_e2el_ms=100),
                dict(errors=[""] * 1023 + ["failed"]),
            ):
                with self.assertRaises(ValueError):
                    evaluate.benchmark_metrics(1024, {**response, **invalid})

    def test_self_match_and_missing_target(self):
        self.assertEqual(retrieval.ndcg("same", ["same", "y"], {"y"}, True), 1)
        self.assertAlmostEqual(
            retrieval.ndcg("same", ["same", "y"], {"y"}, False), 1 / math.log2(3)
        )
        self.assertEqual(retrieval.ndcg("x", ["y"], {"absent"}, True), 0)
        self.assertEqual(retrieval.ndcg("x", list(range(11)), {10}, False), 0)

    def test_batched_vectors(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires numpy")

        def local_reply(endpoint, body):
            self.assertEqual(endpoint, "v1/embeddings")
            batch = json.loads(body)["input"]
            data = []
            for i, text in enumerate(batch):
                vector = [0.0] * 4096
                vector[int(text)] = 1.0
                data.append(dict(index=i, embedding=vector))
            return json.dumps(dict(model="test", data=data[::-1])).encode()

        receipts = []
        texts = [str(i) for i in range(17)]
        result = retrieval.embed(texts, "test", local_reply, receipts)
        np.testing.assert_array_equal(result.argmax(axis=1), np.arange(17))
        self.assertEqual([r["batch"] for r in receipts], [16, 1])
        with self.assertRaises(ValueError):
            retrieval.embed(["0"], "different", local_reply, [])

    def test_review_rejects_missing_or_unproven_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.csv"

            def table(count, evidence):
                with path.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["id", "function", "decision", "evidence"])
                    for k, v in list(evaluate.REFERENCE["operators"].items())[:count]:
                        writer.writerow(
                            [k, v, "hit" if int(k) <= 19 else "mixed", evidence]
                        )

            table(24, "test evidence")
            self.assertFalse(evaluate.review(path)["passed"])
            for count, evidence in ((23, "incomplete"), (24, " ")):
                table(count, evidence)
                with self.assertRaises(ValueError):
                    evaluate.review(path)

    def test_store_address_math(self):
        # Replay each lane of the actual Triton function with scalar stand-ins.
        # Compare the entire allocation, including holes and both guard pages.
        class Slot(int):
            def to(self, dtype):
                return int(self)

        class Pointer:
            def __init__(self, data, offset=0):
                self.data = data
                self.offset = offset

            def __add__(self, index):
                return Pointer(self.data, self.offset + index)

        tl = ModuleType("triton.language")
        tl.int64 = int
        tl.constexpr = int
        tl.load = lambda p: p.data[p.offset]
        tl.store = lambda p, x: p.data.__setitem__(p.offset, x)
        tl.program_id = lambda axis: tl.token if axis == 0 else tl.head
        tl.arange = lambda start, end: tl.lane
        triton = ModuleType("triton")
        triton.language = tl
        triton.jit = lambda fn: fn
        modules = {
            "torch": ModuleType("torch"),
            "triton": triton,
            "triton.language": tl,
        }
        with patch.dict(sys.modules, modules):
            store = load(KERNEL)._store_pair
        stride = 33024
        out = [-1] * (4 * stride)
        expected = out.copy()
        slots = [Slot(s) for s in (0, 15, -1, 16, 31, 32)]
        k = list(range(8 * 2048))
        v = [-x - 10 for x in range(8 * 3072)]
        for token, slot in enumerate(slots):
            tl.token = token
            for col in range(1024):
                tl.head, tl.lane = divmod(col, 128)
                store(
                    Pointer(k),
                    Pointer(v),
                    Pointer(out, stride),
                    Pointer(slots),
                    2048,
                    3072,
                    stride,
                    2,
                )
            if 0 <= slot < 32:
                page, row = divmod(slot, 16)
                for head in range(8):
                    start = (page + 1) * stride + (row * 8 + head) * 256
                    ki = token * 2048 + head * 128
                    vi = token * 3072 + head * 128
                    expected[start : start + 256] = k[ki : ki + 128] + v[vi : vi + 128]
        self.assertEqual(out, expected)

    @unittest.skipUnless(os.getenv("RUN_C550_TESTS") == "1", "requires C550")
    def test_device_write(self):
        import torch

        self.assertIn("metax", torch.__version__.lower())
        options = {"device": "cuda", "dtype": torch.bfloat16}
        raw = torch.randn(8, 3, 8, 128, **options)
        key, value = raw[:, 1], raw[:, 2]
        buf = torch.zeros(4, 16, 8, 256, **options)
        expected = buf.clone()
        kc, vc = buf[1:-1].split(128, dim=-1)
        scale = torch.ones((), device="cuda", dtype=torch.float32)
        slots = torch.tensor([0, -1, 16, 31], dtype=torch.long, device="cuda")
        self.assertTrue(
            profile.can_write_packed(
                key, value, kc, vc, slots, "auto", scale, scale, torch
            )
        )
        load(KERNEL).write_packed(key, value, kc, slots)
        for i, slot in enumerate([0, -1, 16, 31]):
            if slot >= 0:
                expected[1 + slot // 16, slot % 16] = torch.cat((key[i], value[i]), -1)
        self.assertTrue(torch.equal(buf, expected))

    @unittest.skipUnless(os.getenv("RUN_C550_TESTS") == "1", "requires C550")
    def test_cached_graph_reads_current_slots(self):
        import torch

        self.assertIn("metax", torch.__version__.lower())
        writer = load(KERNEL).write_packed
        raw = torch.randn(304, 3, 8, 128, device="cuda", dtype=torch.bfloat16)
        key, value = raw[:, 1], raw[:, 2]
        view = torch.zeros(22, 16, 8, 256, device="cuda", dtype=torch.bfloat16)
        kc = view[1:-1, :, :, :128]
        mapping = torch.arange(297, dtype=torch.long, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            writer(key, value, kc, mapping)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            writer(key, value, kc, mapping)
        for shift in (0, 7):
            slots = [-1 if i % 11 == 0 else (i + shift) % 297 for i in range(297)]
            view.zero_()
            mapping.copy_(torch.tensor(slots, device="cuda", dtype=torch.long))
            graph.replay()
            expected = torch.zeros_like(view)
            valid = mapping >= 0
            dst = mapping[valid]
            expected[1 + dst // 16, dst % 16] = torch.cat(
                (key[:297][valid], value[:297][valid]), dim=-1
            )
            self.assertTrue(torch.equal(view, expected))


if __name__ == "__main__":
    unittest.main()
