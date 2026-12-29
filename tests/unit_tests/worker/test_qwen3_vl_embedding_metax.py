# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU contracts and an optional C550 write check."""

import importlib.util
import json
import math
import os
import shlex
import subprocess
import sys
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
        tl.load = lambda p: p.data[p.offset]
        tl.store = lambda p, x: p.data.__setitem__(p.offset, x)
        tl.program_id = lambda axis: tl.token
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
                tl.lane = col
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


if __name__ == "__main__":
    unittest.main()
