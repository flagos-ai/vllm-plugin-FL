# SPDX-License-Identifier: Apache-2.0
"""CPU-only launch and observer checks. No model, vLLM or device needed."""

import importlib
import json
import os
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import launch
import native_check
import native_evidence
import native_launch
import native_moe

HOSTS = {"p0": "192.0.2.1", "p1": "192.0.2.2", "d0": "192.0.2.3", "d1": "192.0.2.4"}
ENV = {
    **{role.upper() + "_IP": addr for role, addr in HOSTS.items()},
    "PROFILE": "short",
    "PD_IFACE": "ib0",
    "PD_HCA": "cx0",
    "PD_GID": "3",
    "VLLM_USE_FLAGGEMS": "1",
    "VLLM_PLUGINS": "fl",
    "FLAGCX_LIB_PATH": "disabled",
    "PYTHONPATH": "unused",
}


def arg(args, name):
    return args[args.index(name) + 1]


class LaunchTests(unittest.TestCase):
    def test_short_parity(self):
        for role in HOSTS:
            with self.subTest(role=role):
                args, env = native_launch.plan(dict(ENV, ROLE=role))
                reference = launch.worker_args(role, "short", HOSTS)
                prefill = role.startswith("p")
                kv = json.loads(arg(args, "--kv-transfer-config"))
                self.assertEqual(kv["kv_connector"], "MooncakeConnector")
                self.assertEqual(
                    kv["kv_connector_extra_config"]["mooncake_protocol"], "rdma"
                )
                self.assertEqual(
                    kv["engine_id"], "glm52-prefill" if prefill else "glm52-decode"
                )
                self.assertEqual(arg(args, "--worker-cls"), "native_worker.Rank0Only")
                self.assertEqual(arg(args, "--block-size"), "64")
                self.assertEqual(
                    json.loads(arg(args, "--attention-config")),
                    {"indexer_kv_dtype": "fp8"},
                )
                # Compare every remaining argument, including all graph sizes.
                for option in ("--worker-cls", "--attention-config", "--block-size"):
                    pos = args.index(option)
                    del args[pos : pos + 2]
                args[args.index("--kv-transfer-config") + 1] = arg(
                    reference, "--kv-transfer-config"
                )
                self.assertEqual(args, reference)
                self.assertEqual(env["VLLM_PLUGINS"].split(","), native_check.PLUGINS)
                self.assertEqual(env["VLLM_METAX_SUPPORTS_FP8"], "1")
                self.assertEqual(env["VLLM_MOONCAKE_BOOTSTRAP_PORT"], "28998")
                self.assertEqual(
                    env["VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"], "256" if prefill else "64"
                )
                self.assertNotIn("VLLM_USE_FLAGGEMS", env)
                self.assertFalse(any(k.startswith(("FLAG", "VLLM_FL_")) for k in env))
                self.assertEqual(
                    env["PYTHONPATH"], "/opt/native/site:/opt/vllm:/glm:/opt/native"
                )

    def test_reject_wrong_deployment(self):
        for bad in (
            {"PROFILE": "long"},
            {"ROLE": "x0"},
            {"D1_IP": HOSTS["p0"]},
            {"PD_GID": "-1"},
            {"PD_IFACE": ""},
        ):
            with self.assertRaises(ValueError):
                native_launch.plan({**ENV, "ROLE": "p0", **bad})


class AlignmentTests(unittest.TestCase):
    def test_preserves_all_native_arguments(self):
        args = tuple(object() for _ in range(7))
        received = []
        op = SimpleNamespace(moe_align_block_size=lambda *a: received.append(a))
        fake = SimpleNamespace(ops=SimpleNamespace(_moe_C=op))
        with patch.dict(sys.modules, {"torch": fake}):
            native_moe.align(*args, scatter_idx=None)
            native_moe.align(*args[:6])
        self.assertEqual(received, [args, (*args[:6], None)])

    def test_never_discards_scatter_output(self):
        with self.assertRaises(NotImplementedError):
            native_moe.align(*range(7), scatter_idx=object())

    def test_checks_active_adapter(self):
        ops = SimpleNamespace(moe_align_block_size=None)
        with patch.dict(sys.modules, {"vllm._custom_ops": ops}):
            with self.assertRaises(RuntimeError):
                native_moe.active()
            ops.moe_align_block_size = native_moe.align
            self.assertEqual(native_moe.active(), native_moe.ALIGNMENT)


class StubWorker:
    def load_model(self, *, load_dummy_weights=False):
        self.calls.append(("load", load_dummy_weights))

    def profile(
        self,
        is_start=True,
        profile_prefix=None,
        *,
        delay_iterations=None,
        max_iterations=None,
    ):
        self.calls.append(
            (self.rank, is_start, profile_prefix, delay_iterations, max_iterations)
        )


class ObserverTests(unittest.TestCase):
    def setUp(self):
        fake = {
            "vllm_metax.v1.worker.gpu_worker": SimpleNamespace(MacaWorker=StubWorker),
            "mcoplib._C": SimpleNamespace(
                __file__="/opt/native/site/mcoplib/_C.abi3.so"
            ),
        }
        overlay = patch.dict(sys.modules, fake)
        overlay.start()
        self.addCleanup(overlay.stop)
        self.module = importlib.import_module("native_worker")
        alignment = patch.object(
            self.module.native_moe,
            "active",
            return_value=self.module.native_moe.ALIGNMENT,
        )
        alignment.start()
        self.addCleanup(alignment.stop)
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        paths = patch.object(self.module, "LOG", self.root)
        paths.start()
        self.addCleanup(paths.stop)
        versions = patch.object(
            self.module, "version", side_effect=native_check.PACKAGES.__getitem__
        )
        versions.start()
        self.addCleanup(versions.stop)

    def observer(self, role, rank):
        obj = self.module.Rank0Only()
        obj.rank, obj.local_rank = rank, rank % 8
        obj.model_runner = SimpleNamespace(model=object())
        obj.calls = []
        cache = type(
            "DeepseekV32IndexerCache", (), {"head_dim": 132, "dtype": "torch.uint8"}
        )
        obj.vllm_config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector="MooncakeConnector",
                engine_id="glm52-prefill" if role[0] == "p" else "glm52-decode",
            ),
            use_v2_model_runner=False,
            cache_config=SimpleNamespace(block_size=64),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=16, pipeline_parallel_size=1
            ),
            attention_config=SimpleNamespace(indexer_kv_dtype="fp8"),
            compilation_config=SimpleNamespace(
                static_forward_context={"k_cache": cache()}
            ),
        )
        return obj

    def test_bind_before_weight_loading(self):
        obj = self.observer("d0", 0)
        with patch.object(
            self.module.native_moe,
            "install",
            side_effect=lambda: obj.calls.append("bind"),
        ):
            obj.load_model()
        self.assertEqual(obj.calls, ["bind", ("load", False)])
        with (
            patch.object(self.module.native_moe, "install", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            obj.load_model()
        self.assertEqual(len(obj.calls), 2)

    def test_all_ranks_only_zero_profiles(self):
        for role in HOSTS:
            start = int(role[1]) * 8
            folder = self.root / role
            folder.mkdir()
            _, env = native_launch.plan(dict(ENV, ROLE=role))
            with patch.object(self.module, "LOG", folder), patch.dict(os.environ, env):
                for rank in range(start, start + 8):
                    obj = self.observer(role, rank)
                    obj.profile(True, "test", delay_iterations=0, max_iterations=3)
                    obj.profile(False)
                    self.assertEqual(
                        obj.calls,
                        [(0, True, "test", 0, 3), (0, False, None, None, None)]
                        if rank == 0
                        else [],
                    )
                    lines = (folder / f"worker-{rank}.jsonl").read_text().splitlines()
                    records = [json.loads(line) for line in lines]
                    self.assertEqual([r["start"] for r in records], [True, False])
                    self.assertTrue(all(r["capture"] == (rank == 0) for r in records))
                    with self.assertRaises(RuntimeError):
                        obj.profile(False)

    def test_overlap_and_engine_scope(self):
        for role in HOSTS:
            _, env = native_launch.plan(dict(ENV, ROLE=role))
            folder = self.root / role
            folder.mkdir()
            start = int(role[1]) * 8
            group = [self.observer(role, i) for i in range(start, start + 8)]
            with patch.object(self.module, "LOG", folder), patch.dict(os.environ, env):
                for flag in (True, False):
                    for worker in group:
                        with patch.object(os, "getpid", return_value=worker.rank + 100):
                            worker.profile(flag)
            workers = native_evidence.workers(folder, role)
            self.assertEqual(len(workers), 8)
            self.assertTrue(all("handoffs" not in row for row in workers))
            p = folder / f"worker-{start}.jsonl"
            p.write_text(
                p.read_text().replace(
                    '"indexer_kv_dtype": "fp8"', '"indexer_kv_dtype": "bf16"'
                )
            )
            with self.assertRaises(RuntimeError):
                native_evidence.workers(folder, role)

    def test_kv_capacity(self):
        for role, minimum in (("p0", 79040), ("d0", 163840)):
            launch_line = shlex.join(native_launch.native_args(role, HOSTS))
            path = self.root / f"{role}.log"
            for n in (minimum, minimum - 64):
                path.write_text(launch_line + f"\nGPU KV cache size: {n:,} tokens\n")
                if n == minimum:
                    self.assertEqual(
                        native_evidence.verify_start(self.root, role, HOSTS), n
                    )
                else:
                    with self.assertRaises(RuntimeError):
                        native_evidence.verify_start(self.root, role, HOSTS)

    def test_reject_foreign_runtime_and_indexer(self):
        _, env = native_launch.plan(dict(ENV, ROLE="d1"))
        with patch.dict(os.environ, env):
            worker = self.observer("d1", 8)
            with (
                patch.dict(sys.modules, {"vllm_fl": SimpleNamespace()}),
                self.assertRaises(RuntimeError),
            ):
                worker.profile(True)
            worker.vllm_config.attention_config.indexer_kv_dtype = "bf16"
            with self.assertRaises(RuntimeError):
                worker.profile(True)
            self.assertFalse(list(self.root.iterdir()))


if __name__ == "__main__":
    unittest.main()
