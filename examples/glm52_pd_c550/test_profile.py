# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the launcher, estimator and measurement contract."""

import json
import unittest
from pathlib import Path

import benchmark
import launch
import readiness

ENV = {
    "P0_IP": "192.0.2.1",
    "P1_IP": "192.0.2.2",
    "D0_IP": "192.0.2.3",
    "D1_IP": "192.0.2.4",
    "PD_IFACE": "eth0",
    "PD_HCA": "mlx5_1",
    "PD_GID": "3",
}
HOSTS = launch.addresses(ENV)


def arg(cmd, name):
    return cmd[cmd.index("--" + name) + 1]


class ProfileTest(unittest.TestCase):
    def test_distinct_hosts(self):
        with self.assertRaises(ValueError):
            launch.addresses(dict(ENV, D1_IP=ENV["D0_IP"]))

    def test_all_profiles(self):
        for profile in launch.PROFILES:
            for role in launch.ROLES:
                with self.subTest(profile=profile, role=role):
                    cmd = launch.worker_args(role, profile, HOSTS)
                    self.assertEqual(arg(cmd, "master-addr"), HOSTS[role[0] + "0"])
                    self.assertEqual(arg(cmd, "node-rank"), role[1])
                    self.assertEqual("--headless" in cmd, role[1] == "1")
                    self.assertEqual(arg(cmd, "max-model-len"), "67584")
                    self.assertEqual(
                        arg(cmd, "tensor-parallel-size"),
                        "8" if profile == "long" else "16",
                    )
                    self.assertEqual(
                        "--pipeline-parallel-size" in cmd, profile == "long"
                    )
                    cfg = json.loads(arg(cmd, "kv-transfer-config"))
                    self.assertEqual(
                        cfg["kv_role"],
                        "kv_producer" if role[0] == "p" else "kv_consumer",
                    )
                    self.assertEqual(
                        cfg["kv_connector_extra_config"].get("paired_pp_stages", False),
                        profile == "long",
                    )

    def test_short_projection_dispatch(self):
        for ranks in (set(range(8)), set(range(8, 16))):
            lines = [
                f"GLM52 native routed W2 ran rank={r} batch={b}"
                for r in sorted(ranks)
                for b in (14, 32)
            ]
            readiness.require_short_moe("\n".join(lines), ranks)
            for invalid in ([], lines[1:], lines[:-1], lines[:-1] + lines[:1]):
                with self.assertRaisesRegex(RuntimeError, "projection mismatch"):
                    readiness.require_short_moe("\n".join(invalid), ranks)

    def test_short_is_not_qa(self):
        self.assertEqual(
            arg(launch.worker_args("d0", "short", HOSTS), "max-num-seqs"), "32"
        )
        self.assertEqual(
            arg(launch.worker_args("d0", "mid", HOSTS), "max-num-seqs"), "10"
        )
        self.assertEqual(arg(launch.router_args("short", HOSTS), "d-tokens"), "163840")
        self.assertEqual(arg(launch.router_args("mid", HOSTS), "d-tokens"), "174080")

    def test_communication_and_sampling(self):
        env = launch.runtime_env(dict(ENV, VLLM_USE_FLAGGEMS="1"), "d1", "short", HOSTS)
        self.assertNotIn("VLLM_USE_FLAGGEMS", env)
        self.assertIn("exponential_", env["VLLM_FL_FLAGOS_BLACKLIST"].split(","))
        self.assertEqual(env["VLLM_HOST_IP"], HOSTS["d1"])
        for cc in ("MCCL", "NCCL"):
            self.assertEqual(env[cc + "_MAX_NCHANNELS"], "16")
            self.assertEqual(env[cc + "_CROSS_NIC"], "0")
            self.assertEqual(env[cc + "_IB_HCA"], "mlx5_1")


class MeasurementTest(unittest.TestCase):
    data = {
        "completed": 64,
        "failed": 0,
        "total_input_tokens": 65536,
        "total_output_tokens": 65536,
        "duration": 200,
        "total_token_throughput": 655.36,
        "mean_ttft_ms": 4000,
        "p99_ttft_ms": 9000,
        "mean_tpot_ms": 80,
        "output_throughput": 327.68,
    }

    def test_request_budget(self):
        cmd = benchmark.command(4096, 0, Path("/results"))
        self.assertEqual(arg(cmd, "port"), "9840")
        self.assertEqual(arg(cmd, "num-prompts"), "64")
        self.assertEqual(arg(cmd, "max-concurrency"), "64")
        self.assertEqual(arg(cmd, "random-input-len"), "4096")
        self.assertEqual(arg(cmd, "random-output-len"), "1024")
        self.assertIn("--ignore-eos", cmd)

    def test_incomplete_or_inconsistent_round(self):
        for changes in (
            {"failed": 1},
            {"completed": 63},
            {"duration": 201},
            {"total_output_tokens": 65535},
            {"mean_tpot_ms": float("nan")},
        ):
            with self.assertRaises(ValueError):
                benchmark.validate(dict(self.data, **changes), 1024)

    def test_independent_medians_and_gates(self):
        row = benchmark.validate(self.data, 1024)
        first = [700, 3000, 10000, 60, 350]
        last = [500, 5000, 8000, 70, 250]
        result = benchmark.summarize([first, row, last], 1024)
        self.assertEqual(result["median"], [655.36, 4000, 9000, 70, 327.68])
        self.assertTrue(result["pass"])
        self.assertEqual(result["round_pass"], [True, True, False])
        self.assertFalse(benchmark.summarize([last] * 3, 1024)["pass"])
        with self.assertRaises(ValueError):
            benchmark.summarize([first, row], 1024)


if __name__ == "__main__":
    unittest.main()
