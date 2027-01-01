# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""CPU-only checks. Do not import the native backend during test collection."""

import json
import os
import runpy
import shlex
import subprocess
import sys
import unittest
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "examples/deepseek_v4_pro_metax.py"
LAUNCHER = runpy.run_path(str(EXAMPLE))
ADAPTER = runpy.run_path(str(ROOT / "vllm_fl/models/deepseek_v4_pro_metax.py"))


def _plan(rank, profile):
    cmd = [
        sys.executable,
        str(EXAMPLE),
        "--dry-run",
        "--model",
        "checkpoint directory",
        "--node-rank",
        str(rank),
        "--node-ip",
        f"worker-{rank}",
        "--master-addr",
        "worker-0",
        "--profile",
        profile,
    ]
    return shlex.split(subprocess.check_output(cmd, text=True))


class TestMetaXDeepSeekV4Pro(unittest.TestCase):
    def test_general_plugin_requires_explicit_selection(self):
        for allowlist in ("", "fl", "metax"):
            with (
                self.subTest(allowlist=allowlist),
                patch.dict(os.environ, {"VLLM_PLUGINS": allowlist}),
            ):
                self.assertIsNone(ADAPTER["register"]())

    def test_model_registration_is_lazy(self):
        registry = Mock()
        platform = type("Platform", (), {"__module__": "vllm_metax.platform"})
        modules = {
            "vllm.platforms": SimpleNamespace(current_platform=platform()),
            "vllm.model_executor.models": SimpleNamespace(ModelRegistry=registry),
        }
        allowlist = {"VLLM_PLUGINS": f"metax,{ADAPTER['PLUGIN']}"}
        with patch.dict(os.environ, allowlist), patch.dict(sys.modules, modules):
            ADAPTER["register"]()
        registry.register_model.assert_called_once_with(
            ADAPTER["ARCHITECTURE"],
            "vllm_fl.models.deepseek_v4_pro_metax_model:DeepseekV4ProFLForCausalLM",
        )

    def test_native_plugins_are_preserved(self):
        plugins = [
            SimpleNamespace(
                name="metax_out_of_tree", value="vllm_metax:register_customized"
            ),
            SimpleNamespace(
                name="metax_enhanced_model", value="vllm_metax:register_model"
            ),
            SimpleNamespace(name="fl", value="vllm_fl:register_model"),
            SimpleNamespace(name="other", value="vllm_metax_unrelated:register"),
        ]
        entries = Mock()
        entries.select.return_value = plugins
        with patch.object(metadata, "entry_points", return_value=entries):
            self.assertEqual(
                LAUNCHER["selected_plugins"]().split(","),
                [
                    "metax",
                    ADAPTER["PLUGIN"],
                    "metax_enhanced_model",
                    "metax_out_of_tree",
                ],
            )
        entries.select.assert_called_once_with(group="vllm.general_plugins")

    def test_four_roles(self):
        for rank in range(4):
            with self.subTest(rank=rank):
                argv = _plan(rank, "short")
                plugins = next(arg for arg in argv if arg.startswith("VLLM_PLUGINS="))
                self.assertEqual(
                    plugins.split("=", 1)[1].split(",")[:2],
                    ["metax", ADAPTER["PLUGIN"]],
                )
                self.assertIn(f"VLLM_HOST_IP=worker-{rank}", argv)
                self.assertIn("checkpoint directory", argv)
                self.assertEqual("--headless" in argv, rank != 0)
                self.assertNotIn("--trust-remote-code", argv)
                self.assertIn("--enforce-eager", argv)
                for key, value in {
                    "--node-rank": str(rank),
                    "--nnodes": "4",
                    "--tensor-parallel-size": "8",
                    "--pipeline-parallel-size": "4",
                    "--long-prefill-token-threshold": "1",
                    "--max-model-len": "8192",
                    "--tokenizer-mode": "deepseek_v4",
                }.items():
                    self.assertEqual(argv[argv.index(key) + 1], value)
                override = json.loads(argv[argv.index("--hf-overrides") + 1])
                self.assertEqual(override, {"architectures": [ADAPTER["ARCHITECTURE"]]})

    def test_context_profiles(self):
        mid = _plan(0, "mid")
        self.assertEqual(mid[mid.index("--max-model-len") + 1], "17408")
        self.assertNotIn("--kv-cache-memory-bytes", mid)
        long = _plan(0, "long")
        self.assertEqual(long[long.index("--max-model-len") + 1], "66560")
        self.assertEqual(long[long.index("--kv-cache-memory-bytes") + 1], "4294967296")

    def test_check_shards_and_quantization(self):
        scheme = {"num_bits": 8, "type": "int"}
        group = {"weights": scheme, "input_activations": scheme}
        config = {
            "architectures": ["DeepseekV4ForCausalLM"],
            "hidden_size": 7168,
            "num_hidden_layers": 61,
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "config_groups": {"linear": group},
            },
        }
        check = LAUNCHER["check_checkpoint"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(config))
            (root / "tokenizer.json").write_text("{}")
            shard = "part.safetensors"
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"example": shard}})
            )
            with self.assertRaisesRegex(ValueError, shard):
                check(root)
            (root / shard).write_bytes(b"test")
            check(root)
            config["compression_config"] = config.pop("quantization_config")
            (root / "config.json").write_text(json.dumps(config))
            (root / "llmc_qconfig.yaml").write_text(
                "quant: !!python/object/new:easydict.EasyDict"
            )
            check(root)
            group["input_activations"] = {"num_bits": 8, "type": "float"}
            (root / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "INT8 input_activations"):
                check(root)

    def test_reject_incompatible_stages(self):
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=8, pipeline_parallel_size=4, data_parallel_size=1
            ),
            model_config=SimpleNamespace(
                quantization="compressed-tensors",
                enforce_eager=True,
                hf_config=SimpleNamespace(
                    hidden_size=7168, hc_mult=4, num_hidden_layers=61
                ),
            ),
            cache_config=SimpleNamespace(cache_dtype="bfloat16"),
            scheduler_config=SimpleNamespace(long_prefill_token_threshold=1),
            speculative_config=None,
        )
        validate = ADAPTER["validate_config"]
        validate(config)
        config.model_config.enforce_eager = False
        with self.assertRaisesRegex(ValueError, "eager"):
            validate(config)
        config.model_config.enforce_eager = True
        config.parallel_config.pipeline_parallel_size = 2
        with self.assertRaisesRegex(ValueError, "PP4"):
            validate(config)

    def test_first_stage_materializes_streams(self):
        embeddings = Mock(ndim=2, shape=(7, 7168))
        result = ADAPTER["expand_streams"](embeddings)
        embeddings.unsqueeze.assert_called_once_with(1)
        view = embeddings.unsqueeze.return_value
        view.expand.assert_called_once_with(-1, 4, -1)
        self.assertIs(result, view.expand.return_value.contiguous.return_value)
        with self.assertRaisesRegex(ValueError, "embeddings"):
            ADAPTER["expand_streams"](Mock(ndim=3, shape=(7, 4, 7168)))
