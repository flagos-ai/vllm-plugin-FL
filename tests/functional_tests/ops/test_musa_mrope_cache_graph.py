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

"""MUSA MRoPE host-cache and FlagGems to_copy regression tests."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest
import torch

torch_musa = pytest.importorskip("torch_musa")

pytestmark = [pytest.mark.gpu]

if not torch.musa.is_available():
    pytest.skip("MRoPE host-cache tests require a MUSA device", allow_module_level=True)


def _reference_cache(max_positions, rotary_dim, base, dtype):
    inv_freq = 1.0 / (
        base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
    )
    positions = torch.arange(max_positions, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype)


def test_mrope_host_cache_matches_cpu_reference():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    from vllm_fl.patches import musa_mrope_cache

    assert musa_mrope_cache.apply_musa_mrope_cache_patch()
    try:
        with set_current_vllm_config(VllmConfig()):
            layer = MRotaryEmbedding(
                head_size=128,
                rotary_dim=128,
                max_position_embeddings=128,
                base=10000.0,
                is_neox_style=True,
                dtype=torch.bfloat16,
                mrope_section=[16, 24, 24],
                mrope_interleaved=True,
            )
    finally:
        musa_mrope_cache.unapply_musa_mrope_cache_patch()

    assert layer.cos_sin_cache.device.type == "musa"
    assert layer.cos_sin_cache.dtype == torch.bfloat16
    assert torch.equal(
        layer.cos_sin_cache.cpu(),
        _reference_cache(128 * 4, 128, 10000.0, torch.bfloat16),
    )


def test_rope_caches_initialize_with_flaggems_to_copy_enabled(tmp_path):
    """Enabling to_copy must not break MUSA RoPE cache or graph replay."""
    script = textwrap.dedent(
        """
        import os

        import torch

        import vllm_fl
        import flag_gems

        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
        from vllm_fl.ops.rotary_embedding import RotaryEmbeddingFL
        from vllm_fl.patches import musa_mrope_cache

        def reference_cache(max_positions, rotary_dim, base, dtype):
            inv_freq = 1.0 / (
                base
                ** (
                    torch.arange(0, rotary_dim, 2, dtype=torch.float32)
                    / rotary_dim
                )
            )
            positions = torch.arange(max_positions, dtype=torch.float32)
            freqs = torch.outer(positions, inv_freq)
            return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype)

        config = VllmConfig()
        config.compilation_config.custom_ops = ["all"]
        with set_current_vllm_config(config):
            assert musa_mrope_cache.apply_musa_mrope_cache_patch()
            oplist_path = os.environ["TOCOPY_OPLIST_PATH"]
            flag_gems.only_enable(
                include=["to_copy"], record=True, once=False, path=oplist_path
            )
            with torch.device("musa"):
                rotary = RotaryEmbeddingFL(
                    head_size=128,
                    rotary_dim=128,
                    max_position_embeddings=8192,
                    base=10000.0,
                    is_neox_style=True,
                    dtype=torch.bfloat16,
                )
            assert rotary.cos_sin_cache.device.type == "musa"
            assert torch.equal(
                rotary.cos_sin_cache.cpu(),
                reference_cache(8192, 128, 10000.0, torch.bfloat16),
            )

            with torch.device("musa"):
                mrope = MRotaryEmbedding(
                    head_size=128,
                    rotary_dim=128,
                    max_position_embeddings=8192,
                    base=10000.0,
                    is_neox_style=True,
                    dtype=torch.bfloat16,
                    mrope_section=[24, 20, 20],
                    mrope_interleaved=True,
                )
            assert mrope.cos_sin_cache.device.type == "musa"
            assert torch.equal(
                mrope.cos_sin_cache.cpu(),
                reference_cache(8192 * 4, 128, 10000.0, torch.bfloat16),
            )

        graph_cls = getattr(torch.musa, "MUSAGraph", None) or getattr(
            torch.musa, "CUDAGraph", None
        )
        assert graph_cls is not None
        x = torch.randn(3, 4096, device="musa", dtype=torch.bfloat16)
        side = torch.musa.Stream()
        side.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(side):
            for _ in range(3):
                x.to(torch.float32)
        torch.musa.current_stream().wait_stream(side)
        torch.musa.synchronize()

        graph = graph_cls()
        with torch.musa.graph(graph):
            y = x.to(torch.float32)
        torch.musa.synchronize()

        new_x = torch.randn(3, 4096, device="musa", dtype=torch.bfloat16)
        x.copy_(new_x)
        y.fill_(float("nan"))
        torch.musa.synchronize()
        graph.replay()
        torch.musa.synchronize()
        assert torch.equal(y, new_x.float())
        assert not torch.isnan(y).any()
        with open(oplist_path, encoding="utf-8") as stream:
            oplist = stream.read()
        assert (
            "flag_gems.ops.to.to_copy: GEMS TO_COPY" in oplist
            or "flag_gems.ops.to._to_copy_same_device: GEMS TO_COPY" in oplist
        )
        """
    )
    env = os.environ.copy()
    for key in (
        "VLLM_FL_FLAGOS_WHITELIST",
        "VLLM_FL_FLAGOS_BLACKLIST",
        "VLLM_FL_PER_OP",
        "VLLM_FL_MUSA_FLAGGEMS_KVCACHE",
        "VLLM_FL_MUSA_COMPILE_BACKEND",
    ):
        env.pop(key, None)
    env["VLLM_PLUGINS"] = "fl"
    env["USE_FLAGGEMS"] = "1"
    env["GEMS_VENDOR"] = "mthreads"
    env["TOCOPY_OPLIST_PATH"] = str(tmp_path / "flaggems_enable_oplist.txt")

    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"to_copy RoPE/graph check failed\nstdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
