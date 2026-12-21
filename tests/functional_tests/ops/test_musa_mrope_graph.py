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

"""Real MUSA graph capture/replay for the FlagGems MRoPE dispatch operator.

MRoPE rotates ``query``/``key`` in place, so a replay that reuses stale
buffers or stale positions still produces plausible numbers.  Each case
therefore captures a real MUSA graph, overwrites the captured output buffer
with sentinels before replay, feeds new tensors and positions through the
static inputs, and compares the replayed buffer against an independent Torch
reference that shares no code with the FlagGems kernel.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import textwrap

import pytest
import torch

torch_musa = pytest.importorskip("torch_musa")

import vllm_fl  # noqa: F401  (selects the MUSA Triton runtime)
from vllm_fl.patches.musa_mrope_dispatch import apply_musa_mrope_dispatch_patch

pytestmark = [pytest.mark.gpu]

if not torch.musa.is_available():
    pytest.skip("MRoPE graph replay requires a MUSA device", allow_module_level=True)

pytest.importorskip("flaggems_vllm.ops.mrope")

DEVICE = "musa"
HEAD_SIZE = 128
ROTARY_DIM = 128
SECTIONS = (24, 20, 20)
MAX_POS = 1024


def _graph_class():
    """TorchMUSA exposes the graph handle as ``MUSAGraph``."""
    graph_cls = getattr(torch.musa, "MUSAGraph", None)
    if graph_cls is None:
        graph_cls = getattr(torch.musa, "CUDAGraph", None)
    if graph_cls is None:
        pytest.skip("the MUSA runtime exposes no graph handle")
    return graph_cls


def _cos_sin_cache(dtype=torch.bfloat16) -> torch.Tensor:
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.float32) / ROTARY_DIM)
    )
    freqs = torch.outer(torch.arange(MAX_POS, dtype=torch.float32), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype).to(DEVICE)


def _reference_mrope(query, key, cache, positions, head_size, rotary_dim, sections):
    """Independent neox-style MRoPE written with plain Torch math."""
    half = rotary_dim // 2
    cos_parts, sin_parts = [], []
    offset = 0
    for axis, section in enumerate(sections):
        rows = cache[positions[axis].to(torch.long)]
        cos_parts.append(rows[:, offset : offset + section])
        sin_parts.append(rows[:, half + offset : half + offset + section])
        offset += section
    assert offset == half, "mrope sections must cover half the rotary dimension"
    cos = torch.cat(cos_parts, dim=-1)
    sin = torch.cat(sin_parts, dim=-1)

    def rotate(tensor):
        reshaped = tensor.reshape(tensor.shape[0], -1, head_size)
        x1 = reshaped[..., :half]
        x2 = reshaped[..., half:rotary_dim]
        y1 = x1 * cos[:, None, :] - x2 * sin[:, None, :]
        y2 = x2 * cos[:, None, :] + x1 * sin[:, None, :]
        rotated = torch.cat((y1, y2, reshaped[..., rotary_dim:]), dim=-1)
        return rotated.reshape(tensor.shape)

    return rotate(query), rotate(key)


def _inputs(num_tokens: int, num_heads: int, seed: int, dtype=torch.bfloat16):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (num_tokens, num_heads * HEAD_SIZE)
    query = torch.randn(shape, generator=generator, dtype=torch.float32)
    key = torch.randn(shape, generator=generator, dtype=torch.float32)
    positions = torch.stack(
        [
            torch.randint(0, MAX_POS, (num_tokens,), generator=generator),
            torch.randint(0, MAX_POS, (num_tokens,), generator=generator),
            torch.randint(0, MAX_POS, (num_tokens,), generator=generator),
        ]
    )
    return (
        query.to(dtype).to(DEVICE),
        key.to(dtype).to(DEVICE),
        positions.to(torch.int64).to(DEVICE),
    )


def _capture(num_tokens: int, num_heads: int, cache: torch.Tensor):
    query, key, positions = _inputs(num_tokens, num_heads, seed=1234)
    src_query = torch.empty_like(query)
    src_key = torch.empty_like(key)
    src_positions = torch.empty_like(positions)
    src_query.copy_(query)
    src_key.copy_(key)
    src_positions.copy_(positions)

    def run():
        out_query = src_query.clone()
        out_key = src_key.clone()
        torch.ops.vllm_fl.mrope_flaggems(
            out_query,
            out_key,
            cache,
            src_positions,
            SECTIONS[0],
            SECTIONS[1],
            SECTIONS[2],
            HEAD_SIZE,
            ROTARY_DIM,
            False,
            True,
        )
        return out_query, out_key

    side_stream = torch.musa.Stream()
    side_stream.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(side_stream):
        for _ in range(3):
            run()
    torch.musa.current_stream().wait_stream(side_stream)
    torch.musa.synchronize()

    graph = _graph_class()()
    with torch.musa.graph(graph):
        out_query, out_key = run()
    torch.musa.synchronize()
    return graph, src_query, src_key, src_positions, out_query, out_key


@pytest.mark.skipif(not torch.musa.is_available(), reason="requires a MUSA device")
@pytest.mark.parametrize("num_tokens", [4, 64], ids=["decode", "prefill"])
def test_mrope_graph_capture_and_replay(num_tokens):
    assert apply_musa_mrope_dispatch_patch(), "mrope dispatch patch must install"
    assert hasattr(torch.ops.vllm_fl, "mrope_flaggems")

    cache = _cos_sin_cache()
    graph, src_query, src_key, src_positions, out_query, out_key = _capture(
        num_tokens, 4, cache
    )

    new_query, new_key, new_positions = _inputs(num_tokens, 4, seed=99)
    src_positions.copy_(new_positions)
    src_query.copy_(new_query)
    src_key.copy_(new_key)
    out_query.fill_(math.nan)
    out_key.fill_(math.nan)
    torch.musa.synchronize()

    graph.replay()
    torch.musa.synchronize()

    assert not torch.isnan(out_query.float()).any(), "replay did not write query"
    assert not torch.isnan(out_key.float()).any(), "replay did not write key"

    expected_query, expected_key = _reference_mrope(
        new_query, new_key, cache, new_positions, HEAD_SIZE, ROTARY_DIM, SECTIONS
    )
    torch.testing.assert_close(
        out_query.float(), expected_query.float(), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        out_key.float(), expected_key.float(), atol=2e-2, rtol=2e-2
    )

    cosine = torch.nn.functional.cosine_similarity(
        out_query.float().flatten(), expected_query.float().flatten(), dim=0
    )
    assert cosine > 0.999, f"cosine similarity regressed: {cosine.item():.6f}"


@pytest.mark.skipif(not torch.musa.is_available(), reason="requires a MUSA device")
def test_mrope_replay_uses_updated_positions():
    """A replay that ignores ``src_positions`` would repeat the first rotation."""
    assert apply_musa_mrope_dispatch_patch(), "mrope dispatch patch must install"
    cache = _cos_sin_cache()
    graph, src_query, src_key, src_positions, out_query, _ = _capture(8, 4, cache)

    first_positions = src_positions.clone()
    first_query = src_query.clone()
    first_key = src_key.clone()
    graph.replay()
    torch.musa.synchronize()
    first_expected = _reference_mrope(
        first_query, first_key, cache, first_positions, HEAD_SIZE, ROTARY_DIM, SECTIONS
    )[0]
    torch.testing.assert_close(
        out_query.float(), first_expected.float(), atol=2e-2, rtol=2e-2
    )

    shifted = (first_positions + 37) % MAX_POS
    src_positions.copy_(shifted)
    out_query.fill_(math.nan)
    torch.musa.synchronize()
    graph.replay()
    torch.musa.synchronize()

    second_expected = _reference_mrope(
        first_query, first_key, cache, shifted, HEAD_SIZE, ROTARY_DIM, SECTIONS
    )[0]
    torch.testing.assert_close(
        out_query.float(), second_expected.float(), atol=2e-2, rtol=2e-2
    )
    assert not torch.allclose(
        first_expected.float(), second_expected.float(), atol=1e-3
    ), "the two position sets must produce different rotations"


def test_rope_caches_initialize_with_flaggems_to_copy_enabled(tmp_path):
    """Enabling to_copy must not abort MUSA RoPE cache construction."""
    script = textwrap.dedent(
        """
        import os

        import torch

        import vllm_fl
        import flag_gems

        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding
        from vllm_fl.ops.rotary_embedding import RotaryEmbeddingFL
        from vllm_fl.patches.musa_mrope_dispatch import (
            apply_musa_mrope_dispatch_patch,
        )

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
            # Match the worker order: install model patches, then enable
            # FlagGems ops, then construct the rotary modules.
            assert apply_musa_mrope_dispatch_patch()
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
        "VLLM_FL_MUSA_MROPE_DISPATCH",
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
