"""Preserve native attention boundaries in vLLM 0.32 graph execution."""

from types import SimpleNamespace

import pytest

from tests.utils.device_utils import get_backend
from vllm.config.compilation import CompilationConfig, CompilationMode, CUDAGraphMode


@pytest.fixture(autouse=True)
def _require_iluvatar():
    if get_backend() != "tianshu":
        pytest.skip("Requires paired Iluvatar FlagGems kernels")


@pytest.mark.parametrize(
    "existing", [None, ["vllm::unified_attention_with_output", "custom::attention"]]
)
def test_032_does_not_replace_attention_partition_boundaries(existing):
    from vllm_fl.dispatch.backends.vendor.iluvatar.patches.runtime_hooks import (
        configure_iluvatar_minicpm5,
    )

    cc = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        cudagraph_mode=CUDAGraphMode.PIECEWISE,
        splitting_ops=existing,
        use_inductor_graph_partition=True,
    )
    before = None if existing is None else list(existing)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="int8_per_token_head", block_size=16),
        compilation_config=cc,
        additional_config=None,
    )
    configure_iluvatar_minicpm5(config)
    assert cc.splitting_ops == before
    passes = cc.inductor_compile_config["post_grad_custom_post_pass"].passes
    assert len(passes) == 2
    assert passes[0].cfg.fuse_attn_out_quant is False
