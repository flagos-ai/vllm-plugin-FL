import argparse
import json
from types import SimpleNamespace

import pytest

from vllm.config import CUDAGraphMode
from vllm.config.attention import AttentionConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_fl.attention.config import (
    full_graph_requested,
    provider_name,
    update_attention_parser,
)


@pytest.fixture
def parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attention-backend")
    parser.add_argument("--additional-config", type=json.loads, default={})
    update_attention_parser(parser)
    update_attention_parser(parser)
    return parser


@pytest.mark.parametrize("first", [True, False])
def test_sage_cli(parser, first):
    alias = ["--attention-backend", "SaGe"]
    extra = ["--additional-config", '{"other": 1}']
    args = parser.parse_args(alias + extra if first else extra + alias)
    config = SimpleNamespace(
        attention_config=AttentionConfig(backend=args.attention_backend),
        additional_config=args.additional_config,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
        ),
        model_config=SimpleNamespace(is_hybrid=True),
        parallel_config=SimpleNamespace(
            enable_dbo=False,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        speculative_config=None,
    )
    assert config.attention_config.backend == AttentionBackendEnum.CUSTOM
    assert config.additional_config["other"] == 1
    assert provider_name(config) == "sage"
    assert not full_graph_requested(config)
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    assert full_graph_requested(config)
    config.speculative_config = object()
    assert not full_graph_requested(config)
    config.attention_config.backend = None
    assert not provider_name(config)
    assert parser.parse_args([]).additional_config == {}


def test_preserve_other_backends(parser):
    extra = [
        "--additional-config",
        '{"fl_attention":{"prefill_attention_backend":"auto"}}',
    ]
    for backend in ("CUSTOM", "TRITON_ATTN", "auto"):
        args = parser.parse_args(["--attention-backend", backend] + extra)
        assert args.attention_backend == backend
        assert args.additional_config == json.loads(extra[1])
    alias = ["--attention-backend", "sage"]
    for options in (alias + extra, extra + alias):
        with pytest.raises(SystemExit):
            parser.parse_args(options)


@pytest.mark.parametrize(
    ("backend", "options", "expected"),
    [
        ("CUSTOM", {"backend": "sage"}, True),
        ("CUSTOM", {"prefill_attention_backend": "auto"}, False),
        ("TRITON_ATTN", {"backend": "sage"}, False),
    ],
)
def test_platform_selection(monkeypatch, backend, options, expected):
    import vllm.config
    from vllm.v1.attention.backend import AttentionType

    import vllm_fl.dispatch
    from vllm_fl.platform import PlatformFL

    config = SimpleNamespace(
        attention_config=AttentionConfig(backend=backend),
        additional_config={"fl_attention": options},
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
        ),
    )
    selector = SimpleNamespace(
        use_mla=False, use_sparse=False, attn_type=AttentionType.DECODER
    )
    default = AttentionBackendEnum.TRITON_ATTN.get_path()
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(vllm_fl.dispatch, "call_op", lambda *args, **kwargs: default)
    selected = config.attention_config.backend
    actual = PlatformFL.get_attn_backend_cls(selected, selector)
    assert actual.endswith(".SageAttentionBackend") == expected
    selector.attn_type = AttentionType.ENCODER
    assert PlatformFL.get_attn_backend_cls(selected, selector) == default


@pytest.mark.parametrize(
    "disabled,expected",
    [
        ("VLLM_FL_OOT_ENABLED", False),
        ("VLLM_FL_PREFER_ENABLED", False),
        ("USE_FLAGGEMS", True),
    ],
)
def test_sage_selection_policy(monkeypatch, disabled, expected):
    import vllm.config
    from vllm.v1.attention.backend import AttentionType

    from vllm_fl.attention import selector

    for switch in ("VLLM_FL_OOT_ENABLED", "VLLM_FL_PREFER_ENABLED", "USE_FLAGGEMS"):
        monkeypatch.setenv(switch, "1")
    monkeypatch.setenv(disabled, "0")
    config = SimpleNamespace(
        attention_config=AttentionConfig(backend="CUSTOM"),
        additional_config={"fl_attention": {"backend": "sage"}},
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL),
        model_config=SimpleNamespace(is_hybrid=True),
        speculative_config=None,
        parallel_config=SimpleNamespace(
            enable_dbo=False,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )
    calls = []
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(selector, "register_full_graph_gdn", lambda: calls.append(True))
    default = AttentionBackendEnum.TRITON_ATTN.get_path()
    selection = SimpleNamespace(
        use_mla=False, use_sparse=False, attn_type=AttentionType.DECODER
    )
    path = selector.resolve_attention_backend(
        AttentionBackendEnum.CUSTOM, default, selection
    )
    assert (path != default) == expected
    assert bool(calls) == expected


def test_sequential_custom_configs(monkeypatch):
    import torch

    import vllm.config
    import vllm.platforms
    from vllm.v1.attention.selector import (
        AttentionSelectorConfig,
        _cached_get_attn_backend,
    )

    import vllm_fl.dispatch
    from vllm_fl.attention.selector import prepare_attention_backend
    from vllm_fl.platform import PlatformFL

    config = SimpleNamespace(
        attention_config=AttentionConfig(backend="CUSTOM"),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
        ),
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(vllm.platforms, "_current_platform", PlatformFL())
    default = "vllm_fl.dispatch.backends.flaggems.impl.attention.AttentionFLBackend"
    monkeypatch.setattr(vllm_fl.dispatch, "call_op", lambda *args, **kwargs: default)
    selector = AttentionSelectorConfig(256, torch.bfloat16, "auto", 16)
    try:
        for name in ("sage", "hybrid", "sage"):
            config.additional_config = {"fl_attention": {"backend": name}}
            prepare_attention_backend(config)
            backend = _cached_get_attn_backend(AttentionBackendEnum.CUSTOM, selector)
            assert (backend.__name__ == "SageFLAttentionBackend") == (name == "sage")
            assert _cached_get_attn_backend.cache_info().currsize == 1
    finally:
        _cached_get_attn_backend.cache_clear()


def test_sage_version(parser):
    assert parser.parse_args(["--attention-backend", "sage_v1"]).additional_config == {
        "fl_attention": {"backend": "sage"}
    }
    with pytest.raises(SystemExit):
        parser.parse_args(["--attention-backend", "sage_v2"])


def test_independent_sage_provider():
    from vllm_fl.attention.sage import SageAttention

    assert SageAttention(scale=0.125).version == "v1"
    with pytest.raises(ValueError, match="v2"):
        SageAttention(scale=0.125, version="v2")
