# SPDX-License-Identifier: Apache-2.0
"""Exercise the MetaX sparse adapter without activating global vendor patches."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

_VENDOR = Path(__file__).resolve().parents[3] / "vllm_fl/dispatch/backends/vendor/metax"
_SPARSE = "vllm.v1.attention.backends.mla.flashmla_sparse"
_ADAPTER = "impl/attention/mla/flashmla_sparse.py"


def _load(path):
    spec = importlib.util.spec_from_file_location("metax_adapter", _VENDOR / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_backend_selection_preserves_overrides(monkeypatch):
    sparse = Mock()
    sparse.get_path.return_value = "external"
    sparse.is_overridden.return_value = False
    backends = SimpleNamespace(
        FLASHMLA_SPARSE=sparse, FLASHMLA=Mock(), FLASH_ATTN=Mock()
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.attention.backends.registry",
        SimpleNamespace(AttentionBackendEnum=backends, register_backend=Mock()),
    )
    monkeypatch.setitem(
        sys.modules, "vllm_fl.dispatch.backends.base", SimpleNamespace(Backend=object)
    )
    env = SimpleNamespace(VLLM_FL_USE_FLAGGEMS_VLLM=False)
    monkeypatch.setitem(sys.modules, "vllm_fl.envs", env)
    select = _load("metax.py").MacaBackend().attention_backend
    assert select(use_mla=True, use_sparse=True) == "external"
    env.VLLM_FL_USE_FLAGGEMS_VLLM = True
    assert select(use_mla=True, use_sparse=True).endswith(".MacaFlashMLASparseBackend")
    assert select(use_mla=True) == backends.FLASHMLA.get_path.return_value
    assert select() == backends.FLASH_ATTN.get_path.return_value
    sparse.is_overridden.return_value = True
    assert select(use_mla=True, use_sparse=True) == "external"


@pytest.fixture
def adapter(monkeypatch):
    class Parent:
        def __init__(self, buffer):
            self.q_concat_buffer = buffer

        def forward_mqa(self, q, *args):
            return q, args

    monkeypatch.setitem(
        sys.modules,
        _SPARSE,
        SimpleNamespace(FlashMLASparseBackend=object, FlashMLASparseImpl=Parent),
    )
    return _load(_ADAPTER)


def test_writer_checks_device_and_policy(adapter, monkeypatch):
    buffer = SimpleNamespace(
        ndim=3,
        shape=(32, 4, 576),
        dtype=torch.bfloat16,
        is_cuda=True,
        device=torch.device("cuda:2"),
    )
    device_name = Mock(return_value="Other")
    monkeypatch.setattr(torch.cuda, "get_device_name", device_name)
    assert adapter._query_writer(buffer) is None
    device_name.assert_called_once_with(buffer.device)
    device_name.return_value = "MetaX C550"
    allowed = Mock(return_value=False)
    policy = Mock()
    get = Mock(return_value=None)
    for path, members in (
        ("utils", dict(use_flaggems_op=allowed)),
        ("dispatch.policy", dict(get_policy=lambda: policy)),
        ("dispatch.capabilities", dict(get_flaggems_vllm_operator=get)),
    ):
        monkeypatch.setitem(sys.modules, f"vllm_fl.{path}", SimpleNamespace(**members))
    assert adapter._query_writer(buffer) is None
    allowed.return_value = True
    policy.get_per_op_order.return_value = ["vendor", "flagos"]
    assert adapter._query_writer(buffer) is None
    get.assert_not_called()
    policy.get_per_op_order.return_value = ["flagos"]
    assert adapter._query_writer(buffer) is None
    get.assert_called_once_with("concat_mla_q")
    get.return_value = Mock()
    assert adapter._query_writer(buffer) is get.return_value


def _inputs(n, device="cpu"):
    return (
        torch.randn(4, n, 512, dtype=torch.bfloat16, device=device).transpose(0, 1),
        torch.randn(n, 4, 256, dtype=torch.bfloat16, device=device)[..., 192:],
    )


@pytest.mark.parametrize("n", [1, 14, 32])
def test_pack_into_parent_buffer(adapter, monkeypatch, n):
    parts = _inputs(n)
    buffer = torch.full((35, 4, 576), -97, dtype=torch.bfloat16)
    writer = Mock(side_effect=lambda a, b, c: torch.cat((a, b), dim=-1, out=c))
    monkeypatch.setattr(adapter, "_query_writer", lambda _: writer)
    impl = adapter.MacaFlashMLASparseBackend.get_impl_cls()(buffer)
    others = (object(), object(), object())
    actual, forwarded = impl.forward_mqa(parts, *others)
    assert forwarded == others
    writer.assert_called_once()
    assert actual.data_ptr() == buffer.data_ptr()
    torch.testing.assert_close(actual, torch.cat(parts, dim=-1), rtol=0, atol=0)
    assert torch.all(buffer[n:] == -97)


def test_unsupported_queries_and_writer_errors(adapter):
    buf = torch.empty((40, 4, 576), dtype=torch.bfloat16)
    impl = adapter.MacaFlashMLASparseImpl(buf)
    parts = _inputs(14)
    assert impl.forward_mqa(parts, None, None, None)[0] is parts
    impl._writer = Mock(side_effect=RuntimeError("failed launch"))
    for q in (
        buf,
        _inputs(0),
        _inputs(33),
        (parts[0].float(), parts[1]),
        (parts[0], parts[1][..., :0]),
        (parts[0], torch.empty(14, 4, 128, dtype=buf.dtype)[..., ::2]),
    ):
        assert impl.forward_mqa(q, None, None, None)[0] is q
    impl._writer.assert_not_called()
    with pytest.raises(RuntimeError, match="failed launch"):
        impl.forward_mqa(parts, None, None, None)


@pytest.mark.gpu
def test_c550_sparse_query_replay(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != "MetaX C550":
        pytest.skip("requires a MetaX C550")
    gems = pytest.importorskip("flaggems_vllm")
    if not hasattr(gems, "concat_mla_q"):
        pytest.skip("FlagGems-vllm lacks concat_mla_q")
    monkeypatch.setenv("USE_FLAGGEMS", "1")
    monkeypatch.setenv("VLLM_FL_USE_FLAGGEMS_VLLM", "1")
    adapter = _load(_ADAPTER)
    base = adapter.FlashMLASparseImpl
    # Isolate query writing without allocating an indexer or running attention.
    buf = torch.empty(32, 4, 576, device="cuda", dtype=torch.bfloat16)
    monkeypatch.setattr(
        base, "__init__", lambda self: setattr(self, "q_concat_buffer", buf)
    )
    monkeypatch.setattr(base, "forward_mqa", lambda self, q, *args: (q, None))
    impl = adapter.MacaFlashMLASparseBackend.get_impl_cls()()
    if impl._writer is None:
        pytest.skip("FlagGems disabled by operator policy")
    parts = _inputs(14, "cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        impl.forward_mqa(parts, None, None, None)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out, _ = impl.forward_mqa(parts, None, None, None)
    parts[0].neg_()
    parts[1].add_(1)
    graph.replay()
    assert out.data_ptr() == buf.data_ptr()
    torch.testing.assert_close(out, torch.cat(parts, dim=-1), rtol=0, atol=0)
