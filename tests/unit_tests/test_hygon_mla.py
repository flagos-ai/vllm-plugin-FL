# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon MLA routing and math contracts.

The Hygon MLA path is correctness-first PyTorch code, so it can be verified on
CPU without DCU hardware. vLLM is replaced by minimal stubs: only the class
hierarchy and annotations our modules touch are needed, and the real vLLM
interfaces are exercised by the Hygon CI job that imports the backend.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
HYGON_DIR = ROOT / "vllm_fl/dispatch/backends/vendor/hygon"


def _module(name):
    mod = ModuleType(name)
    mod.__path__ = []
    return mod


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _GenericBase:
    """Stand-in for the generic MLA common classes."""

    @classmethod
    def __class_getitem__(cls, item):
        return cls

    @classmethod
    def is_mla(cls):
        return True

    @staticmethod
    def get_name():
        return "STUB_MLA"

    @staticmethod
    def get_builder_cls():
        return object


class _PrefillBase:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


@pytest.fixture
def hygon_modules(monkeypatch):
    for name in [n for n in list(sys.modules) if n == "vllm" or n.startswith("vllm.")]:
        monkeypatch.delitem(sys.modules, name)

    vllm = _module("vllm")
    platforms = _module("vllm.platforms")
    platforms.current_platform = SimpleNamespace(vendor_name="hygon")
    vllm.platforms = platforms
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)

    config = _module("vllm.config")
    cache = _module("vllm.config.cache")
    cache.CacheDType = object
    config.cache = cache
    monkeypatch.setitem(sys.modules, "vllm.config", config)
    monkeypatch.setitem(sys.modules, "vllm.config.cache", cache)

    layers = _module("vllm.model_executor.layers.attention")
    attention = _module("vllm.model_executor.layers.attention.mla_attention")
    attention.MLACommonBackend = _GenericBase
    attention.MLACommonImpl = _GenericBase
    attention.MLACommonMetadata = object
    attention.MLACommonPrefillMetadata = object
    layers.mla_attention = attention
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor", _module("vllm.model_executor")
    )
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers", _module("vllm.model_executor.layers")
    )
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.attention", layers)
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.attention.mla_attention", attention
    )

    v1 = _module("vllm.v1")
    v1a = _module("vllm.v1.attention")
    v1ab = _module("vllm.v1.attention.backend")
    v1ab.AttentionLayer = object
    v1ab.AttentionType = SimpleNamespace(DECODER="decoder", ENCODER="encoder")
    v1ab.MultipleOf = int
    v1a.backend = v1ab
    v1.backends = _module("vllm.v1.attention.backends")
    mla = _module("vllm.v1.attention.backends.mla")
    prefill = _module("vllm.v1.attention.backends.mla.prefill")
    pbase = _module("vllm.v1.attention.backends.mla.prefill.base")
    pbase.MLAPrefillBackend = _PrefillBase
    prefill.base = pbase
    mla.prefill = prefill
    for name, mod in (
        ("vllm.v1", v1),
        ("vllm.v1.attention", v1a),
        ("vllm.v1.attention.backend", v1ab),
        ("vllm.v1.attention.backends", v1.backends),
        ("vllm.v1.attention.backends.mla", mla),
        ("vllm.v1.attention.backends.mla.prefill", prefill),
        ("vllm.v1.attention.backends.mla.prefill.base", pbase),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    dispatch = _module("vllm_fl.dispatch.backends.base")

    class Backend:
        pass

    dispatch.Backend = Backend
    monkeypatch.setitem(sys.modules, "vllm_fl", _module("vllm_fl"))
    monkeypatch.setitem(sys.modules, "vllm_fl.dispatch", _module("vllm_fl.dispatch"))
    monkeypatch.setitem(
        sys.modules, "vllm_fl.dispatch.backends", _module("vllm_fl.dispatch.backends")
    )
    monkeypatch.setitem(sys.modules, "vllm_fl.dispatch.backends.base", dispatch)

    for name in ("hygon_mla", "hygon_mla_prefill", "hygon_backend"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    yield {
        "backend": _load("hygon_backend", HYGON_DIR / "hygon.py"),
        "mla": _load("hygon_mla", HYGON_DIR / "impl/attention/mla.py"),
        "prefill": _load(
            "hygon_mla_prefill", HYGON_DIR / "impl/attention/mla_prefill.py"
        ),
    }

    for name in ("hygon_mla", "hygon_mla_prefill", "hygon_backend"):
        sys.modules.pop(name, None)


def test_only_dense_mla_is_routed(hygon_modules):
    backend = hygon_modules["backend"].HygonBackend()
    assert backend.is_available() is True
    path = backend.attention_backend(use_mla=True)
    assert path.endswith("HygonMLABackend")
    # Non-MLA attention must stay on FlagGems, sparse MLA is not implemented.
    with pytest.raises(NotImplementedError):
        backend.attention_backend(use_mla=False)
    with pytest.raises(NotImplementedError):
        backend.attention_backend(use_mla=True, use_sparse=True)


def _make_impl(mla):
    impl = object.__new__(mla.HygonMLAImpl)
    impl.num_heads = 2
    impl.kv_lora_rank = 4
    impl.scale = 0.5
    return impl


def test_decode_matches_dense_reference(hygon_modules):
    mla = hygon_modules["mla"]
    impl = _make_impl(mla)

    block_size, num_blocks, head_dim = 2, 3, 8
    torch.manual_seed(0)
    cache = torch.randn(num_blocks, block_size, head_dim, dtype=torch.float32)
    q = torch.randn(2, 2, head_dim, dtype=torch.float32)
    seq_lens = torch.tensor([3, 6])
    block_table = torch.tensor([[0, 2, 0], [1, 2, 0]])

    metadata = SimpleNamespace(
        decode=SimpleNamespace(block_table=block_table, seq_lens=seq_lens)
    )
    out, lse = impl.forward_mqa(q, cache, metadata, layer=None)
    assert lse is None
    assert out.shape == (2, 2, 4)

    for i, seq_len in enumerate([3, 6]):
        blocks = block_table[i][: (seq_len + block_size - 1) // block_size]
        kv = cache.index_select(0, blocks).reshape(-1, head_dim)[:seq_len]
        scores = (q[i].float() @ kv.float().T) * impl.scale
        ref = torch.softmax(scores, dim=-1) @ kv.float()[:, :4]
        assert torch.allclose(out[i], ref, atol=1e-6)


def test_kv_cache_update_skips_padding_slots(hygon_modules):
    mla = hygon_modules["mla"]
    impl = _make_impl(mla)

    kv_cache = torch.zeros(4, 1, 8)
    kv_c_normed = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    k_pe = torch.arange(12, 24, dtype=torch.float32).reshape(3, 1, 4)
    slot_mapping = torch.tensor([2, -1, 0])

    impl.do_kv_cache_update(
        kv_c_normed, k_pe, kv_cache, slot_mapping, "auto", torch.tensor(1.0)
    )

    flat = kv_cache.view(-1, 8)
    assert torch.equal(flat[2, :4], kv_c_normed[0])
    assert torch.equal(flat[2, 4:], k_pe[0].squeeze(0))
    assert torch.equal(flat[0, :4], kv_c_normed[2])
    assert torch.equal(flat[1], torch.zeros(8))
    assert torch.equal(flat[3], torch.zeros(8))


def test_prefill_matches_dense_reference(hygon_modules):
    prefill_mod = hygon_modules["prefill"]
    backend = object.__new__(prefill_mod.HygonSDPAMLAPrefillBackend)
    backend.scale = 0.5
    # One request with 2 query tokens against 3 kv tokens.
    backend._prefill_metadata = SimpleNamespace(query_start_loc=torch.tensor([0, 2]))

    torch.manual_seed(1)
    q = torch.randn(2, 2, 4)
    k = torch.randn(3, 2, 4)
    v = torch.randn(3, 2, 4)

    out = backend.run_prefill_new_tokens(q, k, v, return_softmax_lse=False)
    assert out.shape == (2, 2, 4)

    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * backend.scale
    mask = torch.ones(2, 3, dtype=torch.bool).triu(1)
    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
    ref = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v.float())
    assert torch.allclose(out, ref, atol=1e-6)
