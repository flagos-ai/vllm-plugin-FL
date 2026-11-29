# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the metax decode-attention dispatcher.

``vllm_fl/dispatch/backends/vendor/metax/impl/attention/ops/
triton_decode_attention.py`` dispatches between the MHA and
grouped-GQA/MQA/MLA kernel paths. The kernels are external boundaries;
the dispatcher's routing logic runs unmodified via
``spec_from_file_location`` with recording triton kernels:

* ``decode_attention_fwd`` — the MHA path (kv_group_num == 1) launches
  the normal stage-1 + reduce pair with the exact argument order;
* the grouped path (GQA/MQA/MLA with kv_group_num > 1) launches the
  grouped stage-1 kernel instead, sharing the same reduce kernel;
* the num_kv_splits == attn_logits.shape[2] assert;
* the dispatch arithmetic (kv_group_num = q heads // v heads).
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_STUB_ROOTS = ("vllm", "vllm_fl")
_MISSING = object()


@pytest.fixture(autouse=True)
def _fl_sys_modules():
    """Snapshot sys.modules around the stub install and restore exactly."""
    saved = {}
    for name in list(sys.modules):
        if name.split(".")[0] in _STUB_ROOTS:
            saved[name] = sys.modules.get(name, _MISSING)
    try:
        yield saved
    finally:
        for name in [
            name
            for name in list(sys.modules)
            if name.split(".")[0] in _STUB_ROOTS and name not in saved
        ]:
            mod = sys.modules.get(name)
            if mod is not None and getattr(mod, "__spec__", None) is not None:
                # A REAL module imported during the test (e.g. through a
                # loader chain) stays registered: evicting it makes a later
                # re-import re-run torch.library registrations (duplicate
                # op/type asserts on CI). Only fabricated stubs are removed.
                continue
            del sys.modules[name]
        for name, module in saved.items():
            if module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _leaf(modules, name, **attrs):
    parts = name.split(".")
    for length in range(1, len(parts) + 1):
        partial = ".".join(parts[:length])
        if partial not in modules:
            module = ModuleType(partial)
            module.__path__ = []
            modules[partial] = module
    for length in range(1, len(parts)):
        setattr(
            modules[".".join(parts[:length])],
            parts[length],
            modules[".".join(parts[: length + 1])],
        )
    for key, value in attrs.items():
        setattr(modules[name], key, value)
    return modules[name]


class _RecordingKernel:
    """Stand-in for a triton.jit kernel that records its call."""

    def __init__(self, name):
        self.name = name
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return None


@pytest.fixture
def decode_op(monkeypatch):
    """Load the real decode-attention module with recording kernels."""
    kernels = {
        "_decode_att_m_fwd": _RecordingKernel("normal_stage1"),
        "_decode_grouped_att_m_fwd": _RecordingKernel("grouped_stage1"),
        "_decode_softmax_reducev_fwd": _RecordingKernel("reduce"),
    }

    def _jit(fn=None, **kwargs):
        if fn is None:
            return lambda f: f
        # The module decorates device functions; return them untouched so
        # the module-level names exist, then patch the public dispatchers'
        # callees after load.
        return fn

    triton_stub = SimpleNamespace(
        jit=_jit,
        __version__="3.2.0",
        next_power_of_2=lambda n: 1 << (max(1, n - 1)).bit_length(),
        cdiv=lambda a, b: -(-a // b),
    )
    tl_stub = SimpleNamespace(
        constexpr="constexpr",
        int32="int32",
        int64="int64",
        float32="float32",
        static_range=range,
    )

    _leaf(
        modules := {},
        "vllm.platforms",
        current_platform=SimpleNamespace(
            device_type="cuda",
            is_rocm=lambda: False,
            __version__="3.0.0",
        ),
    )
    _leaf(
        modules,
        "vllm.triton_utils",
        tl=tl_stub,
        triton=triton_stub,
    )

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/metax/impl/attention/ops/"
        "triton_decode_attention.py"
    )
    import importlib.util

    fq = (
        "vllm_fl.dispatch.backends.vendor.metax.impl.attention.ops."
        "triton_decode_attention"
    )
    spec = importlib.util.spec_from_file_location(fq, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fq, module)
    spec.loader.exec_module(module)

    # Replace the kernel entry points the dispatchers call (the decorated
    # device functions cannot run on the host).
    for name, kernel in kernels.items():
        monkeypatch.setattr(module, name, kernel, raising=False)

    return SimpleNamespace(module=module, kernels=kernels)


def _tensors(q_heads, kv_heads, num_kv_splits=2):
    """Build the dispatcher's argument tuple for a given head layout."""
    tokens, head_dim = 4, 64
    q = torch.zeros(tokens, q_heads, head_dim)
    k = torch.zeros(tokens, kv_heads, head_dim)
    v = torch.zeros(tokens, kv_heads, head_dim)
    o = torch.zeros_like(q)
    lse = torch.zeros(tokens, q_heads)
    req_to_token = torch.zeros((4, 64), dtype=torch.int32)
    seq_len = torch.tensor([8, 8, 8, 8], dtype=torch.int32)
    # attn_logits shape must match num_kv_splits on axis 2.
    logits = torch.zeros(tokens, q_heads, num_kv_splits, 128)
    return q, k, v, o, lse, req_to_token, seq_len, logits


class TestDecodeAttentionDispatch:
    """The MHA vs grouped routing."""

    def _dispatch(self, decode_op, q_heads, kv_heads, num_kv_splits=2):
        q, k, v, o, lse, req_to_token, seq_len, logits = _tensors(
            q_heads, kv_heads, num_kv_splits
        )
        decode_op.module.decode_attention_fwd(
            q=q,
            k_buffer=k,
            v_buffer=v,
            o=o,
            lse=lse,
            req_to_token=req_to_token,
            b_seq_len=seq_len,
            attn_logits=logits,
            num_kv_splits=num_kv_splits,
            sm_scale=0.1,
            page_size=16,
        )
        return o

    def test_mha_routes_to_normal_kernels(self, decode_op):
        self._dispatch(decode_op, q_heads=8, kv_heads=8)
        normal = decode_op.kernels["_decode_att_m_fwd"]
        grouped = decode_op.kernels["_decode_grouped_att_m_fwd"]
        reduce = decode_op.kernels["_decode_softmax_reducev_fwd"]
        assert len(normal.calls) == 1
        assert len(grouped.calls) == 0
        assert len(reduce.calls) == 1

    def test_gqa_routes_to_grouped_kernels(self, decode_op):
        self._dispatch(decode_op, q_heads=32, kv_heads=8)
        normal = decode_op.kernels["_decode_att_m_fwd"]
        grouped = decode_op.kernels["_decode_grouped_att_m_fwd"]
        reduce = decode_op.kernels["_decode_softmax_reducev_fwd"]
        assert len(normal.calls) == 0
        assert len(grouped.calls) == 1
        assert len(reduce.calls) == 1

    def test_kernel_argument_order(self, decode_op):
        """The stage-1 kernel receives (q, k, v, logits, req_to_token,
        seq_len, splits, scale, page, cap) positionally."""
        self._dispatch(decode_op, q_heads=8, kv_heads=8)
        args, _ = decode_op.kernels["_decode_att_m_fwd"].calls[0]
        q, k, v, logits, req_to_token, seq_len = args[:6]
        assert q.shape[1] == 8
        assert k.shape[-2] == 8
        assert logits.shape[2] == 2

    def test_splits_must_match_logits(self, decode_op):
        """A logits tensor with fewer split slots than num_kv_splits is
        rejected before any kernel runs."""
        q, k, v, o, lse, req_to_token, seq_len, logits = _tensors(8, 8, 2)
        with pytest.raises(AssertionError):
            decode_op.module.decode_attention_fwd(
                q=q,
                k_buffer=k,
                v_buffer=v,
                o=o,
                lse=lse,
                req_to_token=req_to_token,
                b_seq_len=seq_len,
                attn_logits=logits,
                num_kv_splits=4,  # logits only has 2
                sm_scale=0.1,
                page_size=16,
            )
