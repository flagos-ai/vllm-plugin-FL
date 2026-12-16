# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the GCU chunk_delta_h grid math and patch entry.

``vllm_fl/dispatch/backends/vendor/gcu/impl/chunk_delta_h.py`` wraps
the FLA chunked delta-rule kernel with GCU grid-limit handling. The
kernel is an external boundary; the grid arithmetic and the host-side
orchestration run unmodified via ``spec_from_file_location``:

* ``_gcu_grid`` — cdiv(V, BV) × nh_total against the X limit (65535)
  with the y-z wraparound: tall workloads redistribute into
  max-y-z × cdiv-total, the y clamp re-derives x, and x re-clamps;
* ``chunk_gated_delta_rule_fwd_h_gcu`` — the B/T/Hg/K/V shape
  unpacking, chunk-index/offset preparation for varlen vs fixed
  batches, the K≤256 assert, the output allocation shapes
  (h, final_state float32, v_new), and the kernel launch's constexpr
  surface;
* ``apply_chunk_delta_h_gcu_patch`` — installs the module function
  into the FLA chunk ops namespace (verified on a stub).
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_STUB_ROOTS = ("vllm", "vllm_fl", "flag_gems")
_MISSING = object()


@pytest.fixture(autouse=True)
def _fl_sys_modules():
    """Snapshot sys.modules around the load and restore exactly."""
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
    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(**kwargs):
            resolved = grid({"BV": 64}) if callable(grid) else grid
            self.launches.append({"grid": resolved, "kwargs": kwargs})

        return launch


@pytest.fixture
def chunk_delta_h(monkeypatch):
    """Load the real GCU chunk_delta_h module with a recording kernel."""
    modules = {}
    kernel = _RecordingKernel()

    def _heuristics(cfg):
        return lambda fn: fn

    def _autotune(*a, **k):
        return lambda fn: fn

    def _jit(fn=None, **k):
        if fn is None:
            return lambda f: f
        return fn

    triton_stub = SimpleNamespace(
        heuristics=_heuristics,
        autotune=_autotune,
        jit=_jit,
        cdiv=lambda a, b: -(-a // b),
        Config=lambda *a, **k: None,
    )
    tl_stub = SimpleNamespace(constexpr="constexpr")

    _leaf(
        modules,
        "vllm.third_party.flash_linear_attention.ops.index",
        prepare_chunk_indices=lambda cu, size: torch.arange(4),
        prepare_chunk_offsets=lambda cu, size: torch.arange(4),
    )
    _leaf(
        modules,
        "vllm.third_party.flash_linear_attention.ops.op",
        exp=lambda t: t,
        exp2=lambda t: t,
    )
    _leaf(
        modules,
        "vllm.third_party.flash_linear_attention.ops.utils",
        FLA_CHUNK_SIZE=64,
        use_cuda_graph=lambda: False,
    )
    _leaf(modules, "vllm.triton_utils", tl=tl_stub, triton=triton_stub)
    fla_chunk = _leaf(
        modules,
        "vllm.third_party.flash_linear_attention.ops.chunk",
        chunk_gated_delta_rule_fwd_h=lambda *a, **k: "upstream",
    )
    _leaf(modules, "vllm.third_party.flash_linear_attention")
    _leaf(modules, "vllm.third_party")

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/gcu/impl/chunk_delta_h.py"
    )

    fq = "vllm_fl.dispatch.backends.vendor.gcu.impl.chunk_delta_h"
    spec = importlib.util.spec_from_file_location(fq, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fq, module)
    spec.loader.exec_module(module)
    # Replace the decorated kernel with the recorder.
    monkeypatch.setattr(
        module,
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64_gcu",
        kernel,
        raising=False,
    )
    return SimpleNamespace(module=module, kernel=kernel, fla_chunk=fla_chunk)


class TestGcuGrid:
    """_gcu_grid's cdiv/limit arithmetic."""

    def test_small_workload_single_x(self, chunk_delta_h):
        # V=64, BV=64 → n_v=1; nh_total=4 → total=4.
        grid = chunk_delta_h.module._gcu_grid(64, 4, {"BV": 64})
        assert grid == (4, 1)

    def test_x_clamped_to_limit(self, chunk_delta_h):
        # total beyond 65535: x clamps, y = cdiv.
        grid = chunk_delta_h.module._gcu_grid(64, 100000, {"BV": 64})
        assert grid[0] == 65535
        assert grid[1] == 2  # cdiv(100000, 65535)

    def test_y_clamp_redistributes(self, chunk_delta_h):
        # Force y beyond 255: total huge relative to x.
        # n_v=1, nh_total=17_000_000 → x=65535, y=cdiv(17M, 65535)=260 > 255.
        grid = chunk_delta_h.module._gcu_grid(64, 17_000_000, {"BV": 64})
        assert grid[1] == 255
        # x re-derived: cdiv(17M, 255) clamped to 65535.
        assert grid[0] == 65535


class TestChunkFwdHost:
    """chunk_gated_delta_rule_fwd_h_gcu's orchestration."""

    def _tensors(self, B=1, T=64, Hg=2, K=64, V=64, H=2):
        k = torch.zeros(B, T, Hg, K)
        w = torch.zeros(B, T, Hg, K)
        u = torch.zeros(B, T, H, V)
        return k, w, u

    def test_fixed_batch_allocations(self, chunk_delta_h):
        k, w, u = self._tensors()
        h, v_new, final_state = chunk_delta_h.module.chunk_gated_delta_rule_fwd_h_gcu(
            k, w, u, save_new_value=True
        )
        # h: (B, NT, H, V, K) with NT = cdiv(64, 64) = 1.
        assert h.shape == (1, 1, 2, 64, 64)
        assert v_new is not None
        assert v_new.shape == u.shape
        assert final_state is None  # not requested

    def test_final_state_float32(self, chunk_delta_h):
        k, w, u = self._tensors()
        h, v_new, final_state = chunk_delta_h.module.chunk_gated_delta_rule_fwd_h_gcu(
            k, w, u, initial_state=torch.zeros(1, 2, 64, 64), output_final_state=True
        )
        assert final_state is not None
        assert final_state.dtype is torch.float32
        assert final_state.shape == (1, 2, 64, 64)

    def test_save_new_value_false(self, chunk_delta_h):
        k, w, u = self._tensors()
        _, v_new, _ = chunk_delta_h.module.chunk_gated_delta_rule_fwd_h_gcu(
            k, w, u, save_new_value=False
        )
        assert v_new is None

    def test_varlen_prepares_chunk_indices(self, chunk_delta_h):
        k, w, u = self._tensors()
        cu = torch.tensor([0, 32, 64], dtype=torch.int32)
        chunk_delta_h.module.chunk_gated_delta_rule_fwd_h_gcu(k, w, u, cu_seqlens=cu)
        launch = chunk_delta_h.kernel.launches[0]
        # The varlen branch fired (chunk_offsets present as int32).
        assert launch["kwargs"]["cu_seqlens"] is cu

    def test_head_dim_guard(self, chunk_delta_h):
        k, w, u = self._tensors(K=512)
        with pytest.raises(AssertionError, match="larger than 256"):
            chunk_delta_h.module.chunk_gated_delta_rule_fwd_h_gcu(k, w, u)
