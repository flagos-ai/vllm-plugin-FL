# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the Kunlunxin branch-free M-RoPE position-kernel hotfix.

``vllm_fl/dispatch/backends/vendor/kunlunxin/patches/rope_compat.py`` replaces
``vllm.v1.worker.gpu.mm.rope._prepare_rope_positions_kernel`` with a
``tl.where`` formulation, because FlagTree's XPU Triton backend cannot lower an
``scf.if`` that yields a tensor of 256+ elements.

Nothing here needs a GPU or a real Triton install:

* the position kernel is built against a fake ``vllm.triton_utils`` whose
  ``triton.jit`` returns a wrapper exposing the undecorated body, so the kernel
  body itself is executed with fake ``tl`` primitives and its stores/masks are
  asserted;
* ``apply_rope_compat`` is driven through a fake ``vllm.v1.worker.gpu.mm.rope``
  module installed per test with ``monkeypatch.setitem``.

All stub installs happen inside test bodies, never at collection time.
"""

import importlib
import logging
import sys
import types

from vllm_fl.dispatch.backends.vendor.kunlunxin.patches import rope_compat

_ROPE_MODULE = "vllm.v1.worker.gpu.mm.rope"
_KERNEL_NAME = "_prepare_rope_positions_kernel"


class _FakeVector:
    """Tiny elementwise stand-in for a ``tl`` tensor.

    Only the operations the kernel body performs are implemented: ``+`` against
    scalars/vectors, ``<`` and ``&`` for masks. Values are plain Python lists so
    assertions can compare them exactly.
    """

    def __init__(self, values):
        self.values = list(values)

    def _binary(self, other, op):
        if isinstance(other, _FakeVector):
            return _FakeVector(op(a, b) for a, b in zip(self.values, other.values))
        return _FakeVector(op(value, other) for value in self.values)

    def __add__(self, other):
        return self._binary(other, lambda a, b: a + b)

    __radd__ = __add__

    def __lt__(self, other):
        return self._binary(other, lambda a, b: a < b)

    def __and__(self, other):
        return self._binary(other, lambda a, b: bool(a) and bool(b))

    __rand__ = __and__

    def __repr__(self):
        return f"_FakeVector({self.values!r})"


class _Pointer:
    """Named pointer so the fake ``tl.load`` can dispatch on what was read."""

    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def __add__(self, other):
        suffix = "<vec>" if isinstance(other, _FakeVector) else str(other)
        return _Pointer(f"{self.name}+{suffix}")

    __radd__ = __add__

    def __repr__(self):
        return f"_Pointer({self.name!r})"


class _FakeTL:
    """Deterministic ``tl`` module stand-in that records loads and stores."""

    constexpr = object()

    def __init__(
        self,
        *,
        prefill_len,
        num_computed,
        query_start,
        query_end,
        delta,
        prefill_value,
    ):
        self.prefill_len = prefill_len
        self.num_computed = num_computed
        self.query_start = query_start
        self.query_end = query_end
        self.delta = delta
        self.prefill_value = prefill_value
        self.loads = []
        self.stores = []

    def program_id(self, axis):
        assert axis == 0
        return 0

    def arange(self, start, end):
        return _FakeVector(range(start, end))

    def static_range(self, count):
        return range(count)

    def where(self, condition, true_value, false_value):
        if isinstance(condition, _FakeVector):
            return _FakeVector(
                t if c else f
                for c, t, f in zip(
                    condition.values, true_value.values, false_value.values
                )
            )
        return true_value if condition else false_value

    def load(self, ptr, mask=None, other=None):
        name = ptr.name if isinstance(ptr, _Pointer) else str(ptr)
        self.loads.append((name, mask, other))
        if name.startswith("idx_mapping"):
            return 0
        if name.startswith("prefill_lens"):
            return self.prefill_len
        if name.startswith("num_computed_tokens"):
            return self.num_computed
        if name.startswith("query_start_loc"):
            # "query_start_loc+0" is the start, "...+0+1" the end.
            return self.query_start if name.count("+") == 1 else self.query_end
        if name.startswith("prefill_delta"):
            return self.delta
        if name.startswith("prefill_positions"):
            if isinstance(mask, _FakeVector):
                return _FakeVector([self.prefill_value] * len(mask.values))
            return self.prefill_value
        raise AssertionError(f"unexpected tl.load from {name}")

    def store(self, ptr, value, mask=None):
        name = ptr.name if isinstance(ptr, _Pointer) else str(ptr)
        self.stores.append((name, value, mask))


class _FakeTriton:
    """``triton`` module stand-in; ``jit`` keeps the undecorated body."""

    def __init__(self):
        self.kernels = []

    def jit(self, fn):
        kernel = types.SimpleNamespace(fn=fn, __name__=fn.__name__, __wrapped__=fn)
        self.kernels.append(kernel)
        return kernel


def _install_triton_utils(monkeypatch, tl):
    triton = _FakeTriton()
    fake = types.ModuleType("vllm.triton_utils")
    fake.tl = tl
    fake.triton = triton
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", fake)
    return triton


def _new_tl(**overrides):
    defaults = dict(
        prefill_len=10,
        num_computed=3,
        query_start=0,
        query_end=4,
        delta=100,
        prefill_value=7,
    )
    defaults.update(overrides)
    return _FakeTL(**defaults)


def _launch_kernel(monkeypatch, tl, *, num_dims=2, block_size=8):
    """Build the patched kernel against the fake tl and run its Python body."""
    triton = _install_triton_utils(monkeypatch, tl)
    kernel = rope_compat._build_kernel()
    kernel.fn(
        _Pointer("positions"),
        4,
        _Pointer("prefill_positions"),
        3,
        5,
        _Pointer("prefill_delta"),
        _Pointer("idx_mapping"),
        _Pointer("query_start_loc"),
        _Pointer("prefill_lens"),
        _Pointer("num_computed_tokens"),
        block_size,
        num_dims,
    )
    return triton, kernel


def _store_positions(stores):
    return [value.values for _name, value, _mask in stores]


def _fake_rope(monkeypatch):
    module = types.ModuleType(_ROPE_MODULE)
    monkeypatch.setitem(sys.modules, _ROPE_MODULE, module)
    return module


class TestBuildKernel:
    """``_build_kernel`` and the branch-free kernel body."""

    def test_build_returns_jit_wrapped_kernel(self, monkeypatch):
        tl = _new_tl()
        triton = _install_triton_utils(monkeypatch, tl)

        kernel = rope_compat._build_kernel()

        assert kernel is triton.kernels[0]
        assert kernel.__name__ == _KERNEL_NAME
        assert callable(kernel.fn)
        # Flagging is the responsibility of apply_rope_compat, not the builder.
        assert not getattr(kernel, rope_compat._PATCH_FLAG, False)

    def test_decode_path_uses_num_computed_plus_delta(self, monkeypatch):
        # num_computed == prefill_len -> is_prefill is False.
        tl = _new_tl(prefill_len=3, num_computed=3, prefill_value=7)

        _triton, kernel = _launch_kernel(monkeypatch, tl)

        assert kernel.__name__ == _KERNEL_NAME
        assert len(tl.stores) == 2  # one store per M-RoPE dim
        for positions in _store_positions(tl.stores):
            assert positions == list(range(103, 111))
        # Both dims store under the query mask (4 of 8 lanes active).
        for _name, _value, mask in tl.stores:
            assert mask.values == [True] * 4 + [False] * 4
        # The prefill load is gated off entirely on decode steps.
        prefill_loads = [
            (mask, other)
            for name, mask, other in tl.loads
            if name.startswith("prefill_positions")
        ]
        assert len(prefill_loads) == 2
        for mask, other in prefill_loads:
            assert mask.values == [False] * 8
            assert other == 0

    def test_prefill_path_uses_prefill_positions(self, monkeypatch):
        # num_computed < prefill_len -> is_prefill is True.
        tl = _new_tl(prefill_len=10, num_computed=3, prefill_value=7)

        _triton, kernel = _launch_kernel(monkeypatch, tl)

        assert kernel.__name__ == _KERNEL_NAME
        assert len(tl.stores) == 2
        for positions in _store_positions(tl.stores):
            assert positions == [7] * 8
        # On prefill steps the load mask is the query mask, not gated off.
        prefill_loads = [
            mask
            for name, mask, _other in tl.loads
            if name.startswith("prefill_positions")
        ]
        assert len(prefill_loads) == 2
        for mask in prefill_loads:
            assert mask.values == [True] * 4 + [False] * 4

    def test_block_loop_covers_multiple_tiles(self, monkeypatch):
        # num_computed == prefill_len -> decode path; query_len 12 with
        # BLOCK_SIZE 8 -> two tiles of the inner loop.
        tl = _new_tl(prefill_len=0, num_computed=0, query_end=12, prefill_value=7)

        _triton, _kernel = _launch_kernel(monkeypatch, tl, block_size=8, num_dims=1)

        # One dim, two tiles -> two stores; second tile masked to 4 lanes.
        assert len(tl.stores) == 2
        assert _store_positions(tl.stores) == [
            list(range(100, 108)),
            list(range(108, 116)),
        ]
        assert tl.stores[0][2].values == [True] * 8
        assert tl.stores[1][2].values == [True] * 4 + [False] * 4

    def test_static_range_covers_every_dim(self, monkeypatch):
        tl = _new_tl(prefill_len=3, num_computed=3, prefill_value=7)

        _triton, _kernel = _launch_kernel(monkeypatch, tl, num_dims=3)

        assert len(tl.stores) == 3
        for positions in _store_positions(tl.stores):
            assert positions == list(range(103, 111))


class TestApplyRopeCompat:
    """Installation, guard rails and failure paths of ``apply_rope_compat``."""

    def test_patch_flag_constant(self):
        assert rope_compat._PATCH_FLAG == "_vllm_fl_kunlunxin_rope_where"

    def test_missing_v2_rope_module_is_a_noop(self, monkeypatch):
        def _missing(name, *args, **kwargs):
            assert name == _ROPE_MODULE
            raise ImportError("no V2 runner")

        monkeypatch.setattr(importlib, "import_module", _missing)

        assert rope_compat.apply_rope_compat() is None

    def test_missing_kernel_attribute_is_a_noop(self, monkeypatch):
        module = _fake_rope(monkeypatch)
        tl = _new_tl()
        triton = _install_triton_utils(monkeypatch, tl)

        assert rope_compat.apply_rope_compat() is None

        assert not hasattr(module, _KERNEL_NAME)
        assert triton.kernels == []

    def test_already_patched_kernel_is_left_alone(self, monkeypatch):
        module = _fake_rope(monkeypatch)
        original = types.SimpleNamespace(__name__="external-kernel")
        setattr(original, rope_compat._PATCH_FLAG, True)
        setattr(module, _KERNEL_NAME, original)
        tl = _new_tl()
        triton = _install_triton_utils(monkeypatch, tl)

        assert rope_compat.apply_rope_compat() is None

        assert getattr(module, _KERNEL_NAME) is original
        assert triton.kernels == []

    def test_installs_kernel_and_logs(self, monkeypatch, caplog):
        module = _fake_rope(monkeypatch)
        original = types.SimpleNamespace(__name__="original-kernel")
        setattr(module, _KERNEL_NAME, original)
        tl = _new_tl()
        triton = _install_triton_utils(monkeypatch, tl)

        with caplog.at_level(logging.INFO, logger=rope_compat.__name__):
            assert rope_compat.apply_rope_compat() is None

        installed = getattr(module, _KERNEL_NAME)
        assert installed is triton.kernels[0]
        assert installed is not original
        assert getattr(installed, rope_compat._PATCH_FLAG) is True
        assert "tl.where formulation" in caplog.text
        assert "scf.if" in caplog.text

    def test_second_apply_is_idempotent(self, monkeypatch):
        module = _fake_rope(monkeypatch)
        setattr(
            module,
            _KERNEL_NAME,
            types.SimpleNamespace(__name__="original-kernel"),
        )
        builds = []
        real_build = rope_compat._build_kernel

        def counting_build():
            builds.append(1)
            return real_build()

        monkeypatch.setattr(rope_compat, "_build_kernel", counting_build)
        tl = _new_tl()
        _install_triton_utils(monkeypatch, tl)

        rope_compat.apply_rope_compat()
        first = getattr(module, _KERNEL_NAME)
        rope_compat.apply_rope_compat()

        assert getattr(module, _KERNEL_NAME) is first
        assert len(builds) == 1

    def test_manually_flagged_built_kernel_counts_as_patched(self, monkeypatch):
        module = _fake_rope(monkeypatch)
        kernel = types.SimpleNamespace(__name__="built-kernel")
        setattr(kernel, rope_compat._PATCH_FLAG, True)
        setattr(module, _KERNEL_NAME, kernel)
        tl = _new_tl()
        triton = _install_triton_utils(monkeypatch, tl)

        rope_compat.apply_rope_compat()

        assert getattr(module, _KERNEL_NAME) is kernel
        assert triton.kernels == []
