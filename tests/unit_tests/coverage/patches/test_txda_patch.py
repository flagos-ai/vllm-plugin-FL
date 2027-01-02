# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU tests for the TXDA early-path runtime patches.

``vllm_fl/dispatch/backends/vendor/txda/patch.py`` installs the txda
platform workarounds applied by PlatformFL.import_kernels() while
``import vllm`` is still in progress. The module imports ``vllm.logger``
at module scope, which does not exist on this host, so each test imports
it against fabricated ``vllm``/``vllm.logger`` entries installed with
monkeypatch inside the fixture (zero teardown residue; the coverage
conftest evicts the first-imported ``vllm_fl`` delta afterwards).

The ``torch_txda`` SDK is fabricated the same way (``torch_txda`` /
``torch_txda.txda`` sys.modules entries plus the ``torch.txda`` namespace
the import would register), so every path runs against recording fakes:

* ``_current_stream_txda``: per-(device, stream_id) wrapper reuse, device
  forwarding, distinct keys keeping distinct wrappers, and the
  64-entry cache clear;
* ``patch_current_stream_for_txda``: torch_utils replacement, by-name
  rebinding of importers, the idempotence flag, and the exploding-module
  rollback-and-reraise path;
* ``patch_cuda_stream_apis_for_txda``: stream/set_stream/current_stream
  delegation (nullcontext for a None stream), the saved-originals tuple,
  idempotence and undo;
* ``patch_aux_stream_for_txda``: the disabled default, the dedicated
  ``torch.txda.Stream`` for truthy VLLM_FL_TXDA_AUX_STREAM, env parsing,
  rebind selection, and the missing-Stream failure leaving the module
  untouched;
* ``_preflight`` / ``apply_txda_patches`` / ``rollback_txda_patches``:
  preflight failure running no steps, step ordering with None undos
  skipped, idempotence, mid-chain failure rollback, newest-first
  rollback that swallows undo errors, and a full apply -> rollback ->
  re-apply cycle over the real step list with every collaborator
  fabricated;
* ``_txda_get_device_index``: verbatim pass-through, None/negative
  fallback to the current device, and the failure fallback to 0;
* ``_CurrentDeviceGuard`` / ``_exchange_device_skip_current``: the
  no-op-when-current fast path (original guard never constructed), real
  switches through the captured original class, tensor idx
  normalisation, negative idx, and the current_device failure fallback;
* ``patch_noop_device_guard_for_txda`` / ``capture_guard_context``:
  guard + _exchange_device replacement, the env kill-switch, missing
  SDK registration / entry-point downgrades, undo, and the
  exception-safe capture restore;
* ``patch_torch_compile_off_for_txda``: platform / FL_TEST_PLATFORM
  gating, the identity compile in decorator and function forms, and
  undo;
* ``patch_accelerator_memory_info_for_txda``: forwarding to
  ``torch.txda.mem_get_info`` for explicit and default devices, missing
  entry-point downgrade, idempotence and undo.
"""

import contextlib
import importlib
import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

MODULE_NAME = "vllm_fl.dispatch.backends.vendor.txda.patch"


class _FakeStream:
    """Stream handle stand-in exposing the cache identity attributes."""

    def __init__(self, device_index, stream_id):
        self.device_index = device_index
        self.stream_id = stream_id


class _FakeTxda:
    """Configurable ``torch.txda`` stand-in with call recording.

    ``current_device_value`` may be an int or an Exception instance to
    raise; ``current_stream`` builds a fresh ``_FakeStream`` from
    ``stream_key`` on every call, mirroring the real per-call Stream
    construction the wrapper cache exists to avoid.
    """

    def __init__(self, current_device=0, with_stream=True, with_exchange=True):
        self.current_device_value = current_device
        self.stream_key = (0, 1)
        self.current_stream_calls = []
        self.handed_out = []
        self.current_device_calls = []
        self.stream_ctx_calls = []
        self.set_stream_calls = []
        self.mem_get_info_calls = []
        self.exchange_calls = []
        self.get_device_index_calls = []
        self.resolved_index = 0

        class _OriginalDeviceGuard:
            def __init__(self, idx):
                self.idx = idx

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        self.device = _OriginalDeviceGuard
        self.orig_device_cls = _OriginalDeviceGuard

        if with_stream:

            class _Stream:
                def __init__(self):
                    self.is_dedicated = True

            self.Stream = _Stream

        if with_exchange:

            def _orig_exchange(idx):
                self.exchange_calls.append(idx)
                return ("exchanged", idx)

            self._exchange_device = _orig_exchange
            self.orig_exchange_device = _orig_exchange

    def current_device(self):
        self.current_device_calls.append(None)
        if isinstance(self.current_device_value, Exception):
            raise self.current_device_value
        return self.current_device_value

    def current_stream(self, device=None):
        self.current_stream_calls.append(device)
        stream = _FakeStream(*self.stream_key)
        self.handed_out.append(stream)
        return stream

    def stream(self, s):
        self.stream_ctx_calls.append(s)
        return ("txda-stream", s)

    def set_stream(self, s):
        self.set_stream_calls.append(s)

    def mem_get_info(self, device=None):
        self.mem_get_info_calls.append(device)
        return (11, 22)

    def _get_device_index(self, device, optional=False):
        self.get_device_index_calls.append((device, optional))
        if isinstance(self.resolved_index, Exception):
            raise self.resolved_index
        return self.resolved_index


class _ExplodingModule(ModuleType):
    """Module whose ``current_stream`` lookup raises a non-AttributeError."""

    def __getattr__(self, name):
        if name == "current_stream":
            raise ValueError("exploding current_stream")
        raise AttributeError(name)


@pytest.fixture(autouse=True)
def _clean_txda_env(monkeypatch):
    """Deterministic env: every knob the module reads starts unset."""
    for key in (
        "VLLM_FL_TXDA_AUX_STREAM",
        "VLLM_FL_TXDA_NOOP_DEVICE_GUARD",
        "VLLM_FL_TXDA_TORCH_COMPILE",
        "FL_TEST_PLATFORM",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def tp(monkeypatch):
    """Import patch.py against a fabricated ``vllm.logger``.

    The real module imports ``vllm.logger`` at module scope, which does
    not exist on this host. Fabricated ``vllm`` / ``vllm.logger`` entries
    are installed with monkeypatch (restored on teardown) and the module
    is imported fresh; the coverage conftest evicts the first-imported
    ``vllm_fl`` delta afterwards, so module-global patch state
    (_undo_stack, _stream_cache, _orig_device_cls) starts clean per test.
    """
    vllm = ModuleType("vllm")
    vllm_logger = ModuleType("vllm.logger")
    vllm_logger.init_logger = lambda name: logging.getLogger(name)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.logger", vllm_logger)
    return importlib.import_module(MODULE_NAME)


@pytest.fixture
def _cuda_stream_snapshot(monkeypatch):
    """Safety net: restore torch.cuda stream APIs even if a test forgets
    to call the undo returned by the patch."""
    for attr in ("stream", "set_stream", "current_stream"):
        monkeypatch.setattr(torch.cuda, attr, getattr(torch.cuda, attr))
    monkeypatch.setattr(torch.cuda, "_fl_txda_stream_patched", False, raising=False)
    monkeypatch.setattr(torch.cuda, "_fl_txda_orig", None, raising=False)


def _install_fake_txda(monkeypatch, current_device=0, **kwargs):
    """Register ``torch_txda`` (plus the ``torch.txda`` namespace the SDK
    import would install) and return the fake."""
    fake = _FakeTxda(current_device, **kwargs)
    monkeypatch.setitem(sys.modules, "torch_txda", ModuleType("torch_txda"))
    internals = ModuleType("torch_txda.txda")
    internals._get_device_index = fake._get_device_index
    monkeypatch.setitem(sys.modules, "torch_txda.txda", internals)
    monkeypatch.setattr(torch, "txda", fake, raising=False)
    return fake


def _install_torch_utils(monkeypatch):
    """Fabricate the ``vllm.utils.torch_utils`` module the patches target."""
    tu = ModuleType("vllm.utils.torch_utils")

    def _orig_current_stream(device=None):
        return "orig-current-stream"

    def _orig_aux_stream(index=0):
        return "orig-aux-stream"

    tu.current_stream = _orig_current_stream
    tu.aux_stream = _orig_aux_stream
    utils = ModuleType("vllm.utils")
    utils.torch_utils = tu
    sys.modules["vllm"].utils = utils
    monkeypatch.setitem(sys.modules, "vllm.utils", utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", tu)
    return tu


def _install_rebind_target(monkeypatch, tu, name):
    """A module that bound ``current_stream``/``aux_stream`` by name."""
    mod = ModuleType(name)
    mod.current_stream = tu.current_stream
    mod.aux_stream = tu.aux_stream
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def _install_current_platform(monkeypatch, device_type):
    """Fabricate ``vllm.platforms.current_platform`` with a device_type."""
    platforms = ModuleType("vllm.platforms")
    platforms.current_platform = SimpleNamespace(device_type=device_type)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    return platforms


# =============================================================================
# _current_stream_txda
# =============================================================================


class TestCurrentStreamTxda:
    def test_reuses_the_wrapper_per_stream_key(self, tp, monkeypatch):
        fake = _install_fake_txda(monkeypatch)
        first = tp._current_stream_txda()
        second = tp._current_stream_txda()
        # The backend is queried every call and builds a fresh handle...
        assert len(fake.handed_out) == 2
        assert fake.handed_out[0] is not fake.handed_out[1]
        # ...but the wrapper object is reused for the same key.
        assert first is fake.handed_out[0]
        assert second is first

    def test_device_argument_is_forwarded(self, tp, monkeypatch):
        fake = _install_fake_txda(monkeypatch)
        tp._current_stream_txda(7)
        assert fake.current_stream_calls == [7]

    def test_distinct_stream_keys_get_distinct_wrappers(self, tp, monkeypatch):
        fake = _install_fake_txda(monkeypatch)
        fake.stream_key = (0, 1)
        one = tp._current_stream_txda()
        fake.stream_key = (1, 1)
        two = tp._current_stream_txda()
        fake.stream_key = (0, 1)
        one_again = tp._current_stream_txda()
        assert one is not two
        assert one_again is one

    def test_cache_is_cleared_once_full(self, tp, monkeypatch):
        fake = _install_fake_txda(monkeypatch)
        for i in range(tp._STREAM_CACHE_MAX):
            tp._stream_cache[(i, i)] = object()

        fake.stream_key = (100, 100)
        fresh = tp._current_stream_txda()
        assert list(tp._stream_cache) == [(100, 100)]
        assert fresh is fake.handed_out[0]

        # A key evicted by the clear is materialised again and cached.
        fake.stream_key = (50, 50)
        old = tp._current_stream_txda()
        assert len(tp._stream_cache) == 2
        assert old is tp._current_stream_txda()


# =============================================================================
# patch_current_stream_for_txda
# =============================================================================


class TestPatchCurrentStreamForTxda:
    def test_replaces_torch_utils_and_rebinds_by_name_importers(
        self, tp, monkeypatch, caplog
    ):
        _install_fake_txda(monkeypatch)
        tu = _install_torch_utils(monkeypatch)
        importer = _install_rebind_target(monkeypatch, tu, "vllm.distributed.pynccl")
        orig = tu.current_stream
        caplog.set_level(logging.DEBUG)

        undo = tp.patch_current_stream_for_txda()

        assert undo is not None
        assert tu.current_stream is tp._current_stream_txda
        assert tu._fl_txda_stream_patched is True
        assert importer.current_stream is tp._current_stream_txda
        assert "Patched vllm.utils.torch_utils.current_stream" in caplog.text

        undo()

        assert tu.current_stream is orig
        assert tu._fl_txda_stream_patched is False
        assert importer.current_stream is orig

    def test_flag_short_circuits_before_any_replacement(self, tp, monkeypatch):
        _install_fake_txda(monkeypatch)
        tu = _install_torch_utils(monkeypatch)
        tu._fl_txda_stream_patched = True
        orig = tu.current_stream
        assert tp.patch_current_stream_for_txda() is None
        assert tu.current_stream is orig

    def test_rebind_explosion_undoes_and_reraises(self, tp, monkeypatch):
        _install_fake_txda(monkeypatch)
        tu = _install_torch_utils(monkeypatch)
        importer = _install_rebind_target(monkeypatch, tu, "vllm.distributed.pynccl")
        orig = tu.current_stream
        exploding = _ExplodingModule("vllm.broken.importer")
        monkeypatch.setitem(sys.modules, "vllm.broken.importer", exploding)

        with pytest.raises(ValueError, match="exploding current_stream"):
            tp.patch_current_stream_for_txda()

        assert tu.current_stream is orig
        assert tu._fl_txda_stream_patched is False
        assert importer.current_stream is orig

    def test_unrelated_current_stream_functions_are_left_alone(self, tp, monkeypatch):
        _install_fake_txda(monkeypatch)
        tu = _install_torch_utils(monkeypatch)
        other = ModuleType("vllm.distributed.other")

        def _own_current_stream():
            return "own"

        other.current_stream = _own_current_stream
        monkeypatch.setitem(sys.modules, "vllm.distributed.other", other)

        undo = tp.patch_current_stream_for_txda()
        try:
            assert tu.current_stream is tp._current_stream_txda
            assert other.current_stream is _own_current_stream
        finally:
            undo()
        assert other.current_stream is _own_current_stream

    def test_patched_function_serves_cached_live_streams(self, tp, monkeypatch):
        fake = _install_fake_txda(monkeypatch)
        tu = _install_torch_utils(monkeypatch)
        undo = tp.patch_current_stream_for_txda()
        try:
            first = tu.current_stream(5)
            second = tu.current_stream(5)
            assert first is second
            assert fake.current_stream_calls == [5, 5]
            assert isinstance(first, _FakeStream)
            # A stream switch is observed on the very next call (live
            # lookup, not the stale default stream).
            fake.stream_key = (0, 2)
            third = tu.current_stream(5)
            assert third is not first
            assert third.stream_id == 2
        finally:
            undo()
        assert tu.current_stream("unused") == "orig-current-stream"


# =============================================================================
# patch_cuda_stream_apis_for_txda
# =============================================================================


class TestPatchCudaStreamApisForTxda:
    def test_delegates_all_three_apis_and_undoes(
        self, tp, monkeypatch, _cuda_stream_snapshot
    ):
        fake = _install_fake_txda(monkeypatch)
        orig_stream = torch.cuda.stream
        orig_set_stream = torch.cuda.set_stream
        orig_current_stream = torch.cuda.current_stream

        undo = tp.patch_cuda_stream_apis_for_txda()

        assert undo is not None
        assert torch.cuda.stream is not orig_stream
        assert torch.cuda.set_stream is not orig_set_stream
        assert torch.cuda.current_stream is not orig_current_stream
        assert torch.cuda._fl_txda_stream_patched is True
        assert torch.cuda._fl_txda_orig == (
            orig_stream,
            orig_set_stream,
            orig_current_stream,
        )

        with torch.cuda.stream(None) as entered:
            assert entered is None
        sentinel = object()
        ctx = torch.cuda.stream(sentinel)
        assert isinstance(ctx, tuple)
        assert fake.stream_ctx_calls == [sentinel]
        torch.cuda.set_stream(sentinel)
        assert fake.set_stream_calls == [sentinel]

        first = torch.cuda.current_stream(3)
        second = torch.cuda.current_stream(3)
        assert first is second
        assert fake.current_stream_calls == [3, 3]
        assert isinstance(first, _FakeStream)

        undo()

        assert torch.cuda.stream is orig_stream
        assert torch.cuda.set_stream is orig_set_stream
        assert torch.cuda.current_stream is orig_current_stream
        assert torch.cuda._fl_txda_stream_patched is False
        assert torch.cuda._fl_txda_orig is None

    def test_none_stream_yields_nullcontext(
        self, tp, monkeypatch, _cuda_stream_snapshot
    ):
        _install_fake_txda(monkeypatch)
        undo = tp.patch_cuda_stream_apis_for_txda()
        try:
            ctx = torch.cuda.stream(None)
            assert isinstance(ctx, contextlib.nullcontext)
            with ctx:
                pass
        finally:
            undo()

    def test_flag_short_circuits(self, tp, monkeypatch, _cuda_stream_snapshot):
        _install_fake_txda(monkeypatch)
        monkeypatch.setattr(torch.cuda, "_fl_txda_stream_patched", True)
        orig_stream = torch.cuda.stream
        assert tp.patch_cuda_stream_apis_for_txda() is None
        assert torch.cuda.stream is orig_stream


# =============================================================================
# patch_aux_stream_for_txda
# =============================================================================


class TestPatchAuxStreamForTxda:
    def test_disabled_by_default_patching_and_undo(self, tp, monkeypatch, caplog):
        _install_fake_txda(monkeypatch)
        tu = _install_torch_utils(monkeypatch)
        importer = _install_rebind_target(monkeypatch, tu, "vllm.distributed.ubatching")
        orig = tu.aux_stream
        tu._aux_stream = "pre-existing-sentinel"
        caplog.set_level(logging.DEBUG)

        undo = tp.patch_aux_stream_for_txda()

        assert undo is not None
        assert tu.aux_stream() is None
        assert tu._aux_stream is None
        assert importer.aux_stream is tu.aux_stream
        assert "None (SharedExperts sync path)" in caplog.text

        undo()

        assert tu.aux_stream is orig
        assert tu._aux_stream == "pre-existing-sentinel"
        assert importer.aux_stream is orig

    def test_enabled_creates_dedicated_stream_and_undo(self, tp, monkeypatch, caplog):
        fake = _install_fake_txda(monkeypatch)
        tu = _install_torch_utils(monkeypatch)
        monkeypatch.setenv("VLLM_FL_TXDA_AUX_STREAM", "1")
        orig = tu.aux_stream
        caplog.set_level(logging.DEBUG)

        undo = tp.patch_aux_stream_for_txda()

        assert undo is not None
        stream = tu.aux_stream()
        assert isinstance(stream, fake.Stream)
        assert tu.aux_stream() is stream
        assert tu._aux_stream is stream
        assert "dedicated torch.txda.Stream" in caplog.text

        undo()

        assert tu.aux_stream is orig
        assert tu._aux_stream is None

    @pytest.mark.parametrize(
        "value,dedicated",
        [
            ("1", True),
            ("true", True),
            ("on", True),
            ("TRUE", True),
            ("0", False),
            ("off", False),
            ("bogus", False),
            ("on ", False),
        ],
    )
    def test_env_value_parsing(self, tp, monkeypatch, value, dedicated):
        fake = _install_fake_txda(monkeypatch)
        tu = _install_torch_utils(monkeypatch)
        monkeypatch.setenv("VLLM_FL_TXDA_AUX_STREAM", value)

        undo = tp.patch_aux_stream_for_txda()
        try:
            stream = tu.aux_stream()
            if dedicated:
                assert isinstance(stream, fake.Stream)
                assert stream is tu._aux_stream
            else:
                assert stream is None
                assert tu._aux_stream is None
        finally:
            undo()

    def test_unrelated_aux_stream_functions_are_left_alone(self, tp, monkeypatch):
        _install_fake_txda(monkeypatch)
        _install_torch_utils(monkeypatch)
        other = ModuleType("vllm.distributed.unrelated")

        def _own():
            return "own"

        other.aux_stream = _own
        monkeypatch.setitem(sys.modules, "vllm.distributed.unrelated", other)

        undo = tp.patch_aux_stream_for_txda()
        assert other.aux_stream is _own
        undo()
        assert other.aux_stream is _own

    def test_missing_stream_class_raises_before_touching_torch_utils(
        self, tp, monkeypatch
    ):
        _install_fake_txda(monkeypatch, with_stream=False)
        monkeypatch.setenv("VLLM_FL_TXDA_AUX_STREAM", "1")
        tu = _install_torch_utils(monkeypatch)
        orig = tu.aux_stream

        with pytest.raises(AttributeError, match="Stream"):
            tp.patch_aux_stream_for_txda()

        assert tu.aux_stream is orig
        assert not hasattr(tu, "_aux_stream")


# =============================================================================
# _preflight / apply_txda_patches / rollback_txda_patches
# =============================================================================


class TestApplyAndRollback:
    def test_patch_steps_are_wired_in_the_documented_order(self, tp):
        assert [name for name, _ in tp._PATCH_STEPS] == [
            "current_stream",
            "cuda_stream_apis",
            "device_guard",
            "aux_stream",
            "torch_compile",
            "accelerator_memory_info",
        ]

    def test_apply_runs_steps_in_order_and_skips_none_undos(self, tp, monkeypatch):
        monkeypatch.setattr(torch, "txda", object(), raising=False)
        events = []
        steps = []
        for name in ("one", "two", "skip"):
            undo_fn = None
            if name != "skip":

                def make_undo(name=name):
                    def undo():
                        events.append(("undo", name))

                    return undo

                undo_fn = make_undo()

            def make_step(name=name, undo_fn=undo_fn):
                def run():
                    events.append(("apply", name))
                    return undo_fn

                return run

            steps.append((name, make_step()))
        monkeypatch.setattr(tp, "_PATCH_STEPS", tuple(steps))

        tp.apply_txda_patches()

        assert events == [("apply", "one"), ("apply", "two"), ("apply", "skip")]
        assert tp._patches_applied is True
        assert [name for name, _ in tp._undo_stack] == ["one", "two"]

    def test_second_apply_short_circuits(self, tp, monkeypatch):
        monkeypatch.setattr(torch, "txda", object(), raising=False)
        calls = []

        def step():
            calls.append("run")
            return None

        monkeypatch.setattr(tp, "_PATCH_STEPS", (("only", step),))
        tp.apply_txda_patches()
        assert calls == ["run"]
        tp.apply_txda_patches()
        assert calls == ["run"]

    def test_step_failure_rolls_back_and_reraises(self, tp, monkeypatch):
        monkeypatch.setattr(torch, "txda", object(), raising=False)
        events = []

        def undo_one():
            events.append(("undo", "one"))

        def step_one():
            events.append(("apply", "one"))
            return undo_one

        def boom():
            events.append(("apply", "boom"))
            raise RuntimeError("boom")

        monkeypatch.setattr(tp, "_PATCH_STEPS", (("one", step_one), ("boom", boom)))

        with pytest.raises(RuntimeError, match="boom"):
            tp.apply_txda_patches()

        assert events == [("apply", "one"), ("apply", "boom"), ("undo", "one")]
        assert tp._undo_stack == []
        assert tp._patches_applied is False

    def test_preflight_failure_runs_no_steps(self, tp, monkeypatch):
        monkeypatch.delattr(torch, "txda", raising=False)
        calls = []

        def step():
            calls.append("run")
            return None

        monkeypatch.setattr(tp, "_PATCH_STEPS", (("only", step),))

        with pytest.raises(RuntimeError, match="require torch.txda"):
            tp.apply_txda_patches()

        assert calls == []
        assert tp._patches_applied is False
        assert tp._undo_stack == []

    def test_preflight(self, tp, monkeypatch):
        monkeypatch.delattr(torch, "txda", raising=False)
        with pytest.raises(RuntimeError, match="require torch.txda"):
            tp._preflight()

        monkeypatch.setattr(torch, "txda", object(), raising=False)
        tp._preflight()

    def test_rollback_pops_newest_first_and_swallows_undo_errors(self, tp, caplog):
        events = []

        def undo(marker):
            def run():
                events.append(marker)
                if marker == "boom":
                    raise RuntimeError("undo boom")

            return run

        tp._undo_stack.extend(
            [("a", undo("a")), ("boom", undo("boom")), ("c", undo("c"))]
        )
        tp._patches_applied = True
        caplog.set_level(logging.ERROR)

        tp.rollback_txda_patches()

        assert events == ["c", "boom", "a"]
        assert tp._undo_stack == []
        assert tp._patches_applied is False
        assert "Failed to roll back txda patch 'boom'" in caplog.text


class TestApplyEndToEnd:
    @pytest.fixture
    def wired(self, tp, monkeypatch):
        """Fabricate every collaborator the real patch steps touch."""
        fake = _install_fake_txda(monkeypatch)
        tu = _install_torch_utils(monkeypatch)
        importer = _install_rebind_target(monkeypatch, tu, "vllm.distributed.pynccl")
        _install_current_platform(monkeypatch, "txda")

        def _orig_info(device=None):
            return "orig-info"

        accelerator = SimpleNamespace(get_memory_info=_orig_info)
        monkeypatch.setattr(torch, "accelerator", accelerator, raising=False)
        for attr in ("stream", "set_stream", "current_stream"):
            monkeypatch.setattr(torch.cuda, attr, getattr(torch.cuda, attr))
        monkeypatch.setattr(torch.cuda, "_fl_txda_stream_patched", False, raising=False)
        monkeypatch.setattr(torch.cuda, "_fl_txda_orig", None, raising=False)
        monkeypatch.setattr(torch, "compile", torch.compile)
        monkeypatch.setattr(torch, "_fl_txda_compile_disabled", False, raising=False)
        return SimpleNamespace(
            fake=fake, tu=tu, importer=importer, accelerator=accelerator
        )

    def test_full_apply_then_rollback_restores_everything(self, tp, wired, caplog):
        tu = wired.tu
        fake = wired.fake
        orig_current = tu.current_stream
        orig_aux = tu.aux_stream
        orig_cuda = (
            torch.cuda.stream,
            torch.cuda.set_stream,
            torch.cuda.current_stream,
        )
        orig_compile = torch.compile
        orig_get_info = wired.accelerator.get_memory_info
        caplog.set_level(logging.DEBUG)

        tp.apply_txda_patches()

        assert tp._patches_applied is True
        assert [name for name, _ in tp._undo_stack] == [
            name for name, _ in tp._PATCH_STEPS
        ]
        # current_stream: replaced, rebound, live and cached.
        assert tu.current_stream is tp._current_stream_txda
        assert tu._fl_txda_stream_patched is True
        assert wired.importer.current_stream is tp._current_stream_txda
        first = tu.current_stream()
        assert first is tu.current_stream()
        # cuda stream apis: delegated.
        assert torch.cuda.stream is not orig_cuda[0]
        with torch.cuda.stream(None):
            pass
        assert torch.cuda.set_stream is not orig_cuda[1]
        assert torch.cuda.current_stream is not orig_cuda[2]
        # device guard: replaced with the skip-when-current variants.
        assert torch.txda.device is tp._CurrentDeviceGuard
        assert torch.txda._exchange_device is tp._exchange_device_skip_current
        assert fake._fl_txda_guard_patched is True
        # aux stream: disabled default.
        assert tu.aux_stream() is None
        assert wired.importer.aux_stream is tu.aux_stream
        # torch.compile: identity.
        assert torch.compile is not orig_compile

        def _sample():
            return 42

        assert torch.compile(_sample) is _sample
        assert torch._fl_txda_compile_disabled is True
        # accelerator memory info: forwarded to torch.txda.mem_get_info.
        assert wired.accelerator.get_memory_info is not orig_get_info
        assert wired.accelerator.get_memory_info("dev") == (11, 22)
        assert fake.mem_get_info_calls == ["dev"]
        for fragment in (
            "Patched vllm.utils.torch_utils.current_stream",
            "Patched torch.cuda stream APIs",
            "Patched torch.txda device guard",
            "Disabled torch.compile on TXDA",
            "Patched torch.accelerator.get_memory_info",
        ):
            assert fragment in caplog.text

        tp.rollback_txda_patches()

        assert tp._patches_applied is False
        assert tp._undo_stack == []
        assert tu.current_stream is orig_current
        assert tu._fl_txda_stream_patched is False
        assert wired.importer.current_stream is orig_current
        assert (
            torch.cuda.stream,
            torch.cuda.set_stream,
            torch.cuda.current_stream,
        ) == orig_cuda
        assert torch.txda.device is fake.orig_device_cls
        assert torch.txda._exchange_device is fake.orig_exchange_device
        assert fake._fl_txda_guard_patched is False
        assert tu.aux_stream is orig_aux
        assert wired.importer.aux_stream is orig_aux
        assert torch.compile is orig_compile
        assert torch._fl_txda_compile_disabled is False
        assert wired.accelerator.get_memory_info is orig_get_info
        assert wired.accelerator._fl_txda_memory_info_patched is False

    def test_reapply_after_rollback(self, tp, wired):
        tp.apply_txda_patches()
        tp.rollback_txda_patches()
        tp.apply_txda_patches()
        assert tp._patches_applied is True
        assert len(tp._undo_stack) == len(tp._PATCH_STEPS)
        tp.rollback_txda_patches()
        assert tp._patches_applied is False


# =============================================================================
# _txda_get_device_index
# =============================================================================


class TestTxdaGetDeviceIndex:
    def test_positive_index_returned_verbatim(self, tp, monkeypatch):
        fake = _install_fake_txda(monkeypatch)
        fake.resolved_index = 3
        assert tp._txda_get_device_index("txda:1") == 3
        assert fake.get_device_index_calls == [("txda:1", True)]

    def test_none_index_falls_back_to_current_device(self, tp, monkeypatch):
        fake = _install_fake_txda(monkeypatch, current_device=5)
        fake.resolved_index = None
        assert tp._txda_get_device_index(None) == 5

    def test_negative_index_falls_back_to_current_device(self, tp, monkeypatch):
        fake = _install_fake_txda(monkeypatch, current_device=5)
        fake.resolved_index = -1
        assert tp._txda_get_device_index("txda") == 5

    def test_current_device_failure_returns_zero(self, tp, monkeypatch):
        fake = _install_fake_txda(monkeypatch, current_device=RuntimeError("no device"))
        fake.resolved_index = None
        assert tp._txda_get_device_index(None) == 0


# =============================================================================
# _CurrentDeviceGuard
# =============================================================================


class TestCurrentDeviceGuard:
    def test_init_resolves_and_normalises_the_index(self, tp, monkeypatch):
        seen = []

        def fake_resolve(device):
            seen.append(device)
            return 7

        monkeypatch.setattr(tp, "_txda_get_device_index", fake_resolve)
        guard = tp._CurrentDeviceGuard("txda:3")
        assert seen == ["txda:3"]
        assert guard.idx == 7
        assert guard._inner is None
        assert guard._switched is False

    def test_enter_is_noop_when_already_current(self, tp, monkeypatch):
        fake = _install_fake_txda(monkeypatch, current_device=3)
        monkeypatch.setattr(tp, "_txda_get_device_index", lambda device: 3)

        def _boom(idx):
            raise AssertionError("original guard must not be constructed")

        monkeypatch.setattr(tp, "_orig_device_cls", _boom)

        guard = tp._CurrentDeviceGuard()
        assert guard.__enter__() is None
        assert guard._switched is False
        assert guard._inner is None
        assert fake.current_device_calls == [None]
        assert guard.__exit__(None, None, None) is False

    def test_enter_switches_through_the_original_guard(self, tp, monkeypatch):
        _install_fake_txda(monkeypatch, current_device=3)
        monkeypatch.setattr(tp, "_txda_get_device_index", lambda device: 5)
        constructed = []

        class _Inner:
            def __init__(self, idx):
                self.idx = idx
                self.exited = None
                constructed.append(self)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.exited = args
                return False

        monkeypatch.setattr(tp, "_orig_device_cls", _Inner)
        guard = tp._CurrentDeviceGuard("txda:5")

        inner = guard.__enter__()

        assert inner is constructed[0]
        assert constructed[0].idx == 5
        assert guard._switched is True
        assert guard._inner is inner

        assert guard.__exit__(None, None, None) is False
        assert constructed[0].exited == (None, None, None)

    def test_enter_switches_when_current_device_fails(self, tp, monkeypatch):
        fake = _install_fake_txda(
            monkeypatch, current_device=RuntimeError("device gone")
        )
        monkeypatch.setattr(tp, "_txda_get_device_index", lambda device: 5)
        constructed = []

        class _Inner:
            def __init__(self, idx):
                self.idx = idx
                constructed.append(self)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(tp, "_orig_device_cls", _Inner)
        guard = tp._CurrentDeviceGuard()

        assert guard.__enter__() is constructed[-1]
        assert guard._switched is True
        assert fake.current_device_calls == [None]

    def test_exit_without_switch_returns_false(self, tp, monkeypatch):
        _install_fake_txda(monkeypatch, current_device=3)
        monkeypatch.setattr(tp, "_txda_get_device_index", lambda device: 3)
        guard = tp._CurrentDeviceGuard()
        guard.__enter__()
        assert guard.__exit__(ValueError, ValueError("x"), None) is False


# =============================================================================
# _exchange_device_skip_current
# =============================================================================


class TestExchangeDeviceSkipCurrent:
    @pytest.fixture
    def orig_exchange(self, tp, monkeypatch):
        calls = []

        def _orig(idx):
            calls.append(idx)
            return ("exchanged", idx)

        monkeypatch.setattr(tp, "_orig_exchange_device", _orig)
        return calls

    def test_same_device_skips_the_driver_call(self, tp, monkeypatch, orig_exchange):
        _install_fake_txda(monkeypatch, current_device=2)
        assert tp._exchange_device_skip_current(2) == 2
        assert orig_exchange == []

    def test_negative_idx_skips_the_driver_call(self, tp, monkeypatch, orig_exchange):
        _install_fake_txda(monkeypatch, current_device=2)
        assert tp._exchange_device_skip_current(-1) == 2
        assert orig_exchange == []

    def test_tensor_idx_is_normalised_before_compare(
        self, tp, monkeypatch, orig_exchange
    ):
        _install_fake_txda(monkeypatch, current_device=2)
        assert tp._exchange_device_skip_current(torch.tensor(2)) == 2
        assert orig_exchange == []

    def test_cross_device_forwarded_verbatim(self, tp, monkeypatch, orig_exchange):
        _install_fake_txda(monkeypatch, current_device=2)
        assert tp._exchange_device_skip_current(5) == ("exchanged", 5)
        assert orig_exchange == [5]

    def test_tensor_cross_device_forwarded_verbatim(
        self, tp, monkeypatch, orig_exchange
    ):
        _install_fake_txda(monkeypatch, current_device=2)
        idx = torch.tensor(5)
        assert tp._exchange_device_skip_current(idx) == ("exchanged", idx)
        assert orig_exchange == [idx]

    def test_current_device_failure_falls_back_to_orig(
        self, tp, monkeypatch, orig_exchange
    ):
        _install_fake_txda(monkeypatch, current_device=RuntimeError("device gone"))
        assert tp._exchange_device_skip_current(5) == ("exchanged", 5)
        assert orig_exchange == [5]


# =============================================================================
# patch_noop_device_guard_for_txda
# =============================================================================


class TestPatchNoopDeviceGuardForTxda:
    @pytest.mark.parametrize("value", ["0", "false", "off"])
    def test_env_disabled_returns_none(self, tp, monkeypatch, value):
        fake = _install_fake_txda(monkeypatch)
        monkeypatch.setenv("VLLM_FL_TXDA_NOOP_DEVICE_GUARD", value)
        assert tp.patch_noop_device_guard_for_txda() is None
        assert torch.txda.device is fake.orig_device_cls
        assert not hasattr(fake, "_fl_txda_guard_patched")

    def test_sdk_without_registration_returns_none(self, tp, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_txda", ModuleType("torch_txda"))
        monkeypatch.delattr(torch, "txda", raising=False)
        assert tp.patch_noop_device_guard_for_txda() is None

    def test_flag_short_circuits(self, tp, monkeypatch):
        fake = _install_fake_txda(monkeypatch)
        fake._fl_txda_guard_patched = True
        assert tp.patch_noop_device_guard_for_txda() is None
        assert torch.txda.device is fake.orig_device_cls

    def test_replaces_guard_and_exchange_and_undoes(self, tp, monkeypatch, caplog):
        fake = _install_fake_txda(monkeypatch)
        caplog.set_level(logging.DEBUG)

        undo = tp.patch_noop_device_guard_for_txda()

        assert undo is not None
        assert torch.txda.device is tp._CurrentDeviceGuard
        assert torch.txda._exchange_device is tp._exchange_device_skip_current
        assert tp._orig_device_cls is fake.orig_device_cls
        assert tp._orig_exchange_device is fake.orig_exchange_device
        assert fake._fl_txda_guard_patched is True
        assert "Patched torch.txda device guard" in caplog.text

        undo()

        assert torch.txda.device is fake.orig_device_cls
        assert torch.txda._exchange_device is fake.orig_exchange_device
        assert fake._fl_txda_guard_patched is False

    def test_missing_exchange_device_still_patches_the_guard(self, tp, monkeypatch):
        fake = _install_fake_txda(monkeypatch, with_exchange=False)

        undo = tp.patch_noop_device_guard_for_txda()

        assert undo is not None
        assert torch.txda.device is tp._CurrentDeviceGuard
        assert tp._orig_exchange_device is None
        assert not hasattr(fake, "_exchange_device")

        undo()

        assert torch.txda.device is fake.orig_device_cls


# =============================================================================
# patch_torch_compile_off_for_txda
# =============================================================================


class TestPatchTorchCompileOffForTxda:
    def test_env_keep_upstream_returns_none(self, tp, monkeypatch):
        _install_current_platform(monkeypatch, "txda")
        monkeypatch.setenv("VLLM_FL_TXDA_TORCH_COMPILE", "1")
        orig = torch.compile
        assert tp.patch_torch_compile_off_for_txda() is None
        assert torch.compile is orig

    def test_non_txda_platform_returns_none(self, tp, monkeypatch):
        _install_current_platform(monkeypatch, "cuda")
        orig = torch.compile
        assert tp.patch_torch_compile_off_for_txda() is None
        assert torch.compile is orig

    def test_mismatched_fl_test_platform_returns_none(self, tp, monkeypatch):
        _install_current_platform(monkeypatch, "txda")
        monkeypatch.setenv("FL_TEST_PLATFORM", "cuda")
        orig = torch.compile
        assert tp.patch_torch_compile_off_for_txda() is None
        assert torch.compile is orig

    @pytest.mark.parametrize("value", ["txda", "TXDA", "  txda  "])
    def test_matching_fl_test_platform_still_applies(self, tp, monkeypatch, value):
        _install_current_platform(monkeypatch, "txda")
        monkeypatch.setenv("FL_TEST_PLATFORM", value)
        monkeypatch.setattr(torch, "compile", torch.compile)
        undo = tp.patch_torch_compile_off_for_txda()
        assert undo is not None
        undo()

    def test_flag_short_circuits(self, tp, monkeypatch):
        _install_current_platform(monkeypatch, "txda")
        monkeypatch.setattr(torch, "_fl_txda_compile_disabled", True, raising=False)
        orig = torch.compile
        assert tp.patch_torch_compile_off_for_txda() is None
        assert torch.compile is orig

    def test_identity_compile_and_undo(self, tp, monkeypatch, caplog):
        _install_current_platform(monkeypatch, "txda")
        monkeypatch.setattr(torch, "compile", torch.compile)
        monkeypatch.setattr(torch, "_fl_txda_compile_disabled", False, raising=False)
        orig = torch.compile
        caplog.set_level(logging.DEBUG)

        undo = tp.patch_torch_compile_off_for_txda()

        assert undo is not None
        assert torch.compile is not orig
        assert torch._fl_txda_compile_disabled is True

        def sample():
            return 42

        assert torch.compile(sample) is sample
        assert torch.compile(sample, backend="eager") is sample
        decorator = torch.compile(dynamic=True)
        assert decorator(sample) is sample
        bare = torch.compile()
        assert bare(sample) is sample
        assert "Disabled torch.compile on TXDA" in caplog.text

        undo()

        assert torch.compile is orig
        assert torch._fl_txda_compile_disabled is False


# =============================================================================
# capture_guard_context
# =============================================================================


class TestCaptureGuardContext:
    def test_without_torch_txda_yields_plainly(self, tp, monkeypatch):
        monkeypatch.delattr(torch, "txda", raising=False)
        ran = False
        with tp.capture_guard_context():
            ran = True
        assert ran

    def test_swaps_guards_only_during_the_capture(self, tp, monkeypatch):
        fake = _install_fake_txda(monkeypatch)
        seen = []
        with tp.capture_guard_context():
            seen.append(torch.txda.device is tp._CurrentDeviceGuard)
            seen.append(torch.txda._exchange_device is tp._exchange_device_skip_current)
        assert seen == [True, True]
        assert torch.txda.device is fake.orig_device_cls
        assert torch.txda._exchange_device is fake.orig_exchange_device

    def test_restores_on_exception_inside_the_capture(self, tp, monkeypatch):
        fake = _install_fake_txda(monkeypatch)
        with (
            pytest.raises(RuntimeError, match="capture failed"),
            tp.capture_guard_context(),
        ):
            raise RuntimeError("capture failed")
        assert torch.txda.device is fake.orig_device_cls
        assert torch.txda._exchange_device is fake.orig_exchange_device

    def test_missing_exchange_device_attr(self, tp, monkeypatch):
        fake = _install_fake_txda(monkeypatch, with_exchange=False)
        with tp.capture_guard_context():
            assert torch.txda.device is tp._CurrentDeviceGuard
            assert not hasattr(fake, "_exchange_device")
        assert torch.txda.device is fake.orig_device_cls


# =============================================================================
# patch_accelerator_memory_info_for_txda
# =============================================================================


class TestPatchAcceleratorMemoryInfoForTxda:
    def test_missing_accelerator_returns_none(self, tp, monkeypatch):
        _install_fake_txda(monkeypatch)
        monkeypatch.delattr(torch, "accelerator", raising=False)
        assert tp.patch_accelerator_memory_info_for_txda() is None

    def test_accelerator_without_entry_point_returns_none(self, tp, monkeypatch):
        _install_fake_txda(monkeypatch)
        monkeypatch.setattr(torch, "accelerator", SimpleNamespace(), raising=False)
        assert tp.patch_accelerator_memory_info_for_txda() is None

    def test_flag_short_circuits(self, tp, monkeypatch):
        _install_fake_txda(monkeypatch)
        accel = SimpleNamespace(get_memory_info=lambda device=None: "orig")
        accel._fl_txda_memory_info_patched = True
        monkeypatch.setattr(torch, "accelerator", accel, raising=False)
        orig = accel.get_memory_info
        assert tp.patch_accelerator_memory_info_for_txda() is None
        assert accel.get_memory_info is orig

    def test_forwards_to_txda_and_undoes(self, tp, monkeypatch, caplog):
        fake = _install_fake_txda(monkeypatch)
        calls = []

        def orig_info(device=None):
            calls.append(("orig", device))
            return "orig-info"

        accel = SimpleNamespace(get_memory_info=orig_info)
        monkeypatch.setattr(torch, "accelerator", accel, raising=False)
        caplog.set_level(logging.DEBUG)

        undo = tp.patch_accelerator_memory_info_for_txda()

        assert undo is not None
        assert accel._fl_txda_memory_info_patched is True
        assert accel.get_memory_info("dev") == (11, 22)
        assert fake.mem_get_info_calls == ["dev"]
        assert accel.get_memory_info() == (11, 22)
        assert fake.mem_get_info_calls == ["dev", None]
        assert calls == []
        assert "Patched torch.accelerator.get_memory_info" in caplog.text

        undo()

        assert accel.get_memory_info is orig_info
        assert accel._fl_txda_memory_info_patched is False
