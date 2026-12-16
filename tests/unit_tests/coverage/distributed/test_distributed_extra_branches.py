# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU tests for extra vllm_fl.distributed branches not covered elsewhere.

Two gap families are targeted:

* ``vllm_fl/distributed/metax_communicator.py`` — the base suite
  (``tests/unit_tests/distributed/test_metax_communicator.py``) skips
  wherever a real ``vllm`` install is unavailable, which is every CPU-only
  CI lane. This module re-imports the real communicator stack (the same
  fabricated-vllm idiom as ``test_communicator_fl.py``) and covers the
  MetaX capture-history handoff contract: the ``_uses_real_flagcx``
  exclusion matrix, capture marking on successful all_reduce, the
  stream-fence before non-captured all_gather, grouped all_gatherv
  submissions without the fence, and the ``destroy()`` teardown ordering
  (graph wrappers released before the native communicator closes, the
  uncaptured no-op variants, double-destroy memoization, and failure
  propagation that never reuses a closed handle).

* ``vllm_fl/distributed/communicator.py`` — the post-destroy arms of the
  collective guards: ``all_gatherv``/``all_gather``/``broadcast``/``send``
  after ``destroy()`` detached the FlagCX communicator fall back to the
  base implementation / torch.distributed, and ``all_gatherv`` rejects a
  disabled FlagCX communicator with the documented assert.
"""

import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tests.unit_tests.coverage.distributed._flagcx_stubs import _OnceLogger

pytest.importorskip("torch")


class _Base:
    """Stub of vLLM's DeviceCommunicatorBase with the fields the FL
    communicator reads and writes."""

    def __init__(
        self,
        cpu_group,
        device=None,
        device_group=None,
        unique_name="",
        global_ranks=None,
        global_world_size=None,
        use_all2all=False,
    ):
        self.cpu_group = cpu_group
        self.device = device if device is not None else torch.device("cpu")
        self.device_group = device_group
        self.unique_name = unique_name
        self.global_ranks = global_ranks
        self.global_world_size = global_world_size
        self.world_size = 1
        self.rank_in_group = 0
        self.ranks = [0]
        self.use_all2all = use_all2all
        self.all2all_backend = "naive"
        self.all2all_manager = None

    def all_gather(self, input_, dim=-1):
        return ("base_all_gather", input_, dim)

    def broadcast(self, tensor, src=0):
        return ("base_broadcast", tensor, src)


class _CudaCommunicator(_Base):
    """Stub of vLLM's CudaCommunicator (bridge base for graph capture)."""


@pytest.fixture
def fl_env(monkeypatch):
    """Import the real communicator modules against vLLM boundary stubs.

    Same loader/restore idiom as ``test_communicator_fl.comm_env``: the
    vLLM boundary (base class, CUDA bridge, utils, platforms, logger) and
    the native FlagCX leaf are stubbed through ``monkeypatch.setitem`` so
    teardown removes them; the modules under test are dropped from
    ``sys.modules`` (and the package attributes cleared) so each test
    re-imports them against this environment's objects.
    """
    created = []

    class PyFlagcxCommunicator:
        def __init__(self, group=None, device=None):
            self.group = group
            self.device = device
            self.disabled = False
            self.init_error = None
            created.append(self)

    def make_flagcx(**attrs):
        instance = PyFlagcxCommunicator()
        for key, value in attrs.items():
            setattr(instance, key, value)
        return instance

    def leaf(name, **attrs):
        module = ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        return module

    def chain(name, **attrs):
        setitem = monkeypatch.setitem
        parts = name.split(".")
        for i in range(1, len(parts)):
            parent = ".".join(parts[:i])
            if parent not in sys.modules:
                setitem(sys.modules, parent, ModuleType(parent))
        return leaf(name, **attrs)

    # Import the real vllm_fl.distributed packages BEFORE stubbing so the
    # package objects (and their __path__) stay intact.
    import vllm_fl.distributed.device_communicators  # noqa: F401

    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.device_communicators.base_device_communicator",
        chain(
            "vllm.distributed.device_communicators.base_device_communicator",
            DeviceCommunicatorBase=_Base,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.device_communicators.cuda_communicator",
        chain(
            "vllm.distributed.device_communicators.cuda_communicator",
            CudaCommunicator=_CudaCommunicator,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.utils",
        chain("vllm.distributed.utils", StatelessProcessGroup=object),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms",
        leaf("vllm.platforms", current_platform=SimpleNamespace(vendor_name=None)),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.logger",
        leaf("vllm.logger", init_logger=_OnceLogger),
    )

    # Drop previously imported modules under test so they re-import against
    # this environment's stubs; monkeypatch restores the prior entries. The
    # parent package attributes are cleared too: a stale attribute survives
    # a sys.modules pop and would hand the import statement's ``as`` binding
    # the previous test's module object.
    package = sys.modules.get("vllm_fl.distributed")
    for name in (
        "vllm_fl.distributed.communicator",
        "vllm_fl.distributed.cuda_flagcx_communicator",
        "vllm_fl.distributed.metax_communicator",
    ):
        attr = name.rsplit(".", 1)[1]
        if package is not None and attr in package.__dict__:
            monkeypatch.setitem(package.__dict__, attr, package.__dict__[attr])
            del package.__dict__[attr]
        if name in sys.modules:
            monkeypatch.setitem(sys.modules, name, None)
            sys.modules.pop(name, None)

    monkeypatch.setitem(
        sys.modules,
        "vllm_fl.distributed.device_communicators.flagcx",
        leaf(
            "vllm_fl.distributed.device_communicators.flagcx",
            PyFlagcxCommunicator=PyFlagcxCommunicator,
        ),
    )

    # importlib.import_module always resolves through sys.modules, unlike
    # ``import a.b.c as c`` whose attribute-chain binding can resolve a
    # stale parent attribute to the previous test's module object.
    comm = importlib.import_module("vllm_fl.distributed.communicator")
    cuda_fl = importlib.import_module("vllm_fl.distributed.cuda_flagcx_communicator")
    metax_fl = importlib.import_module("vllm_fl.distributed.metax_communicator")

    return SimpleNamespace(
        comm=comm,
        cuda_fl=cuda_fl,
        metax_fl=metax_fl,
        created=created,
        make_flagcx=make_flagcx,
    )


def _make(fl_env, cls=None, world_size=1, flagcx=None, **kwargs):
    """Construct a communicator with a controlled world size and FlagCX.

    The base stub's __init__ is wrapped briefly to force ``world_size``
    after the base initialization, mirroring what a real process group
    would report; the wrapper is always restored.
    """
    cls = cls if cls is not None else fl_env.comm.CommunicatorFL
    original_init = _Base.__init__

    def recording_init(self, *args, **kw):
        original_init(self, *args, **kw)
        self.world_size = world_size

    _Base.__init__ = recording_init
    try:
        if flagcx is not None:
            fl_env.comm.PyFlagcxCommunicator = lambda group=None, device=None: flagcx
        return cls(cpu_group=object(), **kwargs)
    finally:
        _Base.__init__ = original_init


# ---------------------------------------------------------------------------
# MetaxCommunicatorFL construction
# ---------------------------------------------------------------------------


def test_metax_bridge_identity_and_disabled_native_stacks(fl_env):
    """The MetaX bridge reuses the FlagCX-only CUDA identity: it is a
    CudaFlagcxCommunicatorFL whose native comm stacks stay disabled, and
    the collective methods are inherited unchanged from CommunicatorFL."""
    flagcx = fl_env.make_flagcx()
    comm = _make(
        fl_env,
        cls=fl_env.metax_fl.MetaxCommunicatorFL,
        world_size=2,
        flagcx=flagcx,
    )
    assert isinstance(comm, fl_env.cuda_fl.CudaFlagcxCommunicatorFL)
    assert isinstance(comm, fl_env.cuda_fl.CudaCommunicator)
    assert comm.pyflagcx_comm is flagcx
    assert comm.use_custom_allreduce is False
    assert comm.pynccl_comm is None
    assert comm.ca_comm is None
    # Collectives are the generic FL implementations, not overrides.
    assert (
        fl_env.metax_fl.MetaxCommunicatorFL.broadcast
        is fl_env.comm.CommunicatorFL.broadcast
    )
    assert (
        fl_env.metax_fl.MetaxCommunicatorFL.reduce_scatter
        is fl_env.comm.CommunicatorFL.reduce_scatter
    )
    # The capture-history flag is a class default, False per instance.
    assert fl_env.metax_fl.MetaxCommunicatorFL._flagcx_capture_seen is False
    assert (
        fl_env.metax_fl.MetaxCommunicatorFL.__new__(
            fl_env.metax_fl.MetaxCommunicatorFL
        )._flagcx_capture_seen
        is False
    )


def _metax_handoff(fl_env, monkeypatch):
    """A MetaxCommunicatorFL double over a recording native communicator.

    Mirrors the base suite's ``metax_handoff`` fixture without a vllm
    install: the CUDA metadata is mocked (no CUDA runtime is constructed),
    the base collectives are replaced with recording functions, and the
    platform capture probe is a recording mock.
    """
    events = []
    calls = []
    stream = SimpleNamespace(synchronize=lambda: events.append("sync"))
    native = SimpleNamespace(
        disabled=False, _current_stream=MagicMock(return_value=stream)
    )
    comm = fl_env.metax_fl.MetaxCommunicatorFL.__new__(
        fl_env.metax_fl.MetaxCommunicatorFL
    )
    # SDK migration layers can rewrite torch.device("cuda") to the host
    # device. These mocked tensors need CUDA metadata without constructing
    # a device.
    comm.device = SimpleNamespace(type="cuda", index=0)
    comm.world_size = 2
    comm.pyflagcx_comm = native
    value = MagicMock(spec=torch.Tensor)
    value.device = comm.device
    output = object()
    capture = MagicMock(return_value=False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(
        fl_env.metax_fl,
        "current_platform",
        SimpleNamespace(
            torch_device_fn=SimpleNamespace(is_current_stream_capturing=capture)
        ),
    )

    def all_reduce(self, input_):
        assert self is comm
        events.append("ar")
        calls.append(("ar", input_))
        return output

    def all_gather(self, input_, dim=-1):
        assert self is comm
        events.append(("ag", dim))
        calls.append(("ag", input_, dim))
        return output

    monkeypatch.setattr(fl_env.comm.CommunicatorFL, "all_reduce", all_reduce)
    monkeypatch.setattr(fl_env.comm.CommunicatorFL, "all_gather", all_gather)
    return SimpleNamespace(
        comm=comm,
        value=value,
        output=output,
        native=native,
        stream=stream,
        capture=capture,
        events=events,
        calls=calls,
    )


@pytest.mark.parametrize(
    "excluded",
    [
        "compiler",
        "cpu",
        "meta",
        "fake",
        "not_tensor",
        "world1",
        "disabled",
        "missing_native",
        "wrong_device",
    ],
)
def test_metax_uses_real_flagcx_exclusions(fl_env, monkeypatch, excluded):
    """Every _uses_real_flagcx exclusion short-circuits before the CUDA
    capture query is reached (compiling, CPU/meta tensors, FakeTensor,
    non-tensor input, world_size 1, disabled or missing native comm,
    tensor on another device)."""
    from torch._subclasses.fake_tensor import FakeTensor

    handoff = _metax_handoff(fl_env, monkeypatch)
    comm, native = handoff.comm, handoff.native
    comm._flagcx_capture_seen = True
    if excluded == "compiler":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    elif excluded in ("cpu", "meta"):
        handoff.value = torch.empty(2, device=excluded)
    elif excluded == "fake":
        # Test the FakeTensor type exclusion without initializing a GPU
        # context or letting a host SDK rewrite the mocked CUDA metadata.
        handoff.value = MagicMock(spec=FakeTensor)
        handoff.value.device = comm.device
        assert handoff.value.device.type == "cuda"
    elif excluded == "not_tensor":
        handoff.value = object()
    elif excluded == "world1":
        comm.world_size = 1
    elif excluded == "disabled":
        native.disabled = True
    elif excluded == "missing_native":
        comm.pyflagcx_comm = None
    elif excluded == "wrong_device":
        handoff.value.device = torch.device("cuda:1")
    handoff.capture.side_effect = lambda: pytest.fail(
        "excluded path queried CUDA capture"
    )

    assert comm.all_reduce(handoff.value) is handoff.output
    assert comm.all_gather(handoff.value, 0) is handoff.output
    assert handoff.events == ["ar", ("ag", 0)]
    handoff.capture.assert_not_called()
    native._current_stream.assert_not_called()


def test_metax_capture_history_marks_only_successful_capture(fl_env, monkeypatch):
    """A captured all_reduce records history; the history gates the AG
    fence, and fresh instances never share the marker."""
    handoff = _metax_handoff(fl_env, monkeypatch)
    comm = handoff.comm
    assert comm.all_reduce(handoff.value) is handoff.output
    assert not comm._flagcx_capture_seen
    assert comm.all_gather(handoff.value, 0) is handoff.output
    assert handoff.events == ["ar", ("ag", 0)]
    assert handoff.calls[0][1] is handoff.value
    assert handoff.calls[1][1] is handoff.value
    handoff.native._current_stream.assert_not_called()

    handoff.capture.return_value = True
    assert comm.all_reduce(handoff.value) is handoff.output
    assert comm._flagcx_capture_seen
    # A still-capturing AG must not fence (the fence completes *earlier*
    # captured work before a *non-captured* collective).
    assert comm.all_gather(handoff.value) is handoff.output
    handoff.native._current_stream.assert_not_called()

    other = fl_env.metax_fl.MetaxCommunicatorFL.__new__(
        fl_env.metax_fl.MetaxCommunicatorFL
    )
    assert not other._flagcx_capture_seen


def test_metax_handoff_syncs_stream_before_noncaptured_ag(fl_env, monkeypatch):
    """After a captured all_reduce, every non-captured all_gather first
    synchronizes the communicator's actual FlagCX stream, then delegates."""
    handoff = _metax_handoff(fl_env, monkeypatch)
    comm = handoff.comm
    handoff.capture.return_value = True
    comm.all_reduce(handoff.value)
    handoff.capture.return_value = False
    handoff.events.clear()

    # History remains conservative across calls without another Python AR.
    # Native graph replay itself never enters this Python communicator
    # method.
    for dim in (-1, 0):
        assert comm.all_gather(handoff.value, dim) is handoff.output
    assert handoff.events == ["sync", ("ag", -1), "sync", ("ag", 0)]
    assert handoff.native._current_stream.call_count == 2
    assert comm._flagcx_capture_seen


def test_metax_failed_captured_ar_does_not_record_history(fl_env, monkeypatch):
    """An all_reduce that raises inside the native AR never marks capture
    history, and the AG fence stays disarmed."""
    handoff = _metax_handoff(fl_env, monkeypatch)
    comm = handoff.comm
    handoff.capture.return_value = True

    def fail_ar(self, value):
        raise RuntimeError("native AR failed")

    monkeypatch.setattr(fl_env.comm.CommunicatorFL, "all_reduce", fail_ar)
    with pytest.raises(RuntimeError, match="native AR failed"):
        comm.all_reduce(handoff.value)
    assert not comm._flagcx_capture_seen
    handoff.native._current_stream.assert_not_called()


@pytest.mark.parametrize("failure", ["capture_query", "sync", "ag"])
def test_metax_handoff_errors_propagate_without_false_success(
    fl_env, monkeypatch, failure
):
    """Capture-query, stream-sync and base-AG failures all propagate; a
    failing AG still happens after the (attempted) sync."""
    handoff = _metax_handoff(fl_env, monkeypatch)
    comm = handoff.comm
    comm._flagcx_capture_seen = True

    def fail():
        raise RuntimeError(failure)

    if failure == "capture_query":
        handoff.capture.side_effect = fail
    elif failure == "sync":
        handoff.stream.synchronize = fail
    else:

        def fail_ag(self, value, dim=-1):
            handoff.events.append("ag_failed")
            raise RuntimeError(failure)

        monkeypatch.setattr(fl_env.comm.CommunicatorFL, "all_gather", fail_ag)
    with pytest.raises(RuntimeError, match=failure):
        comm.all_gather(handoff.value)
    assert handoff.events == (["sync", "ag_failed"] if failure == "ag" else [])
    assert comm._flagcx_capture_seen


def test_metax_all_gatherv_groups_submissions_without_fence(fl_env, monkeypatch):
    """A list-valued all_gatherv groups its native submissions under
    group_start/group_end and never queries CUDA capture or the stream."""
    handoff = _metax_handoff(fl_env, monkeypatch)
    comm = handoff.comm
    native = handoff.native
    comm._flagcx_capture_seen = True
    native.group_start = lambda: handoff.events.append("group_start")
    native.group_end = lambda: handoff.events.append("group_end")

    def gather(output, value):
        handoff.events.append("native_ag")
        output.copy_(torch.cat((value, value)))

    native.all_gather = gather
    handoff.capture.side_effect = lambda: pytest.fail("grouped AG queried capture")
    values = [torch.tensor([[1.0], [2.0]]), torch.tensor([[3.0], [4.0]])]
    outputs = comm.all_gatherv(values)
    assert handoff.events == ["group_start", "native_ag", "native_ag", "group_end"]
    for output, value in zip(outputs, values):
        torch.testing.assert_close(output, torch.cat((value, value)))
    handoff.capture.assert_not_called()
    native._current_stream.assert_not_called()


# ---------------------------------------------------------------------------
# MetaxCommunicatorFL.destroy() teardown ordering
# ---------------------------------------------------------------------------


def _metax_teardown(fl_env, monkeypatch):
    """A communicator whose graph dependencies and native close order are
    recorded, plus stubbed vllm.compilation graph-wrapper classes.

    The destroy() body imports the wrapper classes from
    ``vllm.compilation.cuda_graph`` / ``...breakable_cudagraph`` at call
    time; sys.modules stubs satisfy those function-level imports without a
    vllm install.
    """
    state = SimpleNamespace(inflight=True, graphs={"native", "breakable"}, closed=[])
    handle = object()
    native = SimpleNamespace(comm=handle, available=True, disabled=False)
    comm = fl_env.metax_fl.MetaxCommunicatorFL.__new__(
        fl_env.metax_fl.MetaxCommunicatorFL
    )
    comm.device = torch.device("cuda:0")
    comm.pyflagcx_comm = native
    comm._flagcx_capture_seen = True
    comm.all2all_manager = None

    def synchronize(device):
        assert device == comm.device
        state.inflight = False

    def clear(name):
        assert not state.inflight, "graphs were freed before GPU work completed"
        state.graphs.remove(name)

    def close(pointer):
        assert not state.graphs, "native close still depends on retained graphs"
        assert native.comm is None and native.disabled and not native.available
        state.closed.append(pointer)

    native.flagcx = SimpleNamespace(flagcxCommDestroy=close)

    class CUDAGraphWrapper:
        @staticmethod
        def clear_all_graphs():
            clear("native")

    class BreakableCUDAGraphWrapper:
        @staticmethod
        def clear_all_graphs():
            clear("breakable")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setitem(sys.modules, "vllm.compilation", ModuleType("vllm.compilation"))
    graph_mod = ModuleType("vllm.compilation.cuda_graph")
    graph_mod.CUDAGraphWrapper = CUDAGraphWrapper
    monkeypatch.setitem(sys.modules, "vllm.compilation.cuda_graph", graph_mod)
    breakable_mod = ModuleType("vllm.compilation.breakable_cudagraph")
    breakable_mod.BreakableCUDAGraphWrapper = BreakableCUDAGraphWrapper
    monkeypatch.setitem(
        sys.modules, "vllm.compilation.breakable_cudagraph", breakable_mod
    )
    return SimpleNamespace(
        comm=comm,
        native=native,
        handle=handle,
        state=state,
        graph_wrapper=CUDAGraphWrapper,
        breakable_wrapper=BreakableCUDAGraphWrapper,
    )


def test_metax_teardown_releases_graph_dependencies_before_close(fl_env, monkeypatch):
    """destroy() drains GPU work, releases both graph-wrapper caches, then
    closes the native communicator, and finally detaches it."""
    handoff = _metax_teardown(fl_env, monkeypatch)
    handoff.comm.destroy()
    assert not handoff.state.inflight and not handoff.state.graphs
    assert handoff.state.closed == [handoff.handle]
    assert handoff.comm.pyflagcx_comm is None


@pytest.mark.parametrize("absent", ["capture", "communicator", "handle"])
def test_metax_teardown_keeps_uncaptured_paths_unchanged(fl_env, monkeypatch, absent):
    """Without capture history / a communicator / a native handle, destroy()
    is a plain detach that touches none of the graph machinery."""
    handoff = _metax_teardown(fl_env, monkeypatch)
    if absent == "capture":
        handoff.comm._flagcx_capture_seen = False
    elif absent == "communicator":
        handoff.comm.pyflagcx_comm = None
    else:
        handoff.native.comm = None
    handoff.comm.destroy()
    assert handoff.state.inflight and handoff.state.graphs == {"native", "breakable"}
    assert not handoff.state.closed
    assert handoff.comm.pyflagcx_comm is None


def test_metax_teardown_cannot_destroy_native_handle_twice(fl_env, monkeypatch):
    """A second destroy() is memoized: the native handle closes once."""
    handoff = _metax_teardown(fl_env, monkeypatch)
    handoff.comm.destroy()
    handoff.comm.destroy()
    assert handoff.state.closed == [handoff.handle]


@pytest.mark.parametrize("stage", ["sync", "native_graph", "breakable_graph", "close"])
def test_metax_teardown_propagates_failure_without_reusing_handle(
    fl_env, monkeypatch, stage
):
    """Failures at any teardown stage propagate while the handle stays
    consistent: pre-close failures leave the native comm fully usable; the
    close failure has already nulled the handle, and a retry then finishes
    the detach."""
    handoff = _metax_teardown(fl_env, monkeypatch)
    native = handoff.native

    def fail(*args):
        raise RuntimeError(stage)

    if stage == "sync":
        monkeypatch.setattr(torch.cuda, "synchronize", fail)
    elif stage == "native_graph":
        monkeypatch.setattr(
            handoff.graph_wrapper, "clear_all_graphs", fail, raising=False
        )
    elif stage == "breakable_graph":
        monkeypatch.setattr(
            handoff.breakable_wrapper, "clear_all_graphs", fail, raising=False
        )
    else:
        native.flagcx.flagcxCommDestroy = fail
    with pytest.raises(RuntimeError, match=stage):
        handoff.comm.destroy()
    assert handoff.comm.pyflagcx_comm is native
    if stage == "close":
        assert native.comm is None and native.disabled and not native.available
        handoff.comm.destroy()
        assert handoff.comm.pyflagcx_comm is None
    else:
        assert (
            native.comm is handoff.handle and native.available and not native.disabled
        )


# ---------------------------------------------------------------------------
# CommunicatorFL post-destroy guard arms
# ---------------------------------------------------------------------------


def test_all_gatherv_disabled_flagcx_asserts(fl_env):
    """all_gatherv refuses a disabled FlagCX communicator (unlike
    all_gather/broadcast, which degrade to the base implementation)."""
    flagcx = fl_env.make_flagcx(disabled=True)
    comm = _make(fl_env, world_size=2, flagcx=flagcx)
    with pytest.raises(AssertionError):
        comm.all_gatherv(torch.zeros(2))


def test_all_gatherv_after_destroy_asserts(fl_env):
    """After destroy() detached the FlagCX communicator, all_gatherv's
    not-None guard fires instead of touching a dead handle."""
    flagcx = fl_env.make_flagcx()
    comm = _make(fl_env, world_size=2, flagcx=flagcx)
    comm.destroy()
    assert comm.pyflagcx_comm is None
    with pytest.raises(AssertionError):
        comm.all_gatherv(torch.zeros(2))


def test_all_gather_after_destroy_uses_base(fl_env):
    """A destroyed communicator's all_gather falls back to the base
    implementation with the negative dim normalized."""
    flagcx = fl_env.make_flagcx()
    comm = _make(fl_env, world_size=2, flagcx=flagcx)
    comm.destroy()
    tensor = torch.ones(2, 2)
    assert comm.all_gather(tensor, dim=-1) == ("base_all_gather", tensor, 1)


def test_broadcast_after_destroy_uses_base(fl_env):
    """A destroyed communicator's broadcast falls back to the base."""
    flagcx = fl_env.make_flagcx()
    comm = _make(fl_env, world_size=2, flagcx=flagcx)
    comm.destroy()
    tensor = torch.ones(2)
    assert comm.broadcast(tensor, src=0) == ("base_broadcast", tensor, 0)


def test_send_after_destroy_uses_torch_distributed(fl_env, monkeypatch):
    """With the FlagCX communicator detached, send hands the tensor to
    torch.distributed with the global rank mapped through self.ranks."""
    flagcx = fl_env.make_flagcx()
    comm = _make(fl_env, world_size=2, flagcx=flagcx)
    comm.destroy()
    comm.ranks = [10, 20]
    torch_calls = []
    monkeypatch.setattr(
        torch.distributed, "send", lambda t, r, g: torch_calls.append(("send", r))
    )
    comm.send(torch.zeros(1), dst=0)
    assert torch_calls == [("send", 10)]
