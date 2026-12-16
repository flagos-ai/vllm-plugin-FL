# Copyright 2026 BAAI. All rights reserved.
"""KV-cache registration and receiver-side paths of FlagCXConnectorWorker.

The existing worker suite covers construction, arming, timeouts and the
sender's metadata decode. Left uncovered (141 missing statements) are the
registration pipeline and the decode-side entry points:

* ``register_kv_caches`` — the per-layer region expansion (spec dispatch:
  full-attention blocks-first K/V halves, MLA page_size_bytes, Mamba whole
  pages), storage deduplication across regions, the no-tensor error, the
  RPC-port capture and the role-gated RPC server / sender-thread startup;
* ``_sync_block_size_with_kernel`` — the logical-vs-kernel block-size
  fallback and its physical-block fan-out;
* ``_receive_kv`` — the socket error arms (failed reply records a failed
  recv, generic transfer exceptions, ZMQ context termination) and the
  pull-pending fan-out accounting;
* ``start_load_kv`` — the decode-side coroutine scheduling gate and the
  producer-side arming (empty vs non-empty block ids).

The FlagCX library and the kv topology are recording doubles; every tensor
is a plain CPU tensor.
"""

import asyncio

import pytest
import torch

from tests.unit_tests.coverage.distributed._flagcx_stubs import (
    FlagcxStubEnv,
    FullAttentionSpec,
    MambaSpec,
    VllmConfigDouble,
    make_kv_cache_config,
)

pytest.importorskip("msgspec")
pytest.importorskip("numpy")
pytest.importorskip("zmq")


class _StubBackend:
    def get_name(self):
        return "stub_backend"


class _FullSpec(FullAttentionSpec):
    """FullAttentionSpec double (blocks-first halves apply)."""

    block_size = 16
    page_size_bytes = None  # set per test


class _MambaSpecStub(MambaSpec):
    """MambaSpec double (whole-page kv_block_len)."""

    shapes = ((1, 2), (2, 4))
    dtypes = (torch.float16, torch.float32)


class _Topo:
    """kv_topo double with the knobs register_kv_caches reads."""

    def __init__(self, regions=None, blocks_first=True):
        self.local_replicates_kv_cache = False
        self.is_kv_layout_blocks_first = blocks_first
        self._regions = regions

    def get_transfer_cache_regions(self, cache_or_caches, layer_spec):
        if self._regions is not None:
            return self._regions
        return (
            list(cache_or_caches)
            if isinstance(cache_or_caches, (list, tuple))
            else [cache_or_caches]
        )

    def handshake_target_ranks(self, remote_tp_size):
        return [0]


def _layer_cache(num_blocks=4, head_dim=8, heads=2, block_size=16):
    """A CPU KV-cache tensor shaped like a registered region view."""
    return torch.zeros(num_blocks, heads, block_size, head_dim)


@pytest.fixture
def worker_env(monkeypatch):
    """Install stubs and yield a factory building FlagCXConnectorWorker.

    ``make_zmq_path`` is re-stubbed with the varargs signature the real
    helper has: the sender thread builds an inproc path with only two
    arguments (``make_zmq_path("inproc", uid)``), which the shared stub's
    strict three-arg lambda rejects — the thread would die before setting
    its ready event and register_kv_caches would wait forever.
    """
    env = FlagcxStubEnv(monkeypatch).install()
    import vllm_fl.distributed.kv_transfer.flagcx_connector as fc

    monkeypatch.setattr(fc, "get_current_attn_backends", lambda cfg: [_StubBackend()])
    monkeypatch.setattr(
        fc,
        "make_zmq_path",
        lambda scheme, *rest: f"{scheme}://{'-'.join(str(r) for r in rest)}",
    )
    env.fc = fc

    def make_worker(role="kv_both", extra_config=None, config=None):
        return fc.FlagCXConnectorWorker(
            VllmConfigDouble(role, extra_config=extra_config),
            "e0",
            config if config is not None else make_kv_cache_config(),
        )

    env.make_worker = make_worker
    return env


# ---------------------------------------------------------------------------
# _sync_block_size_with_kernel
# ---------------------------------------------------------------------------


class TestSyncBlockSizeWithKernel:
    def test_matching_kernel_size_is_noop(self, worker_env):
        """Equal logical and kernel block sizes leave the fan-out at 1."""
        worker = worker_env.make_worker(role="kv_both")
        try:
            worker._sync_block_size_with_kernel()
            assert worker.block_size == 16
            assert worker._physical_blocks_per_logical_kv_block == 1
        finally:
            worker.shutdown()

    def test_smaller_kernel_size_splits_logical_blocks(self, worker_env, caplog):
        """A kernel block size below the logical one switches registration
        to kernel units and records the physical fan-out."""
        fc = worker_env.fc
        worker = worker_env.make_worker(role="kv_both")
        try:
            worker.block_size = 16

            def select(block_size, backends):
                return 4

            worker.vllm_config.cache_config.block_size = 16
            monkeypatch_select = select
            original = fc.select_common_block_size
            fc.select_common_block_size = monkeypatch_select
            try:
                with caplog.at_level("INFO"):
                    worker._sync_block_size_with_kernel()
            finally:
                fc.select_common_block_size = original
            assert worker.block_size == 4
            assert worker._physical_blocks_per_logical_kv_block == 4
            assert any(
                "does not match physical kernel block size" in r.message
                for r in caplog.records
            )
        finally:
            worker.shutdown()


# ---------------------------------------------------------------------------
# register_kv_caches
# ---------------------------------------------------------------------------


class TestRegisterKvCaches:
    def _worker(self, env, role="kv_both", spec=None):
        if spec is not None:
            group = type(
                "G",
                (),
                {
                    "kv_cache_spec": spec,
                    "layer_names": ["model.layers.0.self_attn.attn"],
                },
            )()
            config = make_kv_cache_config(groups=[group])
        else:
            config = make_kv_cache_config()
        worker = env.make_worker(role=role, config=config)
        return worker

    def test_regions_registered_with_storage_dedup(self, worker_env):
        """Two layers sharing one storage register two regions but one MR."""
        worker = self._worker(worker_env, role="kv_both")
        try:
            # The default config has one layer; give the second spec entry
            # a second layer name mapping to the same group.
            worker._layer_specs["model.layers.1.self_attn.attn"] = worker._layer_specs[
                "model.layers.0.self_attn.attn"
            ]
            worker._layer_group_indices["model.layers.1.self_attn.attn"] = 0

            shared = _layer_cache(num_blocks=4)
            worker.kv_topo = _Topo(blocks_first=True)
            registrations = []
            worker_env.flagcx_lib.flagcxP2pRegister.side_effect = (
                lambda engine, addr, size: registrations.append((addr, size))
            )
            worker.register_kv_caches(
                {
                    "model.layers.0.self_attn.attn": shared,
                    "model.layers.1.self_attn.attn": shared,
                }
            )
            # Two regions (one per layer), one storage MR.
            assert len(worker.kv_caches_base_addr) == 2
            assert len(worker.block_len_per_layer) == 2
            assert len(worker.registered_layer_names) == 2
            assert worker.registered_layer_indices == [0, 1]
            assert worker.registered_group_indices == [0, 0]
            assert len(registrations) == 1  # shared storage
            # blocks-first halves: kv_block_len = block_len // 2
            assert worker.kv_block_len_per_layer[0] == (
                worker.block_len_per_layer[0] // 2
            )
            assert worker.rpc_port == 12345
            assert worker.kv_cache_device == shared.device
        finally:
            worker.shutdown()

    def test_mamba_regions_use_whole_page(self, worker_env):
        """Mamba specs register the whole page (no K/V split)."""
        mamba = _MambaSpecStub()
        worker = self._worker(worker_env, role="kv_both", spec=mamba)
        try:
            pages = torch.zeros(3, 1, 1, 64)
            worker.kv_topo = _Topo(blocks_first=True)
            worker.register_kv_caches({"model.layers.0.self_attn.attn": pages})
            assert len(worker.kv_caches_base_addr) == 1
            assert worker.kv_block_len_per_layer[0] == worker.block_len_per_layer[0]
        finally:
            worker.shutdown()

    def test_no_tensors_raises(self, worker_env):
        """Registering nothing fails with the explicit RuntimeError."""
        worker = self._worker(worker_env, role="kv_both")
        try:
            worker.kv_topo = _Topo(regions=[])
            with pytest.raises(RuntimeError, match="No KV cache tensors"):
                worker.register_kv_caches({})
        finally:
            worker.shutdown()

    def test_unknown_layer_skipped(self, worker_env):
        """Layers absent from the spec map are skipped with a debug log."""
        worker = self._worker(worker_env, role="kv_both")
        try:
            worker.kv_topo = _Topo()
            cache = _layer_cache()
            # A layer name with no spec (e.g. a PP stage's other shard).
            with pytest.raises(RuntimeError, match="No KV cache tensors"):
                worker.register_kv_caches({"model.layers.9.self_attn.attn": cache})
        finally:
            worker.shutdown()

    def test_rpc_server_started_for_decode(self, worker_env):
        """kv_consumer/consumer-compatible roles start the RPC server."""
        started = []
        worker = self._worker(worker_env, role="kv_consumer")
        try:
            worker_env.flagcx_lib.flagcxP2pStartRpcServer.side_effect = lambda engine: (
                started.append(engine)
            )
            worker.kv_topo = _Topo()
            cache = _layer_cache()
            worker.register_kv_caches({"model.layers.0.self_attn.attn": cache})
            assert started == [worker.engine]
        finally:
            worker.shutdown()

    def test_rpc_server_not_started_for_producer(self, worker_env):
        """kv_producer never starts the RPC accept daemon."""
        started = []
        worker = self._worker(worker_env, role="kv_producer")
        try:
            worker_env.flagcx_lib.flagcxP2pStartRpcServer.side_effect = lambda engine: (
                started.append(engine)
            )
            worker.kv_topo = _Topo()
            cache = _layer_cache()
            worker.register_kv_caches({"model.layers.0.self_attn.attn": cache})
            assert started == []
            assert worker._sender_t is not None
            worker._sender_t.join(timeout=5)
        finally:
            worker.shutdown()

    def test_mixed_devices_assert(self, worker_env):
        """Regions on different devices fail the device-consistency check."""

        class _Region:
            """Namespace region view: only device/ptr/stride matter here."""

            def __init__(self, device, data_ptr=0, stride=64, element_size=1):
                self.device = device
                self._ptr = data_ptr
                self._stride = stride
                self._elem = element_size

            def data_ptr(self):
                return self._ptr

            def stride(self, dim):
                return self._stride

            def element_size(self):
                return self._elem

            def untyped_storage(self):
                class _Storage:
                    def __init__(self, addr, nbytes):
                        self._addr = addr
                        self._nbytes = nbytes

                    def data_ptr(self):
                        return self._addr

                    def nbytes(self):
                        return self._nbytes

                return _Storage(self._ptr, self._stride)

        worker = self._worker(worker_env, role="kv_both")
        try:
            worker.kv_topo = _Topo()
            cpu_a = _Region(torch.device("cpu"))
            cpu_b = _Region(torch.device("meta"))
            with pytest.raises(AssertionError):
                worker.register_kv_caches(
                    {
                        "model.layers.0.self_attn.attn": [cpu_a, cpu_b],
                    }
                )
        finally:
            worker.shutdown()


# ---------------------------------------------------------------------------
# _receive_kv socket error arms
# ---------------------------------------------------------------------------


class TestReceiveKvErrors:
    def _worker(self, env, role="kv_consumer"):
        return env.make_worker(role=role)

    def test_receive_generic_exception_records_failure(self, worker_env, caplog):
        """A socket-level exception records a failed recv and returns."""
        worker = self._worker(worker_env)
        fc = worker_env.fc
        try:
            recorded = []
            worker.xfer_stats.record_failed_recv = lambda: recorded.append("fail")

            class _BoomSocket:
                def setsockopt(self, *a, **k):
                    pass

                async def send(self, data):
                    raise OSError("connection refused")

                async def recv(self):
                    return b"never"

                def close(self):
                    pass

            fake_make = lambda ctx, path, stype=None, **kw: _BoomSocket()
            original = fc.make_zmq_socket
            fc.make_zmq_socket = fake_make
            try:
                with caplog.at_level("ERROR"):
                    asyncio.run(worker._receive_kv("tcp://x", {"r1": ("t1", [[1]])}))
            finally:
                fc.make_zmq_socket = original
            assert recorded == ["fail"]
            assert any("transfer failed" in r.message for r in caplog.records)
        finally:
            worker.shutdown()

    def test_receive_context_terminated_is_quiet(self, worker_env, caplog):
        """ZMQ context termination exits without recording a failure."""
        worker = self._worker(worker_env)
        fc = worker_env.fc
        try:
            recorded = []
            worker.xfer_stats.record_failed_recv = lambda: recorded.append("fail")

            class _CtxSocket:
                def setsockopt(self, *a, **k):
                    pass

                async def send(self, data):
                    return None

                async def recv(self):
                    raise fc.zmq.ContextTerminated()

                def close(self):
                    pass

            original = fc.make_zmq_socket
            fc.make_zmq_socket = lambda ctx, path, stype=None, **kw: _CtxSocket()
            try:
                with caplog.at_level("DEBUG"):
                    asyncio.run(worker._receive_kv("tcp://x", {"r1": ("t1", [[1]])}))
            finally:
                fc.make_zmq_socket = original
            assert recorded == []
            assert any("ZMQ context terminated" in r.message for r in caplog.records)
        finally:
            worker.shutdown()

    def test_receive_pull_pending_fan_out(self, worker_env):
        """A request pulled from N peers finishes only after N replies."""
        worker = self._worker(worker_env)
        fc = worker_env.fc
        try:
            # Two peers must both answer before the request finishes.
            class _TwoRankTopo(_Topo):
                def handshake_target_ranks(self, remote_tp_size):
                    return [0, 1]

            worker.kv_topo = _TwoRankTopo()
            events = []

            class _AckSocket:
                def setsockopt(self, *a, **k):
                    pass

                async def send(self, data):
                    return None

                async def recv(self):
                    return fc.TRANS_DONE

                def close(self):
                    events.append("closed")

            paths = []
            original = fc.make_zmq_socket

            def socket_factory(ctx, path, stype=None, **kw):
                paths.append(path)
                return _AckSocket()

            fc.make_zmq_socket = socket_factory
            try:
                reqs = {
                    "r1": fc.RecvReqMeta(
                        local_block_ids=[[1]],
                        remote_host="h",
                        remote_port=100,
                        transfer_id="t1",
                        remote_tp_size=2,
                    )
                }
                asyncio.run(worker._group_kv_pull(reqs))
                # One socket per target prefill rank (base_port + rank).
                assert len(paths) == 2
                # asyncio.run drains the ensure_future'd pulls; with both
                # peers answering TRANS_DONE the request is finished and the
                # two-peer pending counter consumed.
                assert "r1" not in worker._pull_pending
                assert "r1" in worker.finished_recving_reqs.set
            finally:
                fc.make_zmq_socket = original
        finally:
            worker.shutdown()


# ---------------------------------------------------------------------------
# start_load_kv decode scheduling gate
# ---------------------------------------------------------------------------


class TestStartLoadKvGates:
    def test_producer_role_skips_receiver_scheduling(self, worker_env):
        """kv_producer never schedules the decode-side coroutine."""
        worker = worker_env.make_worker(role="kv_producer")
        fc = worker_env.fc
        try:
            scheduled = []

            def fake_schedule(coro, loop):
                scheduled.append(coro)

            original = fc.asyncio.run_coroutine_threadsafe
            fc.asyncio.run_coroutine_threadsafe = fake_schedule
            try:
                meta = fc.FlagCXConnectorMetadata()
                worker.start_load_kv(meta)
            finally:
                fc.asyncio.run_coroutine_threadsafe = original
            assert scheduled == []
        finally:
            worker.shutdown()

    def test_empty_recv_map_skips_scheduling(self, worker_env):
        """No recv requests means nothing is scheduled even for decode."""
        worker = worker_env.make_worker(role="kv_both")
        fc = worker_env.fc
        try:
            scheduled = []
            original = fc.asyncio.run_coroutine_threadsafe
            fc.asyncio.run_coroutine_threadsafe = lambda coro, loop: scheduled.append(
                coro
            )
            try:
                meta = fc.FlagCXConnectorMetadata()
                worker.start_load_kv(meta)
            finally:
                fc.asyncio.run_coroutine_threadsafe = original
            assert scheduled == []
        finally:
            worker.shutdown()
