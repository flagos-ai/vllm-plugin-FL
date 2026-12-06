# Copyright (c) 2026 BAAI. All rights reserved.
"""FlagCXConnectorWorker sender/decode error paths on CPU."""

from types import SimpleNamespace

import pytest

pytest.importorskip("msgspec")
pytest.importorskip("numpy")
pytest.importorskip("zmq")

from tests.unit_tests.coverage.distributed._flagcx_stubs import (  # noqa: E402
    FlagcxStubEnv,
)


@pytest.fixture
def fc(monkeypatch):
    """Load the connector module through the shared stub environment."""
    env = FlagcxStubEnv(monkeypatch).install()
    import vllm_fl.distributed.kv_transfer.flagcx_connector as module

    env.fc = module
    return module


class TestSenderWorker:
    def _make(self, fc, decode=None, send=None, pusher=None):
        w = SimpleNamespace(
            _decoder=SimpleNamespace(
                decode=decode if decode is not None else (lambda raw: "decoded")
            ),
            _send_kv_to_decode=send if send is not None else (lambda meta: None),
            zmq_ctx=object(),
        )
        monkey = pytest.MonkeyPatch()
        monkey.setattr(
            fc, "make_zmq_socket", lambda ctx, path, stype=None, **kw: pusher
        )
        self._monkey = monkey
        return w

    def teardown_method(self):
        m = getattr(self, "_monkey", None)
        if m is not None:
            m.undo()

    def test_success_path_sends_done(self, fc):
        pushes = []

        class _Pusher:
            def send_multipart(self, parts):
                pushes.append(tuple(parts))

            def close(self):
                pass

        w = self._make(fc, pusher=_Pusher())
        fc.FlagCXConnectorWorker._sender_worker(w, b"peer", b"raw", "/chan")
        assert pushes == [(b"peer", fc.TRANS_DONE)]

    def test_decode_failure_sends_error(self, fc):
        pushes = []

        class _Pusher:
            def send_multipart(self, parts):
                pushes.append(tuple(parts))

            def close(self):
                pass

        def boom(raw):
            raise ValueError("bad frame")

        w = self._make(fc, decode=boom, pusher=_Pusher())
        fc.FlagCXConnectorWorker._sender_worker(w, b"peer", b"raw", "/chan")
        assert pushes == [(b"peer", fc.TRANS_ERROR)]

    def test_send_failure_sends_error(self, fc):
        pushes = []

        class _Pusher:
            def send_multipart(self, parts):
                pushes.append(tuple(parts))

            def close(self):
                pass

        def boom(meta):
            raise RuntimeError("p2p write failed")

        w = self._make(fc, send=boom, pusher=_Pusher())
        fc.FlagCXConnectorWorker._sender_worker(w, b"peer", b"raw", "/chan")
        assert pushes == [(b"peer", fc.TRANS_ERROR)]

    def test_pusher_zmq_error_is_swallowed(self, fc, caplog):
        class _BoomPusher:
            def send_multipart(self, parts):
                raise fc.zmq.ZMQError(1, "shutting down")

            def close(self):
                pass

        w = self._make(fc, pusher=_BoomPusher())
        # must not raise; the ZMQError is logged and swallowed
        fc.FlagCXConnectorWorker._sender_worker(w, b"peer", b"raw", "/chan")
        assert any("server is shutting down" in r.message for r in caplog.records)

    def test_status_lands_in_decode_payload_order(self, fc):
        pushes = []

        class _Pusher:
            def send_multipart(self, parts):
                pushes.append(tuple(parts))

            def close(self):
                pass

        decoded = []

        def track(meta):
            decoded.append(meta)

        w = self._make(fc, send=track, pusher=_Pusher())
        fc.FlagCXConnectorWorker._sender_worker(w, b"id-2", b"payload", "/chan")
        assert decoded == ["decoded"]  # decode+send ran before the reply
        assert pushes == [(b"id-2", fc.TRANS_DONE)]
