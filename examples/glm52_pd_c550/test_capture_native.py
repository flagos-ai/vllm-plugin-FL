# SPDX-License-Identifier: Apache-2.0
"""Exercise the Mooncake transport without devices, servers or a live network."""

import asyncio
import io
import json
import os
import shlex
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import capture_coverage as core
import capture_native as native
import launch
from native_launch import native_args
from test_capture_coverage import HOSTS, Response, metrics

P = "http://192.0.2.1:9841"
D = "http://192.0.2.3:9842"
BOOT = "http://192.0.2.1:28998"


class Stream(Response):
    def __init__(self, lines, gate):
        super().__init__(lines=lines)
        self.gate = gate

    def raise_for_status(self):
        assert self.status == 200

    async def __aiter__(self):
        for i, line in enumerate(self.lines):
            if self.gate and i == 2:
                await asyncio.wait_for(self.gate.wait(), timeout=3)
            yield line


def sse(**fields):
    return b"data: " + json.dumps(fields).encode() + b"\n"


class NativePair:
    def __init__(self, fault):
        self.fault = fault
        self.sent = {}
        self.decoded = set()
        self.commands = []
        self.gate = asyncio.Event()

    def get(self, url, **kwargs):
        assert kwargs["allow_redirects"] is False
        if url == BOOT + "/query":
            count = 15 if self.fault == "tp" else 16
            channels = {
                str(i): {"0": f"tcp://192.0.2.1:{8000 + i}"} for i in range(count)
            }
            entry = {"engine_id": "glm52-prefill", "worker_addr": channels}
            if self.fault == "bad-engine":
                entry["engine_id"] = "decoy"
            return Response(text=json.dumps({"0": entry}))
        assert url in {srv + path for srv in (P, D) for path in ("/metrics", "/health")}
        if url.endswith("/health"):
            return Response()
        side = "p" if url.startswith(P) else "d"
        count = len(self.sent) if side == "p" else len(self.decoded)
        if self.fault == "stale" and count == 0:
            count = 2
        text = metrics(side, count, "mid" if self.fault == "mid" else "short")
        if count == 0 and side == "d":
            text = text.replace("-2032.0", "0.0")
        if self.fault == "local" and side == "d" and count == 130:
            text = text.replace(
                'source="local_compute"} 0', 'source="local_compute"} 1'
            )
        return Response(text=text)

    def post(self, url, **kwargs):
        assert kwargs["allow_redirects"] is False
        if url.endswith("_profile"):
            assert url in {
                srv + path
                for srv in (P, D)
                for path in ("/start_profile", "/stop_profile")
            }
            self.commands.append((url, len(self.decoded)))
            if url == D + "/start_profile" and self.fault == "start":
                raise TimeoutError()
            if url == P + "/stop_profile" and self.fault == "stop":
                return Response(503)
            return Response()
        data = kwargs["json"]
        kv = data["kv_transfer_params"]
        request = kwargs["headers"]["X-Request-Id"]
        assert kv["transfer_id"] == "xfer-" + request
        assert (
            data["model"] == "glm52"
            and data["temperature"] == 0
            and data["ignore_eos"] is True
        )
        assert len(data["prompt"]) == 4096 and data["add_special_tokens"] is False
        if url == P + native.ENDPOINT:
            assert not data["stream"] and "stream_options" not in data
            assert kwargs["headers"]["X-data-parallel-rank"] == "0"
            assert kv["do_remote_decode"] and not kv["do_remote_prefill"]
            assert request not in self.sent and data["max_tokens"] == 1
            self.sent[request] = data["prompt"]
            if len(self.sent) == 67 and self.fault == "redirect":
                return Response(307)
            reply = dict(
                id="p-" + request,
                choices=[dict(finish_reason="length")],
                usage=dict(prompt_tokens=4096, completion_tokens=1),
            )
            if self.fault == "bad-probe" and len(self.sent) == 1:
                reply["usage"]["prompt_tokens"] = 4095
            return Response(text=json.dumps(reply))

        assert url == D + native.ENDPOINT and request not in self.decoded
        assert (
            self.sent[request] == data["prompt"]
            and data["stream_options"]["include_usage"]
        )
        assert kv["do_remote_prefill"] and not kv["do_remote_decode"]
        assert (
            kv["remote_engine_id"] == "glm52-prefill"
            and kv["remote_bootstrap_addr"] == BOOT
        )
        self.decoded.add(request)
        i = len(self.decoded)
        n = 8 if i <= 2 else 1024
        assert data["max_tokens"] == n and data["stream"]
        if i == 34:
            self.gate.set()
        rid = "d-" + request
        lines = [
            sse(id=rid, choices=[{"text": ""}]),
            sse(id=rid, choices=[{"text": "example"}]),
            sse(id=rid, choices=[{"finish_reason": "length"}]),
            sse(
                id=rid, usage=dict(prompt_tokens=4096, completion_tokens=n), choices=[]
            ),
            b"data: [DONE]\n",
        ]
        if i == 67 and self.fault == "incomplete":
            lines.pop()
        return Stream(lines, self.gate if not self.fault and i > 2 else None)


class TestMooncake(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.log = Path(work.name)
        self.out = self.log / "coverage"
        self.out.mkdir()

    def run_pair(self, fault=None):
        self.session = NativePair(fault)
        with redirect_stdout(io.StringIO()):
            return asyncio.run(
                native.collect(self.session, HOSTS, self.out, asyncio.Event())
            )

    def test_full_window(self):
        result = self.run_pair()
        self.assertEqual(result, native.verify_native(self.out))
        self.assertEqual(result["summary"], core.verify_receipts(self.out))
        self.assertEqual(
            result["native"]["observed_peaks"]["warmup"], {"p": 19, "d": 32}
        )
        self.assertEqual(
            result["summary"]["capture"]["delta"]["d"]["external_kv_transfer"], 262144
        )
        self.assertEqual(len(self.session.sent), 130)
        self.assertEqual(set(self.session.sent), self.session.decoded)
        self.assertEqual(len({core.digest(v) for v in self.session.sent.values()}), 130)
        self.assertEqual(
            self.session.commands,
            [
                (P + "/start_profile", 66),
                (D + "/start_profile", 66),
                (P + "/stop_profile", 130),
                (D + "/stop_profile", 130),
            ],
        )
        path = self.out / "mooncake.jsonl"
        path.write_text(path.read_text().replace("xfer-", "wrong-", 1))
        with self.assertRaises(RuntimeError):
            native.verify_native(self.out)

    def test_no_duplicate_start(self):
        (self.log / "profile").mkdir()
        cmd = self.log / "p0.log"
        env = {k.upper() + "_IP": v for k, v in HOSTS.items()}
        with (
            patch.dict(os.environ, {**env, "ROLE": "p0", "PROFILE": "short"}),
            patch.object(launch, "LOG", self.log),
        ):
            cmd.write_text("vllm serve --port 9841 FlagCXConnector glm52-prefill")
            with self.assertRaises(RuntimeError):
                native.check_start(self.log)
            expected = shlex.join(native_args("p0", HOSTS))
            for marker in ("7500000000", "1 14 25", "MooncakeConnector"):
                cmd.write_text(expected.replace(marker, "unexpected"))
                with self.assertRaises(RuntimeError):
                    native.check_start(self.log)
            cmd.write_text(expected + "\n")
            self.assertEqual(native.check_start(self.log), HOSTS)
            with self.assertRaises(FileExistsError):
                asyncio.run(native.run())
            os.environ["PROFILE"] = "mid"
            with self.assertRaises(RuntimeError):
                native.check_start(self.log)

    def failed(self, fault, limit, managed=False):
        with self.assertRaises(RuntimeError):
            self.run_pair(fault)
        self.assertLessEqual(len(self.session.sent), limit)
        self.assertLessEqual(len(self.session.decoded), len(self.session.sent))
        self.assertFalse((self.out / "summary.json").exists())
        if managed:
            self.assertEqual(
                [url for url, _ in self.session.commands],
                [
                    P + "/start_profile",
                    D + "/start_profile",
                    P + "/stop_profile",
                    D + "/stop_profile",
                ],
            )
        else:
            self.assertFalse(self.session.commands)

    def test_wrong_tp(self):
        self.failed("tp", 0)

    def test_wrong_id(self):
        self.failed("bad-engine", 0)

    def test_mid(self):
        self.failed("mid", 0)

    def test_not_idle(self):
        self.failed("stale", 0)

    def test_bad_probe(self):
        self.failed("bad-probe", 2)

    def test_start_ack_lost(self):
        self.failed("start", 66, True)

    def test_stop_rejected(self):
        self.failed("stop", 130, True)

    def test_redirect(self):
        self.failed("redirect", 85, True)

    def test_stream_failure(self):
        self.failed("incomplete", 130, True)

    def test_external_delta(self):
        self.failed("local", 130, True)


if __name__ == "__main__":
    unittest.main()
