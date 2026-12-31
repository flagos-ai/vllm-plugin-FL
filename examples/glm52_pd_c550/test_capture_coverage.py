# SPDX-License-Identifier: Apache-2.0
"""Exercise a complete short PD capture and failure paths without HTTP or a GPU."""

import asyncio
import io
import json
import random
import shlex
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import capture_coverage as capture
import launch
import readiness

HOSTS = dict(p0="192.0.2.1", p1="192.0.2.2", d0="192.0.2.3", d1="192.0.2.4")


def metrics(side, count, profile="short"):
    budget = launch.CONFIG[profile][side][0]
    total = count * 4096
    prefill = side == "p"
    values = {
        "prompt_tokens_total": total,
        "generation_tokens_total": count if prefill else 16 + (count - 2) * 1024,
        "num_requests_running": 0,
        "num_requests_waiting": 0,
        "num_preemptions_total": 0,
        "external_prefix_cache_hits_total": 0 if prefill else total,
    }
    tags = 'engine="0",model_name="glm52"'
    lines = [
        f'vllm:cache_config_info{{engine="0",block_size="64",enable_prefix_caching="False",gpu_memory_utilization="0.93",kv_cache_memory_bytes="{budget}"}} 1.0'
    ]
    for name, v in values.items():
        lines.append(f"vllm:{name}{{{tags}}} {float(v)}")
    for name in ("length", "error", "stop", "abort"):
        value = count if name == "length" else 0
        lines.append(
            f'vllm:request_success_total{{{tags},finished_reason="{name}"}} {value}'
        )
    for name in ("external_kv_transfer", "local_compute", "local_cache_hit"):
        value = (
            total
            if name == ("local_compute" if prefill else "external_kv_transfer")
            else 0
        )
        lines.append(
            f'vllm:prompt_tokens_by_source_total{{{tags},source="{name}"}} {value}'
        )
    return "\n".join(lines)


class Response:
    def __init__(self, status=200, text="", lines=()):
        self.status = status
        self.data = text
        self.lines = lines
        self.content = self

    async def __aenter__(self):
        await asyncio.sleep(0)
        return self

    async def __aexit__(self, *args):
        pass

    async def read(self):
        return self.data.encode()

    async def text(self):
        return self.data

    async def __aiter__(self):
        for line in self.lines:
            yield line


class Engines:
    """Simulate the router and two engines, including a distinct server ID."""

    def __init__(self, log, fault=None):
        self.log = log
        self.fault = fault
        self.requests = []
        self.commands = []
        self.active = set()

    def get(self, url, **kwargs):
        assert kwargs["allow_redirects"] is False
        if url.endswith("/health"):
            return Response()
        assert url.endswith("/metrics")
        side = "p" if ":9841/" in url else "d"
        count = 2 + len(self.requests)
        if self.fault == "not-fresh":
            count += 1
        text = metrics(side, count, "mid" if self.fault == "mid" else "short")
        if self.fault == "preempt" and count == 130 and side == "d":
            text = text.replace(
                'num_preemptions_total{engine="0",model_name="glm52"} 0.0',
                'num_preemptions_total{engine="0",model_name="glm52"} 1.0',
            )
        return Response(text=text)

    def post(self, url, **kwargs):
        assert kwargs["allow_redirects"] is False
        if url.endswith("_profile"):
            side = "p" if ":9841/" in url else "d"
            op = url.split("/")[-1]
            self.commands.append((op, side, len(self.requests)))
            start = op == "start_profile"
            if start:
                self.active.add(side)
            else:
                self.active.discard(side)
            if side == "p":
                for rank in range(8):
                    with (self.log / f"worker-{rank}.jsonl").open("a") as f:
                        print(
                            json.dumps(
                                dict(
                                    rank=rank,
                                    start=start,
                                    plugins="fl",
                                    capture=rank == 0,
                                )
                            ),
                            file=f,
                        )
            if self.fault == "interrupt" and start and side == "d":
                self.interrupted.set()
            if self.fault == "lost-start" and start and side == "d":
                raise TimeoutError
            if self.fault == op and side == "d":
                return Response(status=503)
            return Response()

        assert url == "http://192.0.2.1:9840/v1/completions"
        body = kwargs["json"]
        assert len(body["prompt"]) == 4096
        assert body["stream"] and body["stream_options"]["include_usage"]
        assert (
            body["temperature"] == 0
            and body["ignore_eos"]
            and body["max_tokens"] == 1024
        )
        assert body["model"] == "glm52" and body["add_special_tokens"] is False
        i = len(self.requests)
        assert self.active == ({"p", "d"} if i >= 64 else set())
        self.requests.append((kwargs["headers"]["X-Request-Id"], body["prompt"]))
        if self.fault == "redirect" and i == 0:
            return Response(status=307)
        rid = f"cmpl-{0 if i == 64 and self.fault == 'duplicate' else i}"
        usage = {"prompt_tokens": 4096, "completion_tokens": 1024}
        if self.fault == "usage" and i == 64:
            usage["completion_tokens"] = 1023
        lines = [
            b"data: "
            + json.dumps(
                {"id": rid, "choices": [{"finish_reason": "length"}]}
            ).encode(),
            b"data: " + json.dumps({"id": rid, "choices": [], "usage": usage}).encode(),
            b"data: [DONE]\n",
        ]
        if self.fault == "truncated" and i == 64:
            lines.pop()
        if self.fault == "stream" and i == 64:
            lines[0] = b'data: {"error":"synthetic"}'
        return Response(lines=lines)


class TestWindow(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.log = Path(work.name)
        (self.log / "profile").mkdir()
        self.out = self.log / "coverage"
        self.out.mkdir()
        self.start = patch.object(launch, "LOG", self.log)
        self.start.start()
        self.addCleanup(self.start.stop)

    def run_window(self, fault=None):
        self.session = Engines(self.log, fault)
        self.session.interrupted = asyncio.Event()
        with (
            patch.object(readiness, "verify") as verify,
            redirect_stdout(io.StringIO()),
        ):
            result = asyncio.run(
                capture.collect(self.session, HOSTS, self.out, self.session.interrupted)
            )
            self.assertEqual(
                [c.args for c in verify.call_args_list],
                [("p0", "short", 66), ("p0", "short", 130)],
            )
        return result

    def test_window(self):
        result = self.run_window()
        self.assertEqual(result, capture.review(self.out))
        self.assertEqual(result["requests_per_engine"], 130)
        self.assertEqual(
            result["capture"]["delta"]["d"]["external_kv_transfer"], 262144
        )
        self.assertEqual(
            result["capture"]["delta"]["d"]["generation_tokens_total"], 65536
        )
        self.assertEqual(result["capture"]["delta"]["p"]["generation_tokens_total"], 64)
        self.assertEqual(len(set(i for i, _ in self.session.requests)), 128)
        self.assertEqual(
            len(set(capture.digest(row) for _, row in self.session.requests)), 128
        )
        self.assertEqual(
            {(action, side, count) for action, side, count in self.session.commands},
            {
                (action, side, count)
                for action, count in [("start_profile", 64), ("stop_profile", 128)]
                for side in ("p", "d")
            },
        )
        self.assertEqual(len(self.session.commands), 4)
        self.assertEqual(
            capture.digest([row for _, row in self.session.requests[64:]]),
            "5da29846e4eb0fb316e41edf73c9a30a358dc50142e5075ee92a35a8ec7626a9",
        )
        log = self.out / "capture.jsonl"
        log.write_text(log.read_text().splitlines()[0] + "\n")
        with self.assertRaises(RuntimeError):
            capture.review(self.out)

    def test_modified_receipt(self):
        result = self.run_window()
        self.assertEqual(len(result["sha256"]), 11)
        self.assertEqual(capture.verify_receipts(self.out), result)
        path = self.out / "capture-d-after.metrics"
        with path.open("a") as f:
            print("\n# changed metric file", file=f)
        with self.assertRaises(RuntimeError):
            capture.verify_receipts(self.out)

    def test_failed_run_is_retained(self):
        self.out.rmdir()
        with patch.object(launch, "deployment", return_value=("p0", "short", HOSTS)):
            with self.assertRaises(FileNotFoundError):
                asyncio.run(capture.main_capture())
            self.assertEqual(
                json.loads((self.out / "failed.json").read_text())["error"],
                "FileNotFoundError",
            )
            with self.assertRaises(FileExistsError):
                asyncio.run(capture.main_capture())

    def test_seed_contract(self):
        rows = capture.inputs("capture")
        for i in [0, 22, 63]:
            rng = random.Random(20261221 + i)
            self.assertEqual(rows[i], [rng.randrange(1024, 30000) for _ in range(4096)])

    def test_wrong_profile_and_existing_output(self):
        for role, profile in (("p0", "mid"), ("d0", "short"), ("p0", "long")):
            with (
                patch.object(launch, "deployment", return_value=(role, profile, HOSTS)),
                self.assertRaises(RuntimeError),
            ):
                asyncio.run(capture.main_capture())
        with (
            patch.object(launch, "deployment", return_value=("p0", "short", HOSTS)),
            self.assertRaises(FileExistsError),
        ):
            asyncio.run(capture.main_capture())

    def test_actual_commands(self):
        (self.log / "p0.log").write_text(
            shlex.join(launch.worker_args("p0", "short", HOSTS)) + "\n"
        )
        router = self.log / "router.log"
        router.write_text(shlex.join(launch.router_args("mid", HOSTS)) + "\n")
        with self.assertRaises(RuntimeError):
            capture.check_start(self.log, HOSTS)
        router.write_text(shlex.join(launch.router_args("short", HOSTS)) + "\n")
        with patch.object(readiness, "verify") as verify:
            capture.check_start(self.log, HOSTS)
            verify.assert_called_once_with("p0", "short", 2)
        (self.log / "worker-0.jsonl").touch()
        with self.assertRaises(RuntimeError):
            capture.check_start(self.log, HOSTS)

    def test_counter_guard(self):
        b = capture.parse_metrics(metrics("d", 2), "d")
        a = capture.parse_metrics(metrics("d", 66), "d")
        for key in [
            "num_requests_waiting",
            "generation_tokens_total",
            "external_kv_transfer",
            "local_cache_hit",
            "finished_error",
            "num_preemptions_total",
        ]:
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                capture.delta("d", b, {**a, key: a[key] + 1})
        with self.assertRaises(RuntimeError):
            capture.delta("d", a, b)
        with self.assertRaises(RuntimeError):
            capture.parse_metrics(metrics("d", 2, "mid"), "d")
        with self.assertRaises(RuntimeError):
            capture.parse_metrics((metrics("p", 2) + "\n") * 2, "p")

    def assert_failure(self, fault, n, managed):
        with self.assertRaises(RuntimeError):
            self.run_window(fault)
        self.assertEqual(len(self.session.requests), n)
        self.assertFalse(self.session.active)
        self.assertFalse((self.out / "summary.json").exists())
        self.assertEqual(len(self.session.commands), 4 if managed else 0)
        if managed:
            for key in ("start_profile", "stop_profile"):
                self.assertEqual(
                    sorted(s for op, s, _ in self.session.commands if op == key),
                    ["d", "p"],
                )

    def test_stale_baseline(self):
        self.assert_failure("not-fresh", 0, False)

    def test_mid_engine(self):
        self.assert_failure("mid", 0, False)

    def test_redirect(self):
        self.assert_failure("redirect", 64, False)

    def test_partial_start(self):
        self.assert_failure("start_profile", 64, True)

    def test_interrupted_start(self):
        self.assert_failure("interrupt", 64, True)

    def test_lost_start(self):
        self.assert_failure("lost-start", 64, True)

    def test_stop_error(self):
        self.assert_failure("stop_profile", 128, True)

    def test_usage(self):
        self.assert_failure("usage", 128, True)

    def test_incomplete_stream(self):
        self.assert_failure("truncated", 128, True)

    def test_stream_error(self):
        self.assert_failure("stream", 128, True)

    def test_preemption(self):
        self.assert_failure("preempt", 128, True)

    def test_duplicate_response(self):
        self.assert_failure("duplicate", 128, True)


if __name__ == "__main__":
    unittest.main()
