# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the explicit C550 slot evidence path."""

import base64
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
APP = ROOT / "examples/qwen3_vl_embedding_metax"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


observer = load(ROOT / "vllm_fl/models/qwen3_vl_embedding_slots.py")
evaluate = load(APP / "evaluate.py")
slots = load(APP / "slot_evidence.py")


def save(path, obj):
    path.write_text(json.dumps(obj))


class TestEvidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.native = self.run / "native"
        self.source = self.run / "block_table.py"
        self.source.write_text("test source")
        self.reference = json.loads(json.dumps(evaluate.REFERENCE))
        fn = Obj(
            __module__="vllm.v1.worker.block_table",
            __qualname__="ComputeSlotMappingKernel.kernel",
        )
        self.launch = Mock(return_value=123)
        self.kernel = Obj(
            function=987654321,
            kernel=b"binary",
            src=Obj(fn=Obj(fn=fn)),
            metadata=Obj(target=0),
            _run=self.launch,
        )
        self.worker = observer.SlotObserver.__new__(observer.SlotObserver)
        self.worker.window = None
        self.worker.session = "test"
        self.worker.handles = {}
        self.worker.root = self.run / "slot-mapping"
        self.worker.root.mkdir()
        modules = {
            "vllm.v1.worker.block_table": Obj(
                ComputeSlotMappingKernel=Obj(kernel=Obj(fn=fn))
            ),
            "torch": Obj(profiler=Obj(record_function=self.annotation)),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(
                observer.inspect, "getsourcefile", return_value=str(self.source)
            ),
            patch.object(observer, "_wheel_digest", return_value="b" * 64),
        ):
            self.worker._bind(
                self.kernel, Obj(version="v1"), "a" * 64, lambda _: object()
            )
        self.args = (2, 1, 1, 0, self.kernel.function)
        self.assertEqual(self.kernel._run(*self.args), 123)
        self.launch.assert_called_once_with(*self.args)

    @contextmanager
    def annotation(self, label):
        self.events.extend(
            [
                dict(
                    name=label,
                    cat="user_annotation",
                    pid=os.getpid(),
                    tid=12,
                    ts=1,
                    dur=10,
                ),
                dict(
                    name="mcModuleLaunchKernel",
                    cat="cuda_runtime",
                    pid=os.getpid(),
                    tid=12,
                    ts=2,
                    dur=4,
                    args=dict(correlation=4),
                ),
                dict(
                    name="Kernel",
                    cat="kernel",
                    dur=1,
                    args=dict(device=0, grid=[2, 1, 1], correlation=4),
                ),
            ]
        )
        yield

    def capture_pair(self):
        for root, mode in ((self.native, "native"), (self.run, "archive")):
            native = mode == "native"
            if native:
                root.mkdir()
                save(
                    root / "runtime.json",
                    dict(
                        plugin="vllm_metax",
                        versions={"vllm-metax": "0.32.0+g0962c87.test"},
                    ),
                )
            else:
                save(
                    root / "runtime-archive.json",
                    dict(
                        plugin="/plugin/vllm_fl/__init__.py",
                        versions=dict(flagtree="v1"),
                    ),
                )
            profile = root / "results/profile"
            profile.mkdir(parents=True)
            traces = root / "traces"
            traces.mkdir()
            summary = []
            for n in evaluate.RATES:
                out = profile / str(n)
                out.mkdir()
                self.events = [
                    dict(cat="kernel", name=f"control-{n}", args=dict(correlation=8))
                ]

                def payloads(length, phase):
                    bodies = [
                        f"{length}.{i}".encode()
                        for i in range(8 if phase == "warmup" else 16)
                    ]
                    self.reference["workloads"][str(length)][phase] = hashlib.sha256(
                        b"\n".join(bodies) + b"\n"
                    ).hexdigest()
                    return bodies

                def replay(length, bodies, native=native):
                    if not native:
                        self.kernel._run(*self.args)
                    return [
                        dict(index=i, request=hashlib.sha256(body).hexdigest())
                        for i, body in enumerate(bodies)
                    ]

                def request(endpoint, body, native=native, traces=traces, n=n):
                    if endpoint == "start_profile":
                        if not native:
                            self.worker.begin()
                        return
                    self.assertEqual(endpoint, "stop_profile")
                    if not native:
                        self.worker.end()
                    trace = traces / f"{n}.pt.trace.json"
                    data = evaluate.encode(dict(traceEvents=self.events))
                    if native:
                        trace.write_bytes(data)
                    else:
                        trace.with_suffix(".json.gz").write_bytes(gzip.compress(data))

                with (
                    patch.dict(os.environ, E1_PRESET=mode),
                    patch.multiple(
                        evaluate,
                        TRACES=traces,
                        RESULTS=profile.parent,
                        payloads=payloads,
                        replay=replay,
                        request=request,
                    ),
                ):
                    row = evaluate.capture(n, out)
                save(out / "summary.json", row)
                summary.append(row)
            save(profile / "summary.json", summary)

    def verify(self, action="slots"):
        args = [
            "evaluate",
            action,
            "--run",
            str(self.run),
            "--native",
            str(self.native),
        ]
        with (
            patch.object(sys, "argv", args),
            patch.dict(sys.modules, slot_evidence=slots),
            patch.object(evaluate, "REFERENCE", self.reference),
            redirect_stdout(io.StringIO()) as stream,
        ):
            self.assertEqual(evaluate.main(), 0)
        return json.loads(stream.getvalue())

    def test_pair_and_manual_review(self):
        self.capture_pair()
        result = self.verify()
        self.assertTrue(result["verified_slot_bindings"])
        self.assertNotIn("coverage", result)
        self.assertEqual([w["launches"] for w in result["windows"]], [1, 1, 1])
        self.assertNotIn(
            str(self.kernel.function), (self.worker.root / "1024.json").read_text()
        )
        path = self.run / "results/profile/review.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "function", "decision", "evidence"])
            for key, fn in self.reference["operators"].items():
                writer.writerow([key, fn, "hit", "fixture"])
        with self.assertRaisesRegex(ValueError, "Slot hit"):
            evaluate.review(path)
        self.assertTrue(self.verify("review")["verified_native_pair"])

    def test_foreign_handle(self):
        self.worker.window = {}
        with self.assertRaisesRegex(ValueError, "function handle"):
            self.kernel._run(*self.args[:-1], 12)
        self.launch.assert_called_once()

    def test_missing_duplicate_or_wrong_device(self):
        self.capture_pair()
        window = slots._read(self.worker.root / "16384.json")
        base, mark, runtime, gpu = self.events
        for events in (
            [base],
            [mark, runtime],
            [mark, runtime, gpu, gpu],
            [mark, mark, runtime, gpu],
            [mark, dict(runtime, tid=0), gpu],
            [mark, dict(runtime, ts=12), gpu],
            [mark, runtime, dict(gpu, args=dict(gpu["args"], device=1))],
            [mark, runtime, dict(gpu, args=dict(gpu["args"], grid=[8, 1, 1]))],
        ):
            with self.assertRaises(ValueError):
                slots._links(events, window)

    def test_swapped_window(self):
        self.capture_pair()
        (self.worker.root / "1024.json").write_bytes(
            (self.worker.root / "4096.json").read_bytes()
        )
        with self.assertRaisesRegex(ValueError, "Modified slot"):
            self.verify()

    def test_tampered_native(self):
        self.capture_pair()
        (self.native / "results/profile/1024/requests.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "receipts changed"):
            self.verify()

    def test_missing_window(self):
        self.capture_pair()
        path = self.run / "results/profile/summary.json"
        save(path, slots._read(path)[:2])
        with self.assertRaisesRegex(ValueError, "Missing trace window"):
            self.verify()

    def test_active_loader(self):
        checksum = hashlib.sha256(self.source.read_bytes())
        value = base64.urlsafe_b64encode(checksum.digest()).decode().rstrip("=")
        dist = Obj(
            files=[Obj(name=self.source.name, hash=Obj(mode="sha256", value=value))],
            locate_file=lambda _: self.source,
        )
        with patch.object(observer.inspect, "getfile", return_value=str(self.source)):
            self.assertEqual(observer._wheel_digest(dist, object), checksum.hexdigest())
            self.source.write_text("replaced")
            with self.assertRaisesRegex(ValueError, "RECORD"):
                observer._wheel_digest(dist, object)


if __name__ == "__main__":
    unittest.main()
