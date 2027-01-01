# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""CPU-only regressions for the K7b launcher, scheduler controls and clients."""

import json
import runpy
import shlex
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "examples/deepseek_v4_pro_metax.py"
RUNTIME = ROOT / "vllm_fl/models/deepseek_v4_k7b"
CLIENTS = EXAMPLE.parent / "deepseek_v4_pro_k7b"


def load():
    with patch.object(sys, "path", [str(RUNTIME), *sys.path]):
        prepare = runpy.run_path(str(RUNTIME / "prepare.py"))
        from k7b_adapter import compose

        return prepare, compose


def launcher(profile, rank):
    import io
    from contextlib import redirect_stdout

    args = [
        str(EXAMPLE),
        "--mode",
        "k7b",
        "--dry-run",
        "--model",
        "/model",
        "--profile",
        profile,
        "--node-ip",
        f"pp{rank}",
        "--master-addr",
        "pp0",
        "--node-rank",
        str(rank),
    ]
    output = io.StringIO()
    with patch.object(sys, "argv", args), redirect_stdout(output):
        runpy.run_path(str(EXAMPLE), run_name="__main__")
    return shlex.split(output.getvalue())


class TestK7b(unittest.TestCase):
    def test_component_and_native_images_are_pinned(self):
        recipes = (CLIENTS / "Dockerfile").read_text().splitlines()
        names = [line.split("=", 1)[0] for line in recipes if line.startswith("ARG ")]
        self.assertEqual(
            names, ["ARG FLAGOS_IMAGE", "ARG COMPILER_IMAGE", "ARG METAX_IMAGE"]
        )
        for line in recipes:
            if line.startswith("ARG "):
                self.assertRegex(line, r"@sha256:[a-f0-9]{64}$")

    def test_build_script_defaults_to_public(self):
        import subprocess

        with TemporaryDirectory() as tmp:
            tools = Path(tmp)
            scripts = {
                "git": """#!/bin/bash
case "$*" in
    *--show-toplevel) echo "$TEST_ROOT" ;;
    *--verify*) echo deadbeef ;;
    show*) cat "$TEST_ROOT/${2#*:}" ;;
    archive*) echo "test-context" ;;
    *) exit 22 ;;
esac
""",
                "docker": """#!/bin/bash
case "$1" in
    image)
        ref="${!#}"
        case "$ref" in
            *@sha256:*|fl-k7b-base:*) echo "sha256:${ref##*:}" ;;
            bad) echo "sha256:unexpected" ;;
            *) exit 23 ;;
        esac ;;
    build) cat >/dev/null; echo "$*" ;;
    *) exit 24 ;;
esac
""",
            }
            for name, content in scripts.items():
                f = tools / name
                f.write_text(content)
                f.chmod(0o700)

            def invoke(*args, native=""):
                return subprocess.run(
                    ["bash", str(CLIENTS / "build.sh"), *args],
                    env={
                        "PATH": f"{tools}:/bin:/usr/bin",
                        "TEST_ROOT": str(ROOT),
                        "METAX_IMAGE": native,
                    },
                    capture_output=True,
                    text=True,
                    check=False,
                )

            for options in ((), ("--public",)):
                result = invoke(*options, native="bad")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("Dockerfile.public", result.stdout)
                self.assertNotIn("METAX_IMAGE", result.stdout)
            result = invoke("--native")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--network none", result.stdout)
            self.assertIn("METAX_IMAGE", result.stdout)
            self.assertNotEqual(invoke("--native", native="bad").returncode, 0)
            self.assertNotEqual(invoke("--other").returncode, 0)

    def test_checkpoint_only_downloads_explicit_missing_files(self):
        import hashlib

        module = runpy.run_path(str(CLIENTS / "checkpoint.py"))
        contents = b"mock weights"
        rows = [("sample.bin", len(contents), hashlib.sha256(contents).hexdigest())]
        with TemporaryDirectory() as tmp, patch("subprocess.run") as client:
            root = Path(tmp)
            path = root / "sample.bin"
            part = root / ".sample.bin.part"
            part.write_bytes(contents)
            module["run"](root, rows, True)
            module["run"](root, rows, False)
            self.assertEqual(path.read_bytes(), contents)
            self.assertFalse(part.exists())
            path.write_bytes(b"x" * len(contents))
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                module["run"](root, rows, True)
            client.assert_not_called()

    def test_checkpoint_rejects_changed_release_metadata(self):
        from io import BytesIO
        from unittest.mock import Mock

        module = runpy.run_path(str(CLIENTS / "checkpoint.py"))
        manifest = module["manifest"]
        fake = BytesIO(b'{"Data":{"Files":[]}}')
        with (
            patch.dict(manifest.__globals__, urlopen=Mock(return_value=fake)),
            self.assertRaisesRegex(ValueError, "release listing"),
        ):
            manifest()

    def test_public_runtime_uses_exact_public_inputs(self):
        sources = runpy.run_path(str(CLIENTS / "install_public.py"))
        pins = sources["pins"]()
        self.assertIn("vllm-0.28.0.tar.gz", pins)
        self.assertIn(
            "vllm_metax-0.28.0+g666b8f.d20260929.maca3.8.2.401.torch2.10.0"
            "-cp312-cp312-linux_x86_64.whl",
            pins,
        )
        public = (CLIENTS / "Dockerfile.public").read_text()
        self.assertNotIn("METAX_IMAGE", public)
        self.assertNotIn("cr.metax-tech.com", public)
        args = [
            line
            for line in public.splitlines()
            if line.startswith("ARG ") and "_IMAGE=" in line
        ]
        self.assertEqual(len(args), 1)
        for line in args:
            self.assertIn("/flagrelease-public/", line)
            self.assertIn(line, (CLIENTS / "Dockerfile").read_text())

    def test_optional_mirror_only_transports_pypi_files(self):
        import os

        public = runpy.run_path(str(CLIENTS / "install_public.py"))
        url = public["public_url"]
        source = "https://files.pythonhosted.org/packages/foo.whl"
        vendor = "https://repos.metax-tech.com/test.whl"
        with patch.dict(os.environ, K7B_PYPI="tuna"):
            self.assertEqual(
                url(source), "https://pypi.tuna.tsinghua.edu.cn/packages/foo.whl"
            )
            self.assertEqual(url(vendor), vendor)
        with patch.dict(os.environ, K7B_PYPI="pypi"):
            self.assertEqual(url(source), source)
        with (
            patch.dict(os.environ, K7B_PYPI="untrusted"),
            self.assertRaises(ValueError),
        ):
            url(source)

    def test_public_download_continues_at_verified_offset(self):
        from io import BytesIO
        from unittest.mock import Mock

        sources = runpy.run_path(str(CLIENTS / "install_public.py"))
        download = sources["download"]
        for resumed in (True, False):
            first = BytesIO(b"abc")
            first.status = 200
            first.headers = {"Content-Length": "6"}
            second = BytesIO(b"def" if resumed else b"abcdef")
            second.status = 206 if resumed else 200
            second.headers = {"Content-Range": "bytes 3-5/6"} if resumed else {}
            source = Mock(side_effect=(first, second))
            with (
                TemporaryDirectory() as tmp,
                patch.dict(download.__globals__, urlopen=source, time=Mock()),
            ):
                file = Path(tmp) / "test.whl"
                download("https://files.pythonhosted.org/test.whl", file)
                self.assertEqual(file.read_bytes(), b"abcdef")
                self.assertEqual(
                    source.call_args.args[0].get_header("Range"), "bytes=3-"
                )

    def test_tvm_build_is_bound_to_source_and_mode(self):
        from hashlib import sha256

        src = runpy.run_path(str(CLIENTS / "install_public.py"))
        stage = src["stage"]
        url = src["TVM_URL"]
        name = url.rsplit("/", 1)[1]
        self.assertEqual(src["pins"]()[name], (url, src["TVM_CURRENT"]))
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            wheel = work / name
            wheel.write_bytes(b"old")
            old = sha256(b"old").hexdigest()
            new = sha256(b"new").hexdigest()
            pins = {name: (url, new)}
            with patch.dict(
                stage.__globals__,
                pins=lambda: pins,
                TVM_CURRENT=new,
                TVM_PREVIOUS=old,
                urlopen=None,
            ):
                self.assertEqual(stage(work, offline=True), [wheel])
                with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                    stage(work)
                for other in (
                    ("https://files.pythonhosted.org/" + name, new),
                    (url, "0" * 64),
                ):
                    pins[name] = other
                    with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                        stage(work, offline=True)
                pins[name] = (url, new)
                wheel.write_bytes(b"new")
                self.assertEqual(stage(work), [wheel])
                wheel.write_bytes(b"unrecognized")
                with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                    stage(work, offline=True)

    def test_offline_release_check_is_fail_closed(self):
        from hashlib import sha256

        sources = runpy.run_path(str(CLIENTS / "install_public.py"))
        stage = sources["stage"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = root / "releases.txt"
            wheel = root / "test.whl"
            wheel.write_bytes(b"mock")
            digest = sha256(wheel.read_bytes()).hexdigest()
            line = f"https://files.pythonhosted.org/test.whl#sha256={digest}"
            lock.write_text(line)
            with patch.dict(stage.__globals__, RELEASES=lock, urlopen=None):
                self.assertEqual(stage(root, offline=True), [wheel])
                wheel.write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                    stage(root, offline=True)
                lock.write_text(line.replace("pythonhosted.org", "example.org"))
                with self.assertRaisesRegex(ValueError, "Invalid release"):
                    stage(root, offline=True)

    def test_opt_in_tree_uses_the_same_public_base(self):
        recipe = (CLIENTS / "Dockerfile.tree").read_text()
        public = (CLIENTS / "Dockerfile.public").read_text()
        (compiler,) = [
            line
            for line in public.splitlines()
            if line.startswith("ARG COMPILER_IMAGE=")
        ]
        self.assertIn(compiler, recipe)
        self.assertNotIn("compile_tree", public)
        self.assertIn("TRITON_OFFLINE_BUILD=1", recipe)
        self.assertIn("FROM ${PUBLIC_IMAGE}", recipe)
        self.assertIn("/opt/k7b-tree:$PYTHONPATH", recipe)
        self.assertIn("--prepare-only", recipe)

    def test_tree_inputs_and_job_limits(self):
        import os
        from hashlib import sha256

        with patch.object(sys, "path", [str(CLIENTS), *sys.path]):
            tree = runpy.run_path(str(CLIENTS / "compile_tree.py"))
        for key in ("TREE_SHA", "PLUGIN_SHA", "PYBIND_SHA"):
            self.assertRegex(tree[key], r"^[a-f0-9]{64}$")
        self.assertEqual(tree["TREE"], "3e4e3e1ff3851681bec214df9094cea8d08cf006")
        for jobs in ("0", "33"):
            with (
                patch.dict(os.environ, MAX_JOBS=jobs),
                self.assertRaisesRegex(ValueError, "parallelism"),
            ):
                tree["main"]()
        with TemporaryDirectory() as tmp:
            plugin = Path(tmp) / "example.so"
            plugin.write_bytes(b"placeholder")
            tree["verify"](plugin, sha256(b"placeholder").hexdigest())
            with self.assertRaisesRegex(ValueError, "compiler input"):
                tree["verify"](plugin, "0" * 64)

    def test_tree_build_refuses_overwrite(self):
        import os
        import subprocess

        result = subprocess.run(
            ["bash", str(CLIENTS / "build_tree.sh")],
            cwd=ROOT,
            env={
                **os.environ,
                "K7B_IMAGE": "mock:public",
                "K7B_TREE_IMAGE": "mock:public",
            },
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("separate output tag", result.stderr)

    def test_component_export_separates_native_compiler(self):
        from importlib import metadata

        exporter = runpy.run_path(str(CLIENTS / "export_runtime.py"))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            for modules in exporter["PACKAGES"].values():
                for module in modules:
                    (source / module).mkdir(parents=True)
                    (source / module / "__init__.py").touch()
            dist = SimpleNamespace(
                version="0",
                files=[],
                locate_file=lambda name: source / name,
                read_text=lambda name: "test" if name == "METADATA" else None,
            )
            paths = {}
            with patch.object(metadata, "distribution", return_value=dist):
                for group in ("compiler", "operators", "all"):
                    folder = root / group
                    exporter["export"](folder, group)
                    paths[group] = {p.name for p in folder.iterdir()}
            self.assertTrue({"flagtree", "triton"} <= paths["compiler"])
            self.assertEqual(paths["operators"] & paths["compiler"], set())
            self.assertEqual(paths["operators"] | paths["compiler"], paths["all"])

    def test_plan(self):
        for profile, ctx in (("short", 8192), ("mid", 17408), ("long", 66560)):
            for rank in range(4):
                with self.subTest(profile=profile, rank=rank):
                    argv = launcher(profile, rank)

                    def opt(n, argv=argv):
                        return argv[argv.index("--" + n) + 1]

                    self.assertEqual(opt("max-num-seqs"), "64")
                    self.assertEqual(opt("max-num-batched-tokens"), "1024")
                    self.assertEqual(opt("long-prefill-token-threshold"), "128")
                    self.assertEqual(opt("pipeline-parallel-size"), "4")
                    self.assertEqual(opt("tensor-parallel-size"), "8")
                    self.assertEqual(opt("max-model-len"), str(ctx))
                    self.assertEqual("--headless" in argv, rank != 0)
                    self.assertEqual("--kv-cache-memory-bytes" in argv, ctx == 66560)
                    self.assertNotIn("--hf-overrides", argv)
                    self.assertNotIn("--enforce-eager", argv)
                    self.assertNotIn("--trust-remote-code", argv)
                    graph = json.loads(opt("compilation-config"))
                    self.assertEqual(
                        graph["cudagraph_capture_sizes"],
                        [*range(1, 17), 24, 29, 32, 48, 64],
                    )
                    self.assertEqual(graph["cudagraph_mode"], "FULL_DECODE_ONLY")

    def test_controls(self):
        prep, _ = load()
        for profile in ("short", "mid", "long"):
            with TemporaryDirectory() as temp:
                controls = prep["controls"](Path(temp), profile)

                def number(k, controls=controls):
                    return int(Path(controls[f"DSV4_{k}_FILE"]).read_text())

                self.assertEqual(number("PP_PREFILL_LIMIT"), 256)
                self.assertEqual(number("PP_DECODE_BATCH"), 16)
                self.assertEqual(number("PP_DEPTH"), 4)
                self.assertEqual(number("METADATA_GRAPH"), 2)
                self.assertEqual(
                    "DSV4_64K_ADMISSION_FILE" in controls, profile == "long"
                )
                if profile == "long":
                    self.assertEqual(number("64K_ADMISSION"), 18)

    def test_native_source_guard(self):
        _, module = load()
        with self.assertRaises(ValueError):
            module.build_decode.build_overlay(b"unreviewed source")
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "original.py"
            source.write_bytes(b"x=1")
            destination = root / "composed.py"
            module._copy_source(source, destination)
            destination.write_bytes(b"x=2")
            self.assertEqual(source.read_bytes(), b"x=1")

    def test_hook_position(self):
        _, module = load()
        source = (
            "class GPUModelRunner:\n    @dec\n    def load_model(self):\n        pass\n"
        )
        modified = module._decorate_load_model(source)
        self.assertIn("    @_k7b_after_load\n    @dec", modified)
        compile(modified, "worker.py", "exec")

    def test_reconstruct_order_and_prompt_guard(self):
        with patch.object(sys, "path", [str(CLIENTS), *sys.path]):
            setup = runpy.run_path(str(CLIENTS / "prepare_inputs.py"))
        groups = json.loads(setup["order_bytes"]())
        for name, (count, _, _) in setup["TASKS"].items():
            g = groups[name]
            self.assertEqual((len(g["paired"]), len(g["sample"])), (8, 48))
            self.assertEqual(
                sorted(g["paired"] + g["sample"] + g["remaining"]), list(range(count))
            )
        verify = runpy.run_path(str(CLIENTS / "verify.py"))
        with (
            patch.dict(
                verify["build_prompt"].__globals__,
                {
                    "tokenizer": lambda _: SimpleNamespace(
                        encode=lambda *a, **kw: SimpleNamespace(ids=[0] * 4096)
                    )
                },
            ),
            self.assertRaisesRegex(ValueError, "regenerated"),
        ):
            verify["build_prompt"](Path("unused"))

    def test_component_sets_are_atomic(self):
        prep, _ = load()
        from importlib import metadata

        for name in ("PUBLIC", "ARCHIVE", "NATIVE"):
            versions = {**prep["VERSIONS"], **prep[name]}
            with (
                patch.object(metadata, "version", side_effect=versions.__getitem__),
                patch.dict(
                    prep["check_versions"].__globals__,
                    {"package": lambda n: Path(n).resolve()},
                ),
                patch.object(
                    metadata,
                    "distribution",
                    return_value=SimpleNamespace(locate_file=Path),
                ),
                patch("subprocess.run"),
            ):
                prep["check_versions"]()
        versions["flag-gems"] = "unexpected"
        with (
            patch.object(metadata, "version", side_effect=versions.__getitem__),
            self.assertRaisesRegex(RuntimeError, "component set"),
        ):
            prep["check_versions"]()

    def test_coverage_requires_complete_evidenced_ids(self):
        import csv

        review = runpy.run_path(str(CLIENTS / "coverage_review.py"))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.csv"
            stamp = "0" * 64
            review["new"](path, stamp)
            with self.assertRaisesRegex(ValueError, "Missing evidence"):
                review["check"](path, stamp)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                table = list(csv.reader(stream))
            self.assertEqual(len(table), 84)

            def store_table():
                with path.open("w", encoding="utf-8-sig", newline="") as out:
                    csv.writer(out).writerows(table)

            for idx, row in enumerate(table[1:]):
                row[2] = "hit" if idx < 66 else "mixed"
                row[3] = f"fixture event {idx}"
            store_table()
            self.assertFalse(review["check"](path, stamp)["meets_threshold"])
            table[67][2] = "hit"
            store_table()
            self.assertTrue(review["check"](path, stamp)["meets_threshold"])
            with self.assertRaisesRegex(ValueError, "incompatible"):
                review["check"](path, "1" * 64)
            table[-1][0] = table[-2][0]
            store_table()
            with self.assertRaisesRegex(ValueError, "exactly once"):
                review["check"](path, stamp)

    def test_group_contract(self):
        worker = runpy.run_path(str(RUNTIME / "worker.py"))
        groups = worker["GROUPS"]
        self.assertEqual(len(set(groups)), 24)
        for required in ("cpp_dispatch", "metadata", "mhc_mix", "serving_tuners"):
            self.assertIn(required, groups)

    def test_workers(self):
        verify = runpy.run_path(str(CLIENTS / "verify.py"))
        with TemporaryDirectory() as temp:
            folders = [Path(temp) / str(i) for i in range(4)]
            for root in folders:
                root.mkdir()
            for rank in range(32):
                record = {
                    "rank": rank,
                    "world_size": 32,
                    "groups": list(range(24)),
                    "source_sha256": {"a": "a", "b": "b", "c": "c", "d": "d"},
                    "pid": rank + 10,
                    "profile": "short",
                }
                file = folders[rank // 8] / f"rank-{rank}.json"
                file.write_text(json.dumps(record))
            verify["check"](folders)
            record["rank"] = 0
            file.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                verify["check"](folders)

    def test_eval_boundary(self):
        client = runpy.run_path(str(CLIENTS / "accuracy.py"))
        self.assertEqual(
            client["budget"]("gpqa_diamond_generative_cot", 127, 2729), 63831
        )
        with self.assertRaises(ValueError):
            client["budget"]("math_500", 127, 2729)
        self.assertEqual(client["budget"]("math_500", 3, 2560), 64000)

    def test_round_audit(self):
        client = runpy.run_path(str(CLIENTS / "benchmark.py"))
        args = SimpleNamespace(
            host="127.0.0.1", port=8000, model="example", tokenizer="/model"
        )
        cmd = client["build_command"](args, 4096, "out", "file", 64)
        self.assertEqual(cmd[cmd.index("--num-prompts") + 1], "64")
        raw = dict.fromkeys(client["METRICS"], 1)
        raw.update(
            model_id=args.model,
            tokenizer_id=args.tokenizer,
            num_prompts=64,
            max_concurrency=64,
            completed=64,
            failed=0,
            total_output_tokens=65536,
            total_input_tokens=65536,
            output_lens=[1024] * 64,
            input_lens=[1024] * 64,
            errors=[""] * 64,
            ttfts=[0.001] * 64,
            itls=[[1.023]] * 64,
            duration=64,
            output_throughput=1024,
            total_token_throughput=2048,
        )
        with TemporaryDirectory() as temp:
            f = Path(temp) / "result.json"
            f.write_text(json.dumps(raw))
            self.assertEqual(client["read_round"](f, args, 1024, 64)["completed"], 64)
            raw["mean_tpot_ms"] = 1.25
            f.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):
                client["read_round"](f, args, 1024, 64)
