# Copyright (c) 2025 BAAI. All rights reserved.

"""
Shared vLLM server lifecycle helper for serving E2E tests.

Provides ``VllmServer`` — a context manager that starts a vLLM serve
process, waits for readiness, and tears it down on exit.

Usage in test fixtures::

    @pytest.fixture(scope="module")
    def vllm_server():
        with VllmServer(model=MODEL_PATH, tp_size=8) as srv:
            yield srv


    def test_completion(vllm_server):
        resp = requests.post(f"{vllm_server.base_url}/completions", ...)
"""

from __future__ import annotations

import contextlib
import os
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import requests

from tests.utils.device_utils import get_visible_device_env_var

# Bypass HTTP proxies for local server connections.
_NO_PROXY = {"http": None, "https": None}
_PLUGIN_SOURCE_LOG = "vLLM-FL source: "


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass
class VllmServer:
    """Manages a vLLM serving process lifecycle."""

    model: str
    tp_size: int = 1
    extra_args: list[str] = field(default_factory=list)
    host: str = "127.0.0.1"
    api_key: str = ""
    served_model_name: str = ""
    max_retries: int = 60
    poll_interval: int = 10
    # The test runner owns this directory and removes it only after the whole
    # pytest case passes, including endpoint assertions after server startup.
    log_dir: Path | None = None

    # Set after start
    port: int = 0
    base_url: str = ""
    _process: subprocess.Popen | None = None
    _log_file: tempfile._TemporaryFileWrapper | None = None

    def start(self) -> None:
        self.port = _get_free_port()
        self.base_url = f"http://{self.host}:{self.port}/v1"

        cmd = [
            "vllm",
            "serve",
            self.model,
            "--tensor-parallel-size",
            str(self.tp_size),
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]
        # display_cmd mirrors cmd but never receives the api-key value,
        # so the printed command cannot leak it (CodeQL: clear-text logging).
        display_cmd = list(cmd)
        if self.api_key:
            cmd.extend(["--api-key", self.api_key])
            display_cmd.extend(["--api-key", "***"])
        if self.served_model_name:
            cmd.extend(["--served-model-name", self.served_model_name])
            display_cmd.extend(["--served-model-name", self.served_model_name])
        cmd.extend(self.extra_args)
        display_cmd.extend(self.extra_args)

        model_short = os.path.basename(self.model)
        visible_env_var = get_visible_device_env_var()
        visible_devices = os.environ.get(visible_env_var, "(not set)")
        print(
            f"\n[Setup] Starting vLLM ({model_short}, TP={self.tp_size},"
            f" {visible_env_var}={visible_devices})"
        )
        print(f"[Setup] Command: {' '.join(display_cmd)}")

        self._log_file = tempfile.NamedTemporaryFile(  # noqa: SIM115
            prefix=f"vllm_{model_short}_",
            suffix=".log",
            delete=False,
            dir=self.log_dir,
        )
        env = None
        if os.environ.get("FL_TEST_PLATFORM") == "musa":
            env = os.environ.copy()
            bundled_checkout = Path("/opt/vllm-plugin-FL")
            paths = env.get("PYTHONPATH", "").split(os.pathsep)
            env["PYTHONPATH"] = os.pathsep.join(
                path
                for path in paths
                if path and Path(path).resolve() != bundled_checkout
            )
            cmd = [
                sys.executable,
                str(Path(__file__).with_name("checked_vllm.py")),
                *cmd[1:],
            ]
        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            env=env,
        )
        self._wait_ready()

    def stop(self) -> None:
        if self._process is None:
            return
        print("\n[Teardown] Shutting down vLLM service...")
        try:
            # Send SIGTERM to the main process; vLLM handles child cleanup.
            self._process.terminate()
            self._process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=10)
        except Exception:
            self._process.kill()
        finally:
            if self._log_file:
                self._log_file.close()
                if self.log_dir is not None or getattr(self, "_keep_log", False):
                    print(f"[Teardown] Log preserved: {self._log_file.name}")
                else:
                    os.unlink(self._log_file.name)
            self._process = None

    def __enter__(self) -> VllmServer:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def _wait_ready(self) -> None:
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        # Use /health for readiness check — it returns 200 once the engine
        # core IPC channel is established.  /v1/models may return 503 for
        # a long time in vLLM V1's multi-process architecture even after
        # the HTTP server is accepting connections.
        health_url = f"http://{self.host}:{self.port}/health"
        print(f"[Setup] Waiting for service to be ready (polling {health_url})...")
        for i in range(self.max_retries):
            if self._process.poll() is not None:
                self._fail_with_logs(
                    "vLLM process exited unexpectedly "
                    f"(code={self._process.returncode})"
                )

            try:
                resp = requests.get(
                    health_url, headers=headers, timeout=10, proxies=_NO_PROXY
                )
                if resp.status_code == 200:
                    if os.environ.get("FL_TEST_PLATFORM") == "musa":
                        self._log_plugin_source()
                    print(f"[Setup] vLLM service ready (port={self.port})")
                    return
                detail = ""
                with contextlib.suppress(Exception):
                    detail = f" body={resp.text[:200]}"
                # Only print every ~1 min (every 6 polls at poll_interval=10s)
                # plus the first and last attempt to avoid log spam.
                should_print = (
                    (i == 0) or ((i + 1) % 6 == 0) or (i == self.max_retries - 1)
                )
                if should_print:
                    print(
                        f"[Setup] Waiting ({i + 1}/{self.max_retries})"
                        f" status={resp.status_code}{detail}"
                    )
            except requests.exceptions.RequestException as exc:
                should_print = (
                    (i == 0) or ((i + 1) % 6 == 0) or (i == self.max_retries - 1)
                )
                if should_print:
                    print(
                        f"[Setup] Waiting ({i + 1}/{self.max_retries}) {type(exc).__name__}"
                    )

            time.sleep(self.poll_interval)

        self._fail_with_logs("vLLM service startup timed out")

    def _log_plugin_source(self) -> None:
        with open(self._log_file.name) as log:
            for line in log:
                if line.startswith(_PLUGIN_SOURCE_LOG):
                    print(line.rstrip())
                    return
        self._fail_with_logs("vLLM process did not report its plugin source")

    def _fail_with_logs(self, message: str) -> None:
        logs = ""
        log_path = ""
        if self._log_file:
            self._log_file.flush()
            log_path = self._log_file.name
            with open(log_path) as f:
                logs = f.read()
        # Keep log file for post-mortem inspection
        self._keep_log = True
        self.stop()
        tail = logs[-16000:] if len(logs) > 16000 else logs
        extra = f"\nFull log: {log_path}" if log_path else ""
        pytest.fail(
            f"{message}.{extra}\nLogs ({len(logs)} chars, showing tail):\n{tail}"
        )
