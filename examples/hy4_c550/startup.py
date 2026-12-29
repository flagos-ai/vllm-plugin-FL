# SPDX-License-Identifier: Apache-2.0
"""Check the local PP configuration before boot. No Docker daemon required."""

import contextlib
import fcntl
import http.client
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import time
from ipaddress import IPv4Address
from pathlib import Path

SERVE = Path(__file__).resolve().parents[1] / "hy4_c550_serve.sh"


def check_network(env):
    rank = env["NODE_RANK"]
    host = str(IPv4Address(env["NODE_IP"]))
    master = str(IPv4Address(env["MASTER_ADDR"]))
    if rank not in ("0", "1") or (rank == "0") != (host == master):
        raise ValueError("Only NODE_RANK=0 must use NODE_IP=MASTER_ADDR")
    port, master_port = int(env["PORT"]), int(env["MASTER_PORT"])
    if port == master_port or not all(0 < p <= 65535 for p in (port, master_port)):
        raise ValueError("Expected two distinct TCP ports in 1..65535")
    interface = env["SOCKET_IFNAME"]
    socket.if_nametoindex(interface)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        # Linux SIOCGIFADDR. The host network namespace is shared by the container.
        addr = fcntl.ioctl(sock, 0x8915, struct.pack("256s", interface.encode()))
        if socket.inet_ntoa(addr[20:24]) != host:
            raise ValueError(f"Expected {host} on {interface}")
    for dev in env["ROCE_HCA"].split(","):
        if (
            not re.fullmatch(r"[\w.-]+", dev)
            or not (Path("/sys/class/infiniband") / dev).is_dir()
        ):
            raise ValueError(f"Invalid RoCE device: {dev!r}")
    for p in (port, master_port):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("0.0.0.0", p))
    return rank, master, port


def healthy(master, port):
    conn = http.client.HTTPConnection(master, port, timeout=3)
    try:
        conn.request("GET", "/health")
        return conn.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def interrupt(sig, frame):
    raise SystemExit(128 + sig)


def check_startup(rank, master, port):
    timeout = int(os.environ.get("STARTUP_TIMEOUT", "1800"))
    if not 0 < timeout < 100000:
        raise ValueError("STARTUP_TIMEOUT must be in 1..99999 seconds")
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    process = subprocess.Popen(["bash", str(SERVE)], start_new_session=True)
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"PP{rank} stopped before readiness")
            if healthy(master, port) and process.poll() is None:
                print(f"PP{rank} HY4 ready (HTTP health)", flush=True)
                # Allow both stages to observe PP0 before stopping the API.
                time.sleep(10 if rank == "0" else 20)
                return
            time.sleep(2)
        raise TimeoutError(f"PP{rank} did not become ready in {timeout} seconds")
    finally:
        # Only signal the new session created by this invocation.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=30)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


if __name__ == "__main__":
    stage = check_network(os.environ)
    if sys.argv[1:] == ["--check"]:
        check_startup(*stage)
