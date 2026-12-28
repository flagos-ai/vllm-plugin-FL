#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DEBUG PROBE: derive Qwen4 download jobs from the enabled platform registry."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

from load_config import build_device_configs, load_platform_config, set_output

SWEEPS = 4


def probe_volumes(platform: str, volumes: list[str]) -> list[str]:
    # Preserve production mount options exactly. In particular, never remove
    # an explicit :ro to make a download possible: that flag is the only CI
    # evidence that the backing store may be shared and needs host inspection.
    if not any(
        (volume.split(":")[1] if len(volume.split(":")) > 1 else volume).rstrip("/")
        in {"/data", "/data/models", "/data/models/Qwen"}
        for volume in volumes
    ):
        raise RuntimeError(f"{platform}: no model mount for the heal probe")
    return volumes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweeps", type=int, default=SWEEPS)
    args = parser.parse_args()
    if args.sweeps < 1:
        parser.error("--sweeps must be positive")

    root = Path(__file__).resolve().parents[1] / "configs"
    registry = yaml.safe_load((root / "platforms.yml").read_text())
    entries = []
    targets = []
    for platform, registration in registry["platforms"].items():
        if not registration.get("enabled"):
            continue
        config = load_platform_config(platform)
        devices = build_device_configs(config) or {"": config}
        for device, effective in devices.items():
            targets.append((platform, device, effective))
    # Interleave platforms so the first wave samples every backend instead of
    # spending hours on NVIDIA before MUSA/T-Head produce mount evidence.
    for sweep in range(1, args.sweeps + 1):
        for platform, device, effective in targets:
            entries.append(
                {
                    "platform": platform,
                    "device": device,
                    "sweep": sweep,
                    "image": effective["ci_image"],
                    "runner": effective["runner_labels"],
                    "volumes": json.dumps(
                        probe_volumes(platform, effective.get("container_volumes", []))
                    ),
                    "options": effective.get("container_options", ""),
                }
            )
    set_output("matrix", json.dumps({"entry": entries}, separators=(",", ":")))
    print(f"Generated {len(entries)} Qwen4 heal jobs: {json.dumps(entries, indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
