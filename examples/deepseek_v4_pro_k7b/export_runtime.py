# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Stage selected dependencies from a compatible Python environment for local use."""

import argparse
import base64
import csv
import hashlib
import shutil
from importlib import metadata, util
from pathlib import Path

PACKAGES = {
    "flag-gems": ("flag_gems",),
    "flaggems-vllm": ("flaggems_vllm",),
    "flagtree": ("flagtree", "triton"),
    "sqlalchemy": ("sqlalchemy",),
    "greenlet": ("greenlet",),
}


def export(destination: Path, group: str = "all") -> None:
    """Copy package trees and distribution metadata without host installation records."""
    destination.mkdir(parents=True, exist_ok=False)
    for name, modules in PACKAGES.items():
        if group == "compiler" and name != "flagtree":
            continue
        if group == "operators" and name == "flagtree":
            continue
        dist = metadata.distribution(name)
        print(name, dist.version)
        for module in modules:
            path = Path(dist.locate_file(module))
            if not path.is_dir():
                # Editable FlagGems installations resolve to their source trees.
                spec = util.find_spec(module)
                if not spec or not spec.origin:
                    raise RuntimeError(f"Cannot locate {module}")
                path = Path(spec.origin).resolve().parent
            shutil.copytree(
                path,
                destination / module,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"),
            )
        # Build a fresh digest index of the exported sources. It excludes
        # editable installation records and local source checkout locations.
        # Preserve version discovery, entry points and license files. Do not
        # carry over editable hooks, original install locations or credentials.
        target = destination / f"{name.replace('-', '_')}-{dist.version}.dist-info"
        target.mkdir()
        for info in ("METADATA", "WHEEL", "entry_points.txt", "LICENSE", "NOTICE"):
            text = dist.read_text(info)
            if text is not None:
                (target / info).write_text(text)
        if not (target / "METADATA").is_file():
            raise RuntimeError(f"Missing installed metadata for {name}")
        with (target / "RECORD").open("w", newline="") as records:
            writer = csv.writer(records)
            for module in modules:
                for f in sorted((destination / module).rglob("*.py")):
                    data = f.read_bytes()
                    encoded = (
                        base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                        .decode()
                        .rstrip("=")
                    )
                    writer.writerow(
                        (
                            str(f.relative_to(destination)),
                            "sha256=" + encoded,
                            len(data),
                        )
                    )
        for record in dist.files or ():
            if ".dist-info/licenses/" in str(record):
                relative = Path(str(record).split(".dist-info/licenses/", 1)[1])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Invalid license path")
                dest = target / "licenses" / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(dist.locate_file(record), dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="A new directory")
    parser.add_argument(
        "--group", choices=("all", "operators", "compiler"), default="all"
    )
    args = parser.parse_args()
    export(args.destination, args.group)
