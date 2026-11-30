"""Verify or reconstruct a matched MiniCPM5-2B competition submission."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parents[1]
MANIFEST = "submissions/minicpm5-s2/sources.json"


def git(repository, *args, patch=None, env=None):
    return subprocess.run(
        ["git", "-C", str(repository), *args],
        input=patch, env=env, check=True, stdout=subprocess.PIPE,
    ).stdout


def read_patch(repository, entry):
    path = repository / entry["path"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"Payload hash mismatch: {path}")
    return data


def stage_patch(repository, base, patch, workspace, destination=None):
    workspace.mkdir()
    env = {**os.environ, "GIT_INDEX_FILE": str(workspace / "index")}
    git(repository, "read-tree", base, env=env)
    git(repository, "apply", "--cached", "--whitespace=nowarn", "-", patch=patch, env=env)
    if destination is not None:
        destination.mkdir()
        git(repository, "checkout-index", "--all", f"--prefix={destination.as_posix()}/", env=env)


def main():
    manifest = json.loads((PLUGIN / MANIFEST).read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("team", choices=manifest)
    parser.add_argument("platform", choices=("iluvatar", "metax"))
    parser.add_argument("--flaggems", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gems-package", type=Path, help="Parent of the installed flag_gems package for j2026113 MetaX")
    args = parser.parse_args()

    gems_repository = args.flaggems.resolve()
    if json.loads((gems_repository / MANIFEST).read_bytes()) != manifest:
        parser.error("The plugin and FlagGems manifests differ")
    entries = manifest[args.team]["variants"][args.platform]
    plugin_entry, gems_entry = entries["plugin"], entries["flaggems"]
    plugin_patch = read_patch(PLUGIN, plugin_entry)
    gems_patch = read_patch(gems_repository, gems_entry)

    output = args.output.resolve() if args.output else None
    if output is not None and output.exists():
        parser.error(f"Output already exists: {output}")
    if output is not None and not output.parent.is_dir():
        parser.error(f"Output parent does not exist: {output.parent}")
    j2026113 = args.team == "j2026113"
    if j2026113 and output and args.platform == "metax" and args.gems_package is None:
        parser.error("j2026113 MetaX requires --gems-package to reconstruct the runtime")

    with TemporaryDirectory(prefix="minicpm5-s2-", dir=output.parent if output else None) as tmp:
        workspace = Path(tmp)
        staged = workspace / "result"
        if j2026113:
            checkout = workspace / "checkout"
            stage_patch(PLUGIN, plugin_entry["base"], plugin_patch + gems_patch,
                        workspace / "joint-index", checkout if output else None)
            if output:
                git_dir = git(PLUGIN, "rev-parse", "--absolute-git-dir").decode().strip()
                command = [sys.executable, str(checkout / "submissions/j2026113/prepare.py"),
                           args.platform, str(staged)]
                if args.gems_package is not None:
                    command.extend(("--gems", str(args.gems_package.resolve())))
                subprocess.run(command, check=True, env={**os.environ, "GIT_DIR": git_dir})
        else:
            if output:
                staged.mkdir()
            for name, repository, entry, patch in (
                ("vllm-plugin-FL", PLUGIN, plugin_entry, plugin_patch),
                ("FlagGems", gems_repository, gems_entry, gems_patch),
            ):
                stage_patch(repository, entry["base"], patch, workspace / f"{name}-index",
                            staged / name if output else None)
        if output:
            staged.rename(output)
    print(f"{args.team}/{args.platform}: {'reconstructed' if output else 'patches verified'}")


if __name__ == "__main__":
    main()
