# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Compose the pinned V1 changes inside a throwaway Python import tree."""

import ast
import os
import shutil
from hashlib import sha256
from pathlib import Path

from . import (
    build_admission,
    build_chunk_switch,
    build_decode,
    build_first_step_fix,
    build_guard,
    build_history,
    build_input_fence,
    build_meta_graph,
    build_moe_full,
    build_pp_metadata,
    build_pp_rows,
    build_queue_depth,
    build_rows,
    build_unit_map,
)

FLASH = "vllm_metax/models/deepseek_v4/metax/flashmla.py"
FLASH_SHA = "dbc39b0832c13ff6cc6fafbfa3f2c462f2e7449181ef2fdd2a2e2c1e030df370"
RUNNER = build_rows.RUNNER
SCHEDULER = build_rows.SCHED


def _copy_source(src, dst):
    # Keep extension modules at their original locations; Python sources are
    # independent, writable copies. Never write through a hard link or symlink.
    if str(src).endswith(".py"):
        return shutil.copyfile(src, dst)
    os.symlink(os.path.abspath(src), dst)
    return dst


def _decorate_load_model(source: str) -> str:
    """Register worker operators after the complete native weight load."""
    module = ast.parse(source)
    (runner,) = [
        n
        for n in module.body
        if isinstance(n, ast.ClassDef) and n.name == "GPUModelRunner"
    ]
    (load,) = [
        n
        for n in runner.body
        if isinstance(n, ast.FunctionDef) and n.name == "load_model"
    ]
    lines = source.splitlines(keepends=True)
    start = min([load.lineno, *(d.lineno for d in load.decorator_list)]) - 1
    lines.insert(start, "    @_k7b_after_load\n")
    start = min([runner.lineno, *(d.lineno for d in runner.decorator_list)]) - 1
    lines.insert(
        start,
        "from vllm_fl.models.deepseek_v4_k7b.worker import after_load as _k7b_after_load\n\n",
    )
    return "".join(lines)


def compose(packages: dict[str, Path], root: Path, profile: str) -> None:
    """Only accept an empty destination. Any source mismatch aborts the build."""
    if profile not in ("short", "mid", "long"):
        raise ValueError(f"Unknown context profile {profile}")
    long_context = profile == "long"
    root.mkdir()
    for package in ("vllm", "vllm_metax"):
        shutil.copytree(
            packages[package],
            root / package,
            copy_function=_copy_source,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    def read(name):
        return (root / name).read_bytes()

    def write(name, data):
        if isinstance(data, str):
            data = data.encode()
        compile(data, str(name), "exec")
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Unsafe target {path}")
        path.write_bytes(data)

    def verify(digests):
        for name, digest in digests.items():
            if sha256(read(name)).hexdigest() != digest:
                raise ValueError(f"Incompatible MetaX vLLM 0.28 source: {name}")

    # Checksums cover both original sources and the intermediate contracts
    # between scheduler, executor, metadata transport and the worker.
    mhc = build_first_step_fix.MODULE
    write(mhc, build_first_step_fix.patch(read(mhc)))
    write(SCHEDULER, build_decode.build_overlay(read(SCHEDULER)))
    write(RUNNER, build_guard.build_guard(read(RUNNER), exact_graphs=True))
    pp = build_pp_metadata
    verify(pp.DIGESTS)
    for filename, update in (
        (pp.SCHED, pp.scheduler),
        (pp.OUTPUT, pp.output_schema),
        (pp.WORKER, pp.worker),
        (pp.GROUP, pp.group),
    ):
        write(filename, update(read(filename).decode()))
    for filename in build_unit_map.FILES:
        write(filename, build_unit_map.overlay(filename, read(filename)))
    write(RUNNER, build_input_fence.build(read(RUNNER), build_input_fence.UNIT_MAP))
    write(SCHEDULER, build_chunk_switch.build(read(SCHEDULER)))
    for filename in build_queue_depth.PINNED:
        write(filename, build_queue_depth.build(filename, read(filename)))
    for filename in (SCHEDULER, pp.WORKER):
        write(filename, build_pp_rows.derive(filename, read(filename)))

    if long_context:
        write(SCHEDULER, build_admission.build(read(SCHEDULER)))
    verify(build_history.digests(long_context))
    hits = build_history.plugin_mentions(root / "vllm_metax")
    if hits:
        raise ValueError(f"Unreviewed token-history consumers: {hits}")
    write(SCHEDULER, build_history.build(read(SCHEDULER), long_context))
    write(build_rows.PATH, build_rows.derive(read(build_rows.PATH), 3))
    inputs = {name: read(name) for name in (build_rows.SCHEMA, SCHEDULER, RUNNER)}
    for name, data in build_rows.runtime(inputs).items():
        write(name, data)
    for name in build_meta_graph.digests(long_context):
        write(name, build_meta_graph.overlay(name, read(name), long_context))
    write(
        build_meta_graph.HELPER,
        Path(__file__).with_name("q16_metadata_graph.py").read_bytes(),
    )

    moe = build_moe_full
    verify({moe.ROOT / "fused_moe.py": moe.ROUTING_SHA, FLASH: FLASH_SHA})
    write(moe.EXPERT, moe.overlay(read(moe.EXPERT)))
    # Replace only the prefill call. The native decode implementation and
    # attention class stay in the user's own installation.
    marker = "            flash_mla_sparse_fwd(\n"
    replacement = (
        "            from ds_sparse_prefill import _prefill_real_heads\n"
        "            _prefill_real_heads(\n"
        "                real_heads=self.n_local_heads,\n"
    )
    flash = read(FLASH).decode()
    if flash.count(marker) != 1:
        raise ValueError("Unexpected FlashMLA prefill dispatch")
    write(FLASH, flash.replace(marker, replacement))
    write(RUNNER, _decorate_load_model(read(RUNNER).decode()))

    if os.environ.get("DSV4_CAPTURE_ROOT"):
        data = read(pp.WORKER).decode()
        write(
            pp.WORKER,
            data
            + "\nfrom vllm_fl.models.deepseek_v4_k7b.observer import instrument\ninstrument(Worker)\n",
        )
