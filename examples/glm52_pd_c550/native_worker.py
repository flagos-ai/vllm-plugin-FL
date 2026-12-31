# SPDX-License-Identifier: Apache-2.0
"""Record native TP worker provenance and profile just global rank zero."""

import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

import native_moe
from native_check import PACKAGES, PLUGINS, audit_loaded, require
from vllm_metax.v1.worker.gpu_worker import MacaWorker

LOG = Path("/var/log/glm52-pd")


def metadata(worker):
    audit_loaded()
    role = os.environ["ROLE"]
    plugins = os.environ["VLLM_PLUGINS"]
    require(plugins.split(",") == PLUGINS, "Unexpected plugin selection")
    require(os.environ["VLLM_METAX_SUPPORTS_FP8"] == "1", "Native FP8 is disabled")
    require(
        os.environ["USE_PRECOMPILED_KERNEL"] == "1", "Use the native operator build"
    )
    require(role in ("p0", "p1", "d0", "d1"), "Invalid role")
    require(0 <= worker.rank < 16 and worker.rank // 8 == int(role[1]), "Wrong TP host")
    versions = {pkg: version(pkg) for pkg in PACKAGES}
    require(versions == PACKAGES, "Unexpected worker packages")
    extension = getattr(sys.modules.get("mcoplib._C"), "__file__", "")
    require(
        Path(extension).resolve() == Path("/opt/native/site/mcoplib/_C.abi3.so"),
        "Wrong operator library loaded",
    )
    cfg = worker.vllm_config
    kv = cfg.kv_transfer_config
    expected = "glm52-prefill" if role.startswith("p") else "glm52-decode"
    require(kv.kv_connector == "MooncakeConnector", "Unexpected KV connector")
    require(kv.engine_id == expected, "Unexpected engine ID")
    require(cfg.parallel_config.tensor_parallel_size == 16, "Expected TP16")
    require(cfg.parallel_config.pipeline_parallel_size == 1, "Expected PP1")
    require(not cfg.use_v2_model_runner, "Use the validated model runner")
    require(cfg.cache_config.block_size == 64, "Expected 64-token KV blocks")
    require(cfg.attention_config.indexer_kv_dtype == "fp8", "Expected FP8 indexing")
    # This vendor revision registers the per-layer indexer cache as an
    # attention layer. Check the actual storage metadata without reading KV.
    caches = [
        layer
        for layer in cfg.compilation_config.static_forward_context.values()
        if type(layer).__name__ == "DeepseekV32IndexerCache"
    ]
    require(caches, "No native indexer cache in the running model")
    require(
        all(
            layer.head_dim == 132 and str(layer.dtype) == "torch.uint8"
            for layer in caches
        ),
        "Expected 128 FP8 bytes and a 4-byte scale per indexed key",
    )
    return {
        "role": role,
        "rank": worker.rank,
        "local_rank": worker.local_rank,
        "pid": os.getpid(),
        "time": time.time(),
        "capture": worker.rank == 0,
        "plugins": plugins,
        "versions": versions,
        "forbidden": [],
        "libs": [],
        "model": repr(type(worker.model_runner.model)),
        "operator_library": extension,
        "moe_alignment": native_moe.active(),
        "engine_id": kv.engine_id,
        "kv_connector": kv.kv_connector,
        "indexer_kv_dtype": cfg.attention_config.indexer_kv_dtype,
        "indexer_cache_count": len(caches),
        "block_size": cfg.cache_config.block_size,
    }


class Rank0Only(MacaWorker):
    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        native_moe.install()
        super().load_model(load_dummy_weights=load_dummy_weights)

    def profile(
        self,
        is_start: bool = True,
        profile_prefix: str | None = None,
        *,
        delay_iterations: int | None = None,
        max_iterations: int | None = None,
    ):
        if is_start == getattr(self, "_window_open", False):
            raise RuntimeError("Duplicate or out-of-order profile command")
        if is_start:
            record = metadata(self)
        if self.rank == 0:
            super().profile(
                is_start,
                profile_prefix,
                delay_iterations=delay_iterations,
                max_iterations=max_iterations,
            )
        if not is_start:
            record = metadata(self)
        self._window_open = is_start
        with (LOG / f"worker-{self.rank}.jsonl").open(
            "x" if is_start else "a", encoding="utf-8"
        ) as stream:
            print(json.dumps({**record, "start": is_start}), file=stream)
