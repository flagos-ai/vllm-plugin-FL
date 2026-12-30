# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Capture the vendor worker without importing the FL registration package."""

import os
import runpy
from importlib import metadata
from pathlib import Path

from capture import Capture

ROOT = Path(__file__).resolve().parents[2]


def main():
    # Load the input and request collector by path to avoid vllm_fl.__init__.
    batch = runpy.run_path(str(ROOT / "vllm_fl/models/cosyvoice3/batch.py"))
    prep = runpy.run_path(str(ROOT / "examples/cosyvoice3_c550_prepare.py"))
    model_dir = Path("/model")
    manifest = Path("/seed/en/meta.lst")
    output = Path("/out/native")
    if output.exists():
        raise FileExistsError(output)
    if metadata.version("vllm") != "0.28.0":
        raise RuntimeError("Expected the MetaX native vLLM 0.28.0 distribution")
    for pkg in ("torch", "torchaudio", "transformers", "numpy"):
        if metadata.version(pkg) != prep["BASE"][pkg]:
            raise RuntimeError(f"Unexpected {pkg} in the vendor environment")
    prep["verify_files"](model_dir, prep["CHECKSUMS"])
    prep["verify_files"](model_dir / "vllm", prep["EXPORTED"])
    for part, digest in prep["SOURCE_DIGESTS"].items():
        if prep["python_digest"](Path(os.environ["COSYVOICE_ROOT"]) / part) != digest:
            raise RuntimeError(f"Unexpected source for {part}")
    rows = batch["read_manifest"](manifest)
    batch["check_seedtts_en"](manifest, rows)

    import torch
    from cosyvoice.cli.cosyvoice import AutoModel
    from cosyvoice.utils.common import set_all_random_seed

    if torch.cuda.device_count() != 1 or "C550" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expose only the allocated C550")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    set_all_random_seed(20261110)
    capture = Capture(output / "profile", model_dir, manifest, side="native")
    model = AutoModel(
        model_dir=str(model_dir), load_vllm=True, load_trt=False, fp16=True
    )
    if type(model).__name__ != "CosyVoice3" or model.sample_rate != 24000:
        raise RuntimeError("Expected a 24 kHz CosyVoice3 model")
    decoder = model.model.flow.decoder
    forward = decoder.forward

    def five_steps(mu, mask, n_timesteps, *args, **kwargs):
        return forward(mu, mask, 5, *args, **kwargs)

    decoder.forward = five_steps
    capture.check_worker(model)
    batch["benchmark"](
        model, rows[:16], 16, output, profile="native", reference=True, capture=capture
    )


if __name__ == "__main__":
    main()
