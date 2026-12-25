# SPDX-License-Identifier: Apache-2.0
"""Handle direct ApplyRotaryEmb.forward_cuda calls in MetaX builds."""

from importlib.util import find_spec


def _has_bundled_rotary() -> bool:
    try:
        return find_spec("vllm.vllm_flash_attn.layers.rotary") is not None
    except ModuleNotFoundError as exc:
        # find_spec imports the parent packages. A broken dependency inside
        # one of them should still be reported by the patch loader.
        if exc.name not in ("vllm.vllm_flash_attn", "vllm.vllm_flash_attn.layers"):
            raise
        return False


if not _has_bundled_rotary():
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    # Qwen4's 1D QSA path calls forward_cuda directly even when the custom
    # op is disabled. Select the implementation once, before graph capture.
    ApplyRotaryEmb.forward_cuda = ApplyRotaryEmb.forward_native
