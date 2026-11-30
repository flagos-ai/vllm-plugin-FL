# SPDX-License-Identifier: Apache-2.0
"""vLLM's kernel_unified_attention with the softmax denominator initialised to 0 (Iluvatar).

The online softmax in vLLM's kernel starts from M = -inf, L = 1.0 (the 1.0 is the attention
sink's term) and relies on the first tile's rescale alpha = exp(M - m_j) = 0 to cancel L when
there is no sink. On BI-V150 with KV tiles larger than the 16-token KV block (the prefill
tiles: vLLM's default 32, our 64 / 128) the 1.0 survives: every query row gets an extra +1 in
its denominator, e.g. a prompt's first token returns V[0] / 2 (dbg_vllm_rows.py; the decode
path with 16-token tiles is unaffected). Relative to the true sum this is ~1 / (#visible keys)
for random data, so long-prefix tests miss it, but real attention is peaked and every prompt's
prefill is affected.

Without sinks, starting from L = 0 is the exact same math and removes the dependence on that
cancellation; fully masked (padded) rows then have L = 0, so the final division is guarded.
The kernel is derived from vLLM's installed source at import time (two lines changed) and
written to a cache file, because Triton compiles from the function's source file.
"""

import hashlib
import importlib.util
import logging
import os
import pathlib

logger = logging.getLogger(__name__)

_OLD_L = "    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)\n"
_NEW_L = "    L = tl.full([BLOCK_M], 1.0 if USE_SINKS else 0.0, dtype=tl.float32)\n"
_OLD_DIV = "        acc = acc / L[:, None]\n"
_NEW_DIV = "        acc = acc / tl.maximum(L, 1e-30)[:, None]  # L = 0 for fully masked rows\n"


def load_fixed_kernel():
    """Return the fixed kernel_unified_attention, or None if vLLM's source has changed."""
    import vllm.v1.attention.ops.triton_unified_attention as ua

    src = pathlib.Path(ua.__file__).read_text()
    if src.count(_OLD_L) != 1 or src.count(_OLD_DIV) != 1:
        logger.warning("ua_fixed: vLLM unified attention source differs, not patching")
        return None
    new_src = src.replace(_OLD_L, _NEW_L).replace(_OLD_DIV, _NEW_DIV)
    digest = hashlib.sha1(new_src.encode()).hexdigest()[:12]
    cache = pathlib.Path(os.environ.get("VLLM_FL_ILUVATAR_CACHE",
                                        pathlib.Path.home() / ".cache" / "vllm_fl" / "iluvatar"))
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"triton_unified_attention_l0_{digest}.py"
    if not path.exists():
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(new_src)
        os.replace(tmp, path)  # atomic: several processes may import at once
    spec = importlib.util.spec_from_file_location(f"vllm_fl_iluvatar_ua_l0_{digest}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.kernel_unified_attention
