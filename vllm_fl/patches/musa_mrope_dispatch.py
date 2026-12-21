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

"""Register multimodal RoPE as a first-class dispatch operator.

Why this patch exists
---------------------
Multimodal models (Qwen2-VL / Qwen3-VL) use
``MRotaryEmbedding.forward_native``, which is NOT routed through
``dispatch.CachedOp("rotary_embedding")``. Consequences:

1. The op is invisible to the dispatch layer, so it can never be attributed to
   any backend or counted toward operator coverage.
2. Its position-dependent cos/sin layout is computed with PyTorch every layer
   (``channels % 3`` masks), producing 8x ``aten::remainder`` plus
   ``where``/``cat``/``mul`` per layer -- a large source of small kernels.

This patch registers a ``mrope`` dispatch op with a FlagGems implementation
(``flaggems_vllm.ops.mrope``) and a reference implementation (vLLM's own
``triton_mrope``), then routes ``MRotaryEmbedding.forward_native`` through
``CachedOp("mrope")``. It also builds ``MRotaryEmbedding``'s cos/sin cache on
the host on MUSA, keeping cache construction off the PrivateUse1 host-scalar
copy path.

Contract
--------
The FlagGems kernel indexes the *unindexed* cache itself:
``cache[p, :rotary_dim/2]`` is cos and ``cache[p, rotary_dim/2:]`` is sin, with
``positions`` a flattened ``[3, num_tokens]`` tensor. Passing an already
indexed cos/sin (what ``triton_mrope`` expects) silently produces wrong
results -- verified end-to-end (cos 0.95/0.11 vs 0.99998 with the fix).

The native implementation is used only when the module contract is known to be
unsupported before execution: no key, 1-D positions, no mrope_section,
unexpected dtype, or a partial rotary_dim. Once dispatch starts, errors are
propagated; retrying after a kernel may have run would violate the dispatch
contract and can duplicate side effects.

Idempotent; only installs on MUSA.
"""

from __future__ import annotations

import inspect
import logging

import torch

logger = logging.getLogger(__name__)

_installed = False
_registration_state = None


def _mrope_flaggems_impl(
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    section_t: int,
    section_h: int,
    section_w: int,
    head_size: int,
    rotary_dim: int,
    is_interleaved: bool,
    is_neox_style: bool,
) -> None:
    """Opaque FlagGems MRoPE rotating ``query``/``key`` in place.

    The kernel writes into its inputs; declaring them as mutated avoids two
    device-to-device clones per layer per step (measured 3,111
    ``aten::_copy_from`` calls per 4k window versus 68 in the native baseline).
    """

    from flaggems_vllm.ops.mrope import mrope as gems_mrope

    gems_mrope(
        query,
        key,
        cos_sin_cache,
        positions,
        section_t,
        section_h,
        section_w,
        head_size,
        rotary_dim,
        is_interleaved,
        False,
        is_neox_style,
        None,
    )
    return None


def _musa() -> bool:
    try:
        import torch
        import torch_musa  # noqa: F401

        return torch.musa.is_available()
    except Exception:
        return False


def _register_op() -> bool:
    global _registration_state
    try:
        import torch

        # Import now so a missing kernel fails before any graph is traced; the
        # kernel itself is imported at call time inside the opaque custom op.
        from flaggems_vllm.ops.mrope import mrope as _gems_mrope  # noqa: F401

        from vllm.model_executor.layers.rotary_embedding.mrope import (
            MRotaryEmbedding,
            triton_mrope,
        )

        from vllm_fl.dispatch import get_default_manager
        from vllm_fl.dispatch.types import (
            BackendImplKind,
            BackendPriority,
            OpImpl,
        )

        # Validate the upstream contracts before creating any custom op or
        # manager registration, so an unsupported runtime leaves no side
        # effects behind.
        forward_native = getattr(MRotaryEmbedding, "forward_native", None)
        compute_cache = getattr(MRotaryEmbedding, "_compute_cos_sin_cache", None)
        if not callable(forward_native) or not callable(compute_cache):
            raise AttributeError("MRotaryEmbedding API is unavailable")
        forward_params = inspect.signature(forward_native).parameters
        positional = {
            name
            for name, parameter in forward_params.items()
            if name != "self"
            and parameter.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        }
        if not {"positions", "query", "key", "offsets"}.issubset(positional):
            raise TypeError("MRotaryEmbedding.forward_native signature is unsupported")
        cache_params = list(inspect.signature(compute_cache).parameters.values())
        required_cache = [
            parameter
            for parameter in cache_params
            if parameter.default is inspect.Parameter.empty
        ]
        if len(required_cache) != 1 or required_cache[0].kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            raise TypeError(
                "MRotaryEmbedding._compute_cos_sin_cache signature is unsupported"
            )
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        logger.debug("mrope dispatch patch is unavailable: %s", exc)
        return False

    # The FlagGems kernel branches on ``query.shape[0]`` (decode vs prefill,
    # scratch-buffer threshold) and picks launches from Python-level values.
    # Inside ``torch.compile`` those branches specialize the symbolic token
    # dimension to a constant and Dynamo rejects the graph with
    # ``ConstraintViolationError``.  The kernel is opaque device code, so it is
    # registered as a real custom op: one graph node, a meta implementation for
    # shape propagation, and no tracing of the Triton launches themselves.
    mrope_op_library = getattr(
        getattr(torch.ops, "vllm_fl", None), "mrope_flaggems", None
    )
    if mrope_op_library is None:
        mrope_op_library = torch.library.custom_op(
            "vllm_fl::mrope_flaggems", mutates_args=("query", "key")
        )(_mrope_flaggems_impl)

        @mrope_op_library.register_fake
        def _mrope_flaggems_fake(
            query,
            key,
            cos_sin_cache,
            positions,
            section_t,
            section_h,
            section_w,
            head_size,
            rotary_dim,
            is_interleaved,
            is_neox_style,
        ):
            return None

    def _gems_impl(obj, query, key, cos_sin_cache, positions):
        sec = obj.mrope_section
        mrope_op_library(
            query,
            key,
            cos_sin_cache,
            positions.contiguous(),
            int(sec[0]),
            int(sec[1]),
            int(sec[2]),
            obj.head_size,
            obj.rotary_dim,
            bool(obj.mrope_interleaved),
            bool(obj.is_neox_style),
        )
        return query, key

    def _reference_impl(obj, query, key, cos_sin_cache, positions):
        cos_sin = cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        return triton_mrope(
            query,
            key,
            cos,
            sin,
            obj.mrope_section,
            obj.head_size,
            obj.rotary_dim,
            obj.mrope_interleaved,
            obj.is_neox_style,
        )

    manager = get_default_manager()
    op_impls = (
        OpImpl(
            op_name="mrope",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_gems_impl,
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        OpImpl(
            op_name="mrope",
            impl_id="reference.torch",
            kind=BackendImplKind.REFERENCE,
            fn=_reference_impl,
            vendor=None,
            priority=BackendPriority.REFERENCE,
        ),
    )
    registered = []
    try:
        for op_impl in op_impls:
            # Another component may already have installed an equivalent op.
            if (
                manager.registry.get_implementation(op_impl.op_name, op_impl.impl_id)
                is not None
            ):
                continue
            manager.registry.register_impl(op_impl)
            registered.append(op_impl)
    except Exception:
        for op_impl in reversed(registered):
            manager.registry.unregister_impl(op_impl.op_name, op_impl.impl_id)
        logger.exception("Failed to register all mrope implementations")
        return False

    original_forward = None
    original_cache = None
    forward_installed = False
    cache_installed = False
    try:
        from vllm_fl.dispatch import CachedOp
        from vllm_fl.ops.rotary_embedding import compute_rope_cache_on_host

        original_forward = forward_native
        original_cache = compute_cache

        if not getattr(original_forward, "_vllm_fl_mrope", False):
            # mrope mutates query/key.  Once execution has been attempted,
            # retrying on another backend is unsafe.
            mrope_op = CachedOp("mrope", allow_fallback=False)

            def forward_native(self, positions, query, key=None, offsets=None):
                if (
                    key is None
                    or offsets is not None
                    or positions.ndim != 2
                    or positions.shape[0] != 3
                    or query.ndim != 2
                    or key.ndim != 2
                    or not getattr(self, "mrope_section", None)
                    or len(self.mrope_section) != 3
                    or query.dtype not in (torch.bfloat16, torch.float16)
                    or self.rotary_dim != self.head_size
                ):
                    return original_forward(self, positions, query, key, offsets)
                cache = self._match_cos_sin_cache_dtype(query)
                q_shape, k_shape = query.shape, key.shape
                q_out, k_out = mrope_op(self, query, key, cache, positions)
                return q_out.reshape(q_shape), k_out.reshape(k_shape)

            forward_native._vllm_fl_mrope = True
            MRotaryEmbedding.forward_native = forward_native
            forward_installed = True

        if not getattr(original_cache, "_vllm_fl_mrope_cpu_cache", False):

            def _compute_cos_sin_cache_on_host(self):
                return compute_rope_cache_on_host(lambda: original_cache(self))

            _compute_cos_sin_cache_on_host._vllm_fl_mrope_cpu_cache = True
            MRotaryEmbedding._compute_cos_sin_cache = _compute_cos_sin_cache_on_host
            cache_installed = True
    except Exception:
        if cache_installed and original_cache is not None:
            MRotaryEmbedding._compute_cos_sin_cache = original_cache
        if forward_installed and original_forward is not None:
            MRotaryEmbedding.forward_native = original_forward
        for op_impl in reversed(registered):
            manager.registry.unregister_impl(op_impl.op_name, op_impl.impl_id)
        logger.exception("Failed to install the mrope dispatch wrapper")
        return False
    _registration_state = (
        MRotaryEmbedding,
        original_forward,
        original_cache,
        manager,
        tuple(registered),
    )
    return True


def apply_musa_mrope_dispatch_patch() -> bool:
    """Register ``mrope`` in the dispatch layer and route MRotaryEmbedding."""
    global _installed
    if _installed:
        return True
    if not _musa():
        return False
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    if not _register_op():
        return False
    _installed = True
    logger.info("mrope registered as a dispatch operator (FlagGems backend)")
    return True


def unapply_musa_mrope_dispatch_patch() -> bool:
    """Restore the upstream MRoPE methods and unregister our implementations."""
    global _installed, _registration_state
    if not _installed or _registration_state is None:
        _installed = False
        _registration_state = None
        return False

    model_cls, original_forward, original_cache, manager, registered = (
        _registration_state
    )
    restored = False
    current_forward = getattr(model_cls, "forward_native", None)
    if (
        getattr(current_forward, "_vllm_fl_mrope", False)
        and original_forward is not None
    ):
        model_cls.forward_native = original_forward
        restored = True
    current_cache = getattr(model_cls, "_compute_cos_sin_cache", None)
    if (
        getattr(current_cache, "_vllm_fl_mrope_cpu_cache", False)
        and original_cache is not None
    ):
        model_cls._compute_cos_sin_cache = original_cache
        restored = True
    for op_impl in reversed(registered):
        try:
            manager.registry.unregister_impl(op_impl.op_name, op_impl.impl_id)
            restored = True
        except Exception:
            logger.exception("Failed to unregister %s", op_impl.impl_id)

    _registration_state = None
    _installed = False
    if restored:
        logger.info("Restored the upstream MRoPE implementation on MUSA")
    return restored
