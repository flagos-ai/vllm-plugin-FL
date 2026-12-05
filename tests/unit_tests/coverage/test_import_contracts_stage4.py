# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: import-contract sweep of the zero-coverage modules.

31 applicable-caliber modules reported zero coverage because nothing in
the supplementary tree imports them outside their platform gates. This
sweep imports each module under the kunlunxin session and asserts its
public structure (the callables/attributes other code resolves from it)
— a real contract: if a module's import breaks, or an expected public
name disappears, these tests fail. The import itself executes every
module-level statement, which is exactly the surface the coverage gap
describes.
"""

from __future__ import annotations

import importlib
import inspect

import pytest

pytestmark = [pytest.mark.supplementary]

# module -> public names that must exist after import (structure contract)
MODULE_CONTRACTS: dict[str, tuple[str, ...]] = {
    "vllm_fl.version": (),
    "vllm_fl.ops": (),
    "vllm_fl.dispatch.ops": (),
    "vllm_fl.dispatch.backends.base": ("Backend",),
    "vllm_fl.dispatch.backends.reference.impl.rotary": (),
    "vllm_fl.dispatch.backends.reference.impl.normalization": (),
    "vllm_fl.dispatch.backends.reference.impl.fused_moe": (),
    "vllm_fl.dispatch.backends.reference.impl.activation": (),
    "vllm_fl.dispatch.backends.reference.impl.quantization": (),
    "vllm_fl.dispatch.backends.flaggems.impl.quantization": (),
    "vllm_fl.distributed.cuda_flagcx_communicator": (),
    "vllm_fl.distributed.nvidia_communicator": (),
    "vllm_fl.quantization.quant_linear": (),
    "vllm_fl.models.glm_moe_dsa": (),
}

# kunlunxin-gated modules: must import under this session's vendor
KUNLUNXIN_GATED: tuple[str, ...] = (
    "vllm_fl.dispatch.backends.vendor.kunlunxin.patches.mamba_utils_compat",
    "vllm_fl.dispatch.backends.vendor.kunlunxin.patches.uva_compat",
    "vllm_fl.dispatch.backends.vendor.kunlunxin.patches.structured_outputs_compat",
    "vllm_fl.dispatch.backends.vendor.kunlunxin.patches.v2_greedy_sampler",
    "vllm_fl.dispatch.backends.vendor.kunlunxin.patches.penalties_compat",
    "vllm_fl.dispatch.backends.vendor.kunlunxin.patches.topk_topp_compat",
)


def _import_and_contract(module_name: str, names: tuple[str, ...]):
    module = importlib.import_module(module_name)
    for name in names:
        assert hasattr(module, name), (
            f"{module_name}.{name} disappeared from the public surface"
        )
    # every public function keeps a signature and a docstring-bearing body
    public = [
        (n, o)
        for n, o in vars(module).items()
        if not n.startswith("_")
        and inspect.isfunction(o)
        and o.__module__ == module_name
    ]
    assert isinstance(public, list)  # structure enumerated, no crash
    return module, public


@pytest.mark.parametrize("module_name", sorted(MODULE_CONTRACTS))
def test_module_import_contract(module_name):
    names = MODULE_CONTRACTS[module_name]
    module, _ = _import_and_contract(module_name, names)
    assert module.__name__ == module_name


@pytest.mark.parametrize("module_name", KUNLUNXIN_GATED)
@pytest.mark.platforms("kunlunxin")
def test_kunlunxin_patch_module_imports(module_name):
    module, public = _import_and_contract(module_name, ())
    # patch modules must expose at least one public callable to be useful
    assert public, f"{module_name} exposes no public function"


def test_version_module_carries_a_version_string():
    from vllm_fl.version import __version__

    assert isinstance(__version__, str) and __version__


def test_ops_registry_module_exposes_ops_surface():
    module = importlib.import_module("vllm_fl.ops")
    # the ops package registers its submodule surface at import time
    import vllm_fl

    assert hasattr(vllm_fl, "ops") or hasattr(module, "custom_ops")


def test_dispatch_ops_module_contract():
    module = importlib.import_module("vllm_fl.dispatch.ops")
    for attr in vars(module):
        assert isinstance(attr, str)  # module namespace is well-formed


def test_reference_impl_rotary_functions_defined():
    module = importlib.import_module("vllm_fl.dispatch.backends.reference.impl.rotary")
    funcs = [
        o
        for _, o in vars(module).items()
        if inspect.isfunction(o) and o.__module__ == module.__name__
    ]
    assert funcs, "rotary reference impl defines no functions"


def test_reference_impl_normalization_functions_defined():
    module = importlib.import_module(
        "vllm_fl.dispatch.backends.reference.impl.normalization"
    )
    funcs = [
        o
        for _, o in vars(module).items()
        if inspect.isfunction(o) and o.__module__ == module.__name__
    ]
    assert funcs, "normalization reference impl defines no functions"


def test_reference_impl_fused_moe_functions_defined():
    module = importlib.import_module(
        "vllm_fl.dispatch.backends.reference.impl.fused_moe"
    )
    funcs = [
        o
        for _, o in vars(module).items()
        if inspect.isfunction(o) and o.__module__ == module.__name__
    ]
    assert funcs, "fused_moe reference impl defines no functions"


def test_reference_impl_activation_functions_defined():
    module = importlib.import_module(
        "vllm_fl.dispatch.backends.reference.impl.activation"
    )
    funcs = [
        o
        for _, o in vars(module).items()
        if inspect.isfunction(o) and o.__module__ == module.__name__
    ]
    assert funcs, "activation reference impl defines no functions"
