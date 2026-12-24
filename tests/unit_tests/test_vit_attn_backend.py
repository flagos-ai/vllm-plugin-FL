# Copyright (c) 2026 BAAI. All rights reserved.

"""Unit tests for ViT FlashAttention availability checks and dispatch (#658)."""

import builtins
import importlib.util
import sys
import types
import unittest
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - CPU-only stdlib test env
    torch = types.SimpleNamespace(bfloat16="bfloat16", float16="float16", dtype=object)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_UTILS_PATH = _REPO_ROOT / "vllm_fl" / "attention" / "utils.py"
_PLATFORM_PATH = _REPO_ROOT / "vllm_fl" / "platform.py"
_MISSING = object()


class _FakeAttentionBackendEnum(Enum):
    TORCH_SDPA = "TORCH_SDPA"
    FLASH_ATTN = "FLASH_ATTN"
    ROCM_AITER_FA = "ROCM_AITER_FA"

    def get_class(self):
        return _FakeFlashAttnBackend


class _FakeFlashAttnBackend:
    head_size_ok = True
    dtype_ok = True

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return cls.head_size_ok

    @classmethod
    def supports_dtype(cls, dtype: torch.dtype) -> bool:
        return cls.dtype_ok


class _FakeCapability:
    def __init__(self, major: int, minor: int):
        self.major = major
        self.minor = minor


class _FakeLogger:
    def info(self, *args, **kwargs):
        pass

    def info_once(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def debug(self, *args, **kwargs):
        pass


class _FakeMMEncoderAttention:
    def forward_native(self, *args, **kwargs):
        return "native_sdpa"

    def forward_cuda(self, *args, **kwargs):
        return "cuda_fa"

    forward_oot = forward_native


class _FakePlatform:
    def __init__(self, vendor_name: str = "nvidia", device_type: str = "cuda"):
        self.vendor_name = vendor_name
        self.device_type = device_type

    def is_cuda(self) -> bool:
        return self.device_type == "cuda" and self.vendor_name == "nvidia"


@contextmanager
def _isolated_modules(extra_modules: dict[str, types.ModuleType | None]):
    saved = {name: sys.modules.get(name, _MISSING) for name in extra_modules}
    try:
        for name, mod in extra_modules.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        yield
    finally:
        for name, mod in saved.items():
            if mod is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


def _load_attention_utils():
    spec = importlib.util.spec_from_file_location(
        "vllm_fl.attention.utils", _UTILS_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vllm_fl.attention.utils"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_stub_vllm_modules(platform_obj, mm_cls):
    vllm_pkg = types.ModuleType("vllm")
    vllm_logger = types.ModuleType("vllm.logger")
    vllm_logger.init_logger = lambda name: _FakeLogger()

    vllm_platforms = types.ModuleType("vllm.platforms")
    vllm_platforms.current_platform = platform_obj
    vllm_platforms.Platform = type("Platform", (), {})
    vllm_platforms.PlatformEnum = types.SimpleNamespace(OOT="OOT")

    vllm_platforms_iface = types.ModuleType("vllm.platforms.interface")
    vllm_platforms_iface.DeviceCapability = _FakeCapability

    vllm_reg = types.ModuleType("vllm.v1.attention.backends.registry")
    vllm_reg.AttentionBackendEnum = _FakeAttentionBackendEnum

    mm_mod = types.ModuleType(
        "vllm.model_executor.layers.attention.mm_encoder_attention"
    )
    mm_mod.MMEncoderAttention = mm_cls
    mm_mod.maybe_get_vit_flash_attn_backend = None

    vllm_fl_pkg = types.ModuleType("vllm_fl")
    vllm_fl_attn = types.ModuleType("vllm_fl.attention")

    return {
        "vllm": vllm_pkg,
        "vllm.logger": vllm_logger,
        "vllm.platforms": vllm_platforms,
        "vllm.platforms.interface": vllm_platforms_iface,
        "vllm.v1": types.ModuleType("vllm.v1"),
        "vllm.v1.attention": types.ModuleType("vllm.v1.attention"),
        "vllm.v1.attention.backends": types.ModuleType("vllm.v1.attention.backends"),
        "vllm.v1.attention.backends.registry": vllm_reg,
        "vllm.model_executor": types.ModuleType("vllm.model_executor"),
        "vllm.model_executor.layers": types.ModuleType("vllm.model_executor.layers"),
        "vllm.model_executor.layers.attention": types.ModuleType(
            "vllm.model_executor.layers.attention"
        ),
        "vllm.model_executor.layers.attention.mm_encoder_attention": mm_mod,
        "vllm_fl": vllm_fl_pkg,
        "vllm_fl.attention": vllm_fl_attn,
        "vllm_fl.attention.utils": None,
        "vllm.vllm_flash_attn": None,
        "flash_attn": None,
    }


def _extract_get_vit_attn_backend():
    """Compile PlatformFL.get_vit_attn_backend directly from platform.py."""
    import ast

    source = _PLATFORM_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    methods = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "PlatformFL":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in (
                    "get_supported_vit_attn_backends",
                    "get_vit_attn_backend",
                ):
                    mod = ast.Module(body=[item], type_ignores=[])
                    ast.fix_missing_locations(mod)
                    ns = {
                        "AttentionBackendEnum": _FakeAttentionBackendEnum,
                        "torch": torch,
                        "logger": _FakeLogger(),
                    }
                    exec(compile(mod, str(_PLATFORM_PATH), "exec"), ns)
                    methods[item.name] = ns[item.name]
    return methods


class TestVitFlashAttnAvailability(unittest.TestCase):
    def _build_platform_cls(self, vendor_name="nvidia", cc=(9, 0)):
        methods = _extract_get_vit_attn_backend()

        class _TestPlatformFL:
            pass

        _TestPlatformFL.vendor_name = vendor_name
        _TestPlatformFL.get_device_capability = classmethod(
            lambda cls, device_id=0: _FakeCapability(*cc)
        )
        _TestPlatformFL.get_supported_vit_attn_backends = methods[
            "get_supported_vit_attn_backends"
        ]
        _TestPlatformFL.get_vit_attn_backend = methods["get_vit_attn_backend"]
        return _TestPlatformFL

    def test_empty_build_stub_falls_back_to_torch_sdpa_and_keeps_native_forward(self):
        mm_cls = type(
            "MMEncoderAttention",
            (_FakeMMEncoderAttention,),
            {"forward_oot": _FakeMMEncoderAttention.forward_native},
        )
        mods = _make_stub_vllm_modules(_FakePlatform("nvidia", "cuda"), mm_cls)
        fa_stub = types.ModuleType("vllm.vllm_flash_attn")
        fa_stub.flash_attn_varlen_func = None
        mods["vllm.vllm_flash_attn"] = fa_stub

        real_import = builtins.__import__

        def block_external_fa(name, *args, **kwargs):
            if name == "flash_attn":
                raise ImportError("no flash_attn")
            return real_import(name, *args, **kwargs)

        with _isolated_modules(mods), patch(
            "builtins.__import__", side_effect=block_external_fa
        ):
            utils = _load_attention_utils()
            self.assertFalse(utils.is_vit_flash_attn_available())
            self.assertIsNone(utils.resolve_vit_flash_attn_func())

            plat = self._build_platform_cls(vendor_name="nvidia", cc=(9, 0))
            backend = plat.get_vit_attn_backend(head_size=72, dtype=torch.bfloat16)
            self.assertEqual(backend, _FakeAttentionBackendEnum.TORCH_SDPA)
            self.assertIs(mm_cls.forward_oot, _FakeMMEncoderAttention.forward_native)

    def test_available_native_flash_attn_selects_fa_and_binds_forward_cuda(self):
        mm_cls = type(
            "MMEncoderAttention",
            (_FakeMMEncoderAttention,),
            {"forward_oot": _FakeMMEncoderAttention.forward_native},
        )
        mods = _make_stub_vllm_modules(_FakePlatform("nvidia", "cuda"), mm_cls)
        fa_mod = types.ModuleType("vllm.vllm_flash_attn")
        fa_mod.flash_attn_varlen_func = lambda *a, **kw: "fa_ok"
        mods["vllm.vllm_flash_attn"] = fa_mod

        with _isolated_modules(mods):
            utils = _load_attention_utils()
            self.assertTrue(utils.is_vit_flash_attn_available())

            plat = self._build_platform_cls(vendor_name="nvidia", cc=(9, 0))
            backend = plat.get_vit_attn_backend(head_size=72, dtype=torch.bfloat16)
            self.assertEqual(backend, _FakeAttentionBackendEnum.FLASH_ATTN)
            self.assertIs(mm_cls.forward_oot, _FakeMMEncoderAttention.forward_cuda)

    def test_external_flash_attn_fallback_wires_stub_and_selects_fa(self):
        mm_cls = type(
            "MMEncoderAttention",
            (_FakeMMEncoderAttention,),
            {"forward_oot": _FakeMMEncoderAttention.forward_native},
        )
        mods = _make_stub_vllm_modules(_FakePlatform("nvidia", "cuda"), mm_cls)
        fa_stub = types.ModuleType("vllm.vllm_flash_attn")
        fa_stub.flash_attn_varlen_func = None
        mods["vllm.vllm_flash_attn"] = fa_stub

        ext_fa = types.ModuleType("flash_attn")
        ext_fn = lambda *a, **kw: "ext_fa_ok"
        ext_fa.flash_attn_varlen_func = ext_fn
        mods["flash_attn"] = ext_fa

        with _isolated_modules(mods):
            utils = _load_attention_utils()
            self.assertIs(utils.resolve_vit_flash_attn_func(), ext_fn)
            self.assertTrue(utils.is_vit_flash_attn_available())

            plat = self._build_platform_cls(vendor_name="nvidia", cc=(9, 0))
            backend = plat.get_vit_attn_backend(head_size=72, dtype=torch.bfloat16)
            self.assertEqual(backend, _FakeAttentionBackendEnum.FLASH_ATTN)
            self.assertIs(fa_stub.flash_attn_varlen_func, ext_fn)
            self.assertIs(mm_cls.forward_oot, _FakeMMEncoderAttention.forward_cuda)

            mm_mod = sys.modules[
                "vllm.model_executor.layers.attention.mm_encoder_attention"
            ]
            self.assertIs(
                mm_mod.maybe_get_vit_flash_attn_backend(
                    _FakeAttentionBackendEnum.FLASH_ATTN
                ),
                ext_fn,
            )

    def test_explicit_flash_attn_raises_clear_error_when_unavailable(self):
        mm_cls = type(
            "MMEncoderAttention",
            (_FakeMMEncoderAttention,),
            {"forward_oot": _FakeMMEncoderAttention.forward_native},
        )
        mods = _make_stub_vllm_modules(_FakePlatform("nvidia", "cuda"), mm_cls)
        fa_stub = types.ModuleType("vllm.vllm_flash_attn")
        fa_stub.flash_attn_varlen_func = None
        mods["vllm.vllm_flash_attn"] = fa_stub

        real_import = builtins.__import__

        def block_external_fa(name, *args, **kwargs):
            if name == "flash_attn":
                raise ImportError("no flash_attn")
            return real_import(name, *args, **kwargs)

        with _isolated_modules(mods), patch(
            "builtins.__import__", side_effect=block_external_fa
        ):
            _load_attention_utils()
            plat = self._build_platform_cls(vendor_name="nvidia", cc=(9, 0))
            with self.assertRaisesRegex(RuntimeError, "TORCH_SDPA"):
                plat.get_vit_attn_backend(
                    head_size=72,
                    dtype=torch.bfloat16,
                    backend=_FakeAttentionBackendEnum.FLASH_ATTN,
                )

    def test_explicit_torch_sdpa_is_honored_even_when_fa_is_available(self):
        mm_cls = type(
            "MMEncoderAttention",
            (_FakeMMEncoderAttention,),
            {"forward_oot": _FakeMMEncoderAttention.forward_native},
        )
        mods = _make_stub_vllm_modules(_FakePlatform("nvidia", "cuda"), mm_cls)
        fa_mod = types.ModuleType("vllm.vllm_flash_attn")
        fa_mod.flash_attn_varlen_func = lambda *a, **kw: "fa_ok"
        mods["vllm.vllm_flash_attn"] = fa_mod

        with _isolated_modules(mods):
            _load_attention_utils()
            plat = self._build_platform_cls(vendor_name="nvidia", cc=(9, 0))
            backend = plat.get_vit_attn_backend(
                head_size=72,
                dtype=torch.bfloat16,
                backend=_FakeAttentionBackendEnum.TORCH_SDPA,
            )
            self.assertEqual(backend, _FakeAttentionBackendEnum.TORCH_SDPA)

    def test_non_nvidia_platform_keeps_native_forward_and_falls_back_to_sdpa(self):
        mm_cls = type(
            "MMEncoderAttention",
            (_FakeMMEncoderAttention,),
            {"forward_oot": _FakeMMEncoderAttention.forward_native},
        )
        mods = _make_stub_vllm_modules(_FakePlatform("thead", "cuda"), mm_cls)
        fa_stub = types.ModuleType("vllm.vllm_flash_attn")
        fa_stub.flash_attn_varlen_func = None
        mods["vllm.vllm_flash_attn"] = fa_stub

        real_import = builtins.__import__

        def block_external_fa(name, *args, **kwargs):
            if name == "flash_attn":
                raise ImportError("no flash_attn")
            return real_import(name, *args, **kwargs)

        with _isolated_modules(mods), patch(
            "builtins.__import__", side_effect=block_external_fa
        ):
            _load_attention_utils()
            plat = self._build_platform_cls(vendor_name="thead", cc=(8, 0))
            backend = plat.get_vit_attn_backend(head_size=72, dtype=torch.bfloat16)
            self.assertEqual(backend, _FakeAttentionBackendEnum.TORCH_SDPA)
            self.assertIs(mm_cls.forward_oot, _FakeMMEncoderAttention.forward_native)

    def test_unsupported_head_size_falls_back_to_sdpa_even_when_fa_available(self):
        mm_cls = type(
            "MMEncoderAttention",
            (_FakeMMEncoderAttention,),
            {"forward_oot": _FakeMMEncoderAttention.forward_native},
        )
        mods = _make_stub_vllm_modules(_FakePlatform("nvidia", "cuda"), mm_cls)
        fa_mod = types.ModuleType("vllm.vllm_flash_attn")
        fa_mod.flash_attn_varlen_func = lambda *a, **kw: "fa_ok"
        mods["vllm.vllm_flash_attn"] = fa_mod

        with _isolated_modules(mods), patch.object(
            _FakeFlashAttnBackend, "head_size_ok", False
        ):
            _load_attention_utils()
            plat = self._build_platform_cls(vendor_name="nvidia", cc=(9, 0))
            backend = plat.get_vit_attn_backend(head_size=512, dtype=torch.bfloat16)
            self.assertEqual(backend, _FakeAttentionBackendEnum.TORCH_SDPA)


if __name__ == "__main__":
    unittest.main()
