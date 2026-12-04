"""Load the validated BI-V150 profile from the FL plugin, before FL imports.

The profile changes implementation defaults only. It does not rewrite argv,
explicit vLLM configuration, model files, evaluation inputs, or client requests.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import site
import sys
import tempfile
from urllib.parse import unquote, urlparse

_ENTRY_SUFFIX = "/prefill_Qbase2_reciprocal_model/hooks/sitecustomize.py"
_ACTIVE = "VLLM_FL_TIANSHU_R14_ACTIVE"
_ROOT = "VLLM_FL_TIANSHU_RUNTIME_ROOT"
_SOURCE = "VLLM_FL_TIANSHU_SOURCE_ROOT"
_PROFILE = Path(__file__).with_name("r14_defaults.json")
_THREADPOOL_LIMIT = None
_INSTALLED = False


def _is_serving_process() -> bool:
    # CLI clients (including "vllm bench serve") retain their ordinary behavior.
    # Spawned server children inherit the active marker from their parent.
    return os.environ.get(_ACTIVE) == "1" or (
        len(sys.argv) > 1
        and sys.argv[1] == "serve"
        and Path(sys.argv[0]).name in ("vllm", "main.py", "__main__.py")
    )


def _is_corex() -> bool:
    # Package metadata is sufficient; never initialize a CUDA device to select
    # startup behavior, and never enable this profile for another vendor.
    try:
        return "+corex." in importlib.metadata.version("torch").lower()
    except importlib.metadata.PackageNotFoundError:
        return False


def _legacy_hooks_present() -> bool:
    for finder in sys.meta_path:
        method = getattr(type(finder), "find_spec", None)
        namespace = getattr(method, "__globals__", {})
        if str(namespace.get("__file__", "")).endswith(_ENTRY_SUFFIX):
            return True
    return False


def _source_root() -> Path:
    candidates = []
    if os.environ.get(_SOURCE):
        candidates.append(Path(os.environ[_SOURCE]))
    candidates.append(Path(__file__).resolve().parents[2])
    try:
        direct = importlib.metadata.distribution("vllm-plugin-fl").read_text(
            "direct_url.json"
        )
        url = urlparse(json.loads(direct or "{}").get("url", ""))
        if url.scheme == "file" and url.netloc in ("", "localhost"):
            candidates.append(Path(unquote(url.path)))
    except (importlib.metadata.PackageNotFoundError, ValueError, OSError):
        pass
    candidates.append(Path("/workspace/vllm-plugin-FL"))
    for candidate in candidates:
        candidate = candidate.resolve()
        if (candidate / "pyproject.toml").is_file() and (candidate / ("vllm_fl/tianshu/runtime" + _ENTRY_SUFFIX)).is_file():
            return candidate
    raise RuntimeError(
        "The BI-V150 profile requires the submitted vllm-plugin-FL source "
        "tree, including its validated runtime implementations."
    )


def _record(root: Path, source: Path, *, inherited_hooks: bool) -> None:
    directory = root / "framework_defaults"
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "enabled": True,
        "profile": "tianshu-r14-20261101",
        "pid": os.getpid(),
        "source_root": str(source),
        "runtime_root": str(root),
        "entry": str(source / ("vllm_fl/tianshu/runtime" + _ENTRY_SUFFIX)),
        "inherited_legacy_hooks": inherited_hooks,
        "official_argv_not_rewritten": list(sys.argv),
        "configured_profile_variables": len(json.loads(_PROFILE.read_text())),
    }
    (directory / f"bootstrap_{os.getpid()}.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )


def install_defaults() -> bool:
    """Enable the same r14 hooks for a CoreX serving process, once per process."""
    global _THREADPOOL_LIMIT, _INSTALLED
    if _INSTALLED:
        return True
    if os.environ.get("VLLM_FL_TIANSHU_DEFAULTS", "1") == "0":
        return False
    selected = os.environ.get("VLLM_PLUGINS")
    if selected is not None and "fl" not in selected.split(","):
        return False
    if not _is_serving_process() or not _is_corex():
        return False

    # Explicit legacy launchers already installed the validated chain at Python
    # startup. Preserve their control/candidate modes and avoid wrapping twice.
    if _legacy_hooks_present():
        if os.environ.get(_ACTIVE) == "1":
            _record(
                Path(os.environ[_ROOT]), Path(os.environ[_SOURCE]),
                inherited_hooks=True,
            )
        _INSTALLED = True
        return True

    source = _source_root()
    if os.environ.get(_ACTIVE) == "1":
        root = Path(os.environ[_ROOT])
        root.mkdir(parents=True, exist_ok=True)
    else:
        root = Path(tempfile.mkdtemp(prefix="vllm-fl-tianshu-r14-", dir="/dev/shm"))

    from .resources import verify_release_sources
    verify_release_sources(source)
    profile = json.loads(_PROFILE.read_text())
    assert len(profile) == 94
    gems = Path(os.environ.get("VLLM_FL_TIANSHU_GEMS_SOURCE_ROOT", str(source.parent / "FlagGems"))).resolve()
    values = {
        key: value.replace("{runtime_root}", str(root)).replace(
            "{source_root}", str(source)
        ).replace("{gems_root}", str(gems))
        for key, value in profile.items()
    }
    reference = gems / "src"
    if not (reference / "flag_gems/__init__.py").is_file():
        raise RuntimeError(
            f"Missing validated FlagGems v5.3.5 runtime sources: {reference}"
        )
    if "flag_gems" in sys.modules:
        actual = Path(sys.modules["flag_gems"].__file__).resolve()
        expected = (reference / "flag_gems/__init__.py").resolve()
        if actual != expected:
            raise RuntimeError(
                "FlagGems was imported before the BI-V150 profile. "
                f"Expected {expected}, found {actual}."
            )

    for key, value in values.items():
        if key != "PYTHONPATH":
            os.environ.setdefault(key, value)
    for key, value in {
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }.items():
        os.environ[key] = value
    sys.dont_write_bytecode = True
    os.environ.setdefault("VLLM_FL_TIANSHU_GEMS_SOURCE_ROOT", str(gems))
    os.environ.setdefault(_SOURCE, str(source))
    os.environ.setdefault(_ROOT, str(root))
    os.environ[_ACTIVE] = "1"

    # Changing PYTHONPATH alone cannot affect this already running interpreter.
    # Update both paths here; spawned children get the original early hook
    # mechanism automatically, so their initialization order is unchanged.
    paths = values["PYTHONPATH"].split(os.pathsep)
    standard = {str(Path(path).resolve()) for path in site.getsitepackages()}
    inherited = [
        path for path in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if path and str(Path(path).resolve()) not in standard
    ]
    os.environ["PYTHONPATH"] = os.pathsep.join(
        dict.fromkeys(path for path in paths + inherited if path)
    )
    for path in reversed(paths):
        if path not in sys.path:
            sys.path.insert(0, path)

    # vLLM imports torch before resolving platform entry points. Apply the same
    # CPU thread limits to already loaded libraries; children receive them early.
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    if "numpy" in sys.modules:
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:
            pass
        else:
            _THREADPOOL_LIMIT = threadpool_limits(
                limits=int(os.environ["OPENBLAS_NUM_THREADS"]), user_api="blas"
            )

    runpy.run_path(str(source / ("vllm_fl/tianshu/runtime" + _ENTRY_SUFFIX)))
    if not _legacy_hooks_present():
        raise RuntimeError("The validated BI-V150 hook chain was not installed")
    _record(root, source, inherited_hooks=False)
    _INSTALLED = True
    return True
