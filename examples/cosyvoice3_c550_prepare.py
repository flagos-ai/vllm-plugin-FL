# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Prepare an offline CosyVoice3 X21-onset checkpoint in a MetaX environment.

For a clean Docker build use examples/cosyvoice3_r11/run.sh build.
The helper validates the Python stack and the code for both the archived
environment and the public C550 image. The installed packages differ.

Use --prepare inside the public container to select or create a verified copy.
Use --fetch-model to stage the official 2512 checkpoint in a new directory.
Use --export to create a missing vllm/ from the trusted 2512 checkpoint.
With neither option, only verify inputs. All conversions use CPU.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from importlib import metadata, util
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

BASE = {
    "vllm": "0.28.0+empty",
    "torch": "2.10.0+metax3.8.2.2",
    "torchaudio": "2.4.1+metax3.8.2.2",
    "transformers": "5.17.0",
    "numpy": "2.2.6",
    "flag-gems": "5.5.0.dev0+gc2b27429b",
    "flaggems-vllm": "0.3.0.dev1",
    "flagtree": "0.7.0+metax",
    "mcoplib": "0.4.13+gcdc10b7.maca3.8.2.6.torch2.10",
    "safetensors": "0.8.0",
}
# A public base may include editable forks with the same distribution
# version. Check the Python files that the active interpreter resolves.
OPERATOR_DIGESTS = {
    "flag_gems": "d78d7233baeeaf021aadb7c3038b6aee1ba42192e1cda3f6d375bb2d32515b12",
    "flaggems_vllm": "95356dd0215d264a92f68c8e5694f2c861f51f7a4ab7269dfb10d591bc9b567b",
}
SOURCE_DIGESTS = {
    ".": "6a245b8be0e19ed9bbec957062ab2d8c6e03e628d4ad1245fcc9c880e4584456",
    "third_party/Matcha-TTS": "d3d18fdbd30a6beef535dd8a97a80ae115fe0930459c5deac71c63e40da6d47c",
}
SOURCES = {
    ".": "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc",
    "third_party/Matcha-TTS": "dd9105b34bf2be2230f4aa1e4769fb586a3c824e",
}
CHECKSUMS = {
    "cosyvoice3.yaml": "f5a6b2c6f05139d0f18861a1fe506f751e787026b77c05f7e8fef9f8a4405965",
    "flow.pt": "a6fab32a7825e5b0bc855ddd948f8db9370b0a786fbc249caa4595e95b608e4b",
    "hift.pt": "b279d7641eb97ae55b3b540cfba4f953c26492a2df758328a89a4d007ab87a65",
    "llm.pt": "69f43bd545131c30e98947fb360ea8b4dc9916d8e83dded7757c7ea4f5a24970",
    "CosyVoice-BlankEN/config.json": "168aa1bd401abc3bc262ba15ba4e499627a8b4e006e9d050b47c22de20660185",
    "campplus.onnx": "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73",
    "speech_tokenizer_v3.onnx": "23236a74175dbdda47afc66dbadd5bcb41303c467a57c261cb8539ad9db9208d",
    "CosyVoice-BlankEN/generation_config.json": "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
    "CosyVoice-BlankEN/merges.txt": "ac8ff86a72bee70828fbc1119bc4398c6f3a9a6e490d7b0dbe917be025478bd0",
    "CosyVoice-BlankEN/model.safetensors": "130282af0dfa9fe5840737cc49a0d339d06075f83c5a315c3372c9a0740d0b96",
    "CosyVoice-BlankEN/tokenizer_config.json": "482bd979881423375ca5414e4e0d94cd7c5349dbb17fffd46b4d36d71e62a1bc",
    "CosyVoice-BlankEN/vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
EXPORTED = {
    "config.json": "aa4bea08c646872576ca36c0ae52b0ac635e011d4a98549e13a609cf1c4712bb",
    "model.safetensors": "87ec2da9eb953660a191e745563efc536fbdbdd08324c0f2bc6d02e004d6140e",
}
PUBLIC_FILES = {
    **CHECKSUMS,
    "configuration.json": "c502b6328c67638b401df8dd05de89e9e8d1cff9cd0ada10dfbdbe13556c20de",
}
MODEL_URL = (
    "https://www.modelscope.cn/models/FunAudioLLM/Fun-CosyVoice3-0.5B-2512/resolve/"
    "9f9c56f2514700ef79d64fd0afb693e0d672373b/"
)


def fetch_model(root):
    """Fetch only the files needed by R11. No training, RL or TensorRT weights."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    if root.exists() or root.is_symlink():
        raise FileExistsError("Refusing to replace an existing model directory")
    with TemporaryDirectory(dir=root.parent) as work:
        stage = Path(work) / "checkpoint"
        (stage / "CosyVoice-BlankEN").mkdir(parents=True)

        def fetch(name):
            target = stage / name
            subprocess.run(
                [
                    "curl",
                    "-q",
                    "--proto",
                    "=https",
                    "--retry",
                    "2",
                    "--connect-timeout",
                    "30",
                    "--speed-limit",
                    "8192",
                    "--speed-time",
                    "60",
                    "-fsSL",
                    "--output",
                    str(target),
                    MODEL_URL + name,
                ],
                check=True,
            )
            verify_files(stage, {name: PUBLIC_FILES[name]})
            print(f"Verified {name}", flush=True)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch, PUBLIC_FILES))
        if root.exists() or root.is_symlink():
            raise FileExistsError(root)
        stage.rename(root)


def verify_files(root, entries):
    for name, expected in entries.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing or broken file: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 22), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path}: {digest.hexdigest()}")


def python_digest(root, *, operators=False):
    digest = hashlib.sha256()
    paths = root.rglob("*.py")
    ordered = sorted(paths, key=lambda p: p.as_posix()) if operators else sorted(paths)
    for path in ordered:
        relative = path.relative_to(root).as_posix()
        if operators and relative == "_version.py":
            continue  # generated by setuptools-scm, validated as distribution metadata
        if relative.startswith("third_party/Matcha-TTS/"):
            continue
        digest.update(
            relative.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest()
        )
    return digest.hexdigest()


def check_environment(source):
    lock = Path(__file__).resolve().parents[1] / "requirements/cosyvoice3-metax.txt"
    public = os.environ.get("CV3_PUBLIC_RELEASE") == "1"
    versions = dict(BASE)
    requirements = lock.read_text().splitlines()
    if public:
        requirements += lock.with_name("cosyvoice3-public.txt").read_text().splitlines()
    for row in requirements:
        if row and not row.startswith("#"):
            name, version = row.split("==")
            versions[name] = version
    bad = []
    if sys.version_info[:3] != (3, 12, 11):
        bad.append("Python 3.12.11")
    for name, expected in versions.items():
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual = "missing"
        if actual != expected:
            bad.append(f"{name}=={expected} (found {actual})")
    if bad:
        raise RuntimeError("Expected R11 runtime: " + ", ".join(bad))
    compiler = util.find_spec("triton")
    if compiler is None or not compiler.origin:
        raise RuntimeError("Missing Triton compiler")
    root = Path(compiler.origin).parent.resolve()
    expected_path = metadata.distribution("flagtree").locate_file("triton").resolve()
    if root != expected_path or (public and not root.is_relative_to(sys.prefix)):
        raise RuntimeError("Expected the FlagTree compiler in the active environment")
    verify_files(
        root,
        {
            "_C/metaxTritonPlugin.so": "5e88a8bee5ade9caabda73170f3a1db0d899d2bd674be2d6a2756c6cbdd3e0f8"
        },
    )
    for package, expected in OPERATOR_DIGESTS.items():
        spec = util.find_spec(package)
        if spec is None or not spec.origin:
            raise RuntimeError(f"Missing operator module {package}")
        if python_digest(Path(spec.origin).parent, operators=True) != expected:
            raise RuntimeError(f"Unexpected sources for {package}")
    for subdir, rev in SOURCES.items():
        if python_digest(source / subdir) != SOURCE_DIGESTS[subdir]:
            raise RuntimeError(
                f"Expected unchanged Python sources from {subdir} at {rev}"
            )
    print(
        "Verified public C550 environment"
        if public
        else "Verified archived C550 environment"
    )


def speech_config(base):
    # Replace the text tokens and generation defaults with the speech vocabulary.
    cfg = dict(base)
    for key in ("bos_token_id", "eos_token_id", "torch_dtype"):
        cfg.pop(key, None)
    cfg.update(
        vocab_size=6761,
        tie_word_embeddings=False,
        dtype="bfloat16",
        use_bias=False,
        sliding_window=None,
        layer_types=["full_attention"] * cfg["num_hidden_layers"],
        pad_token_id=None,
        transformers_version=BASE["transformers"],
        rope_parameters={"rope_type": "default", "rope_theta": cfg.pop("rope_theta")},
    )
    return cfg


def speech_weights(source):
    import torch

    weights = {
        key.removeprefix("llm.model."): value
        for key, value in source.items()
        if key.startswith("llm.model.model.layers.")
    }
    weights["model.norm.weight"] = source["llm.model.model.norm.weight"]
    weights["model.embed_tokens.weight"] = source["speech_embedding.weight"]
    weights["lm_head.weight"] = source["llm_decoder.weight"]
    for key in ("model.embed_tokens.weight", "lm_head.weight"):
        if tuple(weights[key].shape) != (6761, 896):
            raise ValueError(f"Unexpected speech tensor {key}")
    if len(weights) != 291:
        raise ValueError(
            "Expected all 24 Qwen2 layers plus final norm and speech heads"
        )
    return {
        key: value.to(torch.bfloat16).contiguous() for key, value in weights.items()
    }


def export_model(root):
    target = root / "vllm"
    if target.exists() or target.is_symlink():
        raise FileExistsError("Refusing to replace an existing vllm/ export")
    import torch
    from safetensors.torch import save_file

    base = json.loads((root / "CosyVoice-BlankEN/config.json").read_text())
    source = torch.load(
        root / "llm.pt", weights_only=True, map_location="cpu", mmap=True
    )
    # Publish only after both files match the known speech export byte-for-byte.
    with TemporaryDirectory(dir=root) as work:
        stage = Path(work) / "speech"
        stage.mkdir()
        (stage / "config.json").write_text(
            json.dumps(speech_config(base), indent=2, sort_keys=True) + "\n"
        )
        save_file(
            speech_weights(source),
            str(stage / "model.safetensors"),
            metadata={"format": "pt"},
        )
        verify_files(stage, EXPORTED)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        stage.rename(target)


def _select_checkpoint(model, work, mounted):
    # Never use an old marker as an instruction to read an arbitrary directory.
    copies = sorted(
        p for p in work.glob("model-*") if re.fullmatch(r"model-[a-z0-9_]{8}", p.name)
    )
    originals = None
    copy_export = False
    invalid = None
    for path in dict.fromkeys([model, *copies, work / "model"]):
        try:
            if path.is_symlink():
                raise ValueError(f"Use a real directory in place of {path}")
            if not path.exists() and (path == mounted or path != model):
                continue
            if not any(path.iterdir()):
                continue
            verify_files(path, CHECKSUMS)
        except (OSError, ValueError) as exc:
            invalid = ValueError(
                f"{exc}. Mount a complete 2512 checkpoint or use an empty "
                "/model and fresh /work for the official download."
            )
            if path == model:
                raise invalid from exc
            print(f"Skipping incomplete copy: {exc}", file=sys.stderr)
            continue
        try:
            verify_files(path / "vllm", EXPORTED)
        except (OSError, ValueError) as exc:
            if (path / "vllm").exists() or (path / "vllm").is_symlink():
                print(f"Cannot reuse speech export: {exc}", file=sys.stderr)
            if originals is None:
                originals = path
        else:
            if path == mounted or path in copies:
                return path
            # A valid custom MODEL_DIR or legacy /work/model needs a canonical
            # path shared by the inference and scoring containers.
            originals, copy_export = path, True
    if originals is None and invalid is not None:
        raise invalid
    return _new_checkpoint(work, originals, copy_export=copy_export)


def _new_checkpoint(work, originals, *, copy_export=False):
    with TemporaryDirectory(dir=work) as tmp:
        stage = Path(tmp) / "checkpoint"
        if originals is None:
            print("Downloading the pinned Fun-CosyVoice3-0.5B-2512 checkpoint")
            fetch_model(stage)
        else:
            files = list(CHECKSUMS)
            if copy_export:
                files.extend(f"vllm/{name}" for name in EXPORTED)
            for name in files:
                (stage / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(originals / name, stage / name)
            verify_files(stage, CHECKSUMS)
        if not copy_export:
            print("Exporting the 2512 speech model on CPU", flush=True)
            export_model(stage)
        verify_files(stage / "vllm", EXPORTED)
        stage.chmod(0o700)
        target = Path(mkdtemp(prefix="model-", dir=work))
        stage.replace(target)
        return target


def prepare_model(model, source, work=Path("/work"), mounted=Path("/model")):
    results = work / "results"
    if results.is_symlink():
        raise ValueError("Mount a writable /work with a real results directory")
    results.mkdir(parents=True, exist_ok=True)
    marker = results / "verified-model-dir"
    marker.unlink(missing_ok=True)
    check_environment(source)
    root = _select_checkpoint(model, work, mounted)
    with TemporaryDirectory(dir=results) as tmp:
        record = Path(tmp) / marker.name
        record.write_text(f"{root}\n")
        record.replace(marker)
    print(f"Verified MODEL_DIR={root}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=os.environ.get("COSYVOICE_ROOT"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--export", action="store_true")
    mode.add_argument("--fetch-model", action="store_true")
    args = parser.parse_args()
    if args.fetch_model:
        fetch_model(args.model_dir)
        return
    if not args.source:
        parser.error("Set COSYVOICE_ROOT or supply --source")
    if args.prepare:
        prepare_model(args.model_dir, args.source)
    else:
        check_environment(args.source)
        root = args.model_dir.resolve(strict=True)
        verify_files(root, CHECKSUMS)
        if args.export:
            export_model(root)
        verify_files(root / "vllm", EXPORTED)
    print("CosyVoice3 R11 runtime, source revisions and checkpoint verified")


if __name__ == "__main__":
    main()
