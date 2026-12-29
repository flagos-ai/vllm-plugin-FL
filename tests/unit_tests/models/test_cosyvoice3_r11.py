# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""CPU contract tests. Never install GPU dispatchers or import the FL platform."""

import importlib
import runpy
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3] / "vllm_fl/models/cosyvoice3"
batch = runpy.run_path(str(ROOT / "batch.py"))
serving = runpy.run_path(str(ROOT / "r11/serving.py"))


@pytest.fixture
def kernels(monkeypatch):
    # Only parse the JIT definitions. Launching a Triton kernel here is an error.
    triton = ModuleType("triton")
    triton.language = ModuleType("triton.language")
    triton.language.constexpr = object()

    def jit(fn=None, **options):
        return fn if fn is not None else lambda kernel: kernel

    triton.jit = jit
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", triton.language)
    package = ModuleType("cosyvoice_r11_test")
    package.__path__ = [str(ROOT / "r11")]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    try:
        yield lambda module: importlib.import_module(f"{package.__name__}.{module}")
    finally:
        for name in list(sys.modules):
            if name.startswith(package.__name__ + "."):
                del sys.modules[name]


def test_dispatch_schemas(kernels):
    dispatch = kernels("dispatch")
    table = dispatch.kernel_table()
    assert len(dispatch.AUDIO) == 20
    assert not dispatch.AUDIO.intersection(dispatch.requested())
    assert not {"mm", "addmm", "cat"}.intersection(dispatch.requested())
    assert {"_softmax", "exponential_", "equal"} <= dispatch.requested()
    for key, fn in table.items():
        name, _, overload = key.partition(".")
        assert getattr(getattr(torch.ops.aten, name), overload or "default")._schema
        assert callable(fn)
    assert kernels("sampler").filter_logits(None, None, None) is None
    with pytest.raises(ValueError, match="top-k-only"):
        kernels("sampler").filter_logits(None, None, 0.9)


def test_packed_attention_and_mask_scope(kernels, monkeypatch):
    projection = kernels("projection")
    layers = [torch.nn.Linear(4, 4).eval() for _ in range(4)]
    attn = SimpleNamespace(
        to_q=layers[0],
        to_k=layers[1],
        to_v=layers[2],
        heads=2,
        to_out=[layers[3], torch.nn.Dropout().eval()],
    )
    sdpa = projection.masks.ScopedSDPA()
    processor = projection.PackedAttention(attn, sdpa.scaled_dot_product_attention)
    monkeypatch.setattr(
        projection,
        "project",
        lambda x, wb: torch.nn.functional.linear(x, *wb).chunk(3, dim=-1),
    )
    attention_mask = torch.tensor([[[[True, True, False]]]])
    x = torch.ones(1, 3, 4, dtype=torch.float16)
    for layer in layers:
        layer.half()

    @projection.masks.scoped
    @sdpa.bind
    def forward():
        a = processor(attn, x, attention_mask)
        b = processor(attn, x, attention_mask)
        assert sdpa.cache.get().built == 1
        torch.testing.assert_close(a, b)
        return a

    with torch.inference_mode():
        q, k, v = [m(x).view(1, 3, 2, 2).transpose(1, 2) for m in layers[:3]]
        reference = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask
        )
        reference = layers[3](reference.transpose(1, 2).reshape_as(x))
        reference[:, -1] = 0
        torch.testing.assert_close(forward(), reference, atol=2e-3, rtol=2e-3)
        assert sdpa.cache.get() is None
        assert projection.masks._slot.get() is None


def test_thread_launch_state():
    scratch = runpy.run_path(str(ROOT / "r11/tune.py"))["Scratch"]

    class Tuner:
        nargs = scratch("nargs")

    tuner = Tuner()
    tuner.nargs = "main"
    sync = threading.Barrier(2)

    def run(value):
        tuner.nargs = value
        sync.wait(timeout=10)
        return tuner.nargs

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(run, [1, 2])) == [1, 2]
    assert tuner.nargs == "main"


@pytest.mark.parametrize(
    "values,condition",
    [
        ([], "empty"),
        ([0.0, float("nan")], "nonfinite"),
        ([0.7, 0.9], "dc"),
        ([0.0, 0.0], "low_std"),
    ],
)
def test_invalid_utterance_no_retry(values, condition):
    calls = []

    @serving["checked_zero_shot"]
    def generate(stream=False):
        calls.append(stream)
        yield {"tts_speech": torch.tensor([values])}

    with pytest.raises(serving["InvalidUtterance"], match=condition):
        list(generate())
    assert calls == [False]


def test_manifest_and_round(tmp_path):
    manifest = tmp_path / "input.lst"
    (tmp_path / "prompt.wav").touch()
    line = "a|hello|prompt.wav|world\n"
    manifest.write_text(line * 2)
    with pytest.raises(ValueError, match="distinct"):
        batch["read_manifest"](manifest)
    manifest.write_text(line + "b|other|prompt.wav|test\nc|hello|prompt.wav|longer\n")
    rows = batch["read_manifest"](manifest)
    assert rows[0][2] == tmp_path.resolve() / "prompt.wav"

    @serving["checked_zero_shot"]
    def generate(text, prompt, wav, stream=False, speed=1.0, text_frontend=True):
        assert prompt.startswith("You are a helpful assistant.<|endofprompt|>")
        assert not stream and speed == 1.0 and text_frontend
        for _ in range(len(text)):
            yield {"tts_speech": torch.tensor([[0.2, -0.2]])}

    model = SimpleNamespace(inference_zero_shot=generate)

    def collect(*args):
        return batch["collect"](model, *args)

    with ThreadPoolExecutor(2) as pool:
        wall, records = batch["run_round"](pool, rows, 2, collect)
    assert wall > 0
    assert [len(batch["combine"](chunks)) for _, chunks in records] == [10, 8, 12]


def test_peak_request_overlap():
    assert batch["maximum_overlap"]([(1, 4), (2, 3), (3, 7)]) == 2
    with pytest.raises(ValueError, match="1088"):
        batch["check_seedtts_en"](Path("missing"), [])


def test_export_rejects_changed_inputs_and_existing_checkpoint(tmp_path):
    prepare = runpy.run_path(
        str(ROOT.parents[2] / "examples/cosyvoice3_c550_prepare.py")
    )
    cfg = prepare["speech_config"](
        dict(vocab_size=151936, num_hidden_layers=24, rope_theta=1e6, bos_token_id=1)
    )
    assert cfg["vocab_size"] == 6761
    assert not cfg["tie_word_embeddings"]
    assert cfg["layer_types"] == ["full_attention"] * 24
    assert "bos_token_id" not in cfg
    (tmp_path / "model").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        prepare["verify_files"](tmp_path, {"model": "0" * 64})
    (tmp_path / "vllm").mkdir()
    with pytest.raises(FileExistsError):
        prepare["export_model"](tmp_path)


def test_export_maps_speech_tensors():
    prepare = runpy.run_path(
        str(ROOT.parents[2] / "examples/cosyvoice3_c550_prepare.py")
    )
    with torch.device("meta"):
        state = {
            f"llm.model.model.layers.{i}.value": torch.empty(1) for i in range(288)
        }
        state["llm.model.model.norm.weight"] = torch.empty(896)
        state["speech_embedding.weight"] = torch.empty(6761, 896)
        state["llm_decoder.weight"] = torch.empty(6761, 896)
        state["llm.model.lm_head.weight"] = torch.empty(151936, 896)
        output = prepare["speech_weights"](state)
        assert output["model.embed_tokens.weight"].dtype == torch.bfloat16
        assert output["lm_head.weight"].shape == (6761, 896)
        del state["llm.model.model.layers.0.value"]
        with pytest.raises(ValueError, match="Qwen2"):
            prepare["speech_weights"](state)


def test_trace_review_requires_evidence_for_each_id(tmp_path):
    import csv

    tool = runpy.run_path(str(ROOT.parents[2] / "examples/cosyvoice3_r11/capture.py"))
    path = tmp_path / "review.csv"
    tool["review"](path, new=True)
    with pytest.raises(ValueError, match="ID 1"):
        tool["review"](path)
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 77 and rows[39][1] == "aten::_index_put_impl_"
    for row in rows[1:]:
        row[2:] = ["unknown", "No trace in this test"]
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    with pytest.raises(SystemExit) as stop:
        tool["review"](path)
    assert stop.value.code == 1


def test_metric_checks_reject_incomplete_scores(tmp_path):
    tool = runpy.run_path(str(ROOT.parents[2] / "examples/cosyvoice3_r11/quality.py"))
    path = tmp_path / "scores.tsv"
    path.write_text("a\t1\na\t1\n")
    with pytest.raises(ValueError, match="Score rows differ"):
        tool["keyed"](path, ["a", "b"])
    with pytest.raises(ValueError, match="per-sample"):
        tool["reconcile"](1, [0.5, 0.7], 0.000501)
    assert len(tool["GROUPS"]) == 4
    assert (
        sum(t is not None for _, _, refs in tool["GROUPS"].values() for t in refs) == 10
    )


def test_capture_and_load_only_are_disjoint(monkeypatch):
    script = str(ROOT.parents[2] / "examples/cosyvoice3_c550.py")
    monkeypatch.setattr(
        sys, "argv", [script, "--model-dir", "/unused", "--load-only", "--capture"]
    )
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(script, run_name="__main__")
    assert stop.value.code == 2
