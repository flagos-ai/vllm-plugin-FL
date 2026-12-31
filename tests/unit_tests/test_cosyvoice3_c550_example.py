# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import sys

import pytest
import torch

from examples import cosyvoice3_c550_offline_inference as example


@pytest.mark.parametrize(
    "samples,rate,reason",
    [
        ([[0.2, -0.2]], 16000, "24 kHz mono"),
        ([0.2, -0.2], 24000, "24 kHz mono"),
        ([[0.2], [-0.2]], 24000, "24 kHz mono"),
        ([[]], 24000, "empty or non-finite"),
        ([[0.2, float("nan")]], 24000, "empty or non-finite"),
        ([[float("inf"), -0.2]], 24000, "empty or non-finite"),
        ([[0.0001, -0.0001]], 24000, "silent or DC-biased"),
        ([[0.7, 0.8]], 24000, "silent or DC-biased"),
    ],
)
def test_invalid_output(samples, rate, reason):
    with pytest.raises(RuntimeError, match=reason):
        example.validate_audio(torch.tensor(samples), rate)


def test_valid_output():
    example.validate_audio(torch.tensor([[0.2, -0.2]], dtype=torch.float16), 24000)


@pytest.mark.parametrize(
    "case,reason",
    [
        ("missing_model", "--model-dir must contain"),
        ("missing_reference", "--reference-wav must be"),
        ("empty_reference", "must be nonempty"),
        ("empty_text", "must be nonempty"),
        ("overwrite", "must be a new WAV"),
        ("wrong_extension", "must be a new WAV"),
        ("wrong_version", "targets vLLM 0.24.0"),
    ],
)
def test_reject_invalid_cli_before_model_load(
    case, reason, tmp_path, monkeypatch, capsys
):
    if case != "missing_model":
        (tmp_path / "cosyvoice3.yaml").touch()
    reference = tmp_path / "ref.wav"
    if case != "missing_reference":
        reference.touch()
    output = tmp_path / ("out.flac" if case == "wrong_extension" else "out.wav")
    if case == "overwrite":
        output.write_bytes(b"original")
    argv = [
        "example",
        "--model-dir",
        str(tmp_path),
        "--reference-wav",
        str(reference),
        "--reference-text",
        " " if case == "empty_reference" else "prompt",
        "--text",
        " " if case == "empty_text" else "sample",
        "--output",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(example, "version", lambda _: "0.23.0")
    with pytest.raises(SystemExit) as exc:
        example.main()
    assert exc.value.code == 2
    assert reason in capsys.readouterr().err
    if case == "overwrite":
        assert output.read_bytes() == b"original"
    else:
        assert not output.exists()
