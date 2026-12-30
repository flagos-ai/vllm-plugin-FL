# Copyright (c) 2026 BAAI. All rights reserved.
"""Check the C550 example without a model checkpoint or an accelerator."""

import io
import json
import os
import subprocess
from pathlib import Path

import pytest

from examples.qwen3_reranker_metax import rerank


def test_local_profile_overrides_inherited_lists(tmp_path, monkeypatch):
    model = tmp_path / "model directory"
    model.mkdir()
    (model / "config.json").write_text("{}")
    cli = tmp_path / "vllm"
    cli.write_text(
        "#!/bin/sh\n"
        'test -z "$VLLM_FL_FLAGOS_WHITELIST$VLLM_FL_FLAGOS_BLACKLIST_APPEND" || exit 1\n'
        'printf "%s\\n" "$VLLM_PLUGINS" "$USE_FLAGGEMS" "$VLLM_FL_FLAGOS_BLACKLIST" "$@"\n'
    )
    cli.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("VLLM_FL_FLAGOS_WHITELIST", "mm")
    monkeypatch.setenv("VLLM_FL_FLAGOS_BLACKLIST_APPEND", "extra")
    script = Path(rerank.__file__).with_name("serve.sh")
    cmd = ["bash", str(script), str(model)]
    lines = subprocess.check_output(cmd, cwd=tmp_path, text=True).splitlines()
    assert lines[:3] == ["fl", "1", "mm_out,masked_fill,masked_fill_"]
    assert lines[3:5] == ["serve", str(model.resolve())]
    assert lines[lines.index("--runner") + 1] == "pooling"
    assert Path(lines[lines.index("--chat-template") + 1]).is_file()
    overrides = json.loads(lines[lines.index("--hf-overrides") + 1])
    assert overrides["classifier_from_token"] == ["no", "yes"]
    assert overrides["is_original_qwen3_reranker"] is True


@pytest.mark.parametrize("indices", [[1, 0], [0, 0], [1]])
def test_response_matches_original_documents(monkeypatch, indices):
    documents = ["Gravity", "Beijing"]
    results = [{"index": i, "relevance_score": s} for i, s in zip(indices, [0.9, 0.1])]

    def respond(request, timeout):
        assert request.selector == "/rerank"
        assert json.loads(request.data)["documents"] == documents
        return io.BytesIO(json.dumps({"results": results}).encode())

    monkeypatch.setattr(rerank, "urlopen", respond)
    if indices == [1, 0]:
        assert rerank.rerank(8000, "Capital of China?", documents) == results
    else:
        with pytest.raises(ValueError, match="original index"):
            rerank.rerank(8000, "Capital of China?", documents)
