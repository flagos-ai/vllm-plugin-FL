# Copyright (c) 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.mark.parametrize("staged", [False, True])
def test_kunlunxin_replaces_v2_graph_capture_alias(monkeypatch, staged):
    from vllm.v1.worker.gpu import cudagraph_utils

    from vllm_fl.dispatch.backends.vendor.kunlunxin.patch import patch_v2_graph_capture
    from vllm_fl.worker.graph_capture import device_graph_capture

    original = cudagraph_utils.graph_capture
    monkeypatch.setattr(cudagraph_utils, "graph_capture", original)
    replacements = [] if staged else None
    patch_v2_graph_capture(replacements)
    if staged:
        assert cudagraph_utils.graph_capture is original
        assert replacements == [
            (cudagraph_utils, "graph_capture", original, device_graph_capture, True)
        ]
    else:
        assert cudagraph_utils.graph_capture is device_graph_capture
