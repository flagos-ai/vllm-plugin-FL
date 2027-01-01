# SPDX-License-Identifier: Apache-2.0
"""Check that a selector cannot keep the previous scoring tile alive."""

import runpy
import sys
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SOURCE = (
    Path(__file__).resolve().parents[3] / "vllm_fl/models/hy4/compact915_indexer.py"
)


class _Tile:
    """Shape and slicing only. No tensors, score data or allocator required."""

    device = "test"

    def __init__(self, shape):
        self.shape = shape

    def stride(self):
        return self.shape[1], 1

    def __getitem__(self, key):
        if isinstance(key, slice):
            return _Tile((key.stop - key.start, self.shape[1]))
        return self

    def copy_(self, other):
        pass


class TestPrefillLifetime(unittest.TestCase):
    def check_release(self, columns, rows, chunks):
        references = []

        def allocate(shape, **kwargs):
            if references:
                self.assertIsNone(references[-1](), "previous logits still referenced")
            return _Tile(shape)

        def select(logits, *args, **kwargs):
            references.append(weakref.ref(logits))

        torch = SimpleNamespace(
            nn=SimpleNamespace(Module=object), empty=allocate, float32="fp32"
        )
        deps = {
            "torch": torch,
            "vllm": SimpleNamespace(envs=None),
            "vllm.forward_context": SimpleNamespace(get_forward_context=None),
            "hy4.compact915": SimpleNamespace(final_enabled=None),
            "vllm_fl.dispatch.capabilities": SimpleNamespace(
                get_flaggems_vllm_operator=None
            ),
            "vllm_fl.utils": SimpleNamespace(use_flaggems_op=None),
        }
        with patch.dict(sys.modules, deps):
            mod = runpy.run_path(str(SOURCE), run_name="hy4.compact915_indexer")

        def score(q, weights, keys, starts, ends, count, first):
            return allocate((q.shape[0], count))

        q = _Tile((rows * chunks, 128))
        indexer = SimpleNamespace(
            max_length=66560,
            max_gather=133120,
            budget=1024**3,
            _gather_window=lambda *args: None,
            _score_window=score,
            prefill_topk=select,
            prefill_masks_negative_infinity=True,
            output=q,
        )
        metadata = SimpleNamespace(
            chunks=[
                SimpleNamespace(
                    token_start=i * rows,
                    token_end=(i + 1) * rows,
                    total_seq_lens=columns,
                    cu_seqlen_ks=range(rows),
                    cu_seqlen_ke=range(rows),
                )
                for i in range(chunks)
            ]
        )
        mod["Compact915Indexer"]._prefill(indexer, None, metadata, q, q)
        self.assertGreaterEqual(len(references), 2)
        self.assertIsNone(references[-1]())

    def test_whole_window_row_tiles(self):
        self.check_release(columns=66560, rows=2048, chunks=1)

    def test_packed_window_row_tiles(self):
        self.check_release(columns=133120, rows=2048, chunks=1)

    def test_separate_chunks(self):
        self.check_release(columns=4096, rows=1024, chunks=2)


if __name__ == "__main__":
    unittest.main()
