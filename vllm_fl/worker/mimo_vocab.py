# SPDX-License-Identifier: Apache-2.0
"""MiMo TP8 text embedding only. No global patch, no catch-and-replay."""
from hashlib import sha256
from pathlib import Path
from types import MethodType
from threading import RLock
import inspect

from .vocab_mask import mask_parallel_embeddings_

_lock = RLock()
_VLLM_SHA = "90bc72a4758c44fd631dda30a5e8695369bf6e3fe5e1d9b7edc80356abfcd110"


def _forward(self, input_):
    import torch
    from vllm.model_executor.layers import vocab_parallel_embedding as vocab

    if (input_.ndim != 1 or not input_.is_cuda or self.tp_size != 8
            or torch.compiler.is_compiling()
            or not 0 < input_.numel() <= 16384
            or torch.cuda.is_current_stream_capturing()):
        return vocab.VocabParallelEmbedding.forward(self, input_)
    s = self.shard_indices
    ids, mask = vocab.get_masked_input_and_mask(
        input_, s.org_vocab_start_index, s.org_vocab_end_index, s.num_org_vocab_padding,
        s.added_vocab_start_index, s.added_vocab_end_index)
    out = self.quant_method.embedding(self, ids.long())
    mask_parallel_embeddings_(out, mask)
    return vocab.tensor_model_parallel_all_reduce(out)


def _bind(model, cls):
    with _lock:
        targets = [m for name,m in model.named_modules()
                   if name.split(".")[-1] == "embed_tokens" and type(m) is cls
                   and m.tp_size == 8 and m.embedding_dim == 4096]
        if len(targets) != 1:
            raise RuntimeError("ambiguous text embedding")
        m, = targets
        if getattr(m.forward, "__func__", None) is _forward:
            return False
        if "forward" in vars(m) or getattr(m.forward, "__func__", None) is not cls.forward:
            raise RuntimeError("embedding instance already overridden")
        m.forward = MethodType(_forward, m)
        return True


def bind_text_embedding(model):
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
    if sha256(Path(inspect.getfile(VocabParallelEmbedding)).read_bytes()).hexdigest() != _VLLM_SHA:
        raise RuntimeError("unreviewed embedding implementation")
    return _bind(model,VocabParallelEmbedding)
