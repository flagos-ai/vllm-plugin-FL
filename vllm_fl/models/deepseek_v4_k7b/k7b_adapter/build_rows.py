# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Cache already-converted rows within a live V1 request. All comparisons are exact."""

import hashlib

ORIGINAL = "0687f0e38bf889cef454a38ee262a5686c1ea459337c42219cb91c900799305f"
PATH = "vllm/v1/worker/gpu_input_batch.py"
PROMPT = "            self.token_ids_cpu[req_index, :num_prompt_tokens] = request.prompt_token_ids"
OUTPUT = "        self.token_ids_cpu[req_index, start_idx:end_idx] = request.output_token_ids"

FUNCTIONS = """
def _ds_cacheable(request):
    return (request.prompt_embeds is None and request.prompt_is_token_ids is None
            and not request.mm_features and request.lora_request is None
            and request.pooling_params is None and not request.prev_num_draft_len
            and request.sampling_params is not None)


def _ds_write_prompt(request, dest):
    ids = request.prompt_token_ids
    if type(ids) is list and 128 <= len(ids) == dest.size and _ds_cacheable(request):
        cached = getattr(request, "_ds_prompt_row", None)
        # Cache an independent list. A changed, resumed or replaced prompt
        # must pass exact equality before we reuse its converted int32 payload.
        if cached is not None and cached[1].dtype == dest.dtype and cached[0] == ids:
            dest[:] = cached[1]
            return
        dest[:] = ids
        request._ds_prompt_row = ids.copy(), dest.copy()
        return
    dest[:] = ids


def _ds_write_output(request, dest):
    ids = request.output_token_ids
    size = len(ids)
    if type(ids) is list and 128 <= size == dest.size and _ds_cacheable(request):
        cached = getattr(request, "_ds_output_row", None)
        if cached is not None:
            prior, row = cached
            n = len(prior)
            if (row.dtype == dest.dtype and n <= size <= row.size
                    and ids[:n] == prior):
                if n < size:
                    extra = ids[n:]
                    row[n:size] = extra
                    prior.extend(extra)
                dest[:] = row[:size]
                return
        # First copy, truncation, replacement or growth across a block boundary.
        dest[:] = ids
        row = np.empty(((size + 255) // 256) * 256, dtype=dest.dtype)
        row[:size] = dest
        request._ds_output_row = ids.copy(), row
        return
    dest[:] = ids
"""


def derive(data, mode):
    if hashlib.sha256(data).hexdigest() != ORIGINAL:
        raise ValueError("Review input batch source before changing this overlay")
    text = data.decode()
    if mode not in (1, 2, 3) or "import numpy as np" not in text:
        raise ValueError("Unsupported runtime")
    if text.count(PROMPT) != 1 or text.count(OUTPUT) != 1:
        raise ValueError("Expected exactly one prompt and output write")
    if mode == 3:
        text = text.replace(
            PROMPT,
            """            if getattr(self, "_ds_rows", 0):
                _ds_write_prompt(request, self.token_ids_cpu[req_index, :num_prompt_tokens])
            else:
    """
            + PROMPT,
        )
        text = text.replace(
            OUTPUT,
            """        if getattr(self, "_ds_rows", 0) == 2:
            _ds_write_output(request, self.token_ids_cpu[req_index, start_idx:end_idx])
        else:
    """
            + OUTPUT,
        )
    else:
        text = text.replace(
            PROMPT,
            "            _ds_write_prompt(request, self.token_ids_cpu[req_index, :num_prompt_tokens])",
        )
    if mode == 2:
        text = text.replace(
            OUTPUT,
            "        _ds_write_output(request, self.token_ids_cpu[req_index, start_idx:end_idx])",
        )
    text += "\n" + FUNCTIONS
    compile(text, PATH, "exec")
    return text.encode()


def runtime(source):
    import hashlib

    def change(file, marker, patched, allowed):
        raw = source[file]
        sha = hashlib.sha256(raw).hexdigest()
        if sha not in allowed or raw.decode().count(marker) != 1:
            raise ValueError(f"Review {file}: {sha}")
        text = raw.decode().replace(marker, patched)
        compile(text, file, "exec")
        source[file] = text.encode()

    key = "    dsv4_static_pp_metadata: bool = False\n"
    change(
        SCHEMA,
        key,
        key + "    dsv4_row_mode: int = 0\n",
        {"7543510d0207cbb13a5fb3d5ada622e8c2adaa5e87e4bd5847b3da7663509c04"},
    )
    key = "        scheduler_output = SchedulerOutput(\n            dsv4_static_pp_metadata=static_pp_header,"
    change(
        SCHED,
        key,
        """        with open(os.environ["DSV4_ROW_MODE_FILE"]) as _ds_fp:
            _ds_mode = int(_ds_fp.read().strip())
        if _ds_mode not in (0, 1, 2):
            raise ValueError("DSV4 row-mode must be 0, 1, or 2")
"""
        + key
        + "\n            dsv4_row_mode=_ds_mode,",
        {
            "e488fc227b806c6b37f711a26fac77b22ba63c5c41d8cc80791b9a9058bff6ca",
            "3a425512d07f18198a889bd9bb21f24ed9e7a4283b00a6be27517da009ec93ea",
            "4919ab188ed55e9d5bbc881daf7dbe54a544b497c392913ff053690dfba11252",
        },
    )
    key = "        # Remove finished requests from the cached states.\n"
    change(
        RUNNER,
        key,
        """        _ds_mode = scheduler_output.dsv4_row_mode
        if getattr(self.input_batch, "_ds_rows", None) != _ds_mode:
            self.input_batch._ds_rows = _ds_mode
            logger.info("DSV4 worker exact row cache mode=%d", _ds_mode)
"""
        + key,
        {"55d9809d088998d50083b137e1ac88b5559f810cada0d2cab352e540ef2ab1b5"},
    )
    return source


SCHEMA = "vllm/v1/core/sched/output.py"
SCHED = "vllm/v1/core/sched/scheduler.py"
RUNNER = "vllm/v1/worker/gpu_model_runner.py"
