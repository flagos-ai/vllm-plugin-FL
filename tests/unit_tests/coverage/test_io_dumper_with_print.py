# Copyright (c) 2026 BAAI. All rights reserved.

"""Console-printing contracts for the IO dumper's with_print mode.

The ``with_print`` toggle of vllm_fl/dispatch/io_dumper.py mirrors the
file dump onto the console: ``dump_before`` formats the inputs and
pushes a thread-local pairing, ``dump_after`` pops it and logs a
consolidated INPUTS+OUTPUTS block (or an outputs-only line when the
pairing is missing, e.g. after ``dump_cleanup``), and the step summary
prints once per advancing step. The env-var and YAML spellings of the
toggle, plus the print-only mode that skips file I/O entirely, are
pinned alongside.
"""

import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from io import StringIO

import pytest
import torch

from vllm_fl.dispatch import io_dumper
from vllm_fl.dispatch.io_common import advance_step, reset_step
from vllm_fl.dispatch.io_dumper import (
    disable_io_dump,
    dump_after,
    dump_before,
    dump_cleanup,
    enable_io_dump,
    init_io_dump_from_env,
)


@pytest.fixture(params=[True, False], ids=["propagated", "nonpropagated"])
def capture_print_log(request, monkeypatch):
    """Capture the print logger directly, even when propagation is disabled."""
    logger = logging.getLogger("vllm_fl.dispatch.io_print")
    monkeypatch.setattr(logging.getLogger("vllm_fl"), "propagate", request.param)
    monkeypatch.setattr(logger, "propagate", request.param)

    @contextmanager
    def capture():
        with StringIO() as stream:
            handler = logging.StreamHandler(stream)
            previous_level = logger.level
            logger.setLevel(logging.INFO)
            logger.addHandler(handler)
            try:
                yield stream
            finally:
                logger.removeHandler(handler)
                logger.setLevel(previous_level)
                handler.close()

    return capture


@pytest.fixture
def dump_dir():
    """Create a temporary directory for dump files."""
    d = tempfile.mkdtemp(prefix="vllm_fl_print_test_")
    yield d
    shutil.rmtree(d, ignore_errors=True)


class TestWithPrintPairing:
    """Pairing contracts between ``dump_before`` and ``dump_after``.

    All tensors are allocated before ``enable_io_dump`` so that the
    TorchDispatchMode console print does not log the tensor-allocation
    aten ops themselves into the capture window under assertion.
    """

    def setup_method(self):
        reset_step()
        disable_io_dump()

    def teardown_method(self):
        disable_io_dump()
        reset_step()
        io_dumper._print_pairing.stack = {}

    def test_combined_inputs_outputs_block(self, dump_dir, capture_print_log):
        module = torch.nn.Linear(4, 3)
        tensor = torch.zeros(2)
        result = torch.ones(2)
        enable_io_dump(dump_dir, with_metas=True, with_print=True)

        dump_before("print_op", (module, tensor), {"epsilon": 1e-6})
        with capture_print_log() as stream:
            dump_after("print_op", (module, tensor), result)
            log_text = stream.getvalue()

        assert "[IO_PRINT]" in log_text
        assert "INPUTS:" in log_text
        assert "OUTPUTS:" in log_text
        # The module argument is skipped by the print formatter.
        assert "arg[0]" not in log_text
        assert "arg[1]" in log_text
        assert "epsilon" in log_text

    def test_outputs_only_when_pairing_is_missing(self, dump_dir, capture_print_log):
        tensor = torch.zeros(2)
        result = torch.ones(2)
        enable_io_dump(dump_dir, with_metas=True, with_print=True)

        with capture_print_log() as stream:
            dump_after("orphan_op", (tensor,), result)
            log_text = stream.getvalue()

        assert "[IO_PRINT]" in log_text
        assert "OUTPUTS:" in log_text
        assert "INPUTS:" not in log_text

    def test_dump_cleanup_pops_print_pairing(self, dump_dir, capture_print_log):
        tensor = torch.zeros(2)
        result = torch.ones(2)
        enable_io_dump(dump_dir, with_metas=True, with_print=True)

        dump_before("cleanup_op", (tensor,), {})
        dump_cleanup("cleanup_op")
        stack = getattr(io_dumper._print_pairing, "stack", {})
        assert not stack.get("cleanup_op")

        # With the pairing consumed, the fallback outputs-only path runs.
        with capture_print_log() as stream:
            dump_after("cleanup_op", (tensor,), result)
            log_text = stream.getvalue()
        assert "[IO_PRINT]" in log_text
        assert "INPUTS:" not in log_text

    def test_step_summary_prints_once_per_step(self, dump_dir, capture_print_log):
        tensor = torch.zeros(2)
        enable_io_dump(dump_dir, with_metas=True, with_print=True)
        dump_before("summary_op", (tensor,), {})
        dump_after("summary_op", (tensor,), tensor)

        with capture_print_log() as stream:
            advance_step()
            log_text = stream.getvalue()

        assert "[IO_PRINT]" in log_text
        assert "Step summary" in log_text
        assert "summary_op" in log_text


class TestWithPrintConfiguration:
    def teardown_method(self):
        io_dumper.disable_io_dump()
        os.environ.pop("VLLM_FL_IO_DUMP", None)
        os.environ.pop("VLLM_FL_IO_DUMP_WITH_PRINT", None)
        os.environ.pop("VLLM_FL_CONFIG", None)

    def test_env_var_enables_and_disables_print(self, dump_dir):
        # ``init_io_dump_from_env`` short-circuits while already enabled,
        # so each phase is isolated with a disable in between.
        with pytest.MonkeyPatch.context() as env:
            env.setenv("VLLM_FL_IO_DUMP", dump_dir)
            env.setenv("VLLM_FL_IO_DUMP_WITH_PRINT", "1")
            init_io_dump_from_env(True)
            assert io_dumper._print_enabled is True
            disable_io_dump()

        with pytest.MonkeyPatch.context() as env:
            env.setenv("VLLM_FL_IO_DUMP", dump_dir)
            env.setenv("VLLM_FL_IO_DUMP_WITH_PRINT", "0")
            init_io_dump_from_env(True)
            assert io_dumper._print_enabled is False
            disable_io_dump()

    def test_yaml_with_print_section(self, dump_dir):
        cfg_content = f"""
io_dump:
  dir: {dump_dir}
  with_print: true
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as handle:
            handle.write(cfg_content)
            cfg_path = handle.name

        try:
            os.environ.pop("VLLM_FL_IO_DUMP", None)
            with pytest.MonkeyPatch.context() as env:
                env.setenv("VLLM_FL_CONFIG", cfg_path)
                init_io_dump_from_env(True)
            assert io_dumper._print_enabled is True
        finally:
            os.unlink(cfg_path)

    def test_print_only_mode_skips_file_io(self, monkeypatch, capture_print_log):
        monkeypatch.delenv("VLLM_FL_IO_DUMP", raising=False)
        tensor = torch.zeros(2)
        enable_io_dump(with_metas=True, with_print=True)

        assert io_dumper._print_enabled is True
        assert io_dumper._dump_dir == ""

        dump_before("print_only_op", (tensor,), {})
        with capture_print_log() as stream:
            dump_after("print_only_op", (tensor,), tensor)
            log_text = stream.getvalue()

        # Console logging still runs without any file dump directory.
        assert "[IO_PRINT]" in log_text
        assert "INPUTS:" in log_text
