#!/usr/bin/env python3
# Copyright (c) 2025 BAAI. All rights reserved.

"""
Unified Python test entry point — replaces shell-script orchestration.

Wraps ``pytest`` with platform-aware configuration: tolerance injection,
gold-value comparison, environment setup, and structured reporting.

Usage::

    # Run all tests for a platform/device
    python tests/run.py --platform cuda --device a100

    # Run only functional tests (ops, compilation, distributed)
    python tests/run.py --platform cuda --device a100 --scope functional

    # Run only E2E tests (including adaptation Gate — require model files)
    python tests/run.py --platform cuda --device a100 --scope e2e

    # Run only unit tests
    python tests/run.py --platform ascend --device 910b --scope unit

    # Run only supplementary coverage tests (idle-time/weekend runs;
    # collected from tests/unit_tests/coverage/)
    python tests/run.py --platform cuda --device a100 --scope supplementary

    # Run a specific E2E test case
    python tests/run.py --platform cuda --device a100 \\
        --scope e2e --task inference --model qwen3 --case 4b_tp2

    # Dry-run — show what would be executed
    python tests/run.py --platform cuda --device a100 --dry-run

    # Save current outputs as gold values
    python tests/run.py --platform cuda --device a100 --save-gold
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Ensure repo root is on sys.path so ``tests.*`` imports work
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from tests.utils.cleanup import RUN_ID_ENV, device_cleanup, wait_for_memory
from tests.utils.device_scheduler import DeviceScheduler
from tests.utils.device_utils import get_device_count, get_visible_device_env_var
from tests.utils.model_config import ModelConfig
from tests.utils.platform_config import PlatformConfig
from tests.utils.report import TestReport, TestResult

_MODEL_E2E_TASKS = ("inference", "serving", "adaptation_gate")

# ---------------------------------------------------------------------------
# Test case descriptor
# ---------------------------------------------------------------------------


@dataclass
class TestCase:
    """A single test invocation to be run via pytest."""

    name: str
    pytest_path: str
    task: str = ""
    model: str = ""
    case: str = ""
    extra_args: list[str] = field(default_factory=list)
    extra_env: dict[str, str] = field(default_factory=dict)
    # Total devices this case occupies (tensor_parallel_size * pipeline_parallel_size).
    # 0 = does not use DeviceScheduler (unit tests, functional tests via xdist).
    # >0 = DeviceScheduler allocates this many contiguous slots before running.
    num_devices: int = 0


# ---------------------------------------------------------------------------
# TestRunner
# ---------------------------------------------------------------------------


class TestRunner:
    """Platform-aware test runner that delegates to pytest.

    Responsibilities:
    - Load platform config and apply env defaults
    - Discover test cases from platform YAML (functional) or filesystem (unit)
    - Build and execute pytest commands
    - Collect results into a structured report
    """

    def __init__(
        self,
        platform: str,
        device: str | None = None,
        scope: str = "all",
        stage: str = "nightly",
        task: str | None = None,
        model: str | None = None,
        case: str | None = None,
        cases: list[dict] | None = None,
        dry_run: bool = False,
        save_gold: bool = False,
        output_dir: str = ".",
        extra_pytest_args: list[str] | None = None,
    ):
        self.config = PlatformConfig.load(platform, device)
        self.scope = scope
        self.stage = stage
        self.task = task
        self.model = model
        self.case = case
        self.cases = cases  # explicit [{model, case}] allow-list from CI matrix
        self.dry_run = dry_run
        self.save_gold = save_gold
        self.output_dir = Path(output_dir)
        self.extra_pytest_args = extra_pytest_args or []

        self.report = TestReport(
            platform=self.config.platform,
            device=self.config.device,
        )

    def run(self) -> int:
        """Discover and run tests, return 0 if all passed."""
        # Apply platform environment defaults
        self.config.apply_env_defaults()
        if self.config.platform == "kunlunxin":
            os.environ.pop("VLLM_FL_FLAGOS_WHITELIST", None)
            os.environ.pop("BASH_ENV", None)
            print("[run] Kunlunxin: FlagGems whitelist is unset in test processes.")

        # Inject platform info as env vars for conftest.py to read
        os.environ["FL_TEST_PLATFORM"] = self.config.platform
        os.environ["FL_TEST_DEVICE"] = self.config.device
        # Tag every subprocess (and the vllm workers it spawns) with this
        # run's id so device cleanup never kills processes owned by another
        # runner sharing the host. An id inherited from a caller is kept.
        os.environ.setdefault(RUN_ID_ENV, uuid.uuid4().hex)
        print(f"[run] Run id:   {os.environ[RUN_ID_ENV]}  ({RUN_ID_ENV})")

        test_cases = self.discover_tests()

        if not test_cases:
            print("[run] No test cases found for the given filters.")
            return 0

        print(f"[run] Platform: {self.config.platform}")
        print(f"[run] Device:   {self.config.device}")
        print(f"[run] Scope:    {self.scope}")
        print(f"[run] Cases:    {len(test_cases)}")
        print()

        # Split cases: e2e cases go through the device scheduler (parallel);
        # everything else (unit, functional, benchmark) runs serially as before.
        e2e_cases = [tc for tc in test_cases if tc.num_devices > 0]
        other_cases = [tc for tc in test_cases if tc.num_devices == 0]

        for tc in other_cases:
            result = self._run_single(tc)
            self.report.results.append(result)

        if e2e_cases:
            self._run_e2e_parallel(e2e_cases)

        self.report.finalize()
        self.report.print_summary()

        # Save reports
        xml_path = self.output_dir / f"test-results-{self.config.platform}.xml"
        json_path = self.output_dir / f"test-results-{self.config.platform}.json"
        self.report.save_junit_xml(xml_path)
        self.report.save_json(json_path)
        print(f"[run] JUnit XML: {xml_path}")
        print(f"[run] JSON:      {json_path}")

        return 0 if self.report.all_passed else 1

    def _run_e2e_parallel(self, cases: list[TestCase]) -> None:
        """Run e2e cases in parallel, limited by available device slots.

        Uses a DeviceScheduler to hand out non-overlapping device index sets.
        Each case gets exactly ``tc.num_devices`` contiguous slots; the
        VISIBLE_DEVICES env var for that subprocess is set to those indices so
        the test process only sees its own cards.

        Degree of parallelism is determined automatically:
          - total_devices=8, tp=2  → up to 4 cases run at once
          - total_devices=8, tp=4  → up to 2 cases run at once
          - total_devices=8, tp=8  → 1 case at a time (serial)
        """
        total_devices = get_device_count()
        visible_env_var = get_visible_device_env_var()

        def _skip_oversized(tc: TestCase) -> TestResult | None:
            """Skip a case that needs more devices than this runner exposes.

            E.g. a tp8 case on a runner pinned to 4 of a host's 8 GPUs can
            never be scheduled; report it as skipped instead of letting
            DeviceScheduler.acquire raise (parallel) or the engine fail to
            initialize (serial).
            """
            if total_devices == 0 or tc.num_devices <= total_devices:
                return None
            message = (
                f"skipped: requires {tc.num_devices} devices, only "
                f"{total_devices} visible on this runner"
            )
            print(f"::warning::{tc.name} {message}", flush=True)
            return TestResult(
                name=tc.name,
                passed=True,
                skipped=True,
                message=message,
                task=tc.task,
                model=tc.model,
                case=tc.case,
            )

        def _run_serial() -> None:
            for tc in cases:
                skipped = _skip_oversized(tc)
                if skipped is not None:
                    self.report.results.append(skipped)
                    continue
                result = self._run_single(tc)
                self.report.results.append(result)
                device_cleanup(self.config.platform)

        if self.config.e2e_serial:
            # The platform declared its runtime cannot host concurrent
            # engines (e.g. musa MCCL dies when two TP groups initialize
            # at once) — serial execution with inherited visibility.
            print(
                f"[run] E2E parallel: platform '{self.config.platform}' "
                "requests serial execution (e2e_serial); running serially"
            )
            _run_serial()
            return

        if total_devices == 0:
            # No accelerators detected — run serially without device pinning.
            # In CI this usually means device counting is missing a vendor
            # branch (the runner knows the platform, the counter guessed);
            # surface it in the job's annotation summary instead of only
            # in the log stream.
            platform = os.environ.get("FL_TEST_PLATFORM", "")
            print(
                f"::warning::No accelerators detected for platform "
                f"'{platform}' ({visible_env_var} is unset or the vendor "
                "device layer is not wired into get_device_count); "
                "e2e cases run serially without device pinning."
            )
            print("[run] E2E parallel: no accelerators detected, running serially")
            _run_serial()
            return

        # A visible-devices mask is how a host partition is expressed (a
        # locally pinned run, or a per-runner GPU split such as two 4-GPU
        # runners on one 8-GPU box pinned to 0,1,2,3 and 4,5,6,7). torch
        # renumbers the visible cards to 0..total_devices-1, so the scheduler
        # works on those 0-based slots; each slot is translated back to the
        # id the mask names before it is written into a child's env, since a
        # child resolves VISIBLE_DEVICES against the cards it can see — the
        # same ones this process sees. A mask that does not name exactly the
        # counted cards (or one that is unparseable, e.g. GPU UUIDs) cannot
        # be translated safely; keep inherited visibility and run serially.
        device_ids = list(range(total_devices))
        mask = os.environ.get(visible_env_var, "").strip()
        if mask and mask.lower() != "all":
            try:
                masked = [int(x) for x in mask.split(",") if x.strip()]
            except ValueError:
                masked = None
            if (
                masked is None
                or len(masked) != total_devices
                or len(set(masked)) != len(masked)
            ):
                print(
                    f"[run] E2E parallel: {visible_env_var}={mask} does not "
                    f"name exactly the {total_devices} counted devices; keeping "
                    "inherited visibility and running serially"
                )
                _run_serial()
                return
            device_ids = masked
            print(
                f"[run] E2E parallel: {visible_env_var}={mask} pins this "
                f"runner to {total_devices} devices; slots 0-{total_devices - 1} "
                f"map to devices {mask}"
            )

        scheduler = DeviceScheduler(total_devices)

        # Max workers = total_devices (worst case: all tp=1 cases)
        max_workers = total_devices

        # --- 调度总览 ---
        # Cases needing more devices than this runner exposes can never be
        # satisfied; they are reported as skipped by _run_one. Exclude them
        # from the concurrency estimate so a lone tp8 case on a 4-GPU runner
        # does not drive max_concurrent to 0.
        schedulable = [tc for tc in cases if tc.num_devices <= total_devices]
        max_concurrent = (
            max(total_devices // tc.num_devices for tc in schedulable)
            if schedulable
            else 0
        )
        print()
        print(f"[run] {'=' * 60}")
        print("[run] E2E parallel schedule")
        print(f"[run]   Total devices : {total_devices}  ({visible_env_var})")
        print(
            f"[run]   Cases         : {len(cases)}  ({len(cases) - len(schedulable)} will be skipped)"
        )
        print(f"[run]   Max concurrent: {max_concurrent}  (limited by largest tp)")
        print(f"[run] {'─' * 60}")
        print(f"[run]   {'Case':<40} {'devices':>7}")
        print(f"[run]   {'─' * 40} {'─' * 7}")
        for tc in cases:
            note = "" if tc.num_devices <= total_devices else "  (skip: too many)"
            print(f"[run]   {tc.name:<40} {tc.num_devices:>7}{note}")
        print(f"[run] {'=' * 60}")
        print()

        results: list[TestResult] = []
        results_lock = threading.Lock()
        # A sharded Gate job has exactly one case, so there is no competing
        # subprocess output to interleave. Stream it live instead of hiding up
        # to hours of scenario progress in the parallel runner's capture
        # buffer. Multi-case jobs keep prefixed buffering as before.
        capture_case_output = len(cases) > 1

        def _ts() -> str:
            return time.strftime("%H:%M:%S")

        def _run_one(tc: TestCase) -> None:
            skipped = _skip_oversized(tc)
            if skipped is not None:
                with results_lock:
                    results.append(skipped)
                return
            slots = scheduler.acquire(tc.num_devices)
            # Slots index this process's visible cards; children get the ids
            # the inherited mask names (identical when no mask is set).
            ids = [device_ids[s] for s in slots]
            visible = ",".join(str(d) for d in ids)
            output_mode = (
                "stdout buffered until done"
                if capture_case_output
                else "stdout streaming live"
            )
            print(
                f"[run] [{_ts()}] START  {tc.name}  "
                f"{visible_env_var}={visible}  "
                f"(devices={tc.num_devices}, {output_mode})",
                flush=True,
            )
            status = "FAIL"
            try:
                device_env = {visible_env_var: visible}
                # Co-scheduled engines each bind HCCL's default port
                # (16666); the second bind dies with
                # Communication_Error_Bind_IP_Port. Give every case a
                # disjoint port range derived from its (exclusive) first
                # slot so NPU-family engines never collide. Vendors whose
                # stack ignores this variable are unaffected.
                port_base = 18000 + slots[0] * 20
                device_env["HCCL_NPU_SOCKET_PORT_RANGE"] = (
                    f"{port_base}-{port_base + 19}"
                )
                result = self._run_single(
                    tc,
                    extra_env_override=device_env,
                    _quiet=capture_case_output,
                    device_slots=slots,
                    device_ids=ids,
                )
                status = "PASS" if result.passed else "FAIL"
                # Flush captured subprocess output with per-case prefix so
                # parallel outputs don't interleave in the terminal/CI log.
                if result.stdout:
                    for line in result.stdout.splitlines():
                        print(f"[{tc.name}] {line}", flush=True)
                device_cleanup(self.config.platform, slots=ids)
            finally:
                scheduler.release(slots)
                print(
                    f"[run] [{_ts()}] {status:<6} {tc.name}  "
                    f"released {visible_env_var}={visible}",
                    flush=True,
                )
            with results_lock:
                results.append(result)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_run_one, tc) for tc in cases]
            for fut in as_completed(futures):
                # Propagate exceptions from worker threads
                fut.result()

        # Preserve original case ordering in the report
        order = {tc.name: i for i, tc in enumerate(cases)}
        results.sort(key=lambda r: order.get(r.name, 0))
        self.report.results.extend(results)

    # --- Test discovery ------------------------------------------------------

    def discover_tests(self) -> list[TestCase]:
        """Discover test cases based on scope, task, model, case filters.

        Scopes:
        - ``unit``: unit tests
        - ``functional``: component-level GPU tests (ops, compilation, distributed)
        - ``e2e``: end-to-end model tests (including adaptation Gate)
        - ``benchmark``: benchmark tests selected by platform YAML
        - ``supplementary``: supplementary coverage tests (idle-time runs)
        - ``all``: all of the above
        """
        cases: list[TestCase] = []

        if self.scope in ("all", "unit"):
            cases.extend(self._discover_unit_tests())

        if self.scope in ("all", "functional"):
            cases.extend(self._discover_functional_tests())

        if self.scope in ("all", "e2e"):
            cases.extend(self._discover_e2e_tests())

        if self.scope in ("all", "benchmark"):
            cases.extend(self._discover_benchmark_tests())

        if self.scope == "supplementary":
            cases.extend(self._discover_supplementary_tests())

        return cases

    def _discover_unit_tests(self) -> list[TestCase]:
        """Build unit test case from platform config."""
        unit_filter = self.config.get_unit_filter()
        test_path = "tests/unit_tests/"

        # Use explicit CPU count so the log shows the exact parallelism level.
        # os.cpu_count() can return None on exotic systems; fallback to 1.
        # Cap at 16: unit tests are short and pure-CPU; beyond 16 workers the
        # per-process import overhead (torch, vllm_fl) outweighs the parallelism
        # benefit and can cause memory pressure on large CI machines.
        cpu_workers = min(os.cpu_count() or 1, 16)
        # Single-GPU tests share inherited device visibility on MetaX.
        serialize_gpu_tests = self.config.platform == "metax"

        extra_args = [
            "--tb=short",
            "-q",
            "-n",
            str(cpu_workers),
            # multi_gpu tests spawn their own worker processes that pin
            # concrete device ordinals (e.g. torch.cuda.set_device(rank));
            # running them concurrently with 16 xdist workers corrupts the
            # vendor device layer (kunlunxin: "CUDA error: invalid device
            # ordinal"). Tests with process-global state use the serial marker.
            # Both groups run serially in a second pass below.
            "-m",
            ("not gpu and " if serialize_gpu_tests else "")
            + "not multi_gpu and not serial",
            "--cov=vllm_fl",
            "--cov-report=term-missing",
            f"--cov-report=json:coverage-{self.config.platform}.json",
            "--json-report",
            f"--json-report-file=report-{self.config.platform}.json",
        ]

        # Apply exclude patterns
        for pattern in unit_filter.exclude:
            extra_args.extend(["--ignore", f"tests/unit_tests/{pattern}"])

        # Isolation contract: the supplementary coverage suite (migrated to
        # tests/unit_tests/coverage/) is selected by the ``supplementary``
        # scope's marker expression and must never be collected by the core
        # unit gate. Ignore the directory only when it exists — the guard
        # keeps this command byte-identical on pre-migration checkouts
        # (directory absent) and activates automatically once the migration
        # lands, so core unit CI keeps running exactly its own tests.
        if (_REPO_ROOT / test_path / "coverage").is_dir():
            extra_args.extend(["--ignore", f"{test_path}coverage"])

        # Apply include filter (if not wildcard, use -k)
        if unit_filter.include != "*" and isinstance(unit_filter.include, list):
            include_expr = " or ".join(unit_filter.include)
            extra_args.extend(["-k", include_expr])

        serial_args = [
            "--tb=short",
            "-q",
            "-m",
            ("gpu or " if serialize_gpu_tests else "") + "multi_gpu or serial",
            "--cov=vllm_fl",
            "--cov-append",
            "--cov-report=term-missing",
            f"--cov-report=json:coverage-{self.config.platform}.json",
            "--json-report",
            f"--json-report-file=report-{self.config.platform}-serial.json",
        ]
        for pattern in unit_filter.exclude:
            serial_args.extend(["--ignore", f"tests/unit_tests/{pattern}"])
        if (_REPO_ROOT / test_path / "coverage").is_dir():
            serial_args.extend(["--ignore", f"{test_path}coverage"])
        if unit_filter.include != "*" and isinstance(unit_filter.include, list):
            serial_args.extend(["-k", " or ".join(unit_filter.include)])

        print(
            f"[run] Unit tests parallel: {cpu_workers} workers (CPU-only, no device pinning); "
            f"{'gpu, ' if serialize_gpu_tests else ''}multi_gpu and serial-marked tests run serially afterwards"
        )

        return [
            TestCase(
                name=f"unit ({self.config.platform})",
                pytest_path=test_path,
                task="unit",
                extra_args=extra_args,
            ),
            TestCase(
                name=f"unit-serial ({self.config.platform})",
                pytest_path=test_path,
                task="unit",
                extra_args=serial_args,
            ),
        ]

    # Root-contract constant: the supplementary coverage suite lives under
    # this directory (after the migration from tests/supplementary_tests/).
    # The ``supplementary`` marker selects it via ``-m``; the unit scope
    # ignores the directory so core unit gates never collect these tests.
    _SUPPLEMENTARY_DIR = "tests/unit_tests/coverage/"

    def _discover_supplementary_tests(self) -> list[TestCase]:
        """Build supplementary coverage TestCase descriptors (parallel + serial).

        Mirrors the unit-scope double pass (parallel xdist + serial append),
        but selects the ``supplementary`` marker instead of excluding
        ``multi_gpu``/``serial``, collects only ``tests/unit_tests/coverage/``,
        and isolates coverage data per platform via a dedicated
        ``COVERAGE_FILE`` so supplementary runs for different platforms
        sharing one checkout directory can never append into each other's
        data files.

        The platform YAML ``unit.include/exclude`` filters are intentionally
        NOT applied here: they gate core unit tests, not supplementary ones.

        Output files keep the supplementary naming contract used by
        ``tools/coverage/merge_coverage.py`` and the multi-platform CI
        workflow: ``coverage-<platform>-supp.json``,
        ``report-<platform>-supp{,-serial}.json``.
        """
        cpu_workers = min(os.cpu_count() or 1, 16)
        platform = self.config.platform
        coverage_file = f".coverage-{platform}-supp"

        parallel_args = [
            "--tb=short",
            "-q",
            "-n",
            str(cpu_workers),
            "-m",
            "supplementary and not multi_gpu and not serial",
            "--cov=vllm_fl",
            "--cov-report=term-missing",
            f"--cov-report=json:coverage-{platform}-supp.json",
            "--json-report",
            f"--json-report-file=report-{platform}-supp.json",
        ]

        serial_args = [
            "--tb=short",
            "-q",
            "-m",
            "supplementary and (multi_gpu or serial)",
            "--cov=vllm_fl",
            "--cov-append",
            "--cov-report=term-missing",
            f"--cov-report=json:coverage-{platform}-supp.json",
            "--json-report",
            f"--json-report-file=report-{platform}-supp-serial.json",
        ]

        print(
            f"[run] Supplementary tests parallel: {cpu_workers} workers "
            "(CPU-only, no device pinning); multi_gpu and serial-marked "
            "tests run serially afterwards"
        )

        supp_env = {"COVERAGE_FILE": coverage_file}
        return [
            TestCase(
                name=f"supplementary ({platform})",
                pytest_path=self._SUPPLEMENTARY_DIR,
                task="unit",
                extra_args=parallel_args,
                extra_env=supp_env,
            ),
            TestCase(
                name=f"supplementary-serial ({platform})",
                pytest_path=self._SUPPLEMENTARY_DIR,
                task="unit",
                extra_args=serial_args,
                extra_env=supp_env,
            ),
        ]

    def _discover_from_yaml(
        self,
        base_dir: str,
    ) -> list[TestCase]:
        """Build test cases from platform YAML config for e2e tests.

        For model-backed tasks, routes to the unified test module and injects
        ``FL_TEST_MODEL``/``FL_TEST_CASE`` env vars so the smoke test can
        load the correct model YAML config.

        For other tasks, falls back to ``-k model`` filtering.

        Args:
            base_dir: Root directory (e.g. ``tests/e2e_tests``).
        """
        func = self.config.get_e2e_tests()
        raw_cases = func.get_cases(stage=self.stage, task=self.task, model=self.model)

        # Filter by case name if specified
        if self.case:
            raw_cases = [c for c in raw_cases if c["case"] == self.case]

        # Apply explicit cases allow-list from CI matrix (PR smart-skip)
        if self.cases is not None:
            allowed = {(c["model"], c["case"]) for c in self.cases}
            raw_cases = [c for c in raw_cases if (c["model"], c["case"]) in allowed]

        cases: list[TestCase] = []
        for c in raw_cases:
            task = c["task"]
            model = c["model"]
            case = c["case"]

            # Skip unsupported features
            if self.config.should_skip_model(model):
                print(f"[run] Skipping {task}/{model}/{case} (unsupported feature)")
                continue

            test_dir = f"{base_dir}/{task}"
            if not Path(test_dir).exists():
                print(f"[run] Warning: test dir not found: {test_dir}")
                continue

            extra_args = ["-v", "--tb=short", "-s"]
            extra_env: dict[str, str] = {}

            if task == "inference":
                # Route to unified smoke test with env-based config
                pytest_path = f"{test_dir}/test_inference_smoke.py"
                extra_env = {
                    "FL_TEST_MODEL": model,
                    "FL_TEST_CASE": case,
                }
            elif task == "serving":
                # Route to unified serving smoke test with env-based config
                pytest_path = f"{test_dir}/test_serving_smoke.py"
                extra_env = {
                    "FL_TEST_MODEL": model,
                    "FL_TEST_CASE": case,
                }
            elif task == "concurrent":
                # Route to unified concurrent smoke test with env-based config
                pytest_path = f"{test_dir}/test_concurrent_smoke.py"
                extra_env = {
                    "FL_TEST_MODEL": model,
                    "FL_TEST_CASE": case,
                }
            elif task == "adaptation_gate":
                pytest_path = f"{test_dir}/test_adaptation_gate.py"
                extra_env = {
                    "FL_TEST_MODEL": model,
                    "FL_TEST_CASE": case,
                }
            else:
                # Other tasks: use directory with -k filter
                pytest_path = test_dir
                if model:
                    extra_args.extend(["-k", model])

            # Compute device footprint for the scheduler.
            # Load the model YAML to read tp/pp sizes so the scheduler can
            # allocate the right number of contiguous device slots.
            num_devices = 1
            try:
                cfg = ModelConfig.load(
                    model,
                    case,
                    platform=self.config.platform,
                    device=self.config.device,
                )
                tp = cfg.engine.get("tensor_parallel_size", 1)
                pp = cfg.engine.get("pipeline_parallel_size", 1)
                num_devices = int(tp) * int(pp)
            except Exception:
                # Best-effort scheduling hint only: a malformed or missing
                # model YAML falls back to num_devices=1 rather than
                # dropping the case from the run.
                pass

            name = f"{task}/{model}/{case}"
            # Case-level variants (e.g. the NVIDIA fused-operator dual-run):
            # every case runs once per declared platform variant, with the
            # variant's env merged into the case's pytest subprocess and a
            # suffix in the result name. Platforms without variants get one
            # suffix-less, env-less pass — identical to the previous
            # behavior. This keeps the job count fixed regardless of how
            # many variant dimensions a platform declares.
            variants = self.config.get_e2e_variants() or [{}]
            for variant in variants:
                suffix = variant.get("suffix", "")
                merged_env = dict(extra_env)
                merged_env.update(variant.get("env") or {})
                cases.append(
                    TestCase(
                        name=f"{name}[{suffix}]" if suffix else name,
                        pytest_path=pytest_path,
                        task=task,
                        model=model,
                        case=case,
                        extra_args=extra_args,
                        extra_env=merged_env,
                        num_devices=num_devices,
                    )
                )

        return cases

    def _discover_functional_tests(self) -> list[TestCase]:
        """Component-level GPU tests (ops, compilation, distributed).

        Runs all tests under tests/functional_tests/ with include/exclude
        filtering, similar to unit tests.
        """
        func_filter = self.config.get_functional_filter()
        test_path = "tests/functional_tests/"

        # Parallelize across available devices: each xdist worker gets one device.
        # device_count() returns the number of accelerators visible inside the
        # container, so we never exceed available hardware.
        from tests.utils.device_utils import get_device_count

        num_devices = get_device_count()
        workers = max(num_devices, 1)

        visible_env_var = get_visible_device_env_var()
        print(
            f"[run] Functional tests parallel: {workers} workers, "
            f"device isolation via {visible_env_var}"
        )
        for i in range(workers):
            print(f"[run]   worker gw{i} → {visible_env_var}={i}")

        extra_args = [
            "-v",
            "--tb=short",
            "-s",
            "-n",
            str(workers),
            "--cov=vllm_fl",
            "--cov-append",
            "--cov-report=term-missing",
            f"--cov-report=json:coverage-{self.config.platform}.json",
        ]

        # Apply exclude patterns
        for pattern in func_filter.exclude:
            extra_args.extend(["--ignore", f"tests/functional_tests/{pattern}"])

        # Apply include filter (if not wildcard, use -k)
        if func_filter.include != "*" and isinstance(func_filter.include, list):
            include_expr = " or ".join(func_filter.include)
            extra_args.extend(["-k", include_expr])

        return [
            TestCase(
                name=f"functional ({self.config.platform})",
                pytest_path=test_path,
                task="functional",
                extra_args=extra_args,
            )
        ]

    def _discover_e2e_tests(self) -> list[TestCase]:
        """End-to-end model tests (including adaptation Gate)."""
        return self._discover_from_yaml("tests/e2e_tests")

    def _discover_benchmark_tests(self) -> list[TestCase]:
        """Benchmark smoke tests selected by platform YAML."""
        benchmark = self.config.get_benchmark_tests(self.stage)
        if not benchmark.get("enabled", False):
            return []
        selected_types = benchmark.get("types", [])

        if not selected_types:
            return []

        if isinstance(selected_types, str):
            selected_types = {selected_types}
        else:
            selected_types = set(selected_types)

        config_path = Path(
            benchmark.get(
                "config_path",
                benchmark.get("config", "tests/benchmarks/configs/smoke.yaml"),
            )
        )
        if not config_path.exists():
            print(f"[run] Warning: benchmark config not found: {config_path}")
            return []

        with open(config_path) as f:
            smoke_config = yaml.safe_load(f) or {}

        cases: list[TestCase] = []
        for bench_type, case_list in smoke_config.items():
            if bench_type not in selected_types:
                continue
            if not isinstance(case_list, list):
                continue

            pytest_path = f"tests/benchmarks/test_benchmark_{bench_type}.py"
            pytest_abspath = _REPO_ROOT / pytest_path
            if not pytest_abspath.exists():
                print(f"[run] Warning: benchmark test file not found: {pytest_path}")
                continue

            for case_cfg in case_list:
                runtime_case = dict(case_cfg)
                model_name = str(runtime_case.pop("model"))
                model_case = str(runtime_case.pop("case"))
                model_cfg = ModelConfig.load(
                    model_name,
                    model_case,
                    platform=self.config.platform,
                    device=self.config.device,
                )

                if "parameters" in runtime_case:
                    params = {
                        "model": model_cfg.model,
                        "tokenizer": model_cfg.model,
                        **model_cfg.engine,
                        **runtime_case.get("parameters", {}),
                    }
                    runtime_case["parameters"] = params

                if "server_parameters" in runtime_case:
                    server_params = {
                        "model": model_cfg.model,
                        "tokenizer": model_cfg.model,
                        **model_cfg.engine,
                        **runtime_case.get("server_parameters", {}),
                    }
                    runtime_case["server_parameters"] = server_params

                if "client_parameters" in runtime_case:
                    client_params = {
                        "tokenizer": model_cfg.model,
                        **runtime_case.get("client_parameters", {}),
                    }
                    if model_cfg.engine.get("trust_remote_code"):
                        client_params.setdefault("trust_remote_code", True)
                    runtime_case["client_parameters"] = client_params

                name = str(runtime_case.get("name", f"{bench_type}_unnamed"))
                cases.append(
                    TestCase(
                        name=f"benchmark/{bench_type}/{name}",
                        pytest_path=pytest_path,
                        task="benchmark",
                        model=bench_type,
                        case=name,
                        extra_args=["-v", "--tb=short", "-s"],
                        extra_env={
                            "FL_BENCHMARK_TYPE": bench_type,
                            "FL_BENCHMARK_CASE": json.dumps(runtime_case),
                        },
                    )
                )

        return cases

    # --- Test execution ------------------------------------------------------

    def _run_single(
        self,
        tc: TestCase,
        extra_env_override: dict[str, str] | None = None,
        _quiet: bool = False,
        device_slots: list[int] | None = None,
        device_ids: list[int] | None = None,
    ) -> TestResult:
        """Run a single test case via pytest subprocess.

        Args:
            tc: The test case descriptor.
            extra_env_override: Additional env vars merged last (highest priority).
                Used by the device scheduler to inject VISIBLE_DEVICES.
            _quiet: If True, skip the header/command log lines (used by the
                parallel e2e path, which already emits a timestamped START line).
            device_slots: Scheduler slots this case owns — indices into this
                process's visible devices, used for the memory check.
            device_ids: The same devices as named in the child's
                VISIBLE_DEVICES, used to match stale processes for cleanup.
                Differs from *device_slots* when the runner inherits a mask
                such as ``4,5,6,7``.
        """
        cmd = self._build_pytest_cmd(tc)

        if not _quiet:
            print(f"[run] --- {tc.name} ---")
            if tc.extra_env:
                env_str = " ".join(f"{k}={v}" for k, v in tc.extra_env.items())
                print(f"[run] Env:     {env_str}")
            if extra_env_override:
                dev_str = " ".join(f"{k}={v}" for k, v in extra_env_override.items())
                print(f"[run] Devices: {dev_str}")
            print(f"[run] Command: {' '.join(cmd)}")

        if self.dry_run:
            print("[run] (dry-run, skipping)")
            return TestResult(
                name=tc.name,
                passed=True,
                task=tc.task,
                model=tc.model,
                case=tc.case,
                message="dry-run",
            )

        # Wait for sufficient device memory before e2e tests.
        # When running in parallel the memory check runs under the already-acquired
        # device slots, so we only look at the assigned cards.
        if tc.task in _MODEL_E2E_TASKS and tc.model and tc.case:
            gpu_util = ModelConfig.load(
                tc.model,
                tc.case,
                platform=self.config.platform,
                device=self.config.device,
            ).engine.get("gpu_memory_utilization", 0.9)
            # Only inspect this case's assigned slots so the memory check does
            # not block on memory held by other concurrently running cases.
            ok, info = wait_for_memory(
                self.config.platform,
                gpu_util,
                device_indices=device_slots,
                kill_slots=device_ids,
            )
            if not ok:
                print("[run] FAILED: timed out waiting for device memory")
                return TestResult(
                    name=tc.name,
                    passed=False,
                    duration=0.0,
                    message=f"OOM: timed out waiting for device memory\n{info}",
                    task=tc.task,
                    model=tc.model,
                    case=tc.case,
                )

        # Build subprocess env: process env → tc.extra_env → extra_env_override
        env = {**os.environ}
        if tc.extra_env:
            env.update(tc.extra_env)
        if extra_env_override:
            env.update(extra_env_override)

        start = time.time()
        proc = subprocess.run(
            cmd,
            capture_output=_quiet,
            text=_quiet,
            cwd=str(_REPO_ROOT),
            env=env,
        )
        duration = time.time() - start

        # A platform filter can leave the serial pass empty, in which case
        # pytest exits 5. Vacuous collection is not a failure; real test
        # failures still exit 1. The same applies to the supplementary
        # serial pass, which selects ``supplementary and (multi_gpu or
        # serial)`` and may legitimately collect none.
        passed = proc.returncode == 0 or (
            proc.returncode == 5
            and (
                tc.name.startswith("unit-serial")
                or tc.name.startswith("supplementary-serial")
            )
        )
        message = "" if passed else f"pytest exited with code {proc.returncode}"

        return TestResult(
            name=tc.name,
            passed=passed,
            duration=duration,
            message=message,
            task=tc.task,
            model=tc.model,
            case=tc.case,
            stdout=proc.stdout if _quiet else "",
        )

    def _build_pytest_cmd(self, tc: TestCase) -> list[str]:
        """Build the full pytest command for a test case."""
        cmd = [
            sys.executable,
            # Suppress DeprecationWarnings that fire before conftest.py is
            # loaded (pytest assertion rewriter using deprecated ast.Str on
            # Python 3.12). The module= filter in -W uses regex matching on
            # the __name__ of the warning's origin module, but rewriter
            # warnings come from frozen importlib frames where the module name
            # is not "_pytest", so a broad DeprecationWarning filter is needed.
            "-W",
            "ignore::DeprecationWarning",
            "-m",
            "pytest",
            tc.pytest_path,
        ]

        # Inject platform/device as pytest options
        cmd.extend(
            [
                f"--platform={self.config.platform}",
                f"--device={self.config.device}",
            ]
        )

        # Save-gold mode
        if self.save_gold:
            cmd.append("--save-gold")

        cmd.extend(tc.extra_args)
        cmd.extend(self.extra_pytest_args)

        return cmd


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified test runner with platform-aware configuration.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--platform",
        required=True,
        help="Platform name (e.g., cuda, ascend)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device type (e.g., a100, 910b). Defaults to first in platform config.",
    )
    parser.add_argument(
        "--scope",
        choices=["all", "unit", "functional", "e2e", "benchmark", "supplementary"],
        default="all",
        help="Which test scope to run: unit, functional (ops/compilation/"
        "distributed), e2e (including adaptation Gate), benchmark, "
        "supplementary (supplementary coverage tests, idle-time runs), or "
        "all (default: all)",
    )
    parser.add_argument(
        "--stage",
        choices=["pr", "nightly", "weekly"],
        default="nightly",
        help="CI stage for e2e test selection: pr (pr subset), nightly (full), "
        "weekly (extended, falls back to nightly if not defined) (default: nightly)",
    )
    parser.add_argument(
        "--task",
        default=None,
        help="E2E/functional task filter (e.g., inference, adaptation_gate)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name filter (e.g., qwen3)",
    )
    parser.add_argument(
        "--case",
        default=None,
        help="Test case variant filter (e.g., 4b_tp2)",
    )
    parser.add_argument(
        "--cases",
        default=None,
        help='JSON array of {model, case} dicts to run, e.g. \'[{"model":"qwen3","case":"4b_tp2"}]\'. '
        "When set, only the listed model/case combinations are executed. "
        "Takes precedence over --model/--case when filtering e2e tests.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing",
    )
    parser.add_argument(
        "--save-gold",
        action="store_true",
        help="Save test outputs as gold values instead of comparing",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory for report output files (default: cwd)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    cases_filter: list[dict] | None = None
    if args.cases:
        cases_filter = json.loads(args.cases)

    runner = TestRunner(
        platform=args.platform,
        device=args.device,
        scope=args.scope,
        stage=args.stage,
        task=args.task,
        model=args.model,
        case=args.case,
        cases=cases_filter,
        dry_run=args.dry_run,
        save_gold=args.save_gold,
        output_dir=args.output_dir,
    )
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
