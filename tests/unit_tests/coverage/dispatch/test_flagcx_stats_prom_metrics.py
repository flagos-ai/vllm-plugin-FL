# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# SPDX-License-Identifier: Apache-2.0
"""FlagCX KV-transfer stats and Prometheus metric contracts.

``vllm_fl/distributed/kv_transfer/flagcx_stats.py`` had no test at the
coverage baseline: nothing in the unit tree imported the module, so both
the ``FlagCXKVConnectorStats`` container family and the
``FlagCXPromMetrics`` reporter sat at zero coverage. This module pins
both families with CPU-only oracles:

* the stats container builds six aligned columns, serializes the
  per-worker record_* appends under its lock, snapshots via
  ``clone_and_reset`` (fresh lock, deep independence), aggregates another
  container column-wise, and reduces to the nine-key summary dict —
  including the zero-success dictionary, the zero-duration throughput
  guard, single-transfer rounding, and the alignment assertion;
* pickle round-trips strip and rebuild the lock without leaking state
  between instances;
* ``FlagCXPromMetrics.__init__`` builds exactly seven counters (data keys
  bytes_transferred, transfer_duration, num_transfers, num_descriptors
  and the three failure columns) and three histograms (transfer_duration,
  bytes_transferred, num_descriptors) with the documented bucket ladders
  — the per-transfer size histogram spans 2 KiB to 8 GiB, and no counter
  name ends in ``_total`` (prometheus_client strips that suffix and would
  collide the scraped counter with the histogram of the same name);
* ``observe`` advances the ``num_transfers`` counter once per column
  length, every other series per recorded value, silently skips columns
  missing from the stats snapshot, and ignores engines that were never
  registered.

The upstream ``KVConnectorPromMetrics.__init__`` needs a live
``VllmConfig``; the test monkeypatches only that constructor with a
minimal faithful stand-in (the counter/histogram classes come from the
``metric_types`` mapping, exactly like the upstream base), so the whole
``FlagCXPromMetrics`` constructor body and ``observe`` run as production
code. The metric classes themselves are recording doubles, so nothing
touches a global prometheus registry. The module is pure CPU and runs
unchanged on every platform's unit job; no skip gates are needed.
"""

import pickle
import threading

import pytest
from prometheus_client import Counter, Gauge, Histogram

from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
)

from vllm_fl.distributed.kv_transfer.flagcx_stats import (
    FlagCXKVConnectorStats,
    FlagCXPromMetrics,
)

_COLUMNS = (
    "transfer_duration",
    "bytes_transferred",
    "num_descriptors",
    "num_failed_transfers",
    "num_failed_recvs",
    "num_kv_expired_reqs",
)


def test_stats_constructor_builds_six_empty_columns():
    stats = FlagCXKVConnectorStats()

    assert isinstance(stats._lock, type(threading.Lock()))
    assert set(stats.data) == set(_COLUMNS)
    assert all(stats.data[column] == [] for column in _COLUMNS)
    assert stats.is_empty() is True
    assert stats.num_successful_transfers == 0

    # An empty data mapping is rebuilt the same way.
    rebuilt = FlagCXKVConnectorStats(data={})
    assert set(rebuilt.data) == set(_COLUMNS)
    assert rebuilt.is_empty() is True


def test_stats_records_transfers_and_failures():
    stats = FlagCXKVConnectorStats()

    stats.record_transfer(0.25, 2 * 1024 * 1024, 4)
    stats.record_transfer(0.5, 1024 * 1024, 6)
    stats.record_failed_transfer()
    stats.record_failed_transfer()
    stats.record_failed_recv()
    stats.record_kv_expired_req()

    assert stats.data["transfer_duration"] == [0.25, 0.5]
    assert stats.data["bytes_transferred"] == [2 * 1024 * 1024, 1024 * 1024]
    assert stats.data["num_descriptors"] == [4, 6]
    assert stats.data["num_failed_transfers"] == [1, 1]
    assert stats.data["num_failed_recvs"] == [1]
    assert stats.data["num_kv_expired_reqs"] == [1]
    assert stats.num_successful_transfers == 2
    assert stats.is_empty() is False


def test_stats_clone_and_reset_snapshots_and_resets():
    stats = FlagCXKVConnectorStats()
    stats.record_transfer(0.25, 1024, 2)
    stats.record_failed_recv()

    snapshot = stats.clone_and_reset()

    assert snapshot.data["transfer_duration"] == [0.25]
    assert snapshot.data["bytes_transferred"] == [1024]
    assert snapshot.data["num_descriptors"] == [2]
    assert snapshot.data["num_failed_recvs"] == [1]
    # The original is reset in place.
    assert stats.is_empty() is True
    assert all(stats.data[column] == [] for column in _COLUMNS)
    # The snapshot owns a fresh lock and is deeply independent.
    assert snapshot._lock is not stats._lock
    snapshot.record_failed_recv()
    assert snapshot.data["num_failed_recvs"] == [1, 1]
    assert stats.data["num_failed_recvs"] == []


def test_stats_aggregate_merges_columns_and_returns_self():
    receiver = FlagCXKVConnectorStats()
    receiver.record_transfer(0.25, 2 * 1024 * 1024, 4)
    receiver.record_transfer(0.5, 1024 * 1024, 6)
    donor = FlagCXKVConnectorStats()
    donor.record_transfer(0.125, 512 * 1024, 2)
    donor.record_kv_expired_req()

    result = receiver.aggregate(donor)

    assert result is receiver
    assert receiver.data["transfer_duration"] == [0.25, 0.5, 0.125]
    assert receiver.data["bytes_transferred"] == [
        2 * 1024 * 1024,
        1024 * 1024,
        512 * 1024,
    ]
    assert receiver.data["num_descriptors"] == [4, 6, 2]
    # The donor keeps its own columns; an empty donor changes nothing.
    assert donor.data["transfer_duration"] == [0.125]
    empty = FlagCXKVConnectorStats()
    assert receiver.aggregate(empty) is receiver
    assert receiver.data["transfer_duration"] == [0.25, 0.5, 0.125]


def test_stats_reduce_reports_hand_derived_summary():
    stats = FlagCXKVConnectorStats()
    stats.record_transfer(0.25, 2 * 1024 * 1024, 4)
    stats.record_transfer(0.5, 1024 * 1024, 6)
    stats.record_transfer(0.125, 512 * 1024, 2)

    reduced = stats.reduce()

    # Hand-derived: mean duration 0.875/3 s, P90 linear interpolation of
    # [0.125, 0.25, 0.5] at rank 1.8 -> 0.45 s, 3.5 MiB over 3 transfers,
    # 3.5 MiB / 0.875 s = 4 MiB/s, descriptors mean 4.
    assert reduced == {
        "Num successful transfers": 3,
        "Avg xfer time (ms)": 291.667,
        "P90 xfer time (ms)": 450.0,
        "Avg MB per transfer": 1.167,
        "Throughput (MB/s)": 4.0,
        "Avg number of descriptors": 4.0,
        "Num failed transfers": 0,
        "Num failed recvs": 0,
        "Num KV expired reqs": 0,
    }


def test_stats_reduce_single_transfer():
    stats = FlagCXKVConnectorStats()
    stats.record_transfer(0.125, 512 * 1024, 7)

    reduced = stats.reduce()

    assert reduced["Num successful transfers"] == 1
    assert reduced["Avg xfer time (ms)"] == 125.0
    assert reduced["P90 xfer time (ms)"] == 125.0
    assert reduced["Avg MB per transfer"] == 0.5
    assert reduced["Throughput (MB/s)"] == 4.0
    assert reduced["Avg number of descriptors"] == 7.0


def test_stats_reduce_zero_success_returns_zero_summary():
    fresh = FlagCXKVConnectorStats()
    only_failures = FlagCXKVConnectorStats()
    only_failures.record_failed_transfer()
    only_failures.record_failed_recv()
    only_failures.record_kv_expired_req()

    assert fresh.reduce() == {
        "Num successful transfers": 0,
        "Avg xfer time (ms)": 0,
        "P90 xfer time (ms)": 0,
        "Avg MB per transfer": 0,
        "Throughput (MB/s)": 0,
        "Avg number of descriptors": 0,
        "Num failed transfers": 0,
        "Num failed recvs": 0,
        "Num KV expired reqs": 0,
    }
    reduced = only_failures.reduce()
    assert reduced["Num successful transfers"] == 0
    assert reduced["Num failed transfers"] == 1
    assert reduced["Num failed recvs"] == 1
    assert reduced["Num KV expired reqs"] == 1
    # The zero dictionary carries int literals, not floats.
    assert isinstance(reduced["Num successful transfers"], int)


def test_stats_reduce_zero_duration_guards_division():
    stats = FlagCXKVConnectorStats()
    stats.record_transfer(0.0, 1024 * 1024, 1)
    stats.record_transfer(0.0, 1024 * 1024, 1)

    reduced = stats.reduce()

    assert reduced["Throughput (MB/s)"] == 0.0
    assert reduced["Avg MB per transfer"] == 1.0
    assert reduced["Num successful transfers"] == 2


def test_stats_reduce_misaligned_columns_raise():
    stats = FlagCXKVConnectorStats(
        data={
            "transfer_duration": [0.1, 0.2],
            "bytes_transferred": [1, 2],
            "num_descriptors": [1],
            "num_failed_transfers": [],
            "num_failed_recvs": [],
            "num_kv_expired_reqs": [],
        }
    )

    with pytest.raises(AssertionError):
        stats.reduce()


def test_stats_pickle_roundtrip_strips_and_rebuilds_lock():
    stats = FlagCXKVConnectorStats()
    stats.record_transfer(0.25, 1024, 2)

    restored = pickle.loads(pickle.dumps(stats))

    assert restored.data == stats.data
    assert isinstance(restored._lock, type(threading.Lock()))
    # The restored instance is usable and independent of the original.
    restored.record_failed_recv()
    assert stats.data["num_failed_recvs"] == []
    assert restored.data["num_failed_recvs"] == [1]


def test_stats_getstate_and_setstate_rebuild_lock_explicitly():
    stats = FlagCXKVConnectorStats()
    stats.record_transfer(0.5, 2048, 3)

    state = stats.__getstate__()
    assert "_lock" not in state
    assert state["data"]["transfer_duration"] == [0.5]

    target = FlagCXKVConnectorStats()
    target.__setstate__(state)
    assert target.data["num_descriptors"] == [3]
    assert isinstance(target._lock, type(threading.Lock()))
    assert target.is_empty() is False


class _RecordingChild:
    """A labeled metric child that records inc/observe calls."""

    def __init__(self, parent):
        self.parent = parent
        self.incs = []
        self.observes = []

    def inc(self, value):
        self.incs.append(value)

    def observe(self, value):
        self.observes.append(value)


class _RecordingMetric:
    """A prometheus-shaped metric double: keyword construction, labels()."""

    def __init__(self, name, documentation, labelnames, buckets=None):
        self.name = name
        self.documentation = documentation
        self.labelnames = list(labelnames)
        self.buckets = list(buckets) if buckets is not None else None
        self.children = {}

    def labels(self, *labelvalues):
        child = self.children.get(labelvalues)
        if child is None:
            child = self.children[labelvalues] = _RecordingChild(self)
        return child


def _stub_base_init(
    self,
    vllm_config,
    metric_types,
    labelnames,
    per_engine_labelvalues,
):
    # Mirror the upstream attribute contract without a live VllmConfig.
    self._gauge_cls = metric_types[Gauge]
    self._counter_cls = metric_types[Counter]
    self._histogram_cls = metric_types[Histogram]
    self._labelnames = labelnames
    self.per_engine_labelvalues = per_engine_labelvalues


@pytest.fixture
def prom_metrics(monkeypatch):
    monkeypatch.setattr(KVConnectorPromMetrics, "__init__", _stub_base_init)
    return FlagCXPromMetrics(
        vllm_config=None,
        metric_types={
            Gauge: _RecordingMetric,
            Counter: _RecordingMetric,
            Histogram: _RecordingMetric,
        },
        labelnames=["model_name", "world_size", "engine"],
        per_engine_labelvalues={0: ("m", "1", "0")},
    )


def _child(metrics, series_index):
    counter_map, _ = metrics._counters[series_index]
    return counter_map[0]


def test_prom_metrics_builds_seven_counters_and_three_histograms(prom_metrics):
    assert [data_key for _, data_key in prom_metrics._counters] == [
        "bytes_transferred",
        "transfer_duration",
        "num_transfers",
        "num_descriptors",
        "num_failed_transfers",
        "num_failed_recvs",
        "num_kv_expired_reqs",
    ]
    assert [data_key for _, data_key in prom_metrics._histograms] == [
        "transfer_duration",
        "bytes_transferred",
        "num_descriptors",
    ]

    counter_names = [
        _child(prom_metrics, index).parent.name
        for index in range(len(prom_metrics._counters))
    ]
    assert counter_names == [
        "vllm:flagcx_total_bytes_transferred",
        "vllm:flagcx_total_xfer_time_seconds",
        "vllm:flagcx_transfers",
        "vllm:flagcx_total_descriptors",
        "vllm:flagcx_num_failed_transfers",
        "vllm:flagcx_num_failed_recvs",
        "vllm:flagcx_num_kv_expired_reqs",
    ]
    # prometheus_client strips a trailing _total and appends its own, so a
    # counter named like the histogram would collide on the scrape.
    assert not any(name.endswith("_total") for name in counter_names)

    histogram_map, _ = prom_metrics._histograms[0]
    xfer_time = histogram_map[0].parent
    histogram_bytes, _ = prom_metrics._histograms[1]
    size = histogram_bytes[0].parent
    histogram_descs, _ = prom_metrics._histograms[2]
    descs = histogram_descs[0].parent
    assert xfer_time.name == "vllm:flagcx_xfer_time_seconds"
    assert xfer_time.buckets == [
        0.005,
        0.01,
        0.025,
        0.05,
        0.075,
        0.1,
        0.2,
        0.3,
        0.5,
        0.75,
        1.0,
        5.0,
    ]
    # Uniform 2 KiB to 8 GiB range: 2**11 .. 2**33.
    assert size.name == "vllm:flagcx_bytes_transferred"
    assert size.buckets == [2 ** (10 + i) for i in range(1, 25, 2)]
    assert descs.name == "vllm:flagcx_num_descriptors"
    assert descs.buckets == [
        10,
        20,
        30,
        50,
        75,
        100,
        200,
        400,
        1000,
        2000,
        4000,
        10000,
        20000,
        50000,
    ]


def test_prom_metrics_observe_reports_every_series(prom_metrics):
    stats = {
        "transfer_duration": [0.1, 0.2],
        "bytes_transferred": [1024, 2048],
        "num_descriptors": [3, 4],
        "num_failed_transfers": [1],
    }

    prom_metrics.observe(stats)

    # One successful transfer is one transfer_duration observation: the
    # num_transfers counter advances by the column length, once.
    assert _child(prom_metrics, 2).incs == [2]
    assert _child(prom_metrics, 0).incs == [1024, 2048]
    assert _child(prom_metrics, 1).incs == [0.1, 0.2]
    assert _child(prom_metrics, 3).incs == [3, 4]
    assert _child(prom_metrics, 4).incs == [1]
    # Columns missing from the snapshot are skipped silently.
    assert _child(prom_metrics, 5).incs == []
    assert _child(prom_metrics, 6).incs == []
    histogram_xfer, _ = prom_metrics._histograms[0]
    histogram_bytes, _ = prom_metrics._histograms[1]
    histogram_descs, _ = prom_metrics._histograms[2]
    assert histogram_xfer[0].observes == [0.1, 0.2]
    assert histogram_bytes[0].observes == [1024, 2048]
    assert histogram_descs[0].observes == [3, 4]


def test_prom_metrics_observe_ignores_unregistered_engines(prom_metrics):
    stats = {
        "transfer_duration": [0.1],
        "bytes_transferred": [1024],
        "num_descriptors": [1],
    }

    prom_metrics.observe(stats, engine_idx=99)

    for index in range(7):
        assert _child(prom_metrics, index).incs == []
    for histogram_map, _ in prom_metrics._histograms:
        assert histogram_map[0].observes == []


def test_prom_metrics_observe_with_empty_stats_only_counts_transfers(prom_metrics):
    prom_metrics.observe({})

    assert _child(prom_metrics, 2).incs == [0]
    for index in (0, 1, 3, 4, 5, 6):
        assert _child(prom_metrics, index).incs == []
    for histogram_map, _ in prom_metrics._histograms:
        assert histogram_map[0].observes == []

    # Empty columns behave the same: only the transfer counter advances.
    prom_metrics.observe({"transfer_duration": [], "bytes_transferred": []})
    assert _child(prom_metrics, 2).incs == [0, 0]
    for index in (0, 1, 3, 4, 5, 6):
        assert _child(prom_metrics, index).incs == []
    for histogram_map, _ in prom_metrics._histograms:
        assert histogram_map[0].observes == []
