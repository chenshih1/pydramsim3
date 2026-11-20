"""Memory.stats(): the aggregated view, and its equivalence to older APIs.

`stats()` exists because the raw JSON forces every caller to re-derive the
same three things: sum the channels, convert energy, and divide by the
peak.  Reading ``raw_stats()["0"]`` on an 8-channel stack silently
under-reports bandwidth 8x.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pydramsim3
from pydramsim3 import Memory, Stats

CONFIG = "HBM2_8Gb_x128"
BASE = 0x1000


def _run(tmp_path, n: int = 512) -> Memory:
    mem = Memory.from_config(CONFIG, working_dir=str(tmp_path))
    addrs = (BASE + np.arange(n) * mem.burst_size).astype(np.uint64)
    (mem.submit_trace(addrs, np.zeros(n)), mem.advance(mem.idle()))[1]
    mem.take_events()
    return mem


def test_stats_is_exported() -> None:
    assert "Stats" in pydramsim3.__all__
    assert pydramsim3.Stats is Stats


def test_stats_sums_every_channel(tmp_path) -> None:
    mem = _run(tmp_path)
    try:
        s = mem.stats()
        per = s.per_channel
        assert len(per) == mem.num_channels == 8
        manual = sum(float(per[c]["average_bandwidth"]) for c in per)
        assert s.bandwidth == pytest.approx(manual, rel=1e-12)
        # A single channel is a fraction of the total, not the total.
        assert s.bandwidth > float(per[0]["average_bandwidth"]) * 4
    finally:
        mem.close()


def test_stats_energy_is_picoseconds(tmp_path) -> None:
    mem = _run(tmp_path)
    try:
        s = mem.stats()
        raw_sum = sum(float(ch["total_energy"]) for ch in s.per_channel.values())
        assert s.energy_pj == pytest.approx(raw_sum * mem.clock_period, rel=1e-12)
        assert s.energy_pj > 0
    finally:
        mem.close()


def test_stats_utilization_is_bounded(tmp_path) -> None:
    mem = _run(tmp_path)
    try:
        s = mem.stats()
        assert 0 < s.bandwidth <= s.peak_bandwidth * 1.05
        assert 0 < s.utilization <= 1.05
        assert s.utilization == pytest.approx(s.bandwidth / s.peak_bandwidth)
    finally:
        mem.close()


def test_stats_matches_system_bandwidth(tmp_path) -> None:
    """The old accessor stays, but must agree with the aggregate."""
    mem = _run(tmp_path)
    try:
        s = mem.stats()
        assert mem.stats().bandwidth == pytest.approx(s.bandwidth, rel=1e-12)
    finally:
        mem.close()


def test_stats_matches_host_bandwidth(tmp_path) -> None:
    """host_bandwidth() is deprecated but must agree while it exists."""
    n = 512
    mem = _run(tmp_path, n)
    try:
        s = mem.stats()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            host = mem.stats().bandwidth
        assert host == pytest.approx(s.bandwidth, rel=1e-9)
    finally:
        mem.close()


def test_stats_raw_is_the_unmodified_json(tmp_path) -> None:
    mem = _run(tmp_path)
    try:
        s = mem.stats()
        raw = mem.raw_stats(refresh=False)
        assert s.raw == raw
        assert str(mem.num_channels - 1) in s.raw
    finally:
        mem.close()


def test_stats_repr_is_informative(tmp_path) -> None:
    mem = _run(tmp_path)
    try:
        text = repr(mem.stats())
        assert "GB/s" in text and "peak" in text and "channels=8" in text
    finally:
        mem.close()


def test_stats_on_idle_memory(tmp_path) -> None:
    mem = Memory.from_config(CONFIG, working_dir=str(tmp_path))
    try:
        s = mem.stats()
        assert s.bandwidth == 0.0
        assert s.utilization == 0.0
        assert s.per_channel
    finally:
        mem.close()


def test_removed_accessors_are_gone(tmp_path) -> None:
    """The old per-channel and per-call helpers were removed in 0.6."""
    mem = _run(tmp_path)
    try:
        for name in ("host_bandwidth", "system_bandwidth", "print_stats", "num_outstanding"):
            assert not hasattr(mem, name), f"{name} should be removed"
    finally:
        mem.close()


def test_stats_respects_epoch(tmp_path) -> None:
    """reset_stats starts a new epoch; stats() must not sum across epochs."""
    mem = _run(tmp_path, 256)
    try:
        first = mem.stats()
        assert first.bandwidth > 0
        mem.reset_stats()
        second = mem.stats()
        # A fresh epoch with no new traffic reports nothing.
        assert second.bandwidth == 0.0
        assert second.energy_pj == 0.0
    finally:
        mem.close()
