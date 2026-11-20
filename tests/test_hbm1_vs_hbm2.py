"""HBM1 vs HBM2: same channel map, half the pin rate.

HBM1 and HBM2 share the ``rorabgbachco`` map (2 KiB channel granularity),
so the same addresses produce the same channel behaviour.  Only tCK
differs (2.0 vs 1.0 ns), which turns the pair into a controlled test:

* pin-bound patterns scale ~2x from HBM1 to HBM2;
* cycle-bound patterns (row activates) stay at the same absolute GB/s.

See ``examples/hbm1_vs_hbm2.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from pydramsim3 import Memory

HBM1 = "HBM1_4Gb_x128"
HBM2 = "HBM2_8Gb_x128"
BASE = 1 << 20
N = 2048


def _bw(config: str, addrs: np.ndarray) -> tuple[float, float]:
    """(bandwidth GB/s, peak GB/s) for one read-only trace.

    A fresh Memory per call: ``raw_stats`` accumulates across traces, so
    reusing an instance would report the sum of every run.
    """
    mem = Memory.from_config(config)
    try:
        arr = np.ascontiguousarray(addrs, dtype=np.uint64)
        (mem.submit_trace(arr, np.zeros(arr.size)), mem.advance(mem.idle()))[1]
        mem.take_events()
        return mem.stats().bandwidth, mem.peak_bandwidth
    finally:
        mem.close()


def _linear(n: int = N) -> np.ndarray:
    return (BASE + np.arange(n) * 64).astype(np.uint64)


def _stride8k(n: int = N) -> np.ndarray:
    return (BASE + np.arange(n) * 8192).astype(np.uint64)


def test_geometry_differs_only_in_tck() -> None:
    with Memory.from_config(HBM1) as a, Memory.from_config(HBM2) as b:
        assert a.num_channels == b.num_channels == 8
        assert a.burst_size == b.burst_size == 64
        assert a.clock_period == pytest.approx(2.0)
        assert b.clock_period == pytest.approx(1.0)
        assert a.peak_bandwidth == pytest.approx(128.0)
        assert b.peak_bandwidth == pytest.approx(256.0)


def test_same_channel_granularity() -> None:
    for cfg in (HBM1, HBM2):
        with Memory.from_config(cfg) as mem:
            c0 = mem.channel_of(BASE)
            span = 0
            while mem.channel_of(BASE + span) == c0:
                span += mem.burst_size
            assert span == 2048, cfg


def test_pin_bound_pattern_scales_with_tck() -> None:
    """Linear traffic is limited by the pins, so HBM2 delivers ~2x."""
    bw1, peak1 = _bw(HBM1, _linear())
    bw2, peak2 = _bw(HBM2, _linear())
    assert bw1 > 0.85 * peak1
    assert bw2 > 0.85 * peak2
    assert bw2 / bw1 == pytest.approx(2.0, rel=0.15)


def test_row_activate_bound_does_not_scale() -> None:
    """Stride-8KiB is limited by DRAM cycles, so both report the same GB/s."""
    bw1, _ = _bw(HBM1, _stride8k())
    bw2, _ = _bw(HBM2, _stride8k())
    assert bw2 == pytest.approx(bw1, rel=0.1)


def test_stats_do_not_double_count_on_repeated_reads() -> None:
    """Regression: DRAMsim3 folds the live epoch into its counters on every
    flush, so repeated ``print_stats`` used to report 256 -> 512 -> 768."""
    addrs = _linear(256)
    writes = np.zeros(256, dtype=bool)

    def reads_done(mem: Memory, **kw) -> int:
        stats = mem.raw_stats(**kw)
        return sum(int(ch["num_reads_done"]) for ch in stats.values())

    mem = Memory.from_config(HBM1)
    try:
        mem.submit_trace(addrs, writes)
        mem.advance(mem.idle())
        first = reads_done(mem)
        assert first == 256
        assert reads_done(mem) == 256
        assert reads_done(mem) == 256
        assert reads_done(mem, refresh=False) == 256

        # A new epoch starts from zero.
        mem.reset_stats()
        mem.submit_trace(addrs, writes)
        mem.advance(mem.idle())
        assert reads_done(mem) == 256
        assert reads_done(mem) == 256
    finally:
        mem.close()
