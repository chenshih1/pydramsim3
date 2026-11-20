"""HBM2 access-pattern behaviour (see examples/hbm2_channels.py).

These pin the properties the example relies on, so a change in the
engine's channel map or in DRAMsim3's accounting shows up here first.
"""

from __future__ import annotations

import numpy as np
import pytest

from pydramsim3 import Memory

CONFIG = "HBM2_8Gb_x128"
BASE = 1 << 20
N = 2048


def _mem() -> Memory:
    return Memory.from_config(CONFIG)


def _bw(addrs: np.ndarray) -> tuple[float, int, int]:
    """(bandwidth GB/s, cycles, channels_used) for a read-only trace."""
    mem = _mem()
    try:
        adds = np.ascontiguousarray(addrs, dtype=np.uint64)
        cycles = (mem.submit_trace(adds, np.zeros(adds.size)), mem.advance(mem.idle()))[1]
        mem.take_events()
        stats = mem.raw_stats(refresh=False)
        used = sum(
            1 for c in range(mem.num_channels) if int(stats[str(c)].get("num_reads_done", 0)) > 0
        )
        return mem.stats().bandwidth, cycles, used
    finally:
        mem.close()


def test_hbm2_geometry() -> None:
    mem = _mem()
    try:
        assert mem.num_channels == 8
        assert mem.burst_size == 64
        assert mem.clock_period == pytest.approx(1.0)
        assert mem.peak_bandwidth == pytest.approx(256.0)
    finally:
        mem.close()


def test_channel_granularity_is_2kib() -> None:
    """A channel owns 2 KiB of consecutive addresses on this map."""
    mem = _mem()
    try:
        c0 = mem.channel_of(BASE)
        span = 0
        while mem.channel_of(BASE + span) == c0:
            span += mem.burst_size
        assert span == 2048
    finally:
        mem.close()


def test_linear_walk_uses_all_channels() -> None:
    """Sequential traffic is already channel-parallel: no 1/8 penalty."""
    addrs = (BASE + np.arange(N) * 64).astype(np.uint64)
    bw, _cycles, used = _bw(addrs)
    assert used == 8
    assert bw > 0.9 * 256.0


def test_single_channel_is_the_real_penalty() -> None:
    mem = _mem()
    try:
        addrs = []
        addr = BASE
        while len(addrs) < N:
            if mem.channel_of(addr) == 0:
                addrs.append(addr)
            addr += mem.burst_size
    finally:
        mem.close()
    bw, _cycles, used = _bw(np.asarray(addrs, dtype=np.uint64))
    assert used == 1
    assert bw < 0.3 * 256.0


def test_stride_8kib_is_row_activation_bound() -> None:
    addrs = (BASE + np.arange(N) * 8192).astype(np.uint64)
    bw, _cycles, _used = _bw(addrs)
    assert bw < 0.25 * 256.0


def test_row_reuse_exceeds_pin_bandwidth(tmp_path) -> None:
    """Re-reading one row is served from the row buffer.

    DRAMsim3's ``average_bandwidth`` counts served bursts, not pin
    transfers, so it can exceed the peak.  Not a bandwidth measurement --
    this test exists so nobody "optimises" against such a number.
    """
    addrs = (BASE + (np.arange(N) % 32) * 64).astype(np.uint64)
    assert len(set(addrs.tolist())) == 32
    bw, _cycles, used = _bw(addrs)
    assert used == 1
    assert bw > 1.05 * 256.0


def test_host_bandwidth_never_exceeds_peak_for_distinct_addrs() -> None:
    addrs = (BASE + np.arange(N) * 64).astype(np.uint64)
    assert len(set(addrs.tolist())) == N
    mem = _mem()
    try:
        (mem.submit_trace(addrs, np.zeros(N)), mem.advance(mem.idle()))[1]
        mem.take_events()
        host_bw = mem.stats().bandwidth
        assert host_bw <= mem.peak_bandwidth * 1.05
    finally:
        mem.close()
