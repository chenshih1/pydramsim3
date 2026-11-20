"""Burst-granularity access (see examples/burst_granularity.py).

Two properties matter and they are easy to confuse:

* request size does not change DRAM time (the controller works in bursts);
* how many bursts are in flight decides throughput, at the cost of latency.
"""

from __future__ import annotations

import numpy as np
import pytest

from pydramsim3 import Memory

DDR4 = "DDR4_8Gb_x8_2400"
HBM2 = "HBM2_8Gb_x128"
BASE = 1 << 20


def _by_granularity(config: str, bursts_per_req: int, total: int = 4096) -> dict:
    mem = Memory.from_config(config, outstanding_cap="hw")
    try:
        burst = mem.burst_size
        n_req = total // bursts_per_req
        limit = mem.memory_size - (1 << 20)
        addrs = [BASE + (i * bursts_per_req * burst) % limit for i in range(n_req)]
        collected = 0

        def drain_pending() -> int:
            return len(mem.take_events())

        for a in addrs:
            if bursts_per_req == 1:
                while mem.submit(a, False) is None:
                    mem.advance(mem.credit(max(1, mem.in_flight - 8)))
                    collected += drain_pending()
            else:
                left = bursts_per_req
                cur = a
                while left > 0:
                    parked = mem.submit_range(cur, left, burst, False)
                    if parked == 0:
                        mem.advance(mem.credit(max(1, mem.in_flight - 8)))
                        collected += drain_pending()
                        continue
                    left -= parked
                    cur += parked * burst
        events = (mem.advance(mem.idle()), mem.take_events())[1]
        return {
            "events": collected + len(events),
            "cycles": mem.current_cycle,
            "bw": mem.stats().bandwidth,
            "peak": mem.peak_bandwidth,
        }
    finally:
        mem.close()


@pytest.mark.parametrize("config", [DDR4, HBM2])
def test_dram_time_is_independent_of_request_size(config: str) -> None:
    """64 B and 4 KiB requests over the same bytes take the same DRAM cycles."""
    one = _by_granularity(config, 1)
    many = _by_granularity(config, 64)
    assert one["events"] == many["events"] == 4096
    assert one["cycles"] == many["cycles"]
    assert one["bw"] == pytest.approx(many["bw"], rel=1e-12)


def test_bursts_reach_peak_bandwidth(config: str = HBM2) -> None:
    """Burst-granular traffic is not inherently slower than bulk traffic."""
    r = _by_granularity(config, 1, total=8192)
    assert r["bw"] > 0.9 * r["peak"]


def _windowed(config: str, window: int, total: int = 1024) -> dict:
    mem = Memory.from_config(config, outstanding_cap=window)
    try:
        burst = mem.burst_size
        addrs = [BASE + i * burst for i in range(total)]
        i = 0
        while i < total:
            if mem.submit(addrs[i], False) is not None:
                i += 1
            else:
                mem.advance(mem.credit(max(1, window - 4)), max_cycles=window)
        events = (mem.advance(mem.idle()), mem.take_events())[1]
        lat = np.asarray([e.latency for e in events], dtype=np.float64)
        return {
            "n": len(events),
            "mean": float(lat.mean()),
            "p99": float(np.percentile(lat, 99)),
            "bw": mem.stats().bandwidth,
            "peak": mem.peak_bandwidth,
        }
    finally:
        mem.close()


def test_one_outstanding_burst_cannot_saturate() -> None:
    r = _windowed(DDR4, 1)
    assert r["n"] == 1024
    assert r["bw"] < 0.3 * r["peak"]
    # A single burst is cheap on its own...
    assert r["mean"] < 40


def test_deep_window_trades_latency_for_bandwidth() -> None:
    shallow = _windowed(DDR4, 1)
    deep = _windowed(DDR4, 64)
    assert deep["n"] == shallow["n"] == 1024
    assert deep["bw"] > shallow["bw"] * 3, "deep window must raise throughput"
    assert deep["mean"] > shallow["mean"] * 5, "and must raise latency"
    assert deep["bw"] > 0.7 * deep["peak"]


def test_hbm2_needs_a_deeper_window_than_ddr4() -> None:
    """8 channels means 8x the concurrency to saturate."""
    ddr4 = _windowed(DDR4, 64, total=2048)
    hbm2 = _windowed(HBM2, 64, total=2048)
    assert ddr4["bw"] > 0.7 * ddr4["peak"]
    assert hbm2["bw"] < 0.5 * hbm2["peak"], "64 in flight is not enough for 8 channels"
    hbm2_deep = _windowed(HBM2, 264, total=4096)
    assert hbm2_deep["bw"] > 0.85 * hbm2_deep["peak"]
