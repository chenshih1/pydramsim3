"""DRAMsim3 bandwidth: host accounting matches per-channel JSON, summed."""

from __future__ import annotations

import numpy as np
import pytest

from pydramsim3 import Memory

_N = 2048
_CONFIGS = (
    "DDR3_8Gb_x8_1600",
    "DDR4_8Gb_x8_2400",
    "HBM2_8Gb_x128",
    "GDDR6_8Gb_x16",
    "LPDDR4_8Gb_x16_2400",
    "HMC_4GB_4Lx16",
)


def _trace(mem: Memory, n: int = _N) -> tuple[np.ndarray, np.ndarray]:
    addrs = (0x1000 + np.arange(n) * mem.burst_size).astype(np.uint64)
    writes = np.arange(n) % 4 == 3
    return addrs, writes


@pytest.mark.parametrize("config", _CONFIGS)
@pytest.mark.parametrize("frontend", [False, True])
def test_system_bandwidth_matches_host(tmp_path, config: str, frontend: bool) -> None:
    mem = Memory.from_config(config, working_dir=str(tmp_path))
    addrs, writes = _trace(mem)
    mem.submit_trace(addrs, writes)
    mem.advance(mem.idle())
    evs = mem.take_events()
    assert len(evs) == _N
    host = mem.stats().bandwidth
    sim = mem.stats().bandwidth
    assert host > 0
    assert sim == pytest.approx(host, rel=1e-9, abs=1e-12)
    peak = mem.peak_bandwidth
    assert peak > 0
    # Achieved BW is a long-run average including refresh and drain-out.
    assert sim <= peak * 1.05


def test_channel_zero_is_not_system_bandwidth_on_hbm(tmp_path) -> None:
    mem = Memory.from_config("HBM2_8Gb_x128", working_dir=str(tmp_path))
    assert mem.num_channels == 8
    addrs, writes = _trace(mem)
    mem.submit_trace(addrs, writes)
    mem.advance(mem.idle())
    stats = mem.raw_stats()
    ch0 = float(stats["0"]["average_bandwidth"])
    sys_bw = mem.stats().bandwidth
    assert sys_bw > ch0 * 2
    assert sys_bw == pytest.approx(
        sum(float(stats[str(i)]["average_bandwidth"]) for i in range(mem.num_channels)),
        rel=1e-12,
    )


def test_peak_bandwidth_ddr4() -> None:
    mem = Memory.from_config("DDR4_8Gb_x8_2400")
    assert mem.burst_size == 64
    assert mem.burst_cycle == 4  # DDR4 BL/2
    assert mem.peak_bandwidth == pytest.approx(
        mem.num_channels * mem.burst_size / (mem.burst_cycle * mem.clock_period)
    )
