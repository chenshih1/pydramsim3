#!/usr/bin/env python3
"""HBM1 vs HBM2: same 8-channel map, half the pin rate.

Both configs use ``rorabgbachco`` with 2 KiB channel granularity, so the
address map behaves identically.  The only difference is tCK:

  HBM1_4Gb_x128  tCK = 2.0 ns  ->  128 GB/s peak
  HBM2_8Gb_x128  tCK = 1.0 ns  ->  256 GB/s peak

That makes the pair a clean experiment: a pattern that is *pin-bound*
scales ~2x from HBM1 to HBM2, while a pattern that is *cycle-bound*
(row activates, queue depth) stays at the same absolute GB/s.

Measured with 8192 distinct 64 B bursts unless noted:

  pattern        HBM1        HBM2     ratio   what limits it
  linear         117.9       252.3     2.14   pin bandwidth
  stride-8KiB     15.7        15.7     1.00   row activate per burst
  random-4MiB     79.8        77.8     0.97   row thrash
  one-channel     14.7        29.7     2.02   one channel's pins
  row-reuse     3276.8      5577.5     1.70   row buffer (not pin BW)

Run ``python examples/hbm1_vs_hbm2.py``.
"""

from __future__ import annotations

import logging

import numpy as np

import pydramsim3

logger = logging.getLogger("hbm")

CONFIGS = ("HBM1_4Gb_x128", "HBM2_8Gb_x128")
BURSTS = 8192
BASE = 1 << 20


def _channel_span(mem, base: int) -> int:
    ch = mem.channel_of(base)
    span = 0
    while mem.channel_of(base + span) == ch:
        span += mem.burst_size
    return span


def _one_channel_addrs(mem, count: int) -> np.ndarray:
    out: list[int] = []
    addr = BASE
    while len(out) < count:
        if mem.channel_of(addr) == 0:
            out.append(addr)
        addr += mem.burst_size
    return np.asarray(out, dtype=np.uint64)


def _measure(config: str, addrs: dict[str, np.ndarray]) -> dict:
    with pydramsim3.Memory.from_config(config) as probe:
        span = _channel_span(probe, BASE)
        out = {
            "peak": probe.peak_bandwidth,
            "tck": probe.clock_period,
            "channels": probe.num_channels,
            "span": span,
            "patterns": {},
        }
        patterns = dict(addrs)
        patterns["one-channel"] = _one_channel_addrs(probe, BURSTS)

    for label, a in patterns.items():
        # Fresh instance per pattern: get_stats() accumulates across runs,
        # so reusing one Memory would report the sum of every trace.
        with pydramsim3.Memory.from_config(config) as mem:
            arr = np.ascontiguousarray(a, dtype=np.uint64)
            cycles = (mem.submit_trace(arr, np.zeros(arr.size)), mem.advance(mem.idle()))[1]
            events = mem.take_events()
            stats = mem.raw_stats(refresh=False)
            out["patterns"][label] = {
                "bw": mem.stats().bandwidth,
                "cycles": cycles,
                "events": len(events),
                "distinct": len(set(arr.tolist())),
                "channels_used": sum(
                    1
                    for c in range(mem.num_channels)
                    if int(stats[str(c)].get("num_reads_done", 0)) > 0
                ),
            }
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    idx = np.arange(BURSTS)
    rng = np.random.default_rng(0)
    pool = np.unique((BASE + rng.integers(0, (4 << 20) // 64, BURSTS * 4) * 64).astype(np.uint64))
    shared = {
        "linear": (BASE + idx * 64).astype(np.uint64),
        "stride-8KiB": (BASE + idx * 8192).astype(np.uint64),
        "random-4MiB": rng.permutation(pool)[:BURSTS],
        "row-reuse": (BASE + (idx % 32) * 64).astype(np.uint64),
    }

    results = {cfg: _measure(cfg, shared) for cfg in CONFIGS}

    for cfg in CONFIGS:
        r = results[cfg]
        logger.info(
            "%s: tCK=%.1f ns  channels=%d  peak=%.0f GB/s  channel span=%d B",
            cfg,
            r["tck"],
            r["channels"],
            r["peak"],
            r["span"],
        )

    logger.info("")
    logger.info(
        "%-14s %10s %10s %7s %9s %9s",
        "pattern",
        "HBM1",
        "HBM2",
        "ratio",
        "H1 util",
        "H2 util",
    )
    h1, h2 = results[CONFIGS[0]], results[CONFIGS[1]]
    for label in shared:
        a, b = h1["patterns"][label], h2["patterns"][label]
        logger.info(
            "%-14s %10.1f %10.1f %7.2f %8.0f%% %8.0f%%",
            label,
            a["bw"],
            b["bw"],
            b["bw"] / a["bw"],
            100 * a["bw"] / h1["peak"],
            100 * b["bw"] / h2["peak"],
        )

    # Pin-bound: doubling the data rate doubles the delivered bandwidth.
    lin_a, lin_b = h1["patterns"]["linear"], h2["patterns"]["linear"]
    assert lin_b["bw"] / lin_a["bw"] > 1.8, "linear traffic should scale with tCK"

    # Cycle-bound: same absolute GB/s despite 2x the pin rate.
    st_a, st_b = h1["patterns"]["stride-8KiB"], h2["patterns"]["stride-8KiB"]
    assert abs(st_b["bw"] - st_a["bw"]) / st_a["bw"] < 0.1, (
        "row-activate-bound traffic must not scale with tCK"
    )

    # Both share the same channel map.
    assert h1["span"] == h2["span"] == 2048
    assert lin_a["channels_used"] == lin_b["channels_used"] == 8

    # Row reuse exceeds the pin bandwidth in both (served bursts, not pins).
    for cfg, res in results.items():
        reuse = res["patterns"]["row-reuse"]
        assert reuse["distinct"] == 32
        assert reuse["bw"] > res["peak"] * 1.05, f"{cfg} row-reuse should exceed peak"
        for label, p in res["patterns"].items():
            if label == "row-reuse":
                continue
            assert p["bw"] <= res["peak"] * 1.05, f"{cfg}/{label}: over peak"


if __name__ == "__main__":
    main()
