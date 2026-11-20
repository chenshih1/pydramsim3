#!/usr/bin/env python3
"""HBM2 example: what actually limits bandwidth on ``HBM2_8Gb_x128``.

The stack is 8 channels at 256 B per DRAM cycle (256 GB/s with tCK = 1 ns),
and the address map (``rorabgbachco``) hands each channel 2 KiB of
consecutive addresses before switching.  That makes *linear* traffic
already channel-parallel -- the usual "you must interleave or you lose
7/8 of the stack" advice does **not** apply here.

What does cost you, measured below with 8192 distinct bursts each:

  linear         sequential 64 B       every channel, open rows   ~99% peak
  stride 8 KiB   one row per channel   row activate every burst     ~6% peak
  random 4 MiB   shuffled over 4 MiB   row thrash, all channels    ~23% peak
  one channel    confined to ch0       other 7 channels idle       ~12% peak

Plus one row-buffer reuse case that is *not* a bandwidth result: reading
the same 2 KiB row 256 times reports more than the pin bandwidth, because
DRAMsim3 counts served bursts, not pin transfers.

Run ``python examples/hbm2_channels.py``.
"""

from __future__ import annotations

import logging

import numpy as np

import pydramsim3

logger = logging.getLogger("hbm2")

CONFIG = "HBM2_8Gb_x128"
BURSTS = 8192
BASE = 1 << 20


def _run(addrs: np.ndarray, label: str, note: str = "") -> dict:
    with pydramsim3.Memory.from_config(CONFIG) as mem:
        addrs = np.ascontiguousarray(addrs, dtype=np.uint64)
        cycles = (mem.submit_trace(addrs, np.zeros(addrs.size)), mem.advance(mem.idle()))[1]
        events = mem.take_events()
        stats = mem.raw_stats(refresh=False)
        result = {
            "label": label,
            "note": note,
            "cycles": cycles,
            "events": len(events),
            "bw": mem.stats().bandwidth,
            "peak": mem.peak_bandwidth,
            "num_channels": mem.num_channels,
            "channels_used": sum(
                1
                for c in range(mem.num_channels)
                if int(stats[str(c)].get("num_reads_done", 0)) > 0
            ),
            "distinct": len(set(addrs.tolist())),
        }
    logger.info(
        "%-14s %5d bursts (%4d distinct) %6d cycles %7.1f GB/s (%4.0f%% peak) channels %d/%d  %s",
        result["label"],
        result["events"],
        result["distinct"],
        result["cycles"],
        result["bw"],
        100 * result["bw"] / result["peak"],
        result["channels_used"],
        result["num_channels"],
        note,
    )
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    with pydramsim3.Memory.from_config(CONFIG) as probe:
        channels = probe.num_channels
        burst = probe.burst_size
        peak = probe.peak_bandwidth
        logger.info(
            "config=%s  channels=%d  burst=%dB  tCK=%.2f ns  peak=%.0f GB/s",
            CONFIG,
            channels,
            burst,
            probe.clock_period,
            peak,
        )
        # Consecutive bytes that stay on one channel.
        c0 = probe.channel_of(BASE)
        span = 0
        while probe.channel_of(BASE + span) == c0:
            span += burst
        logger.info("channel granularity: %d KiB (%d bursts)", span // 1024, span // burst)

    idx = np.arange(BURSTS)
    rng = np.random.default_rng(0)

    linear = (BASE + idx * burst).astype(np.uint64)
    # 8 KiB apart: same column/bank on the next row, so every burst opens a row.
    strided = (BASE + idx * 8192).astype(np.uint64)
    # Shuffled inside a 4 MiB window: touches all channels, no locality.
    # np.unique sorts, so shuffle again after de-duplicating -- otherwise
    # "random" silently becomes an ascending (sequential) walk.
    pool = np.unique(
        (BASE + rng.integers(0, (4 << 20) // burst, BURSTS * 4) * burst).astype(np.uint64)
    )
    random = rng.permutation(pool)[:BURSTS]
    # Confined to channel 0.
    with pydramsim3.Memory.from_config(CONFIG) as probe:
        one_ch: list[int] = []
        addr = BASE
        while len(one_ch) < BURSTS:
            if probe.channel_of(addr) == 0:
                one_ch.append(addr)
            addr += burst
    single = np.asarray(one_ch, dtype=np.uint64)
    # Row-buffer reuse: 32 addresses, revisited.  Not a bandwidth number.
    reuse = (BASE + (idx % (span // burst)) * burst).astype(np.uint64)

    lin = _run(linear, "linear", "sequential 64 B")
    st = _run(strided, "stride-8KiB", "row activate per burst")
    rnd = _run(random, "random-4MiB", "no locality")
    one = _run(single, "one-channel", "7 of 8 channels idle")
    r = _run(reuse, "row-reuse", "same row, NOT a bandwidth result")

    logger.info(
        "linear vs stride-8KiB: %.1fx; linear vs random: %.1fx; linear vs one-channel: %.1fx",
        lin["bw"] / st["bw"],
        lin["bw"] / rnd["bw"],
        lin["bw"] / one["bw"],
    )

    # Contract: linear traffic on this map already uses the whole stack.
    assert lin["channels_used"] == channels
    assert lin["bw"] > peak * 0.90, "sequential walk should approach peak"
    # Stride 8 KiB and single-channel must be far below peak.
    assert st["bw"] < peak * 0.25
    assert one["bw"] < peak * 0.30 and one["channels_used"] == 1
    # Row reuse exceeds the pin bandwidth: DRAMsim3 counts served bursts.
    assert r["bw"] > peak * 1.05 and r["distinct"] == span // burst
    for res in (lin, st, rnd, one):
        assert res["bw"] <= peak * 1.05, f"{res['label']}: {res['bw']:.1f} > {peak:.1f}"


if __name__ == "__main__":
    main()
