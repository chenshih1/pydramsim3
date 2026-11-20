#!/usr/bin/env python3
"""Burst-granularity access: what it costs, and what it does not.

A "burst" is DRAMsim3's minimum transfer (64 B for DDR4/HBM).  The natural
question is whether issuing one burst per request is slow.  Measured here
on DDR4-2400 (19.3 GB/s peak) and HBM2 (256 GB/s peak):

1. **Bandwidth does not care about request size.**  Issuing 8192 bursts as
   8192 x 64 B or as 32 x 16 KiB gives byte-identical DRAM time.  The
   controller sees bursts either way.

2. **Only the Python round trip changes.**  Per-burst submit costs ~1 us;
   wall clock across 512 KiB goes from 76 ms (per burst) to 67 ms
   (16 KiB requests).  That is 9% -> 0% overhead, irrelevant next to the
   67 ms of ClockTick.

3. **Latency absolutely does care about how many are in flight.**  One
   burst has ~23 cycles of latency, but a single outstanding burst only
   reaches 17% of peak.  Saturation needs a deep window:

   DDR4-2400   window   1 -> 17% util, mean latency  23 cyc
               window   8 -> 64%
               window  64 -> 77% (saturated), latency 314 cyc
   HBM2 (8ch)  window   1 ->  1% util
               window  32 -> 18%
               window 264 -> 90% (hardware cap)

   Throughput is bought with latency, per Little's law.  Per-burst access
   is not slow when the window is deep; issuing one at a time is the trap.

Run ``python examples/burst_granularity.py``.
"""

from __future__ import annotations

import logging
import time

import numpy as np

import pydramsim3

logger = logging.getLogger("burst")

BASE = 1 << 20
TOTAL_BURSTS = 8192


def _granularity_sweep(config: str, total: int = TOTAL_BURSTS) -> list[dict]:
    """Same bytes, different request sizes: DRAM time must not change."""
    out = []
    for bursts_per_req in (1, 4, 16, 64, 256):
        with pydramsim3.Memory.from_config(config) as mem:
            burst = mem.burst_size
            n_req = total // bursts_per_req
            limit = mem.memory_size - (1 << 20)
            addrs = [BASE + (i * bursts_per_req * burst) % limit for i in range(n_req)]

            t0 = time.perf_counter()
            for a in addrs:
                if bursts_per_req == 1:
                    mem.submit(a, False)
                else:
                    mem.submit_range(a, bursts_per_req, burst, False)
            submit_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            events = (mem.advance(mem.idle()), mem.take_events())[1]
            drain_s = time.perf_counter() - t0

            out.append(
                {
                    "bytes": bursts_per_req * burst,
                    "reqs": n_req,
                    "events": len(events),
                    "cycles": mem.current_cycle,
                    "bw": mem.stats().bandwidth,
                    "peak": mem.peak_bandwidth,
                    "submit_s": submit_s,
                    "drain_s": drain_s,
                }
            )
    return out


def _window_sweep(config: str, total: int = 2048) -> list[dict]:
    """Burst-at-a-time with a finite window: latency vs utilization."""
    out = []
    for window in (1, 2, 4, 8, 16, 32, 64, 128, 264):
        with pydramsim3.Memory.from_config(config, outstanding_cap=window) as mem:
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
            out.append(
                {
                    "window": window,
                    "events": len(events),
                    "mean": float(lat.mean()),
                    "p50": float(np.percentile(lat, 50)),
                    "p99": float(np.percentile(lat, 99)),
                    "max": int(lat.max()),
                    "cycles": mem.current_cycle,
                    "bw": mem.stats().bandwidth,
                    "peak": mem.peak_bandwidth,
                }
            )
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    for config in ("DDR4_8Gb_x8_2400", "HBM2_8Gb_x128"):
        logger.info("")
        logger.info("=== %s: request granularity (same %d bursts) ===", config, TOTAL_BURSTS)
        rows = _granularity_sweep(config)
        logger.info(
            "%-10s %6s %7s %8s %7s %5s %9s %9s",
            "bytes/req",
            "reqs",
            "events",
            "cycles",
            "GB/s",
            "util",
            "submit",
            "drain",
        )
        for r in rows:
            logger.info(
                "%-10d %6d %7d %8d %7.1f %4.0f%% %8.1fms %8.1fms",
                r["bytes"],
                r["reqs"],
                r["events"],
                r["cycles"],
                r["bw"],
                100 * r["bw"] / r["peak"],
                r["submit_s"] * 1e3,
                r["drain_s"] * 1e3,
            )

        # The controller sees bursts, so DRAM time is identical.
        cycles = {r["cycles"] for r in rows}
        assert len(cycles) == 1, f"DRAM cycles changed with request size: {cycles}"
        assert all(r["events"] == rows[0]["events"] for r in rows)
        assert abs(rows[-1]["bw"] - rows[0]["bw"]) < 1e-9
        # Only the Python-side submit scales with request count.
        assert rows[-1]["submit_s"] < rows[0]["submit_s"]

        logger.info("")
        logger.info("=== %s: burst-at-a-time, outstanding window ===", config)
        wins = _window_sweep(config)
        logger.info(
            "%-7s %7s %8s %6s %6s %6s %8s %7s %5s",
            "window",
            "events",
            "mean",
            "p50",
            "p99",
            "max",
            "cycles",
            "GB/s",
            "util",
        )
        for r in wins:
            logger.info(
                "%-7d %7d %8.1f %6.0f %6.0f %6d %8d %7.1f %4.0f%%",
                r["window"],
                r["events"],
                r["mean"],
                r["p50"],
                r["p99"],
                r["max"],
                r["cycles"],
                r["bw"],
                100 * r["bw"] / r["peak"],
            )

        one, deep = wins[0], wins[-1]
        assert one["bw"] < one["peak"] * 0.5, "a single outstanding burst cannot saturate"
        assert deep["bw"] > one["bw"] * 2, "a deep window must raise throughput"
        assert deep["mean"] > one["mean"], "throughput is bought with latency"
        assert all(r["events"] == wins[0]["events"] for r in wins)


if __name__ == "__main__":
    main()
