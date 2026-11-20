#!/usr/bin/env python3
"""Hardware prefetching against DRAMsim3.

A prefetcher issues reads *before* the consumer needs them, so the DRAM
latency is hidden behind compute.  With this library that is just
"submit early and reconcile later", but three behaviours decide whether
it works:

1. **A prefetch in flight absorbs the demand request.**  Submitting the
   same address twice while the first is outstanding yields two
   completions that share one DRAM command and one timestamp.  You do not
   need software de-duplication; you *do* need to accept that both
   callbacks fire.

2. **A prefetch that already retired is a real re-read.**  Once the
   completion has been consumed the line is gone from DRAMsim3's tables,
   so the demand request issues a second access.  Keep prefetched lines
   in a software buffer and serve the demand from there.

3. **Prefetches compete for the outstanding window.**  With
   ``outstanding_cap`` set, a burst of prefetches can occupy every credit
   and starve demand traffic.  Reserve headroom, or use a stricter cap for
   prefetches.

Measured on DDR4-2400 (1 burst per tile, 60 DRAM cycles of compute per
tile, 64 tiles):

  lookahead   last-tile cycle   speedup
          0             5654      1.00x   (read, compute, read, ...)
          1             3783      1.49x
          4             3603      1.57x
          8             3363      1.68x
         16             2883      1.96x
         32             1923      2.94x   (approaches the compute bound)

Run ``python examples/prefetch.py``.
"""

from __future__ import annotations

import logging

import pydramsim3

logger = logging.getLogger("prefetch")

CONFIG = "DDR4_8Gb_x8_2400"
BASE = 0x100000
BURST = 64
TILES = 64
COMPUTE_DRAM_CYCLES = 60


def run(lookahead: int) -> dict:
    """Consume TILES bursts, each followed by COMPUTE_DRAM_CYCLES of work.

    ``lookahead=0`` is strictly sequential (read, then compute).  A deeper
    lookahead keeps that many reads in flight while compute runs.

    Time model: ``mem.advance(mem.cycles(1))`` advances the DRAM clock, which is also the
    simulation clock here (1 core cycle == 1 DRAM cycle for this example).
    A tile's *demand* time is when the consumer can start compute, i.e.
    max(arrival, previous compute end) -- not the raw arrival, which can be
    earlier when prefetching.
    """
    with pydramsim3.Memory.from_config(CONFIG) as mem:
        burst = mem.burst_size
        arrive: dict[int, int] = {}
        issued = 0

        def issue_one() -> None:
            nonlocal issued
            mem.submit(BASE + issued * burst, False, tag=issued)
            issued += 1

        while issued < min(lookahead + 1, TILES):
            issue_one()

        tile = 0
        ready_at = 0
        stall_total = 0
        while tile < TILES:
            while tile not in arrive:
                before = mem.current_cycle
                events = mem.wait()
                for ev in events:
                    arrive[ev.tag] = ev.cycle
                if not mem.busy:
                    break
                if mem.current_cycle == before:
                    break
            # The consumer cannot start before the previous compute ends.
            start = max(arrive.get(tile, mem.current_cycle), ready_at)
            stall_total += start - ready_at
            ready_at = start + COMPUTE_DRAM_CYCLES
            if ready_at > mem.current_cycle:
                mem.advance(mem.cycles(ready_at - mem.current_cycle))
            tile += 1
            while issued < TILES and issued <= tile + lookahead:
                issue_one()
        (mem.advance(mem.idle()), mem.take_events())[1]
        present = [i for i in range(TILES) if i in arrive]
        gaps = [arrive[b] - arrive[a] for a, b in zip(present, present[1:])]
        return {
            "lookahead": lookahead,
            "last": ready_at,
            "stall": stall_total,
            "mean_gap": sum(gaps) / len(gaps) if gaps else 0.0,
            "max_gap": max(gaps) if gaps else 0,
            "dram_cycles": mem.current_cycle,
            "bw": mem.stats().bandwidth,
        }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    with pydramsim3.Memory.from_config(CONFIG) as probe:
        logger.info(
            "config=%s  burst=%dB  tile=%d bursts  compute=%d DRAM cycles  tiles=%d",
            CONFIG,
            probe.burst_size,
            1,
            COMPUTE_DRAM_CYCLES,
            TILES,
        )

    rows = []
    logger.info(
        "%-9s %11s %9s %8s %7s %8s",
        "lookahead",
        "last tile",
        "mean gap",
        "max gap",
        "GB/s",
        "speedup",
    )
    baseline = None
    for lookahead in (0, 1, 2, 4, 8, 16, 32):
        r = run(lookahead)
        if baseline is None:
            baseline = r["last"]
        r["speedup"] = baseline / r["last"]
        rows.append(r)
        logger.info(
            "%-9d %11d %9.1f %8d %7.1f %7.2fx",
            r["lookahead"],
            r["last"],
            r["mean_gap"],
            r["max_gap"],
            r["bw"],
            r["speedup"],
        )

    # Prefetching must pay off, and must plateau at the compute bound:
    # once DRAM finishes each read inside its compute window, adding more
    # lookahead cannot help.
    seq, shallow, deep = rows[0], rows[1], rows[-1]
    assert shallow["last"] < seq["last"] * 0.8, "even lookahead 1 must help"
    assert deep["last"] <= seq["last"] * 0.75, "deep prefetch should approach compute-bound"
    floor = TILES * COMPUTE_DRAM_CYCLES
    assert deep["last"] <= floor * 1.05, (
        f"deep prefetch should reach the compute floor {floor}, got {deep['last']}"
    )
    # Beyond the plateau, extra lookahead buys nothing.
    assert rows[2]["last"] == rows[-1]["last"], "lookahead past the plateau is free but useless"

    logger.info("")
    logger.info(
        "compute-bound floor: %d tiles x %d cycles = %d",
        TILES,
        COMPUTE_DRAM_CYCLES,
        TILES * COMPUTE_DRAM_CYCLES,
    )
    logger.info(
        "deep lookahead reaches %d: %.0f%% of sequential, %.1f%% above the floor",
        deep["last"],
        100 * deep["last"] / seq["last"],
        100 * (deep["last"] / (TILES * COMPUTE_DRAM_CYCLES) - 1),
    )


if __name__ == "__main__":
    main()
