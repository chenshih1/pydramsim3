#!/usr/bin/env python3
"""DES modelling best practices, runnable form.

Mirrors docs/des_best_practice.md.  Every claim is an assertion, so a
change in library behaviour fails here first.

Run ``python examples/des_best_practice.py``.
"""

from __future__ import annotations

import logging

from pydramsim3 import Memory, Window

logger = logging.getLogger("des_practice")

CONFIG = "HBM1_4Gb_x128"
TILE_BURSTS = 64
COMPUTE_CYCLES = 40
TILES = 20


# ---------------------------------------------------------------------------
# Template: one accelerator tile loop
# ---------------------------------------------------------------------------


def simulate(
    config: str = CONFIG,
    tiles: int = TILES,
    tile_bursts: int = TILE_BURSTS,
    compute_cycles: int = COMPUTE_CYCLES,
    core_ghz: float = 1.0,
) -> dict:
    """A standard DES host loop.

    * ``outstanding_cap=Window.HARDWARE`` -- the window equals the hardware queue depth
    * a rejected submit distinguishes "window full" from "DRAM backpressure"
    * ``step(completion())`` returns cycles and events in one call
    * core cycles accumulate the fractional remainder
    """
    mem = Memory.from_config(config, outstanding_cap=Window.HARDWARE)
    tck = mem.clock_period
    acc = 0.0
    host_cycles = 0
    total_events = 0

    def advance_host(dram_cycles: int) -> int:
        nonlocal acc, host_cycles
        acc += dram_cycles * tck * core_ghz
        whole = int(acc)
        acc -= whole
        host_cycles += whole
        return whole

    try:
        for tile in range(tiles):
            base = 0x1000 + tile * tile_bursts * 64
            i = 0
            while i < tile_bursts:
                if mem.submit(base + i * 64, False, tag=i) is not None:
                    i += 1
                    continue
                cap = mem.outstanding_cap
                if cap > 0 and mem.in_flight >= cap:
                    mem.advance(mem.credit(cap))
                else:
                    mem.advance(mem.accept(base + i * 64, False))
                total_events += len(mem.take_events())

            while mem.busy:
                cycles, events = mem.step(mem.completion())
                total_events += len(events)
                advance_host(cycles)

            mem.advance(mem.cycles(compute_cycles))
            advance_host(compute_cycles)

        mem.advance(mem.idle())
        total_events += len(mem.take_events())

        stats = mem.stats()
        return {
            "tiles": tiles,
            "bursts": tiles * tile_bursts,
            "events": total_events,
            "host_cycles": host_cycles,
            "dram_cycles": mem.current_cycle,
            "bandwidth": stats.bandwidth,
            "utilization": stats.utilization,
            "energy_pj": stats.energy_pj,
        }
    finally:
        mem.close()


# ---------------------------------------------------------------------------
# Demonstrations: one per claim in the doc
# ---------------------------------------------------------------------------


def demo_window_matters() -> None:
    """outstanding_cap decides whether the reported bandwidth is real."""
    logger.info("")
    logger.info("== 1. outstanding_cap ==")

    def run(cap) -> tuple[int, float]:
        mem = Memory.from_config(CONFIG, outstanding_cap=cap)
        try:
            total = 512 * 20
            addrs = (0x1000 + __import__("numpy").arange(total) * 64).astype(
                __import__("numpy").uint64
            )
            mem.submit_trace(addrs, __import__("numpy").zeros(total, dtype=bool))
            mem.advance(mem.idle())
            mem.take_events()
            return mem.current_cycle, mem.stats().utilization
        finally:
            mem.close()

    for cap in (None, "hw", 64):
        cycles, util = run(cap)
        logger.info("  cap=%-5s cycles=%5d  util=%3.0f%%", str(cap), cycles, 100 * util)

    unbounded = run(None)[0]
    hardware = run("hw")[0]
    assert hardware >= unbounded, "an unbounded window can only look faster"
    assert run(64)[0] > hardware * 1.5, "an over-tight window must be much slower"


def demo_wait_vs_take() -> None:
    """wait() returns the earliest timestamp; take_events() returns all."""
    logger.info("")
    logger.info("== 2. wait() vs take_events() ==")
    mem = Memory.from_config("DDR4_8Gb_x8_2400")
    try:
        for i in range(6):
            mem.submit(0x1000 + i * 4096, False, tag=i)
        mem.advance(mem.idle())  # all done; 6 timestamps buffered
        first = mem.wait()
        rest = mem.take_events()
        logger.info(
            "  wait()        -> %d 个, cycles=%s",
            len(first),
            [e.cycle for e in first],
        )
        logger.info(
            "  take_events() -> %d 个, cycles=%s",
            len(rest),
            [e.cycle for e in rest],
        )
        assert len(first) == 1, "wait() hands back the earliest timestamp only"
        assert len(rest) == 5, "the rest stays buffered"
        assert first[0].cycle < rest[0].cycle
    finally:
        mem.close()


def demo_reject_reasons() -> None:
    """Window-full and DRAM-backpressure need different waits."""
    logger.info("")
    logger.info("== 3. two rejection reasons ==")
    mem = Memory.from_config("HBM1_4Gb_x128", outstanding_cap=8)
    try:
        submitted = 0
        events: list = []
        for i in range(32):
            addr = 0x1000 + i * 64
            while mem.submit(addr, False, tag=i) is None:
                cap = mem.outstanding_cap
                if cap > 0 and mem.in_flight >= cap:
                    mem.advance(mem.credit(cap))
                else:
                    mem.advance(mem.accept(addr, False))
                # Keep the events produced while waiting; dropping them loses completions
                events += mem.take_events()
            submitted += 1
        mem.advance(mem.idle())
        events += mem.take_events()
        logger.info("  window full -> credit(); DRAM backpressure -> accept()")
        logger.info("  submitted %d -> completed %d", submitted, len(events))
        assert submitted == 32
        assert len(events) == 32, f"expected 32 completions, got {len(events)}"
    finally:
        mem.close()


def demo_busy_is_not_idle() -> None:
    """busy tracks callbacks, not the write buffer."""
    logger.info("")
    logger.info("== 4. busy is not DRAM idle ==")
    mem = Memory.from_config("DDR4_8Gb_x8_2400")
    try:
        for i in range(40):
            mem.submit(0x1000 + i * 64, True)
        mem.advance(mem.idle())
        accepts = mem.will_accept(0x9000, True)
        logger.info("  after idle: busy=%s, will_accept(new_write)=%s", mem.busy, accepts)
        assert not mem.busy
        assert not accepts, "the write buffer is still full"
        mem.take_events()
    finally:
        mem.close()


def demo_stats_not_channel_zero() -> None:
    """stats() sums all channels; raw_stats()["0"] is one of them."""
    logger.info("")
    logger.info("== 5. statistics must sum channels ==")
    mem = Memory.from_config("HBM2_8Gb_x128")
    try:
        import numpy as np

        n = 512
        addrs = (0x1000 + np.arange(n) * 64).astype(np.uint64)
        mem.submit_trace(addrs, np.zeros(n, dtype=bool))
        mem.advance(mem.idle())
        mem.take_events()
        total = mem.stats().bandwidth
        ch0 = float(mem.raw_stats(refresh=False)["0"]["average_bandwidth"])
        logger.info(
            "  stats().bandwidth=%.1f GB/s; channel 0=%.1f GB/s (%.1fx gap)",
            total,
            ch0,
            total / ch0 if ch0 else 0,
        )
        assert total > ch0 * 2, "8 channels must sum to much more than one"
    finally:
        mem.close()


def demo_clock_accumulator() -> None:
    """Core-cycle conversion must keep the fractional remainder."""
    logger.info("")
    logger.info("== 6. clock-domain conversion ==")
    # DDR4-2400: tCK = 0.83 ns, so one DRAM cycle at 1.5 GHz is not a
    # whole number of core cycles -- per-cycle truncation really loses time.
    mem = Memory.from_config("DDR4_8Gb_x8_2400")
    try:
        tck = mem.clock_period
        ghz = 1.5
        n = 1000
        naive = sum(int(1 * tck * ghz) for _ in range(n))
        acc, exact = 0.0, 0
        for _ in range(n):
            acc += 1 * tck * ghz
            whole = int(acc)
            acc -= whole
            exact += whole
        logger.info("  %d DRAM cycles @%.1f GHz (tCK=%.2f ns):", n, ghz, tck)
        logger.info("    per-cycle truncation = %d", naive)
        logger.info("    accumulated          = %d", exact)
        logger.info("    exact                = %.0f", n * tck * ghz)
        assert naive < exact, "per-cycle truncation must lose cycles"
        assert abs(exact - n * tck * ghz) <= 1, "accumulator must not drift"
    finally:
        mem.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    result = simulate()
    logger.info("== template run ==")
    for k, v in result.items():
        logger.info("  %-12s %s", k, round(v, 3) if isinstance(v, float) else v)
    assert result["events"] == result["bursts"], "every burst must complete"

    demo_window_matters()
    demo_wait_vs_take()
    demo_reject_reasons()
    demo_busy_is_not_idle()
    demo_stats_not_channel_zero()
    demo_clock_accumulator()

    logger.info("")
    logger.info("all assertions passed.")


if __name__ == "__main__":
    main()
