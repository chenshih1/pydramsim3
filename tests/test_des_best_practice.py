"""Executable form of docs/des_best_practice.md.

Not tests of new features: these guard the *host contract*.  If library
behaviour drifts (e.g. wait() starts returning the whole backlog), these
fail first.
"""

from __future__ import annotations

import numpy as np

from pydramsim3 import Memory

HBM1 = "HBM1_4Gb_x128"
DDR4 = "DDR4_8Gb_x8_2400"


# -- 1. outstanding_cap decides whether bandwidth is real -------------------


def _saturate(cap, config: str = HBM1, total: int = 4096) -> tuple[int, float]:
    mem = Memory.from_config(config, outstanding_cap=cap)
    try:
        addrs = (0x1000 + np.arange(total) * 64).astype(np.uint64)
        mem.submit_trace(addrs, np.zeros(total, dtype=bool))
        mem.advance(mem.idle())
        mem.take_events()
        return mem.current_cycle, mem.stats().utilization
    finally:
        mem.close()


def test_hardware_window_is_not_slower_than_unbounded() -> None:
    """An unbounded window can only look faster; it allows >hw concurrency."""
    cycles_hw, util_hw = _saturate("hw")
    cycles_unbounded, util_unbounded = _saturate(None)
    assert cycles_unbounded <= cycles_hw
    assert util_hw > 0.5
    assert util_unbounded >= util_hw


def test_tight_window_is_much_slower() -> None:
    """An over-tight cap throttles: this is the signal it is modelling a limit."""
    cycles_hw, _ = _saturate("hw")
    cycles_tight, util_tight = _saturate(64)
    assert cycles_tight > cycles_hw * 1.5
    assert util_tight < 0.6


# -- 2. wait() gives the earliest timestamp; take_events() gives all --------


def test_wait_is_single_timestamp_take_events_is_backlog() -> None:
    mem = Memory.from_config(DDR4)
    try:
        for i in range(6):
            mem.submit(0x1000 + i * 4096, False, tag=i)
        mem.advance(mem.idle())
        first = mem.wait()
        rest = mem.take_events()
        assert len(first) == 1
        assert len(rest) == 5
        assert first[0].cycle < rest[0].cycle
    finally:
        mem.close()


def test_wait_loop_can_react_at_every_timestamp() -> None:
    """The DES-critical property: one wakeup per completion timestamp."""
    mem = Memory.from_config(DDR4)
    try:
        for i in range(8):
            mem.submit(0x1000 + i * 4096, False)
        stamps: list[int] = []
        guard = 0
        while mem.busy and guard < 100:
            guard += 1
            events = mem.wait()
            if not events:
                break
            stamps.append(events[0].cycle)
        assert len(stamps) == 8, "each request completes at its own time"
        assert stamps == sorted(stamps)
        assert len(set(stamps)) > 1
    finally:
        mem.close()


# -- 3. rejected submits need the right wait -------------------------------


def test_reject_waits_use_credit_then_accept() -> None:
    mem = Memory.from_config(HBM1, outstanding_cap=8)
    try:
        events: list = []
        for i in range(32):
            addr = 0x1000 + i * 64
            while mem.submit(addr, False, tag=i) is None:
                cap = mem.outstanding_cap
                if cap > 0 and mem.in_flight >= cap:
                    mem.advance(mem.credit(cap))
                else:
                    mem.advance(mem.accept(addr, False))
                events += mem.take_events()
        mem.advance(mem.idle())
        events += mem.take_events()
        assert len(events) == 32
    finally:
        mem.close()


# -- 4. busy is callback tracking, not "DRAM idle" -------------------------


def test_busy_false_does_not_mean_write_buffer_drained() -> None:
    mem = Memory.from_config(DDR4)
    try:
        for i in range(40):
            mem.submit(0x1000 + i * 64, True)
        mem.advance(mem.idle())
        assert not mem.busy
        assert not mem.will_accept(0x9000, True), "write buffer still full"
        mem.take_events()
    finally:
        mem.close()


# -- 5. statistics must sum channels ---------------------------------------


def test_stats_sums_every_channel() -> None:
    mem = Memory.from_config("HBM2_8Gb_x128")
    try:
        n = 512
        addrs = (0x1000 + np.arange(n) * 64).astype(np.uint64)
        mem.submit_trace(addrs, np.zeros(n, dtype=bool))
        mem.advance(mem.idle())
        mem.take_events()
        total = mem.stats().bandwidth
        ch0 = float(mem.raw_stats(refresh=False)["0"]["average_bandwidth"])
        assert total > ch0 * 2, "8 channels must sum to far more than one"
    finally:
        mem.close()


# -- 6. core-cycle conversion must accumulate the remainder ----------------


def test_per_cycle_truncation_loses_time() -> None:
    mem = Memory.from_config(DDR4)  # tCK = 0.83 ns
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
        assert naive < exact, "truncating every cycle must drift behind"
        assert abs(exact - n * tck * ghz) <= 1
    finally:
        mem.close()


# -- 7. the template itself stays valid ------------------------------------


def test_reference_loop_completes_every_burst() -> None:
    tiles, bursts, compute = 8, 32, 20
    mem = Memory.from_config(HBM1, outstanding_cap="hw")
    events = 0
    try:
        for t in range(tiles):
            base = 0x1000 + t * bursts * 64
            i = 0
            while i < bursts:
                if mem.submit(base + i * 64, False, tag=i) is not None:
                    i += 1
                    continue
                cap = mem.outstanding_cap
                if cap > 0 and mem.in_flight >= cap:
                    mem.advance(mem.credit(cap))
                else:
                    mem.advance(mem.accept(base + i * 64, False))
                events += len(mem.take_events())
            while mem.busy:
                _, evs = mem.step(mem.completion())
                events += len(evs)
            mem.advance(mem.cycles(compute))
        mem.advance(mem.idle())
        events += len(mem.take_events())
        assert events == tiles * bursts
        assert mem.in_flight == 0
        assert mem.unmatched_callbacks == 0
    finally:
        mem.close()
