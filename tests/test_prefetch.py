"""Prefetching semantics (see examples/prefetch.py).

Three behaviours decide whether a software prefetcher works on top of this
library, and all three are easy to get wrong:

1. an in-flight prefetch absorbs a demand request to the same address;
2. a retired prefetch does NOT -- the demand request re-reads DRAM;
3. prefetches share the outstanding window with demand traffic.
"""

from __future__ import annotations

from pydramsim3 import Memory

CONFIG = "DDR4_8Gb_x8_2400"
BASE = 0x100000


def _mem(**kw) -> Memory:
    return Memory.from_config(CONFIG, **kw)


def test_inflight_prefetch_absorbs_the_demand_request() -> None:
    """Same address twice while outstanding -> one DRAM command, one time."""
    mem = _mem()
    try:
        mem.submit(BASE, False, tag=1)  # prefetch
        mem.submit(BASE, False, tag=2)  # demand, arrives while 1 is in flight
        events = (mem.advance(mem.idle()), mem.take_events())[1]
        stats = mem.raw_stats(refresh=False)["0"]
        assert sorted(e.tag for e in events) == [1, 2]
        assert int(stats["num_read_cmds"]) == 1, "the in-flight read is reused"
        assert events[0].cycle == events[1].cycle
        assert events[0].latency == events[1].latency
    finally:
        mem.close()


def test_retired_prefetch_does_not_satisfy_a_later_demand() -> None:
    """Once consumed, the line is gone: a later read costs a new command."""
    mem = _mem()
    try:
        mem.submit(BASE, False, tag=1)
        (mem.advance(mem.idle()), mem.take_events())[1]
        assert int(mem.raw_stats(refresh=False)["0"]["num_read_cmds"]) == 1

        mem.submit(BASE, False, tag=2)
        (mem.advance(mem.idle()), mem.take_events())[1]
        # A new epoch is how DRAMsim3 exposes a fresh count (raw_stats cache
        # returns the first snapshot otherwise).
        mem.reset_stats()
        mem.submit(BASE, False, tag=3)
        (mem.advance(mem.idle()), mem.take_events())[1]
        stats = mem.raw_stats()["0"]
        assert int(stats["num_read_cmds"]) == 1, "the re-read issued its own command"
    finally:
        mem.close()


def test_prefetched_data_must_be_buffered_by_the_host() -> None:
    """The correct pattern: keep prefetched lines, serve demand from them."""
    mem = _mem()
    try:
        burst = mem.burst_size
        lines = [BASE + i * burst for i in range(8)]
        buffer: set[int] = set()

        # Prefetch everything.
        for i, addr in enumerate(lines):
            mem.submit(addr, False, tag=i)
        for ev in (mem.advance(mem.idle()), mem.take_events())[1]:
            buffer.add(ev.addr)

        assert buffer == set(lines)
        cmds_after_prefetch = int(mem.raw_stats(refresh=False)["0"]["num_read_cmds"])
        assert cmds_after_prefetch == 8

        # Demand accesses hit the software buffer: no new DRAM traffic.
        for addr in lines:
            assert addr in buffer
        assert int(mem.raw_stats(refresh=False)["0"]["num_read_cmds"]) == 8
    finally:
        mem.close()


def test_prefetch_shares_the_outstanding_window() -> None:
    """Prefetches can consume every credit and starve demand traffic."""
    cap = 8
    mem = _mem(outstanding_cap=cap)
    try:
        parked = mem.submit_range(BASE + 0x100000, cap, mem.burst_size, False, tag=99)
        assert parked == cap, "prefetches fill the window"
        # A demand request now finds no credit.
        assert mem.submit(BASE, False, tag=1) is None
        (mem.advance(mem.idle()), mem.take_events())[1]
    finally:
        mem.close()


def test_reserving_headroom_keeps_demand_admitted() -> None:
    """Leaving slack for demand traffic is what a real prefetcher does."""
    cap = 16
    reserve = 4
    mem = _mem(outstanding_cap=cap)
    try:
        prefetch_cap = cap - reserve
        parked = mem.submit_range(BASE + 0x100000, prefetch_cap, mem.burst_size, False, tag=99)
        assert parked == prefetch_cap
        # Reserve still admits demand requests.
        assert mem.submit(BASE, False, tag=1) is not None
        (mem.advance(mem.idle()), mem.take_events())[1]
        assert mem.in_flight == 0
    finally:
        mem.close()


def _pipeline(lookahead: int, tiles: int = 48, compute: int = 60) -> int:
    """Tile loop with prefetch lookahead; returns the cycle the last tile is ready."""
    mem = _mem()
    try:
        burst = mem.burst_size
        arrive: dict[int, int] = {}
        issued = 0

        def issue_one() -> None:
            nonlocal issued
            mem.submit(BASE + issued * burst, False, tag=issued)
            issued += 1

        while issued < min(lookahead + 1, tiles):
            issue_one()

        tile = 0
        ready_at = 0
        while tile < tiles:
            while tile not in arrive:
                before = mem.current_cycle
                for ev in mem.wait():
                    arrive[ev.tag] = ev.cycle
                if not mem.busy or mem.current_cycle == before:
                    break
            start = max(arrive.get(tile, mem.current_cycle), ready_at)
            ready_at = start + compute
            if ready_at > mem.current_cycle:
                mem.advance(mem.cycles(ready_at - mem.current_cycle))
            tile += 1
            while issued < tiles and issued <= tile + lookahead:
                issue_one()
        (mem.advance(mem.idle()), mem.take_events())[1]
        return ready_at
    finally:
        mem.close()


def test_prefetching_beats_sequential_and_reaches_the_compute_floor() -> None:
    tiles, compute = 48, 60
    sequential = _pipeline(0, tiles, compute)
    deep = _pipeline(16, tiles, compute)
    floor = tiles * compute

    assert deep < sequential, "prefetching must help"
    assert deep <= floor * 1.1, f"deep lookahead should reach {floor}, got {deep}"
    # Even one tile of lookahead removes the row-activation stall.
    assert _pipeline(1, tiles, compute) < sequential


def test_excessive_lookahead_does_not_beat_the_floor() -> None:
    """Past the plateau, more prefetch depth is wasted work, not faster."""
    tiles, compute = 32, 60
    a = _pipeline(8, tiles, compute)
    b = _pipeline(32, tiles, compute)
    assert b >= tiles * compute * 0.95
    assert b <= a + compute, "no meaningful gain past the plateau"
