"""DES-side primitives: step() and clock-domain conversion.

The host runs on its own clock and DRAMsim3 counts DRAM cycles; a DES
scheduler also needs to compare "DRAM's next event" against its own heap.
These three additions cover that without changing the existing surface.
"""

from __future__ import annotations

import pytest

from pydramsim3 import Memory

HBM1 = "HBM1_4Gb_x128"  # tCK = 2.0 ns, 8 channels
DDR4 = "DDR4_8Gb_x8_2400"  # tCK = 0.83 ns


# -- clock domains ---------------------------------------------------------


def test_cycles_to_ns_uses_tck() -> None:
    with Memory.from_config(HBM1) as mem:
        assert mem.clock_period == pytest.approx(2.0)
        assert mem.cycles_to_ns(100) == pytest.approx(200.0)
        assert mem.cycles_to_ns(0) == 0.0


def test_ns_to_cycles_floors() -> None:
    with Memory.from_config(HBM1) as mem:
        assert mem.ns_to_cycles(200.0) == 100
        assert mem.ns_to_cycles(201.0) == 100  # floor
        assert mem.ns_to_cycles(0.0) == 0


def test_cycle_ns_round_trip() -> None:
    for config in (HBM1, DDR4):
        with Memory.from_config(config) as mem:
            for n in (0, 1, 17, 1234, 100_000):
                assert mem.ns_to_cycles(mem.cycles_to_ns(n)) == n


# -- step ------------------------------------------------------------------


def test_step_returns_cycles_and_events() -> None:
    with Memory.from_config(DDR4) as mem:
        mem.submit(0x1000, False, tag=7)
        n, events = mem.step(mem.completion())
        assert n > 0
        assert len(events) == 1
        assert events[0].tag == 7
        assert events[0].cycle == n


def test_step_matches_advance_then_take() -> None:
    def via_step():
        with Memory.from_config(DDR4) as mem:
            for i in range(8):
                mem.submit(0x1000 + i * 64, False)
            return mem.step(mem.idle())

    def via_two_calls():
        with Memory.from_config(DDR4) as mem:
            for i in range(8):
                mem.submit(0x1000 + i * 64, False)
            n = mem.advance(mem.idle())
            return n, mem.take_events()

    n1, e1 = via_step()
    n2, e2 = via_two_calls()
    assert n1 == n2
    assert [(e.addr, e.cycle) for e in e1] == [(e.addr, e.cycle) for e in e2]


def test_step_includes_previously_uncollected_events() -> None:
    with Memory.from_config(DDR4) as mem:
        mem.submit(0x1000, False, tag=1)
        mem.submit(0x2000, False, tag=2)
        mem.advance(mem.completion())
        # First event is buffered but not taken; step must return it too.
        n, events = mem.step(mem.idle())
        assert n > 0
        assert sorted(e.tag for e in events) == [1, 2]


def test_step_can_be_used_as_a_des_loop() -> None:
    """The intended pattern: advance to the next DRAM event, handle it."""
    with Memory.from_config(DDR4) as mem:
        for i in range(16):
            mem.submit(0x1000 + i * 4096, False, tag=i)
        seen: list[int] = []
        guard = 0
        while mem.busy and guard < 100:
            guard += 1
            _, events = mem.step(mem.completion())
            seen.extend(e.tag for e in events)
        assert sorted(seen) == list(range(16))
        assert not mem.busy


def test_step_validates_its_condition() -> None:
    mem = Memory.from_config(DDR4)
    try:
        with pytest.raises(ValueError, match="must be >= 0"):
            mem.step(mem.cycles(-1))
    finally:
        mem.close()


# -- runaway deadline guard ------------------------------------------------


def test_far_deadline_is_rejected_not_hung() -> None:
    """A huge ``until`` used to tick for real (2**63 cycles ~ 670k years).

    DRAMsim3 advances ~440 ns per cycle, so a mistyped deadline must fail
    fast instead of looking like a hang.
    """
    mem = Memory.from_config(DDR4)
    try:
        with pytest.raises(ValueError, match=r"over the .* cap"):
            mem.advance(mem.until(1 << 63))
        with pytest.raises(ValueError, match=r"over the .* cap"):
            mem.advance(mem.until(10**9))
    finally:
        mem.close()


def test_deadline_just_inside_the_cap_is_allowed() -> None:
    mem = Memory.from_config(DDR4)
    try:
        # The guard is a ceiling on the *distance*, not on the absolute cycle.
        mem.advance(mem.cycles(10))
        assert mem.advance(mem.until(mem.current_cycle + 10_000)) >= 0
    finally:
        mem.close()


def test_past_deadline_is_still_a_no_op() -> None:
    mem = Memory.from_config(DDR4)
    try:
        mem.advance(mem.cycles(100))
        assert mem.advance(mem.until(0)) == 0
        assert mem.current_cycle == 100
    finally:
        mem.close()


# -- clock conversion rejects nonsense ------------------------------------


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda m: m.cycles_to_ns(-5), "must be >= 0"),
        (lambda m: m.ns_to_cycles(-1.0), "must be >= 0"),
        (lambda m: m.ns_to_cycles(float("nan")), "must be >= 0"),
    ],
)
def test_clock_conversion_rejects_bad_input(call, match) -> None:
    """A negative cycle count would wrap to a huge unsigned value inside."""
    mem = Memory.from_config(DDR4)
    try:
        with pytest.raises(ValueError, match=match):
            call(mem)
    finally:
        mem.close()
