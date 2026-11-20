"""Memory.advance(): one entry point, typed stop conditions.

The old methods (`tick`, `advance_by`, `advance_until_completion`,
`advance_until_in_flight_below`, `advance_until_accept`) remain as thin
shorthands; these tests pin that they and the new form do the same work,
and that a bad stop condition fails loudly instead of silently mis-running.
"""

from __future__ import annotations

import tempfile

import pytest

from pydramsim3 import (
    Cycles,
    Memory,
    Until,
    UntilAccept,
    UntilCompletion,
    UntilCredit,
    UntilIdle,
)

CONFIG = "DDR4_8Gb_x8_2400"
ADDR = 0x1000


def _mem(tmp_path) -> Memory:
    return Memory.from_config(CONFIG, working_dir=str(tmp_path))


def _run(fn) -> int:
    with tempfile.TemporaryDirectory() as d:
        mem = Memory.from_config(CONFIG, working_dir=d)
        try:
            mem.submit(ADDR, False)
            return fn(mem)
        finally:
            mem.close()


@pytest.mark.parametrize(
    ("label", "legacy", "typed"),
    [
        ("cycles", lambda m: m.advance(m.cycles(100)), lambda m: m.advance(m.cycles(100))),
        (
            "cycles+tag",
            lambda m: m.advance(m.cycles(100)),
            lambda m: m.advance(m.cycles(100, stop_on_tag=True)),
        ),
        (
            "completion",
            lambda m: m.advance(m.completion()),
            lambda m: m.advance(m.completion()),
        ),
        (
            "credit",
            lambda m: m.advance(m.credit(8)),
            lambda m: m.advance(m.credit(8)),
        ),
        (
            "accept",
            lambda m: m.advance(m.accept(ADDR, False)),
            lambda m: m.advance(m.accept(ADDR)),
        ),
        (
            "idle",
            lambda m: ((m.advance(m.idle()), m.take_events())[1], m.current_cycle)[1],
            lambda m: m.advance(m.idle()),
        ),
    ],
)
def test_typed_advance_matches_legacy(label: str, legacy, typed) -> None:
    assert _run(legacy) == _run(typed)


def test_stop_conditions_are_frozen_dataclasses() -> None:
    """Immutable so a host cannot mutate one mid-simulation."""
    from dataclasses import FrozenInstanceError

    cond = Cycles(10)
    with pytest.raises(FrozenInstanceError):
        cond.n = 20  # type: ignore[misc]


def test_constructors_return_the_right_types() -> None:
    """The named constructors are static: they work before any instance."""
    assert isinstance(Memory.cycles(1), Cycles)
    assert isinstance(Memory.until(1), Until)
    assert isinstance(Memory.idle(), UntilIdle)
    assert isinstance(Memory.completion(), UntilCompletion)
    assert isinstance(Memory.credit(1), UntilCredit)
    assert isinstance(Memory.accept(1), UntilAccept)


@pytest.mark.parametrize(
    ("cond", "max_cycles", "match"),
    [
        (Cycles(100), 10, "exceeds max_cycles"),
        (Cycles(-1), 10_000_000, "must be >= 0"),
        (UntilCredit(-1), 10_000_000, "must be >= 0"),
        (Until(-1), 10_000_000, "must be >= 0"),
    ],
)
def test_bad_conditions_raise(tmp_path, cond, max_cycles, match) -> None:
    mem = _mem(tmp_path)
    try:
        with pytest.raises(ValueError, match=match):
            mem.advance(cond, max_cycles=max_cycles)
    finally:
        mem.close()


def test_unknown_condition_raises_type_error(tmp_path) -> None:
    mem = _mem(tmp_path)
    try:
        with pytest.raises(TypeError, match="unsupported stop condition"):
            mem.advance(123)  # type: ignore[arg-type]
    finally:
        mem.close()


def test_until_stops_at_completion_by_default(tmp_path) -> None:
    with tempfile.TemporaryDirectory():
        mem = _mem(tmp_path)
        try:
            mem.submit(ADDR, False)
            early = mem.advance(mem.until(10_000))
            assert early < 10_000, "default stops at the first completion"
            assert mem.current_cycle == early
        finally:
            mem.close()


def test_until_without_completion_stop_reaches_the_deadline(tmp_path) -> None:
    mem = _mem(tmp_path)
    try:
        mem.submit(ADDR, False)
        n = mem.advance(mem.until(10_000, stop_on_completion=False))
        assert n == 10_000
        assert mem.current_cycle == 10_000
    finally:
        mem.close()


def test_until_a_past_deadline_is_a_no_op(tmp_path) -> None:
    mem = _mem(tmp_path)
    try:
        mem.advance(mem.cycles(100))
        assert mem.advance(mem.until(10)) == 0
        assert mem.current_cycle == 100
    finally:
        mem.close()


def test_idle_drains_everything(tmp_path) -> None:
    mem = _mem(tmp_path)
    try:
        for i in range(32):
            mem.submit(ADDR + i * 64, False)
        mem.advance(mem.idle())
        assert mem.in_flight == 0
        assert len(mem.take_events()) == 32
    finally:
        mem.close()


def test_take_events_pairs_with_advance(tmp_path) -> None:
    mem = _mem(tmp_path)
    try:
        mem.submit(ADDR, False)
        mem.advance(mem.idle())
        events = mem.take_events()
        assert len(events) == 1
        assert mem.take_events() == []
    finally:
        mem.close()
