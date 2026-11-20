"""Parameter typing: an ambiguous value must fail, not silently coerce.

Two failure modes this guards:

* ``outstanding_cap=1.5`` used to truncate to 1 and ``True`` to 1;
* ``submit_range(addr, False, 64)`` put ``is_write`` in the ``count`` slot,
  returned 0, and looked like a successful no-op.
"""

from __future__ import annotations

import pytest

from pydramsim3 import Memory, Window

HBM1 = "HBM1_4Gb_x128"  # 8 channels x 32 deep -> hardware window 264
DDR4 = "DDR4_8Gb_x8_2400"


def _mem(**kw) -> Memory:
    return Memory.from_config(HBM1, **kw)


# -- outstanding_cap -------------------------------------------------------


@pytest.mark.parametrize(
    ("cap", "expected"),
    [
        (Window.UNBOUNDED, 0),
        (Window.HARDWARE, 264),
        (None, 0),
        (0, 0),
        (64, 64),
        (264, 264),
    ],
)
def test_outstanding_cap_values(cap, expected) -> None:
    mem = _mem(outstanding_cap=cap)
    try:
        assert mem.outstanding_cap == expected
    finally:
        mem.close()


@pytest.mark.parametrize("cap", ["hw", "HW", " hw ", "hardware"])
def test_outstanding_cap_legacy_strings_still_work(cap) -> None:
    mem = _mem(outstanding_cap=cap)
    try:
        assert mem.outstanding_cap == 264
    finally:
        mem.close()


@pytest.mark.parametrize("cap", [None, 0, "none", "unbounded", ""])
def test_outstanding_cap_unbounded_spellings(cap) -> None:
    mem = _mem(outstanding_cap=cap)
    try:
        assert mem.outstanding_cap == 0
    finally:
        mem.close()


@pytest.mark.parametrize("cap", [1.5, 2.0])
def test_outstanding_cap_rejects_floats(cap) -> None:
    """A float used to be truncated silently."""
    with pytest.raises(ValueError, match="whole number"):
        _mem(outstanding_cap=cap)


@pytest.mark.parametrize("cap", [True, False])
def test_outstanding_cap_rejects_bools(cap) -> None:
    with pytest.raises(ValueError, match="must be an int"):
        _mem(outstanding_cap=cap)


def test_outstanding_cap_rejects_unknown_strings() -> None:
    with pytest.raises(ValueError, match="is not a window"):
        _mem(outstanding_cap="lots")


def test_outstanding_cap_rejects_negative() -> None:
    with pytest.raises(ValueError, match="must be >= 0"):
        _mem(outstanding_cap=-1)


def test_outstanding_cap_settable_after_construction() -> None:
    mem = _mem()
    try:
        mem.outstanding_cap = Window.HARDWARE
        assert mem.outstanding_cap == 264
        mem.outstanding_cap = Window.UNBOUNDED
        assert mem.outstanding_cap == 0
        with pytest.raises(ValueError, match="whole number"):
            mem.outstanding_cap = 3.5
    finally:
        mem.close()


def test_window_repr_is_readable() -> None:
    assert str(Window.HARDWARE) == "hw"
    assert str(Window.UNBOUNDED) == "unbounded"
    assert Window.HARDWARE.name == "HARDWARE"


# -- submit_range argument typing -----------------------------------------


def test_submit_range_rejects_bool_count() -> None:
    """``submit_range(addr, False, 64)`` used to return 0 silently."""
    mem = Memory.from_config(DDR4)
    try:
        with pytest.raises(TypeError, match="not bool"):
            mem.submit_range(0x1000, False, 64)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="not bool"):
            mem.submit_range(0x1000, 4, False)  # type: ignore[arg-type]
    finally:
        mem.close()


def test_submit_range_rejects_float_count() -> None:
    mem = Memory.from_config(DDR4)
    try:
        with pytest.raises(TypeError, match="whole numbers"):
            mem.submit_range(0x1000, 4.7, 64)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="whole numbers"):
            mem.submit_range(0x1000, 4, 64.5)  # type: ignore[arg-type]
    finally:
        mem.close()


def test_submit_range_still_accepts_correct_calls() -> None:
    mem = Memory.from_config(DDR4)
    try:
        assert mem.submit_range(0x1000, 4, 64, False) == 4
        mem.advance(mem.idle())
        assert len(mem.take_events()) == 4
    finally:
        mem.close()


# -- Cycles.count ---------------------------------------------------------


def test_cycles_field_is_named_count() -> None:
    mem = Memory.from_config(DDR4)
    try:
        cond = mem.cycles(100)
        assert cond.count == 100
        assert not hasattr(cond, "n"), "the single-letter field was renamed"
        assert "count=100" in repr(cond)
    finally:
        mem.close()


def test_cycles_accepts_keyword() -> None:
    mem = Memory.from_config(DDR4)
    try:
        assert mem.advance(mem.cycles(count=10)) == 10
    finally:
        mem.close()
