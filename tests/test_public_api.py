"""The C++ engine is private: only the Python-side Memory API is public."""

from __future__ import annotations

import numpy as np
import pytest

import pydramsim3
import pydramsim3.memory
from pydramsim3 import Memory


def test_public_all_is_python_side_only() -> None:
    assert pydramsim3.__all__ == [
        "Completion",
        "Cycles",
        "DebugState",
        "LatencyStats",
        "LatencyTracker",
        "Memory",
        "RequestType",
        "Stats",
        "StopCondition",
        "Until",
        "UntilAccept",
        "UntilCompletion",
        "UntilCredit",
        "UntilIdle",
        "Window",
        "configs_dir",
        "list_configs",
        "resolve_config",
    ]


@pytest.mark.parametrize("module", [pydramsim3, pydramsim3.memory, pydramsim3.tracker])
def test_engine_not_exported(module) -> None:
    assert not hasattr(module, "SimEngine"), f"{module.__name__} leaks SimEngine"
    public = [n for n in dir(module) if not n.startswith("_")]
    assert not [n for n in public if "Engine" in n], f"{module.__name__} exposes the engine"


def test_engine_is_private_in_extension() -> None:
    from pydramsim3 import _dramsim3

    assert hasattr(_dramsim3, "_SimEngine")
    assert not hasattr(_dramsim3, "SimEngine")


def test_take_events_numpy_matches_take_events(tmp_path) -> None:
    n = 64
    mem = Memory.from_config("DDR4_8Gb_x8_2400", working_dir=str(tmp_path))
    addrs = (0x1000 + np.arange(n) * mem.burst_size).astype(np.uint64)
    writes = np.arange(n) % 3 == 0
    mem.submit_trace(addrs, writes)
    mem.advance(mem.idle())
    evs = mem.take_events()
    assert len(evs) == n

    mem2 = Memory.from_config("DDR4_8Gb_x8_2400", working_dir=str(tmp_path))
    mem2.submit_trace(addrs, writes)
    mem2.advance(mem2.idle())
    a, lat, tag, cyc, wr = mem2.take_events_numpy()
    assert a.tolist() == [e.addr for e in evs]
    assert lat.tolist() == [e.latency for e in evs]
    assert tag.tolist() == [e.tag for e in evs]
    assert cyc.tolist() == [e.cycle for e in evs]
    assert wr.tolist() == [e.is_write for e in evs]
    assert a.dtype == np.uint64
    assert wr.dtype == np.bool_


def test_close_is_idempotent_and_clear(tmp_path) -> None:
    mem = Memory.from_config("DDR4_8Gb_x8_2400", working_dir=str(tmp_path))
    assert not mem.closed
    mem.submit(0x1000, False)
    (mem.advance(mem.idle()), mem.take_events())[1]
    mem.close()
    assert mem.closed
    mem.close()  # must not raise
    with pytest.raises(RuntimeError, match="closed"):
        mem.submit(0x1000, False)
    with pytest.raises(RuntimeError, match="closed"):
        _ = mem.current_cycle


def test_completions_yields_events_left_by_run_trace(tmp_path) -> None:
    """completions() must drain already-collected events, not just tick."""
    n = 32
    mem = Memory.from_config("DDR4_8Gb_x8_2400", working_dir=str(tmp_path))
    addrs = (0x1000 + np.arange(n) * mem.burst_size).astype(np.uint64)
    mem.submit_trace(addrs, np.zeros(n, dtype=bool))
    mem.advance(mem.idle())
    assert not mem.busy, "drained; events stay buffered"
    assert len(mem.take_events()) == n


def test_completions_still_works_after_lockstep_ticks(tmp_path) -> None:
    mem = Memory.from_config("DDR4_8Gb_x8_2400", working_dir=str(tmp_path))
    for i in range(4):
        mem.submit(0x1000 + i * 64, False)
    while mem.busy:
        mem.advance(mem.completion())
    assert not mem.busy
    assert len(mem.take_events()) == 4


def test_take_events_numpy_refuses_to_drop_held_events(tmp_path) -> None:
    mem = Memory.from_config("DDR4_8Gb_x8_2400", working_dir=str(tmp_path))
    mem.submit(0x1000, False)
    mem.submit(0x4000, False)
    # Collect both completions into the engine buffer without delivering.
    mem.advance(mem.completion())
    mem.advance(mem.completion())
    mem.wait()  # delivers the earliest timestamp, holds the other
    with pytest.raises(RuntimeError, match="holds undispatched"):
        mem.take_events_numpy()
    assert mem.take_events()  # events are not lost
