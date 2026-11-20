"""Robustness: the library must fail as a Python library, not as a process.

Bugs found by probing this crate's edges:

* a bad ``.ini`` used to call ``std::exit`` and kill the interpreter;
* ``repr()`` raised after ``close()``;
* out-of-range addresses were silently aliased by DRAMsim3, so two logical
  buffers could share a physical row and fake row hits;
* a relative ``working_dir`` broke ``stats_json_path`` after ``os.chdir``.
"""

from __future__ import annotations

import numpy as np
import pytest

from pydramsim3 import Memory

CONFIG = "DDR4_8Gb_x8_2400"


def test_bad_config_raises_instead_of_exiting(tmp_path) -> None:
    """A malformed .ini must raise, not terminate the host process.

    DRAMsim3 calls std::exit() on an unknown protocol.  The extension
    redirects ``exit`` at link time (``-Wl,--wrap=exit``) and longjmps back,
    so the vendored sources stay pristine while Python sees an exception.
    """
    bad = tmp_path / "bad.ini"
    bad.write_text("[dram_structure]\nprotocol = NOPE\n")
    with pytest.raises(RuntimeError, match="called exit"):
        Memory(str(bad), str(tmp_path))


def test_missing_config_file_raises(tmp_path) -> None:
    with pytest.raises((RuntimeError, FileNotFoundError, OSError)):
        Memory(str(tmp_path / "nope.ini"), str(tmp_path))


def test_repr_never_raises(tmp_path) -> None:
    mem = Memory.from_config(CONFIG, working_dir=str(tmp_path))
    assert "Memory(" in repr(mem)
    mem.close()
    assert "closed=True" in repr(mem)


def test_repr_on_uninitialized_object() -> None:
    obj = Memory.__new__(Memory)
    # Must not raise even though nothing was set up.
    try:
        text = repr(obj)
    except Exception as exc:  # pragma: no cover - the point is that it must not
        pytest.fail(f"repr raised: {exc}")
    assert "Memory(" in text


def test_out_of_range_address_rejected(tmp_path) -> None:
    mem = Memory.from_config("HBM1_4Gb_x128", working_dir=str(tmp_path))
    try:
        size = mem.memory_size
        # In range: accepted.
        assert mem.submit(size - mem.burst_size, False) is not None
        (mem.advance(mem.idle()), mem.take_events())[1]
        # Out of range: DRAMsim3 would alias onto a lower address.
        for addr in (size, size + 64, (1 << 64) - 1):
            with pytest.raises(ValueError, match="outside the mapped space"):
                mem.submit(addr, False)
    finally:
        mem.close()


def test_out_of_range_rejected_in_batch_and_trace(tmp_path) -> None:
    mem = Memory.from_config("HBM1_4Gb_x128", working_dir=str(tmp_path))
    try:
        size = mem.memory_size
        addrs = np.array([size + 64], dtype=np.uint64)
        writes = np.array([False])
        with pytest.raises(ValueError, match="outside the mapped space"):
            mem.submit_batch(addrs, writes)
        with pytest.raises(ValueError, match="outside the mapped space"):
            mem.submit_trace(addrs, writes)
            mem.advance(mem.idle())
        with pytest.raises(ValueError, match="outside the mapped space"):
            mem.submit_range(size - 64, 4, 64, False)
    finally:
        mem.close()


def test_relative_working_dir_survives_chdir(tmp_path, monkeypatch) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    mem = Memory.from_config(CONFIG, working_dir=".")
    try:
        assert mem._working_dir.is_absolute()
        mem.submit(0x1000, False)
        (mem.advance(mem.idle()), mem.take_events())[1]
        stats = mem.raw_stats()
        assert "0" in stats
        assert mem.stats_json_path.is_absolute()
        path = mem.stats_json_path
        assert path.exists()
        monkeypatch.chdir(tmp_path)
        # The recorded path must still resolve after the process moves.
        assert mem.stats_json_path.exists()
        assert "0" in mem.raw_stats(refresh=False)
    finally:
        mem.close()


def test_negative_parameters_are_rejected_clearly(tmp_path) -> None:
    """pybind11's bare TypeError reads like a caller bug
    raise ValueError."""
    mem = Memory.from_config(CONFIG, working_dir=str(tmp_path))
    try:
        for call in (
            lambda: mem.advance(mem.cycles(-1)),
            lambda: mem.advance(mem.cycles(-1)),
            lambda: mem.wait(max_cycles=-1),
            lambda: (mem.advance(mem.idle(), max_cycles=-1), mem.take_events())[1],
            lambda: mem.advance(mem.credit(-1)),
            lambda: mem.submit_range(0x1000, 4, -64, False),
        ):
            with pytest.raises(ValueError, match="must be >= 0"):
                call()
    finally:
        mem.close()


def test_negative_address_is_rejected(tmp_path) -> None:
    """A negative address would wrap to a huge uint64; never allow it."""
    mem = Memory.from_config(CONFIG, working_dir=str(tmp_path))
    try:
        with pytest.raises(ValueError, match="must be >= 0"):
            mem.submit(-64, False)
        with pytest.raises(ValueError, match="must be >= 0"):
            mem.submit_range(-64, 4, 64, False)
        with pytest.raises(ValueError, match="non-negative"):
            mem.submit_batch(np.array([-64], dtype=np.int64), np.array([False]))
    finally:
        mem.close()


def test_fatal_guard_does_not_leak_across_calls(tmp_path) -> None:
    """After DRAMsim3 exits inside the guard, later work must still function."""
    bad = tmp_path / "bad.ini"
    bad.write_text("[dram_structure]\nprotocol = NOPE\n")
    for _ in range(3):
        with pytest.raises(RuntimeError):
            Memory(str(bad), str(tmp_path))
    mem = Memory.from_config(CONFIG, working_dir=str(tmp_path))
    try:
        mem.submit(0x1000, False)
        assert len((mem.advance(mem.idle()), mem.take_events())[1]) == 1
    finally:
        mem.close()


def test_pull_arrays_and_pull_do_not_double_deliver(tmp_path) -> None:
    mem = Memory.from_config(CONFIG, working_dir=str(tmp_path))
    try:
        addrs = (0x1000 + np.arange(32) * 64).astype(np.uint64)
        (mem.submit_trace(addrs, np.zeros(32)), mem.advance(mem.idle()))[1]
        cols = mem.take_events_numpy()
        assert cols[0].size == 32
        assert cols[0].dtype == np.uint64
        assert cols[4].dtype == np.bool_
        assert mem.take_events() == []

        (mem.submit_trace(addrs, np.zeros(32)), mem.advance(mem.idle()))[1]
        assert len(mem.take_events()) == 32
        assert mem.take_events_numpy()[0].size == 0
    finally:
        mem.close()


def test_system_bandwidth_sums_channels(tmp_path) -> None:
    mem = Memory.from_config("HBM2_8Gb_x128", working_dir=str(tmp_path))
    try:
        addrs = (0x1000 + np.arange(512) * 64).astype(np.uint64)
        (mem.submit_trace(addrs, np.zeros(512)), mem.advance(mem.idle()))[1]
        stats = mem.raw_stats()
        manual = sum(float(stats[str(c)]["average_bandwidth"]) for c in range(mem.num_channels))
        assert mem.stats().bandwidth == pytest.approx(manual, rel=1e-12)
        assert mem.stats().bandwidth <= mem.peak_bandwidth * 1.05
    finally:
        mem.close()


def test_close_is_safe_with_outstanding_traffic(tmp_path) -> None:
    mem = Memory.from_config(CONFIG, working_dir=str(tmp_path))
    for i in range(64):
        mem.submit(0x1000 + i * 64, True)
    assert mem.busy
    mem.close()
    assert mem.closed


def test_negative_tag_is_rejected_clearly(tmp_path) -> None:
    mem = Memory.from_config(CONFIG, working_dir=str(tmp_path))
    try:
        with pytest.raises((ValueError, TypeError)):
            mem.submit(0x1000, False, tag=-1)
    finally:
        mem.close()


def test_concurrent_submits_are_consistent(tmp_path) -> None:
    """The engine holds a mutex
    concurrent issue must not corrupt state."""
    import threading

    mem = Memory.from_config(CONFIG, working_dir=str(tmp_path))
    errors: list[str] = []

    def worker(n: int) -> None:
        try:
            for i in range(100):
                mem.submit(0x1000 + ((n * 100 + i) % 512) * 64, False)
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    try:
        assert not errors, errors
        events = (mem.advance(mem.idle()), mem.take_events())[1]
        assert len(events) == 400
        assert mem.in_flight == 0
        assert mem.unmatched_callbacks == 0
    finally:
        mem.close()


def test_stats_do_not_alias_after_reset(tmp_path) -> None:
    """reset_stats must not disturb completions already buffered."""
    mem = Memory.from_config(CONFIG, working_dir=str(tmp_path))
    try:
        mem.submit(0x1000, False)
        mem.advance(mem.completion())
        mem.reset_stats()
        assert len(mem.take_events()) == 1
    finally:
        mem.close()


@pytest.mark.parametrize("addr", [0, 0x40, 1 << 20])
def test_low_addresses_are_valid(tmp_path, addr: int) -> None:
    mem = Memory.from_config(CONFIG, working_dir=str(tmp_path))
    try:
        assert mem.submit(addr, False) is not None or mem.busy
        (mem.advance(mem.idle()), mem.take_events())[1]
    finally:
        mem.close()
