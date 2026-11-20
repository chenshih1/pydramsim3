"""submit_batch: one Python->C++ call for an inhomogeneous request batch.

This is the interaction primitive for a co-simulating accelerator: a tile
of independent requests costs one round trip, not one per burst.  The
batch must behave exactly like the equivalent sequence of ``submit``
calls, including short counts at the credit/queue limits.
"""

from __future__ import annotations

import numpy as np
import pytest

from pydramsim3 import Memory


def _mem(tmp_path, **kw) -> Memory:
    return Memory.from_config("DDR4_8Gb_x8_2400", working_dir=str(tmp_path), **kw)


def test_batch_equals_sequential_submit(tmp_path) -> None:
    n = 128
    addrs = 0x1000 + np.arange(n) * 64
    writes = np.arange(n) % 3 == 0

    batched = _mem(tmp_path)
    assert batched.submit_batch(addrs, writes) == n
    evs_b = (batched.advance(batched.idle()), batched.take_events())[1]
    cycles_b = batched.current_cycle

    looped = _mem(tmp_path)
    for a, w in zip(addrs, writes):
        assert looped.submit(int(a), bool(w)) is not None
    evs_l = (looped.advance(looped.idle()), looped.take_events())[1]
    cycles_l = looped.current_cycle

    assert cycles_b == cycles_l
    assert len(evs_b) == len(evs_l) == n
    assert [e.addr for e in evs_b] == [e.addr for e in evs_l]
    assert [e.is_write for e in evs_b] == [e.is_write for e in evs_l]


def test_tags_are_preserved_one_per_burst(tmp_path) -> None:
    n = 32
    mem = _mem(tmp_path)
    addrs = 0x1000 + np.arange(n) * 64
    tags = np.arange(n) + 1000
    assert mem.submit_batch(addrs, np.zeros(n, dtype=bool), tags) == n
    got = sorted(e.tag for e in (mem.advance(mem.idle()), mem.take_events())[1])
    assert got == list(range(1000, 1000 + n))


def test_accepts_lists_and_empty(tmp_path) -> None:
    mem = _mem(tmp_path)
    assert mem.submit_batch([], []) == 0
    assert mem.submit_batch([0x1000, 0x1040], [False, True]) == 2
    assert len((mem.advance(mem.idle()), mem.take_events())[1]) == 2


def test_length_mismatch_rejected(tmp_path) -> None:
    mem = _mem(tmp_path)
    with pytest.raises(ValueError, match="same length"):
        mem.submit_batch([0x1000, 0x1040], [False])
    with pytest.raises(ValueError, match="tags"):
        mem.submit_batch([0x1000, 0x1040], [False, True], [1])


def test_short_count_at_credit_window(tmp_path) -> None:
    """A short count is a resumable boundary, not a lost tail."""
    mem = Memory.from_config("HBM1_4Gb_x128", working_dir=str(tmp_path), outstanding_cap=8)
    n = 20
    addrs = 0x1000 + np.arange(n) * 64
    writes = np.zeros(n, dtype=bool)

    first = mem.submit_batch(addrs, writes)
    assert first == 8
    assert mem.in_flight == 8

    mem.advance(mem.credit(5))
    rest = mem.submit_batch(addrs[first:], writes[first:])
    assert rest > 0
    # Every burst eventually lands exactly once.
    total = first + rest
    while total < n:
        mem.advance(mem.credit(max(1, mem.in_flight - 1)))
        total += mem.submit_batch(addrs[total:], writes[total:])
    (mem.advance(mem.idle()), mem.take_events())[1]
    assert total == n
    assert mem.in_flight == 0


def test_no_frontend_stops_at_queue(tmp_path) -> None:
    mem = _mem(tmp_path, frontend_queue=False)
    n = mem.queue_size + 16
    addrs = 0x1000 + np.arange(n) * 64
    accepted = mem.submit_batch(addrs, np.zeros(n, dtype=bool))
    assert accepted == mem.queue_size
    (mem.advance(mem.idle()), mem.take_events())[1]
    assert mem.in_flight == 0


def test_batch_beats_per_burst_round_trips(tmp_path) -> None:
    """A batch must not degrade into N Python calls (smoke perf guard)."""
    import time

    mem = _mem(tmp_path)
    n = 64
    addrs = 0x1000 + np.arange(n) * 64
    writes = np.zeros(n, dtype=bool)

    t0 = time.perf_counter()
    for _ in range(50):
        mem.submit_batch(addrs, writes)
    batch = time.perf_counter() - t0
    (mem.advance(mem.idle()), mem.take_events())[1]

    t0 = time.perf_counter()
    for _ in range(50):
        for a in addrs:
            mem.submit(int(a), False)
    loop = time.perf_counter() - t0
    (mem.advance(mem.idle()), mem.take_events())[1]

    assert batch < loop / 3, f"batch={batch:.4f}s loop={loop:.4f}s"
