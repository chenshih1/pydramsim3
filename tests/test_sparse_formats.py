"""Sparse format reads: CSR / CSC / COO (see examples/sparse_formats.py).

The counter-intuitive result these tests pin down: **padding short rows to
a burst boundary makes CSR slower, not faster.**  The arrays are already
contiguous, so adjacent short rows share bursts; padding gives each row a
private burst and multiplies the traffic.
"""

from __future__ import annotations

import numpy as np
import pytest

from pydramsim3 import Memory

CONFIG = "HBM2_8Gb_x128"
BASE = 0x100000
N = 2048
AVG_DEG = 16


@pytest.fixture(scope="module")
def matrix() -> dict:
    rng = np.random.default_rng(7)
    deg = np.maximum(1, (rng.pareto(1.6, N) * AVG_DEG / 3).astype(np.int64))
    deg = np.minimum(deg, 256)
    nnz = int(deg.sum())
    ptr = np.concatenate([[0], np.cumsum(deg)]).astype(np.int64)
    return {"n": N, "nnz": nnz, "ptr": ptr, "deg": deg}


def _burst(b: int) -> int:
    return 64 if b <= 0 else b


def _touch(ptr: np.ndarray, burst: int, pad: bool) -> np.ndarray:
    """Bursts a per-row reader touches (padded: one aligned slot per row)."""
    out: list[int] = []
    slot = 0
    for r in range(ptr.size - 1):
        n = int(ptr[r + 1] - ptr[r])
        if n == 0:
            continue
        if pad:
            nbursts = (n * 4 + burst - 1) // burst
            out.extend(BASE + slot + i * burst for i in range(nbursts))
            slot += nbursts * burst
        else:
            start = int(ptr[r]) * 4
            first = start // burst
            last = (start + n * 4 - 1) // burst
            out.extend(BASE + (first + i) * burst for i in range(last - first + 1))
    return np.asarray(out, dtype=np.uint64)


def _time(addrs: np.ndarray) -> tuple[int, int]:
    """(unique bursts, cycles) -- timing the unique set, as hardware would."""
    unique = np.unique(np.ascontiguousarray(addrs, dtype=np.uint64))
    with Memory.from_config(CONFIG) as mem:
        cycles = (mem.submit_trace(unique, np.zeros(unique.size)), mem.advance(mem.idle()))[1]
        mem.take_events()
        return int(unique.size), int(cycles)


def _burst_size() -> int:
    with Memory.from_config(CONFIG) as mem:
        return mem.burst_size


def test_short_rows_dominate_a_power_law_matrix(matrix) -> None:
    burst = _burst_size()
    per_burst = burst // 4  # int32 entries per burst
    short = int((matrix["deg"] < per_burst).sum())
    assert short > matrix["n"] * 0.8, "most rows fit inside one burst"


def test_adjacent_short_rows_share_bursts(matrix) -> None:
    """Rows are contiguous, so a per-row reader re-touches the same bursts."""
    burst = _burst_size()
    asked = _touch(matrix["ptr"], burst, pad=False)
    unique, cycles = _time(asked)
    assert asked.size > unique * 2, "a 2x+ duplicate rate is expected"
    # Reading the whole array straight through is the same work.
    total = (matrix["nnz"] * 4 + burst - 1) // burst
    stream = np.arange(BASE, BASE + total * burst, burst, dtype=np.uint64)
    assert unique == total
    assert cycles == _time(stream)[1]


def test_padding_increases_traffic_and_time(matrix) -> None:
    burst = _burst_size()
    unpad_unique, unpad_cycles = _time(_touch(matrix["ptr"], burst, pad=False))
    pad_unique, pad_cycles = _time(_touch(matrix["ptr"], burst, pad=True))
    assert pad_unique > unpad_unique * 1.5, "padding scatters contiguous data"
    assert pad_cycles > unpad_cycles * 1.5


def test_csc_is_symmetric_to_csr(matrix) -> None:
    """Column reads coalesce exactly like row reads for the same profile."""
    burst = _burst_size()
    rng = np.random.default_rng(11)
    lengths = rng.permutation(matrix["deg"])
    ptr_t = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    csr_unique, csr_cycles = _time(_touch(matrix["ptr"], burst, pad=False))
    csc_unique, csc_cycles = _time(_touch(ptr_t, burst, pad=False))
    assert csc_unique == csr_unique
    assert csc_cycles == csr_cycles


def test_coo_trades_size_for_a_perfect_stream(matrix) -> None:
    """COO carries an explicit row index: 3x the bytes, no index indirection."""
    burst = _burst_size()
    nnz = matrix["nnz"]
    csr_unique, _ = _time(_touch(matrix["ptr"], burst, pad=False))
    coo_bursts = (nnz * 12 + burst - 1) // burst
    assert coo_bursts > csr_unique * 2, "COO moves more bytes than CSR's 8 B/entry"
    # ...but it is one contiguous stream with no per-row tail waste.
    assert coo_bursts * burst >= nnz * 12
    assert coo_bursts * burst < nnz * 12 + burst


def test_duplicate_submissions_would_inflate_bandwidth(matrix) -> None:
    """Regression guard: timing the raw per-row stream reports >peak BW."""
    burst = _burst_size()
    asked = _touch(matrix["ptr"], burst, pad=False)
    with Memory.from_config(CONFIG) as mem:
        (mem.submit_trace(asked, np.zeros(asked.size)), mem.advance(mem.idle()))[1]
        mem.take_events()
        inflated = mem.stats().bandwidth
        peak = mem.peak_bandwidth
    assert inflated > peak, "repeated addresses must be de-duplicated before timing"

    with Memory.from_config(CONFIG) as mem:
        unique = np.unique(asked)
        (mem.submit_trace(unique, np.zeros(unique.size)), mem.advance(mem.idle()))[1]
        mem.take_events()
        honest = mem.stats().bandwidth
    assert honest <= peak * 1.05
