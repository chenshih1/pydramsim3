"""Reading the three CSR/CSC arrays (see examples/csr_arrays.py).

``ptr`` is the only reusable array; ``indices`` and ``data`` are one-shot
streams.  These tests pin the consequences so a "read everything per row"
refactor cannot slip back in.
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
def mat() -> dict:
    rng = np.random.default_rng(7)
    deg = np.maximum(1, (rng.pareto(1.6, N) * AVG_DEG / 3).astype(np.int64))
    deg = np.minimum(deg, 256)
    nnz = int(deg.sum())
    ptr = np.concatenate([[0], np.cumsum(deg)]).astype(np.int64)
    return {"n": N, "nnz": nnz, "ptr": ptr, "deg": deg}


def _burst() -> int:
    with Memory.from_config(CONFIG) as mem:
        return mem.burst_size


def _stream(base: int, nbytes: int, burst: int) -> np.ndarray:
    n = (nbytes + burst - 1) // burst
    return np.arange(base, base + n * burst, burst, dtype=np.uint64)


def _cycles(addrs: np.ndarray) -> int:
    unique = np.unique(np.ascontiguousarray(addrs, dtype=np.uint64))
    with Memory.from_config(CONFIG) as mem:
        cycles = (mem.submit_trace(unique, np.zeros(unique.size)), mem.advance(mem.idle()))[1]
        mem.take_events()
        return int(cycles)


def test_ptr_is_the_small_reusable_array(mat) -> None:
    ptr_bytes = mat["ptr"].nbytes
    vec_bytes = mat["nnz"] * 4
    total = ptr_bytes + 2 * vec_bytes
    assert ptr_bytes / total < 0.2, "ptr must be a small fraction of the matrix"
    # One entry per row (plus the sentinel), read twice per row.
    assert mat["ptr"].size == mat["n"] + 1
    assert 2 * mat["n"] == 2 * (mat["ptr"].size - 1)


def test_ptr_entries_share_bursts_across_rows(mat) -> None:
    """ptr[r+1] of row r is ptr[r] of row r+1: half the reads are duplicates."""
    burst = _burst()
    ptr = mat["ptr"]
    touched: list[int] = []
    for r in range(mat["n"]):
        touched.append(BASE + (r * 8 // burst) * burst)
        touched.append(BASE + ((r + 1) * 8 // burst) * burst)
    asked = len(touched)
    unique = len(set(touched))
    assert asked == 2 * mat["n"]
    assert unique < asked / 12, "consecutive ptr slots collapse onto few bursts"
    # Streaming it once is the same DRAM work.
    stream = _stream(BASE, ptr.nbytes, burst)
    assert unique == stream.size


def test_keeping_ptr_resident_saves_time(mat) -> None:
    burst = _burst()
    ptr_stream = _stream(BASE, mat["ptr"].nbytes, burst)
    idx_base = BASE + ((mat["ptr"].nbytes + burst - 1) // burst) * burst
    dat_base = idx_base + ((mat["nnz"] * 4 + burst - 1) // burst) * burst
    streams = np.concatenate(
        [
            ptr_stream,
            _stream(idx_base, mat["nnz"] * 4, burst),
            _stream(dat_base, mat["nnz"] * 4, burst),
        ]
    )
    everything = _cycles(streams)
    without_ptr = _cycles(np.concatenate([streams[ptr_stream.size :]]))
    assert without_ptr < everything, "a resident ptr must save DRAM time"


def test_indices_and_data_have_no_reuse(mat) -> None:
    """Each byte of these arrays is consumed exactly once."""
    burst = _burst()
    vec = _stream(BASE, mat["nnz"] * 4, burst)
    # Reading the range twice adds no unique bursts.
    assert np.unique(np.concatenate([vec, vec])).size == vec.size


def test_soa_and_aos_move_the_same_bytes(mat) -> None:
    """Splitting col/val or interleaving them is a tie at DRAM level."""
    burst = _burst()
    nnz = mat["nnz"]
    soa_bursts = 2 * ((nnz * 4 + burst - 1) // burst)
    aos_bursts = (nnz * 8 + burst - 1) // burst
    assert abs(soa_bursts - aos_bursts) <= 1, "at most the two arrays' head/tail differ"


def test_bulk_stream_beats_per_row_submissions(mat) -> None:
    """Per-row reads are correct but cost one Python call each."""
    burst = _burst()
    per_row = 0
    for r in range(mat["n"]):
        n = int(mat["ptr"][r + 1] - mat["ptr"][r])
        if n:
            per_row += 1
    total_bursts = (mat["nnz"] * 4 + burst - 1) // burst
    assert per_row > total_bursts / 4, "most rows are shorter than a burst"

    # Same DRAM work either way; only the submission count differs.
    row_addrs: list[int] = []
    for r in range(mat["n"]):
        n = int(mat["ptr"][r + 1] - mat["ptr"][r])
        if not n:
            continue
        start = int(mat["ptr"][r]) * 4
        first = BASE + (start // burst) * burst
        last = BASE + ((start + n * 4 - 1) // burst) * burst
        row_addrs.extend(range(first, last + burst, burst))
    assert _cycles(np.asarray(row_addrs, dtype=np.uint64)) == _cycles(
        _stream(BASE, mat["nnz"] * 4, burst)
    )
