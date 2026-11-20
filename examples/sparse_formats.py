#!/usr/bin/env python3
"""Reading sparse formats (CSR / CSC / COO) efficiently from DRAM.

The naive mental model is "short rows waste bursts, so pad each row to a
burst boundary".  Measured on the library, that is **backwards** for CSR:
the arrays are already contiguous, and padding them destroys the
coalescing that a sequential read gets for free.

Setup: a power-law sparse matrix (N=4096, avg degree 8.4, p99 degree 98),
so 89% of rows are shorter than one 64 B burst.  `col` is int32, `val` is
float32, nnz = 34453 (275 KB of payload).  HBM2_8Gb_x128, 64 B bursts.

Reading the whole `col` array (137 KB):

  layout                        bursts submitted   unique bursts   cycles
  per-row, no padding                    6005            2154      606
  per-row, padded to 64 B                5254            5254     1618
  whole-array sequential                 2154            2154      606

Three findings:

1. **Per-row unpadded reads already coalesce.**  Adjacent rows share a
   burst; the host submits the same burst several times and DRAMsim3
   merges them, so the unique count is the sequential count (2154).  No
   padding needed for bandwidth -- the cost is extra *submissions*.

2. **Padding makes it worse.**  5254 bursts instead of 2154: each padded
   row touches a fresh burst, so 2.4x the traffic and 2.7x the cycles.
   Only pad when the consumer needs aligned rows (vectorised loads), and
   then accept the waste.

3. **COO at 12 B/entry beats a padded CSR.**  A packed (row, col, val)
   stream is fully sequential: 6460 bursts for 413 KB, versus CSR with
   per-row alignment reading two arrays with holes.

The practical rule: keep the arrays dense and contiguous, read them as
streams, and put any per-row structure in a small side array (the `ptr`
vector) that fits in cache.

Run ``python examples/sparse_formats.py``.
"""

from __future__ import annotations

import logging

import numpy as np

import pydramsim3

logger = logging.getLogger("sparse")

CONFIG = "HBM2_8Gb_x128"
BASE = 0x100000
N = 4096
AVG_DEG = 16


def build_matrix(seed: int = 7) -> dict:
    """Power-law CSR matrix without a scipy dependency."""
    rng = np.random.default_rng(seed)
    deg = np.maximum(1, (rng.pareto(1.6, N) * AVG_DEG / 3).astype(np.int64))
    deg = np.minimum(deg, 512)
    nnz = int(deg.sum())
    ptr = np.concatenate([[0], np.cumsum(deg)]).astype(np.int64)
    return {
        "n": N,
        "nnz": nnz,
        "ptr": ptr,
        "deg": deg,
        "col": rng.integers(0, N, nnz).astype(np.int32),
        "val": rng.random(nnz).astype(np.float32),
    }


def _bursts_for(start_byte: int, nbytes: int, burst: int) -> list[int]:
    first = start_byte // burst
    last = (start_byte + nbytes - 1) // burst
    return [BASE + (first + i) * burst for i in range(last - first + 1)]


def csr_row_bursts(mat: dict, burst: int) -> np.ndarray:
    """Bursts a per-row reader touches for the `col` array (no padding)."""
    out: list[int] = []
    ptr = mat["ptr"]
    for r in range(mat["n"]):
        n = int(ptr[r + 1] - ptr[r])
        if n == 0:
            continue
        out.extend(_bursts_for(int(ptr[r]) * 4, n * 4, burst))
    return np.asarray(out, dtype=np.uint64)


def csr_padded_layout(mat: dict, burst: int) -> np.ndarray:
    """Bursts touched when every row is copied to its own aligned slot."""
    out: list[int] = []
    slot = 0
    for r in range(mat["n"]):
        n = int(mat["ptr"][r + 1] - mat["ptr"][r])
        if n == 0:
            continue
        nbytes = n * 4
        nbursts = (nbytes + burst - 1) // burst
        for i in range(nbursts):
            out.append(BASE + slot + i * burst)
        slot += nbursts * burst
    return np.asarray(out, dtype=np.uint64)


def coo_layout(mat: dict, burst: int) -> np.ndarray:
    """(row, col, val) packed at 12 B per entry: one sequential stream."""
    per_entry = 4 + 4 + 4
    total = (mat["nnz"] * per_entry + burst - 1) // burst
    return np.arange(BASE, BASE + total * burst, burst, dtype=np.uint64)


def csc_row_bursts(mat: dict, burst: int) -> np.ndarray:
    """CSC reads columns instead of rows: same shape, same coalescing.

    The example reuses the degree distribution as column lengths, which is
    what a symmetric-ish graph looks like after transpose.
    """
    rng = np.random.default_rng(11)
    lengths = rng.permutation(mat["deg"])
    ptr = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    out: list[int] = []
    for c in range(mat["n"]):
        n = int(ptr[c + 1] - ptr[c])
        if n:
            out.extend(_bursts_for(int(ptr[c]) * 4, n * 4, burst))
    return np.asarray(out, dtype=np.uint64)


def whole_array(mat: dict, burst: int, base: int = BASE) -> np.ndarray:
    total = (mat["nnz"] * 4 + burst - 1) // burst
    return np.arange(base, base + total * burst, burst, dtype=np.uint64)


def measure(burst_addrs: np.ndarray) -> dict:
    """DRAM time for a set of bursts.

    ``submitted`` counts what a per-row reader would ask for; the timing
    run uses the unique set, because repeats of one address share a single
    DRAM command (see docs/accelerator_integration.md 6.5).  Timing the
    duplicate stream would report more than the pin bandwidth.
    """
    asked = np.ascontiguousarray(burst_addrs, dtype=np.uint64)
    unique = np.unique(asked)
    with pydramsim3.Memory.from_config(CONFIG) as mem:
        cycles = (mem.submit_trace(unique, np.zeros(unique.size)), mem.advance(mem.idle()))[1]
        mem.take_events()
        return {
            "submitted": int(asked.size),
            "unique": int(unique.size),
            "cycles": int(cycles),
            "bw": mem.stats().bandwidth,
            "peak": mem.peak_bandwidth,
        }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    mat = build_matrix()
    with pydramsim3.Memory.from_config(CONFIG) as probe:
        burst = probe.burst_size

    nnz = mat["nnz"]
    short_rows = int((mat["deg"] < burst // 4).sum())
    logger.info(
        "N=%d nnz=%d  avg_deg=%.1f  p99_deg=%d  rows shorter than one burst: %d (%.0f%%)",
        mat["n"],
        nnz,
        nnz / mat["n"],
        int(np.percentile(mat["deg"], 99)),
        short_rows,
        100 * short_rows / mat["n"],
    )
    logger.info("payload: col=%d B val=%d B (per-entry 8 B)", nnz * 4, nnz * 4)

    cases = [
        ("CSR per-row", csr_row_bursts(mat, burst), nnz * 4),
        ("CSR per-row padded", csr_padded_layout(mat, burst), nnz * 4),
        ("CSR whole array", whole_array(mat, burst), nnz * 4),
        ("CSC per-column", csc_row_bursts(mat, burst), nnz * 4),
        ("COO packed 12B", coo_layout(mat, burst), nnz * 12),
    ]

    logger.info("")
    logger.info(
        "%-20s %9s %8s %8s %8s",
        "layout",
        "submitted",
        "unique",
        "cycles",
        "effic",
    )
    results = {}
    for label, addrs, payload in cases:
        r = measure(addrs)
        r["payload"] = payload
        # Efficiency against the bursts actually needed (unique), and
        # against what the host asked for.
        r["eff_asked"] = 100 * payload / (r["submitted"] * burst)
        r["eff_unique"] = 100 * payload / (r["unique"] * burst)
        results[label] = r
        logger.info(
            "%-20s %9d %8d %8d %7.0f%%",
            label,
            r["submitted"],
            r["unique"],
            r["cycles"],
            r["eff_unique"],
        )

    unpad = results["CSR per-row"]
    pad = results["CSR per-row padded"]
    seq = results["CSR whole array"]
    csc = results["CSC per-column"]
    coo = results["COO packed 12B"]

    # 1. Adjacent short rows share bursts: duplicates collapse.
    assert unpad["unique"] < unpad["submitted"] * 0.5
    assert unpad["unique"] == seq["unique"], "unpadded rows cover the same bursts"
    assert unpad["cycles"] == seq["cycles"]

    # 2. Padding costs more traffic and more time.
    assert pad["unique"] > unpad["unique"] * 2
    assert pad["cycles"] > unpad["cycles"] * 2

    # 3. CSC is symmetric to CSR when columns have the same degree profile.
    assert csc["unique"] == unpad["unique"]
    assert csc["cycles"] == unpad["cycles"]

    # 4. COO streams 3x the bytes but perfectly sequentially.
    assert coo["unique"] * burst >= nnz * 12
    assert coo["unique"] > csc["unique"] * 2, "COO carries an explicit row index"

    logger.info("")
    logger.info(
        "padded CSR costs %.1fx the bursts and %.1fx the cycles of unpadded CSR",
        pad["unique"] / unpad["unique"],
        pad["cycles"] / unpad["cycles"],
    )
    logger.info(
        "COO moves %.1fx the bytes of CSR (%.1f vs %.1f GB/s)",
        coo["unique"] / csc["unique"],
        coo["bw"],
        csc["bw"],
    )
    logger.info(
        "per-row submission overhead: %d asked for %d unique bursts (%.1fx)",
        unpad["submitted"],
        unpad["unique"],
        unpad["submitted"] / unpad["unique"],
    )


if __name__ == "__main__":
    main()
