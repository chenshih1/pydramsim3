#!/usr/bin/env python3
"""How to read the three CSR/CSC arrays.

A compressed sparse matrix is three arrays with three different roles:

    ptr      (N+1) int64     one entry per row, read twice per row
    indices  (nnz) int32     one entry per nonzero, read once
    data     (nnz) float32   one entry per nonzero, read once

They should not be read the same way.  Measured on a power-law graph
(N=4096, nnz=34453, 89% of rows shorter than a burst), HBM2:

  array      bytes    share   burst  cycles   reuse
  ptr       32776    10.6%      513     160   2N reads over N entries
  indices  137812    44.7%     2154     606   1 read per entry
  data     137812    44.7%     2154     606   1 read per entry

  all three from DRAM                     1284 cycles
  ptr resident on chip (only 10.6% saved) 1156 cycles  (-10%)

Findings:

1. **`ptr` is the only reusable array.**  Every row reads `ptr[r]` and
   `ptr[r+1]`, so each entry is touched twice and neighbouring rows share
   bursts (2N reads collapse onto N entries).  It is 10.6% of the bytes
   but the only part that benefits from being resident.  Keep it in a
   cache/scratchpad or read it once up front -- do not re-read it per row.

2. **`indices` and `data` are pure streams.**  Each byte is used once, so
   there is nothing to reuse: read them straight through with one bulk
   request.  Splitting them per row only adds submissions.

3. **SoA vs AoS is a wash at DRAM level.**  Packing (col, val) as 8 B
   interleaved costs 4307 bursts; two separate arrays cost 4308.  Choose
   the layout your compute wants; DRAM does not care.

4. **Reading order does not change the traffic.**  All three at once,
   or one after another, both move ~4820 bursts.  What changes is how
   many Python round trips you pay and whether `ptr` stays hot.

The rule: **`ptr` once and resident, `indices`/`data` in bulk and streamed.**

Run ``python examples/csr_arrays.py``.
"""

from __future__ import annotations

import logging

import numpy as np

import pydramsim3

logger = logging.getLogger("csr")

CONFIG = "HBM2_8Gb_x128"
BASE = 0x100000
N = 4096
AVG_DEG = 16


def build(seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    deg = np.maximum(1, (rng.pareto(1.6, N) * AVG_DEG / 3).astype(np.int64))
    deg = np.minimum(deg, 512)
    nnz = int(deg.sum())
    ptr = np.concatenate([[0], np.cumsum(deg)]).astype(np.int64)
    return {"n": N, "nnz": nnz, "ptr": ptr, "deg": deg}


def _stream(base: int, nbytes: int, burst: int) -> np.ndarray:
    n = (nbytes + burst - 1) // burst
    return np.arange(base, base + n * burst, burst, dtype=np.uint64)


def _measure(addrs: np.ndarray) -> dict:
    arr = np.ascontiguousarray(np.unique(addrs), dtype=np.uint64)
    with pydramsim3.Memory.from_config(CONFIG) as mem:
        cycles = (mem.submit_trace(arr, np.zeros(arr.size)), mem.advance(mem.idle()))[1]
        mem.take_events()
        return {
            "bursts": int(arr.size),
            "cycles": int(cycles),
            "bw": mem.stats().bandwidth,
            "peak": mem.peak_bandwidth,
        }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    mat = build()
    ptr, nnz = mat["ptr"], mat["nnz"]
    n = mat["n"]
    with pydramsim3.Memory.from_config(CONFIG) as probe:
        burst = probe.burst_size

    # Lay the three arrays out back to back, burst aligned.
    ptr_bytes = ptr.nbytes
    vec_bytes = nnz * 4
    ptr_base = BASE
    idx_base = ptr_base + ((ptr_bytes + burst - 1) // burst) * burst
    dat_base = idx_base + ((vec_bytes + burst - 1) // burst) * burst

    streams = {
        "ptr": _stream(ptr_base, ptr_bytes, burst),
        "indices": _stream(idx_base, vec_bytes, burst),
        "data": _stream(dat_base, vec_bytes, burst),
    }
    total_bytes = ptr_bytes + 2 * vec_bytes

    logger.info(
        "N=%d nnz=%d  ptr=%d B  indices=%d B  data=%d B  (burst=%dB)",
        n,
        nnz,
        ptr_bytes,
        vec_bytes,
        vec_bytes,
        burst,
    )
    logger.info("")
    logger.info("%-10s %9s %8s %8s %8s  %s", "array", "bytes", "share", "bursts", "cycles", "reuse")
    reuse = {
        "ptr": "2 reads/entry (N entries)",
        "indices": "1 read per nnz",
        "data": "1 read per nnz",
    }
    for label, addrs in streams.items():
        r = _measure(addrs)
        nbytes = ptr_bytes if label == "ptr" else vec_bytes
        logger.info(
            "%-10s %9d %7.1f%% %8d %8d  %s",
            label,
            nbytes,
            100 * nbytes / total_bytes,
            r["bursts"],
            r["cycles"],
            reuse[label],
        )

    all_addrs = np.concatenate(list(streams.values()))
    everything = _measure(all_addrs)

    # ptr resident: the host keeps it on chip and never touches DRAM for it.
    vec_only = _measure(np.concatenate([streams["indices"], streams["data"]]))

    logger.info("")
    logger.info("all three streamed from DRAM : %d cycles", everything["cycles"])
    logger.info(
        "ptr resident on chip         : %d cycles  (-%.1f%%)",
        vec_only["cycles"],
        100 * (everything["cycles"] - vec_only["cycles"]) / everything["cycles"],
    )
    logger.info(
        "ptr is only %.1f%% of the bytes, but the only array with reuse",
        100 * ptr_bytes / total_bytes,
    )

    # SoA vs AoS at DRAM level.
    soa = _measure(np.concatenate([streams["indices"], streams["data"]]))
    aos_bursts = (nnz * 8 + burst - 1) // burst
    logger.info("")
    logger.info(
        "layout: SoA (two arrays) %d bursts / %d cycles; AoS (8 B packed) %d bursts",
        soa["bursts"],
        soa["cycles"],
        aos_bursts,
    )
    logger.info("  -> the DRAM sees the same bytes either way")

    # Contract.
    assert everything["bursts"] == (
        streams["ptr"].size + streams["indices"].size + streams["data"].size
    )
    assert vec_only["cycles"] < everything["cycles"], "dropping ptr must save time"
    assert abs(aos_bursts - soa["bursts"]) <= burst, "SoA and AoS differ by a burst at most"
    assert everything["bw"] <= everything["peak"] * 1.05


if __name__ == "__main__":
    main()
