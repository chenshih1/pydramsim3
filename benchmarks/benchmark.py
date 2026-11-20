#!/usr/bin/env python3
"""Throughput of the issue paths: whole-trace vs per-request.

Run ``python benchmarks/benchmark.py``.
"""

from __future__ import annotations

import tempfile
import time

import numpy as np

from pydramsim3 import LatencyTracker, Memory

N = 100_000


def make_trace(n: int) -> tuple[np.ndarray, np.ndarray]:
    addrs = (0x1000 + np.arange(n) * 64).astype(np.uint64)
    writes = np.arange(n) % 2 == 1
    return addrs, writes


def bench(label: str, fn) -> None:
    t0 = time.perf_counter()
    cycles = fn()
    dt = time.perf_counter() - t0
    print(f"{label:24s} {N / dt / 1e3:8.0f} ktx/s  {dt * 1000:8.0f} ms  cycles={cycles}")


def main() -> None:
    addrs, writes = make_trace(N)
    with tempfile.TemporaryDirectory() as d:

        def run_batch():
            mem = Memory.from_config("DDR4_8Gb_x8_2400", working_dir=d)
            try:
                mem.submit_trace(addrs, writes)
                mem.advance(mem.idle())
                return mem.current_cycle
            finally:
                mem.close()

        bench("submit_trace (batch)", run_batch)

        def run_chunked():
            mem = Memory.from_config("DDR4_8Gb_x8_2400", working_dir=d)
            try:
                chunk = 4096
                sent = 0
                while sent < N:
                    got = mem.submit_batch(addrs[sent : sent + chunk], writes[sent : sent + chunk])
                    if got == 0:
                        mem.advance(mem.credit(mem.outstanding_cap or 1))
                        mem.take_events()
                        continue
                    sent += got
                mem.advance(mem.idle())
                mem.take_events()
                return mem.current_cycle
            finally:
                mem.close()

        bench("submit_batch chunked", run_chunked)

        tracker = LatencyTracker()

        def run_traced():
            mem = Memory.from_config("DDR4_8Gb_x8_2400", working_dir=d)
            try:
                cycles = mem.submit_trace(addrs, writes)
                mem.advance(mem.idle())
                tracker.add(mem.take_events())
                return cycles
            finally:
                mem.close()

        bench("submit_trace + tracker", run_traced)
        assert tracker.num_reads + tracker.num_writes == N


if __name__ == "__main__":
    main()
