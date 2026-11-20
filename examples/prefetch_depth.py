"""Prefetch depth sweep for a PipeGCN-shaped host.

PipeGCN (gnnaccelsim) already prefetches: ``prefetch_x`` / ``prefetch_a``
stream a region while the byte budget (``x_buf_bytes`` / ``a_buf_bytes``)
has room.  The only question that matters is *how deep* that budget needs
to be.  This example sweeps it.

Model: rows of ``ROW_BYTES`` are read into a buffer; the consumer processes
one row every ``compute_cycles`` DRAM cycles while ``buf_rows`` rows may be
in flight.  Depth 1 means "read a row, use it, read the next".

Run ``python examples/prefetch_depth.py``.
"""

from __future__ import annotations

import logging

import pydramsim3

logger = logging.getLogger("prefetch_depth")

CONFIG = "HBM1_4Gb_x128"
BASE = 0x100000
ROW_BYTES = 256
N_ROWS = 400
DEPTHS = (1, 2, 4, 8, 16, 32)
COMPUTE = (10, 30, 60, 120)


def run(buf_rows: int, compute_cycles: int) -> dict:
    """Prefetch up to ``buf_rows`` rows ahead; consume one per compute window."""
    with pydramsim3.Memory.from_config(CONFIG) as mem:
        burst = mem.burst_size
        per_row = ROW_BYTES // burst
        ready: dict[int, int] = {}
        issued = 0
        row = 0

        while row < N_ROWS:
            while issued < N_ROWS and issued < row + buf_rows:
                for b in range(per_row):
                    mem.submit(
                        BASE + issued * ROW_BYTES + b * burst,
                        False,
                        tag=issued * per_row + b,
                    )
                issued += 1
            # Wait for this row; keep events for rows we have not reached yet.
            while row not in ready:
                before = mem.current_cycle
                events = mem.wait()
                for ev in events:
                    ready.setdefault(ev.tag // per_row, ev.cycle)
                if mem.current_cycle == before and not events:
                    break
            if row not in ready:
                # Nothing left in flight: the tail rows were drained early
                # by a previous wait().  Read them synchronously.
                for b in range(per_row):
                    mem.submit(BASE + row * ROW_BYTES + b * burst, False, tag=-1)
                tail = (mem.advance(mem.idle()), mem.take_events())[1]
                cycle = tail[-1].cycle if tail else mem.current_cycle
                for r in range(row, N_ROWS):
                    ready.setdefault(r, cycle)
            if row not in ready:
                break
            mem.advance(mem.cycles(compute_cycles))
            row += 1
        (mem.advance(mem.idle()), mem.take_events())[1]
        return {
            "buf_rows": buf_rows,
            "compute": compute_cycles,
            "cycles": mem.current_cycle,
            "rows": row,
            "bw": mem.stats().bandwidth,
        }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logger.info("config=%s rows=%d row_bytes=%d (unit: DRAM cycles)", CONFIG, N_ROWS, ROW_BYTES)
    logger.info("%-10s %s", "buf_rows", " ".join(f"compute={c:<6d}" for c in COMPUTE))

    table: dict[int, dict[int, int]] = {}
    for depth in DEPTHS:
        row = {}
        for compute in COMPUTE:
            r = run(depth, compute)
            row[compute] = r["cycles"]
            assert r["rows"] == N_ROWS, f"{depth}/{compute}: only {r['rows']} rows"
        table[depth] = row
        logger.info("%-10d %s", depth, " ".join(f"{row[c]:<15d}" for c in COMPUTE))

    logger.info("")
    logger.info("speedup vs depth 1:")
    for depth in DEPTHS[1:]:
        gains = [f"compute={c}: {table[1][c] / table[depth][c]:.2f}x" for c in COMPUTE]
        logger.info("  depth %-3d %s", depth, "  ".join(gains))

    # Depth 1 -> 2 is the big jump when compute is short; longer compute
    # hides latency by itself, so the same jump is worth less.
    for compute in COMPUTE:
        base = table[1][compute]
        two = table[2][compute]
        deep = table[DEPTHS[-1]][compute]
        assert two < base, f"compute={compute}: depth 2 must help"
        assert deep <= two, f"compute={compute}: deeper must not regress"
    assert table[1][10] / table[2][10] > 1.5, "short compute: depth 2 is a big win"
    assert table[1][120] / table[2][120] < 1.3, "long compute hides latency already"
    # Prefetch matters more when compute cannot hide it.
    assert table[1][10] / table[DEPTHS[-1]][10] > table[1][120] / table[DEPTHS[-1]][120]
    # Depth past 8 buys almost nothing: the plateau is what to budget for.
    assert table[8][30] <= table[DEPTHS[-1]][30] * 1.02


if __name__ == "__main__":
    main()
