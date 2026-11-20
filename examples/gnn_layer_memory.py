#!/usr/bin/env python3
"""DES host pattern taken from gnnaccelsim (PipeGCN) -- DRAM as a component.

This is the shape a real accelerator simulator uses, reduced to the DRAM
half and made self-contained:

* ``Sim`` -- a cycle heap.  Host events (compute finish, DMA done) live
  here; DRAM time is advanced only up to the next host event.
* ``Dram`` -- one logical request (a byte range) is split into bursts and
  handed to :class:`pydramsim3.Memory` with a *finite outstanding window*.
  The ``on_done`` callback fires once, when every burst of that request
  has completed (tracked by tag quota), not once per burst.
* A GCN-like layer streams the adjacency in buffer-sized chunks, so the
  outstanding window stays full instead of draining between chunks.

Why the window matters: with ``outstanding_cap`` unset, ``submit_range``
parks everything and DRAM never sees a stall.  With ``"hw"`` the host has
to earn credit, which is what a real accelerator sees.

Run ``python examples/gnn_layer_memory.py``.
"""

from __future__ import annotations

import logging

import pydramsim3
from pydramsim3 import Window

logger = logging.getLogger("gnn_layer")

DRAM_CONFIG = "HBM1_4Gb_x128"
CORE_FREQ_GHZ = 1.0
BASE_ADDR = 1 << 20

# One GCN layer worth of traffic on a synthetic graph.
NUM_NODES = 8192
AVG_DEGREE = 16
FEATURE_DIM = 64
CHUNK_BYTES = 64 * 1024


class Sim:
    """Minimal DES host: a heap of ``(cycle, seq, callback)``."""

    def __init__(self) -> None:
        self.cycle = 0
        self._heap: list[tuple[int, int, object]] = []
        self._seq = 0

    def now(self) -> int:
        return self.cycle

    def schedule(self, at_cycle: int, fn) -> None:
        at = max(int(at_cycle), self.cycle)
        self._heap.append((at, self._seq, fn))
        self._seq += 1
        self._heap.sort()

    def peek(self) -> int | None:
        return self._heap[0][0] if self._heap else None

    def dispatch_due(self) -> None:
        while self._heap and self._heap[0][0] <= self.cycle:
            _, _, fn = self._heap.pop(0)
            fn()

    def run(self, dram: Dram) -> None:
        """Alternate DRAM progress with host events until both are idle."""
        for _ in range(10_000_000):
            self.dispatch_due()
            nxt = self.peek()
            if not dram.busy():
                if nxt is None:
                    return
                self.cycle = nxt
                continue
            if nxt is None:
                # Nothing else to do: jump to the next completion.
                dram.advance(None)
                continue
            # Only tick DRAM as far as the next host event.
            dram.advance(nxt)
            if self.peek() is not None and self.peek() <= self.cycle:
                continue
        raise RuntimeError("Sim.run: no progress")


class Dram:
    """pydramsim3-backed DRAM component with request-granular completions."""

    def __init__(self, sim: Sim, config_name: str, base: int = BASE_ADDR) -> None:
        self._sim = sim
        self._mc = pydramsim3.Memory.from_config(config_name, outstanding_cap=Window.HARDWARE)
        self.burst = int(self._mc.burst_size)
        self.clock_period = float(self._mc.clock_period)  # ns per DRAM cycle
        # DRAM cycles per core cycle.  HBM1 (tCK=2.0 ns) on a 1 GHz core:
        # one 1 ns core cycle is half a 2 ns DRAM cycle -> 0.5.
        self._mem_per_core = 1.0 / (CORE_FREQ_GHZ * self.clock_period)
        self._core_per_mem = 1.0 / self._mem_per_core
        self._acc = 0.0
        self._racc = 0.0
        self._next_addr = int(base)
        self._base = int(base)
        self.max_addr = int(self._mc.memory_size)
        self._cap = int(self._mc.outstanding_cap)
        self._next_id = 1
        self._pending: dict[int, list] = {}  # req_id -> [bursts_left, on_done, tag]

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        if self._mc is not None:
            self._mc.close()
            self._mc = None

    def __enter__(self) -> Dram:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- clocks ------------------------------------------------------------
    def mem_to_core(self, mem_cycles: int) -> int:
        if mem_cycles <= 0:
            return 0
        self._racc += mem_cycles * self._core_per_mem
        n = int(self._racc)
        self._racc -= n
        return n

    def _core_to_mem(self, core_cycles: int) -> int:
        self._acc += self._mem_per_core * core_cycles
        n = int(self._acc)
        self._acc -= n
        return n

    # -- address space -----------------------------------------------------
    def alloc(self, size_bytes: int) -> int:
        addr = (self._next_addr + self.burst - 1) & ~(self.burst - 1)
        if addr + size_bytes > self.max_addr:
            self._next_addr = self._base
            addr = (self._next_addr + self.burst - 1) & ~(self.burst - 1)
        self._next_addr = addr + size_bytes
        return addr

    # -- requests ----------------------------------------------------------
    def read(self, addr: int, size_bytes: int, on_done=None, tag=None) -> None:
        self._issue(addr, size_bytes, False, on_done, tag)

    def write(self, addr: int, size_bytes: int, on_done=None, tag=None) -> None:
        self._issue(addr, size_bytes, True, on_done, tag)

    def _issue(self, addr: int, size_bytes: int, is_write: bool, on_done, tag) -> None:
        n_bursts = (size_bytes + self.burst - 1) // self.burst
        if n_bursts <= 0:
            if on_done is not None:
                self._sim.schedule(self._sim.now(), lambda: on_done(tag))
            return
        req_id = self._next_id
        self._next_id += 1
        self._pending[req_id] = [n_bursts, on_done, tag]
        # Only requests with a callback need the tag-done stop; writes that
        # nobody waits for must not hold the host.
        if on_done is not None:
            self._mc.set_tag_quota(req_id, n_bursts)
        remaining = n_bursts
        a = addr
        while remaining > 0:
            parked = self._mc.submit_range(a, remaining, self.burst, is_write, tag=req_id)
            if parked == 0:
                self._wait_credit()
                continue
            remaining -= parked
            a += parked * self.burst

    def _wait_credit(self) -> None:
        """Stall the whole host until DRAM frees outstanding credit."""
        while self._mc.in_flight >= self._cap:
            self._commit(self._mc.take_events())
            slack = max(1, self._cap // 4)
            mem_dt = self._mc.advance(self._mc.credit(self._cap - slack + 1))
            if mem_dt == 0:
                raise RuntimeError("DRAM did not free outstanding credit")
            core_dt = self.mem_to_core(mem_dt)
            if core_dt > 0:
                self._shift_host(core_dt)
            self._commit(self._mc.take_events())

    def _shift_host(self, core_dt: int) -> None:
        """Move the host clock, keeping queued events in the future."""
        sim = self._sim
        shifted = [(c + core_dt, s, f) for c, s, f in sim._heap]
        sim._heap = shifted
        sim.cycle += core_dt

    # -- progress ----------------------------------------------------------
    def advance(self, deadline_core: int | None) -> int:
        """Tick DRAM to *deadline_core* (or to the next completion).

        Order matters: the host clock must reach the completion time
        *before* ``on_done`` fires, otherwise the callback is dated too
        early and the host clock collapses to the issue rate.
        """
        mc = self._mc
        # Completions already sitting in the buffer are older than "now".
        self._commit(mc.take_events())
        if deadline_core is None:
            if not mc.busy:
                return 0
            if any(e[1] is not None for e in self._pending.values()):
                # Chained reads: stop when a logical request finishes.
                mem_dt = mc.advance(mc.cycles(10_000_000, stop_on_tag=True))
            else:
                mem_dt = mc.advance(mc.completion(), max_cycles=10_000_000)
            self._sim.cycle += self.mem_to_core(mem_dt)
            self._commit(mc.take_events())
            return mem_dt

        gap = deadline_core - self._sim.cycle
        if gap <= 0:
            return 0
        planned = self._core_to_mem(gap)
        if planned <= 0:
            self._sim.cycle = deadline_core
            return 0
        mem_dt = mc.advance(mc.cycles(planned, stop_on_tag=True))
        if mem_dt >= planned:
            self._sim.cycle = deadline_core
        else:
            self._sim.cycle += self.mem_to_core(mem_dt)
        self._commit(mc.take_events())
        return mem_dt

    def _commit(self, completions) -> None:
        """Fire each logical request's on_done once its last burst lands."""
        sim = self._sim
        for ev in completions:
            entry = self._pending.get(ev.tag)
            if entry is None:
                continue
            entry[0] -= 1
            if entry[0] > 0:
                continue
            del self._pending[ev.tag]
            on_done, tag = entry[1], entry[2]
            if on_done is not None:
                sim.schedule(sim.now(), lambda f=on_done, t=tag: f(t))

    def busy(self) -> bool:
        return bool(self._pending) or self._mc.busy

    # -- stats -------------------------------------------------------------
    def bandwidth(self) -> float:
        return self._mc.stats().bandwidth

    def peak_bandwidth(self) -> float:
        return self._mc.peak_bandwidth

    def energy_pj(self) -> float:
        # DRAMsim3 reports V*mA*cyles; tCK(ns) turns that into pJ.
        stats = self._mc.raw_stats(refresh=False)
        raw = sum(float(ch.get("total_energy", 0.0)) for ch in stats.values())
        return raw * self.clock_period


def stream(dram: Dram, sim: Sim, addr: int, total_bytes: int, window: int) -> int:
    """Read *total_bytes* in buffer-sized chunks, keeping *window* in flight."""
    chunks = (total_bytes + CHUNK_BYTES - 1) // CHUNK_BYTES
    state = {"next": 0, "inflight": 0, "done": 0}
    finished = []

    def finish() -> None:
        finished.append(sim.now())

    def fill() -> None:
        while state["inflight"] < window and state["next"] < chunks:
            i = state["next"]
            state["next"] += 1
            state["inflight"] += 1
            size = min(CHUNK_BYTES, total_bytes - i * CHUNK_BYTES)
            dram.read(addr + i * CHUNK_BYTES, size, on_done=one_done, tag=i)

    def one_done(_tag=None) -> None:
        state["inflight"] -= 1
        state["done"] += 1
        if state["done"] >= chunks:
            finish()
            return
        fill()

    fill()
    sim.run(dram)
    return finished[0] if finished else sim.now()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    edges = NUM_NODES * AVG_DEGREE
    idx_bytes = edges * 4
    feat_bytes = NUM_NODES * FEATURE_DIM * 4
    out_bytes = NUM_NODES * FEATURE_DIM * 4

    with pydramsim3.Memory.from_config(DRAM_CONFIG) as probe:
        burst = probe.burst_size

    with Dram(Sim(), DRAM_CONFIG) as dram:
        assert dram.burst == burst
        sim = dram._sim
        idx_addr = dram.alloc(idx_bytes)
        feat_addr = dram.alloc(feat_bytes)
        out_addr = dram.alloc(out_bytes)

        logger.info(
            "config=%s burst=%dB channels=%d outstanding_cap=%d peak=%.1f GB/s",
            DRAM_CONFIG,
            burst,
            dram._mc.num_channels,
            dram._cap,
            dram.peak_bandwidth(),
        )
        logger.info(
            "traffic: idx=%.1f MB features=%.1f MB out=%.1f MB",
            idx_bytes / 1e6,
            feat_bytes / 1e6,
            out_bytes / 1e6,
        )

        # Aggregation phase: adjacency column then feature row per chunk.
        t0 = sim.now()
        stream(dram, sim, idx_addr, idx_bytes, window=2)
        stream(dram, sim, feat_addr, feat_bytes, window=2)
        agg_end = sim.now()

        # Write phase: nobody waits on these; the host drains them at the end.
        dram.write(out_addr, out_bytes)
        sim.run(dram)
        total = sim.now() - t0

        # Host accounting uses real DRAM cycles (never core cycles: the
        # 2:1 clock ratio would double the reported DRAM bandwidth).
        host_bw = dram._mc.stats().bandwidth
        logger.info(
            "aggregation=%d cycles, total=%d cycles (%.2f ns/cycle)",
            agg_end - t0,
            total,
            dram.clock_period,
        )
        logger.info(
            "DRAMsim3 bandwidth=%.1f GB/s (peak %.1f, %.0f%% of peak), "
            "host accounting=%.1f GB/s, energy=%.1f uJ",
            dram.bandwidth(),
            dram.peak_bandwidth(),
            100 * dram.bandwidth() / dram.peak_bandwidth(),
            host_bw,
            dram.energy_pj() / 1e6,
        )
        assert not dram.busy()


if __name__ == "__main__":
    main()
