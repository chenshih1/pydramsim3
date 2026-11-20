"""Integration sample: the gnnaccelsim / PipeGCN DES host pattern.

Upstream (``~/projects/pipegcn/gnnaccelsim``) drives pydramsim3 as a
component, not as a trace runner:

* a cycle heap owns host events;
* one logical request (a byte range) is split into bursts;
* ``Memory.set_tag_quota`` makes the C++ loop stop when *that request*
  finishes, so the callback fires once per request, not per burst;
* a finite ``outstanding_cap="hw"`` window means the issuer must earn
  credit, which is what a real accelerator sees.

These tests encode the host contract from that project so a change here
cannot silently break it.  They do not import gnnaccelsim (it pulls
torch/scipy); they reproduce its DRAM half.

See ``examples/gnn_layer_memory.py`` for the runnable version.
"""

from __future__ import annotations

import numpy as np
import pytest

import pydramsim3

CONFIG = "HBM1_4Gb_x128"
CORE_FREQ_GHZ = 1.0


class Host:
    """Cycle heap + DRAM component (gnnaccelsim's Sim/Dram contract)."""

    def __init__(self, config: str = CONFIG, cap: str | int | None = "hw") -> None:
        self.cycle = 0
        self._heap: list[tuple[int, int, object]] = []
        self._seq = 0
        self.mc = pydramsim3.Memory.from_config(config, outstanding_cap=cap)
        self.burst = int(self.mc.burst_size)
        self.tck = float(self.mc.clock_period)
        # DRAM cycles per core cycle.  HBM1 (tCK = 2.0 ns) on a 1 GHz core:
        # one 1 ns core cycle is half a DRAM cycle -> 0.5.
        self.mem_per_core = 1.0 / (CORE_FREQ_GHZ * self.tck)
        self._acc = 0.0
        self._racc = 0.0
        self.cap = int(self.mc.outstanding_cap)
        self._pending: dict[int, list] = {}
        self._next_id = 1
        self.traffic_bytes = 0

    def close(self) -> None:
        self.mc.close()

    # -- heap --------------------------------------------------------------
    def schedule(self, at: int, fn) -> None:
        at = max(int(at), self.cycle)
        self._heap.append((at, self._seq, fn))
        self._seq += 1
        self._heap.sort()

    def peek(self) -> int | None:
        return self._heap[0][0] if self._heap else None

    def dispatch_due(self) -> None:
        while self._heap and self._heap[0][0] <= self.cycle:
            _, _, fn = self._heap.pop(0)
            fn()

    # -- requests ----------------------------------------------------------
    def request(self, addr: int, size: int, is_write: bool, on_done=None, tag=None) -> None:
        n = (size + self.burst - 1) // self.burst
        self.traffic_bytes += size
        if n <= 0:
            if on_done is not None:
                self.schedule(self.cycle, lambda: on_done(tag))
            return
        rid = self._next_id
        self._next_id += 1
        self._pending[rid] = [n, on_done, tag]
        if on_done is not None:
            self.mc.set_tag_quota(rid, n)
        left, a = n, addr
        while left > 0:
            parked = self.mc.submit_range(a, left, self.burst, is_write, tag=rid)
            if parked == 0:
                self._stall_for_credit()
                continue
            left -= parked
            a += parked * self.burst

    def _stall_for_credit(self) -> None:
        while self.mc.in_flight >= self.cap:
            self._commit(self.mc.take_events())
            slack = max(1, self.cap // 4)
            dt = self.mc.advance(self.mc.credit(self.cap - slack + 1))
            if dt == 0:
                raise RuntimeError("no DRAM credit freed")
            core_dt = self.mem_to_core(dt)
            if core_dt > 0:
                self._heap = [(c + core_dt, s, f) for c, s, f in self._heap]
                self.cycle += core_dt
            self._commit(self.mc.take_events())

    def mem_to_core(self, mem_cycles: int) -> int:
        if mem_cycles <= 0:
            return 0
        self._racc += mem_cycles / self.mem_per_core
        n = int(self._racc)
        self._racc -= n
        return n

    def _core_to_mem(self, core_cycles: int) -> int:
        self._acc += core_cycles * self.mem_per_core
        n = int(self._acc)
        self._acc -= n
        return n

    def _commit(self, completions) -> None:
        for ev in completions:
            entry = self._pending.get(ev.tag)
            if entry is None:
                continue
            entry[0] -= 1
            if entry[0] > 0:
                continue
            del self._pending[ev.tag]
            cb, tag = entry[1], entry[2]
            if cb is not None:
                self.schedule(self.cycle, lambda f=cb, t=tag: f(t))

    def busy(self) -> bool:
        return bool(self._pending) or self.mc.busy

    # -- step --------------------------------------------------------------
    def step(self) -> bool:
        self.dispatch_due()
        nxt = self.peek()
        if not self.busy():
            if nxt is None:
                return False
            self.cycle = nxt
            return True
        if nxt is None:
            if not self.mc.busy:
                return False
            if any(e[1] is not None for e in self._pending.values()):
                dt = self.mc.advance(self.mc.cycles(10_000_000, stop_on_tag=True))
            else:
                dt = self.mc.advance(self.mc.completion(), max_cycles=10_000_000)
            self.cycle += self.mem_to_core(dt)
            self._commit(self.mc.take_events())
            if dt == 0 and not self._pending and self.mc.busy:
                raise RuntimeError("empty-heap jump made no progress")
            return True
        gap = nxt - self.cycle
        planned = self._core_to_mem(gap)
        if planned <= 0:
            self.cycle = nxt
            return True
        dt = self.mc.advance(self.mc.cycles(planned, stop_on_tag=True))
        self.cycle = nxt if dt >= planned else self.cycle + self.mem_to_core(dt)
        self._commit(self.mc.take_events())
        return True

    def run(self) -> None:
        for _ in range(1_000_000):
            if not self.step():
                return
        raise RuntimeError("host did not converge")


@pytest.fixture
def host(tmp_path):
    h = Host()
    h.mc.close()
    h.mc = pydramsim3.Memory.from_config(CONFIG, str(tmp_path), outstanding_cap="hw")
    h.cap = int(h.mc.outstanding_cap)
    yield h
    h.close()


def test_logical_request_fires_once(host) -> None:
    host.mc.close()
    host.mc = pydramsim3.Memory.from_config(CONFIG, outstanding_cap="hw")
    host.cap = int(host.mc.outstanding_cap)
    done = []
    host.request(0x100000, 256, False, on_done=lambda t: done.append(t), tag="r")
    assert host.busy()
    host.run()
    assert done == ["r"]
    assert not host.busy()


def test_chained_requests_are_ordered(host) -> None:
    done = []
    a1, a2 = 0x100000, 0x200000

    def second(tag):
        done.append(("a", host.cycle))
        host.request(a2, 4096, False, on_done=lambda t: done.append(("b", host.cycle)), tag="b")

    host.request(a1, 4096, False, on_done=second, tag="a")
    host.run()
    assert [k for k, _ in done] == ["a", "b"]
    assert done[0][1] < done[1][1]


def test_outstanding_window_is_finite(host) -> None:
    assert host.cap == 8 * 32 + 8  # HBM1: channels * trans_queue_size + channels
    peak = 0
    orig = host.mc.submit_range

    def wrapped(*a, **kw):
        nonlocal peak
        n = orig(*a, **kw)
        peak = max(peak, host.mc.in_flight)
        assert host.mc.in_flight <= host.cap
        return n

    host.mc.submit_range = wrapped
    done = []
    nbytes = host.cap * host.burst * 4
    host.request(0x100000, nbytes, False, on_done=lambda t: done.append(t), tag=1)
    host.run()
    assert done == [1]
    assert peak == host.cap


def test_fire_and_forget_writes_drain(host) -> None:
    host.request(0x100000, 4096, True)
    host.run()
    assert not host.busy()


def test_host_events_date_after_dram_time(host) -> None:
    """A 1-cycle host event must not freeze the DRAM clock."""
    hits = []
    for t in range(1, 201):
        host.schedule(t, lambda: None)
    host.request(0x100000, 64, False, on_done=lambda t: hits.append(host.cycle), tag="r")
    host.run()
    assert hits and hits[0] <= 201
    assert not host.busy()


def test_bandwidth_matches_dramsim3(host) -> None:
    """Host accounting and DRAMsim3's own stat agree on the same run."""
    host.request(0x100000, 1 << 20, False)
    host.run()
    stats = host.mc.raw_stats(refresh=False)
    dramsim3_bw = sum(float(ch["average_bandwidth"]) for ch in stats.values())
    host_bw = host.mc.stats().bandwidth
    assert host_bw == pytest.approx(dramsim3_bw, rel=1e-9)
    assert dramsim3_bw <= host.mc.peak_bandwidth * 1.05


def test_clock_ratio_matches_tck() -> None:
    """HBM1 at 1 GHz: one core cycle is 0.5 DRAM cycles.

    DRAMsim3's tCK is one DRAM cycle (2.0 ns for HBM1), so a 1 ns core
    cycle covers 0.5 of them.  Use the real DRAM cycle count for host-side
    bandwidth; scaling it by the core ratio overstates DRAM bandwidth.
    """
    h = Host()
    try:
        assert h.tck == pytest.approx(2.0)
        assert h.mem_per_core == pytest.approx(0.5)
        h.request(0x100000, 1 << 19, False)
        h.run()
        # Core cycles accumulate at twice the DRAM cycle count here.
        assert h.cycle / h.mc.current_cycle == pytest.approx(2.0, rel=0.05)
        # Host bandwidth must be computed from DRAM cycles, not core cycles.
        bw = h.mc.stats().bandwidth
        assert bw <= h.mc.peak_bandwidth * 1.05
    finally:
        h.close()


def test_no_event_lost_after_run_trace(tmp_path) -> None:
    """Events buffered by run_trace must still be reachable via completions()."""
    mem = pydramsim3.Memory.from_config(CONFIG, str(tmp_path))
    n = 64
    addrs = (0x1000 + np.arange(n) * mem.burst_size).astype(np.uint64)
    mem.submit_trace(addrs, np.zeros(n, dtype=bool))
    mem.advance(mem.idle())
    assert not mem.busy
    assert len(mem.take_events()) == n
    mem.close()
