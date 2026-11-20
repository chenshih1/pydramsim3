"""Discrete-event DRAM host: issue, advance, take completions.

DRAMsim3 stays cycle-accurate in C++; Python only wakes on completions or
a host deadline.

Two ways to move time:

* :meth:`Memory.advance` with a typed stop condition -- ``mem.cycles(n)``,
  ``mem.until(t)``, ``mem.completion()``, ``mem.idle()``, ``mem.credit(n)``,
  ``mem.accept(addr, w)`` -- returns the cycles executed.
* :meth:`Memory.wait` returns the completions at the *earliest* pending
  timestamp, which is what a DES host wants when it must react at that
  exact cycle.

Collect buffered events with :meth:`Memory.take_events` (or
:meth:`Memory.take_events_numpy` for bulk), and aggregate statistics with
:meth:`Memory.stats`.
"""

from __future__ import annotations

import contextlib
import enum
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple, NoReturn, Union

import numpy as np
import numpy.typing as npt

from ._dramsim3 import _SimEngine as _Engine

__all__ = [
    "Completion",
    "Cycles",
    "DebugState",
    "Memory",
    "RequestType",
    "Stats",
    "StopCondition",
    "Until",
    "UntilAccept",
    "UntilCompletion",
    "UntilCredit",
    "UntilIdle",
    "Window",
]

_MAX_CYCLES = 10_000_000
# Ceiling for a host deadline (``advance(until(t))``).  DRAMsim3 ticks at
# ~440 ns per cycle, so 10 million cycles is already ~4.4 s of wall clock;
# anything above this is a mistake that would look like a hang.
_MAX_DEADLINE_CYCLES = 10_000_000


class RequestType(enum.Enum):
    """Direction of a memory transaction."""

    READ = 0
    WRITE = 1

    def __bool__(self) -> bool:
        """True for writes, so a RequestType drops into bool ``is_write`` args."""
        return self is RequestType.WRITE


class Completion(NamedTuple):
    """A completed memory transaction.

    ``cycle`` is the engine clock after the ClockTick that produced the
    completion.
    """

    addr: int
    latency: int
    tag: int
    is_write: bool
    cycle: int = 0


class DebugState(NamedTuple):
    """Stall snapshot (no ticking).

    Field access (``st.in_flight``) and dict indexing (``st["in_flight"]``)
    both work.  ``_asdict()`` is the full mapping; iterating the tuple
    still yields values in field order.
    """

    cycle: int
    in_flight: int
    frontend: int
    outstanding_reads: int
    outstanding_writes: int
    unmatched_callbacks: int
    frontend_blocked_writes: int

    def __getitem__(self, key: str | int) -> int:  # type: ignore[override]
        if isinstance(key, str):
            try:
                return int(getattr(self, key))
            except AttributeError as exc:
                raise KeyError(key) from exc
        return int(tuple.__getitem__(self, key))


@dataclass(frozen=True)
class Cycles:
    """Advance at most *count* clocks; optionally stop early on a tag quota."""

    count: int
    stop_on_tag: bool = False


@dataclass(frozen=True)
class Until:
    """Advance to an absolute cycle; optionally stop at the first completion."""

    cycle: int
    stop_on_completion: bool = True


@dataclass(frozen=True)
class UntilIdle:
    """Advance until nothing is outstanding (drains the controller)."""


@dataclass(frozen=True)
class UntilCompletion:
    """Advance to the next completion callback (or idle)."""


@dataclass(frozen=True)
class UntilCredit:
    """Advance until ``in_flight < below`` (strictly below)."""

    below: int


@dataclass(frozen=True)
class UntilAccept:
    """Advance until a submit of this address/direction would be accepted."""

    addr: int
    is_write: bool = False


StopCondition = Union[
    Cycles,
    Until,
    UntilIdle,
    UntilCompletion,
    UntilCredit,
    UntilAccept,
]
"""What :meth:`Memory.advance` should stop on.

These are plain data, so a typo or a wrong argument type is a static
error rather than a silent mis-run:

    mem.advance(mem.cycles(-1))       # runtime ValueError (validated)
    mem.advance(mem.credit("8"))      # mypy: expected int
    mem.advance(mem.credti(8))        # mypy: no attribute 'credti'
"""


class Window(enum.Enum):
    """Outstanding-admission window for :class:`Memory`.

    ``UNBOUNDED`` parks without a credit limit -- convenient for a quick
    measurement, but it allows more bursts in flight than the hardware
    holds, so the bandwidth it reports is optimistic.

    ``HARDWARE`` is ``channels * trans_queue_size + channels`` (one skid
    slot per channel), which is what a real memory controller sustains.

    Pass an int for an explicit window, e.g. to model an MSHR-limited core.
    """

    UNBOUNDED = "unbounded"
    HARDWARE = "hw"

    def __str__(self) -> str:
        return self.value


def _coerce_window(
    cap: int | Window | str | None,
    hardware: int,
) -> int:
    """Normalise an outstanding-window setting to a burst count.

    ``None``, ``0`` and ``Window.UNBOUNDED`` all mean "no limit".  Strings
    are accepted for backwards compatibility (``"hw"``) but an enum is the
    documented form.  Floats and bools are rejected: ``1.5`` used to be
    truncated to 1 and ``True`` to 1, both silently.
    """
    if cap is None:
        return 0
    if isinstance(cap, Window):
        return 0 if cap is Window.UNBOUNDED else hardware
    if isinstance(cap, bool):
        raise ValueError(f"outstanding_cap must be an int, Window or None, not {cap!r}")
    if isinstance(cap, str):
        key = cap.strip().lower()
        if key in ("", "none", "unbounded", "0"):
            return 0
        if key in ("hw", "hardware"):
            return hardware
        raise ValueError(
            f"outstanding_cap={cap!r} is not a window; use Window.HARDWARE, "
            f"Window.UNBOUNDED, or an int"
        )
    if isinstance(cap, float):
        raise ValueError(f"outstanding_cap must be a whole number of bursts, got {cap!r}")
    value = int(cap)
    if value < 0:
        raise ValueError("outstanding_cap must be >= 0")
    return value


class Stats:
    """DRAM statistics for one measurement epoch.

    Wraps DRAMsim3's per-channel JSON so callers do not have to sum
    channels themselves -- reading ``raw_stats()["0"]`` on an 8-channel
    HBM stack under-reports bandwidth by ~8x.

    All bandwidth values are bytes/ns = GB/s, matching DRAMsim3.
    ``energy_pj`` converts DRAMsim3's ``V*mA*cycles`` by ``tCK``.
    """

    __slots__ = ("_raw", "bandwidth", "energy_pj", "peak_bandwidth", "per_channel")

    def __init__(
        self,
        bandwidth: float,
        peak_bandwidth: float,
        energy_pj: float,
        per_channel: dict[int, dict[str, Any]],
        raw: dict[str, Any],
    ) -> None:
        self.bandwidth = bandwidth
        self.peak_bandwidth = peak_bandwidth
        self.energy_pj = energy_pj
        self.per_channel = per_channel
        self._raw = raw

    @property
    def utilization(self) -> float:
        """Achieved bandwidth as a fraction of the pin-rate peak (0..1)."""
        if self.peak_bandwidth <= 0:
            return 0.0
        return self.bandwidth / self.peak_bandwidth

    @property
    def raw(self) -> dict[str, Any]:
        """The unmodified DRAMsim3 JSON, keyed by channel number."""
        return self._raw

    def __repr__(self) -> str:
        return (
            f"Stats(bandwidth={self.bandwidth:.2f} GB/s, "
            f"peak={self.peak_bandwidth:.2f} GB/s, "
            f"util={100 * self.utilization:.0f}%, "
            f"energy={self.energy_pj / 1e6:.1f} uJ, "
            f"channels={len(self.per_channel)})"
        )


def _completion_list(engine: _Engine) -> list[Completion]:
    addrs, lats, tags, cycles, writes = engine.take_completions()
    return [
        Completion(addr, lat, tag, bool(is_wr), cycle)
        for addr, lat, tag, cycle, is_wr in zip(addrs, lats, tags, cycles, writes)
    ]


class Memory:
    """DRAM timing model for a discrete-event host.

    Parameters
    ----------
    config_file:
        Path to a DRAMsim3 ``.ini`` config.
    working_dir:
        Directory for DRAMsim3 output files.  If omitted, a temporary
        directory is created and removed when :meth:`close` runs (also
        from ``with`` / garbage collection).
    frontend_queue:
        If True (default), ``submit`` parks on a software queue when the
        controller will not accept this address/direction.  Latency
        includes that queue wait.  Queued requests still drain with
        per-channel HOL bypass.  If False, ``submit`` returns ``None``
        when DRAMsim3 rejects this call; later calls are independent.
    outstanding_cap:
        Finite in-flight window (DRAMsim3 outstanding + frontend), in
        bursts.  ``None`` / ``0`` is unbounded.  ``"hw"`` is
        ``channels * trans_queue_size + channels`` (one extra skid slot
        per channel).  When the window is full, ``submit`` /
        ``submit_range`` refuse more traffic; the host must tick until a
        completion frees a credit.  Does not change HOL bypass of
        requests already queued.
    burst_size:
        If given, assert that it matches DRAMsim3's configured burst size.
    """

    def __init__(
        self,
        config_file: str,
        working_dir: str | None = None,
        *,
        frontend_queue: bool = True,
        outstanding_cap: int | Window | str | None = None,
    ) -> None:
        self._tmp: TemporaryDirectory | None = None
        if working_dir is None:
            self._tmp = TemporaryDirectory(prefix="pydramsim3_")
            working_dir = self._tmp.name
        self._working_dir = Path(working_dir).expanduser().resolve()
        self._config_file = Path(config_file).expanduser()
        # Hand DRAMsim3 the resolved directory so it cannot diverge from
        # stats_json_path if the process later calls os.chdir().
        self._engine = _Engine(str(self._config_file), str(self._working_dir), True)
        self._frontend_queue = bool(frontend_queue)
        self._next_tag = 1
        self.outstanding_cap = outstanding_cap
        self._memory_size = int(self._engine.memory_size)
        self._stats_cache: dict[str, Any] | None = None
        self._held: list[Completion] = []

    @property
    def _engine(self) -> _Engine:
        """The C++ engine; raises a clear error once :meth:`close` ran."""
        engine = self.__dict__.get("_engine_ref")
        if engine is None:
            raise RuntimeError("Memory is closed; create a new instance")
        return engine

    @_engine.setter
    def _engine(self, engine: _Engine) -> None:
        self.__dict__["_engine_ref"] = engine

    def close(self) -> None:
        """Release the engine, then delete a default temporary working_dir.

        Idempotent.  Any later call raises ``RuntimeError`` instead of an
        ``AttributeError`` from a half-torn-down object.
        """
        engine = self.__dict__.pop("_engine_ref", None)
        if engine is not None:
            del engine
        tmp = self.__dict__.get("_tmp")
        if tmp is not None:
            tmp.cleanup()
            self._tmp = None

    @property
    def closed(self) -> bool:
        """True once :meth:`close` has run."""
        return self.__dict__.get("_engine_ref") is None

    def __enter__(self) -> Memory:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def __repr__(self) -> str:
        # repr() must never raise: it runs in REPL echo, logging and
        # debuggers, including after close() or on a half-built object.
        name = getattr(self, "_config_file", None)
        name = name.name if name is not None else "?"
        if self.__dict__.get("_engine_ref") is None:
            return f"Memory(config={name!r}, closed=True)"
        try:
            return (
                f"Memory(config={name!r}, "
                f"tck={self.clock_period:.2f}ns, "
                f"burst={self.burst_size}B, "
                f"busy={self.busy})"
            )
        except Exception:
            return f"Memory(config={name!r})"

    @classmethod
    def from_config(
        cls,
        config_name: str,
        working_dir: str | None = None,
        *,
        frontend_queue: bool = True,
        outstanding_cap: int | Window | str | None = None,
    ) -> Memory:
        """Create from a bundled config name (e.g. ``DDR4_8Gb_x8_2400``)."""
        from . import resolve_config

        return cls(
            str(resolve_config(config_name)),
            working_dir,
            frontend_queue=frontend_queue,
            outstanding_cap=outstanding_cap,
        )

    @staticmethod
    def _hardware_outstanding_cap(num_channels: int, queue_size: int) -> int:
        """MC depth for one direction plus one skid slot per channel.

        HBM1 (8 channels, ``trans_queue_size=32``) is 264 bursts.  This is
        what ``outstanding_cap="hw"`` expands to; the formula is an
        implementation detail, so it is not part of the public API.
        """
        return int(num_channels) * int(queue_size) + int(num_channels)

    # -- issue --------------------------------------------------------------

    @staticmethod
    def _check_non_negative(name: str, value: int) -> int:
        """Reject negative counts early with a clear message.

        pybind11 raises a bare TypeError ("incompatible function
        arguments") for negative unsigned values, which reads as a bug in
        the caller rather than a rejected argument.
        """
        v = int(value)
        if v < 0:
            raise ValueError(f"{name} must be >= 0, got {v}")
        return v

    def _check_addr(self, addr: int) -> None:
        """Reject addresses outside the mapped space.

        DRAMsim3 aliases ``addr`` modulo ``channels * channel_size``: an
        out-of-range address silently lands on a physical location that
        another object may own, producing row hits that never happen in
        hardware.  Cheap (one compare) and on by default.

        Negative addresses are rejected too: they never meaningful and
        would wrap to a huge uint64.
        """
        if addr < 0:
            raise ValueError(f"address must be >= 0, got {addr}")
        if addr >= self._memory_size:
            raise ValueError(
                f"address 0x{addr:x} is outside the mapped space "
                f"[0x0, 0x{self._memory_size:x}); DRAMsim3 would alias it"
            )

    def _check_range(self, addr: int, count: int, stride: int) -> None:
        if count <= 0:
            return
        if addr < 0:
            raise ValueError(f"addr must be >= 0, got {addr}")
        last = addr + (count - 1) * stride
        if last >= self._memory_size:
            raise ValueError(
                f"burst range ends at 0x{last:x}, outside the mapped space "
                f"[0x0, 0x{self._memory_size:x}); DRAMsim3 would alias it"
            )

    def submit(
        self,
        addr: int,
        is_write: bool | RequestType = False,
        tag: int | None = None,
    ) -> int | None:
        """Issue one burst.  Returns the request tag, or None if rejected.

        With the default frontend queue the call returns a tag unless
        ``outstanding_cap`` is full (then ``None``).  Without the
        frontend, returns None when the cap is full, a write aliases an
        in-flight read, or DRAMsim3 will not accept this address and
        direction; later calls are independent.

        Check the result with ``is not None``: tag ``0`` is valid and
        would look false in a bare ``if submit(...)``.
        """
        auto_tag = tag is None
        req_tag = self._next_tag if tag is None else tag
        is_wr = bool(is_write)
        self._check_addr(int(addr))
        if self._frontend_queue:
            if not self._engine.park(addr, is_wr, req_tag):
                return None
            if auto_tag:
                self._next_tag += 1
            return req_tag
        if self._engine.try_admit(addr, is_wr, req_tag):
            if auto_tag:
                self._next_tag += 1
            return req_tag
        return None

    def submit_range(
        self,
        addr: int,
        count: int,
        stride: int,
        is_write: bool | RequestType = False,
        tag: int | None = None,
    ) -> int:
        """Issue up to *count* bursts at ``addr, addr+stride, ...``.

        Returns how many bursts were parked (``0`` if none).  With the
        frontend queue this parks then drains once (same admission
        order as *count* :meth:`submit` calls with no clock tick in
        between).  With ``outstanding_cap`` only bursts that fit in the
        window are parked.  Without a frontend, submits one-by-one and
        stops at the first rejection (already-accepted bursts stay in
        the controller).
        """
        # A bool or float here is almost always a positional-argument slip:
        # submit_range(addr, False, 64) used to mean count=0 and return 0
        # silently, and 4.7 truncated to 4.
        if isinstance(count, bool) or isinstance(stride, bool):
            raise TypeError(
                "count and stride must be ints, not bool "
                "(did you pass is_write in the wrong position?)"
            )
        if isinstance(count, float) or isinstance(stride, float):
            raise TypeError(
                f"count and stride must be whole numbers, got count={count!r}, stride={stride!r}"
            )
        if count < 0:
            raise ValueError("count must be >= 0")
        if stride < 0:
            raise ValueError("stride must be >= 0")
        if count == 0:
            return 0
        auto_tag = tag is None
        req_tag = self._next_tag if tag is None else tag
        is_wr = bool(is_write)
        self._check_range(int(addr), int(count), int(stride))
        if self._frontend_queue:
            parked = int(
                self._engine.park_range(int(addr), int(count), int(stride), is_wr, int(req_tag))
            )
        else:
            parked = 0
            a = int(addr)
            step = int(stride)
            for _ in range(int(count)):
                if not self._engine.try_admit(a, is_wr, req_tag):
                    break
                a += step
                parked += 1
        if parked and auto_tag:
            self._next_tag += 1
        return parked

    def submit_batch(
        self,
        addrs: npt.ArrayLike,
        writes: npt.ArrayLike,
        tags: npt.ArrayLike | None = None,
    ) -> int:
        """Issue an inhomogeneous batch of bursts in one C++ call.

        ``addrs`` / ``writes`` / ``tags`` are equal-length sequences (lists
        or numpy arrays; `uint64` / `bool` / `uint64` convert zero-copy
        when already contiguous).  This is the interaction primitive for a
        co-simulating accelerator: hundreds of independent requests cost
        one Python->C++ round trip instead of one per burst.

        Returns how many bursts were accepted.  A short count means the
        caller hit a limit at that index:

        * frontend queue (default): ``outstanding_cap`` is full; the
          remaining bursts were **not** queued, so retry them after
          ``advance(credit(n))``.
        * ``frontend_queue=False``: DRAMsim3 rejected that address and
          direction (queue full or an R→W alias); retry after
          ``advance(accept(addr, is_write))``.

        Already-accepted bursts stay in DRAMsim3, so retry the *tail*
        starting at the returned index.  ``tags`` defaults to all zeros.
        Auto-tagging is not applied: pass explicit tags when you need to
        correlate completions.
        """
        # Validate the caller's values *before* the uint64 cast: casting a
        # negative int silently wraps to a huge positive address.
        raw_addrs = np.asarray(addrs)
        if (
            raw_addrs.size
            and np.issubdtype(raw_addrs.dtype, np.signedinteger)
            and int(raw_addrs.min()) < 0
        ):
            raise ValueError("addrs must be non-negative")
        addrs_arr = np.ascontiguousarray(addrs, dtype=np.uint64)
        writes_arr = np.ascontiguousarray(writes, dtype=bool)
        if addrs_arr.ndim != 1 or writes_arr.ndim != 1:
            raise ValueError("addrs and writes must be 1-D")
        if addrs_arr.size != writes_arr.size:
            raise ValueError("addrs and writes must have the same length")
        tags_arr: npt.NDArray[np.uint64] | None = None
        if tags is not None:
            tags_arr = np.ascontiguousarray(tags, dtype=np.uint64)
            if tags_arr.ndim != 1 or tags_arr.size != addrs_arr.size:
                raise ValueError("tags must be 1-D and the same length as addrs")
        if addrs_arr.size == 0:
            return 0
        if int(addrs_arr.max()) >= self._memory_size:
            raise ValueError(
                f"an address is outside the mapped space "
                f"[0x0, 0x{self._memory_size:x}); DRAMsim3 would alias it"
            )
        if self._frontend_queue:
            return int(self._engine.park_batch(addrs_arr, writes_arr, tags_arr))
        return int(self._engine.admit_batch(addrs_arr, writes_arr, tags_arr))

    def submit_trace(
        self,
        addrs: npt.ArrayLike,
        writes: npt.ArrayLike,
        tags: npt.ArrayLike | None = None,
        *,
        gap_cycles: int = 0,
    ) -> int:
        """Issue a whole trace, earning credit as needed.  Returns bursts sent.

        This is the replacement for the removed ``replay`` / ``run_trace``:
        a static trace is just a batch that may need credit, expressed with
        the same primitives a live host uses.

            mem.submit_trace(addrs, writes)
            mem.advance(mem.idle())
            events = mem.take_events()

        Blocks are sized to the outstanding window, so it works with
        ``outstanding_cap`` set.  ``gap_cycles`` inserts idle clocks between
        transactions (issued one at a time, since a gap belongs between
        them).

        Completions that arrive while the trace is being issued are kept:
        they stay buffered for :meth:`take_events` after you drain.  A
        static trace is::

            mem.submit_trace(addrs, writes)
            mem.advance(mem.idle())
            events = mem.take_events()
        """
        addrs_arr = np.ascontiguousarray(addrs, dtype=np.uint64)
        writes_arr = np.ascontiguousarray(writes, dtype=bool)
        if addrs_arr.ndim != 1 or writes_arr.ndim != 1:
            raise ValueError("addrs and writes must be 1-D")
        if addrs_arr.size != writes_arr.size:
            raise ValueError("addrs and writes must have the same length")
        tags_arr: npt.NDArray[np.uint64] | None = None
        if tags is not None:
            tags_arr = np.ascontiguousarray(tags, dtype=np.uint64)
            if tags_arr.ndim != 1 or tags_arr.size != addrs_arr.size:
                raise ValueError("tags must be 1-D and the same length as addrs")
        if addrs_arr.size == 0:
            return 0
        if int(addrs_arr.max()) >= self._memory_size:
            raise ValueError(
                f"an address is outside the mapped space "
                f"[0x0, 0x{self._memory_size:x}); DRAMsim3 would alias it"
            )

        if gap_cycles:
            sent = 0
            for i in range(addrs_arr.size):
                one = slice(i, i + 1)
                while (
                    self.submit_batch(
                        addrs_arr[one],
                        writes_arr[one],
                        None if tags_arr is None else tags_arr[one],
                    )
                    == 0
                ):
                    cap = self.outstanding_cap
                    if cap > 0 and self.in_flight >= cap:
                        self.advance(self.credit(cap))
                    else:
                        self.advance(self.accept(int(addrs_arr[i]), bool(writes_arr[i])))
                    self._park_back(self.take_events())
                sent += 1
                self.advance(self.cycles(gap_cycles))
            return sent

        sent = 0
        while sent < addrs_arr.size:
            tail = slice(sent, None)
            tags_tail = None if tags_arr is None else tags_arr[tail]
            parked = self.submit_batch(addrs_arr[tail], writes_arr[tail], tags_tail)
            if parked > 0:
                sent += parked
                continue
            # Rejected.  Two distinct causes, and they need different waits:
            #   * the credit window is full  -> wait for in-flight to drop
            #   * DRAMsim3 refused this addr/direction (queue full, or a
            #     write aliasing an in-flight read) -> wait until it would
            #     accept that exact transaction
            cap = self.outstanding_cap
            if cap > 0 and self.in_flight >= cap:
                self.advance(self.credit(cap))
            else:
                self.advance(self.accept(int(addrs_arr[sent]), bool(writes_arr[sent])))
            self._park_back(self.take_events())
        return sent

    def _park_back(self, events: list[Completion]) -> None:
        """Re-buffer completions drained during submission.

        ``submit_trace`` has to tick (to earn backpressure credit) while the
        caller has not asked for events yet.  Discarding them would silently
        lose completions; instead they are kept for the next
        :meth:`take_events`.
        """
        if events:
            self._held = events + self._held

    def set_tag_quota(self, tag: int, remaining: int) -> None:
        """Remaining bursts for a logical request.  ``remaining=0`` clears it.

        ``advance(cycles(n, stop_on_tag=True))`` returns as soon as any
        quota hits zero, so a chained request can be issued at that cycle.
        """
        self._engine.set_tag_quota(int(tag), int(remaining))

    # -- event loop (returns Completion lists) ------------------------------

    def _ingest(self) -> None:
        evs = _completion_list(self._engine)
        if evs:
            self._held.extend(evs)

    def _pop_due(self) -> list[Completion]:
        """Pop held completions that share the earliest timestamp."""
        if not self._held:
            return []
        t0 = self._held[0].cycle
        n = 0
        for ev in self._held:
            if ev.cycle != t0:
                break
            n += 1
        due, self._held = self._held[:n], self._held[n:]
        return due

    def _pop_all_held(self) -> list[Completion]:
        evs, self._held = self._held, []
        return evs

    def step(
        self,
        cond: StopCondition,
        *,
        max_cycles: int = _MAX_CYCLES,
    ) -> tuple[int, list[Completion]]:
        """Advance and collect in one call: ``(cycles, events)``.

        Convenience for a DES inner loop that needs both halves of a step
        without a second trip through Python:

            n, events = mem.step(mem.completion())

        Equivalent to ``advance(cond, max_cycles=...)`` followed by
        ``take_events()``; the engine's own mutex covers each C++ call, so
        this is not a transaction across both -- do not rely on it for
        cross-thread atomicity.  Returns the cycles executed and every
        completion buffered during the step (including earlier uncollected
        ones).
        """
        advanced = self.advance(cond, max_cycles=max_cycles)
        return advanced, self.take_events()

    def take_events(self) -> list[Completion]:
        """Return and clear every buffered completion (no ticking).

        Pairs with :meth:`advance`: ``advance(...)`` moves time,
        ``take_events()`` collects what finished, in DRAMsim3 callback
        order.  Use :meth:`wait` instead when you want the host to stop at
        the *earliest* timestamp rather than receive the whole backlog.

        Includes any timestamps the event loop is still holding, so this
        is always safe to call.  For millions of events use
        :meth:`take_events_numpy`, which skips building ``Completion``
        objects.
        """
        self._ingest()
        return self._pop_all_held()

    def take_events_numpy(
        self,
    ) -> tuple[
        npt.NDArray[np.uint64],
        npt.NDArray[np.uint64],
        npt.NDArray[np.uint64],
        npt.NDArray[np.uint64],
        npt.NDArray[np.bool_],
    ]:
        """Buffered completions as numpy columns (no ticking).

        ``(addr, latency, tag, cycle, is_write)`` in DRAMsim3 callback
        order -- the same data as :meth:`take_events` without per-event
        Python objects, for multi-million-transaction traces.
        """
        if self._held:
            raise RuntimeError(
                "take_events_numpy: the event loop still holds undispatched "
                "timestamps; consume them with wait() first"
            )
        return self._engine.take_completions_np()

    def wait(self, max_cycles: int = _MAX_CYCLES) -> list[Completion]:
        """Advance to the next completion timestamp and return those events.

        This is the DES primitive: the host stops at the *earliest* pending
        timestamp so it can issue follow-up traffic at that exact cycle.
        Contrast :meth:`take_events`, which drains the whole backlog.

        Already-buffered events at the earliest cycle are returned without
        ticking.  Raises ``RuntimeError`` if still busy after *max_cycles*
        with no new completion.  For a cycle count only, use
        ``advance(completion())``.
        """
        max_cycles = self._check_non_negative("max_cycles", max_cycles)
        self._ingest()
        due = self._pop_due()
        if due:
            return due
        if not self.busy:
            return []
        self.advance(self.completion(), max_cycles=max_cycles)
        self._ingest()
        due = self._pop_due()
        if not due and self.busy:
            self._timeout("wait", max_cycles, "no completion")
        return due

    # -- time advance -------------------------------------------------------
    #
    # One entry point, typed stop conditions.  The named constructors keep
    # call sites short while giving the type checker everything it needs
    # (a typo is an attribute error, not a silent mis-run).

    @staticmethod
    def cycles(count: int, *, stop_on_tag: bool = False) -> Cycles:
        """Advance at most *count* clocks.  See :meth:`advance`."""
        return Cycles(int(count), stop_on_tag)

    @staticmethod
    def until(cycle: int, *, stop_on_completion: bool = True) -> Until:
        """Advance to an absolute cycle.  See :meth:`advance`."""
        return Until(int(cycle), stop_on_completion)

    @staticmethod
    def idle() -> UntilIdle:
        """Drain: advance until nothing is outstanding."""
        return UntilIdle()

    @staticmethod
    def completion() -> UntilCompletion:
        """Advance to the next completion callback."""
        return UntilCompletion()

    @staticmethod
    def credit(below: int) -> UntilCredit:
        """Advance until ``in_flight < below`` (strictly below).

        ``credit(8)`` returns once 7 or fewer bursts are outstanding, so a
        caller waiting for one free slot passes ``cap`` and gets ``cap-1``.
        """
        return UntilCredit(int(below))

    @staticmethod
    def accept(addr: int, is_write: bool = False) -> UntilAccept:
        """Advance until this address/direction would be accepted."""
        return UntilAccept(int(addr), bool(is_write))

    def advance(self, cond: StopCondition, *, max_cycles: int = _MAX_CYCLES) -> int:
        """Advance the DRAM clock and return the cycles actually executed.

        *cond* says where to stop.  Build it with the named constructors::

            mem.advance(mem.completion())            # next callback
            mem.advance(mem.cycles(100))             # exactly 100 clocks
            mem.advance(mem.until(10_000))           # host deadline
            mem.advance(mem.idle())                  # drain
            mem.advance(mem.credit(8))               # wait for credit
            mem.advance(mem.accept(addr, True))      # wait for backpressure

        Completions stay buffered; read them with :meth:`pull` /
        :meth:`take_events`, or use :meth:`wait` to get them directly.

        ``max_cycles`` bounds the jump.  It applies to ``idle`` /
        ``completion`` / ``credit`` / ``accept`` always, and to ``cycles``
        only as an upper bound when *n* exceeds it.  ``until`` is a host
        deadline that must be reached exactly, so it is bounded by
        ``_MAX_DEADLINE_CYCLES`` instead: DRAMsim3 ticks at ~440 ns per
        cycle, so a runaway deadline would hang the process for hours.
        """
        bound = self._check_non_negative("max_cycles", max_cycles)
        if isinstance(cond, Cycles):
            count = self._check_non_negative("cycles", cond.count)
            if count > bound:
                raise ValueError(f"cycles ({count}) exceeds max_cycles ({bound})")
            return int(self._engine.advance_by(count, cond.stop_on_tag))
        if isinstance(cond, Until):
            target = self._check_non_negative("cycle", cond.cycle)
            delta = target - int(self.current_cycle)
            if delta > _MAX_DEADLINE_CYCLES:
                raise ValueError(
                    f"until({target}) would advance {delta} cycles, over the "
                    f"{_MAX_DEADLINE_CYCLES} cap; DRAMsim3 ticks at ~440 ns "
                    f"per cycle, so this would not finish.  Use a nearer "
                    f"deadline, or advance(cycles(n)) in chunks."
                )
            if cond.stop_on_completion:
                return int(self._engine.advance_to(target, True))
            # No early stop: jump straight to the deadline (idle refresh
            # included, so do not break on in_flight == 0).
            return int(self._engine.tick(max(0, delta)))
        if isinstance(cond, UntilIdle):
            return int(self._engine.drain(bound))
        if isinstance(cond, UntilCompletion):
            return int(self._engine.advance_until_completion(bound))
        if isinstance(cond, UntilCredit):
            below = self._check_non_negative("cap", cond.below)
            return int(self._engine.advance_until_in_flight_below(below, bound))
        if isinstance(cond, UntilAccept):
            return int(self._engine.advance_until_accept(cond.addr, cond.is_write, bound))
        raise TypeError(f"unsupported stop condition: {cond!r}")

    # -- occupancy ----------------------------------------------------------
    # busy:            in_flight > 0 (not "DRAM idle")
    # in_flight:       DRAMsim3 outstanding + frontend
    # num_outstanding_reads/writes: DRAMsim3 only (excludes frontend)
    # outstanding_cap: host credit window; 0 = unbounded
    # posted writes:   callback one cycle after accept; write buffer may remain

    @property
    def busy(self) -> bool:
        """True if a burst is still awaiting a completion callback.

        This is not "the DRAM controller is idle": DRAMsim3 posts write
        completions one cycle after accept, while the write buffer may
        still drain.  Use :meth:`will_accept` if you need queue occupancy.
        """
        return self._engine.in_flight > 0

    @property
    def in_flight(self) -> int:
        """DRAMsim3 outstanding plus frontend queue depth."""
        return int(self._engine.in_flight)

    @property
    def num_outstanding_reads(self) -> int:
        """DRAMsim3 reads in flight (excludes frontend).  See debug_state."""
        return self._engine.num_outstanding_reads

    @property
    def num_outstanding_writes(self) -> int:
        """DRAMsim3 writes in flight (excludes frontend).  See debug_state."""
        return self._engine.num_outstanding_writes

    @property
    def frontend_size(self) -> int:
        return self._engine.frontend_size

    @property
    def outstanding_cap(self) -> int:
        """Finite in-flight window in bursts; 0 means unbounded."""
        return int(self._engine.outstanding_cap)

    @outstanding_cap.setter
    def outstanding_cap(self, cap: int | Window | str | None) -> None:
        hardware = self._hardware_outstanding_cap(self.num_channels, self.queue_size)
        self._engine.outstanding_cap = _coerce_window(cap, hardware)

    @property
    def unmatched_callbacks(self) -> int:
        """Completion callbacks whose addr was not in the outstanding map."""
        return int(self._engine.unmatched_callbacks)

    @property
    def frontend_blocked_writes(self) -> int:
        """Parked writes waiting on an in-flight read to the same address."""
        return int(self._engine.frontend_blocked_writes)

    @property
    def debug_state(self) -> DebugState:
        """Snapshot for stall diagnosis (no ticking).

        One C++ call for all seven counters: the same data through the
        individual accessors costs six extra round trips and can observe a
        torn state on a busy engine.

        ``in_flight`` counts callback-tracked bursts plus the frontend.
        Posted writes may still sit in DRAMsim3's write buffer after
        ``in_flight`` drops; ``will_accept(addr, True)`` is False when
        that per-channel buffer is full.
        """
        cycle, inflight, frontend, rd, wr, unmatched, blocked = self._engine.snapshot()
        return DebugState(
            cycle=int(cycle),
            in_flight=int(inflight),
            frontend=int(frontend),
            outstanding_reads=int(rd),
            outstanding_writes=int(wr),
            unmatched_callbacks=int(unmatched),
            frontend_blocked_writes=int(blocked),
        )

    # -- clock / geometry ---------------------------------------------------

    @property
    def current_cycle(self) -> int:
        return self._engine.current_cycle

    @property
    def clock_period(self) -> float:
        """Clock period in nanoseconds."""
        return self._engine.clock_period

    # -- clock domains ------------------------------------------------------
    #
    # The host runs on its own clock; DRAMsim3 counts DRAM cycles.  Getting
    # the conversion backwards scales every reported time by (freq*tCK)^2,
    # so make it an API rather than a formula each caller re-derives.

    def cycles_to_ns(self, cycles: int) -> float:
        """DRAM cycles -> nanoseconds (``cycles * tCK``).

        Negative input is rejected: time is not signed here, and a negative
        result silently corrupts any deadline computed from it.
        """
        n = self._check_non_negative("cycles", cycles)
        return n * self.clock_period

    def ns_to_cycles(self, nanoseconds: float) -> int:
        """Nanoseconds -> whole DRAM cycles (floor).

        Negative input is rejected for the same reason: a negative cycle
        count turns into a huge unsigned value inside the engine.

        For a host clock at ``ghz``, multiply/divide by ``ghz`` yourself and
        keep the fractional remainder in your own accumulator: rounding to
        whole core cycles on every call accumulates drift.
        """
        tck = self.clock_period
        if tck <= 0:
            raise ValueError("clock_period must be positive")
        ns = float(nanoseconds)
        if ns < 0 or ns != ns:  # negative or NaN
            raise ValueError(f"nanoseconds must be >= 0, got {nanoseconds!r}")
        return int(ns / tck)

    @property
    def queue_size(self) -> int:
        """Per-channel DRAMsim3 transaction queue depth (``trans_queue_size``).

        Not a global outstanding cap: each channel has separate read and
        write queues of this depth.
        """
        return self._engine.queue_size

    @property
    def burst_size(self) -> int:
        """Burst size in bytes (DRAMsim3 ``request_size_bytes``)."""
        return self._engine.burst_size

    @property
    def burst_cycle(self) -> int:
        """Clocks the data burst occupies the command bus (protocol-dependent)."""
        return int(self._engine.burst_cycle)

    @property
    def peak_bandwidth(self) -> float:
        """Ideal saturated bus bandwidth in GB/s (bytes/ns).

        ``channels * burst_size / (burst_cycle * tCK)``.  ``stats().bandwidth``
        is lower due to refresh, bank conflicts, and command timing.
        Infinite if ``burst_cycle`` is 0 (perfect-BW configs).
        """
        bc = self.burst_cycle
        if bc <= 0:
            return float("inf")
        return self.num_channels * self.burst_size / (bc * self.clock_period)

    @property
    def num_channels(self) -> int:
        return int(self._engine.num_channels)

    @property
    def memory_size(self) -> int:
        """Mapped address space in bytes (``channels * channel_size``)."""
        return int(self._engine.memory_size)

    def channel_of(self, addr: int) -> int:
        """DRAMsim3 channel index for *addr* (the same map the controller uses)."""
        return int(self._engine.channel_of(int(addr)))

    def will_accept(self, addr: int, is_write: bool | RequestType) -> bool:
        """Whether DRAMsim3 would accept this address and direction right now."""
        return bool(self._engine.will_accept(int(addr), bool(is_write)))

    # -- DRAMsim3 stats -----------------------------------------------------

    @property
    def stats_json_path(self) -> Path:
        """Where DRAMsim3 writes its JSON snapshot (under ``working_dir``)."""
        return self._working_dir / "dramsim3.json"

    def stats(self, *, refresh: bool = True) -> Stats:
        """Aggregate statistics for the current epoch.

        This is the recommended entry point: it sums every channel (looking
        at one channel under-reports HBM/HMC bandwidth by the channel
        count), converts energy to pJ, and exposes the pin-rate peak so
        utilization is one division away.

        ``refresh`` follows :meth:`raw_stats`: one flush per epoch, with
        :meth:`reset_stats` starting the next one.
        """
        raw = self.raw_stats(refresh=refresh)
        per_channel: dict[int, dict[str, Any]] = {}
        bandwidth = 0.0
        energy_raw = 0.0
        for key, value in raw.items():
            if not isinstance(value, dict):
                continue
            try:
                ch = int(key)
            except (TypeError, ValueError):
                continue
            per_channel[ch] = value
            # DRAMsim3 writes null for a calculated stat when the epoch had
            # no traffic (division by zero cycles); treat it as 0.
            bw = value.get("average_bandwidth")
            bandwidth += float(bw) if bw is not None else 0.0
            energy = value.get("total_energy")
            energy_raw += float(energy) if energy is not None else 0.0
        return Stats(
            bandwidth=bandwidth,
            peak_bandwidth=self.peak_bandwidth,
            energy_pj=energy_raw * self.clock_period,
            per_channel=per_channel,
            raw=raw,
        )

    def raw_stats(self, *, refresh: bool = True) -> dict[str, Any]:
        """DRAMsim3's raw JSON statistics, keyed by channel.

        Prefer :meth:`stats`, which aggregates across channels: reading
        ``["0"]`` here under-reports multi-channel bandwidth by the channel
        count.  Use this only for fields ``Stats`` does not surface.

        ``refresh=True`` (default) flushes DRAMsim3 and re-reads the JSON
        *once*; later calls return the cached snapshot unless
        :meth:`reset_stats` starts a new epoch.  This is deliberate:
        DRAMsim3 adds the live epoch into its counters on every flush, so
        flushing repeatedly multiplies ``num_reads_done`` /
        ``total_energy`` by the number of calls (observed 256 -> 512 ->
        768 -> 1024).

        ``refresh=False`` never touches DRAMsim3; it returns the last
        snapshot, flushing once if nothing has been read yet.
        """
        import json

        if self._stats_cache is not None:
            return self._stats_cache
        self._engine.print_stats()
        path = self.stats_json_path
        if not path.exists():
            raise FileNotFoundError(
                f"DRAMsim3 stats file not found at {path}. "
                f"Is working_dir ({self._working_dir}) writable?"
            )
        self._stats_cache = json.loads(path.read_text())
        return self._stats_cache

    def reset_stats(self) -> None:
        """Reset all accumulated statistics."""
        self._engine.reset_stats()
        self._stats_cache = None

    def _stall_detail(self) -> str:
        st = self.debug_state
        return (
            f"cycle={st.cycle} in_flight={st.in_flight} "
            f"frontend={st.frontend} rd={st.outstanding_reads} "
            f"wr={st.outstanding_writes} unmatched={st.unmatched_callbacks} "
            f"blocked_wr={st.frontend_blocked_writes}"
        )

    def _timeout(self, op: str, max_cycles: int, detail: str) -> NoReturn:
        raise RuntimeError(f"{op}: {detail} after {max_cycles} cycles ({self._stall_detail()})")
