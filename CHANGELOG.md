# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0] - 2026-11-21

The DES host surface is consolidated.  This release removes the parallel
trace runners and the per-call aliases in favour of one typed `advance`
plus explicit event collection, so a mis-specified step fails at the call
site.  See the *Removed* section below before upgrading.

### Added

- `examples/gnn_layer_memory.py`: the DES host pattern from
  gnnaccelsim / PipeGCN (cycle heap + tag-quota request completion +
  finite outstanding window), self-contained and runnable.
- `tests/test_gnnaccelsim_host.py`: that host contract as integration
  tests, so the downstream consumer cannot silently break.
- `docs/accelerator_integration.md`: how to drive `Memory` live from an
  accelerator simulator (time-advance choice, `outstanding_cap`, batch
  issue, stats/energy pitfalls, measured per-call costs).
- `examples/hbm2_channels.py`: what actually limits HBM2 bandwidth
  (linear traffic already spans all 8 channels; stride/random/single-channel
  costs), plus why row-buffer reuse reports more than the pin bandwidth.
- `examples/hbm1_vs_hbm2.py`: HBM1 and HBM2 side by side.  Same channel
  map, half the tCK, so pin-bound patterns scale ~2x while
  row-activate-bound ones stay at the same absolute GB/s.
- `examples/burst_granularity.py`: per-burst access cost.  DRAM time is
  identical for 64 B and 4 KiB requests; throughput depends only on how
  many bursts are in flight, at the price of latency.
- `examples/prefetch.py`: prefetch lookahead against a compute-bound tile
  loop.  One tile of lookahead already recovers the row-activation stall;
  deeper lookahead plateaus at the compute floor.
- `examples/csr_arrays.py`: the three CSR/CSC arrays read the right way.
  `ptr` is the only reusable one (two reads per row, 10.6% of the bytes,
  10% of the time); `indices`/`data` are one-shot streams.
- `tests/test_csr_arrays.py`: those roles as tests.
- `examples/sparse_formats.py`: CSR / CSC / COO reads.  Padding short rows
  to a burst boundary is *slower* than leaving the arrays contiguous --
  adjacent short rows already share bursts.
- `tests/test_sparse_formats.py`: that result plus the CSR/CSC symmetry and
  the COO size/sequentiality trade-off.
- `examples/prefetch_depth.py`: prefetch depth sweep for a PipeGCN-shaped
  host.  Depth 1 -> 2 is the big win; past 8 rows the plateau is flat, so
  a KB-sized byte budget already saturates.
- `tests/test_prefetch.py`: the three prefetch semantics (in-flight
  coalescing, no cache after retirement, window contention) plus the
  lookahead/latency relation.
- `tests/test_burst_semantics.py`: what one transaction covers.  Address
  bits below ``burst_size`` are ignored by the decoder, the callback
  echoes the submitted address, repeats of one address coalesce into a
  single DRAM command, and sub-burst offsets do not (they cost a full
  transaction each).
- `tests/test_hbm2_patterns.py`: HBM2 access-pattern properties as tests.
- `Memory.system_bandwidth()` sums every channel's DRAMsim3
  `average_bandwidth` (GB/s).  `get_stats()["0"]` is one channel; HBM/HMC
  stacks need the sum.  `host_bandwidth(n, cycles)` is the same formula
  from the host clock (`n * burst_size / (cycles * tCK)`).
- `Memory.peak_bandwidth` / `burst_cycle`: ideal saturated bus rate
  `channels * burst_size / (burst_cycle * tCK)`.
- `Memory.pull_arrays()`: buffered completions as numpy columns
  `(addr, latency, tag, cycle, is_write)`, avoiding per-event objects.
- `Memory.closed`; `close()` is idempotent and later calls raise a clear
  `RuntimeError` instead of `AttributeError`.
- `Memory.submit_batch(addrs, writes, tags=None)`: issue an inhomogeneous
  batch in one C++ call (the interaction primitive for a co-simulating
  accelerator).  Returns how many were accepted; a short count is a
  resumable boundary at the credit window (frontend) or the first
  DRAMsim3 rejection.  64 independent requests: ~16x fewer Python
  round trips than `submit` per burst, identical cycle counts.
- `Memory.run_trace(..., frontend_queue=True, tags=)` parks the numpy
  stream in C++ (HOL bypass), matching `replay` with the frontend.

### Removed

- Constructor parameters `burst_size` and `check_bounds`.  `burst_size` was
  an assertion, not a setting -- read `mem.burst_size` and compare it
  yourself.  `check_bounds` traded a measured *0.9%* speedup for the risk of
  silent address aliasing, so the bounds check is now unconditional.
  Neither was used by gnnaccelsim or the examples.
- `Memory.replay()` and `Memory.run_trace()`.  A static trace is a batch
  that may need credit, so it uses the same primitives a live host uses:
  `submit_trace(addrs, writes)` then `advance(idle())` then
  `take_events()`.  Measured on 100k mixed transactions: 138 ktx/s for
  `submit_trace` vs 108 ktx/s for the old `replay` (which was a thinner
  wrapper over the same loop) — the removed API was slower *and* extra
  surface.

### Changed

- CI: the Python matrix is now 3.10–3.13.  `ubuntu-latest` is Ubuntu 26.04,
  which no longer ships 3.8/3.9, and both are EOL upstream.  The package
  still declares `requires-python >= 3.8`; re-add those versions on an older
  runner image if the floor needs coverage again.  The sdist smoke test now
  exercises the 0.6 API (`submit_trace` / `advance(idle())` / `stats()`) and
  asserts the packaged `__version__`.
- `outstanding_cap` accepts a `Window` enum (`Window.HARDWARE`,
  `Window.UNBOUNDED`) and validates its input.  `1.5` used to be truncated
  to 1 and `True` to 1, both silently; unknown strings raised a bare
  `invalid literal for int()`.  Strings (`"hw"`, `"unbounded"`) and ints
  still work.
- `Cycles.n` is now `Cycles.count` (the single letter was unreadable at
  the construction site).
- `submit_range` rejects a `bool` or `float` for `count`/`stride`.
  `submit_range(addr, False, 64)` used to put `is_write` in the `count`
  slot and return 0, which looked like a successful no-op.
- Renamed for consistency: `get_stats()` is now `raw_stats()` (it is the
  only accessor with a `get_` prefix, and it is easy to confuse with the
  aggregated `stats()`); `take_event_arrays()` is now
  `take_events_numpy()` (the singular/plural was mixed);
  `next_time()` is now `next_event_cycle()` (it pairs with
  `current_cycle` but does not predict future events, only reports the
  earliest buffered one).
- `run_trace(max_drain_cycles=...)` is now `run_trace(max_cycles=...)`,
  matching `replay` and `advance`.  The old keyword is still accepted and
  raises if both are given.
- Added DES-side primitives: `Memory.step(cond)` returns
  `(cycles, events)` in one call, and clock-domain helpers
  `cycles_to_ns` / `ns_to_cycles`.
- `docs/des_best_practice.md`, `examples/des_best_practice.py` and
  `tests/test_des_best_practice.py`: the recommended DES host loop with
  every claim backed by a measurement or an assertion -- why
  `outstanding_cap="hw"` (an unbounded window allows more concurrency than
  the hardware), when `wait()` is required (it returns the earliest
  timestamp; `take_events()` returns the whole backlog), how to wait on a
  rejected submit (credit vs accept), why `busy` is not "DRAM idle", and
  why core-cycle conversion must keep the fractional remainder (per-cycle
  truncation lost 19.6% over 1000 cycles).
- Added `Memory.advance(cond, *, max_cycles)` with typed stop conditions
  (`Cycles`, `Until`, `UntilIdle`, `UntilCompletion`, `UntilCredit`,
  `UntilAccept`) and named constructors (`mem.cycles(...)`,
  `mem.completion()`, ...).  This is the recommended way to move time:
  a typo is an attribute error and a wrong argument type is a mypy error,
  instead of a silent mis-run.  `tick` / `advance_by` /
  `advance_until_completion` / `advance_until_in_flight_below` /
  `advance_until_accept` remain as thin aliases and are verified
  cycle-identical to the new form.
- Added `Memory.take_events()`, an alias of `pull()` named to pair with
  `advance()`.
- Added `Memory.stats()` returning a `Stats` object: bandwidth summed over
  every channel, `peak_bandwidth`, `utilization`, `energy_pj` (already
  multiplied by tCK), `per_channel`, and `raw`.  This replaces the
  `get_stats()["0"]` + manual-sum idiom that under-reports multi-channel
  bandwidth by the channel count.
- Deprecated `host_bandwidth()` (identical to `stats().bandwidth`),
  `print_stats()` (use `stats()`, one flush per epoch), and
  `num_outstanding` (differs from `in_flight` by the frontend depth:
  32 vs 40 on a full DDR4 queue).  All three keep working with a
  `DeprecationWarning`.
- `system_bandwidth()` now delegates to `stats().bandwidth`; same value,
  one implementation.
- Event-loop `wait` / `advance_to(stop_on_completion=True)` deliver
  every completion at the **earliest timestamp** and hold later ones, so
  a DES host can react before time advances.  `advance_until` still
  returns the whole window after a deadline/tag-done jump.  `pull` /
  `drain` return the full buffer.
- `Memory.replay` materializes the iterable and runs the C++ trace
  driver instead of a per-burst Python loop.
- The C++ extension class is private (`_SimEngine`); `Memory` is the only
  user-facing API.  Bulk export no longer requires the engine:
  `pull_arrays()` returns numpy columns.
- `Memory.hardware_outstanding_cap` is now private (`_hardware_outstanding_cap`):
  it is the formula behind `outstanding_cap="hw"`, not something a host
  should call.
- Removed `Memory.stats_txt_path`; the JSON snapshot (`stats_json_path`)
  is the API.  DRAMsim3 still writes `dramsim3.txt` next to it.
- `tick` / `wait` docstrings now state their equivalence to `advance_by` /
  `advance_to`, and docs/accelerator_integration.md gained an API map
  (which methods are aliases, which only look similar).

### Performance

- `debug_state` now issues one C++ call (`SimEngine.snapshot`) instead of
  seven: 3.94 us -> 1.95 us per poll, and the counters are mutually
  consistent (they used to be read under seven separate mutex
  acquisitions, so a busy engine could report a torn state).  The engine
  side alone is 0.36 us; the remaining cost is building the
  `DebugState` tuple in Python.
- Frontend drain iterates only non-empty (channel, R/W) queues and keeps
  a dense bucket list.  A tick no longer scans all `2 * channels`
  queues, which dominated multi-channel parts: HMC frontend went from
  ~36 to ~121 ktx/s, HBM2 from ~140 to ~192 ktx/s (100k mixed, DDR4-class
  single-channel is unchanged).

### Fixed

- `advance(until(t))` with an unreachable deadline ticked for real: a
  mistyped `until(1 << 63)` would run for ~670k years (DRAMsim3 advances
  ~440 ns per cycle) and looked like a hang.  Deadlines further than
  10M cycles now raise `ValueError` immediately.
- `cycles_to_ns` / `ns_to_cycles` / `to_core_cycles` / `from_core_cycles`
  accepted negative input and returned negative values; a negative cycle
  count wraps to a huge unsigned value inside the engine.  All four now
  validate, and `ns_to_cycles` also rejects NaN.
- `stats()` crashed with `TypeError` on an idle epoch: DRAMsim3 writes
  `null` for calculated values when a channel had no traffic.  Treated
  as zero.
- Multi-channel bandwidth was easy to under-read by looking only at
  channel `"0"` in `get_stats()`.  Use `stats()`.
- `get_stats()` double-counted on repeated calls.  DRAMsim3 folds the
  live epoch into its counters on every flush without clearing it, so
  `num_reads_done` / `total_energy` grew 256 -> 512 -> 768 -> 1024.
  The cache is now authoritative: one flush per epoch, `reset_stats()`
  to start the next.
- `Memory.completions()` stopped immediately when the engine was idle,
  dropping events left buffered by `run_trace` or lockstep ticks.  It now
  drains the buffer first and only then advances.

## [0.5.1] - 2026-11-09

### Fixed

- `Memory.replay` no longer livelocks when `submit` fails for reasons other
  than DRAM-queue backpressure (`outstanding_cap` full, or a write that
  aliases an in-flight read with `frontend_queue=False`).
  `advance_until_accept` now waits until `try_admit` would succeed, not
  only `WillAcceptTransaction`.
- `try_admit` / no-frontend `submit` honor `outstanding_cap`, matching
  `park`.  `replay` only credit-waits when the cap is actually full, so a
  DRAM-queue or R→W reject cannot over-drain via
  `advance_until_in_flight_below`.
- `run_trace` uses the same `tryAdmitLocked` path, so it also waits for
  outstanding-cap credit instead of spinning when the window is full.
- `Memory.reset_stats` clears the `get_stats(refresh=False)` snapshot so
  the next read flushes the new stats epoch.

### Changed

- CMake `install()` ships `memory.py` and `tracker.py` alongside the
  extension (a standalone `cmake --install` previously omitted them).
- Drop leftover `[tool.cibuildwheel]` metadata; releases remain sdist-only.

## [0.5.0] - 2026-08-26

### Added

- Lockstep time primitives on `Memory`: `tick`, `advance_by`,
  `advance_until_completion`, `advance_until_in_flight_below`,
  `advance_until_accept`.  These return cycle counts and leave
  completions for `pull()`, so a DES host does not need `SimEngine`.
  `wait` / `advance_to` / `advance_until` / `drain` still return events.
- `Memory.unmatched_callbacks` and `Memory.frontend_blocked_writes`
  properties (already in `debug_state`).
- `DebugState` named tuple for `debug_state` (still dict-indexable).

### Changed

Breaking rename (no aliases).  Stay on `v0.4.4` if you need the old names.

- Issue verbs: C++ `tryAdmit` / `park` / `parkRange` (Python `try_admit` /
  `park` / `park_range`).  `Memory.submit` is unchanged.  `submit_range`
  returns how many bursts were parked (`0` if none).  `Memory.park_range`
  is removed.
- Time verbs: `advanceUntilCompletion` / `advanceUntilAccept` (Python
  `advance_until_completion` / `advance_until_accept`).  `tick`,
  `advance_to` / `until` / `by`, `drain`, and `wait` are unchanged.
- Zero-arg occupancy queries are properties: `in_flight`, `frontend_size`,
  `num_outstanding*`, `unmatched_callbacks`, `frontend_blocked_writes`,
  `outstanding_cap`.  `Memory.debug_state` is a property.
- Types: `PendingTransaction`, `Completion`; `frontend_queues_`.
- Include guard `PYDRAMSIM3_SIM_ENGINE_HPP`.
- `Memory` source is grouped by role (issue, event loop, lockstep,
  occupancy).  `debug_state` returns `DebugState`.
- Internal: host time primitives share one `advanceLocked` stop-predicate
  loop (`has_target` rather than a UINT64_MAX sentinel).  Public names
  and stop semantics are unchanged.

### Fixed

- Ruff ignores vendored `third_party/` and Markdown, so `ruff check .`
  / `ruff format --check .` match the development docs.

### Removed

- `Memory.stats`.  Use `get_stats` / `print_stats` / `reset_stats`.

## [0.4.4] - 2026-08-26

### Added

- Stall diagnostics: `Memory.debug_state()`, `unmatched_callbacks`,
  `frontend_blocked_writes`, `will_accept(addr, is_write)`.  `wait` /
  `drain` / unbounded `advance_until` errors include this snapshot.
- Physical map: `Memory.memory_size` (bytes) and `Memory.channel_of(addr)`,
  from the same `.ini` mapping DRAMsim3 uses.  Hosts should wrap or
  allocate inside this space; tracking keys are full host addresses.
- `get_stats(refresh=False)` returns the last JSON snapshot without
  asking DRAMsim3 to rewrite the file (avoids extra idle-energy
  accumulation).  Default `refresh=True` is unchanged.

### Changed

- Unbounded `advance_until(None)` / `advanceUntil(UINT64_MAX)` stops
  after `max_cycles` (default 10 million; `0` disables the cap).
  Finite lockstep deadlines still ignore this cap.
- Frontend write drain skips only a write whose address has an
  outstanding read; later writes on that channel may still enter
  DRAMsim3 (avoids HOL-stalling the whole write queue).
- `busy` / `in_flight` are documented as callback-tracked occupancy.
  Posted writes can remain in DRAMsim3 write buffers after `in_flight`
  drops.

### Fixed

- Unmatched DRAMsim3 callbacks are counted instead of dropped silently
  (ghost `in_flight` was a DES empty-heap hang).

## [0.4.3] - 2026-08-25

### Added

- Finite outstanding window: `Memory(outstanding_cap=...)` /
  `SimEngine.set_outstanding_cap`.  `0` (default) keeps unbounded
  parking.  `"hw"` is `channels * trans_queue_size + channels` (HBM1:
  264 bursts).  `enqueue` / `enqueue_range` / `park_range` refuse more
  traffic when the window is full; the host must tick until a
  completion frees a credit.  Per-channel HOL bypass of already-queued
  requests is unchanged.
- `Memory.park_range`, `Memory.in_flight`, `Memory.num_channels`.
- `SimEngine.advance_until_in_flight_below(cap)` ticks until the
  in-flight count drops below *cap* (credit wait for a DES host).

## [0.4.2] - 2026-08-25

### Changed

- Frontend drain is per-(channel, read/write) FIFO heads admitted in
  global enqueue order.  Same HOL bypass as 0.4.1 (a blocked channel
  does not stall a free one), but each `ClockTick` is O(channels) instead
  of scanning the whole parked queue.  Channel index is taken from the
  `.ini` via `dramsim3::Config` (identical to `BaseDRAMSystem::GetChannel`);
  the vendored DRAMsim3 sources are unchanged.
- `Memory.submit_range` / `SimEngine.enqueue_range` park a burst stream
  and drain once (same admission order as repeated `submit`/`enqueue`
  with no clock tick in between).
- `SimEngine.advance_by(n)` ticks up to *n* cycles from now (used by
  tight DES hosts).  `advance_until` / `advance_by` only release the
  GIL when the jump is at least 64 ticks, so 1-tick host gaps do not
  pay a GIL round-trip per DRAM cycle.

## [0.4.1] - 2026-08-25

### Added

- `Memory.set_tag_quota(tag, remaining)` and `Memory.advance_until(target, stop_on_tag_done=True)`:
  C++ ticks until a logical request (all bursts sharing a tag) completes,
  or until a host deadline.  DES hosts can issue chained traffic at the
  completion timestamp without a Python wakeup per burst.
  `target=None` means no deadline (stop on tag-done or idle).
  `SimEngine.set_tag_quota` / `advance_until` expose the same primitive.

## [0.4.0] - 2026-08-25

### Added

- Event-driven host API: `Memory` (`submit` / `wait` / `advance_to` /
  `pull` / `drain` / `replay` / `run_trace` / `get_stats`).  Default
  `frontend_queue=True` parks overflow in C++.
- `SimEngine.tick_until_completion`, `advance_to`, `enqueue`, `frontend_size`,
  `in_flight`, `take_completions` (callback order, mixed read/write), and
  `take_*_completions` (addr, latency, tag, complete_cycle).
- `resolve_config(name)` for bundled `.ini` lookup.
- `LatencyTracker.add(completions)` records latencies from `Completion` events.
- Default `working_dir` is a temporary directory (removed on `close()`).

### Changed

- Public host is DES-only.  `MemoryController` (`tick` / `run` / per-cycle
  callbacks) is removed; closed traces use `Memory.replay` / `Memory.run_trace`.
- Frontend queue drains with HOL bypass: a blocked head does not stall
  later requests that DRAMsim3 will accept (other channel or the other
  read/write queue).
- Backpressure follows DRAMsim3: per-channel, separate read and write
  queues of `trans_queue_size`.  There is no extra global outstanding cap.
- `Memory.drain` raises if still busy after `max_cycles`.
- `Memory.wait` raises if still busy after `max_cycles` with no completion.
- `run_trace` drain keys on in-flight (controller + frontend), matching
  `drain()`.

### Removed

- `MemoryController` cycle-driven host and sticky-retry-era flow control.
- Global outstanding cap of `queue_size`; admission follows DRAMsim3's
  per-channel read/write queues.
- 3-field `take_*_events` engine API; use `take_completions` /
  `take_*_completions`.

### Fixed

- `Memory.replay` with `frontend_queue=False` waits for controller capacity
  instead of dropping rejected submits, and raises instead of spinning if
  still backpressured after `max_cycles`.
- `run_trace` raises if a single submit stays blocked for 10 million cycles.

## [0.3.0] - 2026-08-19

The last cycle-driven `MemoryController` release.  Preserved on branch
`0.3.0` (tag `v0.3.0` is the version bump; the branch includes later
docs/CI commits on that line).

### Added

- `RequestType` enum, `completions()` generator, and `stats` property.

## [0.2.0] - 2026-08-19

### Changed

- sdist-only install path; LTO and static DRAMsim3 link.
- CI slimmed to Ubuntu, Python 3.8–3.13, sdist smoke.

## [0.1.0] - 2026-08-14

### Added

- `MemoryController`: gem5-aligned flow control (`submit`/`tick`/`run`/`drain`/`replay`)
  with backpressure, retry semantics, outstanding tracking, and per-transaction latency.
- `SimEngine`: C++ hot loop with batched ticking, backpressure waits
  (`tick_until_capacity`), bulk event export (list and numpy variants), and
  request `tag` support (gem5 `PacketPtr` analog).
- `run_trace`: zero-copy numpy trace driver; the whole submission/wait/drain
  loop runs in C++ with the GIL released.
- `LatencyTracker`/`LatencyStats` with cached percentile statistics.
- Bundled DRAMsim3 config discovery (`configs_dir`, `list_configs`) and
  `get_stats()` JSON parsing.

### Changed

- Completion events carry `(addr, latency, tag)`; callbacks are adapted by
  signature, so legacy two-argument callbacks keep working.
- All time-advancing methods return the number of cycles advanced;
  `drain` defaults are unified at 10 million cycles.

### Fixed

- Write-backpressure deadlock under sustained mixed traffic (DRAMsim3 write
  completion callbacks fire one cycle after submission; waits now key on
  DRAMsim3's own acceptance check).
- CMake >= 4 compatibility for the vendored DRAMsim3 submodule
  (`CMAKE_POLICY_VERSION_MINIMUM`).
- macOS rpath (`@loader_path`) and Windows import library
  (`WINDOWS_EXPORT_ALL_SYMBOLS`) so wheels load the bundled DRAMsim3 library.

### Infrastructure

- CI matrix (3 OS x Python 3.8-3.13) with packaging job, wheel asset checks,
  and a fresh-venv wheel smoke test.
- Ruff linting/formatting, pre-commit hooks, EditorConfig.
- PEP 639 LICENSE metadata; explicit sdist inclusion of the DRAMsim3 submodule.
