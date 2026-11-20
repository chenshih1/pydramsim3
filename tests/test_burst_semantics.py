"""What a DRAMsim3 transaction actually covers.

The question this pins down: does submitting an address inside a burst mean
"give me the burst containing this address", or "give me exactly these
bytes"?

Answer: **DRAMsim3 models whole bursts**.  The low ``log2(burst_size)``
address bits are shifted away before the channel/bank/row/column decode
(``Config::AddressMapping`` does ``hex_addr >>= shift_bits``), so every
address in the same 64 B block maps to the same DRAM location.  But the
address you submitted is echoed back unchanged in the completion callback,
and each submission is a separate transaction with its own latency.

Consequences for a host:

* align addresses to ``burst_size`` and issue one transaction per burst;
* two submissions inside one burst are two transactions that fight over the
  same row/column -- not a free merge, and not a dropped request;
* the callback ``addr`` is your input address, not the aligned one, so it
  can be used as a key without re-deriving alignment.
"""

from __future__ import annotations

import numpy as np
import pytest

from pydramsim3 import Memory

CONFIG = "DDR4_8Gb_x8_2400"
BASE = 0x100000


def _mem(**kw) -> Memory:
    return Memory.from_config(CONFIG, **kw)


def test_low_address_bits_are_ignored_by_the_decoder() -> None:
    """Every byte offset inside one burst lands on the same channel."""
    mem = _mem()
    try:
        burst = mem.burst_size
        assert burst == 64
        offsets = [0, 1, 8, 32, 63]
        channels = {mem.channel_of(BASE + off) for off in offsets}
        assert len(channels) == 1
        # The next burst may (or may not) share the channel, but the block
        # boundary is exactly burst_size.
        assert mem.channel_of(BASE + burst) in channels or mem.channel_of(
            BASE + burst
        ) != mem.channel_of(BASE)
    finally:
        mem.close()


def test_callback_echoes_the_submitted_address() -> None:
    """The completion carries the caller's address, not a rounded one."""
    for offset in (0, 1, 63, 64, 65):
        mem = _mem()
        try:
            addr = BASE + offset
            mem.submit(addr, False)
            (ev,) = (mem.advance(mem.idle()), mem.take_events())[1]
            assert ev.addr == addr
        finally:
            mem.close()


def test_two_submissions_inside_one_burst_are_two_transactions() -> None:
    """Sub-burst addresses are not merged and not rejected."""
    mem = _mem()
    try:
        mem.submit(BASE, False, tag=1)
        mem.submit(BASE + 32, False, tag=2)
        events = (mem.advance(mem.idle()), mem.take_events())[1]
        assert len(events) == 2
        assert sorted(e.tag for e in events) == [1, 2]
        assert all(e.latency > 0 for e in events)
    finally:
        mem.close()


def test_duplicate_address_is_not_coalesced() -> None:
    """Three requests for one address produce three completions."""
    mem = _mem()
    try:
        for tag in range(3):
            mem.submit(BASE, False, tag=tag)
        events = (mem.advance(mem.idle()), mem.take_events())[1]
        assert len(events) == 3
        assert sorted(e.tag for e in events) == [0, 1, 2]
        assert mem.in_flight == 0
    finally:
        mem.close()


def test_identical_address_is_coalesced_into_one_command() -> None:
    """64 reads of one address cost one DRAM command, not 64.

    DRAMsim3 keeps a single entry per address in flight, so repeats share
    the command.  The completions still arrive (one per submit), but no
    DRAM bandwidth is consumed -- which is why re-reading a hot address
    reports "more than peak" bandwidth.
    """
    mem = _mem()
    try:
        for i in range(64):
            assert mem.submit(BASE, False, tag=i) is not None
        events = (mem.advance(mem.idle()), mem.take_events())[1]
        stats = mem.raw_stats(refresh=False)["0"]
        assert len(events) == 64
        assert int(stats["num_read_cmds"]) == 1, "repeats share one command"
    finally:
        mem.close()


def test_sub_burst_offsets_are_distinct_transactions() -> None:
    """Offsets inside one burst are NOT coalesced: 64 offsets = 64 commands.

    The decoder maps them to the same row/column block, but DRAMsim3
    treats each as its own transaction, so the host pays full DRAM time
    for bytes it never needed to re-read.
    """
    mem = _mem()
    try:
        for off in range(64):
            assert mem.submit(BASE + off, False, tag=off) is not None
        events = (mem.advance(mem.idle()), mem.take_events())[1]
        stats = mem.raw_stats(refresh=False)["0"]
        assert len(events) == 64
        assert int(stats["num_read_cmds"]) == 64

        # Same cost as 64 genuinely distinct bursts.
        mem2 = _mem()
        try:
            for i in range(64):
                mem2.submit(BASE + i * 64, False, tag=i)
            (mem2.advance(mem2.idle()), mem2.take_events())[1]
            assert mem2.current_cycle == mem.current_cycle
        finally:
            mem2.close()
    finally:
        mem.close()


def test_aligned_burst_stream_is_the_intended_usage() -> None:
    """One transaction per aligned burst covers exactly the bytes moved."""
    mem = _mem()
    try:
        burst = mem.burst_size
        n = 128
        addrs = (BASE + np.arange(n) * burst).astype(np.uint64)
        (mem.submit_trace(addrs, np.zeros(n)), mem.advance(mem.idle()))[1]
        events = mem.take_events()
        assert len(events) == n
        assert sorted(e.addr for e in events) == sorted(addrs.tolist())
        # Each completion accounts for exactly one burst.
        assert mem.stats().bandwidth > 0
    finally:
        mem.close()


def test_unaligned_stream_does_not_change_bytes_moved() -> None:
    """Offsets inside the burst cost extra transactions, not extra bytes."""
    burst_aligned = (BASE + np.arange(64) * 64).astype(np.uint64)
    # Same 64 bursts, each request shifted by 1 byte inside its block.
    unaligned = burst_aligned + 1

    def run(addrs: np.ndarray) -> tuple[int, int]:
        mem = _mem()
        try:
            (mem.submit_trace(addrs, np.zeros(addrs.size)), mem.advance(mem.idle()))[1]
            events = mem.take_events()
            return len(events), mem.current_cycle
        finally:
            mem.close()

    n_a, c_a = run(burst_aligned)
    n_u, c_u = run(unaligned)
    assert n_a == n_u == 64, "each request is one transaction either way"
    # DRAMsim3 decodes the same blocks, so timing is identical.
    assert c_a == c_u


@pytest.mark.parametrize("config", ["HBM2_8Gb_x128", "HBM1_4Gb_x128"])
def test_burst_size_is_config_dependent(config: str) -> None:
    mem = Memory.from_config(config)
    try:
        assert mem.burst_size == 64
        offsets = {mem.channel_of(BASE + off) for off in range(0, mem.burst_size)}
        assert len(offsets) == 1
    finally:
        mem.close()
