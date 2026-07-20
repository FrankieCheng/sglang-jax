"""Tests for bootstrap_room int32 masking in the multi-host terminal-room sync.

Root cause guarded here: ``jax.experimental.multihost_utils.process_allgather``
on TPU silently downcasts an int64 buffer to int32 when ``JAX_ENABLE_X64`` is
unset, truncating 63-bit ``bootstrap_room`` ids and desyncing the per-NP
terminal-room sets. The fix masks rooms to a positive 31-bit int on both the
buffer side (``synced_terminal_rooms``) and the compare side (the decode drain).

These are pure-Python / numpy tests (no TPU): the int32 cast is simulated by
monkeypatching ``process_allgather``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from sgl_jax.srt.disaggregation.base.kv_manager import KVPoll
from sgl_jax.srt.disaggregation.common.multihost_sync import (
    _room_to_i32,
    synced_terminal_rooms,
)


def test_room_to_i32_masks_31_bits():
    for room in [0, 1, 12345, (1 << 31), (1 << 62) | 777, (1 << 63) - 1]:
        masked = _room_to_i32(room)
        assert masked == (room & 0x7FFFFFFF)
        assert 0 <= masked <= 0x7FFFFFFF  # fits a positive int32


def _patch_allgather(monkeypatch):
    """Simulate single-process allgather that downcasts to int32 (TPU behavior)."""
    from jax.experimental import multihost_utils

    def _fake_allgather(local):
        # One process; force the int32 downcast that TPU does without x64.
        return np.asarray(local, dtype=np.int32)[None]

    monkeypatch.setattr(multihost_utils, "process_allgather", _fake_allgather)


def test_synced_terminal_rooms_masks_and_survives_i32_cast(monkeypatch):
    _patch_allgather(monkeypatch)

    # 63-bit rooms whose low 31 bits are distinct; the raw int64 values would be
    # truncated by the int32 cast, but masking makes the result deterministic.
    room_ok = (1 << 62) | 12345
    room_fail = (1 << 61) | 6789
    entries = [
        SimpleNamespace(room=room_ok, state=KVPoll.SUCCESS),
        SimpleNamespace(room=room_fail, state=KVPoll.FAILED),
    ]
    success, failed = synced_terminal_rooms(
        entries,
        poll_fn=lambda e: e.state,
        room_fn=lambda e: e.room,
    )
    # Returned sets hold MASKED ids.
    assert _room_to_i32(room_ok) in success
    assert _room_to_i32(room_fail) in failed
    assert _room_to_i32(room_ok) not in failed


def test_drain_side_masking_matches(monkeypatch):
    """The decode drain masks bootstrap_room the same way, so a room whose high
    bits would otherwise be lost still compares equal to the synced set."""
    _patch_allgather(monkeypatch)

    room = (1 << 62) | 42
    entries = [SimpleNamespace(room=room, state=KVPoll.SUCCESS)]
    success, _ = synced_terminal_rooms(
        entries,
        poll_fn=lambda e: e.state,
        room_fn=lambda e: e.room,
    )
    # Mirror the decode-side compare (_drain_transfer_queue_synced).
    assert _room_to_i32(room) in success


def test_pending_room_not_terminal(monkeypatch):
    """A room still WAITING on any NP is neither success nor failed."""
    _patch_allgather(monkeypatch)

    room = 55
    entries = [SimpleNamespace(room=room, state=KVPoll.WAITING_FOR_INPUT)]
    success, failed = synced_terminal_rooms(
        entries,
        poll_fn=lambda e: e.state,
        room_fn=lambda e: e.room,
    )
    assert _room_to_i32(room) not in success
    assert _room_to_i32(room) not in failed
