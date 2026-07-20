"""Fixed-shape cross-process agreement on per-NP receiver terminal state.

Decode-side only. The scatter into the KV pool is a cross-host jit, so
every NP must drain the same set of receivers in the same loop iteration.
Each NP's receiver reaches SUCCESS/FAILED independently (it pulls from a
different P host), so we allgather (bootstrap_room, state) with a fixed
buffer shape — safe even when the in-flight set differs across NPs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from sgl_jax.srt.disaggregation.base.kv_manager import KVPoll

_SYNC_MAX_INFLIGHT = 256

# Mask bootstrap_room ids to a positive 31-bit int so they survive an int32
# buffer. ``multihost_utils.process_allgather`` on TPU silently downcasts the
# int64 buffer to int32 when JAX_ENABLE_X64 is unset, truncating 63-bit
# ``bootstrap_room`` ids and desyncing the per-NP terminal-room sets. Masking
# to 31 bits on both the buffer side (here) and the compare side (the decode
# drain loop) makes agreement deterministic regardless of x64. The room space
# is only used for the <=256 in-flight window, so a 31-bit collision is
# negligible and strictly better than the previous silent full downcast.
def _room_to_i32(room: int) -> int:
    """Return ``room`` masked to a positive int32 (low 31 bits)."""

    return int(room & 0x7FFFFFFF)


def synced_terminal_rooms(
    entries: Iterable,
    poll_fn: Callable[[object], KVPoll],
    room_fn: Callable[[object], int | None],
) -> tuple[set[int], set[int]]:
    """Return ``(success_rooms, failed_rooms)`` agreed across all processes.

    The returned room ids are **masked** via :func:`_room_to_i32`; callers must
    mask ``bootstrap_room`` the same way before membership-testing against the
    returned sets.

    ``poll_fn`` is wrapped in a try/except so a per-NP receiver exception
    becomes FAILED instead of skipping the allgather (which would desync
    the SPMD program counter).
    """

    from jax.experimental import multihost_utils

    # int32 buffer: process_allgather downcasts int64->int32 on TPU without
    # JAX_ENABLE_X64, so store already-masked int32 room ids to avoid a silent,
    # nondeterministic truncation across NPs.
    local = np.full((_SYNC_MAX_INFLIGHT, 2), -1, dtype=np.int32)
    for i, e in enumerate(entries):
        if i >= _SYNC_MAX_INFLIGHT:
            break
        room = room_fn(e)
        if room is None:
            continue
        try:
            st = poll_fn(e)
        except Exception:
            st = KVPoll.FAILED
        local[i, 0] = _room_to_i32(room)
        local[i, 1] = 1 if st == KVPoll.SUCCESS else (-2 if st == KVPoll.FAILED else 0)
    gathered = multihost_utils.process_allgather(local)
    nproc = int(gathered.shape[0])
    per_room: dict[int, list[int]] = {}
    for p in range(nproc):
        for i in range(_SYNC_MAX_INFLIGHT):
            room = int(gathered[p, i, 0])
            if room < 0:
                continue
            per_room.setdefault(room, []).append(int(gathered[p, i, 1]))
    success: set[int] = set()
    failed: set[int] = set()
    for room, sts in per_room.items():
        if -2 in sts:
            failed.add(room)
        elif len(sts) >= nproc and all(s == 1 for s in sts):
            success.add(room)
    return success, failed
