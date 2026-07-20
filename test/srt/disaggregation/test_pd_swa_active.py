"""Tests for SWA-awareness of the active jax_transfer PD KV path.

Reconciled design: a single stacked payload keeps all layers in global order
(decode routes each back to its sub-pool via ``layers_mapping``), but the prefill
gather must read SWA layers from the SWA sub-pool at ``full_to_swa_index_mapping``
-translated page ids — otherwise SWA layers are gathered from the wrong slots.

CPU-only: the P-side gather (`.at[idx].get`) and index logic run on CPU. The
D-side write is a TPU-only Pallas kernel and is NOT exercised here.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from sgl_jax.srt.disaggregation.prefill import (
    SchedulerDisaggregationPrefillMixin,
    _swa_page_ids,
)

_PAGE_SIZE = 8
_HEAD_NUM_KV = 4
_PACKING = 2
_HEAD_DIM = 16
_FULL_PAGES = 32
_SWA_PAGES = 16


def _make_mesh():
    devices = jax.devices("cpu")[:1]
    return Mesh(
        np.array(devices).reshape(1, 1),
        axis_names=("data", "tensor"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )


class _FakePool:
    """Minimal MHA-style (sub-)pool with real 5D buffers on a CPU mesh."""

    def __init__(self, mesh, num_layers, num_pages, seed):
        self.mesh = mesh
        self.layer_num = num_layers
        self.start_layer = 0
        self.page_size = _PAGE_SIZE
        self.dtype = jnp.float32
        self.kv_partition_axis = "tensor"
        self.attention_data_partition_axis = "data"
        self.kv_sharding = NamedSharding(mesh, P("data", None, "tensor", None, None))
        rng = np.random.default_rng(seed)
        shape = (num_pages, _PAGE_SIZE, _HEAD_NUM_KV * 2 // _PACKING, _PACKING, _HEAD_DIM)
        self.kv_buffer = [
            jax.device_put(jnp.asarray(rng.standard_normal(shape), jnp.float32), self.kv_sharding)
            for _ in range(num_layers)
        ]

    def get_kv_buffer(self, layer_id):
        return self.kv_buffer[layer_id]


class _FakeSWAPool:
    """SWAKVPool-like: full + swa sub-pools + a global-layer routing map.

    Layer order (global): full, swa, full, swa, swa.
    """

    def __init__(self, mesh, mapping_shift=0):
        self.mesh = mesh
        self.page_size = _PAGE_SIZE
        self.full_kv_pool = _FakePool(mesh, num_layers=2, num_pages=_FULL_PAGES, seed=1)
        self.swa_kv_pool = _FakePool(mesh, num_layers=3, num_pages=_SWA_PAGES, seed=2)
        self.kv_sharding = self.full_kv_pool.kv_sharding
        self.start_layer = 0
        self.layer_num = 5
        # global_layer_id -> (local_pool_index, is_swa)
        self.layers_mapping = {
            0: (0, False),
            1: (0, True),
            2: (1, False),
            3: (1, True),
            4: (2, True),
        }

    def get_kv_buffer(self, layer_id):
        pool_idx, is_swa = self.layers_mapping[layer_id]
        pool = self.swa_kv_pool if is_swa else self.full_kv_pool
        return pool.kv_buffer[pool_idx]


class _FakeAllocator:
    def __init__(self, pool, mapping=None):
        self._pool = pool
        self.full_to_swa_index_mapping = mapping

    def get_kvcache(self):
        return self._pool


def _identity_mapping():
    return np.arange(_FULL_PAGES * _PAGE_SIZE + _PAGE_SIZE, dtype=np.int32)


def _shifted_mapping(shift_pages=2):
    m = np.zeros(_FULL_PAGES * _PAGE_SIZE + _PAGE_SIZE, dtype=np.int32)
    for full_tok in range(0, _FULL_PAGES * _PAGE_SIZE, _PAGE_SIZE):
        m[full_tok] = full_tok + shift_pages * _PAGE_SIZE
    return m


def _fake_self(allocator, req_to_token):
    return SimpleNamespace(
        token_to_kv_pool_allocator=allocator,
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
    )


def _req(seqlen, req_pool_idx=0, dp_rank=0):
    return SimpleNamespace(
        origin_input_ids=list(range(seqlen)),
        req_pool_idx=req_pool_idx,
        dp_rank=dp_rank,
    )


def _req_to_token_for(seqlen, page_size=_PAGE_SIZE):
    num_pages = (seqlen + page_size - 1) // page_size
    row = np.zeros((1, 4096), dtype=np.int32)
    for p in range(num_pages):
        row[0, p * page_size] = p * page_size  # identity full token slots
    return row


# --------------------------------------------------------------------------
# _swa_page_ids helper
# --------------------------------------------------------------------------
def test_swa_page_ids_identity():
    pages = np.array([0, 1, 2, 3], dtype=np.int32)
    np.testing.assert_array_equal(_swa_page_ids(pages, _identity_mapping(), _PAGE_SIZE), pages)


def test_swa_page_ids_shifted():
    pages = np.array([0, 1, 5], dtype=np.int32)
    np.testing.assert_array_equal(_swa_page_ids(pages, _shifted_mapping(2), _PAGE_SIZE), pages + 2)


def test_swa_page_ids_dp_list_selects_rank():
    mappings = [_identity_mapping(), _shifted_mapping(3)]
    pages = np.array([0, 1, 4], dtype=np.int32)
    np.testing.assert_array_equal(_swa_page_ids(pages, mappings, _PAGE_SIZE, 0), pages)
    np.testing.assert_array_equal(_swa_page_ids(pages, mappings, _PAGE_SIZE, 1), pages + 3)


# --------------------------------------------------------------------------
# _extract_req_kv: non-SWA unchanged, SWA gathers each layer at correct ids
# --------------------------------------------------------------------------
def test_extract_non_swa_unchanged():
    mesh = _make_mesh()
    pool = _FakePool(mesh, num_layers=4, num_pages=_FULL_PAGES, seed=3)
    self_ = _fake_self(_FakeAllocator(pool), _req_to_token_for(32))
    out = SchedulerDisaggregationPrefillMixin._extract_req_kv(self_, _req(32))
    assert isinstance(out, list) and len(out) == 4
    page_ids = np.array([0, 1, 2, 3], dtype=np.int32)
    for i in range(4):
        np.testing.assert_array_equal(np.asarray(out[i]), np.asarray(pool.kv_buffer[i])[page_ids])


def test_extract_swa_gathers_each_layer_from_correct_pool_identity():
    mesh = _make_mesh()
    swa = _FakeSWAPool(mesh)
    self_ = _fake_self(_FakeAllocator(swa, mapping=_identity_mapping()), _req_to_token_for(32))
    out = SchedulerDisaggregationPrefillMixin._extract_req_kv(self_, _req(32))
    assert isinstance(out, list) and len(out) == 5  # global layer order
    full_pages = np.array([0, 1, 2, 3], dtype=np.int32)
    swa_pages = full_pages  # identity
    for gid in range(5):
        pool_idx, is_swa = swa.layers_mapping[gid]
        src = (swa.swa_kv_pool if is_swa else swa.full_kv_pool).kv_buffer[pool_idx]
        pages = swa_pages if is_swa else full_pages
        np.testing.assert_array_equal(np.asarray(out[gid]), np.asarray(src)[pages])


def test_extract_swa_translates_swa_layers_shifted():
    """The key correctness fix: SWA layers are read at translated page ids, not
    full page ids. With a +2 page shift, SWA layers must come from swa pages
    [2,3,4,5]; full layers stay at [0,1,2,3]."""
    mesh = _make_mesh()
    swa = _FakeSWAPool(mesh)
    self_ = _fake_self(_FakeAllocator(swa, mapping=_shifted_mapping(2)), _req_to_token_for(32))
    out = SchedulerDisaggregationPrefillMixin._extract_req_kv(self_, _req(32))
    full_pages = np.array([0, 1, 2, 3], dtype=np.int32)
    swa_pages = np.array([2, 3, 4, 5], dtype=np.int32)
    for gid in range(5):
        pool_idx, is_swa = swa.layers_mapping[gid]
        src = (swa.swa_kv_pool if is_swa else swa.full_kv_pool).kv_buffer[pool_idx]
        pages = swa_pages if is_swa else full_pages
        np.testing.assert_array_equal(np.asarray(out[gid]), np.asarray(src)[pages])
