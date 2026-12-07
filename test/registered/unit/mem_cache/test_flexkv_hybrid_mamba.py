import importlib.util
import json
import sys
from array import array
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    InitLoadBackParams,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.flexkv_test_utils import RequestState as SimpleNamespace

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _tracking_key(rid, attempt=0):
    return json.dumps([rid, attempt], separators=(",", ":"))


def _load_module():
    module_name = "_flexkv_hybrid_mamba_under_test"
    connector_name = "flexkv.integration.sglang.connector"
    connector_stub = ModuleType(connector_name)
    connector_stub.FlexKVConnector = object
    connector_stub.FlexKVHostReleaseShim = object
    module_path = (
        Path(__file__).resolve().parents[4]
        / "python/sglang/srt/mem_cache/storage/flexkv/flexkv_hybrid_radix_cache.py"
    )
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        with patch.dict(sys.modules, {connector_name: connector_stub}):
            spec.loader.exec_module(module)
    finally:
        sys.modules.pop(module_name, None)
    return module


_module = _load_module()
FlexKVHybridRadixCache = _module.FlexKVHybridRadixCache

PAGE = 4
# Logical state slot -> physical row, so the tests see which one is sent.
_PHYSICAL_OFFSET = 100


class _Ids:
    def ids(self, slots):
        return slots + _PHYSICAL_OFFSET


class _Storage:
    def __init__(self):
        self.next_slot = 7
        self.freed = []

    def free_state_slots(self, sub_pool, slots):
        self.freed.append(int(slots.reshape(-1)[0]))


class _Mamba:
    mamba_checkpoint_grid = PAGE

    def __init__(self, storage):
        self.storage = storage
        self.adopted = []

    def _state(self):
        return self.storage, "mamba"

    def _alloc_request_state_slot(self, req):
        slot = torch.tensor([self.storage.next_slot], dtype=torch.int64)
        req.kv.mamba_pool_idx = slot[0]
        return slot

    def _adopt_loaded_state(self, req):
        self.adopted.append(req.rid)
        req.kv.mamba_cow_src_index = None


def _cache(retrieved=8, device_length=4, hit=8, full_kv_hit=4):
    node = object()
    inner = MagicMock()
    inner.is_root.return_value = False
    inner.match_prefix.return_value = MatchResult(
        device_prefix_len=device_length,
        last_device_node=node,
        last_host_node=node,
        best_match_node=node,
        full_kv_hit_length=full_kv_hit,
        # The inner match only knows the device prefix.
        mamba_branching_seqlen=None,
    )
    allocator = MagicMock()
    allocator.page_size = PAGE
    allocator.state_ids.return_value = _Ids()
    connector = MagicMock()
    connector.enable_layerwise = False
    connector.lookup_kv.return_value = (7, hit)
    connector.retrieve_kv.return_value = retrieved
    connector.sync_load_ready = None

    cache = FlexKVHybridRadixCache.__new__(FlexKVHybridRadixCache)
    cache._inner_cache = inner
    cache.token_to_kv_pool_allocator = allocator
    cache.flexkv_connector = connector
    cache.disable = False
    cache.page_size = PAGE
    cache.device = torch.device("cpu")
    cache._load_markers = {}
    cache._restore_leases = {}
    cache._aborted_restore_leases = {}
    cache._restore_generation = 0
    cache._alloc_restore_slots = MagicMock(
        return_value=torch.arange(20, 20 + hit, dtype=torch.int64)
    )
    cache.supports_swa = MagicMock(return_value=False)
    cache._mamba = _Mamba(_Storage())
    return cache, node


def _req(holds_slot=True):
    return SimpleNamespace(
        rid="request",
        cache_request_handle=CacheRequestHandle("request", 0),
        last_node=None,
        swa_branching_seqlen=None,
        mamba_branching_seqlen=None,
        kv=SimpleNamespace(
            cache_protected_len=0,
            swa_evicted_seqlen=0,
            mamba_pool_idx=(torch.tensor(3) if holds_slot else None),
            mamba_cow_src_index=torch.tensor(5),
            holds_mamba=holds_slot,
        ),
        pending_restore_generation=None,
        pending_restore_slots=None,
    )


class _HoldsMamba:
    """``Req.kv.holds_mamba`` follows ``mamba_pool_idx`` as on the real row."""

    def __init__(self, kv):
        self.__dict__["_kv"] = kv

    def __getattr__(self, name):
        if name == "holds_mamba":
            return self._kv.mamba_pool_idx is not None
        return getattr(self._kv, name)

    def __setattr__(self, name, value):
        setattr(self._kv, name, value)


def _match(cache, req, length=16):
    key = RadixKey(array("q", range(length)), extra_key=None)
    req.last_node = cache._inner_cache.match_prefix.return_value.last_device_node
    return cache.match_prefix(MatchPrefixParams(key=key, req=req))


def _load(cache, req, result):
    with patch("torch.cuda.synchronize"):
        return _init_load_back(cache, req, result)


def _init_load_back(cache, req, result):
    return cache.init_load_back(
        InitLoadBackParams(
            best_match_node=result.best_match_node,
            host_hit_length=result.host_hit_length,
            req=req,
        )
    )


def test_branch_point_is_placed_past_the_flexkv_hit():
    # Device prefix 4, FlexKV hit 8, the device tree's FULL KV reaches 16:
    # the branch must be past 12, where the restored state ends.
    cache, _ = _cache(full_kv_hit=16)
    req = _req()
    result = _match(cache, req, length=20)
    assert result.host_hit_length == 8
    assert result.mamba_branching_seqlen == 16

    cache, _ = _cache(full_kv_hit=12)
    result = _match(cache, _req(), length=20)
    assert result.mamba_branching_seqlen is None


def test_restore_writes_the_state_into_the_request_slot_and_adopts_it():
    cache, _ = _cache()
    req = _req(holds_slot=True)
    result = _match(cache, req)
    loaded, _ = _load(cache, req, result)

    assert loaded == 8
    kwargs = cache.flexkv_connector.retrieve_kv.call_args.kwargs
    assert kwargs["state_slot"] == 3 + _PHYSICAL_OFFSET
    assert cache._mamba.adopted == ["request"]
    # The loaded state supersedes the copy of the device-prefix state.
    assert req.kv.mamba_cow_src_index is None
    assert cache._mamba.storage.freed == []


def test_restore_takes_a_slot_for_a_request_without_one():
    cache, _ = _cache()
    req = _req(holds_slot=False)
    req.kv = _HoldsMamba(req.kv)
    loaded, _ = _load(cache, req, _match(cache, req))

    assert loaded == 8
    assert cache.flexkv_connector.retrieve_kv.call_args.kwargs["state_slot"] == (
        7 + _PHYSICAL_OFFSET
    )
    assert int(req.kv.mamba_pool_idx) == 7


@pytest.mark.parametrize("holds_slot", [True, False])
def test_failed_restore_keeps_the_device_prefix_state(holds_slot):
    cache, _ = _cache(retrieved=0, full_kv_hit=16)
    req = _req(holds_slot=holds_slot)
    req.kv = _HoldsMamba(req.kv)
    result = _match(cache, req, length=20)
    # The scheduler copies the match result onto the request.
    req.mamba_branching_seqlen = result.mamba_branching_seqlen
    loaded, _ = _load(cache, req, result)

    assert loaded == 0
    assert cache._mamba.adopted == []
    # The pending copy-on-write still rebuilds the device-prefix state.
    assert req.kv.mamba_cow_src_index is not None
    # A slot taken for the load is returned; the request's own one is kept.
    assert cache._mamba.storage.freed == ([] if holds_slot else [7])
    assert (req.kv.mamba_pool_idx is None) == (not holds_slot)
    # The branch point reverts to the inner match's.
    assert req.mamba_branching_seqlen is None


def test_allocation_vote_failure_returns_the_state_slot():
    cache, _ = _cache()
    cache.flexkv_connector.sync_load_ready = MagicMock(return_value=False)
    req = _req(holds_slot=False)
    req.kv = _HoldsMamba(req.kv)
    loaded, _ = _load(cache, req, _match(cache, req))

    assert loaded == 0
    cache.flexkv_connector.retrieve_kv.assert_not_called()
    assert cache._mamba.storage.freed == [7]
    assert req.kv.mamba_pool_idx is None


def _store_cache(state_value):
    node = object()
    inner = MagicMock()
    inner.is_root.return_value = False
    inner.match_prefix.return_value = MatchResult(
        device_prefix_len=8, last_device_node=node, last_host_node=node,
        best_match_node=node,
    )
    inner.path_device_indices.return_value = torch.arange(8, dtype=torch.int64)
    inner.tree_core.get_component_device_value.return_value = state_value
    cache, _ = _cache()
    cache._inner_cache = inner
    cache._node_lock = MagicMock()
    cache._store_generation = 0
    cache.flexkv_connector.supports_cache_namespace = True
    return cache, node


def test_store_sends_the_physical_slot_of_the_matched_node_state():
    cache, node = _store_cache(torch.tensor([9]))
    req = SimpleNamespace(
        rid="r", cache_request_handle=CacheRequestHandle("r", 0),
        extra_key=None, cache_salt=None,
    )
    prepared = cache._prepare_prefix_store(req, list(range(10)))
    assert prepared is not None
    stored_node, _, pending = prepared
    assert stored_node is node
    # Truncated to the node holding the state, and its physical slot.
    assert pending.token_ids == list(range(8))
    assert pending.state_slot == 9 + _PHYSICAL_OFFSET


def test_store_is_skipped_when_the_node_has_no_state():
    cache, _ = _store_cache(None)
    req = SimpleNamespace(
        rid="r", cache_request_handle=CacheRequestHandle("r", 0),
        extra_key=None, cache_salt=None,
    )
    assert cache._prepare_prefix_store(req, list(range(10))) is None
    cache._inner_cache.inc_lock_ref.assert_not_called()


@pytest.mark.parametrize(
    "branch,expected",
    [(None, [12]), (8, [8, 12]), (12, [12]), (0, [12])],
)
def test_finished_request_also_stores_its_branch_checkpoint(branch, expected):
    cache, _ = _cache()
    cache._fence_request_decode_stores = MagicMock()
    cache._validate_restore_lease = MagicMock()
    cache._apply_restore_swa_boundary = MagicMock()
    cache._commit_restore = MagicMock()
    cache._release_load_marker = MagicMock()
    stored = []
    cache._store_prefix = lambda req, ids: stored.append(len(ids))
    req = SimpleNamespace(
        rid="r",
        cache_request_handle=CacheRequestHandle("r", 0),
        kv=SimpleNamespace(cache_protected_len=0),
        full_untruncated_fill_ids=list(range(12)),
        mamba_branching_seqlen=branch,
        finished=lambda: True,
    )
    cache.checkpoint(req, up_to=12)
    assert stored == expected


def test_state_groups_follow_the_tensors_the_layers_slice():
    temporal = torch.zeros(2, 5, 3)
    conv0 = torch.zeros(2, 5, 4)
    pool = MagicMock()
    pool._iter_transfer_state_entries.return_value = [
        ("conv", conv0[0], 1, 0),
        ("conv", conv0[1], 1, 2),
        ("temporal", temporal[0], 0, 0),
        ("temporal", temporal[1], 0, 2),
    ]
    groups = _module._mamba_state_groups(pool)
    assert [g["layer_ids"] for g in groups] == [[0, 2], [0, 2]]
    assert groups[0]["buffers"][1].data_ptr() == conv0[1].data_ptr()
    assert groups[1]["buffers"][0].data_ptr() == temporal[0].data_ptr()


@pytest.mark.parametrize("mode", ["no_extra_buffer", "int8", "replayssm", "host_only"])
def test_unsupported_state_modes_are_rejected(mode):
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    mamba = MagicMock()
    mamba.quantizes_checkpoints = mode == "int8"
    mamba._mamba_host_only_checkpoint.return_value = mode == "host_only"
    inner = SimpleNamespace(
        components={ComponentType.MAMBA: mamba},
        enable_mamba_extra_buffer=mode != "no_extra_buffer",
    )
    kvcache = SimpleNamespace(
        mamba_pool=SimpleNamespace(
            replayssm_write_pos=torch.zeros(1) if mode == "replayssm" else None
        ),
        full_kv_pool=object(),
    )
    with pytest.raises(NotImplementedError):
        FlexKVHybridRadixCache._init_mamba_state(inner, kvcache)


def test_extra_buffer_full_precision_state_is_accepted():
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    mamba = MagicMock()
    mamba.quantizes_checkpoints = False
    mamba._mamba_host_only_checkpoint.return_value = False
    inner = SimpleNamespace(
        components={ComponentType.MAMBA: mamba}, enable_mamba_extra_buffer=True
    )
    kvcache = SimpleNamespace(
        mamba_pool=SimpleNamespace(replayssm_write_pos=None), full_kv_pool=object()
    )
    assert FlexKVHybridRadixCache._init_mamba_state(inner, kvcache) is mamba
