"""FlexKV adapter for SGLang's component-based hybrid radix cache."""

from __future__ import annotations

import logging
import os
import threading
from array import array
from contextlib import nullcontext
import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Sequence

import torch
from flexkv.integration.sglang.connector import (
    FlexKVConnector,
    FlexKVHostReleaseShim,
)

from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator.hisparse import (
    DeepSeekV4HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    CacheRequestHandle,
    DecLockRefParams,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    InitLoadBackParams,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
    FlexKVCacheLifecycleMixin,
    _block_hash_kwargs,
    _namespace_kwargs,
    _namespace_parts,
    _request_key,
)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


@dataclass
class _LoadMarker:
    device_length: int
    # The inner match's branch point, restored if the load does not happen.
    mamba_branching_seqlen: Optional[int] = None


@dataclass
class _StoreRequest:
    store_key: str
    sglang_req_id: str
    token_ids: list[int]
    kv_indices: torch.Tensor
    namespace: Optional[list[str]] = None
    # False: Full KV only, no SWA/state snapshot (mid-decode stores).
    swa: bool = True
    # Request whose cached block-hash chain the store may reuse.
    hash_owner: Any = None
    # Physical GPU state slot of the Mamba checkpoint at the prefix end.
    state_slot: Optional[int] = None


def _mamba_state_groups(mamba_pool) -> list[dict[str, Any]]:
    """Group a MambaPool's per-layer state views by the tensor they slice.

    Each group lists, per layer, a ``[num_slots, ...]`` view whose row ``i``
    is slot ``i``'s state of that layer.
    """
    groups: dict[tuple[str, int], dict[str, Any]] = {}
    for field, view, _, layer_id in mamba_pool._iter_transfer_state_entries():
        key = (field, view.untyped_storage().data_ptr())
        group = groups.setdefault(
            key, {"name": f"{field}{len(groups)}", "buffers": [], "layer_ids": []}
        )
        group["buffers"].append(view)
        group["layer_ids"].append(int(layer_id))
    return list(groups.values())


class FlexKVHybridRadixCache(FlexKVCacheLifecycleMixin, BasePrefixCache):
    """Compose FlexKV I/O with an existing hybrid radix implementation.

    The inner cache remains the sole owner of radix/SWA bookkeeping. FlexKV
    only restores request-owned slots; the normal checkpoint path then
    inserts those slots with the same component semantics as fresh prefill.
    """

    # A mid-decode window would only serve a resume at exactly that point.
    _decode_store_full_only = True

    # FlexKV mounts one SWA slot per radix node, so a turn contributes a single
    # snapshot at its end. A later request whose prefix stops mid-turn finds no
    # SWA there, and a full-KV hit without one is dropped whole. Storing every N
    # pages of prefill puts snapshots on a grid instead; 0 keeps turn-end only.
    # Declared here so __getattr__ never forwards it to the inner cache.
    _swa_grid_tokens: int = 0
    # Mamba component of the inner cache when FlexKV also holds its states.
    _mamba: Any = None

    def __init__(
        self,
        *,
        params: CacheInitParams,
        inner_cache: BasePrefixCache,
        model_config: Optional[ModelConfig],
        server_args: ServerArgs,
        tp_rank: int,
        dp_rank: Optional[int],
        pp_rank: int,
        attn_cp_rank: int,
        tp_group: Any = None,
        pp_group: Any = None,
        attn_tp_group: Any = None,
        attn_cp_group: Any = None,
    ) -> None:
        self._inner_cache = inner_cache
        self.req_to_token_pool = inner_cache.req_to_token_pool
        self.token_to_kv_pool_allocator = inner_cache.token_to_kv_pool_allocator
        self.page_size = inner_cache.page_size
        self.disable = inner_cache.disable
        self.device = inner_cache.device
        # PD decode: the prompt KV arrives over the disaggregation transfer and
        # the decode scheduler has no path that restores a FlexKV host hit, so
        # matches report device hits only (a host hit promised to prefill
        # would never be filled). Stores still run -- the prompt at prebuilt,
        # the full sequence at finish -- so a later prefill on any node can
        # reuse this node's KV through FlexKV.
        self._pd_decode = (
            getattr(server_args, "disaggregation_mode", "null") == "decode"
        )
        # DeepSeek-V4: its compressed KV (c4/c128/indexer) moves per request and
        # is not in the tree, so a decode-side device match could make prefill
        # skip tokens whose compressed KV never arrives. Every decode-side
        # match is the empty prefix; the tree only anchors FlexKV stores.
        self._pd_decode_store_only = self._pd_decode and bool(
            getattr(model_config, "is_compressed_kv_arch", False)
        )

        kvcache = self.token_to_kv_pool_allocator.get_kvcache()
        if isinstance(
            self.token_to_kv_pool_allocator,
            DeepSeekV4HiSparseTokenToKVPoolAllocator,
        ):
            raise NotImplementedError(
                "FlexKV does not support the independent DSv4 HiSparse "
                "device-page mapping yet"
            )
        self._mamba = None
        state_kwargs = {}
        if inner_cache.supports_mamba():
            self._mamba = self._init_mamba_state(inner_cache, kvcache)
            state_kwargs = dict(
                state_groups=_mamba_state_groups(kvcache.mamba_pool),
                attention_layer_ids=[
                    layer_id
                    for layer_id, _ in sorted(
                        kvcache.full_attention_layer_id_mapping.items(),
                        key=lambda item: item[1],
                    )
                ],
            )
            # FlexKV holds the attention KV; the state goes to its state pool.
            kvcache = kvcache.full_kv_pool
        self.flexkv_connector = FlexKVConnector(
            sgl_model_config=model_config,
            server_args=server_args,
            page_size=self.page_size,
            kvcache=kvcache,
            **state_kwargs,
            tp_rank=tp_rank,
            dp_rank=dp_rank,
            pp_rank=pp_rank,
            attn_cp_rank=attn_cp_rank,
            pp_group=pp_group,
            attn_tp_group=attn_tp_group if attn_tp_group is not None else tp_group,
            attn_cp_group=attn_cp_group,
        )
        if self.flexkv_connector.enable_layerwise:
            self.flexkv_connector.register_layer_transfer_counter(kvcache)
        # Opt-in: prepare each admitted restore and launch the batch's restores
        # as one merged layerwise transfer (launch_pending_loads).
        self._batch_layerwise = (
            self.flexkv_connector.enable_layerwise
            and os.environ.get("FLEXKV_BATCH_LAYERWISE_RESTORE", "0") == "1"
            and callable(getattr(self.flexkv_connector, "flush_layerwise_loads", None))
        )

        # Same hook HiCache uses: scheduler.release_host_resources → destroy().
        self.token_to_kv_pool_host = FlexKVHostReleaseShim(self.flexkv_connector)

        self._load_markers: dict[str, _LoadMarker] = {}
        self._init_restore_state()
        self._init_decode_offload()
        self._inflight_store_nodes: dict[str, tuple[Any, DecLockRefParams]] = {}
        self._store_generation = 0
        self._profile_store_stages = os.getenv(
            "FLEXKV_PROFILE_STORE_STAGES", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        # SWA requires GPU-side FULL-to-SWA translation in the connector.
        # Deferred leader-only CPU mappings are supported only by the ordinary
        # adapter; keep this path synchronous until SWA has a sideband protocol.
        self._node_lock = threading.Lock()

        self._swa_grid_tokens = envs.SGLANG_FLEXKV_SWA_GRID_PAGES.get() * self.page_size
        self._deferred_grid_stores: list = []
        self._last_forward_event = None
        if self._swa_grid_tokens > 0 and not self._pd_decode:
            logger.info(
                "FlexKV grid-point store enabled: swa_grid_tokens=%d fence=%s",
                self._swa_grid_tokens,
                envs.SGLANG_FLEXKV_GRID_STORE_FENCE.get(),
            )

    @staticmethod
    def _init_mamba_state(inner_cache, kvcache):
        """The Mamba component, after rejecting the modes FlexKV cannot hold.

        A stored state must equal the model state at its node's end. That
        holds for the full-precision tracked checkpoints of the extra buffer;
        int8 checkpoints, a ReplaySSM ring that lags the slot, host-only
        checkpoints and the no-buffer mode are not supported yet.
        """
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

        if not hasattr(kvcache, "mamba_pool") or not hasattr(kvcache, "full_kv_pool"):
            raise NotImplementedError(
                f"FlexKV supports Mamba state only with HybridLinearKVPool, got {type(kvcache).__name__}"
            )
        mamba = inner_cache.components.get(ComponentType.MAMBA)
        if mamba is None:
            raise NotImplementedError("FlexKV Mamba support needs the unified radix cache")
        if not getattr(inner_cache, "enable_mamba_extra_buffer", False):
            raise NotImplementedError(
                "FlexKV Mamba support needs --mamba-scheduler-strategy extra_buffer"
            )
        if mamba.quantizes_checkpoints:
            raise NotImplementedError("FlexKV does not support int8 Mamba checkpoints yet")
        if getattr(kvcache.mamba_pool, "replayssm_write_pos", None) is not None:
            raise NotImplementedError("FlexKV does not support ReplaySSM state yet")
        if mamba._mamba_host_only_checkpoint():
            raise NotImplementedError(
                "FlexKV does not support host-only Mamba checkpoints"
            )
        return mamba

    def _physical_state_slot(self, slot: torch.Tensor) -> int:
        mamba = self.__dict__.get("_mamba")
        storage, sub_pool = mamba._state()
        ids = self.token_to_kv_pool_allocator.state_ids(sub_pool)
        return int(ids.ids(slot.reshape(-1).to(torch.int64))[0].item())

    def reset(self) -> None:
        # FlexKV still owns references to GPU source/destination slots while an
        # asynchronous store or layerwise load is in flight. Drain those tasks
        # before the inner cache releases the slots.
        self.flexkv_connector.reset()
        self._free_uncommitted_restores()
        # Deferred grid stores hold tree locks only; the inner reset drops them.
        if self.__dict__.get("_deferred_grid_stores"):
            self._deferred_grid_stores.clear()
        self._inner_cache.reset()
        self._load_markers.clear()
        with self._node_lock:
            self._inflight_store_nodes.clear()
        self._reset_decode_offload()

    def release_host_resources(self) -> None:
        self.token_to_kv_pool_host.destroy()
        # BasePrefixCache defines this hook, so __getattr__ never forwards it.
        self._inner_cache.release_host_resources()

    def shutdown(self) -> None:
        # Legacy alias; graceful exit goes through release_host_resources().
        self.release_host_resources()

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        mamba = self.__dict__.get("_mamba")
        if params.req is not None and self.has_uncommitted_restore(params.req):
            raise RuntimeError(
                f"FlexKV prefix rematch before restore commit: rid={_request_key(params.req.cache_request_handle)}"
            )
        if params.req is not None:
            # A rematch supersedes the previous lookup even if it misses.
            self._release_load_marker(params.req.cache_request_handle)
        if self.__dict__.get("_pd_decode_store_only", False):
            params = dataclasses.replace(params, key=params.key[:0])
            return self._inner_cache.match_prefix(params)
        result = self._inner_cache.match_prefix(params)
        if self.disable or params.req is None or self.__dict__.get("_pd_decode", False):
            return result

        key = params.key.page_aligned(self.page_size)
        namespace_kwargs = _namespace_kwargs(
            self.flexkv_connector, key.extra_key, key.cache_salt
        )
        if namespace_kwargs is None:
            return result
        token_ids = key.raw_token_ids()
        device_length = result.device_prefix_len
        if not token_ids or device_length >= len(token_ids):
            return result

        token_mask = torch.zeros(len(token_ids), dtype=torch.bool)
        token_mask[device_length:] = True
        _, hit_length = self.flexkv_connector.lookup_kv(
            token_ids,
            token_mask,
            rid=_request_key(params.req.cache_request_handle),
            sglang_req_id=params.req.rid,
            **namespace_kwargs,
            **_block_hash_kwargs(
                self.flexkv_connector,
                token_ids,
                self.page_size,
                key.extra_key,
                key.cache_salt,
                cache_owner=params.req,
            ),
        )
        if hit_length <= 0:
            return result

        self._load_markers[_request_key(params.req.cache_request_handle)] = _LoadMarker(
            device_length=device_length,
            mamba_branching_seqlen=result.mamba_branching_seqlen,
        )
        result = result._replace(
            last_host_node=result.last_device_node,
            best_match_node=result.last_device_node,
            host_hit_length=hit_length,
            cache_protected_len=device_length,
        )
        if mamba is not None:
            # The restore moves the Mamba boundary to the end of the FlexKV hit,
            # so the branch point must lie past it (the inner match placed it
            # past the device prefix only).
            from sglang.srt.mem_cache.unified_cache.components.mamba import (
                branching_checkpoint_depth,
            )

            result = result._replace(
                mamba_branching_seqlen=branching_checkpoint_depth(
                    result.full_kv_hit_length,
                    device_length + hit_length,
                    mamba.mamba_checkpoint_grid,
                )
            )
        return result

    def launch_pending_loads(self, reqs: list[Req]) -> None:
        """Submit the restores prepared during admission as one batch."""
        if getattr(self, "_batch_layerwise", False):
            self.flexkv_connector.flush_layerwise_loads(
                [_request_key(req.cache_request_handle) for req in reqs]
            )

    def init_load_back(self, params: InitLoadBackParams) -> tuple[int, Any]:
        mamba = self.__dict__.get("_mamba")
        req = params.req
        if _request_key(req.cache_request_handle) in self._restore_leases:
            raise RuntimeError(
                f"FlexKV load-back before restore commit: rid={_request_key(req.cache_request_handle)}"
            )

        marker = self._load_markers.pop(_request_key(req.cache_request_handle), None)
        if marker is None or params.host_hit_length <= 0:
            self.flexkv_connector.release_pending(
                _request_key(req.cache_request_handle)
            )
            return 0, req.last_node

        device_indices = self._alloc_restore_slots(req, params.host_hit_length)
        state_slot = None
        allocated_state = None
        if mamba is not None and device_indices is not None:
            # The state is written into the request's own slot: the one its
            # match took for the copy-on-write, or a new one.
            if not req.kv.holds_mamba:
                allocated_state = mamba._alloc_request_state_slot(req)
            if req.kv.holds_mamba:
                state_slot = self._physical_state_slot(req.kv.mamba_pool_idx)
        ready = device_indices is not None and (
            mamba is None or state_slot is not None
        )
        sync_ready = getattr(self.flexkv_connector, "sync_load_ready", None)
        if callable(sync_ready):
            # Agree after the FULL/SWA/state allocation retry and before
            # registering a lease or entering either restore path.
            ready = sync_ready(ready)
        if not ready:
            if device_indices is not None:
                self.token_to_kv_pool_allocator.free(device_indices)
            if mamba is not None:
                self._free_restore_state_slot(req, allocated_state)
                req.mamba_branching_seqlen = marker.mamba_branching_seqlen
            self.flexkv_connector.release_pending(
                _request_key(req.cache_request_handle)
            )
            return 0, req.last_node

        # Register ownership before launching the connector. If launch raises,
        # its write status may be unknown; reset must drain the connector before
        # these slots can be freed safely.
        lease = self._register_restore_lease(req, device_indices)

        if self.flexkv_connector.enable_layerwise:
            loaded, _ = self.flexkv_connector.start_load_kv_layerwise(
                _request_key(req.cache_request_handle),
                device_indices,
                **({"defer_launch": True} if getattr(self, "_batch_layerwise", False) else {}),
            )
        else:
            # Same fence as FlexKVRadixCache._allocate_and_load.
            torch.cuda.synchronize()
            loaded = self.flexkv_connector.retrieve_kv(
                _request_key(req.cache_request_handle),
                device_indices,
                **({} if state_slot is None else {"state_slot": state_slot}),
            )

        # Admission planning uses the lookup hit length. Keep load-back
        # all-or-nothing so a successful restore cannot invalidate the checks
        # that deliberately ran before this allocation. Both connector paths
        # normally return either the entire mapping or zero.
        if loaded != device_indices.numel():
            if self.flexkv_connector.enable_layerwise and loaded > 0:
                # The count is not a DMA completion fence. A partial result
                # cannot be freed or used safely. This violates the connector
                # contract and is engine-fatal in the scheduler; the retained
                # lease is diagnostic ownership, not a promise of RPC recovery.
                raise RuntimeError(
                    "Unexpected layerwise restore length: "
                    f"rid={_request_key(req.cache_request_handle)}, retrieved={loaded}, "
                    f"requested={device_indices.numel()}; slots cannot be proven idle"
                )
            self.token_to_kv_pool_allocator.free(lease.device_indices)
            self._commit_restore(req)
            if mamba is not None:
                # The pending copy-on-write (or clear) rewrites the slot, so a
                # failed GET leaves no partial state behind.
                self._free_restore_state_slot(req, allocated_state)
                req.mamba_branching_seqlen = marker.mamba_branching_seqlen
            return 0, req.last_node

        if mamba is not None:
            # The loaded state supersedes the copy of the device-prefix state.
            mamba._adopt_loaded_state(req)
            req._flexkv_mamba_branch = req.mamba_branching_seqlen

        if (
            self.supports_swa()
            and self.page_size > 1
            and hasattr(self.token_to_kv_pool_allocator, "alloc_extend_swa_tail")
            and device_indices.numel() > 0
        ):
            restored_end = int(
                self.prefix_device_indices(req).numel() + device_indices.numel()
            )
            swa_tail_length = min(self.page_size, int(device_indices.numel()))
            req._flexkv_swa_evicted_seqlen = restored_end - swa_tail_length

        # A branch point the restore covers is gone (as in UnifiedCacheLinker);
        # kept, it caps the insert there and the computed tail is never stored.
        if (
            req.swa_branching_seqlen is not None
            and req.swa_branching_seqlen <= marker.device_length + int(device_indices.numel())
        ):
            req.swa_branching_seqlen = None

        # The restored tail is request-owned until the normal cache completion
        # path inserts it. Preserve the pre-restore protection boundary so the
        # inner cache can deduplicate or free every restored slot correctly.
        req.kv.cache_protected_len = marker.device_length
        req._flexkv_uncached_restore = True
        req._flexkv_restore_tree_owned_len = marker.device_length
        return int(device_indices.numel()), req.last_node

    def _free_restore_state_slot(self, req: Req, allocated: Optional[torch.Tensor]) -> None:
        mamba = self.__dict__.get("_mamba")
        if allocated is None:
            return
        storage, sub_pool = mamba._state()
        storage.free_state_slots(sub_pool, allocated)
        req.kv.mamba_pool_idx = None

    def _restore_tail_lengths(self, host_hit_length: int) -> int | dict[str, int]:
        tail_length = min(self.page_size, host_hit_length)
        # Both allocators are active: DSv4's separate buffers take one scalar;
        # the unified chain takes a length for each named window sub-pool.
        if isinstance(self.token_to_kv_pool_allocator, SWATokenToKVPoolAllocator):
            return tail_length
        return {name: tail_length for name, _ in self.window_sub_pools()}

    def _alloc_restore_slots(
        self, req: Req, host_hit_length: int
    ) -> Optional[torch.Tensor]:
        allocator = self.token_to_kv_pool_allocator
        if self.page_size == 1:
            slots = allocator.alloc(host_hit_length)
        else:
            prefix_length = int(self.prefix_device_indices(req).numel())
            sequence_length = prefix_length + host_hit_length
            prefix_lengths = torch.tensor(
                [prefix_length], dtype=torch.int64, device=self.device
            )
            prefix_lengths_cpu = torch.tensor([prefix_length], dtype=torch.int64)
            sequence_lengths = torch.tensor(
                [sequence_length], dtype=torch.int64, device=self.device
            )
            sequence_lengths_cpu = torch.tensor([sequence_length], dtype=torch.int64)
            last_location = (
                self.prefix_device_indices(req)[-1:].to(
                    device=self.device, dtype=torch.int64
                )
                if prefix_length > 0
                else torch.tensor([-1], dtype=torch.int64, device=self.device)
            )
            if hasattr(allocator, "alloc_extend_swa_tail") and self.supports_swa():
                # FlexKV stores one page of SWA/state sidecars for a full-prefix hit.
                slots = allocator.alloc_extend_swa_tail(
                    prefix_lengths,
                    prefix_lengths_cpu,
                    sequence_lengths,
                    sequence_lengths_cpu,
                    last_location,
                    host_hit_length,
                    self._restore_tail_lengths(host_hit_length),
                )
            else:
                slots = allocator.alloc_extend(
                    prefix_lengths,
                    prefix_lengths_cpu,
                    sequence_lengths,
                    sequence_lengths_cpu,
                    last_location,
                    host_hit_length,
                )

        if slots is not None:
            return slots

        swa_need = None
        if self.supports_swa():
            swa_need = (
                host_hit_length
                if self.page_size == 1
                else min(self.page_size, host_hit_length)
            )
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand

        self.evict_for_alloc(
            KVDemand(
                full_tokens=host_hit_length,
                window_tokens={
                    name: swa_need or 0 for name, _ in self.window_sub_pools()
                },
            )
        )
        if self.page_size == 1:
            return allocator.alloc(host_hit_length)
        return self._alloc_restore_slots_once(req, host_hit_length)

    def _alloc_restore_slots_once(
        self, req: Req, host_hit_length: int
    ) -> Optional[torch.Tensor]:
        """Retry the paged allocation once after eviction."""
        allocator = self.token_to_kv_pool_allocator
        prefix_length = int(self.prefix_device_indices(req).numel())
        sequence_length = prefix_length + host_hit_length
        prefix_lengths = torch.tensor(
            [prefix_length], dtype=torch.int64, device=self.device
        )
        prefix_lengths_cpu = torch.tensor([prefix_length], dtype=torch.int64)
        sequence_lengths = torch.tensor(
            [sequence_length], dtype=torch.int64, device=self.device
        )
        sequence_lengths_cpu = torch.tensor([sequence_length], dtype=torch.int64)
        last_location = (
            self.prefix_device_indices(req)[-1:].to(
                device=self.device, dtype=torch.int64
            )
            if prefix_length > 0
            else torch.tensor([-1], dtype=torch.int64, device=self.device)
        )
        if hasattr(allocator, "alloc_extend_swa_tail") and self.supports_swa():
            return allocator.alloc_extend_swa_tail(
                prefix_lengths,
                prefix_lengths_cpu,
                sequence_lengths,
                sequence_lengths_cpu,
                last_location,
                host_hit_length,
                self._restore_tail_lengths(host_hit_length),
            )
        return allocator.alloc_extend(
            prefix_lengths,
            prefix_lengths_cpu,
            sequence_lengths,
            sequence_lengths_cpu,
            last_location,
            host_hit_length,
        )

    def checkpoint(self, req: Req, *, up_to: int, **kwargs) -> None:
        # The insert may free the request's duplicate slots a mid-decode store reads.
        self._fence_request_decode_stores(req)
        self._validate_restore_lease(req)
        self._apply_restore_swa_boundary(req)
        previous = req.kv.cache_protected_len
        self._inner_cache.checkpoint(req, up_to=up_to, **kwargs)
        self._commit_restore(req)
        self._release_load_marker(req.cache_request_handle)
        if req.finished():
            fill_ids = req.full_untruncated_fill_ids[:up_to]
            branch = self._mamba_branch_to_store(req, len(fill_ids))
            if branch is not None:
                # The branch checkpoint is where later requests diverge from
                # this one; each FlexKV store keeps one state, at its end.
                self._store_prefix(req, fill_ids[:branch])
            self._store_prefix(req, fill_ids)
        elif self._swa_grid_tokens > 0 and not self.__dict__.get("_pd_decode", False):
            # PD decode: the prompt came from prefill, which already stored it.
            self._store_grid_point(req, previous, self._swa_grid_tokens, up_to=up_to)

    def _mamba_branch_to_store(self, req: Req, length: int) -> Optional[int]:
        mamba = self.__dict__.get("_mamba")
        if mamba is None:
            return None
        branch = req.__dict__.pop("_flexkv_mamba_branch", None)
        if branch is None:
            branch = req.mamba_branching_seqlen
        if branch is None or not 0 < branch < length:
            return None
        return branch

    def free_kv_row(self, kv, ranges) -> None:
        # A mid-decode store may still be reading these slots.
        if self.__dict__.get("_decode_store_rows"):
            self._fence_decode_stores(kv.req_pool_idx)
        owner = self._validate_row_restore_owner(kv)
        if owner is not None:
            self._apply_restore_swa_boundary(owner)
        self._inner_cache.free_kv_row(kv, ranges)

    def on_release(self, req: Req, *, checkpointed: bool) -> None:
        self._commit_restore(req)
        if not checkpointed and not self.has_uncommitted_restore(req):
            self.release_aborted_request(req.cache_request_handle)
        self._inner_cache.on_release(req, checkpointed=checkpointed)

    def _abandon_attempt(self, handle: CacheRequestHandle) -> None:
        self.release_aborted_request(handle)

    def load_back_is_cache_owned(self) -> bool:
        return False

    def _store_grid_point(
        self, req: Req, prev_protected_len: int, grid_tokens: int, *, up_to: int
    ) -> None:
        """Store at a chunk boundary when the prefix crosses a grid multiple.

        The store must follow the inner insert: only then is this chunk's SWA
        page under ``cache_protected_len``, which ``Req.kv.swa_dead_lo`` makes a
        floor for window eviction, so the page the D2H reads cannot be freed
        beneath it.
        """
        fill_ids = list(req.full_untruncated_fill_ids[:up_to])
        aligned_length = len(fill_ids) // self.page_size * self.page_size
        if aligned_length // grid_tokens == prev_protected_len // grid_tokens:
            return
        # A chunked request is checkpointed while scheduling its next chunk, so the
        # forward that writes this chunk's KV may still be running on the forward
        # stream. The FlexKV D2H is not ordered with it: unfenced, the host tier can
        # keep pages read before they were written.
        fence = envs.SGLANG_FLEXKV_GRID_STORE_FENCE.get()
        if fence == "event":
            event = self.__dict__.get("_last_forward_event")
            if event is not None:
                if event.query():
                    self._store_prefix(req, fill_ids)
                    return
                # Resolve and lock the pages now: until the forward is done the
                # request may release them, and a later match could return pages
                # of another request whose forward this event does not cover.
                prepared = self._prepare_prefix_store(req, fill_ids)
                if prepared is not None:
                    self.__dict__.setdefault("_deferred_grid_stores", []).append(
                        (event, prepared)
                    )
                return
            fence = "sync"
        if fence == "sync":
            torch.cuda.synchronize()
        self._store_prefix(req, fill_ids)

    def note_forward_launched(self, event) -> None:
        """Scheduler hook: an event recorded on the forward stream after a launch."""
        self._last_forward_event = event

    def poll_deferred_stores(self) -> None:
        """Launch the grid-point stores whose forward has finished writing."""
        pending = self.__dict__.get("_deferred_grid_stores")
        if not pending:
            return
        ready = []
        keep = []
        for event, prepared in pending:
            if event.query():
                ready.append(prepared)
            else:
                keep.append((event, prepared))
        self._deferred_grid_stores = keep
        for i, prepared in enumerate(ready):
            try:
                self._launch_prepared_store(prepared)
            except Exception:
                # The failed store released its own lock; the ones not launched
                # have left the queue and must not keep theirs.
                for node, lock_result, _ in ready[i + 1 :]:
                    self._inner_cache.dec_lock_ref(node, lock_result.to_dec_params())
                raise

    def _prepare_prefix_store(
        self, req: Req, token_ids: Sequence[int]
    ) -> Optional[tuple[Any, IncLockRefResult, _StoreRequest]]:
        """Resolve and lock a page-aligned prefix and its exact SWA/state snapshot."""
        mamba = self.__dict__.get("_mamba")
        namespace_kwargs = _namespace_kwargs(
            self.flexkv_connector, req.extra_key, req.cache_salt
        )
        if namespace_kwargs is None:
            return None
        aligned_length = len(token_ids) // self.page_size * self.page_size
        if aligned_length <= 0:
            return None
        token_ids = list(token_ids[:aligned_length])
        key = RadixKey(
            array("q", token_ids),
            req.extra_key,
            is_bigram=bool(getattr(self._inner_cache, "is_eagle", False)),
            cache_salt=req.cache_salt,
        )
        match = self._inner_cache.match_prefix(MatchPrefixParams(key=key))
        node = match.last_device_node
        indices = self._inner_cache.path_device_indices(match.last_device_node)
        if self._inner_cache.is_root(node) or indices.numel() == 0:
            return None
        if indices.numel() < len(token_ids):
            token_ids = token_ids[: indices.numel()]
        if not token_ids or len(token_ids) != indices.numel():
            return None

        state_slot = None
        if mamba is not None:
            # The match ends at the deepest node holding a state, which is the
            # model state after exactly these tokens.
            from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

            value = self._inner_cache.tree_core.get_component_device_value(
                node, ComponentType.MAMBA
            )
            if value is None:
                return None
            state_slot = self._physical_state_slot(value)

        lock_result = self._inner_cache.inc_lock_ref(node)
        with self._node_lock:
            store_key = f"{_request_key(req.cache_request_handle)}:flexkv-store:{self._store_generation}"
            self._store_generation += 1
        pending = _StoreRequest(
            store_key=store_key,
            sglang_req_id=req.rid,
            token_ids=token_ids,
            kv_indices=indices,
            namespace=namespace_kwargs.get("namespace"),
            hash_owner=req,
            state_slot=state_slot,
        )
        return (node, lock_result, pending)

    def _launch_prepared_store(
        self, prepared: tuple[Any, IncLockRefResult, _StoreRequest]
    ) -> None:
        node, lock_result, pending = prepared
        try:
            task_id = self._launch_store(pending)
        except Exception:
            self._inner_cache.dec_lock_ref(node, lock_result.to_dec_params())
            raise
        if task_id < 0:
            self._inner_cache.dec_lock_ref(node, lock_result.to_dec_params())
            return
        with self._node_lock:
            self._inflight_store_nodes[pending.store_key] = (
                node,
                lock_result.to_dec_params(),
            )

    def _store_prefix(self, req: Req, token_ids: Sequence[int]) -> None:
        """Store a page-aligned prefix and its exact SWA/state snapshot."""
        prepared = self._prepare_prefix_store(req, token_ids)
        if prepared is not None:
            self._launch_prepared_store(prepared)

    def _launch_decode_store(self, store_rid, req, token_ids, kv_indices, namespace) -> int:
        return self._launch_store(
            _StoreRequest(
                store_key=store_rid,
                sglang_req_id=req.rid,
                token_ids=token_ids,
                kv_indices=kv_indices,
                namespace=namespace,
                swa=False,
            )
        )

    def _launch_store(self, pending: _StoreRequest) -> int:
        indices = pending.kv_indices
        store_stream = getattr(self.flexkv_connector, "store_stream", None)
        if store_stream is None:
            store_stream = torch.cuda.current_stream()
        with self._store_profile_scope("flexkv.store.wait_producer_stream"):
            store_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(store_stream):
            if self.page_size > 1:
                with self._store_profile_scope("flexkv.store.slot_mapping_to_cpu"):
                    page_reps = indices[:: self.page_size]
                    page_reps = page_reps.to(device="cpu", dtype=torch.int64)
                with self._store_profile_scope("flexkv.store.slot_mapping_validate"):
                    page_ids = page_reps // self.page_size
                    unique_pages = torch.unique(page_ids)
                    aligned = bool((page_reps % self.page_size == 0).all())
                if not aligned or unique_pages.numel() != page_ids.numel():
                    raise RuntimeError(
                        "FlexKV D2H received an invalid GPU slot mapping: "
                        f"rid={pending.store_key}, pages={page_ids.numel()}, "
                        f"unique_pages={unique_pages.numel()}, aligned={aligned}"
                    )
            with self._store_profile_scope("flexkv.store.connector_store_kv"):
                return self.flexkv_connector.store_kv(
                    pending.store_key,
                    pending.token_ids,
                    indices,
                    sglang_req_id=pending.sglang_req_id,
                    **(
                        {"namespace": pending.namespace}
                        if pending.namespace is not None
                        else {}
                    ),
                    **({} if pending.swa else {"swa": False}),
                    **(
                        {"state_slot": pending.state_slot}
                        if pending.swa and pending.state_slot is not None
                        else {}
                    ),
                    **_block_hash_kwargs(
                        self.flexkv_connector,
                        pending.token_ids,
                        self.page_size,
                        *_namespace_parts(pending.namespace),
                        cache_owner=pending.hash_owner,
                    ),
                )

    def _store_profile_scope(self, name: str):
        if not self.__dict__.get("_profile_store_stages", False):
            return nullcontext()
        return torch.profiler.record_function(name)

    def _apply_restore_swa_boundary(self, req: Req) -> None:
        boundary = getattr(req, "_flexkv_swa_evicted_seqlen", None)
        if boundary is None or req.kv is None:
            return
        from sglang.srt.mem_cache.base_prefix_cache import window_sub_pool_of

        name = window_sub_pool_of(self.token_to_kv_pool_allocator)
        req.kv.set_evicted_seqlen(name, max(req.kv.get_evicted_seqlen(name), boundary))
        del req._flexkv_swa_evicted_seqlen

    def evict(self, params: EvictParams) -> EvictResult:
        # Local memory pressure can make eviction asymmetric across TP/CP
        # ranks. Do not poll FlexKV here: completion uses a cross-rank scatter
        # and belongs to the synchronized scheduler hook below. The inner
        # cache cannot evict active store nodes because their lock refs remain.
        return self._inner_cache.evict(params)

    def check_hicache_events(self) -> None:
        self._drain_completed_stores()
        self.flexkv_connector.drain_launched_loads()

    def _drain_completed_stores(self) -> None:
        completed = self.flexkv_connector.check_completed_stores()
        if not completed:
            return
        self._forget_decode_stores(completed)
        with self._node_lock:
            for rid in completed:
                tracked = self._inflight_store_nodes.pop(rid, None)
                if tracked is not None:
                    node, dec_params = tracked
                    self._inner_cache.dec_lock_ref(node, dec_params)

    def release_aborted_request(self, handle: CacheRequestHandle) -> None:
        rid = _request_key(handle)
        self._load_markers.pop(rid, None)
        self.flexkv_connector.release_pending(rid)
        self.flexkv_connector.cancel_prefetch(rid)
        # Queue-limit/timeout aborts can finish without checkpoint.
        # Remove the scheduling guard, but keep a separate allocation ledger:
        # dropping the only slot record would leak such pre-admission restores.
        lease = self._restore_leases.pop(rid, None)
        if lease is not None:
            self._aborted_restore_leases[lease.generation] = lease
        # Preserve request cleanup flags/boundaries. Scheduled requests still
        # release through checkpoint; orphaned allocations await an idle
        # flush, whose connector reset fences H2D before freeing them.

    def inc_lock_ref(self, node: Any) -> IncLockRefResult:
        return self._inner_cache.inc_lock_ref(node)

    def dec_lock_ref(self, node: Any, params: Optional[DecLockRefParams] = None) -> Any:
        return self._inner_cache.dec_lock_ref(node, params)

    def resolve_node_handle(self, node_handle):
        return self._inner_cache.resolve_node_handle(node_handle)

    def root_node_handle(self, extra_key: Optional[str] = None):
        return self._inner_cache.root_node_handle(extra_key)

    def is_root(self, node):
        return self._inner_cache.is_root(node)

    def dfs_weight_order(self, node_handles):
        return self._inner_cache.dfs_weight_order(node_handles)

    def rotation_base_of(self, node):
        return self._inner_cache.rotation_base_of(node)

    def evict_for_alloc(self, demand):
        return self._inner_cache.evict_for_alloc(demand)

    def swa_retain_floor(self, req):
        return self._inner_cache.swa_retain_floor(req)

    def swa_transient_size(self):
        return self._inner_cache.swa_transient_size()

    def supports_swa(self) -> bool:
        return self._inner_cache.supports_swa()

    def supports_mamba(self) -> bool:
        return self._inner_cache.supports_mamba()

    def supports_fast_match_prefix(self) -> bool:
        return self._inner_cache.supports_fast_match_prefix()

    # BasePrefixCache provides default implementations for these methods, so
    # __getattr__ cannot forward them. Delegate them explicitly; otherwise the
    # scheduler sees zero evictable/protected tokens and reports the inner
    # UnifiedRadixCache's live pages as a pool leak.
    def evictable_size(self) -> int:
        return self._inner_cache.evictable_size()

    def full_evictable_size(self) -> int:
        return self._inner_cache.full_evictable_size()

    def swa_evictable_size(self) -> int:
        return self._inner_cache.swa_evictable_size()

    def protected_size(self) -> int:
        return self._inner_cache.protected_size()

    def full_protected_size(self) -> int:
        return self._inner_cache.full_protected_size()

    def swa_protected_size(self) -> int:
        return self._inner_cache.swa_protected_size()

    def total_size(self) -> int:
        return self._inner_cache.total_size()

    def pretty_print(self) -> None:
        return self._inner_cache.pretty_print()

    def ready_to_load_host_cache(self) -> Any:
        return self._inner_cache.ready_to_load_host_cache()

    def take_events(self) -> list[Any]:
        return self._inner_cache.take_events()

    def swa_reprefill_tail_tokens(self) -> int:
        return self._inner_cache.swa_reprefill_tail_tokens()

    def supports_streaming_session(self) -> bool:
        return self._inner_cache.supports_streaming_session()

    def release_session(self, session_id: str) -> None:
        self._inner_cache.release_session(session_id)

    def release_radix_session(self, session_id: str) -> None:
        self._inner_cache.release_radix_session(session_id)

    def session_held_tokens(self, active_pool_idxs: Optional[set] = None) -> int:
        return self._inner_cache.session_held_tokens(active_pool_idxs)

    def session_held_full_tokens(self, active_pool_idxs: Optional[set] = None) -> int:
        return self._inner_cache.session_held_full_tokens(active_pool_idxs)

    def session_held_swa_tokens(self, active_pool_idxs: Optional[set] = None) -> int:
        return self._inner_cache.session_held_swa_tokens(active_pool_idxs)

    def session_held_req_count(self, active_pool_idxs: Optional[set] = None) -> int:
        return self._inner_cache.session_held_req_count(active_pool_idxs)

    def session_held_mamba_slots(self, active_pool_idxs: Optional[set] = None) -> int:
        return self._inner_cache.session_held_mamba_slots(active_pool_idxs)

    def is_chunk_cache(self) -> bool:
        return self._inner_cache.is_chunk_cache()

    def is_tree_cache(self) -> bool:
        return self._inner_cache.is_tree_cache()

    def available_and_evictable_str(self) -> str:
        return self._inner_cache.available_and_evictable_str()

    def init_metrics_collector(self) -> None:
        self._inner_cache.init_metrics_collector()

    def _empty_indices(self) -> torch.Tensor:
        return torch.empty((0,), dtype=torch.int64, device=self.device)

    def path_device_indices(self, *args, **kwargs):
        return self._inner_cache.path_device_indices(*args, **kwargs)

    def lock(self, *args, **kwargs):
        return self._inner_cache.lock(*args, **kwargs)

    def unlock(self, *args, **kwargs):
        return self._inner_cache.unlock(*args, **kwargs)

    def reclaim_jointly(self, *args, **kwargs):
        return self._inner_cache.reclaim_jointly(*args, **kwargs)

    def evict_pool_shortfalls(self, *args, **kwargs):
        return self._inner_cache.evict_pool_shortfalls(*args, **kwargs)

    def window_available_size(self, *args, **kwargs):
        return self._inner_cache.window_available_size(*args, **kwargs)

    def window_slot_of(self, *args, **kwargs):
        return self._inner_cache.window_slot_of(*args, **kwargs)

    def window_sub_pool_of_slot(self, *args, **kwargs):
        return self._inner_cache.window_sub_pool_of_slot(*args, **kwargs)

    def window_sub_pools(self, *args, **kwargs):
        return self._inner_cache.window_sub_pools(*args, **kwargs)

    def reclaim(self, *args, **kwargs):
        return self._inner_cache.reclaim(*args, **kwargs)

    def evict_until(self, *args, **kwargs):
        return self._inner_cache.evict_until(*args, **kwargs)

    def window_evictable_size(self, *args, **kwargs):
        return self._inner_cache.window_evictable_size(*args, **kwargs)

    def window_protected_size(self, *args, **kwargs):
        return self._inner_cache.window_protected_size(*args, **kwargs)

    def window_slots(self, *args, **kwargs):
        return self._inner_cache.window_slots(*args, **kwargs)

    def window_lengths(self, *args, **kwargs):
        return self._inner_cache.window_lengths(*args, **kwargs)

    def window_retention(self, *args, **kwargs):
        return self._inner_cache.window_retention(*args, **kwargs)

    def window_checkpoint_interval(self, *args, **kwargs):
        return self._inner_cache.window_checkpoint_interval(*args, **kwargs)

    def insert_window_cursors(self, *args, **kwargs):
        return self._inner_cache.insert_window_cursors(*args, **kwargs)

    def window_reprefill_tail_tokens(self, *args, **kwargs):
        return self._inner_cache.window_reprefill_tail_tokens(*args, **kwargs)

    def retained_window_tokens(self, *args, **kwargs):
        return self._inner_cache.retained_window_tokens(*args, **kwargs)

    def retained_window_req_count(self, *args, **kwargs):
        return self._inner_cache.retained_window_req_count(*args, **kwargs)

    def session_records(self, *args, **kwargs):
        return self._inner_cache.session_records(*args, **kwargs)

    def supports_prefix_sharing(self, *args, **kwargs):
        return self._inner_cache.supports_prefix_sharing(*args, **kwargs)

    def swa_retain_window(self):
        return self._inner_cache.swa_retain_window()

    def maybe_hand_to_session(self, req):
        return self._inner_cache.maybe_hand_to_session(req)

    def claim_kv_row(self, req):
        return self._inner_cache.claim_kv_row(req)

    def touch_prefix(self, key):
        return self._inner_cache.touch_prefix(key)

    def transfers_in_flight(self):
        return (
            bool(
                self._restore_leases
                or self._aborted_restore_leases
                or self._inflight_store_nodes
            )
            or self._inner_cache.transfers_in_flight()
        )

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        inner = self.__dict__.get("_inner_cache")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)
