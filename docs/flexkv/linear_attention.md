# FlexKV KV reuse for hybrid linear-attention models (GLM-5.3-Flash)

Reference notes for the `glm53flash` branches of sglang and FlexKV. They let a hybrid
linear-attention model (GLM-5.3-Flash: 34 KDA layers + 11 DSA layers) reuse KV from FlexKV's
CPU / SSD tiers on one node, and across nodes through Mooncake. Not an upstream PR; for review.

## Branches

| Repo | Branch | Base |
|---|---|---|
| sglang | `linhu-nv/sglang` `linhu/glm53flash-flexkv` | `linhu/flexkv-1116-xray` (0117e2b8c0) |
| FlexKV | `linhu-nv/FlexKV` `linhu/glm53flash-state` | `linhu/ssd-pipe-isolation` (11cfd463 = PR #347 + op-buffer cap + SSD backpressure isolation) |

Mooncake: `mooncake-transfer-engine-cuda13` 0.3.12.post1. radixshmem is not used.

## What changes

A KDA layer keeps no per-token KV, only a fixed-size state per request: a short conv state
(last 3 tokens, ~144 KiB per layer) and a recurrent state (64 heads x 128 x 128, fp32 by default,
4 MiB per layer). A prefix [0, L) can be skipped only if the DSA KV of [0, L) **and** the KDA state
at exactly L are available. One full snapshot is ~141 MiB (TP4: ~35 MiB per rank).

FlexKV's SWA pool already has these semantics (one slot per radix node, valid at the node's end;
a hit is truncated to the deepest node that holds a slot), so the KDA state is registered as two
layer groups of the SWA pool instead of a new pool type. CPU / SSD / remote (Mooncake) tiers,
hit truncation and eviction come with it.

- **FlexKV** (`connector.py`, `config.py`, `storage_engine.py`, `gpu_cpu.py`): `state_groups` /
  `attention_layer_ids` registration; `SWAPoolConfig.rank_sharded` (the MLA KV is shared by all
  TP ranks and stored once, the KDA state is split by heads and stored per rank);
  `store_kv` / `retrieve_kv` take a `state_slot`, so KV and state move in one operation.
- **sglang** (`storage/flexkv/__init__.py`, `flexkv_hybrid_radix_cache.py`): FlexKV is no longer
  refused for SSM models.
  - Store: at request end and at sglang's branch checkpoint. The D2H reads the radix node's
    donated (frozen) snapshot slot, under the node lock; the running request keeps updating its
    own working slot.
  - Restore: FlexKV decides the hit length (truncated to a snapshot), the state is written by H2D
    into the request's private mamba slot, then adopted (no GPU-to-GPU CoW copy needed); the
    branching point is recomputed from the device prefix plus the FlexKV hit.

## Supported / not supported

- Supported: `--mamba-scheduler-strategy extra_buffer` with full-precision checkpoints, page 256,
  FlexKV local CPU + SSD, Mooncake store backend.
- Refused at start-up: int8 Mamba checkpoints, ReplaySSM, host-only checkpoints, no-buffer mode,
  `FLEXKV_ENABLE_LAYERWISE_TRANSFER=1`, GDS. Chunked prefetch is switched off with a state pool.
- Not validated: PD disaggregation, speculative decoding, two physical hosts (the cross-node test
  used two TP4 instances on one host with separate NICs).

## How to run

sglang (one TP4 instance; GPU KV pool kept small in the tests to force host-tier reuse):

```bash
python3 -m sglang.launch_server --model-path <GLM-5.3-Flash> --tp 4 --trust-remote-code \
  --page-size 256 --enable-flexkv --flexkv-config-file flexkv.yml \
  --max-total-tokens 131072 --port 30000
```

Environment: `FLEXKV_ENABLE_LAYERWISE_TRANSFER=0`. Bind the process to the NUMA node of its NIC
(`numactl --cpunodebind=N --membind=N`).

`flexkv.yml`, local CPU + SSD:

```yaml
cpu_cache_gb: 16
ssd_cache_gb: 20
ssd_cache_dir: /path/to/ssd
swa:
  num_cpu_slots: 64      # state snapshot slots; each is ~141 MiB in total
  num_ssd_slots: 128
```

Cross-node through Mooncake, add to `flexkv.yml`:

```yaml
use_mooncake_store_backend: true
mooncake_store_config_path: /path/to/mc.json
swa:
  num_remote_slots: 128
```

`mc.json` (per instance; `global_segment_size` in GB is what this instance contributes):

```json
{"master_addr": "<master_ip>:50151", "metadata_server": "P2PHANDSHAKE", "protocol": "rdma",
 "device_name": "<NIC under the same PCIe switch as the GPUs, e.g. mlx5_0>",
 "local_hostname": "<host ip>", "global_segment_size": 24,
 "enable_ssd_offload": false, "ssd_offload_path": null, "master_metrics_port": 9103}
```

Master: `mooncake_master --rpc_port=50151 --metrics_port=9103 --eviction_high_watermark_ratio=0.9 --eviction_ratio=0.1`.
RoCE needs `MC_GID_INDEX` (3 on our hosts). Instances that share one Mooncake must run the same
model, TP size and page size (the state is stored per TP rank). Size the Mooncake segments by the
number of snapshots to keep resident (~141 MiB each) plus their FULL KV; watch
`master_batch_put_start_failed_items_total` and the FlexKV warning
`Mooncake-store batch put partially failed`.

## Validation (8x H20, GLM-5.3-Flash TP4, single runs unless noted)

Correctness probes: text comparison is not usable on GLM (sampling is not reproducible). We use
(a) needle: a secret code planted in a ~23k-token document, cache flushed from the GPU, then
asked again; (b) logprob within/across: score the same prompt cold / hot1 / hot2 and compare
`within = max|hot1-hot2|` with `across = max|hot1-cold|`, self-calibrated against a device-hit
arm (a deterministic error shows as within << across).

Local CPU / SSD (one instance):

| Test | Result |
|---|---|
| needle | 12/12 correct, ~22.8k tokens restored from CPU each time; cold control 12/12 |
| logprob, 8 rounds | across/within: device hit 1.13, FlexKV restore 0.87 (same noise level) |
| logprob from SSD, 3 rounds | within 0.433 / across 0.618; state blocks read with DISK2H |
| 10 min multi-document load | 652/652, 0 errors, hit 46.6% (no-FlexKV control 11.9%) |
| AgentX-style replay, 30 min | 1769/1769, 0 errors, session codes 1769/1769, hit 66.4% (99.7% of it restored by FlexKV, 931 restores, all with a state); H2D 339 GB FULL + 32 GB state; 18 sampled outputs reviewed against a no-FlexKV cold run |

Cross-node through Mooncake (two TP4 instances A / B, turns of one session alternate between them):

| Test | Result |
|---|---|
| needle | 9/9 correct on B, which never saw the documents; B restored ~22.8k tokens from Mooncake incl. one 140.8 MiB state snapshot |
| logprob, 8 rounds | medians: device within 0.629, device across 0.464, local across 0.591, remote across 0.752 (same noise level) |
| AgentX-style replay, 25 min | 2703/2703, 0 errors; hit 64.6% (local CPU 85%, Mooncake 13.8%); 884 requests restored from Mooncake, codes 884/884 |
| same replay without Mooncake | hit 46.1% on the same request set (64.0% with Mooncake) |
| 18 sampled remote-restored outputs | fluent and consistent with a no-FlexKV cold run |

Unit tests: FlexKV +11 (`tests/test_sglang_state_pool.py`), sglang +18
(`test/registered/unit/mem_cache/test_flexkv_hybrid_mamba.py`); no new failures against the base
in either repo.

## Known limitations

- Snapshots are large, so they are stored only at request end and branch checkpoints; a shared
  document with different questions is reused only after a branch checkpoint exists.
- Every finished request writes a snapshot: in the 30 min replay the state wrote 238 GB to SSD
  and 32 GB was read back. Admission control / keeping one snapshot per conversation chain is
  follow-up work, as are capacity sizing by ratio, a layout fingerprint check for shared Mooncake
  pools, and state-first layerwise loading.
- Performance was not measured in a controlled A/B; latency numbers above are not claims.
