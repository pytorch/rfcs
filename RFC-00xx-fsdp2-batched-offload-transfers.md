# FSDP2 batched transfers for CPU-offloaded parameter and gradient shards

**Authors:** <!-- Submitting contributor: add your GitHub handle. -->

## AI-generated draft (Codex)

### Summary

Allow FSDP2 to submit compatible pinned-host transfers together under `CPUOffloadPolicy`. The two opportunities are parameter copy-in before all-gather and gradient copy-out after reduction when a CPU gradient is first materialized. Both can benefit workloads with many tensors in one communication group. Each direction can be evaluated and enabled independently.

### Motivation

Consider a group with 128 small parameter shards. Even if the collective consumes one flat input, the host can still dispatch 128 transfers to prepare it. For ordinary offloaded parameters, FSDP's foreach input fast path excludes `offload_to_cpu`. Individual device tensors can therefore be created before their contents are copied into the collective buffer. In backward, moving each reduced shard to CPU also incurs per-shard submission and completion bookkeeping. These costs scale with tensor count even at constant byte volume. [FSDP2 collectives](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py)

### Proposed Implementation

1. **Parameter H2D.** Start with plain contiguous pinned shards in the ordinary sharded state, with equal storage and destination dtypes. Once FSDP has computed its existing split sizes and allocated the all-gather buffer, form destination views into this rank's input segment. Submit one list of source/destination pairs on the existing copy-in stream. The all-gather stream waits on copy-in as it does today. This removes the intermediate device tensor for each eligible shard.
2. **Gradient D2H.** When a reduced shard first becomes the CPU gradient, batch copies into disjoint pinned destinations of the correct shape and dtype. Record completion after the batch and let its members share the event. Keep the normal synchronous path for a post-accumulate hook that reads the CPU gradient. Later contributions to an existing gradient follow the existing accumulation policy.
3. **Backend eligibility.** A downstream implementation uses `torch._foreach_copy_` with nonblocking copies. An upstream path needs known support for the direction, device pair, dtype and layout before it submits a batch. Preserve the existing path for unsupported cases, custom pre-all-gather hooks and layouts requiring special padding. Empty shards retain their metadata and contribute no transfer. Backend dispatch or DMA counts should be measured separately.
4. **Lifetime.** Keep both sides of each copy valid until completion. A saved reference to an old CPU gradient must remain valid across `zero_grad(set_to_none=True)` and subsequent backwards. The first implementation can allocate new destinations for newly materialized gradients. Persistent buffer reuse needs its own ownership checks.

Users continue to select `CPUOffloadPolicy(pin_memory=True)`. No new public foreach API or collective ordering is required. Mixed-precision H2D merits a separate measurement because staging at the storage dtype and converting on device adds scratch space and a cast.

### Metrics

A downstream compiled DeepSeek-V4 Flash run on eight NPUs with microbatch size 1 reported the following comparison. These are measurements of the downstream change as a whole, including copy-in changes, rather than an isolated measurement of either transfer direction. [Downstream change and benchmark, !1062](https://gitcode.com/cann/torchtitan-npu/pull/1062)

| CPU offload path | Step time | Throughput | Forward prefetch | Backward prefetch |
| --- | ---: | ---: | ---: | ---: |
| Previous | 24.502 s | 1,322 tokens/s | 2.160 ms | 1.864 ms |
| Batched | 20.785 s | 1,577 tokens/s | 1.304 ms | 0.893 ms |

For an upstream comparison, fix the transferred bytes per rank and vary shard count (1, 16, 128). Compare baseline, H2D only, D2H only and both using the same wrapping and prefetch schedule. Report median step time after warmup, host dispatch time, actual device transfers, device-to-device copy bytes, peak device memory and pinned host memory. Check forward output, local CPU gradients and one optimizer update against the baseline. Include uneven/empty shards, mixed precision, hooks and a backend that falls back.

### Drawbacks

A backend may lower a tensor-list operation to individual copies. Packing or casting can then consume more memory without reducing dispatch time. Batching can also delay an early consumer until the whole batch finishes.

### Alternatives

Individual asynchronous copies preserve fine-grained readiness. Packing into one flat host tensor offers a contiguous DMA at the expense of an extra CPU copy. A useful comparison includes all three strategies on the same shard-size distribution.

### Prior Art

FSDP2 already uses foreach copies for eligible device-resident inputs. TorchTitan-NPU batches cross-device copies and handles storage-to-compute casts separately. [Upstream input preparation](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py) · [Downstream implementation](https://gitcode.com/cann/torchtitan-npu/blob/cf74ec5c84885e1a8e7d66b2a2c05efd0292cf7f/torchtitan_npu/extensions/distributed/grad_accum.py)

### How we teach this

Document batching as an implementation optimization of pinned CPU offload. The number of user-visible tensors, the all-gather layout and gradient visibility follow the existing FSDP contract.

### Unresolved questions

Which backends benefit from cross-device foreach in each direction? Is there a useful minimum tensor count? Is first-gradient D2H worthwhile with individually allocated pinned destinations, independently of a host memory pool?

### Resolution

Open for maintainer discussion.
