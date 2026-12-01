# FSDP2 accelerator-side accumulation of CPU-offloaded gradient shards

**Authors:** <!-- Submitting contributor: add your GitHub handle. -->

## AI-generated draft (Codex)

### Summary

Support an opt-in mode that adds each newly reduced gradient shard to the existing CPU gradient on the accelerator, using bounded device workspace. The accumulated shard lives on CPU between backwards. The choice is where the addition runs. This is useful for training with several microbatches per optimizer step when each microbatch reduces its gradients and the blocking transfer and CPU add delay backward.

### Motivation

On the first backward, FSDP2 can asynchronously offload a new gradient to pinned CPU memory. On a later backward, an existing CPU gradient makes the host an immediate consumer. FSDP disables the nonblocking device-to-host copy in this case and adds the new shard to the existing gradient. A host thread waiting for a copy can delay the launch of independent work for earlier layers. A user who chose CPU offload to fit the model may have enough accelerator memory for a small working buffer but too little for all accumulated gradients. [FSDP2 post-reduction path](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py)

### Proposed Implementation

Keep CPU accumulation as the default. For opt-in accelerator accumulation, act after the reductions and casts required for a given shard. First-time materialization follows the usual offload path. When an existing pinned CPU gradient is present, process each slice as follows.

1. Wait for any earlier write to that CPU slice. Copy its previous value to a device work buffer.
2. Order the device addition after both the H2D copy and the event producing the newly reduced shard. Add in the gradient's accumulation dtype and preserve microbatch order.
3. Copy the sum back into the same CPU slice. Record completion, keep the input shard alive through the add and reuse the work buffer only after D2H completes. Backward finalization must make the updated CPU gradient visible before returning it to the caller.

Bound workspace independently of the shard and model sizes. A downstream implementation uses two reusable slots per active dtype and splits batches into chunks of up to 64 MiB. That figure is a per-chunk tuning choice. Peak scratch also depends on the number of slots, active dtypes and devices. An upstream implementation can use ordinary copies and adds, so this feature can be evaluated independently of tensor-list batching. [Downstream accumulation pipeline](https://gitcode.com/cann/torchtitan-npu/blob/cf74ec5c84885e1a8e7d66b2a2c05efd0292cf7f/torchtitan_npu/extensions/distributed/grad_accum.py)

Preserve the CPU DTensor's identity, shape, stride and placements while accumulating into it. A post-accumulate hook must see completed values when invoked. Use synchronous handling for such hooks and retain the CPU path for unsupported layouts or pageable memory. Respect deferred reductions in FSDP/HSDP: only consume a shard when the existing reduction schedule would publish it. A microbatch that skips gradient synchronization takes its existing path.

### Metrics

For an existing shard of size S, CPU accumulation moves approximately S bytes D2H. Device accumulation moves S bytes H2D plus S bytes D2H and moves the add off the host. The extra H2D makes the throughput tradeoff hardware- and workload-dependent. The downstream implementation provides feasibility evidence. An isolated speedup for the addition policy has yet to be established.

Compare CPU and accelerator adds with **identical reduction schedules, transfer batching, optimizer and effective batch size** for each pair of runs. Use 1, 2 and 8 backwards per optimizer step. The single-backward case controls for first-gradient offload. Record synchronized step time, host blocking time, exposed backward tail, H2D/D2H bytes and peak scratch at several chunk sizes. Report the host CPU, accelerator, interconnect and reduction dtype, including at least one bandwidth-limited case.

Check the CPU gradient after each backward and the parameter after one optimizer step against a reference using the same reduction and accumulation dtype. Exercise repeated backwards, zeroing with both `set_to_none` settings, empty shards, post-accumulate hooks, BF16/FP32 and an HSDP schedule with a deferred all-reduce. Use exactly representable gradients to detect missed or duplicated contributions, and dtype-appropriate tolerances for model-level comparisons.

### Drawbacks

The extra H2D traffic competes with parameter prefetch. The add may contend with backward kernels, and intermediate events add overhead for small shards. With fast host memory or a saturated interconnect, the CPU path may finish sooner.

### Alternatives

Keep the host add and improve CPU memory locality. Retain the entire accumulated shard on device until the last microbatch when memory permits. Defer gradient synchronization across microbatches when the training schedule and available memory allow it. These choices have different peak memory, transfer volume and reduction timing.

### Prior Art

TorchTitan-NPU provides bounded accelerator accumulation for FSDP2 CPU gradients. Its published end-to-end offload results include changes to optimizers and clipping as well as gradient accumulation. [Downstream feature, !808](https://gitcode.com/cann/torchtitan-npu/pull/808)

### How we teach this

Describe the option under FSDP2 CPU offload in terms of the add's execution device, the CPU gradient's lifetime and the workspace budget. Show a training example with two synchronized backwards before one optimizer step.

### Unresolved questions

Should selection belong to the offload policy or to a backend implementation? Should users set one workspace budget per device? What evidence on host blocking, transfer bandwidth and end-to-end throughput would justify enabling this mode on a given backend?

### Resolution

Open for maintainer discussion.
