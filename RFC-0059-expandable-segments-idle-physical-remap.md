# Reusing idle physical pages through a second mapping (`expandable_segments_idle_remap`)

**Authors:**

- @Stevennnn

## **Summary**

- Building on `expandable_segments:True`, this proposal introduces a scheme based on remapping physical pages that further improves memory utilization (memory requested by tensors / memory cached by the memory pool). It is enabled with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,expandable_segments_idle_remap:True`.
- To evaluate the scheme, we built a test set of 11 workloads covering Kimi K3, Llama, DeepSeek and Qwen models, in both dynamic and static mode (see [allocperf](https://github.com/Stevennnn/allocperf)). Each workload consists of the malloc/free sequence from 10 iterations of the model, with no device-side operator execution, so peak cached memory and memory-pool performance can be validated quickly on a single device.
- On the [allocperf](https://github.com/Stevennnn/allocperf) test set, enabling the scheme raises memory utilization from 96.3% to 99.2% on average, a gain of 2.9 percentage points, and by up to 10 percentage points on the workload that benefits the most. The cost is a 7.6% average increase in per-step time in the steady state (step 4+).
- This document describes the main idea of the scheme, the mechanisms that keep allocation correct, and the mechanisms that keep it fast.
- The main idea is that, under `expandable_segments:True`, when no free block satisfies a request, the allocator first gathers idle physical pages, reserves a contiguous range of VA that is exactly large enough with `cuMemAddressReserve` (**called an alias segment; the original VA range is called the base segment**), and maps those pages into it with a second `cuMemMap` **without calling `cuMemUnmap`** on their existing mapping. When idle pages are insufficient, newly allocated pages are mapped into a base segment first and then into the alias segment. No stream synchronization is needed.

![Overview of the scheme](./RFC-0059-assets/remap_diagram.svg)

## **Motivation**

`expandable_segments:True` reserves a large range of virtual address space up front and then requests and maps physical pages on demand. Free blocks that are adjacent in virtual address space can be merged, which already solves most of the fragmentation problem in the memory pool.

An allocation still has to fit in one contiguous range of virtual addresses, however, and merging only happens between free blocks that are adjacent in virtual address space. A free block that is wedged between live allocations therefore cannot be combined with other free blocks: its physical page is idle, but it cannot contribute to the contiguous range a large allocation needs. When no mapped free block can satisfy a request, the allocator has to request new physical pages, and the scattered free blocks keep occupying device memory.

The result is lower memory utilization. When a model needs an amount of memory close to the total memory of the device, the allocator runs into a stream synchronization and a memory reclaim even though enough idle physical memory exists, because a contiguous range cannot be found. This hurts model performance.

## **Proposed Implementation**

### Terminology

| Term | Meaning |
| --- | --- |
| **Physical page** | The unit of physical memory the PyTorch memory pool requests each time. It is currently 20 MB. |
| **Base segment** | The large VA range that the existing implementation reserves for each stream. Its size is 1.125 times the total memory of the device. |
| **Block** | The basic unit in which the memory pool manages VA: a contiguous VA range that is either allocated or free. Blocks are carved out of free blocks on allocation (split) and merged with adjacent free blocks on free (merge). Blocks in the same segment form a linked list ordered by address. Blocks and physical pages are in a many-to-many relationship: a block can span several physical pages, and it can also cover only part of one page (for example, the first 5 MiB of a 20 MB page). |
| **Alias segment** | \[New\] A contiguous VA range that this feature reserves for a request and marks as an alias segment. Its size is the request size rounded up to a whole number of physical pages. A segment can hold several blocks, and blocks in it can be split. It is a **"pure alias segment"**: every physical page it maps is also mapped into a base segment, so it has no private physical pages. Its pages are either idle pages gathered from base segments or pages that were mapped into a base segment first and then into the alias segment. |
| **Occupied** | A physical page is occupied when any block mapped to it is allocated. |
| **Ledger** | \[New\] Records which segments a physical page is mapped into, and at which index in each segment. |
| **Active segment** | \[New\] Recorded in the ledger. It is the VA segment in which a block mapped to the physical page is currently allocated. At any moment a physical page has at most one active segment. When a page's active segment is S, only S may allocate from the page; all other segments treat the entire page as occupied, regardless of page-relative offset.|

### Mechanisms that keep allocation correct

One physical page is mapped into a base segment and possibly several alias segments, so several blocks can be mapped to the same physical page. Blocks are split and merged as they are allocated and freed. Correctness requires that, at any offset within one physical page, at most one block mapped to it is allocated at a time. This feature deliberately enforces a stronger, page-level rule: when a physical page has active segment S, only S may allocate from that page, and every other segment treats the whole page as occupied, regardless of its page-relative offset. This rule is a design choice of the allocator, not a hardware constraint. The following lists the ways this can go wrong and how the design prevents each of them.

![Examples of allocation errors to avoid](./RFC-0059-assets/mistakes_avoid.svg)

#### Of several free blocks mapped to the same offset of one physical page, at most one may be allocated at a time

In figure (a), a physical page is mapped into both the base segment and alias segment 1, and malloc1 has been served from alias segment 1. The new malloc2 must be refused. In figure (b), malloc1 is allocated, and the block for the new malloc2 is mapped to the same physical page, but it covers a different offset within that page, so it may be allocated. The following mechanisms handle both cases.

(1) A ledger is added. It records every VA segment that a physical page is mapped into (segments, not blocks) and the active segment. There is one ledger per memory pool. Its core data structures are:

```cpp
// Where a physical page sits in one segment
struct AliasMapPoint {
  ExpandableSegment* seg;   // the segment
  size_t index;             // page index within that segment
};

// Ledger entry: all mappings of one physical page, and the segment it is
// currently allocated in
struct PhysicalHandleLedger {
  c10::SmallVector<AliasMapPoint, 4> points;  // every segment it is mapped into
  ExpandableSegment* active = nullptr;        // active segment; nullptr means the whole page is idle
};

// Ledger: physical page handle -> entry, kept on the BlockPool
ska::flat_hash_map<PhysicalHandleKey, PhysicalHandleLedger> aliased_handles_;
```

(2) The active segment is set and cleared under different conditions:

- **Set:** When a block is allocated, the active segment of every physical page the block **touches** is set to the segment the block belongs to. Any overlap counts; the block does not have to cover the whole page. A block often covers only part of a page. If the active segment were set only when a block covers the whole page, the rest of the page could be handed out by another segment as if it were free, and two allocations would write to the same page.
- **Clear:** After a block is freed and merged with adjacent free blocks, the active segment of a physical page is cleared only when the merged free block **completely contains** that page. The page is then idle, meaning that the segment no longer has any live allocation on it. Clearing happens **after** merging, because a block that covers only part of a page is not completely contained in a free block until it has been merged.
- The point of this design is to **merge first and clear afterwards**. Instead of a reference count on the physical page (incremented when one of its blocks is allocated and decremented when it is freed), the allocator checks whether the page is completely contained in the merged free block.
- One constraint must hold strictly: adjacent free, mapped blocks must always be merged, whether they are occupied or not. Otherwise the check above gives the wrong answer. This design guarantees the constraint.

(3) In the best-fit search, once a block of a suitable size is found, the allocator walks every physical page the block is mapped to and looks up the active segment in the ledger. If the active segment is set and points to another segment, the address range of the block that is mapped to that page is **occupied** and the block cannot be allocated as a whole. The allocator looks for a contiguous **unoccupied** range inside the block that is long enough for the request (see "Page-aware splitting"). If there is none, it moves on to the next free block.

#### Two blocks mapped to the same offset of the same physical page must not be merged

In figure (c), each of the two blocks has a piece of virtual address space mapped to the same physical page. Handing the merged block to an operator would cause numerical errors, so such a merge is pointless. Adding a check before every merge would slow merging down, so the design instead makes such a merge impossible:

(1) Every physical page mapped into an alias segment must already be mapped into a base segment. Its pages are either idle pages gathered from base segments or newly requested pages that are mapped into a base segment first.

(2) An alias segment is reserved with its size rounded up from the request size to a whole number of physical pages, and all of its pages are mapped in one go.

This guarantees that a physical page never appears twice within one segment. A physical page can be mapped into two blocks, but those two blocks always belong to different segments, so they are never merged.

#### A physical page with an alias mapping must not be released

A physical page can be mapped into a base segment and an alias segment at the same time. As long as any of its mappings remains, it must not be returned to the driver; it is released only when the last mapping is removed. Otherwise, when a reclaim is triggered by low memory, the page would be released as soon as the mapping on the base segment side is removed, while the alias segment side is still using it.

When idle memory is reclaimed, and at destruction, alias segments are visited first and their idle VA is unmapped.

### Mechanisms that keep it fast

Allocation and freeing follow a regular pattern over the course of training. In the first iterations the cache pool is still growing, so new physical pages are requested and mapped frequently, which is expensive. Later iterations reach a steady state in which no new physical pages are requested and allocation is cheap.

The defining property of the new scheme is that it only adds mappings: it does not unmap the original VA and needs no stream synchronization. While the cache pool is growing, it reduces the number of new physical pages requested, but adds the cost of gathering idle pages and reserving alias segments. Later iterations reach a steady state in which the memory pool always finds a free block and no longer talks to the driver.

This section focuses on allocation time in the steady state. The scheme adds cost to finding a free block and to setting and clearing the active segment of physical pages, so several mechanisms were designed to reduce that cost.

The steady-state malloc and free flows are shown below. Steps marked **[new]** are introduced by this feature; the other steps are the existing implementation.

```mermaid
flowchart TD
    A[malloc] --> B[ best-fit search for a free block]
    B --> C
    subgraph S1["[new] Page-aware splitting"]
        C["Find the smallest unoccupied sub-block that fits the size"]
        C --> D{"Found?"}
        D -->|yes| F["Split off the sub-block"]
        D -->|no| E["Next free block"]
        E --> C
    end
    F --> G["[new] Set the active segment of every physical page the block touches to this segment"]
    G --> H[Return the block]

    O[free] --> P[Mark as free and merge with adjacent free blocks]
    P --> Q["[new] Clear the active segment of every physical page completely contained in the merged free block"]
    Q --> R[Done]

    classDef added fill:#ffe8cc,stroke:#d79b00,stroke-width:2px,color:#000
    classDef addedOutline fill:transparent,stroke:#d79b00,stroke-width:2px,color:#000
    class G,Q added
    class C,D,E,F addedOutline
    style S1 fill:#ffe8cc
```

To evaluate these mechanisms and to compare design options, we extracted the sequence of allocations and frees of several networks, covering Kimi K3, Llama, DeepSeek and Qwen models in both dynamic and static mode (see [allocperf](https://github.com/Stevennnn/allocperf)). Replaying these sequences is enough to run the experiments; the models themselves do not need to run.

1. PyTorch has separate memory pools for small and large allocations. The scheme applies to the large pool only. On the [allocperf](https://github.com/Stevennnn/allocperf) test set, the large pool accounts for 63% of all malloc calls on average.

![Share of the large pool in all malloc calls](./RFC-0059-assets/malloc_breakdown_small_large.drawio.svg)

2. The ledger only records physical pages that have been remapped. On the [allocperf](https://github.com/Stevennnn/allocperf) test set, 33% of physical pages are remapped on average.

![Ratio of remapped physical pages](./RFC-0059-assets/physical_page_remap_ratio.drawio.svg)

3. Setting the active segment before an allocation and clearing it on a free both walk the physical pages of the block. To speed up these walks, an index bitmap of remapped physical pages is added, which reduces the number of ledger lookups. The time decreases by 11.6% on average.

![Speedup from the remapped-page index bitmap](./RFC-0059-assets/remap_bitmap_speedup.drawio.svg)

4. After a free block is found, the allocator has to find the smallest unoccupied sub-block that fits the request. A count of occupied pages is added for this purpose. When a segment has no occupied pages, its free blocks can be allocated directly and the per-page check is skipped. The figure below shows how often the check is skipped; a higher ratio means the mechanism contributes more.

![Ratio of cases where the occupied-page count is zero](./RFC-0059-assets/occupied_pages_zero_ratio.drawio.svg)

5. The search for a free block is done in two passes: base segments first, and alias segments only if the first pass finds nothing.

The reason is that base segments have a large address space and scale better. Allocations served from alias segments leave holes in the base segments, which causes more physical pages to be remapped into alias segments.

The figure below compares the single-pass and two-pass designs. The vertical axis is the increase in steady-state step time of the single-pass design relative to the two-pass design.

![Single pass versus two passes](./RFC-0059-assets/single_pass_vs_two_pass_step_time_increase.drawio.svg)

- single-pass: the search for a free block does not distinguish between alias segments and base segments
- two-pass: the search for a free block looks in base segments first, then in alias segments
- step4+ time: average malloc time is measured from the 4th step onwards
- alias segments: number of alias segments created

### Other functional design

#### 1. When to remap: `r₂ < r₁`

The trigger is not "the fraction of holes exceeds a threshold". It is a comparison of which of two options requests fewer new physical pages: **does remapping call `cuMemCreate` fewer times than the existing behavior?** Remapping is done only when it requests fewer pages, so the trigger needs no threshold.

When a free `block` does not satisfy the required size, there are two options:

- **Existing behavior:** extend the mapping on top of existing free blocks. The adjacent free blocks can be reused as they are. Let the number of new pages that must be requested be `r₁`.
- **Remapping:** gather scattered idle physical pages. If their total size does not satisfy the required size, additionally request new physical pages. Let the number of new pages that must be requested be `r₂`.

The adjacent free blocks can be gathered as well, so `r₁ ≥ r₂` always holds and remapping never requests more physical pages than the existing behavior. If the adjacent free blocks already cover the whole request, no new physical page is needed and no remapping is done.

#### 2. Page-aware splitting

Occupation is decided per physical page, so a free block may be occupied on only some of its pages. When such a block is encountered, it is not skipped as a whole. The allocator looks inside the block for a contiguous unoccupied range that is long enough for the request, splits that range out for the allocation, and leaves the rest of the block free. If no long enough unoccupied range exists in the block, the next free block is considered.

#### 3. Allocation ladder

| Step | Source | How it is served | New in this feature |
| --- | --- | --- | --- |
| 1 | A mapped free block in a base segment | best-fit search for a free block | No (page-aware splitting is added) |
| 2 | A mapped free block in an alias segment | Same search, in a **separate pass after step 1** | Yes (the search is split into two passes) |
| 3 | Growable VA (more mapping in a base segment) | More mapping on the unmapped VA of a base segment | No |
| 4 | Create an alias segment and remap into it | Can reduce the number of new physical pages requested | Yes (the core of the feature) |
| 5 | Out of memory for real | Stream synchronization, release, retry | No |

#### 4. Backfilling when idle physical pages run out

When there are not enough idle physical pages to assemble a request, the alias segment is not built for the shortfall alone. The missing physical pages are requested from the driver as usual, but they are first mapped into a base segment and then into the alias segment, where they are used together with the gathered idle pages. As a result, every physical page in an alias segment still has a mapping in a base segment.

#### 5. VA reclamation

Reclamation is triggered when the reservation of VA for a new alias segment fails. It works like the reclaim that runs when a request for physical memory fails: the device is synchronized first, and then every alias segment that is entirely free is released by unmapping its pages and returning its VA. The physical pages are not released; they stay in the base segments.

#### 6. Memory profiling statistics

Under `expandable_segments`, the total amount of mapped physical memory in the memory pool and `reserved_bytes` are both increased by the number of mapped VA bytes when a mapping is created, and decreased by the same amount when it is removed. An alias segment only adds a second mapping and uses no additional device memory, so **neither of these two quantities is increased** for it.

What has to hold here is that **aliasing does not cause double counting**: each physical page is counted once, when it is first mapped into a base segment, and the two quantities do not increase afterwards no matter how many alias VA ranges it is mapped into. With aliasing, the two quantities still equal the total over physical pages, each counted once at its first mapping, exactly as without aliasing.

When idle memory is reclaimed and during destruction, alias-segment mappings are removed first, followed by base-segment mappings. Removing an alias mapping does not decrease either quantity; the decrease happens only when the base-segment mapping is removed. This way, the statistics decrease only when the base-segment mapping is removed, so they are not decreased early while an alias mapping remains and are not decreased twice. If an alias segment still has a live allocation, the corresponding base-segment mapping is not removed yet and the counts do not decrease; after the alias allocation is freed, the mappings are removed in the order described above.

#### 7. Snapshot

Snapshots use a two-layer design. In the display layer, alias blocks are projected by their within-page offsets onto their base-segment addresses and reported with standard block states, so the default memory_viz shows the physical ranges occupied through alias segments instead of holes; this projection is for display only and does not change segment `total_size` or `reserved_bytes`/`allocated_bytes` statistics. In the full-information layer, a separate `alias_segments` channel reports each alias segment's actual VA, reserved size, mapped bytes, active bytes, block states, and corresponding ranges in the base segments, and labels it as a VA view sharing physical pages with the base segment and not counted toward occupancy. In allocation history, an `alias` event at the actual alias address is reported first, followed by the projected standard event carrying the alias address for pairing and tracing. This way, the alias pointer actually handed to the user can be found in the full-information layer, and the default visualization does not falsely report memory growth by counting the same physical page twice.

## **Metrics**

- Memory utilization

![Memory utilization with the feature off and on](./RFC-0059-assets/memory_utilization_off_on_by_use_case.drawio.svg)

- Steady-state step time increases by 7.6% on average, ranging from 3.8% to 12.1% across workloads

![Increase in steady-state step time](./RFC-0059-assets/steady_state_time_increase_by_use_case.drawio.svg)

Here, "step" refers to a time segment of the recorded sequence in the [allocperf](https://github.com/Stevennnn/allocperf) replay workload, divided by model iteration; it is not a step of actual model training. The timing above was measured while replaying the malloc/free sequence on the host side and includes no device-side operator execution.

## **Drawbacks**

- **Not a breaking change.** The feature is off by default. When it is off, the ledger is not created and the new scheme is skipped entirely.
- **Implementation complexity is the main cost.** It introduces a new state, "one physical page with several VA ranges", along with a ledger, a set of occupation rules and page-aware splitting.
- **Known limitation: alias VA has no upper bound.** Up to the address space limit of the driver, nothing prevents entirely free alias VA from being kept, and it may crowd out the address space of other components in the process. Today this VA is released in two ways: reclamation is triggered when a VA reservation fails, and idle memory is released by `empty_cache` or when the allocator runs out of memory.
- Page-granular mutual exclusion leaves some sharing on the table. A physical page can have at most one active segment, and that segment owns the whole page for allocation purposes: if it has any live allocation on the page, every other segment that also maps the page is prevented from allocating any part of it, even at offsets that do not overlap the live allocation. This is stronger than the correctness requirement that no two live blocks overlap at the same physical offset. The cross-segment capacity that this can make unavailable on a page is at most one page minus the bytes live in the owning segment — nearly a whole 20 MiB page when the owner holds only a small allocation. This is not extra device memory: the page is already accounted for once, and the owning segment can still use its unused part. What is lost is the opportunity for another segment to use that part. The restriction lasts until the owning segment has no live allocation on the page and its free blocks merge to cover the page; a small, long-lived allocation can therefore hold the page for a long time. The bound is per page, so across many shared pages the lost capacity can add up.

  We accept this trade-off to keep one active pointer per page and preserve the current fast paths. Allowing different offsets within a page to be active in different segments would require replacing active with offset-granular per-page state, such as an interval set of live page-relative byte ranges or an occupancy bitmap at 2 MiB subpage granularity. The current single active pointer cannot represent that state. Allocation, free/merge, page-aware splitting and the occupied-page fast path would all become offset-aware, page state could contain many live ranges, and both metadata and checking cost would increase. We do not propose that extension here; it is a possible follow-up if page-granular exclusion proves to cost measurable utilization on real workloads.
## **Alternatives**

- Shipping idle_remap as a plugin through CUDAPluggableAllocator. This is not recommended, for two reasons:

1. It loses native observability. `CUDAPluggableAllocator::snapshot()` does not support snapshots, `_record_memory_history()` silently ignores plugin backends, and the VMM calls the plugin makes internally (`cuMemCreate`, `cuMemMap` and so on) are invisible to the profiler. Yet the core of idle_remap is exactly these VA/PA mapping operations, so as a plugin users would be unable to inspect them with `_snapshot()`, memory_viz or allocation history.
2. It forks maintenance. idle_remap is an incremental change to CUDACachingAllocator. A plugin would have to duplicate block management, stream safety, `empty_cache` and statistics, and track upstream changes on its own; merged into the core, it reuses that infrastructure and evolves with PyTorch.

- Mutual exclusion of blocks mapped to the same physical page could also be implemented by removing blocks from the free list. Suppose blockA and blockB are mapped to the same physical page. When blockA is allocated, blockB is removed from the free block list; when blockA is freed, blockB is put back. This option was rejected for performance reasons. Allocating and freeing blockA still requires walking the physical pages of blockA. blockB may not be the only block mapped to those pages, and blockB will very likely have to be split and merged, which takes many list lookups and insertions.

## **Prior Art**

PyTorch expandable_segments is the closest official prior art. It separates VA reservation from physical page allocation and shows that the VMM path works inside a caching allocator. This proposal directly continues it, relaxing "physical page reuse" from "contiguous within a segment" to "holes gathered across segments".

GMLake (ASPLOS '24) also tackles fragmentation with VMM and a caching allocator, and is the closest academic prior art. The difference is the direction of the mechanism. GMLake stitches blocks together: `cuMemMap` combines several non-contiguous pBlocks into one virtually contiguous range for a single large tensor. pPool keeps a strict one-to-one mapping, and sBlock only caches the stitching patterns to avoid VMS overhead. This proposal keeps the original mapping and adds an alias: the mapping of the physical page is left untouched, and a new VA range (the alias segment) is created to map the hole pages into.

[STAlloc](https://github.com/infinigence/STAlloc), a pluggable PyTorch allocator proposed at EuroSys '26, collects allocation traces offline, derives a spatio-temporal allocation plan from them and handles dynamic requests online. It reduces fragmentation by 85.1% on average. STAlloc depends on a prior Trace phase and on assumptions about the regularity of the workload. Users must change their training pipeline to collect the traces, and the Trace itself can run out of memory when memory is extremely tight. It therefore does not cover cases where the allocation pattern cannot be known in advance, where the training pipeline cannot be changed, or where fragmentation is already too severe for the Trace to complete and the allocator still has to step in. We do not adopt STAlloc as the only solution so that fragmentation control is not tied to the prerequisite of "collect first, then plan". The mechanism proposed here does not depend on prior knowledge of the workload and defragments at run time.

PyTorch issue #159164 is an existing idea from the community for remapping VA: record the physical address on free, unmap, and remap on allocation. The difference from this proposal is remapping versus keeping the mapping. The approach in issue #159164 relies on a full unmap/remap cycle, and maintainers questioned its cost for that reason. This proposal does not unmap. It only creates an additional VA mapping on the hole pages, so its cost lies in "creating and reclaiming alias VA" rather than in a "map/unmap cycle".

OS page tables and the rmap model: the ledger in this proposal can be seen as a simplified OS rmap. It records every mapping point of each physical page and uses a reference count to decide when to reclaim (the physical page is released only when the last mapping is removed). "Mapping count" and "deferred reclaim" are standard practice in that model and are not new mechanisms.

Mutual exclusion between views is the part this proposal adds. Multiple mappings in an OS are usually shared memory, and concurrent reads and writes by several mappers are expected behavior. The aliasing in MoonBright (OSDI '26) and in TensorRT-LLM is used for prefix sharing and KV cache sharing, and synchronization is left to the user or to the semantics of the model. This proposal deals with allocation races between different views inside the same allocator: if two allocations point an alias VA at the same physical page at the same time, they corrupt each other's data. The ledger therefore needs an active state field and the occupation rules, and the allocator itself enforces mutual exclusion. The practices above all assume concurrent reads and writes, or rely on user-side synchronization. To our knowledge in which a GPU allocator enforces this exclusion internally.

## **How we teach this**

- **Terminology:** the glossary above is reused. The key point for users is that "the physical pages of an alias segment are shared with the base segment; they are not additional device memory".
- **Documentation:** the semantics and default value of the new key are added to the `PYTORCH_CUDA_ALLOC_CONF` reference, and a new section in the memory management documentation describes when to use the feature (reserved memory much larger than allocated memory), how it differs from the existing within-segment growth, and how alias segments appear in memory reports (they are not counted in reserved).
- **Existing users:** this is an opt-in `PYTORCH_CUDA_ALLOC_CONF` setting. It changes no existing behavior, so the existing documentation does not need to be reorganized. It can be suggested to users who run out of memory or see reserved memory keep growing although the total amount of free memory would be sufficient.

## **Unresolved questions**

**To be resolved during the RFC process:**

- **Should the scheme be merged into the built-in CUDA allocator, or provided as a pluggable allocator?** There are two ways to ship this logic. It can be merged into the built-in CUDA allocator of PyTorch as an extension of `expandable_segments`, or it can be built with `CUDAPluggableAllocator` as a standalone allocator that users plug in themselves. Merging reuses the block management, stream synchronization, memory statistics and snapshot support that the built-in allocator already has, and diagnostic tools such as memory snapshots and allocation history work on alias segments directly. The cost is more code complexity. A plugin is the reverse: it does not affect other users of the built-in allocator, but it has to implement a complete allocator on its own, and memory snapshots and allocation history do not work for plugins, so users cannot use those tools to diagnose memory use in alias segments (see Alternatives). This proposal leans towards merging into the built-in allocator, and we would like reviewers to confirm whether the scheme belongs there.

- **Name and default value of the configuration option.** The scheme adds one option to `PYTORCH_CUDA_ALLOC_CONF`. The reference implementation provisionally calls it `expandable_segments_idle_remap`, with a default of off. It is enabled with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,expandable_segments_idle_remap:True`.

    1. **Is the name appropriate?** `expandable_segments_idle_remap` means "remap idle physical pages".
    2. **Should it be on or off by default?** The scheme changes the assumption that a physical page has only one virtual address, so the preference is to keep it off by default, let users who need it enable it, and decide later whether to turn it on by default once data from real workloads has been collected.

- **How snapshot information is reported.** Memory snapshots (`_snapshot()`) and allocation history (`_record_memory_history()`) are organized by segment: each segment covers a range of virtual address space, and allocation and free events are attributed to a segment by address. An alias segment is a separately reserved range of virtual address space whose physical pages are shared with base segments. If alias segments were reported as ordinary segments, the same physical memory would be counted twice in the snapshot and `reserved_bytes` would be inflated. If they are not reported at all, allocations in alias segments have no segment in the snapshot or the allocation history, and memory visualization tools display those addresses as holes. The reference implementation currently reports alias-segment allocations projected onto their base segments, which reflects how the physical pages are actually occupied. It also emits reporting events whose names start with `alias`; these events are not displayed by visualization tools.

**To be resolved during implementation:**

- **Enable the scheme in CUDA graph private pools.** The reference implementation currently disables it for private pools. The implementation stage needs to handle `cudaMalloc_count` balancing, keep donors within the same pool, avoid device synchronization during VA reclamation in graph capture, avoid delivering alias blocks through the OOM borrow path, and handle checkpoint/restore for alias segments.
- **Remove the blanket disable when IPC handles are enabled.** The reference implementation currently does not enable the scheme while IPC handles are enabled. Later code should remove that restriction and verify `share()` from both base segments and alias segments, as well as import on the receiving process.
- **Cover all peer-access enablement orderings.** Access can already be granted to existing alias segments when a peer is added, but no new alias segments are created after peer access has been enabled. The implementation stage needs to evaluate relaxing that restriction and cover three orderings: alias segments first then peer access, peer access first then new alias segments, and adding a new peer.

**Out of scope for this RFC:**

- Non-expandable allocations.

## Resolution

Pending review.

### Level of Support

Pending review.

#### Additional Context

Pending review.

### Next Steps

Pending review.

#### Tracking issue

To be created.
