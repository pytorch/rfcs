# External Triton Templates (`torch.library.fusible_store`)

Author:

* Joshua James Venter (@jjvraw)

## **Summary**

Support for epilogue fusion into user-defined Triton kernels was recently added (#173662). Fusion is limited to (1) user kernels with a single output, allocated as an uninitialised (torch.empty) tensor, and (2) a single unary pointwise epilogue. Consequently, many of the fusions supported by vLLM, for instance (some of which are evaluated in this RFC), fall outside these conditions, as their epilogues perform reductions, read additional inputs, or write additional outputs.

Supporting such epilogues requires recovering the user kernel's tiling information for both fusion legality and epilogue codegen. This RFC proposes `torch.library.fusible_store`, with a function signature based on `tl.make_tensor_descriptor`, which implicitly declares the required tiling information when used in place of `tl.store`. This enables user kernels to serve as external Triton templates, retaining explicit control over the base kernel's schedule while allowing Inductor to reason about epilogue fusion. The aim is to reduce fusion barriers and, in turn, the number of fused kernel variants that need to be maintained.

## **Motivation**
Variations in model architectures and quantisation schemes across open-weight LLMs result in different fusion opportunities involving the same base kernels. For example, vLLM maintains a catalogue of fused kernels and custom fusion passes to support such compositions, with coverage varying across quantisation schemes and hardware platforms (fusion matrix).

Where these compositions are amenable to epilogue fusion, and Triton is suitable for implementing the base kernel, Inductor could instead generate the fused variants, retaining user control over the base kernel’s implementation and schedule. We evaluate this approach for block-wise FP8 GEMM, RMSNorm and SiLU-and-mul with various quantisation epilogues. In total, this results in 14 fused kernel variants generated from three base kernels.

## **Proposed Implementation**
> The main design decisions most relevant to review is described below. See a draft PR ([#209379](https://github.com/pytorch/pytorch/pull/209379)) for the full implementation.

Generating indexing expressions for additional loads and stores, and reasoning about the legality of reductions, requires information about the user kernel’s output tiling. This RFC proposes torch.library.fusible_store as a substitute for tl.store through which the user declares the output tiling:

```python
import triton
import triton.language as tl
from torch.library import fusible_store


@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    acc = ...  # [BLOCK_M, BLOCK_N] tile of A @ B

    fusible_store(
      c_ptr,
      shape=[M, N],
      strides=[N, 1],
      block_shape=[BLOCK_M, BLOCK_N],
      offsets=[pid_m * BLOCK_M, pid_n * BLOCK_N],
      value=acc,
    )
```
The signature of `fusible_store` is based on [`tl.make_tensor_descriptor`](https://triton-lang.org/main/python-api/generated/triton.language.make_tensor_descriptor.html#example) and `tl.make_block_ptr`.

In the fused kernel, each range tree's block size (`{prefix}BLOCK`), number of elements (`{prefix}numel`) and offset (`{prefix}offset`) are taken from the declared tile in `fusible_store`, rather than from the kernel's launch config and program ID. Specifically, we generate aliases to these declared variable names. For example, for the matmul above with a bias and ReLU epilogue, `torch.relu(matmul(a, b) + bias)`, the fusible_store call is replaced by:

```python
YBLOCK: tl.constexpr = BLOCK_M
ynumel = M
yoffset = pid_m * BLOCK_M
yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
ymask = yindex < ynumel
XBLOCK: tl.constexpr = BLOCK_N
xnumel = N
xoffset = pid_n * BLOCK_N
xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
xmask = xindex < xnumel
x1 = xindex
y0 = yindex
tmp0 = tl.reshape((acc).to(tl.float32), [YBLOCK, XBLOCK])
tmp1 = tl.load(_fused_in_ptr0 + (x1), xmask, eviction_policy='evict_last')
tmp2 = tmp0 + tmp1
tmp3 = tl.full([1, 1], 0, tl.int32)
tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
tl.store(c_ptr + (x1 + 256*y0), tmp4, xmask & ymask)
```
The epilogue’s loads of the kernel’s output are replaced with the originally stored value (acc), cast to the output’s dtype. Additional inputs are appended to the function signature, prefixed by _fused_in_ptr. Additional outputs are handled similarly (_fused_out_ptr).

The range trees in this listing, `y` over the tile's rows and `x` over its columns, follow from the _tiling_, which is derived from the declared tile rather than from Inductor's heuristics. A pointwise epilogue is tiled as the output, `{y: m, x: n}`, or `{x: numel}` for a 1D tile, and its loads and stores, such as the bias load above, are indexed against these range trees as usual.

An epilogue containing reductions over ranges of `g` consecutive elements along the last dimension, such as QK normalisation or dynamic quantisation, adds an `r0_` range tree of `g` elements: `{x: numel // g, r0_: g}`, or `{y: m, x: n // g, r0_: g}` for a 2D tile with several ranges per row, since its ranges are contiguous only within a row. We enforce that each range fits within a single tile, so that it is computed as a persistent reduction. 

In the fused kernel, `R0_BLOCK` is then `g`, and the aliases of the last dimension's range tree are divided by `g`, e.g. `XBLOCK = BLOCK_N // g` and `xoffset = (pid_n * BLOCK_N) // g`. The stored value is reshaped to match, as shown in the figure below. When each range is a full row, no reshape is needed. Since the reshape preserves the tile's row-major order, the stored value lines up with the range trees.

<p align="center">
<img src="RFC-0053-assets/reduction-layouts.svg" width="90%">
</p>

The `fusible_store` call is replaced by a `tl.store` of its value, followed by the epilogue's loads, computation and stores. A store is kept only if its buffer has consumers outside the fused kernel or is a graph output. The user kernel's output is removed during scheduling when all of its consumers are fused into the epilogue, so its store is never generated. Intermediate epilogue buffers are removed at the end of epilogue codegen, and their stores are dropped when the kernel is rendered.

This is closer to Inductor's template epilogue fusion than the upstream epilogue fusion into user-defined Triton kernels, which substitutes only the value argument of the user's `tl.store`. That limits the epilogue to a single output and requires it to be the sole consumer of the user kernel's output. Neither restriction applies here. For example, values stored for the backward pass during training or needed for residual connections no longer prevent fusion.

For fusion to be legal, the user kernel must:
- write a single output through a single `fusible_store` call;  
- allocate its output with `torch.empty`; 
- must not use dynamic shapes.

The epilogue:
- must be compatible with the derived tiling, as checked by `tiling_is_compatible`; 
- for pointwise nodes, reads the kernel's output at the index it writes (`write.MemoryDep == read.MemoryDep`); 
- for reductions, reduces the whole output tensor over ranges of `g` consecutive elements along its last dimension, none of which overlap the end of a row; 
- for reductions, fits each range within a single tile under every autotuning config, with `g` a power of 2 when the stored value is reshaped (required for `tl.arange` during codegen).

The declared shape and strides must also match the layout of the output tensor. This is not validated. The declaration is treated as a contract with the user, and a mismatch may produce incorrect results when fused.

## **Evaluation**

We measure the speed-up against Inductor without the extension, which primarily reflects the benefit of fusion. We evaluate three user kernels: (1) Unsloth's RMSNorm, (2) Liger Kernel's SiLU-and-multiply and (3) vLLM's block-FP8 (W8A8) GEMM, each adapted to store through `fusible_store`. These are evaluated with various epilogues, amounting to 14 fused variants.

All reported runtimes are medians of three runs on an RTX 4090 with clocks locked at 2550 MHz (SM) and 10501 MHz (memory), timed using CUDA graphs over rotated operands. The benchmark code and full sweeps are available at TODO.

#### Block-FP8 GEMM

The GEMM multiplies tensors of shape `(M, K)` and `(K, N)`. Each reported speed-up is the median over the applicable projection dimensions `(N, K)` of Llama-3.1-8B, Qwen2.5-72B, Qwen3-8B and GLM-4.6.

| Epilogue | M=1 | M=16 | M=128 | M=1024 | M=4096 |
|---|---:|---:|---:|---:|---:|
| Bias | 1.01 | 1.02 | 1.04 | 1.05 | 1.10 |
| Residual | 1.02 | 1.01 | 1.02 | 1.02 | 1.04 |
| QK-norm | 1.04 | 1.04 | 1.07 | 1.08 | 1.09 |
| QK-norm and bias | 1.03 | 1.04 | 1.08 | 1.12 | 1.20 |

#### RMSNorm and SiLU-and-multiply

Both kernels write an output of shape `(M, N)`, where M is the number of tokens. Each reported speed-up is the median over N = 4096, 5120 and 8192 for RMSNorm, and N = 12288, 14336 and 29568 for SiLU-and-multiply. The shapes are taken from Llama-3.1-8B, Qwen3-8B, Qwen2.5-72B and GLM-4.6.


| Kernel | Epilogue | M=1 | M=16 | M=128 | M=1024 | M=8192 |
|---|---|---:|---:|---:|---:|---:|
| RMSNorm | FP8, per tensor | 1.22 | 1.34 | 1.26 | 1.11 | 2.22 |
| | FP8, per token | 1.46 | 1.50 | 1.31 | 1.18 | 2.21 |
| | INT8, per token | 1.44 | 1.48 | 1.29 | 1.20 | 2.20 |
| | FP8, per group of 128 | 1.25 | 1.45 | 1.29 | 1.29 | 2.07 |
| | Gated | 1.14 | 1.18 | 1.29 | 1.06 | 1.67 |
| | Gated, FP8 per group of 128 | 1.01 | 1.18 | 1.33 | 1.27 | 1.67 |
| SiLU-and-multiply | FP8, per tensor | 1.19 | 1.24 | 1.13 | 1.18 | 1.77 |
| | FP8, per token | -- | --| -- | 1.10 | 1.76 |
| | INT8, per token | -- | -- | -- | 1.10 | 1.76 |
| | FP8, per group of 128 | 1.00 | 1.21 | 1.15 | 1.22 | 1.75 |

The per-token SiLU-and-multiply epilogues do not fuse for M ≤ 128, because Inductor splits the reduction at these sizes. The larger speed-ups at M=8192 occur where the unfused intermediate no longer fits in L2.

#### Decoder Layers

Speed-up of two consecutive decoder layers with block-FP8 projections and the RMSNorm and SiLU-and-multiply kernels above, with the extension over without.

| Model | M=16 | M=128 | M=1024 | M=8192 |
|---|---:|---:|---:|---:|
| Qwen3-8B | 1.02 | 1.04 | 1.04 | 1.07 |
| GLM-4.6 (dense layer) | 1.02 | 1.04 | 1.05 | 1.06 |

## **Discussion**

#### Static Analysis

In [#179149](https://github.com/pytorch/pytorch/pull/179149), I explored recovering a user kernel's store index expressions through static analysis of its TTIR. This requires handling all TTIR operations that may occur in index computations and keeping these handlers up to date with Triton. It is also unclear how to reconcile the recovered expressions (consider, for example, nested floor divisions and modulo operations of a supergrouped GEMM) with Inductor's range trees for index codegen. This may require additional codegen infrastructure, further increasing the maintenance burden.

An explicit contract may also be preferable. Users write custom kernels for control, so fusing into one should arguably be intentional. `fusible_store` makes this choice per kernel, and its arguments follow Triton’s `tl.make_tensor_descriptor`.

#### Implementation / Maintenance Cost

Excluding tests, the implementation ([#209379](https://github.com/pytorch/pytorch/pull/209379)) adds roughly 420 lines net to `torch/` (+720, -300), mostly in the scheduler and Triton codegen. Epilogues are generated with the existing Triton codegen, parameterised by the declared tile, so no new indexing or reduction codegen is needed. It replaces the existing epilogue fusion for user-defined Triton kernels ([#173662](https://github.com/pytorch/pytorch/pull/173662)).

I am happy to continue developing the implementation, assist with its maintenance, and address bugs as they arise.

#### External Templates
Fundamentally, `fusible_store` abstracts away the need to modify the backend by letting users define their own Triton templates, as those Inductor uses internally.

#### Limitations and Future Work

The current implementation could be extended to support the following:

- **User kernels with multiple outputs:** Since `fusible_store` explicitly identifies the mutable buffer, extending epilogue fusion to multiple outputs should require little additional analysis. This is particularly relevant for backward kernels.
- **Non-empty output tensors:** The declared tiling information could be used to represent user kernel writes as `MemoryDep`s rather than `StarDep`s, potentially removing the `torch.empty` requirement.
- **Prologue fusion:** Similarly, an analogous `fusible_load` could allow user kernel reads to be represented as `MemoryDep`s, enabling Inductor to reason about prologue fusion.
- **Dynamic shapes:** Fusion under dynamic shapes has not yet been investigated.

## **How we teach this**
The interface follows Triton's `tl.make_tensor_descriptor`. PyTorch's documentation on user-defined Triton kernels could be extended with an example of replacing `tl.store` with `fusible_store`, explaining the associated contract and supported epilogues.

#### Tracking issue
[#209380](https://github.com/pytorch/pytorch/issues/209380)
