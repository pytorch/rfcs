# RFC-0062: SDPA Internal FP32 Output for BF16/FP16 Backward

**Authors:**
* @tmm77

## **Summary**

Flash and Memory-Efficient Scaled Dot-Product Attention (SDPA) backward implementations compute $\Delta = \text{rowsum}(dO \circ O)$ from the forward output $O$. When $Q, K, V$ are `bf16` or `fp16` and $O$ is rounded to `bf16`/`fp16` at the end of forward, rounding $O$ before computing $\Delta$ introduces a systematic bias in $dQ$ and $dK$ (e.g., [ROCm/aotriton#253](https://github.com/ROCm/aotriton/issues/253); see also the FlexAttention counterpart [pytorch/pytorch#208628](https://github.com/pytorch/pytorch/pull/208628)).

This RFC proposes a **platform-neutral** PyTorch SDPA API and autograd mechanism that allows any SDPA backend supporting `fp32` output accumulation for `bf16`/`fp16` inputs to keep an internal `fp32` output for backward when autograd requires gradients, without requiring callers to opt into an `out_dtype` flag or change downstream dtypes, while leaving `no_grad` inference untouched:

* **Platform-neutral backend capability query:** SDPA dispatch queries whether the selected backend supports internal `fp32` output for the current call (`sdp::backend_supports_fp32_out(backend, params)`). Backends that do not support it return `false` and keep today's path unchanged.
* **When autograd needs the backward** (grad is enabled and inputs require grad, i.e., `should_compute_logsumexp(...)` is true) **and the backend supports `fp32` output:** allocate an internal `fp32` output buffer for forward, return `out_fp32.to(query.dtype)` to the caller, and save `out_fp32` for backward.
* **When grad is not required (inference):** keep today's `bf16`/`fp16` output path unchanged — zero extra memory and zero extra forward cost on all platforms.
* **Platform-neutral `dO` dtype contract in backward:** if `grad_out` arrives in `fp32` while `query` is `bf16`/`fp16`, the backward accepts it (backends that natively consume `fp32` `dO` may do so; backends whose kernels require `dO` in `query.dtype` cast `grad_out` to `query.dtype` before kernel launch).

The first concrete backend to opt into this interface will be ROCm AOTriton `>= 0.16b` (via merged [ROCm/aotriton#299](https://github.com/ROCm/aotriton/pull/299)), with CUDA, cuDNN, XPU, and CPU able to adopt the same interface independently without further API changes.

## **Motivation**

1. **Numerical correctness without footguns for `bf16`/`fp16` training.**
   The FlexAttention counterpart ([pytorch/pytorch#208628](https://github.com/pytorch/pytorch/pull/208628)) exposed an opt-in `out_dtype=torch.float32`. For standard `F.scaled_dot_product_attention` training workloads, requiring every caller to opt in—or reason about autocast vs. attention backward precision—is a footgun: a user who requests `bf16` SDPA expects both forward and backward to be numerically unbiased without opting into a separate flag.
2. **Why this belongs in PyTorch's platform-neutral SDPA / autograd layer.**
   Attention kernel libraries only see the tensors they are handed and cannot tell a training call from an inference call. Widening `Out` unconditionally on every `bf16` call would penalize inference time and memory. Only PyTorch's SDPA / autograd layer knows whether a backward pass will run and can pay the `fp32` buffer cost exclusively on the grad path while still returning `query.dtype` to the caller.
3. **Why the API must be platform-neutral.**
   The $\Delta = \text{rowsum}(dO \circ O)$ rounding bias is a property of Flash/Memory-Efficient Attention's mathematical formulation, not a single hardware vendor. Defining a generic ATen / autograd contract with a backend capability hook avoids platform-specific ATen ops and allows any backend (ROCm AOTriton, CUDA FlashAttention, cuDNN, XPU, CPU, or out-of-tree backends) to opt in cleanly.
4. **Why this cannot be fixed natively in `bf16`.**
   The bias comes from rounding $O$ to `bf16` before the $\Delta$ row sum; no `bf16` rounding of the accumulator preserves the precision the backward needs. The unrounded `fp32` $O$ must be retained until backward preprocess runs.

## **Proposed Implementation**

### 1. Platform-neutral backend capability hook

In `aten/src/ATen/native/transformers/sdp_utils_cpp.h` (or `attention.cpp`), define a generic capability query:

```cpp
bool backend_supports_fp32_out(SDPBackend backend, const sdp::sdp_params& params);
```

* Default implementation returns `false` for backends that have not opted in (preserving existing behavior on CUDA, cuDNN, XPU, CPU, and older AOTriton builds).
* Backends opt in by returning `true` when the runtime/compile-time kernel library supports `fp32` `Out` for `bf16`/`fp16` inputs.

### 2. Platform-neutral ATen ops & autograd plumbing (Option A — dedicated internal ATen ops)

To keep existing `_scaled_dot_product_flash_attention` and `_scaled_dot_product_efficient_attention` schemas backward-compatible across all backends:

* Add platform-neutral internal ops in `aten/src/ATen/native/native_functions.yaml`:
  * `_scaled_dot_product_flash_attention_fp32_output` (returns `out` in `query.dtype` plus `out_fp32` in `at::kFloat` for backward).
  * `_scaled_dot_product_efficient_attention_fp32_output` (returns `out` in `query.dtype` plus `out_fp32` in `at::kFloat` for backward).
* Add corresponding derivative entries in `tools/autograd/derivatives.yaml` that pass `out_fp32` as `out` to `_scaled_dot_product_flash_attention_backward` / `_scaled_dot_product_efficient_attention_backward`, while returning `output` in `query.dtype` to the caller.
* Register meta functions in `torch/_meta_registrations.py` for both new ops.
* In `aten/src/ATen/native/transformers/attention.cpp` (platform-neutral dispatch, no `#ifdef USE_ROCM`):
  * When `query.dtype()` is `bf16` or `fp16`, `should_compute_logsumexp(...)` is true (grad needed), and `backend_supports_fp32_out(backend, params)` is true, dispatch to the `_fp32_output` op.
  * Otherwise (inference, non-`bf16`/`fp16`, or backend without `fp32` `Out` support), dispatch to the existing op unchanged.
* If a `_fp32_output` op is invoked directly on a backend that does not implement native `fp32` `Out` accumulation, it falls back cleanly to the existing op and casts `out.to(at::kFloat)` so the contract remains valid on all devices.

*(Note: PyTorch's FC window policy for `native_functions.yaml` applies if Python frontend code calls the new ops directly; if dispatch remains purely in C++ `attention.cpp`, confirm during RFC review whether a two-PR split is still required or whether an alternative autograd-only plumbing is preferred.)*

### 3. Backward dtype contract

In `_scaled_dot_product_flash_attention_backward` and `_scaled_dot_product_efficient_attention_backward`:

* Allow `out.dtype() == at::kFloat` when `query.dtype()` is `bf16`/`fp16` and the active backend supports `fp32` `Out`.
* Allow `grad_out.dtype() == at::kFloat` when `query.dtype()` is `bf16`/`fp16`: backends that natively consume `fp32` `grad_out` may pass it through, and backends whose kernels require `grad_out` in `query.dtype()` cast `grad_out = grad_out.to(query.dtype())` before kernel launch.

### 4. First backend implementation: ROCm AOTriton (`>= 0.16b`)

Gated on PyTorch's AOTriton pin being bumped to **`0.16b`** (which includes merged [ROCm/aotriton#299](https://github.com/ROCm/aotriton/pull/299)):

* `backend_supports_fp32_out(...)` returns `true` for AOTriton Flash and Memory-Efficient backends when `aotriton::v3::flash::attn_fwd_params::kVersion >= 6 && aotriton::v3::flash::attn_bwd_params::kVersion >= 9`.
* Forward passes an `at::kFloat` `Out` buffer to `aotriton::v3::flash::attn_fwd`, returns `out_fp32.to(query.dtype())`, and saves `out_fp32`.
* Backward passes `out_fp32` to `aotriton::v3::flash::attn_bwd` and casts `fp32` `grad_out` to `query.dtype()`.

An initial prototype of this design was validated on MI350X (`gfx950`) against [ROCm/aotriton#299](https://github.com/ROCm/aotriton/pull/299) (see closed draft [pytorch/pytorch#210111](https://github.com/pytorch/pytorch/pull/210111)):
* Both `FLASH_ATTENTION` and `EFFICIENT_ATTENTION` backends, `bf16` and `fp16`, sequence lengths `128`, `512`, and `2048`, causal on/off, plus attention bias.
* Forward output returned to the caller remained in `bf16`/`fp16`.
* Backward gradients (`dQ`, `dK`, `dV`) at sequence lengths `128` and `512` matched a `float64` reference.
* Passing an `fp32` `grad_out` into backward produced bitwise-identical gradients to casting `grad_out` to `query.dtype` first.

## **Metrics**

* **Numerical accuracy:** Elimination of the $\Delta$ rounding bias in `dQ` and `dK` for `bf16`/`fp16` SDPA training (verified against `float64` reference and the [ROCm/aotriton#253](https://github.com/ROCm/aotriton/issues/253) witness).
* **Forward & backward latency:** Measured across `bf16`/`fp16`, sequence lengths `128`–`2048`, with causal masking, attention bias, and dropout on supported backends (starting with MI350X/MI355X).
* **Peak memory:** `2×` size of the saved `O` tensor on `bf16`/`fp16` layers that require grad on opted-in backends; `0` overhead on inference (`no_grad`) and on backends that do not opt in.

## **Drawbacks**

* **Memory on the grad path:** Saving `out_fp32` instead of `bf16`/`fp16` `out` increases saved-output memory by `2×` for `bf16`/`fp16` SDPA calls that require grad on opted-in backends. Inference is unaffected.
* **Kernel routing / speed on the grad path:** Forward writes an `fp32` tile instead of `bf16`/`fp16` when grad is enabled, and backend-specific fast paths may initially lag (e.g., AOTriton currently routes `fp32` `Out` backward to `triton_split` until FlyDSL `fp32` `Out` support lands).
* **Schema / maintenance cost:** Adding two internal `_fp32_output` ATen ops expands `native_functions.yaml`, `derivatives.yaml`, and `_meta_registrations.py`, and must respect PyTorch's FC window policy.

## **Alternatives**

1. **Opt-in `out_dtype=torch.float32` flag (FlexAttention style):**
   * *Pros:* Zero surprise memory/speed cost for existing training scripts.
   * *Cons:* Leaves default `bf16` SDPA training numerically biased; forces users to know about and opt into an implementation detail to avoid silent gradient bias.
2. **Backend-agnostic policy toggle (e.g., `torch.backends.sdp` / context manager):**
   * *Pros:* Lets memory-constrained users opt out (or opt in) in a platform-neutral way.
   * *Cons:* Could be combined with a default-on policy as an escape hatch, whereas an opt-in-only toggle has the same footgun drawback as Alternative 1.
3. **Modify existing `_scaled_dot_product_*_attention` ops in-place (optional flag or extra return):**
   * *Pros:* Avoids adding two new ATen op names.
   * *Cons:* Changing return tuple arity breaks BC/FC for any caller or compiler pass (`torch.compile` / AOTAutograd / ONNX / export) expecting the existing tuple shape.
4. **Do nothing in PyTorch:**
   * *Cons:* Backend `fp32` `Out` support (such as [ROCm/aotriton#299](https://github.com/ROCm/aotriton/pull/299)) remains unused by PyTorch SDPA, and `bf16` SDPA training continues to exhibit the $\Delta$ bias.

## **Prior Art**

* **FlexAttention `out_dtype` ([pytorch/pytorch#208628](https://github.com/pytorch/pytorch/pull/208628)):** Uses the same underlying idea (keeping `O` in `fp32` so backward $\Delta$ is unbiased), exposed via an explicit `out_dtype=torch.float32` argument.
* **AOTriton `fp32` `Out` ([ROCm/aotriton#299](https://github.com/ROCm/aotriton/pull/299)):** Provides the first backend kernel mechanism selected by `Out`'s dtype without duplicating Triton kernels or tuning databases.

## **How we teach this**

* No new user-facing API or flag is required if enabled automatically on the grad path; standard `F.scaled_dot_product_attention` usage in `bf16`/`fp16` training works as expected.
* Release notes and SDPA documentation should describe the internal `fp32` output mechanism for `bf16`/`fp16` backward, which backends enable it, the `2×` saved-output memory tradeoff on the grad path, and any opt-out toggle if one is added during RFC review.

## **Unresolved questions**

1. **Default-on vs. opt-in / opt-out toggle:** Should internal `fp32` output be default-on for `bf16`/`fp16` SDPA training on supporting backends (with or without a platform-neutral opt-out toggle for memory-constrained workloads), or opt-in?
2. **ATen schema & `torch.compile` interaction:** Are two new platform-neutral internal `_fp32_output` ATen ops the right plumbing, or is there a preferred autograd / Inductor / AOTAutograd-friendly pattern that avoids adding new `native_functions.yaml` entries?
3. **Benchmarks before merge:** Full forward/backward latency and memory numbers across seqlen `128`–`2048` (causal, bias, dropout) on the initial opting-in backend (MI350X/MI355X) should be attached before the implementation PR lands.
4. **Out of scope for this RFC:**
   * Bumping PyTorch's AOTriton pin to `0.16b` (prerequisite for the first backend implementation).
   * Implementing `fp32` `Out` kernels inside individual backends (e.g., CUDA FlashAttention, cuDNN, or AOTriton FlyDSL).

## Resolution

*Pending RFC discussion.*
