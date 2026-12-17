# RFC-0062: ROCm SDPA Internal FP32 Output for BF16/FP16 Backward

**Authors:**
* @tmm77

## **Summary**

On ROCm, AOTriton's Flash and Memory-Efficient SDPA backward computes $\Delta = \text{rowsum}(dO \circ O)$ from the forward output $O$. When $Q, K, V$ are `bf16` or `fp16` and $O$ is stored in `bf16`/`fp16`, rounding $O$ before $\Delta$ introduces a systematic bias in $dQ$ and $dK$ ([ROCm/aotriton#253](https://github.com/ROCm/aotriton/issues/253)).

[ROCm/aotriton#299](https://github.com/ROCm/aotriton/pull/299) (merged; targeting AOTriton `0.16b`, with `attn_fwd_params::kVersion >= 6` and `attn_bwd_params::kVersion >= 9`) adds support in AOTriton for passing an `fp32` `Out` tensor with `bf16`/`fp16` inputs: the forward stores its unrounded `fp32` accumulator directly to `Out`, and `bwd_preprocess` computes $\Delta$ from that unrounded `Out`. Passing a `bf16`/`fp16` `Out` keeps today's behavior.

This RFC proposes a ROCm-only, AOTriton-version-gated wrapper in PyTorch's SDPA path so that `bf16`/`fp16` training gets unbiased backward numerics automatically, without requiring callers to opt into an `out_dtype` flag or change downstream dtypes, while leaving `no_grad` inference completely untouched:

* **When autograd needs the backward** (grad is enabled and inputs require grad, i.e., `should_compute_logsumexp(...)` is true): allocate an internal `fp32` output buffer for AOTriton `attn_fwd`, return `out_fp32.to(query.dtype)` to the caller, and save `out_fp32` for AOTriton `attn_bwd`.
* **When grad is not required (inference):** keep today's `bf16`/`fp16` output path unchanged — zero extra memory and zero extra forward cost.
* **`dO` dtype handling in backward:** if `grad_out` arrives in `fp32` while `query` is `bf16`/`fp16`, cast `grad_out` to `query.dtype` before calling AOTriton `attn_bwd` (which requires `DO` to match `Q`'s dtype and rounds `dO` to `Q`'s dtype in its matmuls anyway).

## **Motivation**

1. **Numerical correctness without footguns for `bf16` training.**
   The FlexAttention counterpart ([pytorch/pytorch#208628](https://github.com/pytorch/pytorch/pull/208628)) exposed an opt-in `out_dtype=torch.float32`. For standard `F.scaled_dot_product_attention` training workloads, requiring every caller to opt in—or reason about autocast vs. attention backward precision—is a footgun: a user who requests `bf16` SDPA expects both forward and backward to be numerically unbiased without opting into a separate flag.
2. **Why this cannot live solely in AOTriton.**
   AOTriton only sees the tensors it is handed and cannot tell a training call from an inference call. Widening `Out` unconditionally on every `bf16` call would penalize inference time and memory. Only PyTorch's SDPA / autograd layer knows whether a backward pass will run and can pay the `fp32` buffer cost exclusively on the grad path while still returning `query.dtype` to the caller.
3. **Why this cannot be fixed natively in `bf16`.**
   $\Delta$ is a row sum of $dO \circ O$. The bias comes from rounding $O$ to `bf16` before that sum; no `bf16` rounding of the accumulator preserves the precision the backward needs. The unrounded `fp32` $O$ must be retained until `bwd_preprocess` runs.

## **Proposed Implementation**

This work is gated on PyTorch's AOTriton pin being bumped to **`0.16b`** (which includes [ROCm/aotriton#299](https://github.com/ROCm/aotriton/pull/299)).

### 1. AOTriton capability guard

In `aten/src/ATen/native/transformers/hip/aotriton_adapter.h`, expose a compile-time capability check:

```cpp
constexpr bool supports_fp32_out() {
  return aotriton::v3::flash::attn_fwd_params::kVersion >= 6 &&
      aotriton::v3::flash::attn_bwd_params::kVersion >= 9;
}
```

When building against an older AOTriton (e.g., `0.15b`), `supports_fp32_out()` is `false` and PyTorch keeps today's behavior.

### 2. Forward & autograd plumbing (Option A — dedicated internal ATen ops)

To keep existing `_scaled_dot_product_flash_attention` and `_scaled_dot_product_efficient_attention` schemas backward-compatible:

* Add internal ops in `aten/src/ATen/native/native_functions.yaml`:
  * `_scaled_dot_product_flash_attention_fp32_output` (returns `out` in `query.dtype` plus `out_fp32` in `at::kFloat` for backward).
  * `_scaled_dot_product_efficient_attention_fp32_output` (returns `out` in `query.dtype` plus `out_fp32` in `at::kFloat` for backward).
* Add corresponding derivative entries in `tools/autograd/derivatives.yaml` that pass `out_fp32` as `out` to `_scaled_dot_product_flash_attention_backward` / `_scaled_dot_product_efficient_attention_backward`, while returning `output` in `query.dtype` to the caller.
* Register meta functions in `torch/_meta_registrations.py` for both new ops.
* In `aten/src/ATen/native/transformers/attention.cpp` under `#ifdef USE_ROCM`:
  * When `query.dtype()` is `bf16` or `fp16` and `should_compute_logsumexp(...)` is true (grad needed) and `supports_fp32_out()` is true, dispatch to the `_fp32_output` op.
  * When grad is not required (`no_grad` / `requires_grad=False`), continue dispatching to the existing op unchanged.

*(Note: PyTorch's FC window policy for `native_functions.yaml` applies if Python frontend code calls the new ops directly; if dispatch remains purely in C++ `attention.cpp`, confirm during RFC review whether a two-PR split is still required or whether an alternative autograd-only plumbing is preferred.)*

### 3. Backward dtype handling

In `aten/src/ATen/native/transformers/cuda/attention_backward.cu` and `aten/src/ATen/native/transformers/hip/flash_attn/aot/mha_all_aot.hip`:

* Allow `out.dtype() == at::kFloat` when `query.dtype()` is `bf16`/`fp16` and `supports_fp32_out()` is true, passing `out` through to `aotriton::v3::flash::attn_bwd`.
* If `grad_out.dtype() == at::kFloat` while `query.dtype()` is `bf16`/`fp16`, cast `grad_out = grad_out.to(query.dtype())` before invoking `aotriton::v3::flash::attn_bwd`.

### 4. Prototype validation

An initial prototype of this design was tested locally on MI350X (`gfx950`) against [ROCm/aotriton#299](https://github.com/ROCm/aotriton/pull/299) (see closed draft [pytorch/pytorch#210111](https://github.com/pytorch/pytorch/pull/210111)):
* Both `FLASH_ATTENTION` and `EFFICIENT_ATTENTION` backends, `bf16` and `fp16`, sequence lengths `128`, `512`, and `2048`, causal on/off, plus attention bias.
* Forward output returned to the caller remained in `bf16`/`fp16`.
* Backward gradients (`dQ`, `dK`, `dV`) at sequence lengths `128` and `512` matched a `float64` reference.
* Passing an `fp32` `grad_out` into backward produced bitwise-identical gradients to casting `grad_out` to `query.dtype` first.

## **Metrics**

* **Numerical accuracy:** Elimination of the $\Delta$ rounding bias in `dQ` and `dK` for `bf16`/`fp16` SDPA training (verified against `float64` reference and the BUG-28 / [ROCm/aotriton#253](https://github.com/ROCm/aotriton/issues/253) witness).
* **Forward & backward latency:** Measured across `bf16`/`fp16`, sequence lengths `128`–`2048`, with causal masking, attention bias, and dropout on MI350X/MI355X (and MI300X once `gfx942` is tuned).
* **Peak memory:** `2×` size of the saved `O` tensor on `bf16`/`fp16` layers that require grad; `0` overhead on inference (`no_grad`).

## **Drawbacks**

* **Memory on the grad path:** Saving `out_fp32` instead of `bf16`/`fp16` `out` increases saved-output memory by `2×` for `bf16`/`fp16` SDPA calls that require grad. Inference is unaffected.
* **Kernel routing / speed on the grad path:** Forward writes an `fp32` tile instead of `bf16`/`fp16` when grad is enabled, and AOTriton routes `fp32` `Out` backward away from the fused backward and FlyDSL kernels to `triton_split` (FlyDSL `fp32` `Out` support is follow-up work in AOTriton).
* **Schema / maintenance cost:** Adding two internal `_fp32_output` ATen ops expands `native_functions.yaml`, `derivatives.yaml`, and `_meta_registrations.py`, and must respect PyTorch's FC window policy.
* **ROCm-specific behavior:** This only affects ROCm AOTriton SDPA; CUDA FlashAttention / cuDNN SDPA behavior is unchanged.

## **Alternatives**

1. **Opt-in `out_dtype=torch.float32` flag (FlexAttention style):**
   * *Pros:* Zero surprise memory/speed cost for existing training scripts.
   * *Cons:* Leaves default `bf16` SDPA training numerically biased; forces users to know about and opt into an implementation detail to avoid silent gradient bias.
2. **Environment variable / `torch.backends.cuda` toggle:**
   * *Pros:* Lets users opt out (or opt in) if memory-constrained.
   * *Cons:* Could still be combined with a default-on policy as an escape hatch, but an opt-in-only toggle has the same footgun drawback as Alternative 1.
3. **Modify existing `_scaled_dot_product_*_attention` ops in-place (optional flag or extra return):**
   * *Pros:* Avoids adding two new ATen op names.
   * *Cons:* Changing return tuple arity breaks BC/FC for any caller or compiler pass (`torch.compile` / AOTAutograd / ONNX / export) expecting the existing tuple shape.
4. **Do nothing in PyTorch:**
   * *Cons:* [ROCm/aotriton#299](https://github.com/ROCm/aotriton/pull/299) remains unused by PyTorch SDPA, and `bf16` SDPA training on ROCm continues to exhibit the $\Delta$ bias.

## **Prior Art**

* **FlexAttention `out_dtype` ([pytorch/pytorch#208628](https://github.com/pytorch/pytorch/pull/208628)):** Uses the same underlying idea (keeping `O` in `fp32` so backward $\Delta$ is unbiased), exposed via an explicit `out_dtype=torch.float32` argument.
* **AOTriton `fp32` `Out` ([ROCm/aotriton#299](https://github.com/ROCm/aotriton/pull/299)):** Provides the kernel mechanism selected by `Out`'s dtype without duplicating Triton kernels or tuning databases.

## **How we teach this**

* No new user-facing API or flag is required if this is enabled automatically on the grad path; standard `F.scaled_dot_product_attention` usage in `bf16`/`fp16` training works as expected.
* Release notes and ROCm SDPA documentation should note the improved `bf16`/`fp16` backward numerics on AOTriton `>= 0.16b`, the `2×` saved-output memory tradeoff on the grad path, and any opt-out toggle if one is added during RFC review.

## **Unresolved questions**

1. **Default-on vs. opt-in / opt-out toggle:** Should this be default-on for ROCm `bf16`/`fp16` SDPA training (with or without a `torch.backends` / env-var opt-out for memory-constrained workloads), or opt-in?
2. **ATen schema & `torch.compile` interaction:** Are two new internal `_fp32_output` ATen ops the right plumbing, or is there a preferred autograd / Inductor / AOTAutograd-friendly pattern that avoids adding new `native_functions.yaml` entries?
3. **Benchmarks before merge:** Full forward/backward latency and memory numbers across seqlen `128`–`2048` (causal, bias, dropout) on MI350X/MI355X should be attached before the implementation PR lands.
4. **Out of scope for this RFC:**
   * Bumping PyTorch's AOTriton pin to `0.16b` (prerequisite).
   * FlyDSL `fp32` `Out` kernels and `gfx942` tuning (follow-up work in AOTriton).

## Resolution

*Pending RFC discussion.*
