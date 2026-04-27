# Fused Kernel Proof Summary

## Current Result

K0.2 failed the implementation-quality check.

`block_tokens=64` was the best tile in the sweep, and it was close at `16384`, but no tile cleared the required dense-speed bars at both `8192` and `16384`.

This is final negative evidence for the current packed-codebook TurboQuant fused-kernel path.

The K0.2 sweep tested:

- `block_tokens=32`
- `block_tokens=64`
- `block_tokens=128`
- `block_tokens=256`

It kept:

- same math
- `output_dtype=float16`
- no residuals
- no values
- no softmax
- no model integration

The original K0 run failed for both target GQA profiles:

- `llama8b_gqa`
- `llama70b_gqa`

The Triton packed int4 main-logits probe was much faster than eager TurboQuant main logits, but it did not beat dense logits by the required margins.

The audit then found a benchmark-fairness issue:

- dense logits output dtype is `float16`
- eager main logits output dtype is `float16`
- the original Triton probe stored logits as `float32`

That made the original K0 timing conservative for Triton. K0.1 reran the high-G target with `float16` Triton output, and it still missed the dense-speed bars.

Benchmark artifact:

- `main-logits-llama8b-gqa.json`
- `main-logits-llama8b-gqa.md`
- `main-logits-llama70b-gqa.json`
- `main-logits-llama70b-gqa.md`
- `main-logits-fp16-llama70b-gqa.json`
- `main-logits-fp16-llama70b-gqa.md`
- `main-logits-fp16-llama70b-gqa-bt32.json`
- `main-logits-fp16-llama70b-gqa-bt64.json`
- `main-logits-fp16-llama70b-gqa-bt128.json`
- `main-logits-fp16-llama70b-gqa-bt256.json`

Environment:

- env: `tqquanto`
- device: `cuda:0`
- dtype: `float16`
- shape profiles: `llama8b_gqa`, `llama70b_gqa`
- warmup iterations: `5`
- measurement iterations: `20`

## Gate Results

### K0.2 `llama70b_gqa`, corrected `float16` output, block-tile sweep

| Block tokens | Context | Dense logits | Triton main logits | Triton vs dense | Required | Gate |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 32 | 8192 | `0.061 ms` | `0.048 ms` | `1.27x` | `>= 2.0x` | fail |
| 32 | 16384 | `0.093 ms` | `0.049 ms` | `1.90x` | `>= 2.0x` | fail |
| 64 | 8192 | `0.060 ms` | `0.039 ms` | `1.56x` | `>= 2.0x` | fail |
| 64 | 16384 | `0.092 ms` | `0.046 ms` | `1.99x` | `>= 2.0x` | near miss |
| 128 | 8192 | `0.058 ms` | `0.108 ms` | `0.54x` | `>= 2.0x` | fail |
| 128 | 16384 | `0.090 ms` | `0.052 ms` | `1.73x` | `>= 2.0x` | fail |
| 256 | 8192 | `0.059 ms` | `0.043 ms` | `1.38x` | `>= 2.0x` | fail |
| 256 | 16384 | `0.092 ms` | `0.054 ms` | `1.69x` | `>= 2.0x` | fail |

Best tile:

- `block_tokens=64`
- mean speedup at `8192`: `1.56x`
- mean speedup at `16384`: `1.99x`
- median speedup at `16384`: `2.01x`
- correctness stayed stable: max abs diff `0.003906`, MSE about `1.5e-7`

Interpretation:

- `16k` is a near miss for logits only
- `8k` is not close enough
- full attention would add online softmax, value accumulation, residual correction, and update cost
- therefore K0.2 does not justify K1 under the current bars

### K0.1 `llama70b_gqa`, corrected `float16` Triton output

| Context | Dense logits | Triton main logits | Triton vs dense | Required | Gate |
| ---: | ---: | ---: | ---: | ---: | --- |
| 4096 | `0.036 ms` | `0.041 ms` | `0.86x` | `>= 1.5x` | fail |
| 8192 | `0.060 ms` | `0.045 ms` | `1.35x` | `>= 2.0x` | fail |
| 16384 | `0.091 ms` | `0.053 ms` | `1.70x` | `>= 2.0x` | fail |

K0.1 correctness passed:

- max abs diff vs eager main logits: `0.003906`
- MSE vs eager main logits: about `1.5e-7`
- group padding factor: `2.00x`
- Triton programs at `16384`: `2048`

K0.1 still removed eager overhead:

- Triton vs eager main logits at `4096`: `7.63x`
- Triton vs eager main logits at `8192`: `10.82x`
- Triton vs eager main logits at `16384`: `16.56x`

### `llama8b_gqa`

| Context | Dense logits | Triton main logits | Triton vs dense | Required | Gate |
| ---: | ---: | ---: | ---: | ---: | --- |
| 4096 | `0.036 ms` | `0.041 ms` | `0.89x` | `>= 1.5x` | fail |
| 8192 | `0.044 ms` | `0.047 ms` | `0.93x` | `>= 2.0x` | fail |
| 16384 | `0.058 ms` | `0.051 ms` | `1.13x` | `>= 2.0x` | fail |

### `llama70b_gqa`

| Context | Dense logits | Triton main logits | Triton vs dense | Required | Gate |
| ---: | ---: | ---: | ---: | ---: | --- |
| 4096 | `0.036 ms` | `0.036 ms` | `1.00x` | `>= 1.5x` | fail |
| 8192 | `0.059 ms` | `0.045 ms` | `1.33x` | `>= 2.0x` | fail |
| 16384 | `0.091 ms` | `0.051 ms` | `1.77x` | `>= 2.0x` | fail |

Correctness passed:

- max abs diff vs eager main logits: `0.0026` to `0.0041`
- MSE vs eager main logits: about `1.1e-7`

The kernel also removed a lot of eager overhead:

- Triton vs eager main logits at `4096`: `7.63x` to `7.78x`
- Triton vs eager main logits at `8192`: `9.58x` to `9.96x`
- Triton vs eager main logits at `16384`: `16.54x` to `17.17x`

That is useful evidence, but it is not enough. The target is dense attention/logits, not eager TurboQuant.

## What Actually Happened

The fused probe succeeded at removing the easiest overhead:

- eager unpack/codebook overhead mostly disappeared
- decoded dense key materialization was avoided
- correctness against the existing main-logits math stayed tight

But the remaining work is still not cheap enough:

- each packed byte still needs unpacking into two 4-bit codes
- each code still needs a codebook lookup
- each codebook value still needs multiplication by the token radius
- the kernel computes `G` query groups but pads to `16` columns for `tl.dot`
- for `llama70b_gqa`, `G=8`, so half the dot tile is wasted
- for `llama8b_gqa`, `G=4`, so three quarters of the dot tile is wasted

Dense logits are a very strong baseline:

- dense uses regular contiguous FP16 data
- dense maps cleanly to optimized tensor operations
- dense does not pay unpack or codebook lookup
- for these decode shapes, dense logits are already tens of microseconds

So the Triton kernel did improve TurboQuant execution, but it did not create enough upper-bound room versus dense.

## Interpretation

The first lower-level kernel did what it was supposed to do:

- removed most PyTorch eager overhead
- avoided decoded dense key materialization
- matched the existing main-logits math

But the core packed representation still did not beat dense logits by enough on either target.

That means the old eager failure was not only Python overhead. Dense GPU logits are already extremely efficient for these decode shapes.

At `16384`, the corrected `llama70b_gqa` Triton kernel reaches `1.70x` over dense logits. This is below the required `2x` upper-bound bar. Full fused attention would add online softmax, value accumulation, residual correction, and update costs, so a sub-`2x` logits-only win is not a credible product path.

## Audit Notes

The K0 probe was audited after the `llama70b_gqa` run.

No correctness bug was found.

A benchmark-fairness issue was found and fixed:

- original Triton logits output was `float32`
- dense/eager logits output was `float16`
- the script now defaults to `--output-dtype float16`
- the script now reports `output_dtype`, group padding, program count, and corrected logits-only key-byte metadata

Important details:

- The correctness comparison is against eager TurboQuant main-logits math, and it passes.
- The Triton timing excludes query rotation, so the measured Triton result is optimistic; a full path would need to pay or fuse that cost.
- The kernel pads the query-group tile to `16` because `tl.dot` requires `N >= 16`; this explains why `G=8` performs better than `G=4`, but still not enough.
- The probe materializes logits, while a full attention kernel would avoid writing logits but add online softmax, value accumulation, residual correction, and update cost.
- The script had a byte-reporting issue for logits-only compression metadata: it compared main-key bytes against dense K+V bytes. That metadata is fixed in the script for future reports, and it does not affect these timing gates.

## Decision

Stop this TurboQuant fused-kernel path.

Do not implement:

- fused main-only attention
- residual correction
- weighted value output
- model integration

K0.2 exhausted the one allowed implementation-quality follow-up.

The best logits-only result is a near miss at `16k`, but the method still misses at `8k` and has no room for the additional work required by full attention.

Do not try to recover this by adding more expensive stages.

Next work should be architecture pivot planning unless a genuinely different mathematical representation creates a new upper-bound reason.
