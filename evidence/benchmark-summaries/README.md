# Benchmark Summaries

This folder is the detailed evidence archive.

If you only want the conclusion, start with [../../results-ledger.md](../../results-ledger.md).

If you want to audit how the conclusion was reached, use this page as the reading order.

## Reading Order

| Step | Summary | Why It Matters |
| ---: | --- | --- |
| 1 | [pre-turboquant-quantized-cache-report.md](pre-turboquant-quantized-cache-report.md) | Establishes the first distinction: storage compression can shrink cache bytes while slowing generation. |
| 2 | [active-chunk-background-postmortem.md](active-chunk-background-postmortem.md) | Shows why a plausible active-chunk approximation collapsed in eager execution. |
| 3 | [spike-a-vectorized-active-background-summary.md](spike-a-vectorized-active-background-summary.md) | Shows the final eager value-path gate: vectorization helped the shape, but not enough. |
| 4 | [exact-reference-value-decode-summary.md](exact-reference-value-decode-summary.md) | Records the exact algebraic cleanup and why it was not a meaningful latency win. |
| 5 | [primitive-feasibility-summary.md](primitive-feasibility-summary.md) | Shows the compressed primitive was too slow in eager form, motivating one fused proof. |
| 6 | [fused-kernel-proof-summary.md](fused-kernel-proof-summary.md) | Shows the packed-codebook fused logits kernel beat eager TurboQuant but missed dense-speed bars. |
| 7 | [hfkv-quality-k0-prep-summary.md](hfkv-quality-k0-prep-summary.md) | Shows simpler int4 K/V passed byte gates but failed real-KV quality. |
| 8 | [work-reduction-oracle-summary.md](work-reduction-oracle-summary.md) | Shows the final pivot: Qwen had speed ceiling, but oracle selector quality failed. |

## Supporting Summary

| Summary | Role |
| --- | --- |
| [turboquant-design-learnings.md](turboquant-design-learnings.md) | Older consolidated learning note from the eager TurboQuant phase. Useful for context, but the current decision is better represented by the ledger and the ordered summaries above. |

## Decision Map

| Question | Evidence | Decision |
| --- | --- | --- |
| Can existing quantized cache storage reduce latency by itself? | `quanto`: `50.911 MiB -> 0.913 MiB`, but `2.250 s -> 3.912 s`. | No. Storage and execution are separate. |
| Can eager value approximations save the compressed-key path? | Active chunks: `54.607 ms -> 1148.843 ms`; vectorized Spike A value decode: `11.906 ms -> ~26 ms`. | No. Eager value-path variants are closed. |
| Can exact value-codec algebra produce a real win? | `value_decode_sec` improved only about `2.9%`. | Keep as cleanup, not as a path. |
| Can packed-codebook compressed logits beat dense GPU logits with enough margin? | Best K0.2: `1.56x` at `8192`, `1.99x` at `16384`; gate required `>=2x` at both before full attention costs. | No. Do not build K1/residual/value integration. |
| Can hardware-friendly int4 K/V be accurate enough for a future kernel? | Byte ratio passed, but real-KV MSE was `1.739284` symmetric and `1.360282` affine against `<=0.25` gate. | No. Stop HFKV before kernel work. |
| Can dense work reduction pass speed and quality on a real larger target? | Qwen BF16 speed ceiling passed at `1.20x-1.21x`, but no implementable selector passed all 4 decode steps. | No runtime selector. Stop GPU latency path. |

## What Not To Overread

- These summaries do not prove that all KV compression is useless.
- They do not prove the official TurboQuant paper is wrong.
- They do not include the full raw JSON benchmark archive.
- They document why this local `transformers` latency path stopped.

## Public Use

The dev.to posts should link to [../../results-ledger.md](../../results-ledger.md) for the compact version.

Link directly to a specific summary only when a reader needs the detailed gate and numbers for that path.

