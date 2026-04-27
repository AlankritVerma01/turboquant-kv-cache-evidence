# TurboQuant Primitive Feasibility Summary

## Result

The current TurboQuant primitive path failed the feasibility gate.

This benchmark was run in the correct GPU environment:

- env: `tqquanto`
- device: `cuda:0`
- dtype: `float16`
- GPU: `NVIDIA RTX 6000 Ada Generation`
- benchmark files:
  - `llama8b-gqa-large.json`
  - `llama8b-gqa-large.md`
  - `llama70b-gqa-large.json`
  - `llama70b-gqa-large.md`

## Why It Ran Quickly

This is not a full model benchmark. It is a synthetic single-primitive benchmark:

- no model load
- no tokenizer
- no generation loop
- no layer stack
- batch size `1`
- query length `1`
- only dense/compressed attention primitives and one-token encode cost

That is intentional. The point was to falsify the primitive cheaply before spending time on another integration path.

## Key Numbers

### `llama8b_gqa`

| Context | Dense attention | Reference compressed attention | Slowdown | Ref attention speedup field | Encode 1 token |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | `0.064 ms` | `0.778 ms` | `12.2x slower` | `0.08x` | `0.709 ms` |
| 8192 | `0.073 ms` | `0.993 ms` | `13.5x slower` | `0.07x` | `0.714 ms` |
| 16384 | `0.105 ms` | `2.467 ms` | `23.6x slower` | `0.04x` | `0.655 ms` |

### `llama70b_gqa`

| Context | Dense attention | Reference compressed attention | Slowdown | Ref attention speedup field | Encode 1 token |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | `0.072 ms` | `0.872 ms` | `12.1x slower` | `0.08x` | `0.837 ms` |
| 8192 | `0.089 ms` | `1.052 ms` | `11.8x slower` | `0.08x` | `0.797 ms` |
| 16384 | `0.144 ms` | `2.570 ms` | `17.9x slower` | `0.06x` | `0.734 ms` |

Memory compression is real:

- dense KV at `16384`: `64.000 MiB`
- compressed KV at `16384`: `19.500 MiB`
- compression ratio: `3.28x`

But storage compression did not translate into runtime speed.

## Gate Check

The planned gates were:

- main-only logits should beat dense logits by at least `2x`
- reference logits should retain a large fraction of that speedup
- reference combined attention should beat dense attention at long context
- encode/update should be small enough not to erase the projected win

Observed:

- main-only logits were slower than dense, not faster
- reference logits were slower than dense
- reference combined attention was `~12x` to `~24x` slower than dense
- encode-one-token cost was `~0.65 ms` to `~0.84 ms`, which is already larger than dense attention in this microbench

This fails at the upper-bound stage. There is no need to run a broader integration benchmark to decide this specific path.

## Interpretation

Dense attention is fast here because the dense path is a small number of regular contiguous tensor operations that map well to GPU kernels.

The current compressed path saves memory, but replaces dense tensor-core-friendly work with:

- query rotation
- codebook/component reconstruction
- residual projection
- residual correction
- softmax over reconstructed logits
- weighted compressed-value decode
- more dtype movement and intermediate tensors

In eager PyTorch, those operations cost much more than the memory bandwidth saved by not reading dense KV.

The main-only path is especially important: it removes residual correction, yet still loses badly. That means the problem is not just residual overhead. The current compressed execution shape itself is too expensive.

## Decision

Kill the current TurboQuant active path as a runtime-speed path.

Keep the learnings:

- the compression format can reduce KV memory
- exact weighted value decode remains a valid cleanup
- compressed-key attention is still an interesting mathematical idea
- eager PyTorch implementation shape is not viable

Do not keep building:

- more eager TurboQuant variants
- more active-chunk heuristics
- more reference-path micro-cleanups as a supposed path to speed
- a broad full-model integration sweep before a stronger primitive exists

## Only Possible TurboQuant Continuation

The only honest continuation would be a separate low-level kernel research plan, not another transformers-cache implementation plan.

That plan would need to prove, before implementation, that a fused packed representation can:

- avoid materializing decoded keys/values
- beat dense attention on the exact target shapes
- preserve enough fidelity
- make update/encode cheap enough for generation
- clear a projected full-step speedup of at least `20%`

Without that proof, the next active work should pivot to a different long-context architecture family.
