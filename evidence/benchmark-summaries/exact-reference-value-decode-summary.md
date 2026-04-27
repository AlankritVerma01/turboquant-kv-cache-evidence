# Exact Reference Value Decode Rewrite Summary

## Change

`TurboQuantLayer._decode_reference_values(...)` now uses the exact weighted-rotated value decode path:

`sum_t a_t R^{-1}(z_t) = R^{-1}(sum_t a_t z_t)`

This is intended to be equivalent to the previous dense decode-plus-einsum path, with float32 accumulation and a final cast to the requested dtype.

## Environment Caveat

These benchmark artifacts were produced before the benchmark-environment rule was corrected. Treat the correctness result as valid, but treat the GPU timing numbers as non-authoritative until rerun in the `tqquanto` conda env.

Future TurboQuant GPU benchmark commands must use `conda run -n tqquanto python ...`, not `.venv`.

## Correctness

- Focused exactness tests: passed.
- Broader TurboQuant cache subset: `33 passed, 51 deselected, 12 subtests passed`.
- Direct old-dense-vs-new-weighted full-model check:
  - logits MSE: `0.003553`
  - max abs diff: `0.2578125`
  - argmax agreement: `true`

## Decode 2048

| Metric | Baseline reference | Optimized reference | Delta |
| --- | ---: | ---: | ---: |
| Total measured step | `65.657 ms` | `59.271 ms` | `+9.7%` |
| Profile `total_sec` | `25.664 ms` | `23.613 ms` | `+8.0%` |
| `value_decode_sec` | `11.048 ms` | `10.724 ms` | `+2.9%` |
| Cache footprint | `15.049 MiB` | `15.049 MiB` | unchanged |

Optimized stage profile:

- `update_total_sec`: `25.107 ms`
- `key_decode_sec`: `2.838 ms`
- `residual_logits_sec`: `3.727 ms`
- `value_decode_sec`: `10.724 ms`
- dynamic measured step in same optimized run: `11.040 ms`

## Other Gates

| Gate | Optimized reference |
| --- | ---: |
| Prefill 2048 latency | `51.945 ms` |
| Prefill `update_total_sec` | `27.340 ms` |
| `memory-context-2048` latency | `14.589 s` |
| `memory-context-2048` cache footprint | `16.888 MiB` |
| Fidelity MSE vs dynamic | `2.1714` |
| Fidelity top-k overlap vs dynamic | `0.6` |
| Fidelity argmax agreement vs dynamic | `true` |

The fidelity MSE vs dynamic is high, but the old-dense-vs-new-weighted check and unit tests show this rewrite did not materially change the `reference` path relative to the old value decode expression.

## Decision

Keep the exact rewrite as a correctness-preserving cleanup, but do not count it as a real performance win.

It missed the proof-plan win bar:

- required `value_decode_sec` improvement: `>= 30%`
- observed `value_decode_sec` improvement: `2.9%`
- required total decode step improvement: `>= 10%`
- observed total measured step improvement: `9.7%`, from a small `3`-iteration baseline and therefore not strong enough

## Next Interpretation

The value path is not dominated by per-token inverse rotation in the way the original cost intuition suggested.

The remaining expensive pieces are still broad:

- update/encode remains large
- value decode remains large despite the exact rewrite
- key decode plus residual logits are still non-trivial
- dynamic remains far faster

Do not do another small eager value cleanup as the next step.

The only TurboQuant-family continuation that still matches the strategy is a combined primitive feasibility check that measures compressed logits, softmax, weighted values, and update/encode ceiling together.
