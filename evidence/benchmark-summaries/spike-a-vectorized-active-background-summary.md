# Spike A Summary

Model: `HuggingFaceTB/SmolLM2-135M-Instruct`

Prompt regime: `prompt-token-target=2048`

Frozen configs:

| Label | `summary_chunk_size` | `active_chunk_ratio` | `min_active_chunks` |
| --- | ---: | ---: | ---: |
| `c16-r0125` | 16 | 0.125 | 1 |
| `c16-r0250` | 16 | 0.25 | 1 |
| `c32-r0125` | 32 | 0.125 | 1 |

Reference baseline:

| Case | TurboQuant `reference` |
| --- | ---: |
| Decode `2048` step latency | `70.604 ms` |
| Decode `2048` `value_decode_sec` | `11.906 ms` |
| Prefill `2048` latency | `58.128 ms` |
| Prefill `2048` `update_total_sec` | `31.020 ms` |
| `memory-context-2048` latency | `14.212 s` |
| Fidelity MSE vs dynamic | `0.2326` |
| Fidelity top-k overlap vs dynamic | `1.0` |
| Fidelity argmax agreement vs dynamic | `true` |

Candidate results:

| Label | Decode `2048` step | Decode vs ref | `value_decode_sec` | `value_decode_sec` vs ref | Active token fraction | Prefill `2048` | `memory-context-2048` | Memory vs ref | Fidelity MSE | Fidelity top-k | Fidelity argmax |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `c16-r0125` | `68.726 ms` | `+2.7%` | `26.461 ms` | `-122.2%` | `0.125` | `213.088 ms` | `17.756 s` | `-24.9%` | `1.3115` | `0.5` | `true` |
| `c16-r0250` | `68.768 ms` | `+2.6%` | `26.149 ms` | `-119.6%` | `0.25` | `214.158 ms` | `17.884 s` | `-25.8%` | `0.3314` | `0.7` | `true` |
| `c32-r0125` | `68.386 ms` | `+3.1%` | `26.341 ms` | `-121.2%` | `0.1333` | `136.624 ms` | `17.780 s` | `-25.1%` | `2.1598` | `0.4` | `true` |

Spike bar:

- Decode `2048` total step at least `20%` better than `reference`
- Decode `2048` `value_decode_sec` at least `40%` lower than `reference`
- Active token fraction at most `0.25`
- `memory-context-2048` latency at least `20%` better than `reference`
- No material fidelity collapse relative to `reference`

Result:

- No config passed the spike bar.
- Decode latency improved only `2.6%` to `3.1%`, far below the required `20%`.
- `value_decode_sec` regressed badly in every config, from `11.906 ms` in `reference` to roughly `26 ms`.
- Active token fraction stayed within the allowed cap for all three configs.
- `memory-context-2048` regressed badly in every config, becoming roughly `25%` slower than `reference`.
- Fidelity regressed materially in every config. Argmax stayed aligned in the sampled case, but MSE and top-k overlap were clearly worse than `reference`.

Conclusion:

- `vectorized_active_background` as implemented is a failure against the Spike A bar.
- The current implementation does not justify `Spike B`.
- The most important negative result is that the new path did not reduce end-to-end decode or long-run latency even though it capped active historical participation.
