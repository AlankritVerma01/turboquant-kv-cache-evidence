# Work-Reduction Oracle Summary

## Run

- Artifact: `benchmark-results/work-reduction-oracle/smollm2-2048-step1.json`
- Markdown: `benchmark-results/work-reduction-oracle/smollm2-2048-step1.md`
- Model: `HuggingFaceTB/SmolLM2-135M-Instruct`
- Prompt tokens: `2050`
- Decode steps: `1`
- Device/dtype: `cuda:0`, `float16`
- Dense decode token: token id `198`, decoded as `\n`

## Headline

The raw report says `no_runtime_selector_yet`.

That is technically correct, but incomplete. The run found a real work-reduction signal and also exposed a probe bug:

- Requested `0.25` active fraction selected `513/2050` or `514/2050` historical tokens because selector counts used `ceil`.
- That made otherwise strong `25%` candidates fail the strict `active_fraction <= 0.25` gate.
- The probe has now been fixed so token/block selectors use an upper token budget instead of exceeding the requested fraction.

Current decision:

- Do not kill work-reduction.
- Do not build a runtime selector yet.
- Rerun exact-budget Step 1 with the fixed probe.
- If the exact-budget result stays strong, test stability with `decode_steps=4` and at least one non-repeated prompt.

## Most Important Results

| Selector | Active hist frac | Retained mass | Logit MSE | Top-k@10 | Argmax | EOS abs delta | Layer post rel L2 median | Raw gate |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `global_token_mass:f=0.1000` | `0.1000` | `0.8579` | `0.073528` | `0.900` | yes | `0.3438` | `0.1013` | fail by layer-local median only |
| `global_token_mass:f=0.2500` | `0.2502` | `0.9208` | `0.177601` | `1.000` | yes | `0.8281` | `0.0541` | fail by active fraction only |
| `global_block_mass:f=0.2500:b=16` | `0.2507` | `0.9107` | `0.144016` | `1.000` | yes | `0.1719` | `0.0619` | fail by active fraction only |
| `recent_sink:sink=4:recent=512` | `0.2517` | `0.9099` | `0.080833` | `1.000` | yes | `0.0469` | `0.0598` | fail by active fraction only |
| `random_same_fraction:f=0.2500` | `0.2502` | `0.1688` | `7.761931` | `0.400` | yes | `1.7969` | `0.8332` | fail hard |

Interpretation:

- `10%` global token oracle is already very close on final logits, but layer-local median is barely above the `0.10` gate.
- Around `25%`, global token, global block, and recent/sink all preserve logits well.
- Random same-fraction baselines are much worse, so this is not just "any quarter of tokens works."
- Block selection at `25%` is viable enough to keep investigating, especially `block_size=16`.
- Recent/sink is surprisingly competitive, which matters because it is much easier to implement than a dense-attention oracle selector.

## Attention Structure

Attention is concentrated, but not uniformly.

Aggregate layer means:

- Effective token count mean across layers: `39.5`
- Effective token count range across layers: `1.16` to `390.7`
- Mean sink mass across layers: `0.457`
- Mean recent-128 mass across layers: `0.325`
- Mean recent-256 mass across layers: `0.370`
- Mean recent-512 mass across layers: `0.417`

Selected layer examples:

| Layer | Effective tokens mean | Sink mass | Recent-128 mass | Recent-512 mass | Interpretation |
| ---: | ---: | ---: | ---: | ---: | --- |
| `0` | `390.7` | `0.001` | `0.462` | `0.705` | Broad early layer, mostly recent rather than sink |
| `4` | `2.9` | `0.612` | `0.235` | `0.287` | Highly sink-dominated |
| `8` | `76.1` | `0.544` | `0.090` | `0.223` | Mixed sink plus spread-out historical mass |
| `15` | `12.4` | `0.406` | `0.360` | `0.444` | Sink and recency both matter |
| `26` | `1.2` | `0.932` | `0.035` | `0.049` | Nearly pure sink behavior |

This explains why recent/sink does well: many layers either heavily use sink tokens or recent tokens. It also explains why a naive small global block set fails at `5%`: some layers need different historical coverage, not just the single most globally popular chunks.

## Oracle Gap

Layer-local selector gap:

| Selector | Active hist frac | Retained mass | Post rel L2 median | Worst post rel L2 |
| --- | ---: | ---: | ---: | ---: |
| `top_token_mass:f=0.1000` | `0.100` | `0.908` | `0.0685` | `0.1639` |
| `global_token_mass:f=0.1000` | `0.100` | `0.858` | `0.1013` | `0.2922` |
| `top_block_mass:f=0.1000:b=16` | `0.097` | `0.863` | `0.0930` | `0.2133` |
| `global_block_mass:f=0.1000:b=16` | `0.095` | `0.841` | `0.1102` | `0.3333` |
| `top_token_mass:f=0.2500` | `0.250` | `0.962` | `0.0305` | `0.0769` |
| `global_token_mass:f=0.2500` | `0.250` | `0.921` | `0.0541` | `0.1362` |
| `top_block_mass:f=0.2500:b=16` | `0.253` | `0.931` | `0.0435` | `0.1162` |
| `global_block_mass:f=0.2500:b=16` | `0.251` | `0.911` | `0.0619` | `0.1721` |

Interpretation:

- Per-head token oracle is best, but it is not directly implementable because it uses dense attention weights.
- Global token and global block selectors are worse but still close enough around `25%`.
- The gap from token to block is not fatal at `25%`; it is more serious at `10%`.
- If future runtime work exists, the likely target is not arbitrary token pruning. It is block/recent/sink work reduction with a cheap selector.

## Failure Modes

At `5%`:

- Retained mass can look high for some oracle selectors, but final logits still collapse.
- Global block selectors at `5%` produce logit MSE around `19-21`.
- Top-k overlap drops as low as `0.1`.
- This is too aggressive for this model/prompt.

At `10%`:

- Global token oracle final logits are strong: MSE `0.0735`, top-k `0.9`, argmax stable.
- Layer-local post-`o_proj` median is `0.1013`, barely missing the `0.10` gate.
- Global block at `10%` is not good enough: MSE `5.85-8.80`.

At `25%`:

- Several selectors are strong enough except for the accounting bug.
- `global_block_mass:f=0.2500:b=16` is the most important block result: final MSE `0.144`, top-k `1.0`, argmax stable, EOS delta `0.172`.
- `recent_sink:sink=4:recent=512` is also strong: final MSE `0.0808`, top-k `1.0`, argmax stable, EOS delta `0.047`.

## Probe Fix Made After This Run

The script was fixed after reading this result:

- `_history_topk_count` now uses `floor`, not `ceil`.
- Block selectors now derive block count from the allowed token budget.
- A regression test now verifies that requested `25%` over `2050` history tokens selects at most `512` tokens.

Verification after the fix:

```bash
conda run -n tqquanto python -m py_compile scripts/work_reduction_oracle_probe.py tests/utils/test_work_reduction_oracle_probe.py
conda run -n tqquanto python -m pytest tests/utils/test_work_reduction_oracle_probe.py -q
```

Result: `8 passed`, with the existing pytest config warning about unknown `env`.

## Next Run

Rerun exact-budget Step 1 with the fixed probe. Include `recent=508` because sink `4` plus recent `512` exceeds the `25%` budget for a `2050`-token history.

```bash
cd /home/jma/Documents/Alankrit/transformers
conda run -n tqquanto python scripts/work_reduction_oracle_probe.py \
  --model-id HuggingFaceTB/SmolLM2-135M-Instruct \
  --prompt-token-target 2048 \
  --decode-steps 1 \
  --active-fractions 0.10,0.25 \
  --block-sizes 16,32 \
  --recent-window-tokens 256,508,512 \
  --output-json benchmark-results/work-reduction-oracle/smollm2-2048-step1-exact-budget.json \
  --output-md benchmark-results/work-reduction-oracle/smollm2-2048-step1-exact-budget.md
```

Proceed only if exact-budget `25%` still clears:

- final logit MSE `<= 0.25`
- top-k@10 `>= 0.8`
- argmax agreement
- EOS abs delta `<= 5`
- layer-local median post-`o_proj` rel L2 `<= 0.10`
- random baseline clearly worse

If that passes, run the same exact-budget setup with `--decode-steps 4`.

## Decision

Current decision: keep the path alive, but still in oracle mode.

This is the first result in this whole sequence that shows plausible room outside pure compression. The evidence is not enough for runtime implementation yet because the strongest selectors are still oracle selectors or need stability testing. But it is enough to justify the next exact-budget rerun.

## Exact-Budget Follow-Up Result

Artifact:

- `benchmark-results/work-reduction-oracle/smollm2-2048-step1-exact-budget.json`
- `benchmark-results/work-reduction-oracle/smollm2-2048-step1-exact-budget.md`

The exact-budget run was completed at `2026-04-26T22:20:43Z`.

Result: Step 1 passed the hard oracle gate.

Three selector configurations cleared all gates:

| Selector | Active hist frac | Active count | Retained mass | Logit MSE | Top-k@10 | Argmax | EOS abs delta | Layer post rel L2 median |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `global_block_mass:f=0.2500:b=16` | `0.2429` | `498` | `0.9084` | `0.150396` | `1.000` | yes | `0.1719` | `0.0632` |
| `recent_sink:sink=4:recent=508` | `0.2498` | `512` | `0.9095` | `0.082479` | `1.000` | yes | `0.0312` | `0.0600` |
| `global_token_mass:f=0.2500` | `0.2498` | `512` | `0.9206` | `0.196224` | `1.000` | yes | `0.8438` | `0.0542` |

Important failures:

- `global_token_mass:f=0.1000` stayed very strong on logits with MSE `0.073528`, but still missed layer-local post-`o_proj` relative L2 by a tiny amount: `0.1013` versus `0.10`.
- `global_block_mass:f=0.1000` failed badly, with MSE `8.10` to `11.75`.
- `recent_sink:sink=4:recent=256` was not enough, with MSE `1.330393`.
- `global_block_mass:f=0.2500:b=32` was close but missed MSE with `0.318804`.
- `random_same_fraction:f=0.2500` failed hard with MSE `6.460997`, top-k@10 `0.600`, and layer-local median `0.2768`.

Interpretation:

- This is a real Step 1 oracle win at `<=25%` active historical tokens.
- The strongest implementable-looking result is `recent_sink:sink=4:recent=508`, because it does not require computing dense attention to choose tokens.
- The strongest block-oracle result is `global_block_mass:f=0.2500:b=16`; this keeps a block path alive but still needs a cheap selector story.
- The `10%` target is not ready. Token oracle is close, but block/recent selectors are not good enough at that budget.
- The result is still only one prompt and one decode step. It is not enough to implement a runtime selector.

Updated decision:

- Do not kill work-reduction.
- Do not implement runtime selection yet.
- Move to stability testing: same exact-budget probe with `decode_steps=4`.
- If `decode_steps=4` passes, test at least one non-repeated prompt before writing a runtime-selector proof plan.

Next command:

```bash
cd /home/jma/Documents/Alankrit/transformers
conda run -n tqquanto python scripts/work_reduction_oracle_probe.py \
  --model-id HuggingFaceTB/SmolLM2-135M-Instruct \
  --prompt-token-target 2048 \
  --decode-steps 4 \
  --active-fractions 0.10,0.25 \
  --block-sizes 16,32 \
  --recent-window-tokens 256,508,512 \
  --output-json benchmark-results/work-reduction-oracle/smollm2-2048-step4-exact-budget.json \
  --output-md benchmark-results/work-reduction-oracle/smollm2-2048-step4-exact-budget.md
```

## Decode-Step Stability Result

Artifacts:

- `benchmark-results/work-reduction-oracle/smollm2-2048-step4-exact-budget.json`
- `benchmark-results/work-reduction-oracle/smollm2-2048-step4-exact-budget.md`

The generated report says `proceed_to_runtime_selector_plan`, but that conclusion is too optimistic. The script counted selector-step rows independently. For stability, a selector must pass every decode step.

Corrected interpretation:

- Step 4 is not a stable pass.
- No `<=25%` selector passed all four decode steps.
- The failure is localized: the Step 1 winners pass steps `0`, `1`, and `3`, but fail step `2` on decode-logit MSE.
- Top-k and argmax remain good for the Step 2 near-misses, so this is not a total fidelity collapse.
- Runtime-selector implementation is still not justified.

Selector stability:

| Selector | Passed steps | Failed steps | MSE by step | Top-k by step | Main failure |
| --- | --- | --- | --- | --- | --- |
| `global_token_mass:f=0.2500` | `0,1,3` | `2` | `0.196, 0.034, 0.411, 0.090` | `1.0, 1.0, 1.0, 0.9` | Step 2 MSE |
| `recent_sink:sink=4:recent=508` | `0,1,3` | `2` | `0.082, 0.063, 0.577, 0.131` | `1.0, 0.9, 1.0, 0.9` | Step 2 MSE |
| `global_block_mass:f=0.2500:b=16` | `0,1,3` | `2` | `0.150, 0.042, 0.786, 0.101` | `1.0, 1.0, 1.0, 0.9` | Step 2 MSE |
| `global_block_mass:f=0.2500:b=32` | `1,3` | `0,2` | `0.319, 0.047, 0.618, 0.079` | `0.9, 0.9, 1.0, 0.9` | Step 0 and 2 MSE |
| `global_token_mass:f=0.1000` | none | `0,1,2,3` | `0.074, 1.299, 4.271, 0.301` | `0.9, 0.7, 1.0, 0.9` | MSE and layer-local median |

Step 2 details:

- Dense sequence around the failure: step `1` predicts `The`, step `2` decodes `The` and predicts ` cat`.
- At step `2`, the `25%` selectors retain high attention mass around `0.92`.
- Despite high retained mass, MSE is above the gate:
  - `global_token_mass:f=0.2500`: MSE `0.410546`, relative L2 `0.1199`
  - `recent_sink:sink=4:recent=508`: MSE `0.576846`, relative L2 `0.1421`
  - `global_block_mass:f=0.2500:b=16`: MSE `0.786258`, relative L2 `0.1659`
- Argmax still agrees and top-k@10 remains `1.0`.

What this means:

- Attention mass alone is not enough. Step 2 likely has value-sensitive omitted tokens: the kept set retains probability mass, but the omitted value contribution still shifts logits.
- A fixed `25%` budget is not robust enough across the first four decode steps on this repeated prompt.
- The `10%` path should be considered dead for now.
- The `25%` path is a near-miss worth one threshold diagnostic, not an implementation target yet.

Probe fix after this result:

- The script was updated so multi-step reports include selector stability.
- Future multi-step decisions require a selector to pass all steps, not merely some selector-step rows.

Verification after the reporting fix:

```bash
conda run -n tqquanto python -m py_compile scripts/work_reduction_oracle_probe.py tests/utils/test_work_reduction_oracle_probe.py
conda run -n tqquanto python -m pytest tests/utils/test_work_reduction_oracle_probe.py -q
```

Result: `8 passed`, with the existing pytest config warning about unknown `env`.

## Next Diagnostic

Run one small threshold diagnostic to answer whether the stable budget is close to `25%` or much larger.

This is not tuning and not implementation. It is a kill/narrow test.

```bash
cd /home/jma/Documents/Alankrit/transformers
conda run -n tqquanto python scripts/work_reduction_oracle_probe.py \
  --model-id HuggingFaceTB/SmolLM2-135M-Instruct \
  --prompt-token-target 2048 \
  --decode-steps 4 \
  --active-fractions 0.25,0.30,0.35,0.40 \
  --block-sizes 16 \
  --recent-window-tokens 508,640,768 \
  --output-json benchmark-results/work-reduction-oracle/smollm2-2048-step4-threshold.json \
  --output-md benchmark-results/work-reduction-oracle/smollm2-2048-step4-threshold.md
```

Decision after that run:

- If stable quality needs `>=0.40` active history, kill this path for latency.
- If `0.30-0.35` is stable, keep it alive but recalculate the speed ceiling before selector work.
- If `0.25` passes after reporting fix on this narrower run, proceed to non-repeated prompt stability.

## Threshold Diagnostic Result

Artifacts:

- `benchmark-results/work-reduction-oracle/smollm2-2048-step4-threshold.json`
- `benchmark-results/work-reduction-oracle/smollm2-2048-step4-threshold.md`

The report correctly says `no_runtime_selector_yet` because the hard gate is still defined as `active_fraction <= 0.25`.

For this threshold diagnostic, the useful question is different:

```text
Ignoring the <=25% budget gate, what active fraction first becomes quality-stable across all 4 decode steps?
```

Quality-stable means:

- decode-logit MSE `<= 0.25`
- top-k@10 `>= 0.8`
- argmax agreement
- EOS abs delta `<= 5`
- layer-local median post-`o_proj` rel L2 `<= 0.10`
- random baseline clearly worse

Threshold result:

| Selector | Active hist frac mean | Quality stable? | Max MSE | MSE by step | Min top-k | Max EOS abs delta | Layer rel L2 median max |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: |
| `global_block_mass:f=0.2500:b=16` | `0.243` | no | `0.786258` | `0.150, 0.042, 0.786, 0.101` | `0.900` | `1.2188` | `0.0558` |
| `global_block_mass:f=0.3000:b=16` | `0.290` | no | `0.509454` | `0.071, 0.032, 0.509, 0.100` | `0.900` | `0.9922` | `0.0478` |
| `global_block_mass:f=0.3500:b=16` | `0.337` | yes | `0.239235` | `0.042, 0.030, 0.239, 0.106` | `0.900` | `0.7031` | `0.0414` |
| `global_block_mass:f=0.4000:b=16` | `0.392` | yes | `0.157436` | `0.041, 0.027, 0.157, 0.120` | `0.900` | `0.5781` | `0.0368` |
| `global_token_mass:f=0.3000` | `0.300` | no | `0.308984` | `0.160, 0.026, 0.309, 0.085` | `0.900` | `0.7500` | `0.0463` |
| `global_token_mass:f=0.3500` | `0.350` | yes | `0.229642` | `0.230, 0.019, 0.228, 0.061` | `0.900` | `0.8125` | `0.0403` |
| `global_token_mass:f=0.4000` | `0.400` | yes | `0.220874` | `0.221, 0.014, 0.145, 0.026` | `0.900` | `0.7812` | `0.0360` |
| `recent_sink:sink=4:recent=640` | `0.314` | no | `0.326103` | `0.038, 0.066, 0.326, 0.144` | `0.900` | `0.7344` | `0.0486` |
| `recent_sink:sink=4:recent=768` | `0.376` | yes | `0.144469` | `0.020, 0.062, 0.111, 0.144` | `0.900` | `0.4375` | `0.0439` |

Interpretation:

- `25%` is not stable.
- `30%` is not stable.
- The first stable block-oracle point is `global_block_mass:f=0.3500:b=16`, with actual active fraction about `0.337`.
- The first stable token-oracle point is `global_token_mass:f=0.3500`, with active fraction about `0.350`.
- The first stable simple recent/sink point is `recent_sink:sink=4:recent=768`, with active fraction about `0.376`.
- This is not a kill by the prior rule because stability appears before `40%`.
- It is also not a green light for implementation because `34-38%` active history may or may not leave enough end-to-end speed ceiling after selector/masking overhead.

Updated decision:

- Keep work-reduction alive.
- Do not implement a runtime selector yet.
- Next required proof is speed-ceiling math for active fractions `0.337`, `0.350`, and `0.376`.
- If the speed ceiling cannot plausibly exceed `20%` end-to-end after selector overhead, kill latency work even though the oracle quality passes.
- If the ceiling is plausible, run prompt-stability on the two implementable-looking candidates:
  - `global_block_mass:f=0.3500:b=16` as the oracle block upper bound
  - `recent_sink:sink=4:recent=768` as the cheap heuristic baseline

Speed-ceiling equation to use next:

```text
speedup = 1 / ((1 - p_attn) + p_attn * active_fraction + selector_overhead_fraction)
```

Where:

- `p_attn` is the fraction of decode step time attributable to attention/KV historical work
- `active_fraction` is around `0.34-0.38` from this diagnostic
- `selector_overhead_fraction` must be estimated conservatively

This is now the blocking question. Quality alone is no longer the blocker; speed ceiling is.

Minimum attention share needed for `>=20%` end-to-end speedup, before selector overhead:

```text
p_attn >= (1 - 1 / 1.2) / (1 - active_fraction)
```

| Active fraction | Minimum `p_attn` with zero selector overhead | Minimum `p_attn` with 5% selector overhead | Minimum `p_attn` with 10% selector overhead |
| ---: | ---: | ---: | ---: |
| `0.337` | `0.251` | `0.327` | `0.402` |
| `0.350` | `0.256` | `0.333` | `0.410` |
| `0.376` | `0.267` | `0.347` | `0.427` |

Brutal implication:

- If historical attention/KV work is less than about `25-27%` of decode time, even a free selector cannot deliver `20%` end-to-end speedup.
- If selector/masking overhead costs `5%` of step time, attention must be about `33-35%` of decode time.
- If selector/masking overhead costs `10%`, attention must be about `40-43%` of decode time.
- Therefore the next measurement must estimate `p_attn` for dense SmolLM2 decode. More oracle runs are lower priority until this ceiling is known.

## Speed-Ceiling Result

Artifacts:

- `benchmark-results/work-reduction-oracle/smollm2-2048-speed-ceiling.json`
- `benchmark-results/work-reduction-oracle/smollm2-2048-speed-ceiling.md`

Decision: kill the SmolLM2 latency path.

Measured real decode:

- Mean dense decode step: `10.500 ms`
- Step means:
  - step `0`: `11.273 ms`
  - step `1`: `10.775 ms`
  - step `2`: `9.982 ms`
  - step `3`: `9.969 ms`

Estimated dense attention share:

| Attention timing estimate | Per-layer full attention | Estimated stack time over 30 layers | `p_attn` |
| --- | ---: | ---: | ---: |
| SDPA synthetic | `0.047 ms` | `1.414 ms` | `0.135` |
| Eager synthetic | `0.070 ms` | `2.113 ms` | `0.201` |

Projected best end-to-end speedups:

| Estimate | Active fraction | Selector overhead | Projected speedup |
| --- | ---: | ---: | ---: |
| SDPA | `0.337` | `0%` | `1.10x` |
| SDPA | `0.337` | `5%` | `1.04x` |
| Eager | `0.337` | `0%` | `1.15x` |
| Eager | `0.337` | `5%` | `1.09x` |
| Eager | `0.376` | `0%` | `1.14x` |
| Eager | `0.376` | `5%` | `1.08x` |

No projection reaches the required `1.20x`, even with zero selector overhead.

Brutal conclusion:

- The oracle quality result is real, but the stable active fraction is too high for SmolLM2 latency.
- Historical attention/KV work is only about `13.5-20.1%` of measured decode step time.
- A `34-38%` active-history selector cannot save enough of total step time.
- A real selector would add overhead, making the result worse.
- Do not implement a runtime selector for SmolLM2.
- Do not run more SmolLM2 oracle-quality sweeps for latency.

What remains possible:

- This does not prove the idea is useless on larger models.
- Larger models and longer contexts may have higher `p_attn`, so the same active fraction could matter more.
- The next allowed work, if we continue, is a larger-shape speed-ceiling probe first, not quality and not implementation.

## Large-Shape Attention-Only Scaling Result

Artifacts:

- `benchmark-results/work-reduction-oracle/large-shape-attention-scaling.json`
- `benchmark-results/work-reduction-oracle/large-shape-attention-scaling.md`

This run used `--skip-real-model`, so it does not compute end-to-end speed ceiling.

Decision: inconclusive for product latency, but useful as a large-shape attention-only signal.

What it shows:

- Large-shape SDPA attention-only timing improves meaningfully when context is reduced to `34-38%`.
- The signal is stronger at larger contexts and larger GQA shapes.
- Eager timing is noisy and not the implementation target; SDPA numbers are the more relevant dense-attention reference.

Best SDPA attention-only speedups:

| Shape | Context | Active fraction range | Full per-layer attention | Active per-layer attention | Attention-only speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `llama8b_gqa` | `4096` | `0.337-0.376` | `0.107 ms` | `0.066 ms` | `1.63x` |
| `llama8b_gqa` | `8192` | `0.337-0.376` | `0.315 ms` | `0.075-0.088 ms` | `3.59-4.23x` |
| `llama8b_gqa` | `16384` | `0.337-0.376` | `0.741 ms` | `0.171-0.224 ms` | `3.30-4.33x` |
| `llama70b_gqa` | `4096` | `0.337-0.376` | `0.287 ms` | `0.074-0.082 ms` | `3.49-3.86x` |
| `llama70b_gqa` | `8192` | `0.337-0.376` | `0.700 ms` | `0.141-0.187 ms` | `3.74-4.97x` |
| `llama70b_gqa` | `16384` | `0.337-0.376` | `1.354 ms` | `0.443-0.514 ms` | `2.63-3.05x` |

What it does not show:

- It does not show end-to-end model speedup.
- It does not include MLP, projections, layernorms, logits, sampling, cache updates, or framework overhead.
- It does not include selector overhead.
- It does not prove that large real models have the same `34-38%` quality-stable active fraction.

No-more-circles decision:

- Stop building implementation variants from these partial signals.
- SmolLM2 latency is killed.
- Large-shape work-reduction remains only a hypothesis.
- The only non-circular continuation is a real large-model gate:
  - measure real decode `p_attn` or a trustworthy layer/module breakdown on a larger model
  - measure quality on that same model or a representative accessible proxy
  - require both quality and speed ceiling before implementation

If we cannot run a real larger model or a credible proxy with module timing, this path should stop here for latency.

## SmolLM2-1.7B Preliminary Speed-Ceiling Run

Artifacts:

- `benchmark-results/work-reduction-oracle/smollm2-1p7b-2048-speed-ceiling.json`
- `benchmark-results/work-reduction-oracle/smollm2-1p7b-2048-speed-ceiling.md`

Status: invalid as a final kill decision.

What happened:

- The run measured real decode timing for `HuggingFaceTB/SmolLM2-1.7B-Instruct`.
- The model has `24` layers, `32` attention heads, `32` KV heads, and head dim `64`.
- Mean dense decode step was `7.686 ms` at about `2050` prompt tokens.
- But the synthetic attention timing used the static `smollm2` profile, not the real 1.7B attention shape.
- That means the computed `p_attn` values and the `kill_latency_path` decision are not trustworthy.

Why this matters:

- A speed ceiling is only useful if full-model decode timing and per-layer attention timing are for matching shapes.
- Mixing real 1.7B decode with SmolLM2-135M synthetic attention can understate or distort the attention share.
- This is exactly the kind of benchmark-methodology mistake that can send us in circles.

Fix made:

- `scripts/work_reduction_speed_ceiling_probe.py` now auto-adds a `real_model` synthetic attention profile whenever real model decode timing is measured.
- `_build_speed_ceiling(...)` now prefers the `real_model` synthetic attention profile over the fallback `smollm2` profile.
- The Markdown speed-ceiling table now reports the profile and synthetic context used for the projection.
- Regression test added: the speed-ceiling calculation must prefer `real_model` when present.

Verification:

```bash
conda run -n tqquanto python -m py_compile scripts/work_reduction_speed_ceiling_probe.py tests/utils/test_work_reduction_speed_ceiling_probe.py
conda run -n tqquanto python -m pytest tests/utils/test_work_reduction_speed_ceiling_probe.py -q
```

Result: `6 passed`, with the existing pytest config warning about unknown `env`.

Decision:

- Do not run the 1.7B oracle-quality gate yet.
- Rerun the 1.7B speed-ceiling gate with the fixed script.
- Only if the corrected speed ceiling clears should we spend time on quality.

## Qwen2.5-7B 8192 Speed-Ceiling Result

Artifacts:

- `benchmark-results/work-reduction-oracle/qwen2p5-7b-8192-speed-ceiling.json`
- `benchmark-results/work-reduction-oracle/qwen2p5-7b-8192-speed-ceiling.md`

Decision: speed ceiling is plausible. Proceed to oracle quality on the same model/context.

Report sanity checks:

- `Synthetic Attention Timing` includes `real_model`.
- `End-To-End Speed Ceiling` uses `real_model`.
- Real prompt history length is `8192`.

Real model timing:

- Model: `Qwen/Qwen2.5-7B-Instruct`
- Config: `28` layers, `28` attention heads, `4` KV heads, head dim `128`
- Mean dense decode step: `20.589 ms`
- Step means:
  - step `0`: `20.544 ms`
  - step `1`: `20.618 ms`
  - step `2`: `20.595 ms`
  - step `3`: `20.598 ms`

Speed ceiling:

| Impl | Active fraction | `p_attn` | Projected speedup at 0% overhead | Projected speedup at 5% overhead | Projected speedup at 10% overhead | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| SDPA | `0.337` | `0.340` | `1.29x` | `1.21x` | `1.14x` | pass at 5% |
| SDPA | `0.350` | `0.340` | `1.28x` | `1.21x` | `1.14x` | pass at 5% |
| SDPA | `0.376` | `0.340` | `1.27x` | `1.19x` | `1.13x` | near miss |
| Eager synthetic | `0.337` | `0.110` | `1.08x` | `1.02x` | `0.97x` | fail |
| Eager synthetic | `0.350` | `0.110` | `1.08x` | `1.02x` | `0.97x` | fail |
| Eager synthetic | `0.376` | `0.110` | `1.07x` | `1.02x` | `0.97x` | fail |

Interpretation:

- This is the first real larger-model result that clears the planned speed-ceiling gate.
- The pass is SDPA-based: estimated attention share is about `34%` of full decode time.
- The eager synthetic estimate does not pass and should not be used as the implementation target.
- The result only proves room; it does not prove a selector can preserve quality.
- The next gate is Qwen oracle quality. Do not implement anything before that.

Next command:

```bash
cd /home/jma/Documents/Alankrit/transformers
CUDA_VISIBLE_DEVICES=0 conda run -n tqquanto python scripts/work_reduction_oracle_probe.py \
  --model-id Qwen/Qwen2.5-7B-Instruct \
  --prompt-token-target 8192 \
  --decode-steps 4 \
  --active-fractions 0.337,0.350,0.376 \
  --block-sizes 16 \
  --recent-window-tokens 2048,3072 \
  --output-json benchmark-results/work-reduction-oracle/qwen2p5-7b-8192-oracle-quality.json \
  --output-md benchmark-results/work-reduction-oracle/qwen2p5-7b-8192-oracle-quality.md
```

## Qwen2.5-7B 8192 Oracle-Quality Diagnostic

Artifacts:

- `benchmark-results/work-reduction-oracle/qwen2p5-7b-8192-oracle-quality.json`
- `benchmark-results/work-reduction-oracle/qwen2p5-7b-8192-oracle-quality.md`

Status: invalid as the official quality gate.

What happened:

- The run completed at `2026-04-27T00:38:59Z`.
- Model: `Qwen/Qwen2.5-7B-Instruct`
- Dtype: `float16`
- Prompt tokens: `8192`
- Decode steps: `4`
- The report decision was `no_runtime_selector_yet`.
- The report used the old hard active-fraction gate of `<=0.25`, but this Qwen gate intentionally tests `0.337`, `0.350`, and `0.376`.
- Step `0` has non-finite dense-reference-derived metrics:
  - retained mass is `nan`
  - decode-logit MSE is `nan`
  - EOS delta is `nan`
  - top-k overlap collapses to `0.0`
  - dense step summary predicts token id `0`, decoded as `!`

Why this is not a selector-quality failure:

- The dense reference itself is numerically invalid on step `0`, so every selector fails stability.
- The report's hard `<=0.25` active-fraction gate is stale for this Qwen gate.
- Therefore this artifact cannot decide whether Qwen work-reduction quality passes or fails.

Useful diagnostic signal:

- Ignoring the invalid step `0` and applying the intended active range, steps `1-3` look strong for the oracle/global selectors:
  - `global_block_mass:f=0.3370:b=16`: max MSE `0.0165`, min top-k `0.8`, argmax stable
  - `global_block_mass:f=0.3500:b=16`: max MSE `0.0151`, min top-k `0.8`, argmax stable
  - `global_block_mass:f=0.3760:b=16`: max MSE `0.0133`, min top-k `0.9`, argmax stable
  - `global_token_mass:f=0.3370`: max MSE `0.0145`, min top-k `0.9`, argmax stable
  - `recent_sink:sink=4:recent=2048`: max MSE `0.1973`, min top-k `0.9`, argmax stable
  - `recent_sink:sink=4:recent=3072`: max MSE `0.1870`, min top-k `0.9`, argmax stable
- This is only diagnostic because the invalid step and layer-local `nan` aggregates remain unresolved.

Probe fix after this diagnostic:

- `scripts/work_reduction_oracle_probe.py` now has `--active-fraction-gate`.
- The logit-quality check now requires both dense reference logits and candidate logits to be finite.
- Future reports can mark non-finite dense reference steps as `invalid_dense_reference` instead of silently treating them as selector failures.

Verification:

```bash
conda run -n tqquanto python -m py_compile scripts/work_reduction_oracle_probe.py tests/utils/test_work_reduction_oracle_probe.py
conda run -n tqquanto python -m pytest tests/utils/test_work_reduction_oracle_probe.py -q
```

Result: `9 passed`, with the existing pytest config warning about unknown `env`.

Next required gate:

- Rerun Qwen speed ceiling in `bfloat16`, because the official quality run should not use the numerically unstable `float16` dense reference.
- Only if the `bfloat16` speed ceiling still clears, rerun oracle quality in `bfloat16` with `--active-fraction-gate 0.376`.

Next command:

```bash
cd /home/jma/Documents/Alankrit/transformers
CUDA_VISIBLE_DEVICES=0 conda run -n tqquanto python scripts/work_reduction_speed_ceiling_probe.py \
  --model-id Qwen/Qwen2.5-7B-Instruct \
  --prompt-token-target 8192 \
  --decode-steps 4 \
  --active-fractions 0.337,0.350,0.376 \
  --selector-overheads 0.00,0.05,0.10 \
  --shape-profiles smollm2 \
  --contexts auto \
  --dtype bfloat16 \
  --warmup-iters 5 \
  --measure-iters 20 \
  --output-json benchmark-results/work-reduction-oracle/qwen2p5-7b-8192-speed-ceiling-bf16.json \
  --output-md benchmark-results/work-reduction-oracle/qwen2p5-7b-8192-speed-ceiling-bf16.md
```

## Qwen2.5-7B 8192 BF16 Speed-Ceiling Result

Artifacts:

- `benchmark-results/work-reduction-oracle/qwen2p5-7b-8192-speed-ceiling-bf16.json`
- `benchmark-results/work-reduction-oracle/qwen2p5-7b-8192-speed-ceiling-bf16.md`

Decision: `bfloat16` speed ceiling was plausible, but the follow-up official `bfloat16` oracle-quality gate has now failed.

Report sanity checks:

- `Synthetic Attention Timing` includes `real_model`.
- `End-To-End Speed Ceiling` uses `real_model`.
- Real prompt history length is `8192`.
- Dtype is `bfloat16`.

Real model timing:

- Model: `Qwen/Qwen2.5-7B-Instruct`
- Config: `28` layers, `28` attention heads, `4` KV heads, head dim `128`
- Mean dense decode step: `20.447 ms`
- Step means:
  - step `0`: `20.469 ms`
  - step `1`: `20.440 ms`
  - step `2`: `20.447 ms`
  - step `3`: `20.432 ms`

Speed ceiling:

| Impl | Active fraction | `p_attn` | Projected speedup at 0% overhead | Projected speedup at 5% overhead | Projected speedup at 10% overhead | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| SDPA | `0.337` | `0.334` | `1.28x` | `1.21x` | `1.14x` | pass at 5% |
| SDPA | `0.350` | `0.334` | `1.28x` | `1.20x` | `1.13x` | pass at 5% |
| SDPA | `0.376` | `0.334` | `1.26x` | `1.19x` | `1.12x` | near miss |
| Eager synthetic | `0.337` | `0.117` | `1.08x` | `1.03x` | `0.98x` | fail |
| Eager synthetic | `0.350` | `0.117` | `1.08x` | `1.03x` | `0.98x` | fail |
| Eager synthetic | `0.376` | `0.117` | `1.08x` | `1.02x` | `0.97x` | fail |

Interpretation:

- The fp16 speed-ceiling signal survives in `bfloat16`.
- The margin is narrow: `0.350` barely clears `1.20x` with `5%` overhead.
- The implementation target must still be SDPA-like; eager synthetic rows do not justify runtime selector work.
- The follow-up `bfloat16` oracle quality gate is now complete and failed.

Completed command:

```bash
cd /home/jma/Documents/Alankrit/transformers
CUDA_VISIBLE_DEVICES=0 conda run -n tqquanto python scripts/work_reduction_oracle_probe.py \
  --model-id Qwen/Qwen2.5-7B-Instruct \
  --prompt-token-target 8192 \
  --decode-steps 4 \
  --active-fractions 0.337,0.350,0.376 \
  --active-fraction-gate 0.376 \
  --block-sizes 16 \
  --recent-window-tokens 2048,3072 \
  --dtype bfloat16 \
  --output-json benchmark-results/work-reduction-oracle/qwen2p5-7b-8192-oracle-quality-bf16.json \
  --output-md benchmark-results/work-reduction-oracle/qwen2p5-7b-8192-oracle-quality-bf16.md
```

## Qwen2.5-7B 8192 BF16 Oracle-Quality Result

Artifacts:

- `benchmark-results/work-reduction-oracle/qwen2p5-7b-8192-oracle-quality-bf16.json`
- `benchmark-results/work-reduction-oracle/qwen2p5-7b-8192-oracle-quality-bf16.md`

Decision: hard oracle-quality gate failed. Do not implement a runtime selector from this result.

Validity checks:

- Model: `Qwen/Qwen2.5-7B-Instruct`
- Dtype: `bfloat16`
- Prompt tokens: `8192`
- Decode steps: `4`
- Active fraction gate: `0.376`
- Dense reference was finite on all steps.
- No selector/candidate produced non-finite logits.

Headline:

- The report decision was `no_runtime_selector_yet`.
- `15` selector-step rows cleared the hard gate, but `0` selector configurations cleared all `4` decode steps.
- The best block/global selectors preserved median layer-local post-`o_proj` error, but failed one or two decode steps by logit MSE.
- The best simple implementable selector, `recent_sink:sink=4:recent=3072`, kept final logits under the MSE gate on every step, but failed the layer-local median post-`o_proj` relative L2 gate on every step.
- Random same-fraction baselines were much worse, so the attention signal is real. It is just not stable enough to authorize implementation under the hard gate.

Selector stability:

| Selector | Active hist frac | Passed steps | Failed steps | Max MSE | Min top-k | Layer post rel L2 median | Main failure |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| `global_block_mass:f=0.3760:b=16` | `0.374` | `0,1,3` | `2` | `0.585789` | `0.800` | `0.0771` | Step `2` MSE |
| `global_block_mass:f=0.3500:b=16` | `0.348` | `0,3` | `1,2` | `0.900147` | `0.800` | `0.0824` | Steps `1,2` MSE |
| `global_block_mass:f=0.3370:b=16` | `0.335` | `0,2,3` | `1` | `0.919634` | `0.800` | `0.0850` | Step `1` MSE |
| `global_token_mass:f=0.3760` | `0.376` | `0,2,3` | `1` | `0.646709` | `0.800` | `0.0803` | Step `1` MSE; token oracle is not implementation-ready |
| `global_token_mass:f=0.3500` | `0.350` | `0,3` | `1,2` | `0.834104` | `0.800` | `0.0854` | Steps `1,2` MSE; token oracle is not implementation-ready |
| `recent_sink:sink=4:recent=3072` | `0.375` | none | `0,1,2,3` | `0.163465` | `0.800` | `0.1394` | Layer-local median rel L2 |
| `recent_sink:sink=4:recent=2048` | `0.250` | none | `0,1,2,3` | `0.335449` | `0.800` | `0.1684` | MSE on some steps plus layer-local median rel L2 |

Dense decode sanity:

| Step | Decode input | Dense argmax |
| ---: | --- | --- |
| `0` | `\n\n` | `The` |
| `1` | `The` | ` cat` |
| `2` | ` cat` | `\n\n` |
| `3` | `\n\n` | `The` |

Interpretation:

- The Qwen result is not a measurement failure. It is the official negative quality gate.
- The speed ceiling was real, but only if a selector could safely keep roughly `33.7-37.6%` of history with low overhead.
- The oracle could not find one implementable selector that was stable across all four decode steps.
- `recent_sink:3072` is tempting because final logits look acceptable, but accepting it would mean weakening the layer-local correctness bar after seeing the result. That is exactly how this project would go in circles.
- The correct engineering decision is to stop GPU-latency work-reduction implementation here.

Next decision:

- Do not build a runtime selector.
- Do not run another Qwen selector sweep unless the decision is explicitly changed to relax the layer-local gate as a product tradeoff.
- If continuing the project, pivot to a separate memory/capacity plan with its own scorecard instead of another latency variant.
