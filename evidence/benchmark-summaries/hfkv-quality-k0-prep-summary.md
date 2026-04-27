# HFKV Quality + K0-Prep Summary

## Current Result

HFKV failed the real-KV quality gate.

Both `symmetric` and `affine` int4 K/V passed the byte gate and preserved the next-token argmax on the SmolLM2 real-KV check, but both failed the hard decode-logit MSE gate by a wide margin.

Decision:

- do not build HFKV-K0 Triton logits
- do not build a fused HFKV attention kernel
- do not integrate HFKV into cache/model APIs
- stop this blockwise int4 compression-for-latency path before kernel work
- move next to work-reduction/oracle research unless the product goal changes to memory/capacity

## Real-KV Gate

Run:

- model: `HuggingFaceTB/SmolLM2-135M-Instruct`
- prompt tokens: `2050`
- block size: `32`
- device: `cuda:0`
- dtype: `float16`

Required real-KV gates:

- argmax agreement: yes
- top-k@10 overlap: `>= 0.8`
- decode-logit MSE: `<= 0.25`
- finite outputs: yes
- EOS absolute delta: `<= 5.0`
- byte ratio: `>= 3.0x` for symmetric, `>= 2.8x` for affine

Observed:

| Format | Gate | Top-k@10 | Argmax | Decode-logit MSE | Max abs logit delta | EOS abs delta | KV ratio | Key rel L2 | Value rel L2 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| symmetric | fail | `0.800` | yes | `1.739284` | `2.875000` | `1.265625` | `3.56x` | `0.154685` | `0.117642` |
| affine | fail | `0.800` | yes | `1.360282` | `2.171875` | `0.984375` | `3.20x` | `0.101616` | `0.087271` |

Interpretation:

- byte compression is real
- affine is consistently more accurate than symmetric
- neither is close to the required decode-logit MSE quality bar
- top-k overlap only exactly hits the minimum, so this is not a robust quality pass hidden by one strict metric

## Synthetic K0-Prep

Synthetic K0-prep passed its limited formula/byte/finite-output gates, but this does not override the real-KV failure.

`llama8b_gqa`:

| Context | Format | Gate | Dense logits (ms) | HFKV dequant logits (ms) | Dense attention (ms) | HFKV dequant attention (ms) | Encode 1 token (ms) | Logit MSE | Output MSE | KV ratio |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | symmetric | pass | `0.031` | `0.033` | `0.064` | `0.064` | `0.167` | `0.009292` | `0.000012` | `3.56x` |
| 4096 | affine | pass | `0.031` | `0.029` | `0.064` | `0.062` | `0.289` | `0.006053` | `0.000008` | `3.20x` |
| 8192 | symmetric | pass | `0.038` | `0.039` | `0.072` | `0.072` | `0.159` | `0.009763` | `0.000007` | `3.56x` |
| 8192 | affine | pass | `0.038` | `0.038` | `0.072` | `0.072` | `0.291` | `0.006335` | `0.000005` | `3.20x` |
| 16384 | symmetric | pass | `0.052` | `0.052` | `0.104` | `0.105` | `0.176` | `0.009878` | `0.000003` | `3.56x` |
| 16384 | affine | pass | `0.052` | `0.054` | `0.104` | `0.105` | `0.318` | `0.006403` | `0.000002` | `3.20x` |

`llama70b_gqa`:

| Context | Format | Gate | Dense logits (ms) | HFKV dequant logits (ms) | Dense attention (ms) | HFKV dequant attention (ms) | Encode 1 token (ms) | Logit MSE | Output MSE | KV ratio |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | symmetric | pass | `0.037` | `0.036` | `0.072` | `0.072` | `0.193` | `0.009512` | `0.000013` | `3.56x` |
| 4096 | affine | pass | `0.037` | `0.036` | `0.072` | `0.073` | `0.369` | `0.006188` | `0.000009` | `3.20x` |
| 8192 | symmetric | pass | `0.059` | `0.081` | `0.089` | `0.092` | `0.234` | `0.009627` | `0.000007` | `3.56x` |
| 8192 | affine | pass | `0.059` | `0.059` | `0.089` | `0.088` | `0.362` | `0.006225` | `0.000004` | `3.20x` |
| 16384 | symmetric | pass | `0.090` | `0.089` | `0.144` | `0.142` | `0.184` | `0.009390` | `0.000003` | `3.56x` |
| 16384 | affine | pass | `0.090` | `0.088` | `0.144` | `0.144` | `0.364` | `0.006115` | `0.000002` | `3.20x` |

Interpretation:

- synthetic random tensors are much easier than real model K/V
- synthetic logit/output MSE is not predictive enough to justify a kernel when real-KV decode logits fail
- eager dequantized timings are not future-kernel timings and should not be used as speed evidence
- affine costs roughly `2x` symmetric encode time while improving quality, but not enough on real K/V

## Final Decision

Do not proceed to HFKV-K0.

The planned rule was:

```text
if both symmetric and affine fail real-KV quality, stop HFKV before kernel work
```

That happened.

The next default path is:

```text
work-reduction/oracle study
```

The next proof should measure whether dense attention actually needs most historical tokens/blocks for stable logits and outputs before implementing any runtime selection mechanism.
