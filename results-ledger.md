# TurboQuant KV Cache Results Ledger

This is not a fifth blog post.

It is the evidence ledger behind the series. Use it when you want to check which result justified which editorial claim without putting every benchmark table inside the articles.

## How To Read This

Each row answers:

- What were we trying to prove?
- What did the benchmark actually show?
- What decision did that force?
- Which post uses the lesson?

The important discipline is that memory, latency, primitive speed, and quality are different scorecards.

## Main Evidence Matrix

| Path | Question | Key Result | Decision | Used In |
| --- | --- | --- | --- | --- |
| Storage-oriented quantized cache baselines | Does a smaller stored KV cache automatically make generation faster? | `quanto` reduced cache footprint from `50.911 MiB` to `0.913 MiB`, while latency increased from `2.250 s` to `3.912 s`. | Storage compression is real, but it is not the same as attention execution speed. | Part 1 |
| Stable compressed-key baseline | Can a coherent compressed-key attention path exist inside the local eager stack? | The `reference` path stayed coherent enough to serve as the comparison anchor, but it was not a final latency win. | Keep as an internal baseline and stop treating every new variant as a public path. | Parts 1-3 |
| Early hybrid/saliency/anchor variants | Can more selective correction logic improve the value path enough? | Added bookkeeping and complexity without removing enough dominant work. | Reject as forward latency paths. Keep only the lesson that value work must be structurally reduced. | Part 2 |
| Summary-only historical values | Can chunk means replace historical values cheaply? | Faster only because too much information was removed. | Reject as "fast because wrong." | Part 2 |
| Active chunk background | Can active exact chunks plus inactive summaries preserve quality and reduce value work? | Decode `2048` went from `54.607 ms` reference to `1148.843 ms`; value decode went from `9.080 ms` to `1079.421 ms`. | Reject the implementation shape. The approximation argument was not a runtime proof. | Part 2 |
| Vectorized active background Spike A | Was the active-chunk idea salvageable if the hot path was vectorized? | Active fraction stayed low, but value decode regressed from `11.906 ms` to about `26 ms`; long-context latency became about `25%` worse; fidelity regressed. | Freeze eager value-path variants. Do not run Spike B. | Part 2 |
| Exact weighted value decode | Could algebra remove waste in the stable reference value path? | Correctness passed, but `value_decode_sec` improved only about `2.9%`; this missed the `>=30%` value-decode win bar. | Keep as baseline hygiene, not a performance breakthrough. | Parts 2-3 |
| Eager primitive feasibility | Was the compressed primitive close enough to dense attention before writing kernels? | Reference compressed attention was roughly `12x` to `24x` slower than dense; encode-one-token cost was about `0.65 ms` to `0.84 ms`. | Kill more eager primitive variants. Only a fused proof could still answer the low-level question. | Part 3 |
| Fused packed-codebook logits K0/K0.2 | If eager overhead is removed, can packed-codebook main logits beat dense FP16 logits by enough? | Best K0.2 tile reached `1.56x` at `8192` and `1.99x` at `16384`, but the gate required `>=2x` at both, before softmax/values/residual/update costs. | Stop packed-codebook fused-kernel integration. | Part 3 |
| Hardware-friendly int4 K/V | Could simpler symmetric/affine int4 K/V be accurate enough for a future kernel? | Byte gates passed: `3.56x` symmetric, `3.20x` affine. Real-KV decode-logit MSE failed badly: `1.739284` and `1.360282` versus required `<=0.25`. | Stop HFKV-K0 before kernel work. | Part 4 |
| SmolLM2 work reduction | If we keep only about `34-38%` of history, can quality and speed both pass? | Quality became stable around `0.337-0.376` active fraction, but attention share was only about `13.5-20.1%` of full decode, so projected speedup did not reach `1.20x`. | Kill SmolLM2 latency work-reduction. Larger models only if speed ceiling passes first. | Part 4 |
| Qwen2.5-7B speed ceiling | On a larger real model at `8192` tokens, is there enough attention work to remove? | BF16 dense decode was about `20.447 ms`; `p_attn=0.334`; projected speedup at 5% overhead was `1.21x` for `f=0.337` and `1.20x` for `f=0.350`. | Speed ceiling passed. Proceed to oracle quality only, no implementation yet. | Part 4 |
| Qwen2.5-7B oracle quality | Could an implementable selector preserve quality while keeping about `34-38%` of history? | `15` selector-step rows passed, but `0` selector configurations passed all `4` decode steps. Best simple recent/sink had max MSE `0.163465`, but failed layer-local median relative L2. | Do not build runtime selector. Stop GPU decode-latency work-reduction. | Part 4 |

## Lessons By Category

### Storage

Storage compression can be excellent while latency gets worse.

Use storage metrics for storage goals:

- cache bytes per token
- total cache footprint
- maximum context before OOM
- batch size at fixed VRAM
- throughput under memory pressure

Do not use those metrics alone to claim decode speed.

### Eager Runtime

Eager PyTorch paths are unforgiving for long-context cache experiments.

The repeated failure pattern was:

- more metadata
- more gathers
- more small reductions
- more per-chunk work
- more Python-level orchestration

That can erase the benefit of touching fewer tokens.

### Primitive Proofs

A compressed primitive has to beat the real dense primitive, not its own eager prototype.

The fused K0 result was useful because it removed most eager overhead and still missed the dense-speed bar. That prevented a much larger integration project with weak upside.

### Quality Gates

Argmax agreement is not enough.

The project repeatedly found tempting near-passes:

- HFKV preserved argmax but failed logit MSE badly.
- Qwen recent/sink kept final logits under MSE but failed layer-local relative L2.
- Some selector rows passed, but no selector family was stable across all decode steps.

The rule that prevented circles was:

> pass the gate defined before the result, or stop.

### Final State

Closed as GPU decode-latency implementation paths:

- eager TurboQuant-family variants
- packed-codebook fused integration
- hardware-friendly int4 K/V kernel work
- Qwen work-reduction selector implementation

Still potentially useful as separate tracks:

- memory/capacity compression
- exact codec cleanup
- benchmark/reporting discipline
- the failure map for future long-context work

