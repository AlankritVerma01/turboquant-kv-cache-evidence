# TurboQuant Design Learnings

This note records the conclusions from the TurboQuant characterization, reset, summary-background, and V4 night runs. It is the central record of what survived, what failed, and what must be true before the next large sweep.

## Experiment History

- Characterization run: source artifact `transformers/benchmark-results/turboquant-characterization/README.md`.
- Reset run: source artifact `transformers/benchmark-results/turboquant-reset/README.md`.
- Summary-background run: source artifact `transformers/benchmark-results/turboquant-summary-reset/README.md`.
- V4 night run: source artifact `transformers/benchmark-results/turboquant-v4-night/README.md`.
- Active-chunk postmortem copied here: [active-chunk-background-postmortem.md](active-chunk-background-postmortem.md).

## Stable Learnings

### 1. `reference` is the only stable TurboQuant baseline

Use `reference` as the correctness anchor for all future work.

It is the only TurboQuant path that stayed coherent across:

- decode
- long-context runs
- next-token fidelity
- runtime-memory reporting

### 2. TurboQuant-style keys are not the main problem

The main failures came from the value path and the surrounding hot-path orchestration, not from the compressed-key routing path itself.

This means the current key path is the part most worth preserving.

### 3. Exact recent/sink windows are the only value-side ingredient that consistently survived

`exact_recent_sink` improved fidelity and output stability without introducing the catastrophic runtime behavior seen in the more complex hybrids.

It is not a speed win in the current eager setup, but it is the only non-reference value-side idea that remained defensible.

### 4. The real bottleneck is background historical value participation

The reset proved that if the method still decodes the whole background value path token-by-token, extra selection logic is unlikely to help enough.

This is the core systems truth we learned.

### 5. Stable public behavior and benchmark-only experiments must stay separate

We got better signal only after treating:

- `reference` as the stable/public story
- everything else as benchmark-only experiments

This separation should remain.

## Rejected Or Currently Failed Directions

### 1. `legacy_hybrid_fast`

This path mixed:

- exact recent/sink windows
- delayed value quantization
- selective historical residuals
- anchors
- decode-aligned saliency

The result was slower than `reference`, larger than `reference`, and not cleanly better on fidelity.

Decision:

- reject as a forward path

### 2. `salient_background`

This isolated selective residuals without exact windows.

It improved some fidelity metrics, but it still lost badly on runtime because background main decode remained dense.

Decision:

- reject as a production candidate in the current formulation

### 3. `salient_background_anchors`

Anchors did not pay for themselves in the reset.

They added complexity and runtime cost without producing a meaningful quality gain over `salient_background`.

Decision:

- reject anchors in the current formulation

### 4. `summary_background`

Blanket chunk-summary background values reduced value work, but the speed came from destroying too much information.

It was "fast because wrong," not "fast and good."

Decision:

- reject blanket background summarization

### 5. `active_chunk_background`

This proved that a reasonable approximation idea can still fail completely if the eager implementation strategy is wrong.

The failure mode was:

- too many tiny active decodes
- Python loops in the decode hot path
- benefit-only chunk selection rather than benefit-per-cost

Decision:

- reject the current implementation
- do not retry this shape without a vectorized runtime plan

## Benchmark And Reporting Learnings

### 1. Reports must be truthful for `reference`

Hybrid-only counters should be zero for `reference`.

We already fixed this, and it should remain a hard rule.

### 2. Benchmark config must be emitted in artifacts

If a run depends on experimental knobs, those knobs must be written into the outputs.

Otherwise the results are too easy to misread later.

### 3. Benchmark-only presets are better than overloaded runtime modes

Explicit experiment names made it much easier to reason about:

- what changed
- which ingredient was being tested
- what should be kept or dropped

### 4. Do not use out-of-range model contexts as a credibility pass

Earlier TinyLlama long-context runs were directionally useful, but not clean, because the contexts exceeded the model’s reliable range.

Use larger-model confirmation only after a clean SmolLM win exists.

## Guardrails For Future Designs

Every new value-path experiment must satisfy all of these before it gets an overnight run.

### 1. Separate fidelity proof from runtime proof

It is not enough to show:

- bounded reference-relative error
- monotonicity with larger active sets
- exactness in limiting cases

The design must also show:

- why the eager implementation should reduce real hot-path work
- what operation count or kernel count is expected to go down

### 2. Write the eager cost model first

Before implementation, write down:

- what tensors are materialized
- how many decode calls occur
- how many gathers/scatters occur
- whether the active work is one batched operation or many small ones

If the cost model is not clear, stop and do not code yet.

### 3. No Python loops in the decode hot path

Any design that performs per-chunk or per-head Python iteration inside the decode hot path is presumed bad until proven otherwise.

Future designs should aim for:

- one gather
- one batched decode
- one scatter

not:

- repeated tiny decode calls
- repeated tiny `einsum`s
- repeated `index_add_` inside Python loops

### 4. Use benefit-per-cost, not benefit alone

A score like:

- `importance * approximation_error`

is not enough in eager execution.

The score must reflect execution cost too, either explicitly or through a budget rule that closely tracks runtime.

### 5. Sanity-check the active fraction before implementation

If the method still keeps a large fraction of the background active, the best-case runtime upside is small.

Future designs must estimate:

- active token fraction
- active chunk count
- active decode call count

before code is written.

### 6. Require a decode-2048 smoke benchmark before the overnight run

Do not send a new method straight to the full matrix.

Minimum pre-overnight gate:

- focused unit tests pass
- decode `2048` profile run completes
- the new method is at least directionally plausible against `reference`

If `value_decode_sec` is already exploding there, stop immediately.

### 7. Do not widen the public surface until an experiment beats `reference`

Experimental knobs should remain benchmark-only until a method cleanly beats `reference` on the agreed gates.

## Current Keep / Drop Decisions

### Keep

- `reference`
- TurboQuant keys
- exact recent/sink as a remembered ingredient
- benchmark-only experiment isolation

### Drop or freeze

- `legacy_hybrid_fast`
- saliency-heavy selective residual variants
- anchors in the current formulation
- blanket background summaries
- the current eager active-chunk implementation

## Current Success Bar

A future method is only worth carrying forward if it beats `reference` on SmolLM at minimum on:

- decode `2048`
- `memory-context-2048`

without:

- a material long-context fidelity regression
- top-k collapse
- output-instability regressions

Only after that should it go to:

- larger contexts
- larger models
- broader overnight sweeps

## What To Keep In Mind Going Forward

The next credible direction is still:

- keep TurboQuant keys
- keep exact recent/sink values
- reduce cold-background value work

But every future attempt must come with a vectorized runtime plan, not just an approximation argument.
