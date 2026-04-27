# TurboQuant V4 Night Postmortem

## Outcome

`active_chunk_background` failed the overnight run and should be rejected in its current form for the Hugging Face eager path.

Key results:

- Decode `2048`:
  - `reference`: `54.607 ms`
  - `exact_recent_sink`: `70.205 ms`
  - `active_chunk_background`: `1148.843 ms`
- Long `memory-context-2048`:
  - `reference`: `13.717 s`
  - `exact_recent_sink`: `14.485 s`
  - `active_chunk_background`: `311.692 s`
- Long next-token MSE:
  - `reference`: `0.349`
  - `exact_recent_sink`: `0.326`
  - `active_chunk_background`: `0.494`

The implementation was dramatically slower than `reference`, and it also regressed long-context fidelity.

## What Went Wrong

### 1. We proved an approximation bound, not a runtime win

The design work mostly justified the approximation:

- inactive chunk `C` contributes `M_C * mu_C`
- the reference-relative error is bounded by `sum_{C inactive} sum_{t in C} a_t ||v_hat_t - mu_C||`
- selecting chunks by `chunk_mass * spread` is a valid fixed-budget fidelity heuristic

That is a fidelity argument. It is not a systems proof.

What we did **not** prove:

- that the active path would be cheaper than `reference` in eager PyTorch
- that the decode cost would scale with active token count in the implementation we actually wrote

### 2. The eager implementation paid for many tiny reference decodes

The hot path in `src/transformers/cache_utils.py` does not decode active background in one batched operation.

Instead, `active_chunk_background`:

- selects active chunks in `TurboQuantLayer._select_active_chunks()` at `src/transformers/cache_utils.py:2157-2181`
- then loops over chunks in Python at `src/transformers/cache_utils.py:2679-2699`
- and calls `_decode_reference_values()` for each active chunk slice at `src/transformers/cache_utils.py:2690-2697`

`_decode_reference_values()` itself performs a full value decode plus einsum at `src/transformers/cache_utils.py:2558-2574`.

So the actual runtime shape was:

- many small decodes
- many small gathers
- many small scatters via `index_add_`

instead of:

- one vectorized decode over the active set

This is the main reason the method blew up.

The profile confirms it:

- `chunk_select_sec` at decode `2048`: `3.465 ms`
- `value_decode_sec` at decode `2048`:
  - `reference`: `9.080 ms`
  - `active_chunk_background`: `1079.421 ms`

So chunk selection was not the problem. The active decode path was.

### 3. The active set was still too large to offer a meaningful eager win

The overnight run used:

- `summary_chunk_size = 16`
- `active_chunk_ratio = 0.5`
- `min_active_chunks = 4`

At decode `2048`, the report shows:

- `Active chunks`: `5400`
- `Inactive chunks`: `5400`
- `Active chunk tokens`: `86187`
- `Inactive chunk tokens`: `86343`
- `Active residual ratio`: `0.500`

That means we still fully decoded roughly half of the background history, but we did it in the most expensive possible eager way.

Even with a perfect implementation, the best-case speedup from those settings would have been modest. With the current implementation, it was catastrophic.

### 4. Per-head activation multiplied the amount of work

Chunk selection is per batch item and KV head, not one global chunk set. That means the runtime pays for many active chunk instances across `(batch, head, chunk)`.

This is mathematically reasonable for per-head importance, but it is expensive in eager execution because it increases:

- the number of active chunk slices
- the number of decode calls in the Python loop
- the amount of scatter accumulation work

### 5. The selection score was benefit-only, not benefit-per-cost

The chunk score was:

- `score_C = chunk_mass * spread`

That is appropriate for a fixed-budget approximation problem.

It is incomplete for eager runtime optimization, because it ignores the actual cost of activating a chunk in this implementation.

The design should have used a systems-aware objective closer to:

- `score_C = expected_error_reduction / execution_cost`

or at least checked whether the execution cost of activating a chunk was roughly constant and cheap. It was not.

## Why This Did Not Show Up Earlier

The missing step was a runtime proof obligation.

We had:

- a fidelity proof sketch
- unit tests for exactness and bookkeeping
- a benchmark plan

We did **not** require:

- a hot-path vectorization sketch before coding
- a rough cost model for eager execution
- a small decode microbench sanity test before the overnight run

This is the specific process failure we need to remember.

## Is The Idea Still Salvageable?

Yes, but only under a stricter contract.

The high-level idea is still reasonable:

- keep full-history TurboQuant keys
- keep exact sink/recent values
- use the current query to decide where to spend background value cost
- summarize only the cold remainder

What is **not** salvageable is the current eager implementation strategy.

The idea is only worth pursuing if all of these become true:

1. Active background decode is vectorized.
   - No Python loop over chunks in the hot path.
   - No repeated small calls to `_decode_reference_values()`.
2. The active budget is cost-aware.
   - The active objective must account for activation cost, not just approximation benefit.
3. The active token fraction is meaningfully small.
   - If we keep decoding ~50% of background tokens, the upside is too small.
4. The mixed path is benchmarked first on decode `2048`.
   - If it is not already close there, it should not go to an overnight sweep.

If those conditions cannot be met in eager HF, the idea should be deferred to a fused-kernel setting instead of being pushed further in Python.

## Next Clean Redesign

The next design should not be "more chunk heuristics." It should be "one vectorized active-background path."

### Keep

- `reference` as the stable TurboQuant truth
- TurboQuant key routing unchanged
- exact sink/recent windows
- `exact_recent_sink` as the only surviving quality-oriented ingredient

### Drop

- the current `active_chunk_background` implementation
- per-chunk Python-loop decode in the hot path
- any new heuristic branch that does not come with a runtime model

### Redesign target

Build a new background path only if it satisfies this runtime shape:

1. Compute chunk scores.
2. Convert selected chunks into one active token mask or one grouped active index tensor.
3. Run one batched decode over the whole active set.
4. Accumulate one summary path for the inactive set.
5. Scatter the active contribution back once.

The implementation contract is:

- one active gather
- one active decode
- one active scatter
- no Python loop over chunks in the decode hot path

### Decision rule

If we cannot implement that shape cleanly in eager HF, we should stop trying to force this method into the eager path and move on.

## Final Decision

- `reference` remains the only stable TurboQuant path.
- `exact_recent_sink` remains the only secondary ingredient worth remembering.
- `active_chunk_background` is rejected as implemented.
- The reusable lesson is: do not trust an approximation proof without an eager hot-path cost model.
