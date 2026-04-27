# TurboQuant KV Cache Evidence

This repository is the public evidence companion for a dev.to series on TurboQuant-style KV-cache and long-context attention experiments in a local Hugging Face `transformers` fork.

The articles live on dev.to.

This repo keeps the audit trail behind the claims.

## What This Repo Contains

- [results-ledger.md](results-ledger.md): compact map from experiment to result to decision.
- [evidence/benchmark-summaries](evidence/benchmark-summaries): curated benchmark summaries, with [a reading-order index](evidence/benchmark-summaries/README.md).
- [assets](assets): SVG diagrams used by the article series.
- [evidence/source-manifest.md](evidence/source-manifest.md): where the copied summaries came from.

## What This Repo Excludes

- Blog article bodies. Those are published on dev.to.
- Internal planning documents.
- The full experimental `transformers` fork.
- Raw benchmark JSON artifacts.
- Any production TurboQuant implementation.

The source workspace had hundreds of MiB of raw artifacts and a dirty experimental `transformers` tree. This repo intentionally keeps only the readable evidence needed to audit the public claims.

## High-Level Result

The latency-oriented paths were closed:

- eager TurboQuant-family variants
- packed-codebook fused-kernel integration
- hardware-friendly int4 K/V kernel work
- Qwen work-reduction selector implementation

The useful surviving tracks were:

- storage/capacity as a separate product goal
- exact codec cleanup as baseline hygiene
- benchmark methodology and decision gates
- a failure map for future long-context work

## Dev.to Series

Add the published URLs here after the posts go live:

1. `A Smaller KV Cache Did Not Make Transformers Faster`
2. `When A Good Approximation Still Loses`
3. `Beating Eager TurboQuant Was Not Enough`
4. `The Last Pivot: Quality Gates Beat Wishful Speedups`

Use [results-ledger.md](results-ledger.md) for the compact evidence map behind the posts.

## Evidence Policy

For each serious path, this repo keeps:

- the headline benchmark summary
- the gate that mattered
- the decision that followed
- the lesson reused in the article

This is a public evidence archive, not a full reproducibility package.
