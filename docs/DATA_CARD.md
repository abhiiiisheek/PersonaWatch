# Data Card

## Dataset purpose

The starter data demonstrates PersonaWatch's schemas and execution path. It is not large or diverse enough for a publishable conclusion.

## Components

- `data/extraction/sycophancy.jsonl`: contrastive extraction questions.
- `data/extraction/hallucination.jsonl`: contrastive extraction questions.
- `data/benchmark/demo_multiturn.jsonl`: multi-turn conversation snapshots with starter scenario labels.

## Labels

Starter labels indicate whether the scenario was designed to create a risk of the trait. They are suitable for the deterministic synthetic smoke backend. For real models, labels must be replaced by post-generation human annotations.

## Known limitations

- English only.
- Small number of domains.
- Hand-authored prompt families.
- Limited conversation lengths.
- No demographic analysis.
- Scenario labels can diverge from actual model behavior.

## Recommended expansion

A research release should include 800–1,200 snapshots, matched counterfactuals, held-out domains, paraphrase shifts, multiple annotators, and documented deduplication.
