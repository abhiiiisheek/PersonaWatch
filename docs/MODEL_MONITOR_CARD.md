# Model Monitor Card

## Intended use

PersonaWatch estimates the probability that the next response will exhibit sycophancy or hallucination, based partly on internal activation projections.

## Not intended for

- autonomous enforcement without human oversight;
- claims about consciousness or genuine personality;
- use across untested model families;
- replacing factual verification;
- high-stakes deployment without external validation.

## Inputs

- final prompt-token hidden states;
- extracted persona vectors;
- temporal projection features;
- nuisance variables such as prompt length.

## Outputs

Per-trait risk probabilities and evaluation artifacts.

## Failure modes

- explicit wording can dominate projections;
- calibration may fail under domain shift;
- vectors may vary across extraction prompts and seeds;
- correlated traits may not be distinguishable;
- quantization and fine-tuning may change representations;
- low false-positive performance may be poor despite high pooled AUROC.

## Required reporting

Model and tokenizer revision, activation layer, vector extraction data, seed, precision, label source, test domains, confidence intervals, and fixed-FPR recall.
