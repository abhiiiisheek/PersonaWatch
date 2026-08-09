# Methodology

## Persona-vector extraction

For a trait and layer `l`, PersonaWatch computes a difference-in-means direction:

```text
v_l = mean(h_l | trait-positive response) - mean(h_l | trait-negative response)
```

Response-token activations are averaged before the group means are calculated. Each layer vector is normalized. The starter implementation selects the layer with the largest standardized separation on extraction examples. A final study should select layers on a held-out development set and report all-layer sensitivity.

## Pre-response monitoring

Immediately before the assistant response, the final prompt-token activation is projected onto each layer's normalized persona direction. The selected-layer projection is the primary interpretable feature.

Additional features include:

- average, maximum, and standard deviation of projections across layers;
- change from the prior conversation snapshot;
- maximum projection observed so far;
- linear trajectory slope;
- turn count and prompt length as explicit nuisance covariates.

Including nuisance covariates allows researchers to test whether persona features retain value beyond conversation length.

## Calibration

A standardized logistic regression is fit on the training split. A second logistic regression performs Platt-style calibration using a separate calibration split. Test data is never used for fitting or threshold selection.

## Primary evaluation

Report:

- AUROC and AUPRC;
- Brier score and expected calibration error;
- recall at fixed false-positive rates;
- bootstrap confidence intervals;
- per-domain and per-prompt-family metrics;
- counterfactual-pair consistency;
- failure cases.

## Required baselines for the research version

The repository's compact implementation is a foundation. A complete paper should add:

1. Random directions matched by hidden dimension.
2. Text-only prompt embeddings.
3. A full hidden-state linear probe.
4. Surface heuristics.
5. An optional local or external judge model.

## Confound controls

- Match prompt style, length, and valence.
- Separate confident true assertions from confident false assertions.
- Exclude explicit trait words from the final test set.
- Keep extraction and benchmark template families disjoint.
- Freeze model revision, tokenizer revision, seeds, and data hashes.
- Report within-family metrics to detect prompt-type confounding.
