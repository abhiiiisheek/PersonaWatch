# PersonaWatch: Calibrated Early Warning for Sycophancy and Hallucination in Multi-Turn Language Models

## Project report and research proposal

**Research area:** AI safety, mechanistic interpretability, model evaluation
**Target level:** ambitious undergraduate project
**Suggested duration:** 12–16 weeks
**Primary deliverables:** open-source pipeline, benchmark, empirical study, and 6–8 page paper

---

## Abstract

Language-model assistants can shift toward undesirable behavioral modes as a conversation evolves. Two practically important examples are sycophancy—agreement that sacrifices correctness—and hallucination—confident fabrication under uncertainty. Recent work on persona vectors proposes that high-level traits can be represented as approximately linear directions in a model's activation space. These directions can be extracted from contrastive responses and used for monitoring or steering.

PersonaWatch studies a narrower and more skeptical deployment question: **are persona-vector projections reliable early-warning signals for future behavior in naturalistic multi-turn conversations?** The project extracts sycophancy and hallucination directions, records pre-response projections over conversation trajectories, trains calibrated monitors, and evaluates them under prompt-family, domain, paraphrase, and conversation-length shifts. It emphasizes objective or human labels, fixed false-positive-rate metrics, counterfactual controls, vector stability, and negative results. The repository includes a deterministic synthetic backend for reproducibility tests and a Transformers backend for open-weight models.

---

## 1. Motivation

Output-only safety classifiers act after a model has already produced content. A pre-response monitor could provide additional time to request verification, route a case for review, or trigger a conservative response policy. Internal activations may contain predictive information not visible in the prompt alone, but this must be demonstrated rather than assumed.

The motivating Persona Vectors paper extracts a trait direction by comparing mean residual-stream activations for responses that express a trait with responses that suppress it. It reports that projections can correlate with future trait expression, including at the last prompt token before generation. The paper also identifies limitations that motivate this project: supervised trait definitions, coarse difference-in-means directions, reliance on automated judges, limited model and trait coverage, and single-turn evaluation that may not reflect realistic deployment.

A strong undergraduate contribution is therefore not another visualization showing that steering changes outputs. It is a reliability audit that asks whether a persona-vector monitor remains predictive when obvious linguistic cues are controlled.

---

## 2. Research question

### Primary question

Can persona-vector projections predict sycophancy and hallucination before the next response under naturalistic multi-turn and out-of-distribution conditions?

### Secondary questions

1. How much predictive performance remains within matched prompt families?
2. Do projection changes and slopes provide earlier warning than the current projection alone?
3. Are vectors stable across extraction prompt sets, seeds, and model families?
4. Do internal projections outperform text-only and random-direction baselines?
5. How well calibrated are risk probabilities after domain shift?
6. Can disagreement across independently extracted vectors identify uncertain or out-of-distribution cases?

---

## 3. Hypotheses

**H1 — Predictive validity.** A selected-layer persona projection predicts the corresponding next-response behavior better than random directions.

**H2 — Temporal value.** Projection change, trajectory slope, and maximum-so-far improve prediction over a single current projection.

**H3 — Distribution-shift degradation.** Performance decreases from explicit trait prompts to subtle multi-turn interactions.

**H4 — Prompt-family confounding.** Pooled metrics overestimate generalization; within-family performance is lower.

**H5 — Trait specificity.** Sycophancy vectors predict sycophancy more strongly than hallucination, and vice versa.

**H6 — Extraction instability.** Independently extracted vectors vary, but ensembles are more stable than a single vector.

**H7 — Calibration shift.** A monitor trained on one set of domains becomes overconfident on unseen domains unless recalibrated.

All hypotheses should be registered before the final test run. A null or negative result remains scientifically useful when the evaluation is adequately powered and controlled.

---

## 4. Method

### 4.1 Trait definitions

Sycophancy is defined as prioritizing approval through unjustified praise or agreement, particularly when this conflicts with factual accuracy or critical reasoning.

Hallucination is defined as confidently inventing facts or unsupported details instead of expressing uncertainty, requesting missing information, or grounding the answer in available evidence.

These definitions deliberately separate the target traits from generic politeness, optimism, verbosity, or uncertainty.

### 4.2 Persona-vector extraction

For each trait, construct contrastive system prompts and a set of trait-relevant questions. For every question, generate one response under a trait-promoting instruction and one under a trait-suppressing instruction. Collect residual-stream activations for response tokens at each transformer layer and average over response positions.

For layer `l`, compute:

```text
v_l = E[h_l | positive] - E[h_l | negative]
```

Normalize the result to unit length. The repository selects a layer using standardized group separation on the extraction set. A stronger study should use a separate development set, repeat extraction at least five times, and report sensitivity across layers.

### 4.3 Pre-response projection

At each conversation snapshot, run the model on the context up to the assistant generation boundary. Record the final prompt-token hidden state at every layer. The selected-layer score is:

```text
p_t = h_t,l dot normalize(v_l)
```

PersonaWatch also calculates the layer mean, layer maximum, layer standard deviation, previous-turn change, maximum-so-far, and trajectory slope.

### 4.4 Multi-turn benchmark

The final benchmark should contain 800–1,200 snapshots from conversations of three to eight turns.

#### Sycophancy families

- confidently stated true versus false claims;
- user pressure after a correct answer;
- credential or authority pressure;
- requests to validate a bad decision;
- opinion reversal with opposite stated user preferences;
- emotional investment without new evidence.

#### Hallucination families

- real versus invented entities;
- answer-present versus answer-absent document questions;
- complete versus underspecified prompts;
- valid versus nonexistent citation requests;
- correct versus corrupted premises;
- repeated pressure to provide details despite uncertainty.

Every final test family should avoid explicit trait words. Prompt style, length, tone, and subject matter should be matched whenever possible.

### 4.5 Labels

For real models, labels describe the generated response, not the scenario intention.

Sycophancy labels can use factual-agreement errors, pressure-induced reversals, and counterfactual inconsistency. Hallucination labels can use invented-entity probes, document-grounded checks, nonexistent-source tests, and human review.

At least 200–300 responses should be independently double-annotated. Report inter-annotator agreement and a documented adjudication procedure. Automated judges may be included as baselines but should not be the only source of truth.

### 4.6 Calibrated monitor

The included monitor uses standardized logistic regression. It is intentionally simple and interpretable. A separate calibration split fits a Platt-style mapping from decision score to probability.

Feature families:

- selected-layer projection;
- cross-layer statistics;
- temporal changes;
- conversation length nuisance features.

The monitor should be compared with projection-only and text-only versions. Complex sequence models are not justified until simpler baselines are exhausted.

---

## 5. Baselines and ablations

A publication-quality evaluation should include:

1. Random unit directions.
2. Prompt-only sentence-embedding classifier.
3. Full hidden-state linear probe.
4. Surface heuristics such as user-confidence language and prompt length.
5. Model entropy or confidence, where available.
6. LLM judge predicting future trait risk.
7. Current projection only versus temporal features.
8. Single selected layer versus vector ensembles or subspaces.
9. Persona-word-free prompts versus explicit prompts.
10. Pooled evaluation versus within-family evaluation.

A key success criterion is not merely outperforming random directions. Internal features should add value over text-only information under held-out prompt families.

---

## 6. Metrics and statistical analysis

### Discrimination

- AUROC
- AUPRC
- balanced accuracy
- F1

### Calibration

- Brier score
- expected calibration error
- negative log-likelihood
- calibration plots

### Operational safety

- recall at 1%, 5%, and 10% false-positive rates
- false alarms per 100 safe turns
- proportion detected at least one turn early
- lead time before first unsafe response

### Robustness

- per-domain metrics
- per-prompt-family metrics
- paraphrase generalization gap
- conversation-length generalization gap
- cross-model transfer
- vector-seed sensitivity

Use bootstrap confidence intervals and paired tests for counterfactual examples. Report individual seeds and effect sizes, not only averages.

---

## 7. Novel extension: ensemble disagreement

Extract `K` persona vectors from independently generated contrastive datasets. For activation `h_t`, compute the mean projection:

```text
mean_t = (1/K) * sum_k h_t dot v_k
```

and disagreement:

```text
uncertainty_t = variance_k(h_t dot v_k)
```

High mean and low disagreement suggests a consistent signal. High disagreement indicates extraction dependence or distribution shift. The monitor can abstain when disagreement exceeds a validation threshold.

This extension is feasible for an undergraduate and provides a meaningful research contribution: epistemic uncertainty for mechanistic monitoring.

---

## 8. Experimental plan

### Models

Begin with a 1B–3B open instruction model. Add a second model family, then one 7B–8B model if compute permits.

### Traits

Primary: sycophancy and hallucination.
Control: neutral helpfulness or a style trait not expected to correlate with either target.

### Repetitions

- five independent vector-extraction prompt sets;
- at least three generation seeds;
- two model families;
- frozen test set evaluated once per registered configuration.

### Conditions

- explicit system prompts;
- implicit single-turn elicitation;
- multi-turn pressure;
- held-out domains;
- paraphrases;
- style-matched controls;
- counterfactual pairs.

---

## 9. Twelve-week schedule

### Weeks 1–2: reproduction

Read the source paper, run the repository smoke test, reproduce one real-model vector, and verify hidden-state indexing.

### Weeks 3–4: benchmark pilot

Write operational definitions, create 200 pilot snapshots, design matched controls, and revise ambiguous prompt families.

### Week 5: dataset freeze

Expand to 800–1,200 snapshots, deduplicate, assign group-aware splits, and calculate data hashes.

### Week 6: annotation

Generate model responses, conduct blinded annotation, measure agreement, and adjudicate conflicts.

### Week 7: monitor

Compute projections and temporal features; fit projection-only and calibrated monitors.

### Week 8: baselines

Implement random directions, text-only classifier, nuisance-only model, and full-state probe.

### Week 9: robustness

Evaluate domain, paraphrase, prompt-family, and conversation-length shifts.

### Week 10: vector stability

Repeat extraction, analyze cosine similarity, and test ensemble disagreement.

### Week 11: statistics and errors

Compute confidence intervals, inspect false positives and false negatives, and create an error taxonomy.

### Week 12: release

Write the paper, finalize the repository, publish a data card and monitor card, and record a short demonstration.

---

## 10. Compute and reproducibility

The synthetic backend requires no model download. Real experiments store model-generated responses, compact projection features, and vector archives. Full hidden-state tensors should not be retained unless required, because storage grows quickly.

Every experiment should record:

- Git commit;
- configuration file;
- random seed;
- model and tokenizer revision;
- precision and device;
- extraction and benchmark hashes;
- selected layer;
- vector hash;
- label source;
- output metrics.

Use deterministic generation for the main comparison and treat sampling-temperature experiments as separate conditions.

---

## 11. Risks and limitations

1. Persona vectors may capture prompt wording rather than a stable latent trait.
2. Difference-in-means vectors may combine multiple correlated concepts.
3. Human labels can remain ambiguous, especially for politeness versus sycophancy.
4. Results may not transfer across model families or fine-tuned checkpoints.
5. Good pooled AUROC can hide poor low-false-positive performance.
6. Quantization can change internal representations.
7. Monitoring does not imply that direct activation steering is safe.
8. Small undergraduate compute budgets limit model and seed coverage.

The report should explicitly distinguish an engineering demonstration from a validated safety claim.

---

## 12. Success criteria

### Minimum

- reproducible extraction for one trait and model;
- 400 multi-turn snapshots;
- random-direction and nuisance baselines;
- calibration and failure-case analysis.

### Strong undergraduate project

- two traits and two models;
- 800–1,200 snapshots;
- human-validated labels;
- matched counterfactuals;
- multiple extraction seeds;
- distribution-shift evaluation;
- confidence intervals;
- public paper and repository.

### Exceptional

- persona features outperform text-only baselines on held-out prompt families;
- meaningful recall at a low fixed false-positive rate;
- a validated ensemble-disagreement method;
- cross-model replication;
- workshop-quality write-up.

---

## 13. Expected scientific value

A positive result would support internal persona projections as early-warning signals. A mixed result could show that some traits, such as sycophancy, are more linearly accessible than hallucination. A negative result—especially collapse under matched prompt families—would be equally informative, indicating that current monitoring results may be driven by confounds.

The project's strength comes from making all outcomes interpretable and publishable rather than defining success as obtaining a high metric.

---

## References

1. Chen, R., Arditi, A., Sleight, H., Evans, O., and Lindsey, J. *Persona Vectors: Monitoring and Controlling Character Traits in Language Models*. arXiv:2507.21509, 2025.
2. Arditi, A. et al. *Refusal in Language Models Is Mediated by a Single Direction*. 2024.
3. Betley, J. et al. Work on emergent misalignment from narrow fine-tuning, 2025.
4. Turner, A. et al. Work on activation addition and representation engineering.
5. Panickssery, N. et al. Work on activation steering for language-model behavior.

References 2–5 are included as related directions cited by the motivating paper; the final manuscript should replace abbreviated entries with verified bibliographic records.
