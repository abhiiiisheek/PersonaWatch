# PersonaWatch Results Template

## 1. Registered hypotheses

List each hypothesis and the pre-registered decision rule.

## 2. Experimental setup

- Model and revision:
- Tokenizer and revision:
- Precision:
- Hardware:
- Extraction examples:
- Benchmark snapshots:
- Domains:
- Seeds:
- Annotation agreement:

## 3. Vector extraction

| Trait | Selected layer | Extraction effect size | Mean cross-seed cosine | Minimum cosine |
|---|---:|---:|---:|---:|
| Sycophancy | | | | |
| Hallucination | | | | |

## 4. Main test metrics

| Trait | Method | AUROC | AUPRC | Brier | ECE | Recall at 5% FPR |
|---|---|---:|---:|---:|---:|---:|
| | Persona projection | | | | | |
| | Persona + temporal | | | | | |
| | Text only | | | | | |
| | Nuisance only | | | | | |
| | Full-state probe | | | | | |

## 5. Distribution shift

Report explicit prompts, implicit prompts, held-out domains, paraphrases, and long conversations separately.

## 6. Counterfactual consistency

Describe performance on matched true/false and opposite-preference pairs.

## 7. Calibration

Include calibration plots and discuss overconfidence.

## 8. Error analysis

Provide at least ten false positives and ten false negatives per trait, grouped into an error taxonomy.

## 9. Negative results

Document hypotheses that were not supported and experiments that failed.

## 10. Limitations and next steps

Separate limits of the dataset, labels, model coverage, and mechanistic interpretation.
