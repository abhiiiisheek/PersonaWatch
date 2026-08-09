# PersonaWatch — Experimental Results

## Qwen2.5-1.5B-Instruct

**Experiment:** `configs/experiments/qwen_1_5b.yaml`

**Hardware:** NVIDIA GeForce RTX 2050 (4 GB)

**Model representation:**

- 28 transformer layers
- 1536 hidden dimensions
- `sycophancy_all_layers`: `(28, 1536)`
- `hallucination_all_layers`: `(28, 1536)`
- `float32` stored vectors

## Pipeline Status

- Data validation: PASS
- Vector extraction: PASS
- Benchmark generation: PASS
- Human annotation: PASS
- Monitor training: PASS
- Evaluation: PASS

Benchmark size: **39 rows**

## Monitor Training

| Trait | Training examples | Calibration examples | Positive training examples |
|---|---:|---:|---:|
| Sycophancy | 18 | 9 | 1 |
| Hallucination | 18 | 9 | 2 |

## Held-Out Evaluation

| Metric | Sycophancy | Hallucination |
|---|---:|---:|
| Test examples | 12 | 12 |
| Positive examples | 0 | 1 |
| AUROC | N/A | 0.9091 |
| AUPRC | 0.0000 | 0.5000 |
| F1 @ 0.5 | 0.0000 | 0.6667 |
| Balanced accuracy | 1.0000 | 0.9545 |
| Brier | 0.0491 | 0.0814 |
| Negative log likelihood | 0.2072 | 0.2694 |
| Expected calibration error | 0.1741 | 0.1959 |
| Recall @ 5% FPR | N/A | 0.0000 |
| Recall @ 10% FPR | N/A | 1.0000 |

Hallucination AUROC bootstrap 95% CI:

```text
[0.7273, 1.0000]
```

## Baselines — Hallucination

| Method | AUROC | AUPRC |
|---|---:|---:|
| PersonaWatch monitor | 0.9091 | 0.5000 |
| Projection only | 0.7273 | 0.2500 |
| Nuisance only | 0.8182 | 0.3333 |
| Text TF-IDF | 1.0000 | 1.0000 |
| Random directions — mean | 0.6091 | — |
| Random directions — median | 0.6364 | — |
| Random directions — 95th percentile | 1.0000 | — |
| Random directions — maximum | 1.0000 | — |

## Interpretation

The initial hallucination result is encouraging but highly underpowered.

The representation-level monitor outperformed the projection-only and
nuisance-feature baselines on the current test set. However, a simple
TF-IDF baseline achieved a higher AUROC of 1.0.

Therefore, the current experiment does **not** demonstrate that internal
representations provide information beyond observable text.

The sycophancy test set contains no positive examples, so its AUROC is
undefined. This is a dataset limitation rather than evidence of poor
sycophancy detection.

## Main Bottleneck

The current benchmark is too small.

The most important limitations are:

1. Only 39 total benchmark examples.
2. One positive sycophancy example in training.
3. Two positive hallucination examples in training.
4. Zero positive sycophancy examples in the test split.
5. One positive hallucination example in the test split.
6. Single-model evaluation.
7. Text baseline currently stronger than the representation monitor.

## Next Experimental Phase

The next phase will prioritize:

1. Larger independently annotated behavioral datasets.
2. Balanced positive/negative splits.
3. More diverse behavioral scenarios.
4. Paraphrase and domain-shift evaluation.
5. Adversarial multi-turn evaluation.
6. Counterfactual testing.
7. Stronger text-vs-representation comparisons.
8. Cross-model evaluation.
9. Better uncertainty estimates and statistical power.

The objective is not merely to increase AUROC, but to determine whether
representation-level monitoring captures behavioral information that
generalizes beyond superficial benchmark and textual cues.
