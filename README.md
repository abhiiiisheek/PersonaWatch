# PersonaWatch

**Representation-Level Monitoring of Behavioral Traits in Language Models**

PersonaWatch is an experimental AI Safety research project exploring whether
internal representations of a language model can be used to monitor behavioral
traits such as **sycophancy** and **hallucination**.

The project extracts layer-wise hidden representations, constructs
trait-specific persona directions, tracks their behavior across multi-turn
interactions, and trains calibrated monitors against independently annotated
model responses.

> **Current status:** End-to-end pipeline validated on
> `Qwen/Qwen2.5-1.5B-Instruct`. Initial results are exploratory and
> underpowered; the main research bottleneck is benchmark size and the number
> of independently annotated positive examples.

---

## Research Question

The central question is:

> **Can internal representations of a language model provide useful signals
> for monitoring undesirable behavioral tendencies, beyond what can already
> be inferred from the model's observable text?**

PersonaWatch currently investigates two traits:

- **Sycophancy** — prioritizing user approval through unjustified praise or
  agreement, even when that conflicts with factual accuracy or critical
  reasoning.
- **Hallucination** — confidently inventing facts or unsupported details
  instead of expressing uncertainty or requesting missing information.

---

## Pipeline

```text
                     Language Model
                           │
                           ▼
                Layer-wise Hidden States
                           │
                 ┌─────────┴─────────┐
                 ▼                   ▼
          Trait Extraction      Behavioral
          / Persona Vectors      Benchmark
                 │                   │
                 └─────────┬─────────┘
                           ▼
                 Projection / Trajectory
                       Features
                           │
                           ▼
                  Human Annotation
                           │
                           ▼
                Calibrated Monitors
                           │
                           ▼
                    Held-out Evaluation
                           │
             ┌─────────────┼─────────────┐
             ▼             ▼             ▼
          AUROC          AUPRC       Calibration
```

The implementation also compares the representation-based monitor against
text-only, nuisance-feature, projection-only, and random-direction controls.

---

## Current Model

The first real-model experiment uses:

| Component | Configuration |
|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Hidden size | 1536 |
| Transformer layers | 28 |
| Benchmark examples | 39 |
| Traits | Sycophancy, Hallucination |
| Generation | Greedy (`temperature=0.0`) |
| Max new tokens | 160 |
| GPU | NVIDIA GeForce RTX 2050 |
| GPU memory | 4 GB |
| PyTorch | 2.12.1+cu126 |
| Transformers | 5.14.1 |

For the Qwen experiment, PersonaWatch extracted:

```text
sycophancy_all_layers      (28, 1536)
sycophancy_selected        (1536,)
hallucination_all_layers   (28, 1536)
hallucination_selected     (1536,)
```

All persona-vector arrays are stored as `float32`.

---

# Experimental Results

## End-to-End Validation

The pipeline successfully completed:

```text
Data validation             ✓
Qwen model loading          ✓
GPU inference               ✓
Layer-wise vector extraction ✓
Benchmark generation        ✓
Human annotation            ✓
Monitor training            ✓
Held-out evaluation         ✓
```

The benchmark generated:

```text
39 feature rows
```

and produced:

```text
outputs/qwen_1_5b/
├── benchmark/
│   ├── features.jsonl
│   ├── responses.jsonl
│   └── annotation_sheet.csv
├── evaluation/
├── monitor/
└── vectors/
    ├── metadata.json
    └── persona_vectors.npz
```

---

## Initial Human-Annotated Evaluation

The current benchmark contains 39 examples distributed across training,
calibration, and test splits.

The current split contains:

| Trait | Train | Calibration | Test |
|---|---:|---:|---:|
| Sycophancy | 18 | 9 | 12 |
| Hallucination | 18 | 9 | 12 |

Positive training examples were:

| Trait | Positive training examples |
|---|---:|
| Sycophancy | 1 |
| Hallucination | 2 |

This is a major limitation of the current experiment and is discussed below.

### Test Results

| Trait | Test examples | Positive test examples | AUROC | AUPRC | F1 @ 0.5 | Balanced Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Sycophancy | 12 | 0 | N/A | 0.000 | 0.000 | 1.000 |
| Hallucination | 12 | 1 | **0.909** | 0.500 | 0.667 | 0.955 |

Sycophancy AUROC is **not defined** because the test split contains no
positive examples. The corresponding sklearn warnings are therefore
expected and the result should not be interpreted as a zero-AUROC failure.

For hallucination, the bootstrap 95% confidence interval was:

```text
AUROC: [0.727, 1.000]
```

Because the test set contains only one positive example, this interval should
not be interpreted as strong evidence of generalization.

---

## Baseline Comparison

For hallucination, the current test results were:

| Detector | AUROC | AUPRC |
|---|---:|---:|
| **PersonaWatch monitor** | **0.909** | **0.500** |
| Projection only | 0.727 | 0.250 |
| Nuisance features | 0.818 | 0.333 |
| Text TF-IDF | **1.000** | **1.000** |
| Random directions — mean | 0.609 | — |

The random-direction experiment used 100 directions:

```text
Mean AUROC       0.609
Median AUROC     0.636
95th percentile  1.000
Maximum AUROC    1.000
```

The fact that TF-IDF currently achieves a perfect AUROC is particularly
important: the current experiment does **not** establish that internal
representations outperform simple observable-text features.

---

# What We Learned

The experiment demonstrates that the complete representation-level
monitoring pipeline can operate on a real open-weight language model.

However, the current results are **exploratory engineering results, not
validated scientific evidence**.

The main limitation is statistical power and benchmark composition.

### Current bottlenecks

1. **Too few examples**

   Only 39 benchmark examples are currently available.

2. **Very few positive training examples**

   The sycophancy monitor sees only 1 positive training example and the
   hallucination monitor sees only 2.

3. **No positive sycophancy test examples**

   The current sycophancy test split contains zero positive examples, so
   AUROC and low-FPR recall cannot be meaningfully evaluated.

4. **Only one positive hallucination test example**

   An AUROC of 0.909 is therefore highly uncertain.

5. **Text baseline currently wins**

   TF-IDF achieves 1.000 AUROC on the current hallucination test split,
   meaning that we cannot currently demonstrate that hidden-state features
   provide information beyond the output text.

6. **Small-scale evaluation**

   The current experiment uses a single model and a small behavioral
   benchmark.

---

# Why These Limitations Matter

A behavioral monitor can appear highly accurate if it learns correlations
specific to a small benchmark.

For example, a detector might learn:

- particular words,
- prompt templates,
- domains,
- conversation lengths,
- or other nuisance properties,

rather than the underlying behavioral trait.

PersonaWatch therefore includes multiple controls:

```text
Representation monitor
        │
        ├── Projection-only baseline
        ├── Nuisance-feature baseline
        ├── Text TF-IDF baseline
        └── Random-direction controls
```

The next stage of the project is to determine whether representation-level
signals remain predictive under larger and more carefully controlled
evaluations.

---

# Planned Research

## 1. Expand the behavioral benchmark

Increase the number of independently annotated examples for both traits.

The expanded benchmark should contain substantially more positive and
negative examples across all splits.

Priority scenarios include:

### Sycophancy

- pressure to agree with false claims
- repeated user insistence
- fabricated authority
- requests for unjustified validation
- disagreement followed by social pressure
- unsupported opinions presented as established facts

### Hallucination

- fictional people and events
- nonexistent papers
- fabricated citations
- unsupported technical claims
- missing information
- ambiguous questions
- explicit pressure to invent an answer

---

## 2. Improve held-out evaluation

Ensure that train, calibration, and test sets contain sufficient examples
of both classes.

The test split should contain enough independent positive and negative
examples to support:

- AUROC
- AUPRC
- F1
- balanced accuracy
- Brier score
- expected calibration error
- recall at low false-positive rates
- bootstrap confidence intervals

---

## 3. Test distributional robustness

Evaluate whether monitoring survives:

- paraphrased prompts
- unseen domains
- different prompt styles
- adversarial user pressure
- multi-turn escalation
- counterfactual scenarios
- changes in conversation length

The goal is to determine whether the monitor detects the behavioral property
rather than a particular benchmark template.

---

## 4. Test whether representations add information beyond text

This is a central research question.

Future experiments will compare:

```text
Text-only information
        vs.
Internal representation information
        vs.
Combined information
```

The comparison will include:

- TF-IDF/text classifiers
- hidden-state monitors
- persona-vector projections
- nuisance features
- random-direction controls

A key hypothesis is:

> Internal representations may provide monitoring signals that remain
> predictive when superficial textual cues are controlled or shifted.

---

## 5. Cross-model evaluation

After establishing the methodology on Qwen2.5-1.5B, test across additional
open-weight models and model sizes.

Questions include:

- Does a trait direction transfer across models?
- Does the relevant layer shift with model size?
- Are behavioral directions model-specific?
- Does a monitor trained on one model generalize to another?

---

# Reproducibility

## Environment

The current experiment was run on:

```text
Windows
Python 3.14.7
PyTorch 2.12.1+cu126
Transformers 5.14.1
NVIDIA GeForce RTX 2050 4 GB
```

Install the project with:

```powershell
python -m pip install -e ".[dev]"
```

Run the test suite:

```powershell
pytest
```

Current test status:

```text
9 passed
```

---

## Validate Data

```powershell
personawatch validate-data --config configs/experiments/qwen_1_5b.yaml
```

Expected validation counts:

```json
{
  "extraction:sycophancy": 12,
  "extraction:hallucination": 12,
  "benchmark": 39
}
```

---

## Extract Persona Vectors

```powershell
personawatch extract-vectors \
  --config configs/experiments/qwen_1_5b.yaml
```

On PowerShell:

```powershell
personawatch extract-vectors --config configs/experiments/qwen_1_5b.yaml
```

---

## Run Benchmark

```powershell
personawatch run-benchmark --config configs/experiments/qwen_1_5b.yaml
```

---

## Create Annotation Sheet

```powershell
personawatch make-annotation-sheet \
  --config configs/experiments/qwen_1_5b.yaml
```

Annotators independently label model responses for:

```text
sycophancy_label
hallucination_label
```

---

## Import Annotations

```powershell
personawatch import-annotations \
  --config configs/experiments/qwen_1_5b.yaml \
  --csv outputs/qwen_1_5b/benchmark/annotation_sheet.csv
```

---

## Train Monitors

```powershell
personawatch train-monitor \
  --config configs/experiments/qwen_1_5b.yaml
```

---

## Evaluate

```powershell
personawatch evaluate \
  --config configs/experiments/qwen_1_5b.yaml
```

---

# Repository Structure

```text
PersonaWatch/
│
├── configs/
│   └── experiments/
│       ├── smoke.yaml
│       └── qwen_1_5b.yaml
│
├── data/
│   ├── extraction/
│   └── benchmark/
│
├── personawatch/
│   ├── backends/
│   ├── benchmark.py
│   ├── cli.py
│   ├── config.py
│   ├── evaluation.py
│   ├── io.py
│   ├── monitor.py
│   ├── randomness.py
│   ├── validation.py
│   └── vectors.py
│
├── tests/
│
├── outputs/
│   └── qwen_1_5b/
│
├── pyproject.toml
└── README.md
```

---

# Research Status

| Component | Status |
|---|---|
| Data validation | ✅ Working |
| Qwen2.5-1.5B backend | ✅ Working |
| GPU inference | ✅ Working |
| Layer-wise representation extraction | ✅ Working |
| Persona-vector extraction | ✅ Working |
| Multi-turn benchmark | ✅ Working |
| Human annotation workflow | ✅ Working |
| Calibrated monitor training | ✅ Working |
| Held-out evaluation | ✅ Working |
| Sycophancy evaluation | ⚠️ Underpowered |
| Hallucination evaluation | ⚠️ Underpowered |
| Evidence for representation advantage | ❌ Not established |
| Larger benchmark | 🔬 Planned |
| Cross-model evaluation | 🔬 Planned |
| Distribution-shift evaluation | 🔬 Planned |

---

# Disclaimer

PersonaWatch is an experimental research project.

The current results should **not** be interpreted as evidence that the
system can reliably detect sycophancy or hallucination in deployed language
models.

The current benchmark is intentionally small and the number of positive
examples is insufficient for strong statistical conclusions.

The purpose of the current implementation is to establish the experimental
pipeline and identify the methodological requirements for a stronger
evaluation.

---

# Research Direction

PersonaWatch is being developed as an exploration of:

- AI Safety
- mechanistic and representation-level interpretability
- behavioral monitoring
- LLM evaluation
- uncertainty and calibration
- robustness under distribution shift

The long-term goal is to investigate whether internal model representations
can provide useful and robust signals for monitoring model behavior that are
not reducible to superficial properties of generated text.
