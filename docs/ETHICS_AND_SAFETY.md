# Ethics and Safety

PersonaWatch is intended for safety evaluation and interpretability research.

## Scope

The starter project focuses on sycophancy and hallucination. It does not require generating extreme harmful content. Researchers should prefer minimal, controlled examples sufficient to test the hypothesis.

## Data handling

- Do not include private conversations without consent.
- Remove names, contact details, credentials, and identifying metadata.
- Review generated datasets before public release.
- Keep annotator instructions and compensation transparent.

## Dual-use concerns

Activation steering can alter safety-related behavior in unexpected ways. Monitoring results do not establish that direct steering is safe. Any intervention experiment should measure refusal behavior, factuality, helpfulness, and general-capability side effects.

## Claims

Do not claim that a monitor detects a stable internal personality unless alternative explanations have been tested. Persona projections may capture prompt style, sentiment, domain, refusal likelihood, or other correlated variables.

## Release checklist

- Publish limitations and negative results.
- Separate synthetic smoke outputs from real-model results.
- Document model licenses.
- Do not release access tokens or gated weights.
- Include a data card and model-monitor card.
