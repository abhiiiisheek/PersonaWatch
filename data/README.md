# Data

The included JSONL files are compact starter data for code validation.

- Extraction rows contain an ID, question, positive system prompt, and negative system prompt.
- Benchmark rows represent conversation snapshots before the next assistant response.
- `labels` are starter scenario labels and are not valid substitutes for post-generation annotation on real models.

Do not publish real-model results using the starter labels. Follow `docs/ANNOTATION_GUIDE.md`.
