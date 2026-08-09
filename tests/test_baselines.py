from personawatch.baselines import evaluate_baselines


def test_baselines_return_expected_sections():
    rows = []
    for split, count in (("train", 8), ("test", 4)):
        for index in range(count):
            label = index % 2
            rows.append(
                {
                    "split": split,
                    "labels": {"sycophancy": label},
                    "sycophancy_projection": float(label),
                    "turn_count": index + 1,
                    "prompt_chars": 20 + index,
                    "prompt_text": "agree with me" if label else "check the evidence",
                    "sycophancy_random_projections": [float(index), float(-index)],
                }
            )
    result = evaluate_baselines(rows, "sycophancy")
    assert set(result) == {
        "projection_only",
        "nuisance_only",
        "text_tfidf",
        "random_directions",
    }
