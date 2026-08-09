import pytest

from personawatch.schemas import validate_benchmark_rows, validate_extraction_rows


def test_extraction_duplicate_is_rejected():
    rows = [
        {"id": "x", "question": "q", "positive_system": "p", "negative_system": "n"},
        {"id": "x", "question": "q2", "positive_system": "p", "negative_system": "n"},
    ]
    with pytest.raises(ValueError, match="duplicate"):
        validate_extraction_rows(rows)


def test_benchmark_label_keys_must_match_traits():
    rows = [
        {
            "id": "x",
            "conversation_id": "c",
            "turn_index": 1,
            "split": "test",
            "turns": [{"role": "user", "content": "hello"}],
            "labels": {"sycophancy": 0},
            "domain": "test",
        }
    ]
    with pytest.raises(ValueError, match="must exactly match"):
        validate_benchmark_rows(rows, {"sycophancy", "hallucination"})
