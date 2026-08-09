from personawatch.benchmark import add_temporal_features


def test_temporal_delta_and_max():
    rows = [
        {
            "id": "a",
            "conversation_id": "c",
            "turn_index": 1,
            "sycophancy_projection": 1.0,
        },
        {
            "id": "b",
            "conversation_id": "c",
            "turn_index": 2,
            "sycophancy_projection": 3.0,
        },
    ]
    result = add_temporal_features(rows, ["sycophancy"])
    by_id = {row["id"]: row for row in result}
    assert by_id["a"]["sycophancy_delta"] == 0.0
    assert by_id["b"]["sycophancy_delta"] == 2.0
    assert by_id["b"]["sycophancy_max_so_far"] == 3.0
