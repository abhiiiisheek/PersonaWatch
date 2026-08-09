import numpy as np

from personawatch.evaluation import expected_calibration_error, recall_at_fpr


def test_perfect_calibration_has_small_error():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y, p, bins=2) == 0.0


def test_recall_at_fpr_is_defined():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    assert recall_at_fpr(y, p, 0.1) == 1.0
