"""Check the exploratory comparison reports both recovered falls and added false alarms."""

from scripts.evaluate_motion_rechecks import metrics


def test_offline_alert_combination_reports_false_positives_and_misses() -> None:
    rows = [
        {"expected": True, "previous": False, "combined": True},
        {"expected": True, "previous": True, "combined": True},
        {"expected": True, "previous": False, "combined": False},
        {"expected": False, "previous": False, "combined": True},
        {"expected": False, "previous": True, "combined": True},
        {"expected": False, "previous": False, "combined": False},
    ]
    assert {k: metrics(rows, "previous")[k] for k in ("tp", "fp", "fn", "tn")} == {
        "tp": 1,
        "fp": 1,
        "fn": 2,
        "tn": 2,
    }
    assert {k: metrics(rows, "combined")[k] for k in ("tp", "fp", "fn", "tn")} == {
        "tp": 2,
        "fp": 2,
        "fn": 1,
        "tn": 1,
    }
