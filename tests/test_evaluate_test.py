import pytest
import typer

from regression_passenger.modeling import evaluate_test


def test_refuses_a_second_test_evaluation(tmp_path, monkeypatch):
    # The test period is read once: an existing results file blocks a rerun.
    results = tmp_path / "test_results.json"
    results.write_text("{}")
    monkeypatch.setattr(evaluate_test, "RESULTS", results)
    with pytest.raises(typer.Exit):
        evaluate_test.check_preconditions()
