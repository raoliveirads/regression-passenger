import pandas as pd

from regression_passenger.modeling.compare import best_run_per_family, round_clean


def make_runs(rows: list[tuple]) -> pd.DataFrame:
    columns = ["run_id", "tags.model_family", "metrics.valid_mae", "tags.git_dirty", "tags.sweep"]
    return pd.DataFrame(rows, columns=columns)


def test_tie_prefers_clean_run():
    # Regression test: a dirty retrain with the same MAE used to replace the clean run.
    runs = make_runs(
        [
            ("dirty", "boosting", 17.36, "true", None),
            ("clean", "boosting", 17.36, "false", None),
            ("worse", "boosting", 17.43, "false", None),
        ]
    )
    assert best_run_per_family(runs)["run_id"].tolist() == ["clean"]


def test_lower_mae_wins_even_if_dirty():
    runs = make_runs(
        [
            ("clean", "boosting", 17.43, "false", None),
            ("dirty", "boosting", 17.36, "true", None),
        ]
    )
    assert best_run_per_family(runs)["run_id"].tolist() == ["dirty"]


def test_one_run_per_family_sorted_and_parents_ignored():
    runs = make_runs(
        [
            ("parent", "boosting", None, "false", "parent"),
            ("gb", "boosting", 17.36, "false", None),
            ("ridge", "linear", 18.73, "false", None),
            ("baseline", "baseline", 18.26, "false", None),
        ]
    )
    assert best_run_per_family(runs)["run_id"].tolist() == ["gb", "baseline", "ridge"]


def test_round_clean_removes_negative_zero():
    # Regression test: -1e-15 rounded to -0.0 and changed the CSV between runs.
    assert str(round_clean(-1e-15)) == "0.0"
    assert round_clean(2.274) == 2.27
