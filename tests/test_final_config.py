from pydantic import ValidationError
import pytest
import yaml

from regression_passenger.modeling.final_config import load_final_config

VALID = {
    "hyperparameters": {
        "max_leaf_nodes": 63,
        "learning_rate": 0.1,
        "max_iter": 300,
        "min_samples_leaf": 20,
        "l2_regularization": 0.0,
    },
    "exclude": ["seats"],
}


def write_params(tmp_path, section: dict):
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump({"final_model": section}))
    return path


def test_valid_config_becomes_builder_arguments(tmp_path):
    config = load_final_config(write_params(tmp_path, VALID))
    assert config.builder_kwargs() == {**VALID["hyperparameters"], "exclude": ("seats",)}


@pytest.mark.parametrize(
    "broken",
    [
        {**VALID, "hyperparameters": {**VALID["hyperparameters"], "learning_rte": 0.1}},  # typo
        {**VALID, "hyperparameters": {**VALID["hyperparameters"], "learning_rate": -0.1}},
        {**VALID, "hyperparameters": {**VALID["hyperparameters"], "max_iter": "many"}},
        {**VALID, "exclude": ["seat"]},  # not an input column
    ],
)
def test_invalid_config_fails_when_read(tmp_path, broken):
    with pytest.raises(ValidationError):
        load_final_config(write_params(tmp_path, broken))


def test_project_params_hold_the_evaluated_final_model():
    # The model evaluated once on the test period (Phase 10). Changing it is a
    # new model: it must be deliberate, and it goes through the promotion rule.
    assert load_final_config().builder_kwargs() == {
        "max_leaf_nodes": 138,
        "learning_rate": 0.0343,
        "max_iter": 600,
        "min_samples_leaf": 150,
        "l2_regularization": 0.000171,
        "exclude": ("seats", "days_since_start"),
    }
