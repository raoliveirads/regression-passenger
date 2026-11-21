import json

from regression_passenger.modeling.final_config import FinalModelConfig
from regression_passenger.modeling.register import config_differences, logged_config

CONFIG = FinalModelConfig(
    hyperparameters={
        "max_leaf_nodes": 138,
        "learning_rate": 0.0343,
        "max_iter": 600,
        "min_samples_leaf": 150,
        "l2_regularization": 0.000171,
    },
    exclude=["seats", "days_since_start"],
)
# What MLflow returns for the test-evaluated run: every value as text.
EVALUATED = {key: str(value) for key, value in logged_config(CONFIG).items()}


def test_same_configuration_qualifies_for_promotion():
    assert config_differences(CONFIG, EVALUATED) == []


def test_a_changed_hyperparameter_blocks_promotion():
    changed = CONFIG.model_copy(
        update={"hyperparameters": CONFIG.hyperparameters.model_copy(update={"max_iter": 800})}
    )
    assert config_differences(changed, EVALUATED) == ["max_iter: 800 (evaluated: 600)"]


def test_a_changed_column_list_blocks_promotion():
    # days_since_start back in the model: the change the backtest rejected.
    changed = CONFIG.model_copy(update={"exclude": ["seats"]})
    differences = config_differences(changed, EVALUATED)
    assert differences == [f"exclude: {json.dumps(['seats'])} (evaluated: {EVALUATED['exclude']})"]
