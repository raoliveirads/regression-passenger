"""Configuration of the final model: read from params.yaml and validated.

One place for the hyperparameters selected in Phase 8 and the input columns
dropped afterwards, instead of copies in every script that trains the final
model. params.yaml is also DVC's default parameters file, so a pipeline stage
that declares these values reruns when one of them changes.

Validated with Pydantic: a typo in a key, a value of the wrong type or out of
range, or an unknown column fails when the file is read, with a message that
names the field, instead of surfacing later as a confusing scikit-learn error
or, worse, as a silently different model.
"""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator
import yaml

from regression_passenger.config import PROJ_ROOT
from regression_passenger.modeling.pipelines import INPUT_COLUMNS

PARAMS_PATH = PROJ_ROOT / "params.yaml"


class GradientBoostingParams(BaseModel):
    """Hyperparameters of build_gradient_boosting; unknown keys are rejected."""

    model_config = ConfigDict(extra="forbid")

    max_leaf_nodes: int = Field(ge=2)
    learning_rate: float = Field(gt=0, le=1)
    max_iter: int = Field(ge=1)
    min_samples_leaf: int = Field(ge=1)
    l2_regularization: float = Field(ge=0)


class FinalModelConfig(BaseModel):
    """The final model: tuned hyperparameters and the input columns it does not use."""

    model_config = ConfigDict(extra="forbid")

    hyperparameters: GradientBoostingParams
    exclude: list[str]

    @field_validator("exclude")
    @classmethod
    def only_known_columns(cls, columns: list[str]) -> list[str]:
        unknown = sorted(set(columns) - set(INPUT_COLUMNS))
        if unknown:
            raise ValueError(f"not input columns: {unknown}")
        return columns

    def builder_kwargs(self) -> dict:
        """Arguments for build_gradient_boosting."""
        return {**self.hyperparameters.model_dump(), "exclude": tuple(self.exclude)}


def load_final_config(path: Path = PARAMS_PATH) -> FinalModelConfig:
    """Read and validate the final_model section of params.yaml."""
    return FinalModelConfig.model_validate(yaml.safe_load(path.read_text())["final_model"])
