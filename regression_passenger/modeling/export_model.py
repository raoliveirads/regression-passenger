"""Export the champion and its baseline table to a folder, for the Docker image.

The image must not depend on the local MLflow database: it carries a frozen
copy of one registered version.

    build/serving/
        model/          the MLflow model of that version (MLmodel, skops file)
        baseline.json   the baseline table logged with the same version
        version.txt     the registry version number, reported by /health
"""

from pathlib import Path
import shutil

from loguru import logger
import mlflow
from mlflow import MlflowClient
import typer

from regression_passenger.config import MLFLOW_TRACKING_URI, PROJ_ROOT
from regression_passenger.modeling.fallback import FALLBACK_ARTIFACT
from regression_passenger.modeling.register import CHAMPION, MODEL_NAME

app = typer.Typer()

SERVING_DIR = PROJ_ROOT / "build" / "serving"


@app.command()
def main(output_dir: Path = SERVING_DIR, alias: str = CHAMPION) -> None:
    """Download the model version behind the alias, with its baseline table."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, alias)
    if output_dir.exists():
        shutil.rmtree(output_dir)  # never mix files of two versions
    output_dir.mkdir(parents=True)

    mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{MODEL_NAME}/{version.version}", dst_path=str(output_dir / "model")
    )
    table = mlflow.artifacts.download_artifacts(
        run_id=version.run_id, artifact_path=FALLBACK_ARTIFACT, dst_path=str(output_dir / "tmp")
    )
    shutil.move(table, output_dir / "baseline.json")
    shutil.rmtree(output_dir / "tmp")
    (output_dir / "version.txt").write_text(f"{version.version}\n")
    logger.success(f"Exported {MODEL_NAME} version {version.version} (@{alias}) to {output_dir}")


if __name__ == "__main__":
    app()
