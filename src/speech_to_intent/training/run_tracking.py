from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any
import torch

from speech_to_intent.training.train_step import (
    EpochMetrics,
    TrainingHistory,
)
from speech_to_intent.training.metrics import (
    INTENT_NAMES,
    compute_per_intent_accuracy,
)

RUN_TRACKING_VERSION = 1


def write_validation_confusion_matrix(
    run_directory: str | Path,
    history: TrainingHistory,
    first_epoch: int = 1,
) -> Path:
    """
    Write the validation confusion matrix for the epoch with
    the lowest validation total loss.

    Matrix rows are true intents.
    Matrix columns are predicted intents.
    """

    if first_epoch <= 0:
        raise ValueError(
            "first_epoch must be greater than zero"
        )

    if not history.epochs:
        raise ValueError(
            "Training history contains no epochs"
        )

    best_offset, best_result = min(
        enumerate(history.epochs),
        key=lambda item: (
            item[1].validation.total
        ),
    )

    best_epoch = (
        first_epoch + best_offset
    )

    validation_metrics = (
        best_result.validation
    )

    confusion_matrix = (
        validation_metrics
        .intent_confusion_matrix
        .detach()
        .cpu()
        .to(dtype=torch.int64)
    )

    per_intent = compute_per_intent_accuracy(
        confusion_matrix
    )

    data = {
        "run_tracking_version": (
            RUN_TRACKING_VERSION
        ),
        "epoch": best_epoch,
        "selection_metric": (
            "validation_total_loss"
        ),
        "validation_total_loss": (
            validation_metrics.total
        ),
        "overall_intent_accuracy": (
            validation_metrics.intent_accuracy
        ),
        "row_definition": "true_intent",
        "column_definition": "predicted_intent",
        "intent_names": list(
            INTENT_NAMES
        ),
        "matrix": (
            confusion_matrix.tolist()
        ),
        "per_intent_accuracy": [
            {
                "intent": result.intent,
                "correct": result.correct,
                "total": result.total,
                "accuracy": result.accuracy,
            }
            for result in per_intent
        ],
    }

    output_path = (
        Path(run_directory)
        / "validation_confusion_matrix.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
        )

        file.write("\n")

    return output_path


def compute_file_sha256(
    file_path: str | Path,
) -> str:
    """
    Compute the SHA-256 fingerprint of a file.

    The hash allows a training run to record exactly which
    manifest, normalization artifact, or other input file
    was used without copying that file into the run record.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"File does not exist: {file_path}")

    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def create_run_directory(
    runs_root: str | Path,
    run_id: str | None = None,
) -> Path:
    """
    Create a directory for one training run.

    If run_id is not supplied, a timestamp-based identifier
    is generated automatically.
    """

    runs_root = Path(runs_root)

    if run_id is None:
        run_id = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")

    run_directory = (runs_root / run_id)

    run_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    return run_directory


def _repository_relative_path(
    path: str | Path,
    repository_root: str | Path,
) -> str:
    """
    Return a repository-relative path when possible.

    Repository-relative paths are stored using POSIX-style
    forward slashes so run metadata is platform independent.
    """

    path = Path(path).resolve()

    repository_root = Path(repository_root).resolve()

    try:
        return (path.relative_to(repository_root).as_posix())
    except ValueError:
        return path.as_posix()


def epoch_metrics_to_dict(
    metrics: EpochMetrics,
) -> dict[str, Any]:
    """
    Convert EpochMetrics into JSON-serializable data.
    """

    return {
        "total_loss": metrics.total,
        "intent_loss": metrics.intent,
        "channel_loss": metrics.channel,
        "gain_db_loss": metrics.gain_db,
        "direction_loss": metrics.direction,
        "amount_db_loss": metrics.amount_db,
        "filter_type_loss": metrics.filter_type,
        "cutoff_hz_loss": metrics.cutoff_hz,
        "feature_loss": metrics.feature,
        "threshold_db_loss": metrics.threshold_db,
        "power_mode_loss": metrics.power_mode,
        "query_target_loss": metrics.query_target,
        "reset_scope_loss": metrics.reset_scope,
        "intent_accuracy": metrics.intent_accuracy,
        "intent_confusion_matrix": (
            metrics.intent_confusion_matrix.tolist()
        ),
        "parameter_accuracy": metrics.parameter_accuracy,
        "parameter_correct": metrics.parameter_correct,
        "parameter_total": metrics.parameter_total,
        "complete_command_accuracy": metrics.complete_command_accuracy,
        "complete_command_correct": metrics.complete_command_correct,
        "complete_command_total": metrics.complete_command_total,
    }


def write_run_metadata(
    run_directory: str | Path,
    repository_root: str | Path,
    *,
    random_seed: int,
    batch_size: int,
    requested_epochs: int,
    learning_rate: float,
    weight_decay: float,
    train_manifest: str | Path,
    validation_manifest: str | Path,
    normalization_path: str | Path,
    train_samples: int,
    validation_samples: int,
    resume_checkpoint: str | Path | None,
    model_config: dict[str, Any],
) -> Path:
    """
    Write the configuration and input fingerprints for a run.
    """

    run_directory = Path(run_directory)
    repository_root = Path(repository_root)
    train_manifest = Path(train_manifest)
    validation_manifest = Path(validation_manifest)
    normalization_path = Path(normalization_path)

    metadata = {
        "run_tracking_version": (
            RUN_TRACKING_VERSION
        ),
        "run_id": run_directory.name,
        "random_seed": random_seed,
        "model": model_config,
        "training": {
            "objective": objective,
            "batch_size": batch_size,
            "optimizer": "AdamW",
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "requested_epochs": requested_epochs,
        },
        "dataset": {
            "train_manifest": (
                _repository_relative_path(
                    train_manifest,
                    repository_root,
                )
            ),
            "validation_manifest": (
                _repository_relative_path(
                    validation_manifest,
                    repository_root,
                )
            ),
            "train_samples": train_samples,
            "validation_samples": (
                validation_samples
            ),
            "train_manifest_sha256": (
                compute_file_sha256(
                    train_manifest
                )
            ),
            "validation_manifest_sha256": (
                compute_file_sha256(
                    validation_manifest
                )
            ),
        },
        "preprocessing": {
            "normalization_file": (
                _repository_relative_path(
                    normalization_path,
                    repository_root,
                )
            ),
            "normalization_sha256": (
                compute_file_sha256(
                    normalization_path
                )
            ),
        },
        "resume": {
            "resumed": (
                resume_checkpoint
                is not None
            ),
            "checkpoint": (
                None
                if resume_checkpoint is None
                else _repository_relative_path(
                    resume_checkpoint,
                    repository_root,
                )
            ),
        },
    }

    output_path = (run_directory / "run.json")

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=2,
        )

        file.write("\n")

    return output_path


def write_training_history(
    run_directory: str | Path,
    history: TrainingHistory,
    first_epoch: int = 1,
) -> Path:
    """
    Write epoch-by-epoch training results.

    first_epoch specifies the actual epoch number represented
    by history.epochs[0]. This matters when a run resumes from
    an existing checkpoint.
    """

    if first_epoch <= 0:
        raise ValueError("first_epoch must be greater than zero")

    run_directory = Path(run_directory)

    epochs = []

    for offset, result in enumerate(history.epochs):
        epoch_number = (first_epoch + offset)

        epochs.append(
            {
                "epoch": epoch_number,
                "training": (
                    epoch_metrics_to_dict(
                        result.training
                    )
                ),
                "validation": (
                    epoch_metrics_to_dict(
                        result.validation
                    )
                ),
            }
        )

    data = {
        "run_tracking_version": (RUN_TRACKING_VERSION),
        "epochs": epochs,
    }

    output_path = (run_directory / "history.json")

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
        )

        file.write("\n")

    return output_path