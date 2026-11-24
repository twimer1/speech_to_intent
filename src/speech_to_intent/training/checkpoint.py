from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from speech_to_intent.models.transformer.model import (
    SpeechToIntentTransformer,
)
from speech_to_intent.training.train_step import (
    EpochMetrics,
    TrainingEpochResult,
)


CHECKPOINT_VERSION = 2


@dataclass(frozen=True)
class LoadedCheckpoint:
    """
    Metadata restored from a training checkpoint.
    """

    completed_epoch: int
    best_validation_loss: float
    training_losses: EpochMetrics
    validation_losses: EpochMetrics


def _dict_to_epoch_metrics(
    values: dict,
) -> EpochMetrics:
    """
    Reconstruct EpochMetrics from checkpoint data.
    """

    return EpochMetrics(
        total=float(values["total"]),
        intent=float(values["intent"]),
        channel=float(values["channel"]),
        gain_db=float(values["gain_db"]),
        direction=float(values["direction"]),
        amount_db=float(values["amount_db"]),
        filter_type=float(values["filter_type"]),
        cutoff_hz=float(values["cutoff_hz"]),
        feature=float(values["feature"]),
        threshold_db=float(values["threshold_db"]),
        power_mode=float(values["power_mode"]),
        query_target=float(values["query_target"]),
        reset_scope=float(values["reset_scope"]),
        intent_accuracy=float(values["intent_accuracy"]),
        intent_confusion_matrix=(values["intent_confusion_matrix"]).to(dtype=torch.int64),
    )


def save_checkpoint(
    checkpoint_path: str | Path,
    model: SpeechToIntentTransformer,
    optimizer: torch.optim.Optimizer,
    completed_epoch: int,
    epoch_result: TrainingEpochResult,
    best_validation_loss: float,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
) -> None:
    """
    Save a training checkpoint.

    The checkpoint contains:

        - model parameters,
        - optimizer state,
        - completed epoch number,
        - best validation loss seen so far,
        - training losses,
        - validation losses,
        - checkpoint format version.
    """

    if completed_epoch <= 0:
        raise ValueError(
            "completed_epoch must be greater than zero"
        )

    checkpoint_path = Path(
        checkpoint_path
    )

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "completed_epoch": completed_epoch,
        "best_validation_loss": best_validation_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training_losses": asdict(
            epoch_result.training
        ),
        "validation_losses": asdict(
            epoch_result.validation
        ),
        "scheduler_state_dict": (
            scheduler.state_dict()
            if scheduler is not None
            else None
        ),
    }

    torch.save(
        checkpoint,
        checkpoint_path,
    )


def load_checkpoint(
    checkpoint_path: str | Path,
    model: SpeechToIntentTransformer,
    optimizer: torch.optim.Optimizer,
    map_location: str | torch.device = "cpu",
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
) -> LoadedCheckpoint:
    """
    Load a training checkpoint into an existing model
    and optimizer.

    Returns:
        Metadata describing the restored training state.
    """

    checkpoint_path = Path(
        checkpoint_path
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint does not exist: "
            f"{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=False,
    )

    version = checkpoint.get(
        "checkpoint_version"
    )

    if version != CHECKPOINT_VERSION:
        raise ValueError(
            "Unsupported checkpoint version: "
            f"{version}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    if scheduler is not None:
        scheduler_state = checkpoint.get(
            "scheduler_state_dict"
        )

        if scheduler_state is None:
            raise ValueError(
                "Checkpoint does not contain scheduler state"
            )

        scheduler.load_state_dict(scheduler_state)

    training_losses = _dict_to_epoch_metrics(
        checkpoint["training_losses"]
    )

    validation_losses = _dict_to_epoch_metrics(
        checkpoint["validation_losses"]
    )

    return LoadedCheckpoint(
        completed_epoch=int(
            checkpoint["completed_epoch"]
        ),
        best_validation_loss=float(
            checkpoint["best_validation_loss"]
        ),
        training_losses=training_losses,
        validation_losses=validation_losses,
    )