from pathlib import Path
import json
import argparse

import torch
from torch.utils.data import DataLoader

from speech_to_intent.models.transformer.model import (
    SpeechToIntentTransformer,
)
from speech_to_intent.training.train_step import (
    TrainingConfig,
    create_optimizer,
    train_model,
)
from speech_to_intent.training.training_data_bridge import (
    SpeechToIntentDataset,
    collate_training_batch,
)
from speech_to_intent.training.run_tracking import (
    create_run_directory,
    write_run_metadata,
    write_training_history,
    write_validation_confusion_matrix,
)
from speech_to_intent.config.data_versions import (
    TRAIN_SPEECH_VERSION,
    VALIDATION_SPEECH_VERSION,
    PREPROCESSING_VERSION,
)

BATCH_SIZE = 16
NUM_EPOCHS = 5
RANDOM_SEED = 12345

def find_latest_checkpoint(
    runs_root: Path,
) -> Path:
    """
    Find the latest run that contains checkpoints/latest.pt.

    Run-directory names are timestamp based, so sorting the
    directory names places the newest run last.
    """

    if not runs_root.is_dir():
        raise FileNotFoundError(
            f"Runs directory does not exist: {runs_root}"
        )

    run_directories = sorted(
        (
            path
            for path in runs_root.iterdir()
            if path.is_dir()
        ),
        reverse=True,
    )

    for run_directory in run_directories:
        checkpoint_path = (
            run_directory
            / "checkpoints"
            / "latest.pt"
        )

        if checkpoint_path.is_file():
            return checkpoint_path

    raise FileNotFoundError(
        f"No latest.pt checkpoint found under "
        f"{runs_root}"
    )


def resolve_resume_from(
    resume_from: str | Path,
    repository_root: Path,
) -> Path:
    """
    Resolve --resume-from.

    Accepted forms:

        path to a .pt checkpoint

        path to a run directory:
            <run>/checkpoints/latest.pt

        path to a checkpoints directory:
            <run>/checkpoints/latest.pt

    Relative paths are interpreted relative to the
    repository root.
    """

    resume_path = Path(
        resume_from
    )

    if not resume_path.is_absolute():
        resume_path = (
            repository_root
            / resume_path
        )

    resume_path = resume_path.resolve()

    if resume_path.is_file():
        return resume_path

    if resume_path.is_dir():
        run_checkpoint = (
            resume_path
            / "checkpoints"
            / "latest.pt"
        )

        if run_checkpoint.is_file():
            return run_checkpoint

        checkpoint_directory_file = (
            resume_path
            / "latest.pt"
        )

        if checkpoint_directory_file.is_file():
            return checkpoint_directory_file

    raise FileNotFoundError(
        f"Could not resolve resume checkpoint from: "
        f"{resume_path}"
    )


def load_normalization(
    normalization_path: Path,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Load the frozen per-Mel-bin normalization values from the correct versioned directory.
    """

    with normalization_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        normalization = json.load(file)

    mean = torch.tensor(
        normalization["mean"],
        dtype=torch.float32,
    )

    inv_std = torch.tensor(
        normalization["inv_std"],
        dtype=torch.float32,
    )

    if mean.shape != (40,):
        raise ValueError(
            f"Expected normalization mean shape (40,), "
            f"got {tuple(mean.shape)}"
        )

    if inv_std.shape != (40,):
        raise ValueError(
            f"Expected normalization inv_std shape (40,), "
            f"got {tuple(inv_std.shape)}"
        )

    return mean, inv_std


def run_training(
    repository_root: Path,
    num_epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    random_seed: int = RANDOM_SEED,
    resume_checkpoint: Path | None = None,
):
    """
    Run the V1 FP32 speech-to-intent training process.
    """

    if random_seed < 0:
        raise ValueError("random_seed must not be negative")

    torch.manual_seed(random_seed)

    dataloader_generator = torch.Generator()

    dataloader_generator.manual_seed(random_seed)

    train_manifest = (
        repository_root
        / "data"
        / "speech"
        / TRAIN_SPEECH_VERSION 
        / "manifests"
        / "train.jsonl"
    )

    validation_manifest = (
        repository_root
        / "data"
        / "speech"
        / VALIDATION_SPEECH_VERSION
        / "manifests"
        / "validation.jsonl"
    )

    normalization_path = (
        repository_root
        / "data"
        / "preprocessing"
        / PREPROCESSING_VERSION
        / "normalization.json"
    )

    runs_root = (
        repository_root
        / "models"
        / "runs"
    )

    run_directory = create_run_directory(
        runs_root=runs_root,
    )

    checkpoint_dir = (
        run_directory
        / "checkpoints"
    )

    mean, inv_std = load_normalization(
        normalization_path
    )

    training_dataset = SpeechToIntentDataset(
        manifest_path=train_manifest,
        repository_root=repository_root,
        normalization_mean=mean,
        normalization_inv_std=inv_std,
    )

    validation_dataset = SpeechToIntentDataset(
        manifest_path=validation_manifest,
        repository_root=repository_root,
        normalization_mean=mean,
        normalization_inv_std=inv_std,
    )

    print(f"Training samples: {len(training_dataset)}")

    print(f"Validation samples: {len(validation_dataset)}")

    training_dataloader = DataLoader(
        training_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_training_batch,
        generator=dataloader_generator,
    )

    validation_dataloader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_training_batch,
    )

    model = SpeechToIntentTransformer(
        feature_dim=40,
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        max_position_length=224,
    )

    model_config = model.get_config()

    config = TrainingConfig(
        learning_rate=1e-3,
        weight_decay=1e-4,
    )

    optimizer = create_optimizer(
        model=model,
        config=config,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=1,
        threshold=0.001,
        min_lr=1e-5,
    )

    first_epoch = 1

    if resume_checkpoint is not None:
        print(f"Resume checkpoint: {resume_checkpoint}")
        checkpoint_data = torch.load(
            resume_checkpoint,
            map_location="cpu",
            weights_only=False,
        )

        first_epoch = int(checkpoint_data["completed_epoch"]) + 1

    print(f"Batch size: {batch_size}")
    print(f"Epochs: {num_epochs}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Weight decay: {config.weight_decay}")
    print(f"Random seed: {random_seed}")

    write_run_metadata(
        run_directory=run_directory,
        repository_root=repository_root,
        random_seed=random_seed,
        batch_size=batch_size,
        requested_epochs=num_epochs,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        train_manifest=train_manifest,
        validation_manifest=validation_manifest,
        normalization_path=normalization_path,
        train_samples=len(training_dataset),
        validation_samples=len(validation_dataset),
        resume_checkpoint=resume_checkpoint,
        model_config=model_config,
    )

    print(f"Run directory: {run_directory}")

    history = train_model(
        model=model,
        training_dataloader=training_dataloader,
        validation_dataloader=validation_dataloader,
        optimizer=optimizer,
        num_epochs=num_epochs,
        checkpoint_dir=checkpoint_dir,
        resume_checkpoint=resume_checkpoint,
        scheduler=scheduler,
    )

    write_training_history(
        run_directory=run_directory,
        history=history,
        first_epoch=first_epoch,
    )

    write_validation_confusion_matrix(
        run_directory=run_directory,
        history=history,
        first_epoch=first_epoch,
    )

    return model, history


def parse_args(
    args: list[str] | None = None,
):
    parser = argparse.ArgumentParser(
        description=(
            "Train the V1 speech-to-intent transformer."
        )
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=NUM_EPOCHS,
        help=(
            "Total number of training epochs. "
            "When resuming, this is the final target "
            "epoch number, not the number of additional "
            "epochs."
        ),
    )

    resume_group = parser.add_mutually_exclusive_group()

    resume_group.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume from latest.pt in the most recent "
            "training run that contains a checkpoint."
        ),
    )

    resume_group.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help=(
            "Resume from a specific checkpoint, run "
            "directory, or checkpoints directory. "
            "A run directory resolves to its "
            "checkpoints/latest.pt."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=(
            "Random seed used for model initialization "
            "and training-data shuffling."
        ),
    )

    parser.add_argument(
        "--objective",
        choices=("multitask", "intent_only"),
        default="multitask",
        help="Training objective for this run.",
    )

    return parser.parse_args(args)


def main():
    args = parse_args()

    repository_root = (
        Path(__file__)
        .resolve()
        .parents[3]
    )

    runs_root = (
        repository_root
        / "models"
        / "runs"
    )

    resume_checkpoint = None

    if args.resume:
        resume_checkpoint = (
            find_latest_checkpoint(
                runs_root
            )
        )

    elif args.resume_from is not None:
        resume_checkpoint = (
            resolve_resume_from(
                resume_from=args.resume_from,
                repository_root=repository_root,
            )
        )

    run_training(
        repository_root=repository_root,
        num_epochs=args.epochs,
        random_seed=args.seed,
        resume_checkpoint=resume_checkpoint,
    )


if __name__ == "__main__":
    main()