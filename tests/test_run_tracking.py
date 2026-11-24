import hashlib
import json
from pathlib import Path

import pytest
import torch

from speech_to_intent.training.run_tracking import (
    RUN_TRACKING_VERSION,
    compute_file_sha256,
    create_run_directory,
    epoch_metrics_to_dict,
    write_run_metadata,
    write_training_history,
    write_validation_confusion_matrix,
)
from speech_to_intent.training.train_step import (
    EpochMetrics,
    TrainingEpochResult,
    TrainingHistory,
)


def make_epoch_metrics(
    total: float,
    intent_accuracy: float,
) -> EpochMetrics:
    confusion_matrix = torch.zeros(
        11,
        11,
        dtype=torch.int64,
    )

    confusion_matrix[0, 0] = 8
    confusion_matrix[0, 1] = 2
    confusion_matrix[1, 1] = 5

    return EpochMetrics(
        total=total,
        intent=total + 0.1,
        channel=total + 0.2,
        gain_db=total + 0.3,
        direction=total + 0.4,
        amount_db=total + 0.5,
        filter_type=total + 0.6,
        cutoff_hz=total + 0.7,
        feature=total + 0.8,
        threshold_db=total + 0.9,
        power_mode=total + 1.0,
        query_target=total + 1.1,
        reset_scope=total + 1.2,
        intent_accuracy=intent_accuracy,
        intent_confusion_matrix=(
            confusion_matrix
        ),
    )


def make_training_history() -> TrainingHistory:
    return TrainingHistory(
        epochs=(
            TrainingEpochResult(
                training=make_epoch_metrics(
                    total=10.0,
                    intent_accuracy=0.50,
                ),
                validation=make_epoch_metrics(
                    total=11.0,
                    intent_accuracy=0.40,
                ),
            ),
            TrainingEpochResult(
                training=make_epoch_metrics(
                    total=9.0,
                    intent_accuracy=0.60,
                ),
                validation=make_epoch_metrics(
                    total=10.5,
                    intent_accuracy=0.45,
                ),
            ),
        )
    )


def test_compute_file_sha256_matches_known_hash(
    tmp_path: Path,
):
    file_path = (
        tmp_path / "sample.txt"
    )

    contents = b"speech-to-intent"

    file_path.write_bytes(
        contents
    )

    expected = hashlib.sha256(
        contents
    ).hexdigest()

    actual = compute_file_sha256(
        file_path
    )

    assert actual == expected


def test_compute_file_sha256_rejects_missing_file(
    tmp_path: Path,
):
    missing_path = (
        tmp_path / "missing.txt"
    )

    with pytest.raises(
        FileNotFoundError,
        match="File does not exist",
    ):
        compute_file_sha256(
            missing_path
        )


def test_create_run_directory_with_explicit_run_id(
    tmp_path: Path,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
        run_id="test_run",
    )

    assert run_directory == (
        tmp_path / "test_run"
    )

    assert run_directory.is_dir()


def test_create_run_directory_rejects_existing_directory(
    tmp_path: Path,
):
    create_run_directory(
        runs_root=tmp_path,
        run_id="duplicate",
    )

    with pytest.raises(
        FileExistsError,
    ):
        create_run_directory(
            runs_root=tmp_path,
            run_id="duplicate",
        )


def test_create_run_directory_generates_run_id(
    tmp_path: Path,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
    )

    assert run_directory.parent == tmp_path
    assert run_directory.is_dir()
    assert len(run_directory.name) > 0


def test_epoch_metrics_to_dict_converts_tensor_to_list():
    metrics = make_epoch_metrics(
        total=10.0,
        intent_accuracy=0.5,
    )

    data = epoch_metrics_to_dict(
        metrics
    )

    assert data["total_loss"] == pytest.approx(
        10.0
    )

    assert data["intent_accuracy"] == pytest.approx(
        0.5
    )

    matrix = data[
        "intent_confusion_matrix"
    ]

    assert isinstance(
        matrix,
        list,
    )

    assert len(matrix) == 11
    assert len(matrix[0]) == 11

    assert matrix[0][0] == 8
    assert matrix[0][1] == 2
    assert matrix[1][1] == 5


def test_write_run_metadata_creates_json(
    tmp_path: Path,
):
    repository_root = (
        tmp_path / "repository"
    )

    repository_root.mkdir()

    train_manifest = (
        repository_root
        / "train.jsonl"
    )

    validation_manifest = (
        repository_root
        / "validation.jsonl"
    )

    normalization_path = (
        repository_root
        / "normalization.json"
    )

    train_manifest.write_text(
        '{"sample": 1}\n',
        encoding="utf-8",
    )

    validation_manifest.write_text(
        '{"sample": 2}\n',
        encoding="utf-8",
    )

    normalization_path.write_text(
        '{"mean": []}\n',
        encoding="utf-8",
    )

    run_directory = create_run_directory(
        runs_root=tmp_path / "runs",
        run_id="run_001",
    )

    output_path = write_run_metadata(
        run_directory=run_directory,
        repository_root=repository_root,
        random_seed=12345,
        batch_size=16,
        requested_epochs=10,
        learning_rate=1e-3,
        weight_decay=1e-4,
        train_manifest=train_manifest,
        validation_manifest=validation_manifest,
        normalization_path=normalization_path,
        train_samples=4984,
        validation_samples=2519,
        resume_checkpoint=None,
        model_config={
            "feature_dim": 40,
            "d_model": 64,
            "num_heads": 4,
        },
    )

    assert output_path == (
        run_directory / "run.json"
    )

    assert output_path.is_file()

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    assert (
        data["run_tracking_version"]
        == RUN_TRACKING_VERSION
    )

    assert data["run_id"] == "run_001"
    assert data["random_seed"] == 12345

    assert (
        data["training"]["batch_size"]
        == 16
    )

    assert (
        data["training"]["requested_epochs"]
        == 10
    )

    assert (
        data["dataset"]["train_samples"]
        == 4984
    )

    assert (
        data["dataset"]["validation_samples"]
        == 2519
    )

    assert data["resume"]["resumed"] is False
    assert data["resume"]["checkpoint"] is None


def test_write_run_metadata_stores_expected_hashes(
    tmp_path: Path,
):
    repository_root = (
        tmp_path / "repository"
    )

    repository_root.mkdir()

    train_manifest = (
        repository_root
        / "train.jsonl"
    )

    validation_manifest = (
        repository_root
        / "validation.jsonl"
    )

    normalization_path = (
        repository_root
        / "normalization.json"
    )

    train_manifest.write_text(
        "train data\n",
        encoding="utf-8",
    )

    validation_manifest.write_text(
        "validation data\n",
        encoding="utf-8",
    )

    normalization_path.write_text(
        "normalization data\n",
        encoding="utf-8",
    )

    run_directory = create_run_directory(
        runs_root=tmp_path / "runs",
        run_id="run_001",
    )

    output_path = write_run_metadata(
        run_directory=run_directory,
        repository_root=repository_root,
        random_seed=1,
        batch_size=4,
        requested_epochs=2,
        learning_rate=1e-3,
        weight_decay=1e-4,
        train_manifest=train_manifest,
        validation_manifest=validation_manifest,
        normalization_path=normalization_path,
        train_samples=10,
        validation_samples=5,
        resume_checkpoint=None,
        model_config={},
    )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    assert (
        data["dataset"][
            "train_manifest_sha256"
        ]
        == compute_file_sha256(
            train_manifest
        )
    )

    assert (
        data["dataset"][
            "validation_manifest_sha256"
        ]
        == compute_file_sha256(
            validation_manifest
        )
    )

    assert (
        data["preprocessing"][
            "normalization_sha256"
        ]
        == compute_file_sha256(
            normalization_path
        )
    )


def test_write_run_metadata_records_resume_checkpoint(
    tmp_path: Path,
):
    repository_root = (
        tmp_path / "repository"
    )

    repository_root.mkdir()

    train_manifest = (
        repository_root
        / "train.jsonl"
    )

    validation_manifest = (
        repository_root
        / "validation.jsonl"
    )

    normalization_path = (
        repository_root
        / "normalization.json"
    )

    checkpoint_path = (
        repository_root
        / "models"
        / "checkpoints"
        / "latest.pt"
    )

    checkpoint_path.parent.mkdir(
        parents=True,
    )

    train_manifest.write_text(
        "train",
        encoding="utf-8",
    )

    validation_manifest.write_text(
        "validation",
        encoding="utf-8",
    )

    normalization_path.write_text(
        "normalization",
        encoding="utf-8",
    )

    checkpoint_path.write_bytes(
        b"checkpoint"
    )

    run_directory = create_run_directory(
        runs_root=tmp_path / "runs",
        run_id="resume_run",
    )

    output_path = write_run_metadata(
        run_directory=run_directory,
        repository_root=repository_root,
        random_seed=12345,
        batch_size=16,
        requested_epochs=10,
        learning_rate=1e-3,
        weight_decay=1e-4,
        train_manifest=train_manifest,
        validation_manifest=validation_manifest,
        normalization_path=normalization_path,
        train_samples=4984,
        validation_samples=2519,
        resume_checkpoint=checkpoint_path,
        model_config={},
    )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    assert data["resume"]["resumed"] is True

    assert (data["resume"]["checkpoint"] == "models/checkpoints/latest.pt")


def test_write_training_history_creates_json(
    tmp_path: Path,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
        run_id="run_001",
    )

    history = make_training_history()

    output_path = write_training_history(
        run_directory=run_directory,
        history=history,
    )

    assert output_path == (
        run_directory / "history.json"
    )

    assert output_path.is_file()

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    assert (
        data["run_tracking_version"]
        == RUN_TRACKING_VERSION
    )

    assert len(data["epochs"]) == 2

    assert data["epochs"][0]["epoch"] == 1
    assert data["epochs"][1]["epoch"] == 2


def test_write_training_history_preserves_metrics(
    tmp_path: Path,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
        run_id="run_001",
    )

    history = make_training_history()

    output_path = write_training_history(
        run_directory=run_directory,
        history=history,
    )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    epoch_1 = data["epochs"][0]

    assert epoch_1[
        "training"
    ]["total_loss"] == pytest.approx(
        10.0
    )

    assert epoch_1[
        "training"
    ]["intent_accuracy"] == pytest.approx(
        0.50
    )

    assert epoch_1[
        "validation"
    ]["total_loss"] == pytest.approx(
        11.0
    )

    assert epoch_1[
        "validation"
    ]["intent_accuracy"] == pytest.approx(
        0.40
    )

    assert (
        epoch_1["training"][
            "intent_confusion_matrix"
        ][0][0]
        == 8
    )


def test_write_training_history_supports_resumed_epoch_numbering(
    tmp_path: Path,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
        run_id="resume_run",
    )

    history = make_training_history()

    output_path = write_training_history(
        run_directory=run_directory,
        history=history,
        first_epoch=6,
    )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    assert data["epochs"][0]["epoch"] == 6
    assert data["epochs"][1]["epoch"] == 7


@pytest.mark.parametrize(
    "first_epoch",
    [
        0,
        -1,
        -10,
    ],
)
def test_write_training_history_rejects_nonpositive_first_epoch(
    tmp_path: Path,
    first_epoch: int,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
        run_id=(
            f"run_{first_epoch}"
        ),
    )

    with pytest.raises(
        ValueError,
        match="first_epoch",
    ):
        write_training_history(
            run_directory=run_directory,
            history=make_training_history(),
            first_epoch=first_epoch,
        )


def test_write_validation_confusion_matrix_creates_json(
    tmp_path: Path,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
        run_id="run_001",
    )

    history = make_training_history()

    output_path = write_validation_confusion_matrix(
        run_directory=run_directory,
        history=history,
    )

    assert output_path == (
        run_directory
        / "validation_confusion_matrix.json"
    )

    assert output_path.is_file()

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    assert (
        data["run_tracking_version"]
        == RUN_TRACKING_VERSION
    )


def test_write_validation_confusion_matrix_selects_lowest_validation_loss(
    tmp_path: Path,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
        run_id="run_001",
    )

    history = TrainingHistory(
        epochs=(
            TrainingEpochResult(
                training=make_epoch_metrics(
                    total=10.0,
                    intent_accuracy=0.50,
                ),
                validation=make_epoch_metrics(
                    total=12.0,
                    intent_accuracy=0.30,
                ),
            ),
            TrainingEpochResult(
                training=make_epoch_metrics(
                    total=9.0,
                    intent_accuracy=0.60,
                ),
                validation=make_epoch_metrics(
                    total=10.0,
                    intent_accuracy=0.45,
                ),
            ),
            TrainingEpochResult(
                training=make_epoch_metrics(
                    total=8.0,
                    intent_accuracy=0.70,
                ),
                validation=make_epoch_metrics(
                    total=11.0,
                    intent_accuracy=0.40,
                ),
            ),
        )
    )

    output_path = write_validation_confusion_matrix(
        run_directory=run_directory,
        history=history,
    )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    assert data["epoch"] == 2

    assert (
        data["validation_total_loss"]
        == pytest.approx(10.0)
    )

    assert (
        data["overall_intent_accuracy"]
        == pytest.approx(0.45)
    )

    assert (
        data["selection_metric"]
        == "validation_total_loss"
    )


def test_write_validation_confusion_matrix_supports_resumed_epoch_numbering(
    tmp_path: Path,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
        run_id="resume_run",
    )

    history = TrainingHistory(
        epochs=(
            TrainingEpochResult(
                training=make_epoch_metrics(
                    total=10.0,
                    intent_accuracy=0.50,
                ),
                validation=make_epoch_metrics(
                    total=12.0,
                    intent_accuracy=0.30,
                ),
            ),
            TrainingEpochResult(
                training=make_epoch_metrics(
                    total=9.0,
                    intent_accuracy=0.60,
                ),
                validation=make_epoch_metrics(
                    total=10.0,
                    intent_accuracy=0.45,
                ),
            ),
        )
    )

    output_path = write_validation_confusion_matrix(
        run_directory=run_directory,
        history=history,
        first_epoch=6,
    )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    assert data["epoch"] == 7


def test_write_validation_confusion_matrix_stores_matrix(
    tmp_path: Path,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
        run_id="run_001",
    )

    history = make_training_history()

    output_path = write_validation_confusion_matrix(
        run_directory=run_directory,
        history=history,
    )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    matrix = data["matrix"]

    assert len(matrix) == 11
    assert len(matrix[0]) == 11

    assert matrix[0][0] == 8
    assert matrix[0][1] == 2
    assert matrix[1][1] == 5


def test_write_validation_confusion_matrix_stores_matrix_orientation(
    tmp_path: Path,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
        run_id="run_001",
    )

    history = make_training_history()

    output_path = write_validation_confusion_matrix(
        run_directory=run_directory,
        history=history,
    )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    assert (
        data["row_definition"]
        == "true_intent"
    )

    assert (
        data["column_definition"]
        == "predicted_intent"
    )


def test_write_validation_confusion_matrix_stores_intent_names(
    tmp_path: Path,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
        run_id="run_001",
    )

    history = make_training_history()

    output_path = write_validation_confusion_matrix(
        run_directory=run_directory,
        history=history,
    )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    assert len(data["intent_names"]) == 11

    assert data["intent_names"][0] == "SET_GAIN"


def test_write_validation_confusion_matrix_stores_per_intent_accuracy(
    tmp_path: Path,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
        run_id="run_001",
    )

    history = make_training_history()

    output_path = write_validation_confusion_matrix(
        run_directory=run_directory,
        history=history,
    )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    per_intent = data[
        "per_intent_accuracy"
    ]

    assert len(per_intent) == 11

    first = per_intent[0]

    assert first["intent"] == "SET_GAIN"
    assert first["correct"] == 8
    assert first["total"] == 10
    assert first["accuracy"] == pytest.approx(
        0.8
    )


def test_write_validation_confusion_matrix_handles_intent_with_no_samples(
    tmp_path: Path,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
        run_id="run_001",
    )

    history = make_training_history()

    output_path = write_validation_confusion_matrix(
        run_directory=run_directory,
        history=history,
    )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    per_intent = data[
        "per_intent_accuracy"
    ]

    empty_intent = per_intent[2]

    assert empty_intent["correct"] == 0
    assert empty_intent["total"] == 0
    assert empty_intent["accuracy"] is None


@pytest.mark.parametrize(
    "first_epoch",
    [
        0,
        -1,
        -10,
    ],
)
def test_write_validation_confusion_matrix_rejects_nonpositive_first_epoch(
    tmp_path: Path,
    first_epoch: int,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
        run_id=f"run_{first_epoch}",
    )

    with pytest.raises(
        ValueError,
        match="first_epoch",
    ):
        write_validation_confusion_matrix(
            run_directory=run_directory,
            history=make_training_history(),
            first_epoch=first_epoch,
        )


def test_write_validation_confusion_matrix_rejects_empty_history(
    tmp_path: Path,
):
    run_directory = create_run_directory(
        runs_root=tmp_path,
        run_id="empty_run",
    )

    empty_history = TrainingHistory(
        epochs=()
    )

    with pytest.raises(
        ValueError,
        match="contains no epochs",
    ):
        write_validation_confusion_matrix(
            run_directory=run_directory,
            history=empty_history,
        )