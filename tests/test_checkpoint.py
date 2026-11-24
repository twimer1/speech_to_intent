from pathlib import Path

import pytest
import torch

from speech_to_intent.models.transformer.model import (
    SpeechToIntentTransformer,
)
from speech_to_intent.training.checkpoint import (
    CHECKPOINT_VERSION,
    LoadedCheckpoint,
    load_checkpoint,
    save_checkpoint,
)
from speech_to_intent.training.train_step import (
    EpochMetrics,
    TrainingConfig,
    TrainingEpochResult,
    create_optimizer,
)

def assert_epoch_metrics_equal(
    actual: EpochMetrics,
    expected: EpochMetrics,
) -> None:
    assert actual.total == pytest.approx(expected.total)
    assert actual.intent == pytest.approx(expected.intent)
    assert actual.channel == pytest.approx(expected.channel)
    assert actual.gain_db == pytest.approx(expected.gain_db)
    assert actual.direction == pytest.approx(expected.direction)
    assert actual.amount_db == pytest.approx(expected.amount_db)
    assert actual.filter_type == pytest.approx(expected.filter_type)
    assert actual.cutoff_hz == pytest.approx(expected.cutoff_hz)
    assert actual.feature == pytest.approx(expected.feature)
    assert actual.threshold_db == pytest.approx(expected.threshold_db)
    assert actual.power_mode == pytest.approx(expected.power_mode)
    assert actual.query_target == pytest.approx(expected.query_target)
    assert actual.reset_scope == pytest.approx(expected.reset_scope)
    assert actual.intent_accuracy == pytest.approx(
        expected.intent_accuracy
    )

    assert torch.equal(
        actual.intent_confusion_matrix,
        expected.intent_confusion_matrix,
    )


def make_model() -> SpeechToIntentTransformer:
    return SpeechToIntentTransformer(
        feature_dim=40,
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        max_position_length=162,
    )


def make_epoch_losses(
    base_value: float,
) -> EpochMetrics:
    return EpochMetrics(
        total=base_value,
        intent=base_value + 0.1,
        channel=base_value + 0.2,
        gain_db=base_value + 0.3,
        direction=base_value + 0.4,
        amount_db=base_value + 0.5,
        filter_type=base_value + 0.6,
        cutoff_hz=base_value + 0.7,
        feature=base_value + 0.8,
        threshold_db=base_value + 0.9,
        power_mode=base_value + 1.0,
        query_target=base_value + 1.1,
        reset_scope=base_value + 1.2,
        intent_accuracy=base_value + 1.2,
    )


def make_epoch_result() -> TrainingEpochResult:
    return TrainingEpochResult(
        training=make_epoch_losses(
            1.0
        ),
        validation=make_epoch_losses(
            2.0
        ),
    )


def populate_optimizer_state(
    model: SpeechToIntentTransformer,
    optimizer: torch.optim.Optimizer,
) -> None:
    """
    Perform one artificial optimizer update so AdamW
    creates its internal running state.
    """

    optimizer.zero_grad(
        set_to_none=True
    )

    loss = sum(
        parameter.square().sum()
        for parameter in model.parameters()
    )

    loss.backward()

    optimizer.step()


def test_save_checkpoint_creates_file(
    tmp_path: Path,
):
    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    checkpoint_path = (
        tmp_path
        / "checkpoints"
        / "epoch_001.pt"
    )

    save_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        completed_epoch=1,
        epoch_result=make_epoch_result(),
        best_validation_loss=1.5,
    )

    assert checkpoint_path.is_file()


def test_save_checkpoint_creates_parent_directories(
    tmp_path: Path,
):
    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    checkpoint_path = (
        tmp_path
        / "nested"
        / "checkpoint"
        / "epoch_001.pt"
    )

    assert not checkpoint_path.parent.exists()

    save_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        completed_epoch=1,
        epoch_result=make_epoch_result(),
        best_validation_loss=1.5,
    )

    assert checkpoint_path.parent.is_dir()
    assert checkpoint_path.is_file()


@pytest.mark.parametrize(
    "completed_epoch",
    [
        0,
        -1,
        -5,
    ],
)
def test_save_checkpoint_rejects_nonpositive_epoch(
    tmp_path: Path,
    completed_epoch: int,
):
    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    with pytest.raises(
        ValueError,
        match="completed_epoch",
    ):
        save_checkpoint(
            checkpoint_path=(
                tmp_path / "checkpoint.pt"
            ),
            model=model,
            optimizer=optimizer,
            completed_epoch=completed_epoch,
            epoch_result=make_epoch_result(),
            best_validation_loss=1.5,
        )


def test_checkpoint_restores_model_parameters(
    tmp_path: Path,
):
    torch.manual_seed(0)

    original_model = make_model()

    original_optimizer = create_optimizer(
        model=original_model,
        config=TrainingConfig(),
    )

    checkpoint_path = (
        tmp_path / "checkpoint.pt"
    )

    saved_parameters = {
        name: parameter.detach().clone()
        for name, parameter
        in original_model.named_parameters()
    }

    save_checkpoint(
        checkpoint_path=checkpoint_path,
        model=original_model,
        optimizer=original_optimizer,
        completed_epoch=4,
        epoch_result=make_epoch_result(),
        best_validation_loss=1.5,
    )

    restored_model = make_model()

    restored_optimizer = create_optimizer(
        model=restored_model,
        config=TrainingConfig(),
    )

    load_checkpoint(
        checkpoint_path=checkpoint_path,
        model=restored_model,
        optimizer=restored_optimizer,
    )

    restored_parameters = {
        name: parameter.detach().clone()
        for name, parameter
        in restored_model.named_parameters()
    }

    assert (
        saved_parameters.keys()
        == restored_parameters.keys()
    )

    for name in saved_parameters:
        assert torch.equal(
            saved_parameters[name],
            restored_parameters[name],
        )


def test_checkpoint_restores_optimizer_state(
    tmp_path: Path,
):
    torch.manual_seed(0)

    original_model = make_model()

    original_optimizer = create_optimizer(
        model=original_model,
        config=TrainingConfig(),
    )

    populate_optimizer_state(
        model=original_model,
        optimizer=original_optimizer,
    )

    checkpoint_path = (
        tmp_path / "checkpoint.pt"
    )

    save_checkpoint(
        checkpoint_path=checkpoint_path,
        model=original_model,
        optimizer=original_optimizer,
        completed_epoch=3,
        epoch_result=make_epoch_result(),
        best_validation_loss=1.5,
    )

    restored_model = make_model()

    restored_optimizer = create_optimizer(
        model=restored_model,
        config=TrainingConfig(),
    )

    load_checkpoint(
        checkpoint_path=checkpoint_path,
        model=restored_model,
        optimizer=restored_optimizer,
    )

    original_state = (
        original_optimizer.state_dict()
    )

    restored_state = (
        restored_optimizer.state_dict()
    )

    assert (
        original_state["param_groups"]
        == restored_state["param_groups"]
    )

    assert (
        original_state["state"].keys()
        == restored_state["state"].keys()
    )

    for parameter_id in original_state["state"]:
        original_parameter_state = (
            original_state["state"][
                parameter_id
            ]
        )

        restored_parameter_state = (
            restored_state["state"][
                parameter_id
            ]
        )

        assert (
            original_parameter_state.keys()
            == restored_parameter_state.keys()
        )

        for key in original_parameter_state:
            original_value = (
                original_parameter_state[key]
            )

            restored_value = (
                restored_parameter_state[key]
            )

            if torch.is_tensor(
                original_value
            ):
                assert torch.equal(
                    original_value,
                    restored_value,
                )
            else:
                assert (
                    original_value
                    == restored_value
                )


def test_checkpoint_restores_epoch_and_losses(
    tmp_path: Path,
):
    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    epoch_result = make_epoch_result()

    checkpoint_path = (
        tmp_path / "checkpoint.pt"
    )

    

    save_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        completed_epoch=7,
        epoch_result=epoch_result,
        best_validation_loss=1.5,
    )

    restored_model = make_model()

    restored_optimizer = create_optimizer(
        model=restored_model,
        config=TrainingConfig(),
    )

    loaded = load_checkpoint(
        checkpoint_path=checkpoint_path,
        model=restored_model,
        optimizer=restored_optimizer,
    )

    assert isinstance(
        loaded,
        LoadedCheckpoint,
    )

    assert loaded.completed_epoch == 7

    assert_epoch_metrics_equal(
        loaded.training_losses,
        epoch_result.training,
    )

    assert_epoch_metrics_equal(
        loaded.validation_losses,
        epoch_result.validation,
    )


def test_checkpoint_contains_expected_version(
    tmp_path: Path,
):
    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    checkpoint_path = (
        tmp_path / "checkpoint.pt"
    )

    save_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        completed_epoch=1,
        epoch_result=make_epoch_result(),
        best_validation_loss=1.5,
    )

    checkpoint = torch.load(
        checkpoint_path,
        weights_only=False,
    )

    assert (
        checkpoint["checkpoint_version"]
        == CHECKPOINT_VERSION
    )


def test_load_checkpoint_rejects_unsupported_version(
    tmp_path: Path,
):
    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    checkpoint_path = (
        tmp_path / "checkpoint.pt"
    )

    save_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        completed_epoch=1,
        epoch_result=make_epoch_result(),
        best_validation_loss=1.5,
    )

    checkpoint = torch.load(
        checkpoint_path,
        weights_only=False,
    )

    checkpoint["checkpoint_version"] = (
        CHECKPOINT_VERSION + 1
    )

    torch.save(
        checkpoint,
        checkpoint_path,
    )

    restored_model = make_model()

    restored_optimizer = create_optimizer(
        model=restored_model,
        config=TrainingConfig(),
    )

    with pytest.raises(
        ValueError,
        match="Unsupported checkpoint version",
    ):
        load_checkpoint(
            checkpoint_path=checkpoint_path,
            model=restored_model,
            optimizer=restored_optimizer,
        )


def test_load_checkpoint_rejects_missing_file(
    tmp_path: Path,
):
    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    missing_path = (
        tmp_path / "does_not_exist.pt"
    )

    with pytest.raises(
        FileNotFoundError,
        match="Checkpoint does not exist",
    ):
        load_checkpoint(
            checkpoint_path=missing_path,
            model=model,
            optimizer=optimizer,
        )


def make_epoch_losses(
    base_value: float,
) -> EpochMetrics:
    confusion_matrix = torch.zeros(
        11,
        11,
        dtype=torch.int64,
    )

    confusion_matrix[0, 0] = 8
    confusion_matrix[0, 1] = 2

    return EpochMetrics(
        total=base_value,
        intent=base_value + 0.1,
        channel=base_value + 0.2,
        gain_db=base_value + 0.3,
        direction=base_value + 0.4,
        amount_db=base_value + 0.5,
        filter_type=base_value + 0.6,
        cutoff_hz=base_value + 0.7,
        feature=base_value + 0.8,
        threshold_db=base_value + 0.9,
        power_mode=base_value + 1.0,
        query_target=base_value + 1.1,
        reset_scope=base_value + 1.2,
        intent_accuracy=0.8,
        intent_confusion_matrix=confusion_matrix,
    )


def test_checkpoint_restores_intent_confusion_matrix(
    tmp_path: Path,
):
    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    epoch_result = make_epoch_result()

    checkpoint_path = (
        tmp_path / "checkpoint.pt"
    )

    save_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        completed_epoch=3,
        epoch_result=epoch_result,
        best_validation_loss=1.5,
    )

    restored_model = make_model()

    restored_optimizer = create_optimizer(
        model=restored_model,
        config=TrainingConfig(),
    )

    loaded = load_checkpoint(
        checkpoint_path=checkpoint_path,
        model=restored_model,
        optimizer=restored_optimizer,
    )

    assert torch.equal(
        loaded.training_losses.intent_confusion_matrix,
        epoch_result.training.intent_confusion_matrix,
    )

    assert torch.equal(
        loaded.validation_losses.intent_confusion_matrix,
        epoch_result.validation.intent_confusion_matrix,
    )


def test_checkpoint_restores_confusion_matrix_as_int64(
    tmp_path: Path,
):
    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    checkpoint_path = (
        tmp_path / "checkpoint.pt"
    )

    save_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        completed_epoch=2,
        epoch_result=make_epoch_result(),
        best_validation_loss=1.5,
    )

    restored_model = make_model()

    restored_optimizer = create_optimizer(
        model=restored_model,
        config=TrainingConfig(),
    )

    loaded = load_checkpoint(
        checkpoint_path=checkpoint_path,
        model=restored_model,
        optimizer=restored_optimizer,
    )

    assert (
        loaded.training_losses.intent_confusion_matrix.dtype
        == torch.int64
    )

    assert (
        loaded.validation_losses.intent_confusion_matrix.dtype
        == torch.int64
    )