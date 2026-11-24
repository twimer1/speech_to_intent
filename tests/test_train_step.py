import torch
import pytest
from pathlib import Path

from speech_to_intent.models.transformer.model import (
    SpeechToIntentTransformer,
)
from speech_to_intent.models.transformer.model_input import (
    TransformerBatch,
)
from speech_to_intent.training.targets import (
    BatchedTargets,
    INACTIVE_TARGET,
)
from speech_to_intent.training.training_data_bridge import (
    TrainingBatch,
)
from speech_to_intent.training.train_step import (
    EpochMetrics,
    TrainingConfig,
    TrainingEpochResult,
    TrainingHistory,
    create_optimizer,
    run_training_epoch,
    train_epoch,
    train_model,
    train_step,
    validate_epoch,
)
from speech_to_intent.training.metrics import (
    NUM_INTENTS,
)

def make_training_batch() -> TrainingBatch:
    features = torch.randn(
        3,
        24,
        40,
        dtype=torch.float32,
    )

    lengths = torch.tensor(
        [24, 20, 16],
        dtype=torch.int64,
    )

    valid_mask = (
        torch.arange(24).unsqueeze(0)
        < lengths.unsqueeze(1)
    )

    model_inputs = TransformerBatch(
        features=features,
        lengths=lengths,
        valid_mask=valid_mask,
    )

    targets = BatchedTargets(
        intent=torch.tensor(
            [0, 7, 8],
            dtype=torch.int64,
        ),
        channel=torch.tensor(
            [0, INACTIVE_TARGET, 2],
            dtype=torch.int64,
        ),
        gain_db=torch.tensor(
            [4, INACTIVE_TARGET, INACTIVE_TARGET],
            dtype=torch.int64,
        ),
        direction=torch.tensor(
            [
                INACTIVE_TARGET,
                INACTIVE_TARGET,
                INACTIVE_TARGET,
            ],
            dtype=torch.int64,
        ),
        amount_db=torch.tensor(
            [
                INACTIVE_TARGET,
                INACTIVE_TARGET,
                INACTIVE_TARGET,
            ],
            dtype=torch.int64,
        ),
        filter_type=torch.tensor(
            [
                INACTIVE_TARGET,
                INACTIVE_TARGET,
                INACTIVE_TARGET,
            ],
            dtype=torch.int64,
        ),
        cutoff_hz=torch.tensor(
            [
                INACTIVE_TARGET,
                INACTIVE_TARGET,
                INACTIVE_TARGET,
            ],
            dtype=torch.int64,
        ),
        feature=torch.tensor(
            [
                INACTIVE_TARGET,
                INACTIVE_TARGET,
                INACTIVE_TARGET,
            ],
            dtype=torch.int64,
        ),
        threshold_db=torch.tensor(
            [
                INACTIVE_TARGET,
                INACTIVE_TARGET,
                INACTIVE_TARGET,
            ],
            dtype=torch.int64,
        ),
        power_mode=torch.tensor(
            [
                INACTIVE_TARGET,
                1,
                INACTIVE_TARGET,
            ],
            dtype=torch.int64,
        ),
        query_target=torch.tensor(
            [
                INACTIVE_TARGET,
                INACTIVE_TARGET,
                4,
            ],
            dtype=torch.int64,
        ),
        reset_scope=torch.tensor(
            [
                INACTIVE_TARGET,
                INACTIVE_TARGET,
                INACTIVE_TARGET,
            ],
            dtype=torch.int64,
        ),
    )

    return TrainingBatch(
        model_inputs=model_inputs,
        targets=targets,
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


def test_training_config_defaults():
    config = TrainingConfig()

    assert config.learning_rate == pytest.approx(1e-3)
    assert config.weight_decay == pytest.approx(1e-4)


def test_create_optimizer_returns_adamw():
    model = make_model()
    config = TrainingConfig()

    optimizer = create_optimizer(
        model=model,
        config=config,
    )

    assert isinstance(
        optimizer,
        torch.optim.AdamW,
    )


def test_create_optimizer_rejects_nonpositive_learning_rate():
    model = make_model()

    config = TrainingConfig(
        learning_rate=0.0,
    )

    with pytest.raises(
        ValueError,
        match="learning_rate",
    ):
        create_optimizer(
            model=model,
            config=config,
        )


def test_create_optimizer_rejects_negative_weight_decay():
    model = make_model()

    config = TrainingConfig(
        weight_decay=-1e-4,
    )

    with pytest.raises(
        ValueError,
        match="weight_decay",
    ):
        create_optimizer(
            model=model,
            config=config,
        )


def test_train_step_returns_finite_loss():
    torch.manual_seed(0)

    model = make_model()
    batch = make_training_batch()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    _, losses = train_step(
        model=model,
        batch=batch,
        optimizer=optimizer,
    )

    assert torch.isfinite(
        losses.total
    )

    assert losses.total.item() > 0.0


def test_train_step_places_model_in_training_mode():
    model = make_model()
    model.eval()

    batch = make_training_batch()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    train_step(
        model=model,
        batch=batch,
        optimizer=optimizer,
    )

    assert model.training


def test_train_step_updates_model_parameters():
    torch.manual_seed(0)

    model = make_model()
    batch = make_training_batch()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    before = (
        model.output_heads.intent_head.weight
        .detach()
        .clone()
    )

    train_step(
        model=model,
        batch=batch,
        optimizer=optimizer,
    )

    after = (
        model.output_heads.intent_head.weight
        .detach()
        .clone()
    )

    assert not torch.equal(
        before,
        after,
    )


def test_train_step_produces_gradients():
    torch.manual_seed(0)

    model = make_model()
    batch = make_training_batch()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    train_step(
        model=model,
        batch=batch,
        optimizer=optimizer,
    )

    assert (
        model.output_heads.intent_head.weight.grad
        is not None
    )

    assert torch.any(
        model.output_heads.intent_head.weight.grad
        != 0.0
    )


def test_train_step_clears_old_gradients():
    torch.manual_seed(0)

    model = make_model()
    batch = make_training_batch()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    parameter = (
        model.output_heads.intent_head.weight
    )

    parameter.grad = torch.full_like(
        parameter,
        123.0,
    )

    train_step(
        model=model,
        batch=batch,
        optimizer=optimizer,
    )

    assert parameter.grad is not None

    assert not torch.all(
        parameter.grad == 123.0
    )

def test_train_epoch_returns_finite_average_losses():
    torch.manual_seed(0)

    samples = [
        make_training_batch(),
        make_training_batch(),
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    losses = train_epoch(
        model=model,
        dataloader=samples,
        optimizer=optimizer,
    )

    assert isinstance(
        losses,
        EpochMetrics,
    )

    loss_values = [
        losses.total,
        losses.intent,
        losses.channel,
        losses.gain_db,
        losses.direction,
        losses.amount_db,
        losses.filter_type,
        losses.cutoff_hz,
        losses.feature,
        losses.threshold_db,
        losses.power_mode,
        losses.query_target,
        losses.reset_scope,
    ]

    for value in loss_values:
        assert torch.isfinite(
            torch.tensor(value)
        )


def test_train_epoch_updates_model_parameters():
    torch.manual_seed(0)

    samples = [
        make_training_batch(),
        make_training_batch(),
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    before = (
        model.output_heads.intent_head.weight
        .detach()
        .clone()
    )

    train_epoch(
        model=model,
        dataloader=samples,
        optimizer=optimizer,
    )

    after = (
        model.output_heads.intent_head.weight
        .detach()
        .clone()
    )

    assert not torch.equal(
        before,
        after,
    )


def test_train_epoch_processes_multiple_batches():
    torch.manual_seed(0)

    samples = [
        make_training_batch(),
        make_training_batch(),
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    step_count = 0

    original_step = optimizer.step

    def counted_step(*args, **kwargs):
        nonlocal step_count

        step_count += 1

        return original_step(
            *args,
            **kwargs,
        )

    optimizer.step = counted_step

    train_epoch(
        model=model,
        dataloader=samples,
        optimizer=optimizer,
    )

    assert step_count == 3


def test_train_epoch_sets_model_to_training_mode():
    model = make_model()

    model.eval()

    samples = [
        make_training_batch(),
        make_training_batch(),
    ]

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    train_epoch(
        model=model,
        dataloader=samples,
        optimizer=optimizer,
    )

    assert model.training


def test_train_epoch_rejects_empty_dataloader():
    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    with pytest.raises(
        ValueError,
        match="no training batches",
    ):
        train_epoch(
            model=model,
            dataloader=[],
            optimizer=optimizer,
        )

def test_validate_epoch_returns_finite_average_losses():
    torch.manual_seed(0)

    samples = [
        make_training_batch(),
        make_training_batch(),
        make_training_batch(),
    ]

    model = make_model()

    losses = validate_epoch(
        model=model,
        dataloader=samples,
    )

    assert isinstance(
        losses,
        EpochMetrics,
    )

    loss_values = [
        losses.total,
        losses.intent,
        losses.channel,
        losses.gain_db,
        losses.direction,
        losses.amount_db,
        losses.filter_type,
        losses.cutoff_hz,
        losses.feature,
        losses.threshold_db,
        losses.power_mode,
        losses.query_target,
        losses.reset_scope,
    ]

    for value in loss_values:
        assert torch.isfinite(
            torch.tensor(value)
        )


def test_validate_epoch_sets_model_to_evaluation_mode():
    model = make_model()

    model.train()

    samples = [
        make_training_batch(),
        make_training_batch(),
    ]

    validate_epoch(
        model=model,
        dataloader=samples,
    )

    assert not model.training


def test_validate_epoch_does_not_update_model_parameters():
    torch.manual_seed(0)

    model = make_model()

    samples = [
        make_training_batch(),
        make_training_batch(),
        make_training_batch(),
    ]

    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    validate_epoch(
        model=model,
        dataloader=samples,
    )

    after = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    assert before.keys() == after.keys()

    for name in before:
        assert torch.equal(
            before[name],
            after[name],
        )


def test_validate_epoch_does_not_create_gradients():
    torch.manual_seed(0)

    model = make_model()

    samples = [
        make_training_batch(),
        make_training_batch(),
    ]

    validate_epoch(
        model=model,
        dataloader=samples,
    )

    for parameter in model.parameters():
        assert parameter.grad is None


def test_validate_epoch_does_not_overwrite_existing_gradients():
    torch.manual_seed(0)

    model = make_model()

    parameter = model.output_heads.intent_head.weight

    existing_gradient = torch.full_like(
        parameter,
        7.0,
    )

    parameter.grad = existing_gradient.clone()

    samples = [
        make_training_batch(),
        make_training_batch(),
    ]

    validate_epoch(
        model=model,
        dataloader=samples,
    )

    assert parameter.grad is not None

    assert torch.equal(
        parameter.grad,
        existing_gradient,
    )


def test_validate_epoch_rejects_empty_dataloader():
    model = make_model()

    with pytest.raises(
        ValueError,
        match="no validation batches",
    ):
        validate_epoch(
            model=model,
            dataloader=[],
        )

def test_run_training_epoch_returns_training_and_validation_losses():
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    result = run_training_epoch(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
    )

    assert isinstance(
        result,
        TrainingEpochResult,
    )

    assert isinstance(
        result.training,
        EpochMetrics,
    )

    assert isinstance(
        result.validation,
        EpochMetrics,
    )

    assert torch.isfinite(
        torch.tensor(result.training.total)
    )

    assert torch.isfinite(
        torch.tensor(result.validation.total)
    )


def test_run_training_epoch_updates_model_during_training():
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    before = (
        model.output_heads.intent_head.weight
        .detach()
        .clone()
    )

    run_training_epoch(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
    )

    after = (
        model.output_heads.intent_head.weight
        .detach()
        .clone()
    )

    assert not torch.equal(
        before,
        after,
    )


def test_run_training_epoch_finishes_in_evaluation_mode():
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    run_training_epoch(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
    )

    assert not model.training


def test_run_training_epoch_validation_does_not_update_parameters():
    torch.manual_seed(0)

    model = make_model()

    training_batches = [
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    train_epoch(
        model=model,
        dataloader=training_batches,
        optimizer=optimizer,
    )

    after_training = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    validate_epoch(
        model=model,
        dataloader=validation_batches,
    )

    after_validation = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    for name in after_training:
        assert torch.equal(
            after_training[name],
            after_validation[name],
        )


def test_run_training_epoch_rejects_empty_training_data():
    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    with pytest.raises(
        ValueError,
        match="no training batches",
    ):
        run_training_epoch(
            model=model,
            training_dataloader=[],
            validation_dataloader=[
                make_training_batch(),
            ],
            optimizer=optimizer,
        )


def test_run_training_epoch_rejects_empty_validation_data():
    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    with pytest.raises(
        ValueError,
        match="no validation batches",
    ):
        run_training_epoch(
            model=model,
            training_dataloader=[
                make_training_batch(),
            ],
            validation_dataloader=[],
            optimizer=optimizer,
        )


def test_train_model_returns_history_for_all_epochs():
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    history = train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=3,
    )

    assert isinstance(
        history,
        TrainingHistory,
    )

    assert len(history.epochs) == 3

    for result in history.epochs:
        assert isinstance(
            result,
            TrainingEpochResult,
        )

        assert isinstance(
            result.training,
            EpochMetrics,
        )

        assert isinstance(
            result.validation,
            EpochMetrics,
        )


def test_train_model_returns_finite_losses():
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    history = train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=2,
    )

    for result in history.epochs:
        assert torch.isfinite(
            torch.tensor(
                result.training.total
            )
        )

        assert torch.isfinite(
            torch.tensor(
                result.validation.total
            )
        )


def test_train_model_updates_parameters_across_epochs():
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    before = (
        model.output_heads.intent_head.weight
        .detach()
        .clone()
    )

    train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=3,
    )

    after = (
        model.output_heads.intent_head.weight
        .detach()
        .clone()
    )

    assert not torch.equal(
        before,
        after,
    )


def test_train_model_runs_requested_number_of_training_epochs():
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    step_count = 0

    original_step = optimizer.step

    def counted_step(*args, **kwargs):
        nonlocal step_count

        step_count += 1

        return original_step(
            *args,
            **kwargs,
        )

    optimizer.step = counted_step

    train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=3,
    )

    # 2 training batches × 3 epochs
    assert step_count == 6


def test_train_model_prints_progress_for_each_epoch(
    capsys,
):
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=2,
    )

    captured = capsys.readouterr()

    assert "Epoch 1/2" in captured.out
    assert "Epoch 2/2" in captured.out
    assert "train_loss=" in captured.out
    assert "val_loss=" in captured.out
    assert "train_intent=" in captured.out
    assert "val_intent=" in captured.out


def test_train_model_finishes_in_evaluation_mode():
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=2,
    )

    assert not model.training


@pytest.mark.parametrize(
    "num_epochs",
    [
        0,
        -1,
        -5,
    ],
)
def test_train_model_rejects_nonpositive_epoch_count(
    num_epochs,
):
    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    with pytest.raises(
        ValueError,
        match="num_epochs",
    ):
        train_model(
            model=model,
            training_dataloader=[
                make_training_batch(),
            ],
            validation_dataloader=[
                make_training_batch(),
            ],
            optimizer=optimizer,
            num_epochs=num_epochs,
        )


def test_train_model_creates_latest_and_best_checkpoints(
    tmp_path,
):
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=2,
        checkpoint_dir=tmp_path,
    )

    assert (
        tmp_path / "latest.pt"
    ).is_file()

    assert (
        tmp_path / "best.pt"
    ).is_file()


def test_train_model_without_checkpoint_dir_creates_no_checkpoint():
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    history = train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=1,
    )

    assert len(
        history.epochs
    ) == 1


def test_train_model_latest_checkpoint_is_last_epoch(
    tmp_path,
):
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=3,
        checkpoint_dir=tmp_path,
    )

    checkpoint = torch.load(
        tmp_path / "latest.pt",
        weights_only=False,
    )

    assert (
        checkpoint["completed_epoch"]
        == 3
    )


def test_train_model_best_checkpoint_matches_lowest_validation_loss(
    tmp_path,
):
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    history = train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=3,
        checkpoint_dir=tmp_path,
    )

    expected_best_epoch = min(
        range(len(history.epochs)),
        key=lambda index: (
            history.epochs[index]
            .validation
            .total
        ),
    ) + 1

    checkpoint = torch.load(
        tmp_path / "best.pt",
        weights_only=False,
    )

    assert (
        checkpoint["completed_epoch"]
        == expected_best_epoch
    )


def test_train_model_best_checkpoint_stores_best_validation_loss(
    tmp_path,
):
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    history = train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=3,
        checkpoint_dir=tmp_path,
    )

    expected_best_loss = min(
        result.validation.total
        for result in history.epochs
    )

    checkpoint = torch.load(
        tmp_path / "best.pt",
        weights_only=False,
    )

    assert checkpoint[
        "validation_losses"
    ]["total"] == pytest.approx(
        expected_best_loss
    )


def test_train_model_checkpoint_directory_is_created(
    tmp_path,
):
    torch.manual_seed(0)

    checkpoint_dir = (
        tmp_path
        / "nested"
        / "checkpoints"
    )

    assert not checkpoint_dir.exists()

    training_batches = [
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=1,
        checkpoint_dir=checkpoint_dir,
    )

    assert checkpoint_dir.is_dir()

    assert (
        checkpoint_dir / "latest.pt"
    ).is_file()

    assert (
        checkpoint_dir / "best.pt"
    ).is_file()


def test_train_model_resume_continues_from_completed_epoch(
    tmp_path,
):
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=2,
        checkpoint_dir=tmp_path,
    )

    resumed_model = make_model()

    resumed_optimizer = create_optimizer(
        model=resumed_model,
        config=TrainingConfig(),
    )

    history = train_model(
        model=resumed_model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=resumed_optimizer,
        num_epochs=4,
        checkpoint_dir=tmp_path,
        resume_checkpoint=(
            tmp_path / "latest.pt"
        ),
    )

    assert len(history.epochs) == 2

    latest = torch.load(
        tmp_path / "latest.pt",
        weights_only=False,
    )

    assert latest["completed_epoch"] == 4


def test_train_model_resume_prints_correct_epoch_numbers(
    tmp_path,
    capsys,
):
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=2,
        checkpoint_dir=tmp_path,
    )

    capsys.readouterr()

    resumed_model = make_model()

    resumed_optimizer = create_optimizer(
        model=resumed_model,
        config=TrainingConfig(),
    )

    train_model(
        model=resumed_model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=resumed_optimizer,
        num_epochs=4,
        checkpoint_dir=tmp_path,
        resume_checkpoint=(
            tmp_path / "latest.pt"
        ),
    )

    captured = capsys.readouterr()

    assert "Resuming from epoch 2" in captured.out
    assert "Epoch 3/4" in captured.out
    assert "Epoch 4/4" in captured.out

def test_train_model_resume_restores_model_state(
    tmp_path,
):
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    original_model = make_model()

    original_optimizer = create_optimizer(
        model=original_model,
        config=TrainingConfig(),
    )

    train_model(
        model=original_model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=original_optimizer,
        num_epochs=1,
        checkpoint_dir=tmp_path,
    )

    checkpoint = torch.load(
        tmp_path / "latest.pt",
        weights_only=False,
    )

    saved_state = checkpoint[
        "model_state_dict"
    ]

    resumed_model = make_model()

    resumed_optimizer = create_optimizer(
        model=resumed_model,
        config=TrainingConfig(),
    )

    from speech_to_intent.training.checkpoint import (
        load_checkpoint,
    )

    load_checkpoint(
        checkpoint_path=(
            tmp_path / "latest.pt"
        ),
        model=resumed_model,
        optimizer=resumed_optimizer,
    )

    resumed_state = (
        resumed_model.state_dict()
    )

    for name in saved_state:
        assert torch.equal(
            saved_state[name],
            resumed_state[name],
        )

def test_train_model_resume_preserves_best_validation_loss(
    tmp_path,
):
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=2,
        checkpoint_dir=tmp_path,
    )

    before_resume = torch.load(
        tmp_path / "latest.pt",
        weights_only=False,
    )

    previous_best = before_resume[
        "best_validation_loss"
    ]

    resumed_model = make_model()

    resumed_optimizer = create_optimizer(
        model=resumed_model,
        config=TrainingConfig(),
    )

    train_model(
        model=resumed_model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=resumed_optimizer,
        num_epochs=3,
        checkpoint_dir=tmp_path,
        resume_checkpoint=(
            tmp_path / "latest.pt"
        ),
    )

    after_resume = torch.load(
        tmp_path / "latest.pt",
        weights_only=False,
    )

    assert (
        after_resume["best_validation_loss"]
        <= previous_best
    )

@pytest.mark.parametrize(
    "requested_epochs",
    [
        1,
        2,
    ],
)
def test_train_model_resume_rejects_completed_training(
    tmp_path,
    requested_epochs,
):
    torch.manual_seed(0)

    training_batches = [
        make_training_batch(),
    ]

    validation_batches = [
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    train_model(
        model=model,
        training_dataloader=training_batches,
        validation_dataloader=validation_batches,
        optimizer=optimizer,
        num_epochs=2,
        checkpoint_dir=tmp_path,
    )

    resumed_model = make_model()

    resumed_optimizer = create_optimizer(
        model=resumed_model,
        config=TrainingConfig(),
    )

    with pytest.raises(
        ValueError,
        match="checkpoint already completed",
    ):
        train_model(
            model=resumed_model,
            training_dataloader=training_batches,
            validation_dataloader=validation_batches,
            optimizer=resumed_optimizer,
            num_epochs=requested_epochs,
            checkpoint_dir=tmp_path,
            resume_checkpoint=(
                tmp_path / "latest.pt"
            ),
        )


def test_train_epoch_returns_intent_confusion_matrix():
    torch.manual_seed(0)

    samples = [
        make_training_batch(),
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    metrics = train_epoch(
        model=model,
        dataloader=samples,
        optimizer=optimizer,
    )

    assert metrics.intent_confusion_matrix.shape == (
        NUM_INTENTS,
        NUM_INTENTS,
    )

    assert (
        metrics.intent_confusion_matrix.dtype
        == torch.int64
    )


def test_train_epoch_confusion_matrix_counts_all_samples():
    torch.manual_seed(0)

    samples = [
        make_training_batch(),
        make_training_batch(),
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    metrics = train_epoch(
        model=model,
        dataloader=samples,
        optimizer=optimizer,
    )

    expected_samples = sum(
        batch.targets.intent.shape[0]
        for batch in samples
    )

    assert (
        metrics.intent_confusion_matrix.sum().item()
        == expected_samples
    )


def test_validate_epoch_confusion_matrix_counts_all_samples():
    torch.manual_seed(0)

    samples = [
        make_training_batch(),
        make_training_batch(),
        make_training_batch(),
    ]

    model = make_model()

    metrics = validate_epoch(
        model=model,
        dataloader=samples,
    )

    expected_samples = sum(
        batch.targets.intent.shape[0]
        for batch in samples
    )

    assert (
        metrics.intent_confusion_matrix.sum().item()
        == expected_samples
    )


def test_train_epoch_confusion_matrix_matches_intent_accuracy():
    torch.manual_seed(0)

    samples = [
        make_training_batch(),
        make_training_batch(),
    ]

    model = make_model()

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(),
    )

    metrics = train_epoch(
        model=model,
        dataloader=samples,
        optimizer=optimizer,
    )

    correct = (
        metrics.intent_confusion_matrix
        .diagonal()
        .sum()
        .item()
    )

    total = (
        metrics.intent_confusion_matrix
        .sum()
        .item()
    )

    expected_accuracy = (
        correct / total
    )

    assert metrics.intent_accuracy == pytest.approx(
        expected_accuracy
    )


def test_validate_epoch_confusion_matrix_matches_intent_accuracy():
    torch.manual_seed(0)

    samples = [
        make_training_batch(),
        make_training_batch(),
    ]

    model = make_model()

    metrics = validate_epoch(
        model=model,
        dataloader=samples,
    )

    correct = (
        metrics.intent_confusion_matrix
        .diagonal()
        .sum()
        .item()
    )

    total = (
        metrics.intent_confusion_matrix
        .sum()
        .item()
    )

    expected_accuracy = (
        correct / total
    )

    assert metrics.intent_accuracy == pytest.approx(
        expected_accuracy
    )