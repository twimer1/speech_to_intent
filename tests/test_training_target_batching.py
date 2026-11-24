import pytest
import torch

from speech_to_intent.training.targets import (
    INACTIVE_TARGET,
    BatchedTargets,
    EncodedTargets,
    batch_targets,
)


def test_batch_targets_returns_expected_type():
    targets = [
        EncodedTargets(
            intent=1,
            channel=0,
            gain_db=INACTIVE_TARGET,
            direction=1,
            amount_db=1,
            filter_type=INACTIVE_TARGET,
            cutoff_hz=INACTIVE_TARGET,
            feature=INACTIVE_TARGET,
            threshold_db=INACTIVE_TARGET,
            power_mode=INACTIVE_TARGET,
            query_target=INACTIVE_TARGET,
            reset_scope=INACTIVE_TARGET,
        )
    ]

    batch = batch_targets(
        targets
    )

    assert isinstance(
        batch,
        BatchedTargets,
    )


def test_batch_targets_shapes():
    targets = [
        EncodedTargets(
            intent=0,
            channel=0,
            gain_db=1,
            direction=INACTIVE_TARGET,
            amount_db=INACTIVE_TARGET,
            filter_type=INACTIVE_TARGET,
            cutoff_hz=INACTIVE_TARGET,
            feature=INACTIVE_TARGET,
            threshold_db=INACTIVE_TARGET,
            power_mode=INACTIVE_TARGET,
            query_target=INACTIVE_TARGET,
            reset_scope=INACTIVE_TARGET,
        ),
        EncodedTargets(
            intent=7,
            channel=INACTIVE_TARGET,
            gain_db=INACTIVE_TARGET,
            direction=INACTIVE_TARGET,
            amount_db=INACTIVE_TARGET,
            filter_type=INACTIVE_TARGET,
            cutoff_hz=INACTIVE_TARGET,
            feature=INACTIVE_TARGET,
            threshold_db=INACTIVE_TARGET,
            power_mode=2,
            query_target=INACTIVE_TARGET,
            reset_scope=INACTIVE_TARGET,
        ),
    ]

    batch = batch_targets(
        targets
    )

    assert batch.intent.shape == (2,)
    assert batch.channel.shape == (2,)
    assert batch.gain_db.shape == (2,)
    assert batch.direction.shape == (2,)
    assert batch.amount_db.shape == (2,)
    assert batch.filter_type.shape == (2,)
    assert batch.cutoff_hz.shape == (2,)
    assert batch.feature.shape == (2,)
    assert batch.threshold_db.shape == (2,)
    assert batch.power_mode.shape == (2,)
    assert batch.query_target.shape == (2,)
    assert batch.reset_scope.shape == (2,)


def test_batch_targets_uses_int64():
    targets = [
        EncodedTargets(
            intent=0,
            channel=0,
            gain_db=1,
            direction=INACTIVE_TARGET,
            amount_db=INACTIVE_TARGET,
            filter_type=INACTIVE_TARGET,
            cutoff_hz=INACTIVE_TARGET,
            feature=INACTIVE_TARGET,
            threshold_db=INACTIVE_TARGET,
            power_mode=INACTIVE_TARGET,
            query_target=INACTIVE_TARGET,
            reset_scope=INACTIVE_TARGET,
        )
    ]

    batch = batch_targets(
        targets
    )

    for tensor in (
        batch.intent,
        batch.channel,
        batch.gain_db,
        batch.direction,
        batch.amount_db,
        batch.filter_type,
        batch.cutoff_hz,
        batch.feature,
        batch.threshold_db,
        batch.power_mode,
        batch.query_target,
        batch.reset_scope,
    ):
        assert tensor.dtype == torch.int64


def test_batch_targets_preserves_values():
    targets = [
        EncodedTargets(
            intent=1,
            channel=1,
            gain_db=INACTIVE_TARGET,
            direction=1,
            amount_db=1,
            filter_type=INACTIVE_TARGET,
            cutoff_hz=INACTIVE_TARGET,
            feature=INACTIVE_TARGET,
            threshold_db=INACTIVE_TARGET,
            power_mode=INACTIVE_TARGET,
            query_target=INACTIVE_TARGET,
            reset_scope=INACTIVE_TARGET,
        ),
        EncodedTargets(
            intent=7,
            channel=INACTIVE_TARGET,
            gain_db=INACTIVE_TARGET,
            direction=INACTIVE_TARGET,
            amount_db=INACTIVE_TARGET,
            filter_type=INACTIVE_TARGET,
            cutoff_hz=INACTIVE_TARGET,
            feature=INACTIVE_TARGET,
            threshold_db=INACTIVE_TARGET,
            power_mode=0,
            query_target=INACTIVE_TARGET,
            reset_scope=INACTIVE_TARGET,
        ),
        EncodedTargets(
            intent=8,
            channel=3,
            gain_db=INACTIVE_TARGET,
            direction=INACTIVE_TARGET,
            amount_db=INACTIVE_TARGET,
            filter_type=INACTIVE_TARGET,
            cutoff_hz=INACTIVE_TARGET,
            feature=INACTIVE_TARGET,
            threshold_db=INACTIVE_TARGET,
            power_mode=INACTIVE_TARGET,
            query_target=0,
            reset_scope=INACTIVE_TARGET,
        ),
    ]

    batch = batch_targets(
        targets
    )

    assert torch.equal(
        batch.intent,
        torch.tensor(
            [1, 7, 8],
            dtype=torch.int64,
        ),
    )

    assert torch.equal(
        batch.channel,
        torch.tensor(
            [
                1,
                INACTIVE_TARGET,
                3,
            ],
            dtype=torch.int64,
        ),
    )

    assert torch.equal(
        batch.power_mode,
        torch.tensor(
            [
                INACTIVE_TARGET,
                0,
                INACTIVE_TARGET,
            ],
            dtype=torch.int64,
        ),
    )

    assert torch.equal(
        batch.query_target,
        torch.tensor(
            [
                INACTIVE_TARGET,
                INACTIVE_TARGET,
                0,
            ],
            dtype=torch.int64,
        ),
    )


def test_batch_targets_preserves_inactive_values():
    targets = [
        EncodedTargets(
            intent=10,
            channel=INACTIVE_TARGET,
            gain_db=INACTIVE_TARGET,
            direction=INACTIVE_TARGET,
            amount_db=INACTIVE_TARGET,
            filter_type=INACTIVE_TARGET,
            cutoff_hz=INACTIVE_TARGET,
            feature=INACTIVE_TARGET,
            threshold_db=INACTIVE_TARGET,
            power_mode=INACTIVE_TARGET,
            query_target=INACTIVE_TARGET,
            reset_scope=INACTIVE_TARGET,
        )
    ]

    batch = batch_targets(
        targets
    )

    assert batch.intent.item() == 10

    assert batch.channel.item() == INACTIVE_TARGET
    assert batch.gain_db.item() == INACTIVE_TARGET
    assert batch.direction.item() == INACTIVE_TARGET
    assert batch.amount_db.item() == INACTIVE_TARGET
    assert batch.filter_type.item() == INACTIVE_TARGET
    assert batch.cutoff_hz.item() == INACTIVE_TARGET
    assert batch.feature.item() == INACTIVE_TARGET
    assert batch.threshold_db.item() == INACTIVE_TARGET
    assert batch.power_mode.item() == INACTIVE_TARGET
    assert batch.query_target.item() == INACTIVE_TARGET
    assert batch.reset_scope.item() == INACTIVE_TARGET


def test_batch_targets_rejects_empty_list():
    with pytest.raises(
        ValueError,
        match="targets must not be empty",
    ):
        batch_targets(
            []
        )