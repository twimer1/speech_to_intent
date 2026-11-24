import pytest
import torch
import torch.nn.functional as F

from speech_to_intent.models.transformer.model import (
    SpeechToIntentOutput,
)
from speech_to_intent.training.loss import (
    SpeechToIntentLossOutput,
    compute_speech_to_intent_loss,
    masked_cross_entropy,
)
from speech_to_intent.training.targets import (
    BatchedTargets,
    INACTIVE_TARGET,
)


def test_masked_cross_entropy_matches_standard_cross_entropy_when_all_active():
    logits = torch.tensor(
        [
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 2.0],
        ],
        dtype=torch.float32,
    )

    targets = torch.tensor(
        [
            0,
            2,
        ],
        dtype=torch.int64,
    )

    expected = F.cross_entropy(
        logits,
        targets,
    )

    actual = masked_cross_entropy(
        logits,
        targets,
    )

    assert torch.allclose(
        actual,
        expected,
    )


def test_masked_cross_entropy_ignores_inactive_targets():
    logits = torch.tensor(
        [
            [2.0, 1.0],
            [100.0, -100.0],
            [0.0, 3.0],
        ],
        dtype=torch.float32,
    )

    targets = torch.tensor(
        [
            0,
            INACTIVE_TARGET,
            1,
        ],
        dtype=torch.int64,
    )

    expected = F.cross_entropy(
        torch.stack(
            [
                logits[0],
                logits[2],
            ]
        ),
        torch.tensor(
            [
                0,
                1,
            ],
            dtype=torch.int64,
        ),
    )

    actual = masked_cross_entropy(
        logits,
        targets,
    )

    assert torch.allclose(
        actual,
        expected,
    )


def test_masked_cross_entropy_all_inactive_returns_zero():
    logits = torch.randn(
        3,
        4,
        requires_grad=True,
    )

    targets = torch.full(
        (3,),
        INACTIVE_TARGET,
        dtype=torch.int64,
    )

    loss = masked_cross_entropy(
        logits,
        targets,
    )

    assert loss.item() == 0.0

    loss.backward()

    assert logits.grad is not None

    assert torch.all(
        logits.grad == 0.0
    )


def test_masked_cross_entropy_gradient_only_for_active_rows():
    logits = torch.randn(
        3,
        4,
        requires_grad=True,
    )

    targets = torch.tensor(
        [
            1,
            INACTIVE_TARGET,
            2,
        ],
        dtype=torch.int64,
    )

    loss = masked_cross_entropy(
        logits,
        targets,
    )

    loss.backward()

    assert logits.grad is not None

    assert torch.any(
        logits.grad[0] != 0.0
    )

    assert torch.all(
        logits.grad[1] == 0.0
    )

    assert torch.any(
        logits.grad[2] != 0.0
    )


def test_masked_cross_entropy_rejects_non_2d_logits():
    logits = torch.zeros(
        2,
        3,
        4,
    )

    targets = torch.zeros(
        2,
        dtype=torch.int64,
    )

    with pytest.raises(
        ValueError,
        match="Expected logits shaped",
    ):
        masked_cross_entropy(
            logits,
            targets,
        )


def test_masked_cross_entropy_rejects_non_1d_targets():
    logits = torch.zeros(
        2,
        3,
    )

    targets = torch.zeros(
        2,
        1,
        dtype=torch.int64,
    )

    with pytest.raises(
        ValueError,
        match="Expected targets shaped",
    ):
        masked_cross_entropy(
            logits,
            targets,
        )


def test_masked_cross_entropy_rejects_batch_mismatch():
    logits = torch.zeros(
        3,
        4,
    )

    targets = torch.zeros(
        2,
        dtype=torch.int64,
    )

    with pytest.raises(
        ValueError,
        match="Batch dimension mismatch",
    ):
        masked_cross_entropy(
            logits,
            targets,
        )


def test_masked_cross_entropy_rejects_non_int64_targets():
    logits = torch.zeros(
        2,
        3,
    )

    targets = torch.zeros(
        2,
        dtype=torch.float32,
    )

    with pytest.raises(
        ValueError,
        match="torch.int64",
    ):
        masked_cross_entropy(
            logits,
            targets,
        )


def test_compute_speech_to_intent_loss_returns_expected_type():
    outputs = _make_zero_outputs(
        batch_size=2,
    )

    targets = _make_example_targets()

    result = compute_speech_to_intent_loss(
        outputs,
        targets,
    )

    assert isinstance(
        result,
        SpeechToIntentLossOutput,
    )


def test_compute_speech_to_intent_loss_intent_is_always_active():
    outputs = _make_zero_outputs(
        batch_size=2,
    )

    targets = _make_example_targets()

    result = compute_speech_to_intent_loss(
        outputs,
        targets,
    )

    expected = F.cross_entropy(
        outputs.intent,
        targets.intent,
    )

    assert torch.allclose(
        result.intent,
        expected,
    )


def test_compute_speech_to_intent_loss_parameter_head_uses_only_active_samples():
    outputs = _make_zero_outputs(
        batch_size=2,
    )

    targets = _make_example_targets()

    expected_channel = F.cross_entropy(
        outputs.channel[
            0:1
        ],
        targets.channel[
            0:1
        ],
    )

    result = compute_speech_to_intent_loss(
        outputs,
        targets,
    )

    assert torch.allclose(
        result.channel,
        expected_channel,
    )


def test_compute_speech_to_intent_loss_inactive_head_is_zero():
    outputs = _make_zero_outputs(
        batch_size=2,
    )

    targets = _make_example_targets()

    result = compute_speech_to_intent_loss(
        outputs,
        targets,
    )

    assert result.gain_db.item() == 0.0
    assert result.filter_type.item() == 0.0
    assert result.cutoff_hz.item() == 0.0
    assert result.threshold_db.item() == 0.0
    assert result.query_target.item() == 0.0
    assert result.reset_scope.item() == 0.0


def test_compute_speech_to_intent_loss_total_equals_component_sum():
    outputs = _make_zero_outputs(
        batch_size=2,
    )

    targets = _make_example_targets()

    result = compute_speech_to_intent_loss(
        outputs,
        targets,
    )

    expected_total = (
        2.0 * result.intent
        + result.channel
        + result.gain_db
        + result.direction
        + result.amount_db
        + result.filter_type
        + result.cutoff_hz
        + result.feature
        + result.threshold_db
        + result.power_mode
        + result.query_target
        + result.reset_scope
    )

    assert torch.allclose(
        result.total,
        expected_total,
    )


def test_compute_speech_to_intent_loss_gradient_flow():
    outputs = _make_zero_outputs(
        batch_size=2,
        requires_grad=True,
    )

    targets = _make_example_targets()

    result = compute_speech_to_intent_loss(
        outputs,
        targets,
    )

    result.total.backward()

    assert outputs.intent.grad is not None
    assert outputs.channel.grad is not None
    assert outputs.direction.grad is not None
    assert outputs.amount_db.grad is not None
    assert outputs.feature.grad is not None
    assert outputs.power_mode.grad is not None

    assert outputs.gain_db.grad is not None

    assert torch.all(
        outputs.gain_db.grad == 0.0
    )


def test_compute_speech_to_intent_loss_rejects_inactive_intent():
    outputs = _make_zero_outputs(
        batch_size=2,
    )

    targets = BatchedTargets(
        intent=torch.tensor(
            [
                1,
                INACTIVE_TARGET,
            ],
            dtype=torch.int64,
        ),
        channel=torch.tensor(
            [
                0,
                INACTIVE_TARGET,
            ],
            dtype=torch.int64,
        ),
        gain_db=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
        direction=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
        amount_db=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
        filter_type=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
        cutoff_hz=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
        feature=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
        threshold_db=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
        power_mode=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
        query_target=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
        reset_scope=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
    )

    with pytest.raises(
        ValueError,
        match="Intent targets must always be active",
    ):
        compute_speech_to_intent_loss(
            outputs,
            targets,
        )


def _make_zero_outputs(
    batch_size: int,
    requires_grad: bool = False,
) -> SpeechToIntentOutput:
    return SpeechToIntentOutput(
        intent=torch.zeros(
            batch_size,
            11,
            requires_grad=requires_grad,
        ),
        channel=torch.zeros(
            batch_size,
            4,
            requires_grad=requires_grad,
        ),
        gain_db=torch.zeros(
            batch_size,
            9,
            requires_grad=requires_grad,
        ),
        direction=torch.zeros(
            batch_size,
            2,
            requires_grad=requires_grad,
        ),
        amount_db=torch.zeros(
            batch_size,
            4,
            requires_grad=requires_grad,
        ),
        filter_type=torch.zeros(
            batch_size,
            2,
            requires_grad=requires_grad,
        ),
        cutoff_hz=torch.zeros(
            batch_size,
            7,
            requires_grad=requires_grad,
        ),
        feature=torch.zeros(
            batch_size,
            3,
            requires_grad=requires_grad,
        ),
        threshold_db=torch.zeros(
            batch_size,
            5,
            requires_grad=requires_grad,
        ),
        power_mode=torch.zeros(
            batch_size,
            3,
            requires_grad=requires_grad,
        ),
        query_target=torch.zeros(
            batch_size,
            5,
            requires_grad=requires_grad,
        ),
        reset_scope=torch.zeros(
            batch_size,
            3,
            requires_grad=requires_grad,
        ),
    )


def _make_example_targets() -> BatchedTargets:
    """
    Two-sample batch:

    sample 0:
        ADJUST_GAIN
        channel active
        direction active
        amount_db active

    sample 1:
        SET_POWER_MODE
        power_mode active

    feature is also made active in sample 1 so that the
    test batch exercises another parameter head.
    """

    return BatchedTargets(
        intent=torch.tensor(
            [
                1,
                7,
            ],
            dtype=torch.int64,
        ),
        channel=torch.tensor(
            [
                1,
                INACTIVE_TARGET,
            ],
            dtype=torch.int64,
        ),
        gain_db=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
        direction=torch.tensor(
            [
                1,
                INACTIVE_TARGET,
            ],
            dtype=torch.int64,
        ),
        amount_db=torch.tensor(
            [
                1,
                INACTIVE_TARGET,
            ],
            dtype=torch.int64,
        ),
        filter_type=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
        cutoff_hz=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
        feature=torch.tensor(
            [
                INACTIVE_TARGET,
                0,
            ],
            dtype=torch.int64,
        ),
        threshold_db=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
        power_mode=torch.tensor(
            [
                INACTIVE_TARGET,
                2,
            ],
            dtype=torch.int64,
        ),
        query_target=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
        reset_scope=torch.full(
            (2,),
            INACTIVE_TARGET,
            dtype=torch.int64,
        ),
    )