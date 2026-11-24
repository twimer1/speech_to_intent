import pytest
import torch

from speech_to_intent.models.transformer.model import (
    SpeechToIntentOutput,
)
from speech_to_intent.training.metrics import (
    INTENT_NAMES,
    compute_intent_accuracy,
    compute_intent_confusion_matrix,
    compute_per_intent_accuracy,
    count_correct_intents,
)
from speech_to_intent.training.targets import (
    BatchedTargets,
    INACTIVE_TARGET,
)


def make_outputs(
    intent_logits: torch.Tensor,
) -> SpeechToIntentOutput:
    batch_size = intent_logits.shape[0]

    return SpeechToIntentOutput(
        intent=intent_logits,
        channel=torch.zeros(batch_size, 4),
        gain_db=torch.zeros(batch_size, 9),
        direction=torch.zeros(batch_size, 2),
        amount_db=torch.zeros(batch_size, 4),
        filter_type=torch.zeros(batch_size, 2),
        cutoff_hz=torch.zeros(batch_size, 7),
        feature=torch.zeros(batch_size, 3),
        threshold_db=torch.zeros(batch_size, 5),
        power_mode=torch.zeros(batch_size, 3),
        query_target=torch.zeros(batch_size, 5),
        reset_scope=torch.zeros(batch_size, 3),
    )


def make_targets(
    intent_targets: torch.Tensor,
) -> BatchedTargets:
    batch_size = intent_targets.shape[0]

    inactive = torch.full(
        (batch_size,),
        INACTIVE_TARGET,
        dtype=torch.int64,
    )

    return BatchedTargets(
        intent=intent_targets,
        channel=inactive.clone(),
        gain_db=inactive.clone(),
        direction=inactive.clone(),
        amount_db=inactive.clone(),
        filter_type=inactive.clone(),
        cutoff_hz=inactive.clone(),
        feature=inactive.clone(),
        threshold_db=inactive.clone(),
        power_mode=inactive.clone(),
        query_target=inactive.clone(),
        reset_scope=inactive.clone(),
    )


def test_count_correct_intents_counts_correct_predictions():
    intent_logits = torch.tensor(
        [
            [5.0, 1.0, 0.0],
            [0.0, 4.0, 1.0],
            [0.0, 1.0, 3.0],
            [0.0, 5.0, 1.0],
        ],
        dtype=torch.float32,
    )

    intent_targets = torch.tensor(
        [0, 2, 2, 1],
        dtype=torch.int64,
    )

    outputs = make_outputs(
        intent_logits
    )

    targets = make_targets(
        intent_targets
    )

    correct, total = count_correct_intents(
        outputs=outputs,
        targets=targets,
    )

    assert correct == 3
    assert total == 4


def test_compute_intent_accuracy_returns_fraction():
    intent_logits = torch.tensor(
        [
            [5.0, 1.0, 0.0],
            [0.0, 4.0, 1.0],
            [0.0, 1.0, 3.0],
            [0.0, 5.0, 1.0],
        ],
        dtype=torch.float32,
    )

    intent_targets = torch.tensor(
        [0, 2, 2, 1],
        dtype=torch.int64,
    )

    outputs = make_outputs(
        intent_logits
    )

    targets = make_targets(
        intent_targets
    )

    accuracy = compute_intent_accuracy(
        outputs=outputs,
        targets=targets,
    )

    assert accuracy == pytest.approx(
        0.75
    )


def test_compute_intent_accuracy_all_correct():
    intent_logits = torch.tensor(
        [
            [5.0, 1.0, 0.0],
            [0.0, 5.0, 1.0],
            [0.0, 1.0, 5.0],
        ],
        dtype=torch.float32,
    )

    intent_targets = torch.tensor(
        [0, 1, 2],
        dtype=torch.int64,
    )

    accuracy = compute_intent_accuracy(
        outputs=make_outputs(
            intent_logits
        ),
        targets=make_targets(
            intent_targets
        ),
    )

    assert accuracy == pytest.approx(
        1.0
    )


def test_compute_intent_accuracy_none_correct():
    intent_logits = torch.tensor(
        [
            [5.0, 1.0, 0.0],
            [0.0, 5.0, 1.0],
            [0.0, 1.0, 5.0],
        ],
        dtype=torch.float32,
    )

    intent_targets = torch.tensor(
        [1, 2, 0],
        dtype=torch.int64,
    )

    accuracy = compute_intent_accuracy(
        outputs=make_outputs(
            intent_logits
        ),
        targets=make_targets(
            intent_targets
        ),
    )

    assert accuracy == pytest.approx(
        0.0
    )


def test_intent_accuracy_uses_argmax_of_logits():
    intent_logits = torch.tensor(
        [
            [-3.0, -1.0, -2.0],
            [100.0, 99.0, 98.0],
        ],
        dtype=torch.float32,
    )

    intent_targets = torch.tensor(
        [1, 0],
        dtype=torch.int64,
    )

    accuracy = compute_intent_accuracy(
        outputs=make_outputs(
            intent_logits
        ),
        targets=make_targets(
            intent_targets
        ),
    )

    assert accuracy == pytest.approx(
        1.0
    )


def test_count_correct_intents_rejects_inactive_intent_target():
    intent_logits = torch.tensor(
        [
            [5.0, 1.0, 0.0],
            [0.0, 5.0, 1.0],
        ],
        dtype=torch.float32,
    )

    intent_targets = torch.tensor(
        [0, INACTIVE_TARGET],
        dtype=torch.int64,
    )

    with pytest.raises(
        ValueError,
        match="intent targets must always be active",
    ):
        count_correct_intents(
            outputs=make_outputs(
                intent_logits
            ),
            targets=make_targets(
                intent_targets
            ),
        )


def test_count_correct_intents_rejects_wrong_logit_shape():
    outputs = make_outputs(
        torch.zeros(
            2,
            3,
        )
    )

    outputs = SpeechToIntentOutput(
        intent=torch.zeros(2, 3, 1),
        channel=outputs.channel,
        gain_db=outputs.gain_db,
        direction=outputs.direction,
        amount_db=outputs.amount_db,
        filter_type=outputs.filter_type,
        cutoff_hz=outputs.cutoff_hz,
        feature=outputs.feature,
        threshold_db=outputs.threshold_db,
        power_mode=outputs.power_mode,
        query_target=outputs.query_target,
        reset_scope=outputs.reset_scope,
    )

    targets = make_targets(
        torch.tensor(
            [0, 1],
            dtype=torch.int64,
        )
    )

    with pytest.raises(
        ValueError,
        match="intent logits must have shape",
    ):
        count_correct_intents(
            outputs=outputs,
            targets=targets,
        )


def test_count_correct_intents_rejects_wrong_target_shape():
    outputs = make_outputs(
        torch.zeros(
            2,
            3,
        )
    )

    targets = make_targets(
        torch.tensor(
            [0, 1],
            dtype=torch.int64,
        )
    )

    targets = BatchedTargets(
        intent=torch.tensor(
            [[0], [1]],
            dtype=torch.int64,
        ),
        channel=targets.channel,
        gain_db=targets.gain_db,
        direction=targets.direction,
        amount_db=targets.amount_db,
        filter_type=targets.filter_type,
        cutoff_hz=targets.cutoff_hz,
        feature=targets.feature,
        threshold_db=targets.threshold_db,
        power_mode=targets.power_mode,
        query_target=targets.query_target,
        reset_scope=targets.reset_scope,
    )

    with pytest.raises(
        ValueError,
        match="intent targets must have shape",
    ):
        count_correct_intents(
            outputs=outputs,
            targets=targets,
        )


def test_count_correct_intents_rejects_batch_size_mismatch():
    outputs = make_outputs(
        torch.zeros(
            3,
            3,
        )
    )

    targets = make_targets(
        torch.tensor(
            [0, 1],
            dtype=torch.int64,
        )
    )

    with pytest.raises(
        ValueError,
        match="same batch size",
    ):
        count_correct_intents(
            outputs=outputs,
            targets=targets,
        )

def test_compute_intent_confusion_matrix_counts_predictions():
    intent_logits = torch.zeros(
        5,
        11,
        dtype=torch.float32,
    )

    # Predictions:
    # sample 0 -> class 0
    # sample 1 -> class 1
    # sample 2 -> class 1
    # sample 3 -> class 2
    # sample 4 -> class 0
    intent_logits[0, 0] = 5.0
    intent_logits[1, 1] = 5.0
    intent_logits[2, 1] = 5.0
    intent_logits[3, 2] = 5.0
    intent_logits[4, 0] = 5.0

    # True classes:
    # 0 -> 0 correct
    # 1 -> 1 correct
    # 1 -> 1 correct
    # 2 -> 2 correct
    # 2 -> 0 incorrect
    intent_targets = torch.tensor(
        [0, 1, 1, 2, 2],
        dtype=torch.int64,
    )

    matrix = compute_intent_confusion_matrix(
        outputs=make_outputs(
            intent_logits
        ),
        targets=make_targets(
            intent_targets
        ),
    )

    assert matrix.shape == (11, 11)
    assert matrix.dtype == torch.int64

    assert matrix[0, 0].item() == 1

    assert matrix[1, 1].item() == 2

    assert matrix[2, 2].item() == 1
    assert matrix[2, 0].item() == 1

    assert matrix.sum().item() == 5


def test_confusion_matrix_rows_are_true_intents_and_columns_are_predictions():
    intent_logits = torch.zeros(
        1,
        11,
        dtype=torch.float32,
    )

    # Predict class 4.
    intent_logits[0, 4] = 10.0

    # True class is 2.
    intent_targets = torch.tensor(
        [2],
        dtype=torch.int64,
    )

    matrix = compute_intent_confusion_matrix(
        outputs=make_outputs(
            intent_logits
        ),
        targets=make_targets(
            intent_targets
        ),
    )

    assert matrix[2, 4].item() == 1

    assert matrix.sum().item() == 1


def test_compute_per_intent_accuracy():
    matrix = torch.zeros(
        11,
        11,
        dtype=torch.int64,
    )

    # Intent 0:
    # 8 correct out of 10.
    matrix[0, 0] = 8
    matrix[0, 1] = 2

    # Intent 1:
    # 3 correct out of 4.
    matrix[1, 1] = 3
    matrix[1, 0] = 1

    results = compute_per_intent_accuracy(
        matrix
    )

    assert len(results) == 11

    assert results[0].intent == INTENT_NAMES[0]
    assert results[0].correct == 8
    assert results[0].total == 10
    assert results[0].accuracy == pytest.approx(
        0.8
    )

    assert results[1].intent == INTENT_NAMES[1]
    assert results[1].correct == 3
    assert results[1].total == 4
    assert results[1].accuracy == pytest.approx(
        0.75
    )


def test_per_intent_accuracy_is_none_when_intent_has_no_samples():
    matrix = torch.zeros(
        11,
        11,
        dtype=torch.int64,
    )

    results = compute_per_intent_accuracy(
        matrix
    )

    for result in results:
        assert result.correct == 0
        assert result.total == 0
        assert result.accuracy is None


def test_compute_per_intent_accuracy_rejects_wrong_matrix_shape():
    matrix = torch.zeros(
        10,
        10,
        dtype=torch.int64,
    )

    with pytest.raises(
        ValueError,
        match="confusion matrix must have shape",
    ):
        compute_per_intent_accuracy(
            matrix
        )


def test_compute_intent_confusion_matrix_rejects_wrong_class_count():
    intent_logits = torch.zeros(
        2,
        10,
        dtype=torch.float32,
    )

    intent_targets = torch.tensor(
        [0, 1],
        dtype=torch.int64,
    )

    with pytest.raises(
        ValueError,
        match="expected 11 intent classes",
    ):
        compute_intent_confusion_matrix(
            outputs=make_outputs(
                intent_logits
            ),
            targets=make_targets(
                intent_targets
            ),
        )