from dataclasses import dataclass
import torch

from speech_to_intent.models.transformer.model import (
    SpeechToIntentOutput,
)
from speech_to_intent.training.targets import (
    BatchedTargets,
    INACTIVE_TARGET,
    INTENT_TO_INDEX,
)
from speech_to_intent.config.intent_names import (
    INTENT_NAMES,
)


NUM_INTENTS = len(
    INTENT_NAMES
)
PARAMETER_HEADS = (
    "channel",
    "gain_db",
    "direction",
    "amount_db",
    "filter_type",
    "cutoff_hz",
    "feature",
    "threshold_db",
    "power_mode",
    "query_target",
    "reset_scope",
)

@dataclass(frozen=True)
class PerIntentAccuracy:
    """
    Accuracy information for one intent class.
    """

    intent: str
    correct: int
    total: int
    accuracy: float | None


def _validate_intent_inputs(
    outputs: SpeechToIntentOutput,
    targets: BatchedTargets,
    require_full_class_count: bool = False,
) -> None:
    """
    Validate tensors used by intent metrics.

    Basic accuracy calculations may use a reduced
    number of classes for testing.

    Confusion matrices require the complete
    NUM_INTENTS class dimension.
    """

    if outputs.intent.ndim != 2:
        raise ValueError(
            "intent logits must have shape "
            "[batch, classes]"
        )

    if targets.intent.ndim != 1:
        raise ValueError(
            "intent targets must have shape [batch]"
        )

    if (
        outputs.intent.shape[0]
        != targets.intent.shape[0]
    ):
        raise ValueError(
            "intent logits and targets must have "
            "the same batch size"
        )

    num_classes = outputs.intent.shape[1]

    if num_classes <= 0:
        raise ValueError(
            "intent logits must contain at least "
            "one class"
        )

    if (
        require_full_class_count
        and num_classes != NUM_INTENTS
    ):
        raise ValueError(
            f"expected {NUM_INTENTS} intent classes, "
            f"got {num_classes}"
        )

    if torch.any(
        targets.intent == INACTIVE_TARGET
    ):
        raise ValueError(
            "intent targets must always be active"
        )

    if torch.any(
        targets.intent < 0
    ) or torch.any(
        targets.intent >= num_classes
    ):
        raise ValueError(
            "intent targets contain an invalid "
            "class index"
        )


def count_correct_intents(
    outputs: SpeechToIntentOutput,
    targets: BatchedTargets,
) -> tuple[int, int]:
    """
    Count correct intent predictions.

    Returns:
        correct_count
        sample_count
    """

    _validate_intent_inputs(
        outputs=outputs,
        targets=targets,
    )

    predictions = torch.argmax(
        outputs.intent,
        dim=1,
    )

    correct = (
        predictions == targets.intent
    ).sum()

    return (
        int(correct.item()),
        int(targets.intent.shape[0]),
    )


def count_parameter_predictions(outputs, targets):
    """
    Return per-parameter correct/active counts
    and complete-command correct/total counts.
    """
    batch_size = targets.intent.shape[0]

    complete_correct = (
        outputs.intent.argmax(dim=1) == targets.intent
    )

    parameter_counts = {}

    for name in PARAMETER_HEADS:
        logits = getattr(outputs, name)
        target = getattr(targets, name)

        active = target != INACTIVE_TARGET
        predicted = logits.argmax(dim=1)
        correct = (predicted == target) & active

        parameter_counts[name] = {
            "correct": int(correct.sum().item()),
            "total": int(active.sum().item()),
        }

        # Inactive parameters do not affect command correctness.
        complete_correct = complete_correct & (
            ~active | correct
        )

    return (
        parameter_counts,
        int(complete_correct.sum().item()),
        batch_size,
    )

    
def compute_intent_accuracy(
    outputs: SpeechToIntentOutput,
    targets: BatchedTargets,
) -> float:
    """
    Compute intent accuracy for one batch.
    """

    correct, total = count_correct_intents(
        outputs=outputs,
        targets=targets,
    )

    if total == 0:
        raise ValueError(
            "cannot compute intent accuracy "
            "for an empty batch"
        )

    return correct / total


def compute_intent_confusion_matrix(
    outputs: SpeechToIntentOutput,
    targets: BatchedTargets,
) -> torch.Tensor:
    """
    Compute an intent confusion matrix for one batch.

    Rows represent the true intent.

    Columns represent the predicted intent.

    Returns:
        torch.int64 tensor with shape:

            [NUM_INTENTS, NUM_INTENTS]
    """

    _validate_intent_inputs(
        outputs=outputs,
        targets=targets,
        require_full_class_count=True,
    )

    predictions = torch.argmax(
        outputs.intent,
        dim=1,
    )

    flat_indices = (
        targets.intent * NUM_INTENTS
        + predictions
    )

    counts = torch.bincount(
        flat_indices,
        minlength=(
            NUM_INTENTS * NUM_INTENTS
        ),
    )

    return counts.reshape(
        NUM_INTENTS,
        NUM_INTENTS,
    ).to(
        dtype=torch.int64
    )


def compute_per_intent_accuracy(
    confusion_matrix: torch.Tensor,
) -> tuple[PerIntentAccuracy, ...]:
    """
    Compute accuracy for each intent from a confusion matrix.

    If an intent has no samples, its accuracy is None.
    """

    expected_shape = (
        NUM_INTENTS,
        NUM_INTENTS,
    )

    if tuple(
        confusion_matrix.shape
    ) != expected_shape:
        raise ValueError(
            "confusion matrix must have shape "
            f"{expected_shape}"
        )

    results = []

    for intent_index, intent_name in enumerate(
        INTENT_NAMES
    ):
        row = confusion_matrix[
            intent_index
        ]

        total = int(
            row.sum().item()
        )

        correct = int(
            confusion_matrix[
                intent_index,
                intent_index,
            ].item()
        )

        if total == 0:
            accuracy = None
        else:
            accuracy = (
                correct / total
            )

        results.append(
            PerIntentAccuracy(
                intent=intent_name,
                correct=correct,
                total=total,
                accuracy=accuracy,
            )
        )

    return tuple(
        results
    )
    