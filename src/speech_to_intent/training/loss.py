from dataclasses import dataclass

import torch
import torch.nn.functional as F

from speech_to_intent.models.transformer.model import (
    SpeechToIntentOutput,
)
from speech_to_intent.training.targets import (
    BatchedTargets,
    INACTIVE_TARGET,
)


@dataclass(frozen=True)
class SpeechToIntentLossOutput:
    """
    Loss values for the speech-to-intent model.

    total:
        Combined loss used for backpropagation.

    intent:
        Intent classification loss.

    Parameter losses:
        Cross-entropy loss computed only over samples for
        which the corresponding target is active.

        If no sample in the batch has an active target for
        a parameter head, that component loss is zero.
    """

    total: torch.Tensor

    intent: torch.Tensor

    channel: torch.Tensor
    gain_db: torch.Tensor
    direction: torch.Tensor
    amount_db: torch.Tensor
    filter_type: torch.Tensor
    cutoff_hz: torch.Tensor
    feature: torch.Tensor
    threshold_db: torch.Tensor
    power_mode: torch.Tensor
    query_target: torch.Tensor
    reset_scope: torch.Tensor


def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """
    Compute cross-entropy only for active targets.

    Args:
        logits:
            Tensor shaped:

                [batch, num_classes]

        targets:
            torch.int64 tensor shaped:

                [batch]

            Active targets contain zero-based class indices.

            Inactive targets contain:

                INACTIVE_TARGET = -100

    Returns:
        Mean cross-entropy over active samples.

        If the batch contains no active samples for this
        head, returns a differentiable zero scalar.
    """

    if logits.ndim != 2:
        raise ValueError(
            f"Expected logits shaped "
            f"[batch, num_classes], "
            f"got {tuple(logits.shape)}"
        )

    if targets.ndim != 1:
        raise ValueError(
            f"Expected targets shaped "
            f"[batch], "
            f"got {tuple(targets.shape)}"
        )

    if logits.shape[0] != targets.shape[0]:
        raise ValueError(
            "Batch dimension mismatch between "
            "logits and targets"
        )

    if targets.dtype != torch.int64:
        raise ValueError(
            "targets must have dtype torch.int64"
        )

    active_mask = (
        targets != INACTIVE_TARGET
    )

    if not torch.any(active_mask):
        # Keep the result connected to the computation
        # graph while contributing exactly zero loss.
        return logits.sum() * 0.0

    active_logits = logits[
        active_mask
    ]

    active_targets = targets[
        active_mask
    ]

    return F.cross_entropy(
        active_logits,
        active_targets,
    )


def compute_speech_to_intent_loss(
    outputs: SpeechToIntentOutput,
    targets: BatchedTargets,
    objective: str = "multitask",
) -> SpeechToIntentLossOutput:
    """
    Compute the V1 multi-head training loss.

    Intent classification is always active.

    Parameter losses are computed only for samples whose
    target value is not INACTIVE_TARGET.

    The initial V1 loss combines all active head losses
    with equal weight:

        total =
            intent_loss
            + channel_loss
            + gain_db_loss
            + direction_loss
            + amount_db_loss
            + filter_type_loss
            + cutoff_hz_loss
            + feature_loss
            + threshold_db_loss
            + power_mode_loss
            + query_target_loss
            + reset_scope_loss

    More sophisticated loss weighting may be introduced
    later based on training results.
    """

    if torch.any(
        targets.intent == INACTIVE_TARGET
    ):
        raise ValueError(
            "Intent targets must always be active"
        )

    intent_loss = F.cross_entropy(
        outputs.intent,
        targets.intent,
    )

    channel_loss = masked_cross_entropy(
        outputs.channel,
        targets.channel,
    )

    gain_db_loss = masked_cross_entropy(
        outputs.gain_db,
        targets.gain_db,
    )

    direction_loss = masked_cross_entropy(
        outputs.direction,
        targets.direction,
    )

    amount_db_loss = masked_cross_entropy(
        outputs.amount_db,
        targets.amount_db,
    )

    filter_type_loss = masked_cross_entropy(
        outputs.filter_type,
        targets.filter_type,
    )

    cutoff_hz_loss = masked_cross_entropy(
        outputs.cutoff_hz,
        targets.cutoff_hz,
    )

    feature_loss = masked_cross_entropy(
        outputs.feature,
        targets.feature,
    )

    threshold_db_loss = masked_cross_entropy(
        outputs.threshold_db,
        targets.threshold_db,
    )

    power_mode_loss = masked_cross_entropy(
        outputs.power_mode,
        targets.power_mode,
    )

    query_target_loss = masked_cross_entropy(
        outputs.query_target,
        targets.query_target,
    )

    reset_scope_loss = masked_cross_entropy(
        outputs.reset_scope,
        targets.reset_scope,
    )


    if objective == "multitask":
        total_loss = (
            2.0 * intent_loss
            + channel_loss
            + gain_db_loss
            + direction_loss
            + amount_db_loss
            + filter_type_loss
            + cutoff_hz_loss
            + feature_loss
            + threshold_db_loss
            + power_mode_loss
            + query_target_loss
            + reset_scope_loss
        )

    elif objective == "intent_only":
        total_loss = intent_loss

    else:
        raise ValueError(f"Unknown training objective: {objective}")

    return SpeechToIntentLossOutput(
        total=total_loss,
        intent=intent_loss,
        channel=channel_loss,
        gain_db=gain_db_loss,
        direction=direction_loss,
        amount_db=amount_db_loss,
        filter_type=filter_type_loss,
        cutoff_hz=cutoff_hz_loss,
        feature=feature_loss,
        threshold_db=threshold_db_loss,
        power_mode=power_mode_loss,
        query_target=query_target_loss,
        reset_scope=reset_scope_loss,
    )