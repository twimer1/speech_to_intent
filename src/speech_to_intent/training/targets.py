from dataclasses import dataclass

import torch

INTENT_TO_INDEX = {
    "SET_GAIN": 0,
    "ADJUST_GAIN": 1,
    "SET_FILTER": 2,
    "DISABLE_FILTER": 3,
    "ENABLE_FEATURE": 4,
    "DISABLE_FEATURE": 5,
    "SET_THRESHOLD": 6,
    "SET_POWER_MODE": 7,
    "QUERY_STATUS": 8,
    "RESET_CONFIGURATION": 9,
    "UNKNOWN": 10,
}


CHANNEL_TO_INDEX = {
    1: 0,
    2: 1,
    3: 2,
    4: 3,
}


GAIN_DB_TO_INDEX = {
    -12: 0,
    -9: 1,
    -6: 2,
    -3: 3,
    0: 4,
    3: 5,
    6: 6,
    9: 7,
    12: 8,
}


DIRECTION_TO_INDEX = {
    "INCREASE": 0,
    "DECREASE": 1,
}


AMOUNT_DB_TO_INDEX = {
    3: 0,
    6: 1,
    9: 2,
    12: 3,
}


FILTER_TYPE_TO_INDEX = {
    "HIGH_PASS": 0,
    "LOW_PASS": 1,
}


CUTOFF_HZ_TO_INDEX = {
    80: 0,
    120: 1,
    200: 2,
    400: 3,
    1000: 4,
    4000: 5,
    8000: 6,
}


FEATURE_TO_INDEX = {
    "NOISE_REDUCTION": 0,
    "AGC": 1,
    "COMPRESSOR": 2,
}


THRESHOLD_DB_TO_INDEX = {
    -30: 0,
    -24: 1,
    -18: 2,
    -12: 3,
    -6: 4,
}


POWER_MODE_TO_INDEX = {
    "LOW": 0,
    "NORMAL": 1,
    "PERFORMANCE": 2,
}


QUERY_TARGET_TO_INDEX = {
    "GAIN": 0,
    "FILTER": 1,
    "FEATURE": 2,
    "POWER_MODE": 3,
    "ALL": 4,
}


RESET_SCOPE_TO_INDEX = {
    "CHANNEL": 0,
    "AUDIO": 1,
    "ALL": 2,
}


INACTIVE_TARGET = -100


@dataclass(frozen=True)
class EncodedTargets:
    """
    Integer training targets for one semantic command.

    Active fields contain a zero-based class index.

    Inactive or absent parameter fields contain:

        INACTIVE_TARGET = -100

    This value is intentionally compatible with the
    default ignore_index used by PyTorch CrossEntropyLoss.
    """

    intent: int
    channel: int
    gain_db: int
    direction: int
    amount_db: int
    filter_type: int
    cutoff_hz: int
    feature: int
    threshold_db: int
    power_mode: int
    query_target: int
    reset_scope: int


def encode_optional_target(
    value,
    mapping,
) -> int:
    """
    Encode an optional semantic value.

    Args:
        value:
            Semantic value from the dataset record.

            None means the parameter is inactive or absent.

        mapping:
            Dictionary mapping valid semantic values to
            zero-based class indices.

    Returns:
        Zero-based class index for active values.

        INACTIVE_TARGET for None.

    Raises:
        ValueError:
            If a non-None value is not present in the
            supplied mapping.
    """

    if value is None:
        return INACTIVE_TARGET

    if value not in mapping:
        raise ValueError(
            f"Unknown target value: {value}"
        )

    return mapping[value]


def encode_targets(
    record: dict,
) -> EncodedTargets:
    """
    Convert one semantic dataset record into integer
    training targets.

    Dataset null values become INACTIVE_TARGET.

    The intent field must always be present and valid.
    """

    intent = record.get(
        "intent"
    )

    if intent not in INTENT_TO_INDEX:
        raise ValueError(
            f"Unknown intent: {intent}"
        )

    return EncodedTargets(
        intent=INTENT_TO_INDEX[
            intent
        ],
        channel=encode_optional_target(
            record.get("channel"),
            CHANNEL_TO_INDEX,
        ),
        gain_db=encode_optional_target(
            record.get("gain_db"),
            GAIN_DB_TO_INDEX,
        ),
        direction=encode_optional_target(
            record.get("direction"),
            DIRECTION_TO_INDEX,
        ),
        amount_db=encode_optional_target(
            record.get("amount_db"),
            AMOUNT_DB_TO_INDEX,
        ),
        filter_type=encode_optional_target(
            record.get("filter_type"),
            FILTER_TYPE_TO_INDEX,
        ),
        cutoff_hz=encode_optional_target(
            record.get("cutoff_hz"),
            CUTOFF_HZ_TO_INDEX,
        ),
        feature=encode_optional_target(
            record.get("feature"),
            FEATURE_TO_INDEX,
        ),
        threshold_db=encode_optional_target(
            record.get("threshold_db"),
            THRESHOLD_DB_TO_INDEX,
        ),
        power_mode=encode_optional_target(
            record.get("power_mode"),
            POWER_MODE_TO_INDEX,
        ),
        query_target=encode_optional_target(
            record.get("query_target"),
            QUERY_TARGET_TO_INDEX,
        ),
        reset_scope=encode_optional_target(
            record.get("reset_scope"),
            RESET_SCOPE_TO_INDEX,
        ),
    )


@dataclass(frozen=True)
class BatchedTargets:
    """
    Batched integer training targets.

    Each field is a torch.int64 tensor shaped:

        [batch]

    Inactive parameter targets retain:

        INACTIVE_TARGET = -100
    """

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


def batch_targets(
    targets: list[EncodedTargets],
) -> BatchedTargets:
    """
    Convert a list of EncodedTargets into batched
    torch.int64 tensors.

    Args:
        targets:
            Non-empty list of EncodedTargets.

    Returns:
        BatchedTargets with each field shaped:

            [batch]

    Raises:
        ValueError:
            If the target list is empty.
    """

    if not targets:
        raise ValueError(
            "targets must not be empty"
        )

    return BatchedTargets(
        intent=torch.tensor(
            [
                target.intent
                for target in targets
            ],
            dtype=torch.int64,
        ),
        channel=torch.tensor(
            [
                target.channel
                for target in targets
            ],
            dtype=torch.int64,
        ),
        gain_db=torch.tensor(
            [
                target.gain_db
                for target in targets
            ],
            dtype=torch.int64,
        ),
        direction=torch.tensor(
            [
                target.direction
                for target in targets
            ],
            dtype=torch.int64,
        ),
        amount_db=torch.tensor(
            [
                target.amount_db
                for target in targets
            ],
            dtype=torch.int64,
        ),
        filter_type=torch.tensor(
            [
                target.filter_type
                for target in targets
            ],
            dtype=torch.int64,
        ),
        cutoff_hz=torch.tensor(
            [
                target.cutoff_hz
                for target in targets
            ],
            dtype=torch.int64,
        ),
        feature=torch.tensor(
            [
                target.feature
                for target in targets
            ],
            dtype=torch.int64,
        ),
        threshold_db=torch.tensor(
            [
                target.threshold_db
                for target in targets
            ],
            dtype=torch.int64,
        ),
        power_mode=torch.tensor(
            [
                target.power_mode
                for target in targets
            ],
            dtype=torch.int64,
        ),
        query_target=torch.tensor(
            [
                target.query_target
                for target in targets
            ],
            dtype=torch.int64,
        ),
        reset_scope=torch.tensor(
            [
                target.reset_scope
                for target in targets
            ],
            dtype=torch.int64,
        ),
    )