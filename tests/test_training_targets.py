import pytest

from speech_to_intent.training.targets import (
    AMOUNT_DB_TO_INDEX,
    CHANNEL_TO_INDEX,
    CUTOFF_HZ_TO_INDEX,
    DIRECTION_TO_INDEX,
    FEATURE_TO_INDEX,
    FILTER_TYPE_TO_INDEX,
    GAIN_DB_TO_INDEX,
    INACTIVE_TARGET,
    INTENT_TO_INDEX,
    POWER_MODE_TO_INDEX,
    QUERY_TARGET_TO_INDEX,
    RESET_SCOPE_TO_INDEX,
    THRESHOLD_DB_TO_INDEX,
    encode_optional_target,
    encode_targets,
)


def test_encode_optional_target_maps_value():
    result = encode_optional_target(
        2,
        CHANNEL_TO_INDEX,
    )

    assert result == 1


def test_encode_optional_target_none_becomes_inactive():
    result = encode_optional_target(
        None,
        CHANNEL_TO_INDEX,
    )

    assert result == INACTIVE_TARGET


def test_encode_optional_target_rejects_unknown_value():
    with pytest.raises(
        ValueError,
        match="Unknown target value",
    ):
        encode_optional_target(
            99,
            CHANNEL_TO_INDEX,
        )


def test_encode_targets_adjust_gain():
    record = {
        "intent": "ADJUST_GAIN",
        "channel": 2,
        "gain_db": None,
        "direction": "DECREASE",
        "amount_db": 6,
        "filter_type": None,
        "cutoff_hz": None,
        "feature": None,
        "threshold_db": None,
        "power_mode": None,
        "query_target": None,
        "reset_scope": None,
    }

    targets = encode_targets(
        record
    )

    assert targets.intent == INTENT_TO_INDEX[
        "ADJUST_GAIN"
    ]

    assert targets.channel == CHANNEL_TO_INDEX[
        2
    ]

    assert targets.gain_db == INACTIVE_TARGET

    assert targets.direction == DIRECTION_TO_INDEX[
        "DECREASE"
    ]

    assert targets.amount_db == AMOUNT_DB_TO_INDEX[
        6
    ]

    assert targets.filter_type == INACTIVE_TARGET
    assert targets.cutoff_hz == INACTIVE_TARGET
    assert targets.feature == INACTIVE_TARGET
    assert targets.threshold_db == INACTIVE_TARGET
    assert targets.power_mode == INACTIVE_TARGET
    assert targets.query_target == INACTIVE_TARGET
    assert targets.reset_scope == INACTIVE_TARGET


def test_encode_targets_set_filter():
    record = {
        "intent": "SET_FILTER",
        "channel": 3,
        "gain_db": None,
        "direction": None,
        "amount_db": None,
        "filter_type": "HIGH_PASS",
        "cutoff_hz": 120,
        "feature": None,
        "threshold_db": None,
        "power_mode": None,
        "query_target": None,
        "reset_scope": None,
    }

    targets = encode_targets(
        record
    )

    assert targets.intent == INTENT_TO_INDEX[
        "SET_FILTER"
    ]

    assert targets.channel == CHANNEL_TO_INDEX[
        3
    ]

    assert targets.filter_type == FILTER_TYPE_TO_INDEX[
        "HIGH_PASS"
    ]

    assert targets.cutoff_hz == CUTOFF_HZ_TO_INDEX[
        120
    ]

    assert targets.gain_db == INACTIVE_TARGET
    assert targets.direction == INACTIVE_TARGET
    assert targets.amount_db == INACTIVE_TARGET
    assert targets.feature == INACTIVE_TARGET
    assert targets.threshold_db == INACTIVE_TARGET
    assert targets.power_mode == INACTIVE_TARGET
    assert targets.query_target == INACTIVE_TARGET
    assert targets.reset_scope == INACTIVE_TARGET


def test_encode_targets_set_threshold():
    record = {
        "intent": "SET_THRESHOLD",
        "channel": None,
        "gain_db": None,
        "direction": None,
        "amount_db": None,
        "filter_type": None,
        "cutoff_hz": None,
        "feature": "COMPRESSOR",
        "threshold_db": -18,
        "power_mode": None,
        "query_target": None,
        "reset_scope": None,
    }

    targets = encode_targets(
        record
    )

    assert targets.intent == INTENT_TO_INDEX[
        "SET_THRESHOLD"
    ]

    assert targets.feature == FEATURE_TO_INDEX[
        "COMPRESSOR"
    ]

    assert targets.threshold_db == THRESHOLD_DB_TO_INDEX[
        -18
    ]

    assert targets.channel == INACTIVE_TARGET


def test_encode_targets_power_mode():
    record = {
        "intent": "SET_POWER_MODE",
        "channel": None,
        "gain_db": None,
        "direction": None,
        "amount_db": None,
        "filter_type": None,
        "cutoff_hz": None,
        "feature": None,
        "threshold_db": None,
        "power_mode": "PERFORMANCE",
        "query_target": None,
        "reset_scope": None,
    }

    targets = encode_targets(
        record
    )

    assert targets.intent == INTENT_TO_INDEX[
        "SET_POWER_MODE"
    ]

    assert targets.power_mode == POWER_MODE_TO_INDEX[
        "PERFORMANCE"
    ]

    assert targets.channel == INACTIVE_TARGET
    assert targets.gain_db == INACTIVE_TARGET
    assert targets.direction == INACTIVE_TARGET
    assert targets.amount_db == INACTIVE_TARGET
    assert targets.filter_type == INACTIVE_TARGET
    assert targets.cutoff_hz == INACTIVE_TARGET
    assert targets.feature == INACTIVE_TARGET
    assert targets.threshold_db == INACTIVE_TARGET
    assert targets.query_target == INACTIVE_TARGET
    assert targets.reset_scope == INACTIVE_TARGET


def test_encode_targets_query_status():
    record = {
        "intent": "QUERY_STATUS",
        "channel": 4,
        "gain_db": None,
        "direction": None,
        "amount_db": None,
        "filter_type": None,
        "cutoff_hz": None,
        "feature": None,
        "threshold_db": None,
        "power_mode": None,
        "query_target": "GAIN",
        "reset_scope": None,
    }

    targets = encode_targets(
        record
    )

    assert targets.intent == INTENT_TO_INDEX[
        "QUERY_STATUS"
    ]

    assert targets.channel == CHANNEL_TO_INDEX[
        4
    ]

    assert targets.query_target == QUERY_TARGET_TO_INDEX[
        "GAIN"
    ]


def test_encode_targets_reset_configuration():
    record = {
        "intent": "RESET_CONFIGURATION",
        "channel": None,
        "gain_db": None,
        "direction": None,
        "amount_db": None,
        "filter_type": None,
        "cutoff_hz": None,
        "feature": None,
        "threshold_db": None,
        "power_mode": None,
        "query_target": None,
        "reset_scope": "AUDIO",
    }

    targets = encode_targets(
        record
    )

    assert targets.intent == INTENT_TO_INDEX[
        "RESET_CONFIGURATION"
    ]

    assert targets.reset_scope == RESET_SCOPE_TO_INDEX[
        "AUDIO"
    ]


def test_encode_targets_unknown_intent():
    record = {
        "intent": "NOT_A_REAL_INTENT",
    }

    with pytest.raises(
        ValueError,
        match="Unknown intent",
    ):
        encode_targets(
            record
        )


def test_encode_targets_rejects_unknown_parameter_value():
    record = {
        "intent": "SET_GAIN",
        "channel": 7,
        "gain_db": -6,
    }

    with pytest.raises(
        ValueError,
        match="Unknown target value",
    ):
        encode_targets(
            record
        )


def test_all_mapping_sizes_match_v1_schema():
    assert len(INTENT_TO_INDEX) == 11
    assert len(CHANNEL_TO_INDEX) == 4
    assert len(GAIN_DB_TO_INDEX) == 9
    assert len(DIRECTION_TO_INDEX) == 2
    assert len(AMOUNT_DB_TO_INDEX) == 4
    assert len(FILTER_TYPE_TO_INDEX) == 2
    assert len(CUTOFF_HZ_TO_INDEX) == 7
    assert len(FEATURE_TO_INDEX) == 3
    assert len(THRESHOLD_DB_TO_INDEX) == 5
    assert len(POWER_MODE_TO_INDEX) == 3
    assert len(QUERY_TARGET_TO_INDEX) == 5
    assert len(RESET_SCOPE_TO_INDEX) == 3