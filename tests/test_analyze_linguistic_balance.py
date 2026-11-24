import pytest

from speech_to_intent.data.linguistic_analysis import (
    action_position,
    analyze_records,
    build_contrast_statistics,
    build_related_operation_statistics,
    build_skeleton,
    build_validation_coverage_statistics,
    find_action,
)


def test_action_not_found_is_not_counted_as_unseen_action() -> None:
    train_rows = analyze_records(
        [
            {
                "text": "Set performance mode.",
                "intent": "SET_POWER_MODE",
            }
        ],
        "train",
    )

    validation_rows = analyze_records(
        [
            {
                "text": (
                    "The device should operate "
                    "in performance mode."
                ),
                "intent": "SET_POWER_MODE",
            }
        ],
        "validation",
    )

    stats = build_validation_coverage_statistics(
        train_rows,
        validation_rows,
    )[0]

    assert stats.action_not_found_count == 1

    assert (
        stats.recognized_but_unseen_action_count
        == 0
    )


def test_related_set_operations_detect_shared_actions() -> None:
    rows = analyze_records(
        [
            {
                "text": "Set channel 1 gain to 3 dB.",
                "intent": "SET_GAIN",
            },
            {
                "text": (
                    "Set channel 1 filter to high-pass."
                ),
                "intent": "SET_FILTER",
            },
        ],
        "train",
    )

    stats = build_related_operation_statistics(
        rows
    )

    by_intent = {
        item.intent: item
        for item in stats
    }

    assert (
        by_intent[
            "SET_GAIN"
        ].shared_action_example_fraction
        == pytest.approx(1.0)
    )

    assert (
        by_intent[
            "SET_FILTER"
        ].shared_action_example_fraction
        == pytest.approx(1.0)
    )


def test_find_action_detects_enable_phrase() -> None:
    action = find_action(
        "Please turn on noise suppression for channel 2.",
        "ENABLE_FEATURE",
    )

    assert action is not None
    assert action["text"] == "turn on"


def test_find_action_detects_multiword_action() -> None:
    action = find_action(
        "Turn off noise suppression.",
        "DISABLE_FEATURE",
    )

    assert action is not None
    assert action["text"] == "turn off"


def test_action_position_detects_early_action() -> None:
    text = "Enable compression on channel 2."

    action = find_action(
        text,
        "ENABLE_FEATURE",
    )

    assert action_position(
        text,
        action,
    ) == "early"


def test_action_position_detects_late_action() -> None:
    text = (
        "For compression on input 2, please enable it."
    )

    action = find_action(
        text,
        "ENABLE_FEATURE",
    )

    assert action is not None

    assert action_position(
        text,
        action,
    ) == "late"


def test_build_skeleton_normalizes_channel() -> None:
    skeleton = build_skeleton(
        "Enable compression on channel two.",
        "ENABLE_FEATURE",
    )

    assert skeleton == (
        "<ACTION> <FEATURE> on channel <CHANNEL>."
    )


def test_build_skeleton_normalizes_numeric_gain() -> None:
    skeleton = build_skeleton(
        "Set channel 2 gain to -6 dB.",
        "SET_GAIN",
    )

    assert "<CHANNEL>" in skeleton
    assert "<VALUE>" in skeleton
    assert "<DB_UNIT>" in skeleton
    assert "<ACTION>" in skeleton


def test_semantic_skeleton_normalizes_gain_relation() -> None:
    set_skeleton = build_skeleton(
        "Set channel 2 gain to -6 dB.",
        "SET_GAIN",
        semantic=True,
    )

    adjust_skeleton = build_skeleton(
        "Increase channel 2 gain by 6 dB.",
        "ADJUST_GAIN",
        semantic=True,
    )

    assert "<RELATION>" in set_skeleton
    assert "<RELATION>" in adjust_skeleton


def test_feature_contrast_skeletons_match() -> None:
    enable = build_skeleton(
        "Enable compression on channel 2.",
        "ENABLE_FEATURE",
        semantic=True,
    )

    disable = build_skeleton(
        "Disable compression on channel 3.",
        "DISABLE_FEATURE",
        semantic=True,
    )

    assert enable == disable


def test_analyze_records_preserves_intent() -> None:
    records = [
        {
            "text": (
                "Enable compression on channel 2."
            ),
            "intent": "ENABLE_FEATURE",
            "template_family": (
                "enable_feature_direct_01"
            ),
        }
    ]

    rows = analyze_records(
        records,
        "train",
    )

    assert len(rows) == 1
    assert rows[0]["intent"] == "ENABLE_FEATURE"
    assert rows[0]["split"] == "train"


def test_validation_coverage_detects_unseen_action() -> None:
    train_rows = analyze_records(
        [
            {
                "text": (
                    "Enable compression on channel 1."
                ),
                "intent": "ENABLE_FEATURE",
            }
        ],
        "train",
    )

    validation_rows = analyze_records(
        [
            {
                "text": (
                    "Activate compression on channel 1."
                ),
                "intent": "ENABLE_FEATURE",
            }
        ],
        "validation",
    )

    stats = build_validation_coverage_statistics(
        train_rows,
        validation_rows,
    )

    assert len(stats) == 1

    assert stats[0].action_not_found_count == 0

    assert (
        stats[0].recognized_action_example_count
        == 1
    )

    assert (
        stats[0].recognized_but_unseen_action_count
        == 1
    )

    assert (
        stats[0].recognized_but_unseen_action_fraction
        == pytest.approx(1.0)
    )
    

def test_validation_coverage_detects_unseen_template() -> None:
    train_rows = analyze_records(
        [
            {
                "text": (
                    "Enable compression on channel 1."
                ),
                "intent": "ENABLE_FEATURE",
            }
        ],
        "train",
    )

    validation_rows = analyze_records(
        [
            {
                "text": (
                    "Could you enable compression "
                    "for channel 1?"
                ),
                "intent": "ENABLE_FEATURE",
            }
        ],
        "validation",
    )

    stats = build_validation_coverage_statistics(
        train_rows,
        validation_rows,
    )

    assert stats[0].unseen_template_example_count == 1


def test_contrast_statistics_detect_shared_templates() -> None:
    train_rows = analyze_records(
        [
            {
                "text": (
                    "Enable compression on channel 1."
                ),
                "intent": "ENABLE_FEATURE",
            },
            {
                "text": (
                    "Disable compression on channel 2."
                ),
                "intent": "DISABLE_FEATURE",
            },
        ],
        "train",
    )

    stats = build_contrast_statistics(
        train_rows
    )

    feature_stats = {
        item.intent: item
        for item in stats
        if item.group_name
        == "feature_enable_disable"
    }

    assert (
        feature_stats[
            "ENABLE_FEATURE"
        ].shared_template_fraction
        == pytest.approx(1.0)
    )

    assert (
        feature_stats[
            "DISABLE_FEATURE"
        ].shared_template_fraction
        == pytest.approx(1.0)
    )


def test_unknown_has_no_action() -> None:
    action = find_action(
        "What is the weather tomorrow?",
        "UNKNOWN",
    )

    assert action is None


def test_direct_enable_command_is_supported() -> None:
    action = find_action(
        "Enable compression on channel 2.",
        "ENABLE_FEATURE",
    )

    assert action is not None
    assert action["text"] == "enable"


def test_indirect_enable_statement_is_outside_supported_language() -> None:
    action = find_action(
        "Channel 2 should have compression running.",
        "ENABLE_FEATURE",
    )

    assert action is None


def test_direct_power_mode_command_is_supported() -> None:
    action = find_action(
        "Set performance mode.",
        "SET_POWER_MODE",
    )

    assert action is not None
    assert action["text"] == "set"


def test_indirect_power_mode_statement_is_outside_supported_language() -> None:
    action = find_action(
        "The device should operate in performance mode.",
        "SET_POWER_MODE",
    )

    assert action is None


def test_direct_reset_command_is_supported() -> None:
    action = find_action(
        "Reset channel 2.",
        "RESET_CONFIGURATION",
    )

    assert action is not None
    assert action["text"] == "reset"


def test_indirect_reset_statement_is_outside_supported_language() -> None:
    action = find_action(
        "Channel 2 should use its original configuration.",
        "RESET_CONFIGURATION",
    )

    assert action is None