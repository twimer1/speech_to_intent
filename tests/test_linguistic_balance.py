import pytest

from speech_to_intent.data.linguistic_balance import (
    ContrastGroup,
    ContrastStatistics,
    IntentBalanceStatistics,
    LinguisticBalancePolicy,
    ValidationCoverageStatistics,
    maximum_allowed_action_fraction,
    validate_contrast_balance,
    validate_intent_balance,
    validate_validation_coverage,
)


def test_balanced_intent_passes() -> None:
    policy = LinguisticBalancePolicy()

    stats = IntentBalanceStatistics(
        intent="TEST_INTENT",
        example_count=100,
        template_counts={
            "t1": 20,
            "t2": 20,
            "t3": 20,
            "t4": 20,
            "t5": 20,
        },
        action_phrase_counts={
            "action1": 40,
            "action2": 30,
            "action3": 30,
        },
        early_action_count=40,
        middle_action_count=30,
        late_action_count=30,
        action_not_found_count=0,
    )

    findings = validate_intent_balance(
        stats,
        policy,
    )

    assert findings == []


def test_dominant_template_is_detected() -> None:
    policy = LinguisticBalancePolicy(
        maximum_single_template_fraction=0.30,
    )

    stats = IntentBalanceStatistics(
        intent="TEST_INTENT",
        example_count=100,
        template_counts={
            "dominant": 70,
            "t2": 10,
            "t3": 10,
            "t4": 5,
            "t5": 5,
        },
        action_phrase_counts={
            "a": 40,
            "b": 30,
            "c": 30,
        },
        early_action_count=40,
        middle_action_count=30,
        late_action_count=30,
        action_not_found_count=0,
    )

    findings = validate_intent_balance(
        stats,
        policy,
    )

    assert any(
        finding.rule
        == "maximum_single_template_fraction"
        for finding in findings
    )


def test_missing_supported_action_is_detected() -> None:
    policy = LinguisticBalancePolicy()

    stats = IntentBalanceStatistics(
        intent="SET_THRESHOLD",
        example_count=100,
        template_counts={
            "t1": 20,
            "t2": 20,
            "t3": 20,
            "t4": 20,
            "t5": 20,
        },
        action_phrase_counts={
            "set": 100,
        },
        early_action_count=100,
        middle_action_count=0,
        late_action_count=0,
        action_not_found_count=0,
    )

    findings = validate_intent_balance(
        stats,
        policy,
    )

    assert any(
        finding.rule
        == "supported_action_coverage"
        for finding in findings
    )


def test_low_contrast_coverage_is_detected() -> None:
    policy = LinguisticBalancePolicy(
        contrast_groups=(
            ContrastGroup(
                name="test_pair",
                intents=(
                    "INTENT_A",
                    "INTENT_B",
                ),
                minimum_shared_template_fraction=0.50,
            ),
        )
    )

    stats = ContrastStatistics(
        group_name="test_pair",
        intent="INTENT_A",
        example_count=100,
        shared_template_example_count=20,
    )

    findings = validate_contrast_balance(
        stats,
        policy,
    )

    assert len(findings) == 1
    assert (
        findings[0].rule
        == "minimum_shared_template_fraction"
    )


def test_good_contrast_coverage_passes() -> None:
    policy = LinguisticBalancePolicy(
        contrast_groups=(
            ContrastGroup(
                name="test_pair",
                intents=(
                    "INTENT_A",
                    "INTENT_B",
                ),
                minimum_shared_template_fraction=0.50,
            ),
        )
    )

    stats = ContrastStatistics(
        group_name="test_pair",
        intent="INTENT_A",
        example_count=100,
        shared_template_example_count=60,
    )

    assert (
        validate_contrast_balance(
            stats,
            policy,
        )
        == []
    )


# def test_validation_novelty_limit_is_enforced() -> None:
#     policy = LinguisticBalancePolicy(
#         maximum_validation_unseen_template_fraction=0.35,
#         maximum_validation_unseen_action_fraction=0.20,
#     )

#     stats = ValidationCoverageStatistics(
#         intent="TEST_INTENT",
#         validation_example_count=200,
#         unseen_template_example_count=50,
#         action_not_found_count=40,
#         recognized_action_example_count=160,
#         recognized_but_unseen_action_count=20,
#     )

#     assert (
#         stats.unseen_template_fraction
#         == pytest.approx(0.25)
#     )

#     assert (
#         stats.action_not_found_fraction
#         == pytest.approx(0.20)
#     )

#     assert (
#         stats.recognized_but_unseen_action_fraction
#         == pytest.approx(0.125)
#     )

#     findings = validate_validation_coverage(
#         stats,
#         policy,
#     )

#     rules = {
#         finding.rule
#         for finding in findings
#     }

#     assert (
#         "maximum_validation_unseen_template_fraction"
#         in rules
#     )

#     assert (
#         "maximum_validation_unseen_action_fraction"
#         in rules
#     )


def test_unseen_validation_templates_are_descriptive_only() -> None:
    policy = LinguisticBalancePolicy(
        maximum_validation_unseen_template_fraction=0.35,
        maximum_validation_unseen_action_fraction=0.20,
    )

    stats = ValidationCoverageStatistics(
        intent="TEST_INTENT",
        validation_example_count=100,
        unseen_template_example_count=100,
        action_not_found_count=0,
        recognized_action_example_count=100,
        recognized_but_unseen_action_count=0,
    )

    findings = validate_validation_coverage(
        stats,
        policy,
    )

    assert findings == []


def test_recognized_unseen_action_limit_is_enforced() -> None:
    policy = LinguisticBalancePolicy(
        maximum_validation_unseen_action_fraction=0.20,
    )

    stats = ValidationCoverageStatistics(
        intent="TEST_INTENT",
        validation_example_count=100,
        unseen_template_example_count=100,
        action_not_found_count=20,
        recognized_action_example_count=80,
        recognized_but_unseen_action_count=24,
    )

    findings = validate_validation_coverage(
        stats,
        policy,
    )

    assert len(findings) == 1

    assert (
        findings[0].rule
        == "maximum_validation_unseen_action_fraction"
    )

    assert (
        stats.recognized_but_unseen_action_fraction
        == pytest.approx(0.30)
    )
       

def test_invalid_policy_fraction_rejected() -> None:
    with pytest.raises(ValueError):
        LinguisticBalancePolicy(
            maximum_single_template_fraction=1.1,
        )


def test_zero_example_statistics_return_zero_fractions() -> None:
    stats = IntentBalanceStatistics(
        intent="EMPTY_INTENT",
        example_count=0,
        template_counts={},
        action_phrase_counts={},
        early_action_count=0,
        middle_action_count=0,
        late_action_count=0,
        action_not_found_count=0,
    )

    assert stats.largest_template_fraction == 0.0
    assert stats.largest_action_fraction == 0.0
    assert stats.early_action_fraction == 0.0
    assert stats.middle_action_fraction == 0.0
    assert stats.late_action_fraction == 0.0
    assert stats.action_not_found_fraction == 0.0


def test_action_not_found_fraction_is_calculated() -> None:
    stats = IntentBalanceStatistics(
        intent="TEST_INTENT",
        example_count=100,
        template_counts={
            "t1": 20,
            "t2": 20,
            "t3": 20,
            "t4": 20,
            "t5": 20,
        },
        action_phrase_counts={
            "a": 40,
            "b": 30,
            "c": 20,
        },
        early_action_count=30,
        middle_action_count=30,
        late_action_count=30,
        action_not_found_count=10,
    )

    assert stats.action_not_found_fraction == pytest.approx(
        0.10
    )


def test_validation_coverage_fractions_are_calculated() -> None:
    stats = ValidationCoverageStatistics(
        intent="TEST_INTENT",
        validation_example_count=200,
        unseen_template_example_count=50,
        action_not_found_count=40,
        recognized_action_example_count=160,
        recognized_but_unseen_action_count=20,
    )

    assert (
        stats.unseen_template_fraction
        == pytest.approx(0.25)
    )

    assert (
        stats.action_not_found_fraction
        == pytest.approx(0.20)
    )

    assert (
        stats.recognized_but_unseen_action_fraction
        == pytest.approx(0.125)
    )


def test_zero_validation_examples_return_zero_fractions() -> None:
    stats = ValidationCoverageStatistics(
        intent="TEST_INTENT",
        validation_example_count=0,
        unseen_template_example_count=0,
        action_not_found_count=0,
        recognized_action_example_count=0,
        recognized_but_unseen_action_count=0,
    )

    assert stats.unseen_template_fraction == 0.0
    assert stats.action_not_found_fraction == 0.0
    assert (
        stats.recognized_but_unseen_action_fraction
        == 0.0
    )


def test_contrast_statistics_fraction_is_calculated() -> None:
    stats = ContrastStatistics(
        group_name="test_pair",
        intent="INTENT_A",
        example_count=100,
        shared_template_example_count=55,
    )

    assert (
        stats.shared_template_fraction
        == pytest.approx(0.55)
    )


def test_zero_contrast_examples_return_zero_fraction() -> None:
    stats = ContrastStatistics(
        group_name="test_pair",
        intent="INTENT_A",
        example_count=0,
        shared_template_example_count=0,
    )

    assert stats.shared_template_fraction == 0.0


def test_unknown_contrast_group_is_rejected() -> None:
    policy = LinguisticBalancePolicy(
        contrast_groups=(
            ContrastGroup(
                name="known_pair",
                intents=(
                    "INTENT_A",
                    "INTENT_B",
                ),
            ),
        )
    )

    stats = ContrastStatistics(
        group_name="missing_pair",
        intent="INTENT_A",
        example_count=100,
        shared_template_example_count=50,
    )

    with pytest.raises(
        ValueError,
        match="Unknown contrast group",
    ):
        validate_contrast_balance(
            stats,
            policy,
        )


def test_action_position_is_descriptive_only() -> None:
    policy = LinguisticBalancePolicy()

    stats = IntentBalanceStatistics(
        intent="TEST_INTENT",
        example_count=100,
        template_counts={
            "t1": 20,
            "t2": 20,
            "t3": 20,
            "t4": 20,
            "t5": 20,
        },
        action_phrase_counts={
            "a": 34,
            "b": 33,
            "c": 33,
        },
        early_action_count=100,
        middle_action_count=0,
        late_action_count=0,
        action_not_found_count=0,
    )

    findings = validate_intent_balance(
        stats,
        policy,
    )

    assert findings == []

def test_action_balance_limit_scales_with_action_count() -> None:
    assert maximum_allowed_action_fraction(
        2,
        1.3,
    ) == pytest.approx(0.65)

    assert maximum_allowed_action_fraction(
        3,
        1.3,
    ) == pytest.approx(
        1.3 / 3.0
    )

    assert maximum_allowed_action_fraction(
        6,
        1.3,
    ) == pytest.approx(
        1.3 / 6.0
    )


def test_action_balance_limit_with_no_actions_is_unrestricted() -> None:
    assert maximum_allowed_action_fraction(
        0,
        1.3,
    ) == 1.0


def test_dynamic_action_dominance_is_detected() -> None:
    policy = LinguisticBalancePolicy(
        action_imbalance_multiplier=1.3,
    )

    stats = IntentBalanceStatistics(
        intent="SET_GAIN",
        example_count=100,
        template_counts={
            "t1": 20,
            "t2": 20,
            "t3": 20,
            "t4": 20,
            "t5": 20,
        },
        action_phrase_counts={
            "set": 50,
            "put": 25,
            "configure": 25,
        },
        early_action_count=100,
        middle_action_count=0,
        late_action_count=0,
        action_not_found_count=0,
    )

    findings = validate_intent_balance(
        stats,
        policy,
    )

    action_findings = [
        finding
        for finding in findings
        if finding.rule
        == "maximum_single_action_fraction"
    ]

    assert len(action_findings) == 1

    assert action_findings[0].observed == pytest.approx(
        0.50
    )

    assert action_findings[0].required == pytest.approx(
        1.3 / 3.0
    )


def test_balanced_supported_actions_pass_dynamic_limit() -> None:
    policy = LinguisticBalancePolicy(
        action_imbalance_multiplier=1.3,
    )

    stats = IntentBalanceStatistics(
        intent="SET_GAIN",
        example_count=100,
        template_counts={
            "t1": 20,
            "t2": 20,
            "t3": 20,
            "t4": 20,
            "t5": 20,
        },
        action_phrase_counts={
            "set": 34,
            "put": 33,
            "configure": 33,
        },
        early_action_count=100,
        middle_action_count=0,
        late_action_count=0,
        action_not_found_count=0,
    )

    findings = validate_intent_balance(
        stats,
        policy,
    )

    assert not any(
        finding.rule
        == "maximum_single_action_fraction"
        for finding in findings
    )


def test_action_imbalance_multiplier_below_one_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="action_imbalance_multiplier",
    ):
        LinguisticBalancePolicy(
            action_imbalance_multiplier=0.9,
        )