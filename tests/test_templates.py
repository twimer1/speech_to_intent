"""Tests for language template-family definitions."""

from speech_to_intent.data.dataset_schema import Intent
from speech_to_intent.data.templates import (
    DatasetSplit,
    LinguisticStyle,
    TEMPLATE_FAMILIES,
    get_template_families,
    validate_template_families,
)


def run_tests() -> None:
    validate_template_families()

    family_ids = [family.family_id for family in TEMPLATE_FAMILIES]
    assert len(family_ids) == len(set(family_ids)), "Duplicate family IDs found"

    # Every intent must contain every style in every split.
    for intent in Intent:
        for split in DatasetSplit:
            for style in LinguisticStyle:
                families = get_template_families(
                    intent=intent,
                    split=split,
                    style=style,
                )
                assert families, (
                    f"{intent.value} missing {style.value} "
                    f"in {split.value}"
                )

                for family in families:
                    assert family.intent == intent
                    assert family.split == split
                    assert family.style == style

    # Stable identifier convention:
    # <intent>_<style>_<split-index>
    split_suffix = {
        DatasetSplit.TRAIN: "_01",
        DatasetSplit.VALIDATION: "_02",
        DatasetSplit.TEST: "_03",
    }

    for family in TEMPLATE_FAMILIES:
        assert f"_{family.style.value}_" in family.family_id
        assert family.family_id.endswith(split_suffix[family.split])

    # No family may belong to more than one split.
    ids_by_split = {
        split: {
            family.family_id
            for family in get_template_families(split=split)
        }
        for split in DatasetSplit
    }

    assert ids_by_split[DatasetSplit.TRAIN].isdisjoint(
        ids_by_split[DatasetSplit.VALIDATION]
    )
    assert ids_by_split[DatasetSplit.TRAIN].isdisjoint(
        ids_by_split[DatasetSplit.TEST]
    )
    assert ids_by_split[DatasetSplit.VALIDATION].isdisjoint(
        ids_by_split[DatasetSplit.TEST]
    )

    print(
        f"All template-family tests passed "
        f"({len(TEMPLATE_FAMILIES)} families)."
    )


if __name__ == "__main__":
    run_tests()
