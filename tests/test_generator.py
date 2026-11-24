"""Tests for the balanced text dataset generator."""

import tempfile
from pathlib import Path

from speech_to_intent.data.dataset_schema import (
    Intent,
    validate_record,
)
from speech_to_intent.data.generator import (
    cutoff_text,
    db_text,
    generate_dataset,
    generate_split,
)
from speech_to_intent.data.templates import (
    DatasetSplit,
    LinguisticStyle,
    get_template_families,
)


def run_tests() -> None:
    # ------------------------------------------------------------------
    # Surface-form coverage
    # ------------------------------------------------------------------
    assert "8 kHz" in cutoff_text(8000)
    assert "eight kilohertz" in cutoff_text(8000)
    assert "4 kHz" in cutoff_text(4000)
    assert "four kilohertz" in cutoff_text(4000)

    assert "minus six dB" in db_text(-6)
    assert "negative six decibels" in db_text(-6)
    assert "zero dB" in db_text(0)

    # ------------------------------------------------------------------
    # Independent split generation should still be internally valid.
    # Cross-split uniqueness is tested later using generate_dataset().
    # ------------------------------------------------------------------
    for split in DatasetSplit:
        records = generate_split(split)

        assert records, f"{split.value} generated no records"

        for record in records:
            validate_record(record)

        present_intents = {
            record.intent
            for record in records
        }
        assert present_intents == set(Intent)

        unresolved = [
            record.text
            for record in records
            if "{" in record.text
            or "}" in record.text
        ]
        assert not unresolved, (
            f"{split.value} contains unresolved placeholders: "
            f"{unresolved[:5]}"
        )

        serialized = [
            tuple(record.to_dict().items())
            for record in records
        ]
        assert len(serialized) == len(set(serialized))

    # ------------------------------------------------------------------
    # Template families must remain split-exclusive.
    # ------------------------------------------------------------------
    family_ids = {
        split: {
            family.family_id
            for family in get_template_families(
                split=split
            )
        }
        for split in DatasetSplit
    }

    assert family_ids[DatasetSplit.TRAIN].isdisjoint(
        family_ids[DatasetSplit.VALIDATION]
    )
    assert family_ids[DatasetSplit.TRAIN].isdisjoint(
        family_ids[DatasetSplit.TEST]
    )
    assert family_ids[
        DatasetSplit.VALIDATION
    ].isdisjoint(
        family_ids[DatasetSplit.TEST]
    )

    # ------------------------------------------------------------------
    # Coordinated dataset generation must prevent exact rendered-text
    # leakage across train/validation/test.
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        datasets = generate_dataset(tmp)
        root = Path(tmp)

        text_sets = {
            split: {
                record.text
                for record in records
            }
            for split, records in datasets.items()
        }

        assert text_sets[
            DatasetSplit.TRAIN
        ].isdisjoint(
            text_sets[
                DatasetSplit.VALIDATION
            ]
        )

        assert text_sets[
            DatasetSplit.TRAIN
        ].isdisjoint(
            text_sets[
                DatasetSplit.TEST
            ]
        )

        assert text_sets[
            DatasetSplit.VALIDATION
        ].isdisjoint(
            text_sets[
                DatasetSplit.TEST
            ]
        )

        # Every generated split must still contain every intent.
        for split in DatasetSplit:
            records = datasets[split]

            assert records, (
                f"{split.value} generated no records"
            )

            assert {
                record.intent
                for record in records
            } == set(Intent)

            path = (
                root
                / "text"
                / f"{split.value}.jsonl"
            )
            assert path.exists()
            assert path.stat().st_size > 0

        summary = (
            root
            / "reports"
            / "dataset_summary.md"
        )
        assert summary.exists()
        assert summary.stat().st_size > 0

    print("All dataset generator tests passed.")


if __name__ == "__main__":
    run_tests()
