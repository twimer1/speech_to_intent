from pathlib import Path

from speech_to_intent.preprocessing.pipeline import (
    verify_preprocessing_layout,
)
from speech_to_intent.preprocessing import (
    pipeline,
)


def test_run_pipeline_executes_all_stages(
    monkeypatch,
):
    calls = []

    def record_call(name):
        def callback(*args, **kwargs):
            calls.append(name)

        return callback

    monkeypatch.setattr(
        pipeline,
        "verify_input_manifests",
        record_call("verify_inputs"),
    )

    monkeypatch.setattr(
        pipeline,
        "generate_statistics",
        record_call("statistics"),
    )

    monkeypatch.setattr(
        pipeline,
        "generate_normalization",
        record_call("normalization"),
    )

    monkeypatch.setattr(
        pipeline,
        "validate_training_normalization",
        record_call("validate_normalization"),
    )

    monkeypatch.setattr(
        pipeline,
        "generate_references",
        record_call("references"),
    )

    monkeypatch.setattr(
        pipeline,
        "verify_preprocessing_layout",
        record_call("verify_artifacts"),
    )

    pipeline.run_pipeline()

    assert calls == [
        "verify_inputs",
        "statistics",
        "normalization",
        "validate_normalization",
        "references",
        "verify_artifacts",
    ]


def test_generate_references_creates_all_missing_splits(
    tmp_path: Path,
    monkeypatch,
):
    generated_splits = []

    monkeypatch.setattr(
        pipeline,
        "get_reference_root",
        lambda: tmp_path / "reference",
    )

    def fake_generate_reference(
        split: str,
        overwrite: bool = False,
    ):
        generated_splits.append(
            (split, overwrite)
        )

        output_directory = (
            tmp_path
            / "reference"
            / split
        )

        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        (
            output_directory
            / "metadata.json"
        ).write_text(
            "{}",
            encoding="utf-8",
        )

        (
            output_directory
            / "reference.npz"
        ).write_bytes(
            b"test"
        )

    monkeypatch.setattr(
        pipeline,
        "generate_reference",
        fake_generate_reference,
    )

    pipeline.generate_references()

    assert generated_splits == [
        ("train", False),
        ("validation", False),
        ("test", False),
    ]

    for split in pipeline.SPLITS:
        output_directory = (
            tmp_path
            / "reference"
            / split
        )

        assert (
            output_directory
            / "metadata.json"
        ).is_file()

        assert (
            output_directory
            / "reference.npz"
        ).is_file()

def test_active_preprocessing_layout_is_complete():
    verify_preprocessing_layout()