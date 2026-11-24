from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from speech_to_intent.preprocessing.features import (
    load_waveform,
    compute_power_spectrogram,
    compute_mel_spectrogram_from_power,
    compute_log_mel_spectrogram_from_mel,
)
from speech_to_intent.preprocessing.normalization import (
    load_normalization_statistics,
    normalize_log_mel,
)

from speech_to_intent.config.data_versions import (
    TEXT_VERSION,
    SPEECH_VERSION,
    PREPROCESSING_VERSION,
)

REFERENCE_ROOT = Path(
    f"data/preprocessing/{PREPROCESSING_VERSION}/reference/"
)

NORMALIZATION_PATH = Path(
    f"data/preprocessing/{PREPROCESSING_VERSION}/normalization.json"
)

SPLITS = (
    "train",
    "validation",
    "test",
)


def load_metadata(
    split: str,
) -> dict:
    metadata_path = (
        REFERENCE_ROOT
        / split
        / "metadata.json"
    )

    assert metadata_path.exists(), (
        f"Missing metadata file: {metadata_path}"
    )

    with metadata_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def load_reference(
    split: str,
) -> dict[str, np.ndarray]:
    reference_path = (
        REFERENCE_ROOT
        / split
        / "reference.npz"
    )

    assert reference_path.exists(), (
        f"Missing reference file: {reference_path}"
    )

    with np.load(
        reference_path,
    ) as data:
        return {
            name: data[name].copy()
            for name in data.files
        }


def assert_matches_reference(
    actual: torch.Tensor,
    expected: np.ndarray,
    name: str,
) -> None:
    expected_tensor = torch.from_numpy(
        expected
    )

    assert actual.shape == expected_tensor.shape, (
        f"{name} shape mismatch: "
        f"actual={tuple(actual.shape)}, "
        f"expected={tuple(expected_tensor.shape)}"
    )

    assert actual.dtype == expected_tensor.dtype, (
        f"{name} dtype mismatch: "
        f"actual={actual.dtype}, "
        f"expected={expected_tensor.dtype}"
    )

    assert torch.equal(
        actual.cpu(),
        expected_tensor,
    ), (
        f"{name} does not match saved reference"
    )


def test_preprocessing_reference_artifacts():
    mean, inv_std = (
        load_normalization_statistics(
            NORMALIZATION_PATH
        )
    )

    for split in SPLITS:
        metadata = load_metadata(
            split
        )

        reference = load_reference(
            split
        )

        source_wav = Path(
            metadata["source_wav"]
        )

        assert source_wav.exists(), (
            f"Missing source WAV: {source_wav}"
        )

        waveform = load_waveform(
            source_wav
        )

        power = compute_power_spectrogram(
            waveform
        )

        mel = compute_mel_spectrogram_from_power(
            power
        )

        log_mel = compute_log_mel_spectrogram_from_mel(
            mel
        )

        normalized_log_mel = normalize_log_mel(
            log_mel=log_mel,
            mean=mean,
            inv_std=inv_std,
        )

        assert_matches_reference(
            actual=waveform,
            expected=reference["waveform"],
            name=f"{split}: waveform",
        )

        assert_matches_reference(
            actual=power,
            expected=reference["power"],
            name=f"{split}: power",
        )

        assert_matches_reference(
            actual=mel,
            expected=reference["mel"],
            name=f"{split}: mel",
        )

        assert_matches_reference(
            actual=log_mel,
            expected=reference["log_mel"],
            name=f"{split}: log_mel",
        )

        assert_matches_reference(
            actual=normalized_log_mel,
            expected=reference[
                "normalized_log_mel"
            ],
            name=(
                f"{split}: normalized_log_mel"
            ),
        )