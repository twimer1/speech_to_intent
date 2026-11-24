
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from speech_to_intent.config.data_versions import (
    TRAIN_SPEECH_VERSION,
    VALIDATION_SPEECH_VERSION,
    TEST_SPEECH_VERSION,
    PREPROCESSING_VERSION,
)

from speech_to_intent.preprocessing.features import (
    SAMPLE_RATE,
    WIN_LENGTH,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    F_MIN,
    F_MAX,
    LOG_EPSILON,
    load_waveform,
    compute_power_spectrogram,
    compute_mel_spectrogram_from_power,
    compute_log_mel_spectrogram_from_mel,
)

from speech_to_intent.preprocessing.normalization import (
    load_normalization_statistics,
    normalize_log_mel,
)


REPOSITORY_ROOT = (
    Path(__file__).resolve().parents[3]
)

SPEECH_VERSION_BY_SPLIT = {
    "train": TRAIN_SPEECH_VERSION,
    "validation": VALIDATION_SPEECH_VERSION,
    "test": TEST_SPEECH_VERSION,
}

SPLITS = (
    "train",
    "validation",
    "test",
)


def get_manifest_path(
    split: str,
) -> Path:
    speech_version = (
        SPEECH_VERSION_BY_SPLIT[split]
    )

    return (
        REPOSITORY_ROOT
        / "data"
        / "speech"
        / speech_version
        / "manifests"
        / f"{split}.jsonl"
    )


def get_normalization_path() -> Path:
    return (
        REPOSITORY_ROOT
        / "data"
        / "preprocessing"
        / PREPROCESSING_VERSION
        / "normalization.json"
    )


def get_reference_root() -> Path:
    return (
        REPOSITORY_ROOT
        / "data"
        / "preprocessing"
        / PREPROCESSING_VERSION
        / "reference"
    )


def load_first_manifest_record(
    manifest_path: Path,
) -> dict:
    """
    Select the first nonempty manifest record.

    Using a fixed manifest position makes reference
    generation deterministic for a frozen dataset.
    """

    with manifest_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:
            if line.strip():
                return json.loads(line)

    raise ValueError(
        f"Manifest contains no records: "
        f"{manifest_path}"
    )


def repository_relative_path(
    path: Path,
) -> str:
    """
    Return a repository-relative path using
    forward slashes.
    """

    return path.resolve().relative_to(
        REPOSITORY_ROOT.resolve()
    ).as_posix()


def generate_reference(
    split: str,
    overwrite: bool = False,
) -> None:

    if split not in SPEECH_VERSION_BY_SPLIT:
        raise ValueError(
            f"Unknown split: {split}"
        )

    speech_version = (
        SPEECH_VERSION_BY_SPLIT[split]
    )

    manifest_path = get_manifest_path(
        split
    )

    normalization_path = (
        get_normalization_path()
    )

    output_directory = (
        get_reference_root()
        / split
    )

    metadata_path = (
        output_directory
        / "metadata.json"
    )

    reference_path = (
        output_directory
        / "reference.npz"
    )

    # Prevent accidental replacement of existing
    # reference artifacts.

    if not overwrite:
        if (
            metadata_path.exists()
            or reference_path.exists()
        ):
            raise FileExistsError(
                f"Reference artifacts already exist "
                f"for {split}: {output_directory}. "
                f"Use --overwrite to replace them."
            )

    record = load_first_manifest_record(
        manifest_path
    )

    audio_path_value = record.get(
        "audio_path"
    )

    if not audio_path_value:
        raise ValueError(
            f"{manifest_path}: first record "
            "does not contain audio_path"
        )

    source_wav = Path(
        audio_path_value
    )

    if not source_wav.is_absolute():
        source_wav = (
            REPOSITORY_ROOT
            / source_wav
        )

    if not source_wav.is_file():
        raise FileNotFoundError(
            f"Missing source WAV: {source_wav}"
        )

    mean, inv_std = (
        load_normalization_statistics(
            normalization_path
        )
    )

    # --------------------------------------------
    # Compute reference preprocessing stages.
    # --------------------------------------------

    waveform = load_waveform(
        source_wav
    )

    power = compute_power_spectrogram(
        waveform
    )

    mel = compute_mel_spectrogram_from_power(
        power
    )

    log_mel = (
        compute_log_mel_spectrogram_from_mel(
            mel
        )
    )

    normalized_log_mel = normalize_log_mel(
        log_mel=log_mel,
        mean=mean,
        inv_std=inv_std,
    )

    # Preserve the existing reference format.
    # Do not round or otherwise modify the arrays.

    tensors = {
        "waveform": waveform,
        "power": power,
        "mel": mel,
        "log_mel": log_mel,
        "normalized_log_mel": (
            normalized_log_mel
        ),
    }

    arrays = {
        name: tensor.detach().cpu().numpy()
        for name, tensor in tensors.items()
    }

    # --------------------------------------------
    # Construct metadata.
    # --------------------------------------------

    metadata = {
        "version": "1.0",
        "split": split,
        "source_wav": (
            repository_relative_path(
                source_wav
            )
        ),
        "normalization_artifact": (
            repository_relative_path(
                normalization_path
            )
        ),
        "dtype": "float32",
        "preprocessing": {
            "sample_rate": SAMPLE_RATE,
            "win_length": WIN_LENGTH,
            "hop_length": HOP_LENGTH,
            "n_fft": N_FFT,
            "n_mels": N_MELS,
            "f_min": F_MIN,
            "f_max": F_MAX,
            "log_epsilon": LOG_EPSILON,
        },
        "shapes": {
            name: list(array.shape)
            for name, array in arrays.items()
        },

        # Additional provenance fields for V2
        # and future dataset versions.

        "speech_version": speech_version,
        "preprocessing_version": (
            PREPROCESSING_VERSION
        ),
        "source_manifest": (
            repository_relative_path(
                manifest_path
            )
        ),
        "manifest_id": record.get(
            "manifest_id"
        ),
    }

    # --------------------------------------------
    # Write reference artifacts.
    # --------------------------------------------

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        reference_path,
        **arrays,
    )

    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2,
        )

        file.write("\n")

    print(
        f"{split:<12} "
        f"speech={speech_version} "
        f"preprocessing={PREPROCESSING_VERSION}"
    )

    print(
        f"  Source: {source_wav}"
    )

    print(
        f"  Metadata: {metadata_path}"
    )

    print(
        f"  Reference: {reference_path}"
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Generate preprocessing reference "
            "artifacts for the configured dataset."
        )
    )

    parser.add_argument(
        "--split",
        choices=SPLITS,
        default=None,
        help=(
            "Generate one split. "
            "Omit to generate all three splits."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Replace existing reference artifacts."
        ),
    )

    args = parser.parse_args()

    selected_splits = (
        (args.split,)
        if args.split is not None
        else SPLITS
    )

    print(
        "Generating preprocessing references"
    )

    print("=" * 60)

    for split in selected_splits:
        generate_reference(
            split=split,
            overwrite=args.overwrite,
        )

    print()
    print(
        "Reference generation complete."
    )


if __name__ == "__main__":
    main()