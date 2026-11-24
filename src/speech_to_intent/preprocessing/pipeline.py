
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

from speech_to_intent.audio.analyze_features import (
    analyze_log_mel_features,
    print_summary,
    save_plots,
)

from speech_to_intent.audio.export_normalization import (
    export_normalization,
)

from speech_to_intent.audio.validate_normalization import (
    validate_normalization,
)

from speech_to_intent.preprocessing.generate_preprocessing_reference import (
    generate_reference,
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

REQUIRED_REFERENCE_ARRAYS = {
    "waveform",
    "power",
    "mel",
    "log_mel",
    "normalized_log_mel",
}


def get_manifest_path(
    split: str,
) -> Path:
    """
    Return the configured speech manifest for a split.
    """

    if split not in SPEECH_VERSION_BY_SPLIT:
        raise ValueError(
            f"Unknown split: {split}"
        )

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


def get_preprocessing_root() -> Path:
    return (
        REPOSITORY_ROOT
        / "data"
        / "preprocessing"
        / PREPROCESSING_VERSION
    )


def get_reports_root() -> Path:
    return (
        REPOSITORY_ROOT
        / "data"
        / "reports"
        / PREPROCESSING_VERSION
    )


def get_statistics_path() -> Path:
    return (
        get_reports_root()
        / "log_mel_statistics.json"
    )


def get_normalization_path() -> Path:
    return (
        get_preprocessing_root()
        / "normalization.json"
    )


def get_reference_root() -> Path:
    return (
        get_preprocessing_root()
        / "reference"
    )


def load_json(
    path: Path,
) -> dict:
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def resolve_repository_path(
    path_value: str,
) -> Path:
    """
    Resolve an absolute or repository-relative path.
    """

    path = Path(path_value)

    if not path.is_absolute():
        path = REPOSITORY_ROOT / path

    return path.resolve()


def verify_input_manifests() -> None:
    """
    Verify that every configured split has a manifest.

    This checks the configured input paths before
    beginning preprocessing.
    """

    print()
    print("Verifying input manifests")
    print("=" * 60)

    for split in SPLITS:
        manifest_path = get_manifest_path(
            split
        )

        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Missing {split} manifest: "
                f"{manifest_path}"
            )

        if manifest_path.stat().st_size == 0:
            raise ValueError(
                f"Empty {split} manifest: "
                f"{manifest_path}"
            )

        print(
            f"{split:<12} "
            f"speech={SPEECH_VERSION_BY_SPLIT[split]} "
            "OK"
        )


def generate_statistics(
    overwrite: bool = False,
) -> None:
    """
    Generate log-Mel statistics using training audio only.
    """

    statistics_path = (
        get_statistics_path()
    )

    training_manifest = (
        get_manifest_path("train")
    )

    if statistics_path.exists() and not overwrite:
        print(
            f"Using existing statistics: "
            f"{statistics_path}"
        )

        statistics = load_json(
            statistics_path
        )

        if "source_manifest" not in statistics:
            raise ValueError(
                "Existing statistics are missing "
                "source_manifest"
            )

        source_manifest = resolve_repository_path(
            statistics["source_manifest"]
        )

        if source_manifest != training_manifest.resolve():
            raise ValueError(
                "Existing statistics were generated "
                "from a different training manifest. "
                "Use a new preprocessing version or "
                "--overwrite."
            )

        return

    print()
    print("Generating training log-Mel statistics")
    print("=" * 60)

    statistics = analyze_log_mel_features(
        manifest_path=training_manifest,
    )

    print_summary(
        statistics
    )

    statistics_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with statistics_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            statistics,
            file,
            indent=2,
        )

        file.write("\n")

    plot_directory = (
        get_reports_root()
        / "log_mel_plots"
    )

    save_plots(
        result=statistics,
        plot_dir=plot_directory,
    )

    print(
        f"Saved statistics: {statistics_path}"
    )


def generate_normalization(
    overwrite: bool = False,
) -> None:
    """
    Export the normalization artifact from
    the training statistics.
    """

    statistics_path = (
        get_statistics_path()
    )

    normalization_path = (
        get_normalization_path()
    )

    if normalization_path.exists() and not overwrite:
        print(
            f"Using existing normalization: "
            f"{normalization_path}"
        )

        normalization = load_json(
            normalization_path
        )

        if "source_statistics" not in normalization:
            raise ValueError(
                "Existing normalization is missing "
                "source_statistics"
            )

        source_statistics = resolve_repository_path(
            normalization["source_statistics"]
        )

        if source_statistics != statistics_path.resolve():
            raise ValueError(
                "Existing normalization was generated "
                "from a different statistics file."
            )

        return

    print()
    print("Generating normalization artifact")
    print("=" * 60)

    export_normalization(
        input_path=statistics_path,
        output_path=normalization_path,
    )


def validate_training_normalization() -> None:
    """
    Verify that normalized training features have
    approximately zero mean and unit variance.
    """

    print()
    print("Validating training normalization")
    print("=" * 60)

    passed = validate_normalization(
        manifest_path=get_manifest_path(
            "train"
        ),
        normalization_path=get_normalization_path(),
    )

    if not passed:
        raise RuntimeError(
            "Training normalization validation failed"
        )


def generate_references(
    overwrite: bool = False,
) -> None:
    """
    Generate missing preprocessing reference artifacts.

    Reference generation uses the configured speech
    version for each split and the active preprocessing
    version for normalization.
    """

    print()
    print("Generating preprocessing references")
    print("=" * 60)

    reference_root = (
        get_reference_root()
    )

    for split in SPLITS:
        output_directory = (
            reference_root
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

        metadata_exists = (
            metadata_path.is_file()
        )

        reference_exists = (
            reference_path.is_file()
        )

        if (
            metadata_exists
            and reference_exists
            and not overwrite
        ):
            print(
                f"{split:<12} "
                "Existing reference found"
            )

            continue

        # If only one artifact exists, the reference
        # is incomplete. Do not silently replace it.

        if (
            (metadata_exists or reference_exists)
            and not overwrite
        ):
            raise RuntimeError(
                f"Incomplete {split} reference in "
                f"{output_directory}. "
                "Inspect the existing files and use "
                "--overwrite if regeneration is intended."
            )

        generate_reference(
            split=split,
            overwrite=overwrite,
        )


def verify_preprocessing_layout() -> None:
    """
    Verify that all required preprocessing files exist
    and contain the expected basic structure.
    """

    print()
    print("Verifying preprocessing artifacts")
    print("=" * 60)

    preprocessing_root = (
        get_preprocessing_root()
    )

    normalization_path = (
        get_normalization_path()
    )

    required_files = [
        get_statistics_path(),
        normalization_path,
    ]

    for split in SPLITS:
        split_directory = (
            preprocessing_root
            / "reference"
            / split
        )

        required_files.extend(
            [
                split_directory / "metadata.json",
                split_directory / "reference.npz",
            ]
        )

    missing_files = [
        path
        for path in required_files
        if not path.is_file()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Incomplete preprocessing dataset. "
            "Missing files:\n"
            + "\n".join(
                str(path)
                for path in missing_files
            )
        )

    normalization = load_json(
        normalization_path
    )

    if not all(
        key in normalization
        for key in ("mean", "inv_std")
    ):
        raise ValueError(
            "Normalization artifact is missing "
            "mean or inv_std"
        )

    n_mels = len(
        normalization["mean"]
    )

    if n_mels != 40:
        raise ValueError(
            f"Expected 40 Mel bins, got {n_mels}"
        )

    if len(normalization["inv_std"]) != n_mels:
        raise ValueError(
            "Normalization mean and inv_std "
            "have different lengths"
        )

    for split in SPLITS:
        split_directory = (
            get_reference_root()
            / split
        )

        metadata_path = (
            split_directory
            / "metadata.json"
        )

        reference_path = (
            split_directory
            / "reference.npz"
        )

        metadata = load_json(
            metadata_path
        )

        expected_speech_version = (
            SPEECH_VERSION_BY_SPLIT[split]
        )

        if metadata.get("split") != split:
            raise ValueError(
                f"{split}: incorrect reference split"
            )

        if metadata.get(
            "speech_version"
        ) != expected_speech_version:
            raise ValueError(
                f"{split}: reference speech version "
                "does not match configuration"
            )

        if metadata.get(
            "preprocessing_version"
        ) != PREPROCESSING_VERSION:
            raise ValueError(
                f"{split}: incorrect preprocessing "
                "reference version"
            )

        source_wav = resolve_repository_path(
            metadata["source_wav"]
        )

        if not source_wav.is_file():
            raise FileNotFoundError(
                f"{split}: missing reference WAV: "
                f"{source_wav}"
            )

        source_manifest = resolve_repository_path(
            metadata["source_manifest"]
        )

        if source_manifest != get_manifest_path(
            split
        ).resolve():
            raise ValueError(
                f"{split}: reference was generated "
                "from the wrong speech manifest"
            )

        reference_normalization = (
            resolve_repository_path(
                metadata["normalization_artifact"]
            )
        )

        if reference_normalization != (
            normalization_path.resolve()
        ):
            raise ValueError(
                f"{split}: reference uses the "
                "wrong normalization artifact"
            )

        with np.load(
            reference_path,
            allow_pickle=False,
        ) as arrays:
            missing_arrays = (
                REQUIRED_REFERENCE_ARRAYS
                - set(arrays.files)
            )

            if missing_arrays:
                raise ValueError(
                    f"{split}: missing reference arrays: "
                    f"{sorted(missing_arrays)}"
                )

            for name in REQUIRED_REFERENCE_ARRAYS:
                array = arrays[name]

                expected_shape = (
                    metadata["shapes"][name]
                )

                if list(array.shape) != expected_shape:
                    raise ValueError(
                        f"{split}: {name} shape does "
                        "not match reference metadata"
                    )

                if array.dtype != np.float32:
                    raise ValueError(
                        f"{split}: {name} must "
                        "have dtype float32"
                    )

        print(
            f"{split:<12} "
            f"speech={expected_speech_version} "
            f"preprocessing={PREPROCESSING_VERSION} "
            "PASS"
        )

    print()
    print(
        "Preprocessing artifact verification PASSED."
    )


def run_pipeline(
    overwrite: bool = False,
    verify_only: bool = False,
) -> None:
    """
    Execute the complete preprocessing workflow.

    Existing artifacts are reused by default.

    --overwrite:
        Regenerate statistics, normalization,
        and all reference artifacts.

    --verify-only:
        Check existing artifacts without modifying
        any files.
    """

    print()
    print("Speech-to-intent preprocessing pipeline")
    print("=" * 60)

    print(
        f"Training speech: "
        f"{TRAIN_SPEECH_VERSION}"
    )

    print(
        f"Validation speech: "
        f"{VALIDATION_SPEECH_VERSION}"
    )

    print(
        f"Test speech: "
        f"{TEST_SPEECH_VERSION}"
    )

    print(
        f"Preprocessing version: "
        f"{PREPROCESSING_VERSION}"
    )

    print(
        f"Repository root: {REPOSITORY_ROOT}"
    )

    verify_input_manifests()

    if not verify_only:
        generate_statistics(
            overwrite=overwrite,
        )

        generate_normalization(
            overwrite=overwrite,
        )

    # Validate using training speech only.
    validate_training_normalization()

    if not verify_only:
        generate_references(
            overwrite=overwrite,
        )

    verify_preprocessing_layout()

    print()
    print("=" * 60)
    print(
        "Preprocessing pipeline completed successfully."
    )
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate and validate a complete "
            "speech-to-intent preprocessing dataset."
        )
    )

    mode_group = (
        parser.add_mutually_exclusive_group()
    )

    mode_group.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Regenerate existing statistics, "
            "normalization, and reference artifacts."
        ),
    )

    mode_group.add_argument(
        "--verify-only",
        action="store_true",
        help=(
            "Verify existing preprocessing artifacts "
            "without generating or replacing files."
        ),
    )

    args = parser.parse_args()

    run_pipeline(
        overwrite=args.overwrite,
        verify_only=args.verify_only,
    )


if __name__ == "__main__":
    main()