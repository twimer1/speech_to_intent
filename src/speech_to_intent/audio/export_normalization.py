from __future__ import annotations

import argparse
import json
from pathlib import Path
from speech_to_intent.config.data_versions import (
    TEXT_VERSION,
    SPEECH_VERSION,
    PREPROCESSING_VERSION,
)

NORMALIZATION_VERSION = "1.0"

DEFAULT_INPUT = Path(
    "data/reports/log_mel_statistics.json"
)

DEFAULT_OUTPUT = Path(
    f"data/preprocessing/{PREPROCESSING_VERSION}/normalization.json"
)



def load_statistics(
    path: Path,
) -> dict:
    """
    Load the log-Mel statistics report.
    """

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def validate_statistics(
    statistics: dict,
) -> None:
    """
    Validate that the statistics report contains
    everything required to create the normalization
    artifact.
    """

    required_fields = [
        "mean",
        "inv_std",
        "preprocessing",
        "files_processed",
        "frames_processed",
    ]

    for field in required_fields:
        if field not in statistics:
            raise ValueError(
                f"Statistics file is missing required "
                f"field: {field}"
            )

    preprocessing = statistics["preprocessing"]

    if "n_mels" not in preprocessing:
        raise ValueError(
            "Statistics preprocessing metadata does not "
            "contain n_mels"
        )

    n_mels = preprocessing["n_mels"]

    mean = statistics["mean"]
    inv_std = statistics["inv_std"]

    if len(mean) != n_mels:
        raise ValueError(
            f"Expected {n_mels} mean values, "
            f"found {len(mean)}"
        )

    if len(inv_std) != n_mels:
        raise ValueError(
            f"Expected {n_mels} inv_std values, "
            f"found {len(inv_std)}"
        )

    for index, value in enumerate(mean):
        if not isinstance(value, (int, float)):
            raise ValueError(
                f"mean[{index}] is not numeric"
            )

    for index, value in enumerate(inv_std):
        if not isinstance(value, (int, float)):
            raise ValueError(
                f"inv_std[{index}] is not numeric"
            )

        if value <= 0:
            raise ValueError(
                f"inv_std[{index}] must be positive"
            )


def create_normalization_artifact(
    statistics: dict,
    source_path: Path,
) -> dict:
    """
    Create the runtime normalization artifact from
    the full analysis statistics.
    """

    preprocessing = statistics["preprocessing"]

    return {
        "version": NORMALIZATION_VERSION,
        "normalization": (
            "per_mel_bin_mean_inv_std"
        ),
        "source_statistics": str(source_path),
        "training_files": (
            statistics["files_processed"]
        ),
        "training_frames": (
            statistics["frames_processed"]
        ),
        "preprocessing": {
            "sample_rate": preprocessing[
                "sample_rate"
            ],
            "win_length": preprocessing[
                "win_length"
            ],
            "hop_length": preprocessing[
                "hop_length"
            ],
            "n_fft": preprocessing[
                "n_fft"
            ],
            "n_mels": preprocessing[
                "n_mels"
            ],
            "f_min": preprocessing[
                "f_min"
            ],
            "f_max": preprocessing[
                "f_max"
            ],
            "log_type": preprocessing[
                "log_type"
            ],
            "log_epsilon": preprocessing[
                "log_epsilon"
            ],
        },
        "mean": statistics["mean"],
        "inv_std": statistics["inv_std"],
    }


def export_normalization(
    input_path: Path,
    output_path: Path,
) -> None:
    """
    Generate the frozen normalization artifact.
    """

    statistics = load_statistics(
        input_path
    )

    validate_statistics(
        statistics
    )

    artifact = create_normalization_artifact(
        statistics=statistics,
        source_path=input_path,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            artifact,
            file,
            indent=2,
        )
        file.write("\n")

    print(
        f"Wrote normalization artifact to "
        f"{output_path}"
    )

    print(
        f"Normalization version: "
        f"{artifact['version']}"
    )

    print(
        f"Mel bins: "
        f"{artifact['preprocessing']['n_mels']}"
    )

    print(
        f"Training files: "
        f"{artifact['training_files']}"
    )

    print(
        f"Training frames: "
        f"{artifact['training_frames']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the frozen V1 normalization "
            "artifact from log-Mel training statistics."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=(
            "Input log-Mel statistics JSON file."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=(
            "Output normalization artifact."
        ),
    )

    args = parser.parse_args()

    export_normalization(
        input_path=args.input,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()