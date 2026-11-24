from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from speech_to_intent.preprocessing.features import (
    load_waveform,
)
from speech_to_intent.preprocessing.frontend import (
    compute_normalized_log_mel_spectrogram,
)
from speech_to_intent.preprocessing.normalization import (
    load_normalization_statistics,
)


DEFAULT_NORMALIZATION_PATH = Path(
    "data/preprocessing/v1_normalization.json"
)

DEFAULT_SPEECH_ROOT = Path(
    "data/speech"
)

DEFAULT_OUTPUT_DIR = Path(
    "data/reports/normalized_feature_plots"
)

SPLITS = (
    "train",
    "validation",
    "test",
)


def find_wav_files(
    split_dir: Path,
    count: int,
) -> list[Path]:
    wav_files = sorted(
        split_dir.rglob("*.wav")
    )

    if not wav_files:
        raise FileNotFoundError(
            f"No WAV files found under {split_dir}"
        )

    return wav_files[:count]


def plot_normalized_features(
    features: torch.Tensor,
    audio_path: Path,
    split: str,
    output_path: Path,
) -> None:
    """
    Save a normalized log-Mel spectrogram plot.
    """

    feature_array = (
        features.detach()
        .cpu()
        .numpy()
    )

    plt.figure(
        figsize=(12, 5)
    )

    plt.imshow(
        feature_array,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        vmin=-4.0,
        vmax=4.0,
    )

    plt.xlabel(
        "Time frame"
    )

    plt.ylabel(
        "Mel bin"
    )

    plt.title(
        f"Normalized log-Mel spectrogram\n"
        f"{split}: {audio_path.name}"
    )

    plt.colorbar(
        label="Normalized log-Mel value"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
    )

    plt.close()


def inspect_split(
    split: str,
    speech_root: Path,
    output_dir: Path,
    mean: torch.Tensor,
    inv_std: torch.Tensor,
    count: int,
) -> None:
    split_dir = (
        speech_root / split
    )

    wav_files = find_wav_files(
        split_dir=split_dir,
        count=count,
    )

    split_output_dir = (
        output_dir / split
    )

    split_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for index, audio_path in enumerate(
        wav_files,
        start=1,
    ):
        waveform = load_waveform(
            audio_path
        )

        features = (
            compute_normalized_log_mel_spectrogram(
                waveform=waveform,
                mean=mean,
                inv_std=inv_std,
            )
        )

        if not torch.isfinite(
            features
        ).all():
            raise ValueError(
                f"{audio_path}: normalized features "
                "contain NaN or Inf"
            )

        output_path = (
            split_output_dir
            / f"{index:02d}_{audio_path.stem}.png"
        )

        plot_normalized_features(
            features=features,
            audio_path=audio_path,
            split=split,
            output_path=output_path,
        )

        print(
            f"[{split}] "
            f"{audio_path} "
            f"-> {output_path} "
            f"shape={tuple(features.shape)} "
            f"min={features.min().item():.4f} "
            f"max={features.max().item():.4f} "
            f"mean={features.mean().item():.4f} "
            f"std={features.std(unbiased=False).item():.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate normalized log-Mel spectrogram "
            "plots from representative speech samples."
        )
    )

    parser.add_argument(
        "--speech-root",
        type=Path,
        default=DEFAULT_SPEECH_ROOT,
        help=(
            "Root directory containing train, "
            "validation, and test speech directories."
        ),
    )

    parser.add_argument(
        "--normalization",
        type=Path,
        default=DEFAULT_NORMALIZATION_PATH,
        help=(
            "Frozen normalization artifact."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "Directory where plots will be written."
        ),
    )

    parser.add_argument(
        "--count",
        type=int,
        default=3,
        help=(
            "Number of WAV files to inspect per split."
        ),
    )

    args = parser.parse_args()

    if args.count <= 0:
        parser.error(
            "--count must be greater than zero"
        )

    mean, inv_std = (
        load_normalization_statistics(
            args.normalization
        )
    )

    for split in SPLITS:
        inspect_split(
            split=split,
            speech_root=args.speech_root,
            output_dir=args.output_dir,
            mean=mean,
            inv_std=inv_std,
            count=args.count,
        )

    print()
    print(
        f"Wrote normalized feature plots to "
        f"{args.output_dir}"
    )


if __name__ == "__main__":
    main()