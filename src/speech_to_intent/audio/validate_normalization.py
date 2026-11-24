from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from speech_to_intent.preprocessing.features import (
    compute_log_mel_spectrogram,
    load_waveform,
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

DEFAULT_MANIFEST = Path(
    f"data/speech/{SPEECH_VERSION}/manifests/train.jsonl"
)

DEFAULT_NORMALIZATION = Path(
    f"data/preprocessing/{PREPROCESSING_VERSION}/normalization.json"
)

MEAN_TOLERANCE = 1e-4
STD_TOLERANCE = 1e-4


def load_manifest(
    path: Path,
) -> list[dict]:
    records: list[dict] = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(
                    json.loads(line)
                )
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} "
                    f"at line {line_number}"
                ) from exc

    return records


def validate_normalization(
    manifest_path: Path,
    normalization_path: Path,
    limit: int | None = None,
) -> bool:
    records = load_manifest(
        manifest_path
    )

    if limit is not None:
        records = records[:limit]

    if not records:
        raise ValueError(
            f"No records found in "
            f"{manifest_path}"
        )

    mean, inv_std = (
        load_normalization_statistics(
            normalization_path
        )
    )

    n_mels = mean.shape[0]

    total_frames = 0

    sum_per_bin = torch.zeros(
        n_mels,
        dtype=torch.float64,
    )

    sum_sq_per_bin = torch.zeros(
        n_mels,
        dtype=torch.float64,
    )

    min_per_bin = torch.full(
        (n_mels,),
        float("inf"),
        dtype=torch.float64,
    )

    max_per_bin = torch.full(
        (n_mels,),
        float("-inf"),
        dtype=torch.float64,
    )

    for index, record in enumerate(
        records,
        start=1,
    ):
        audio_path_text = record.get(
            "audio_path"
        )

        if not audio_path_text:
            raise ValueError(
                f"Manifest record {index} "
                "is missing audio_path"
            )

        audio_path = Path(
            audio_path_text
        )

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio file not found: "
                f"{audio_path}"
            )

        waveform = load_waveform(
            audio_path
        )

        log_mel = (
            compute_log_mel_spectrogram(
                waveform
            )
        )

        normalized = normalize_log_mel(
            log_mel,
            mean,
            inv_std,
        )

        if normalized.shape[0] != n_mels:
            raise ValueError(
                f"{audio_path}: expected "
                f"{n_mels} Mel bins, got "
                f"{tuple(normalized.shape)}"
            )

        if not torch.isfinite(
            normalized
        ).all():
            raise ValueError(
                f"{audio_path}: normalized "
                "features contain NaN or Inf"
            )

        features = normalized.to(
            torch.float64
        )

        frame_count = (
            features.shape[1]
        )

        sum_per_bin += (
            features.sum(dim=1)
        )

        sum_sq_per_bin += (
            features * features
        ).sum(dim=1)

        min_per_bin = torch.minimum(
            min_per_bin,
            features.min(
                dim=1
            ).values,
        )

        max_per_bin = torch.maximum(
            max_per_bin,
            features.max(
                dim=1
            ).values,
        )

        total_frames += (
            frame_count
        )

        if (
            index % 250 == 0
            or index == len(records)
        ):
            print(
                f"Processed "
                f"{index}/{len(records)} "
                f"files "
                f"({total_frames} frames)"
            )

    observed_mean = (
        sum_per_bin / total_frames
    )

    variance = (
        sum_sq_per_bin
        / total_frames
        - observed_mean
        * observed_mean
    )

    variance = torch.clamp(
        variance,
        min=0.0,
    )

    observed_std = torch.sqrt(
        variance
    )

    mean_error = torch.abs(
        observed_mean
    )

    std_error = torch.abs(
        observed_std - 1.0
    )

    max_mean_error = (
        mean_error.max().item()
    )

    max_std_error = (
        std_error.max().item()
    )

    print()
    print(
        "[normalization validation]"
    )
    print(
        f"files:  {len(records)}"
    )
    print(
        f"frames: {total_frames}"
    )
    print()

    print(
        "Observed mean range: "
        f"{observed_mean.min().item():.8f} "
        "to "
        f"{observed_mean.max().item():.8f}"
    )

    print(
        "Observed std range:  "
        f"{observed_std.min().item():.8f} "
        "to "
        f"{observed_std.max().item():.8f}"
    )

    print()
    print(
        "Maximum absolute mean error: "
        f"{max_mean_error:.8e}"
    )

    print(
        "Maximum absolute std error:  "
        f"{max_std_error:.8e}"
    )

    print()
    print(
        f"Mean tolerance: "
        f"{MEAN_TOLERANCE:.1e}"
    )

    print(
        f"Std tolerance:  "
        f"{STD_TOLERANCE:.1e}"
    )

    print()
    print(
        "Per-Mel-bin validation:"
    )
    print()

    print(
        f"{'bin':>3} "
        f"{'mean':>12} "
        f"{'std':>12} "
        f"{'min':>12} "
        f"{'max':>12}"
    )

    for mel_bin in range(
        n_mels
    ):
        print(
            f"{mel_bin:3d} "
            f"{observed_mean[mel_bin].item():12.8f} "
            f"{observed_std[mel_bin].item():12.8f} "
            f"{min_per_bin[mel_bin].item():12.8f} "
            f"{max_per_bin[mel_bin].item():12.8f}"
        )

    passed = (
        max_mean_error
        <= MEAN_TOLERANCE
        and max_std_error
        <= STD_TOLERANCE
    )

    print()

    if passed:
        print(
            "Normalization validation "
            "PASSED."
        )
    else:
        print(
            "Normalization validation "
            "FAILED."
        )

    return passed


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate frozen per-Mel-bin "
            "normalization constants against "
            "the training dataset."
        )
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=(
            "Training speech manifest."
        ),
    )

    parser.add_argument(
        "--normalization",
        type=Path,
        default=DEFAULT_NORMALIZATION,
        help=(
            "Frozen normalization artifact."
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Validate only the first N "
            "files."
        ),
    )

    args = parser.parse_args()

    if (
        args.limit is not None
        and args.limit <= 0
    ):
        parser.error(
            "--limit must be "
            "greater than zero"
        )

    passed = validate_normalization(
        manifest_path=args.manifest,
        normalization_path=(
            args.normalization
        ),
        limit=args.limit,
    )

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()