from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from speech_to_intent.preprocessing.features import (
    F_MAX,
    F_MIN,
    HOP_LENGTH,
    LOG_EPSILON,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    WIN_LENGTH,
    compute_log_mel_spectrogram,
    load_waveform,
)


from speech_to_intent.config.data_versions import (
    TEXT_VERSION,
    SPEECH_VERSION,
    PREPROCESSING_VERSION,
)

DEFAULT_MANIFEST = Path(f"data/speech/{SPEECH_VERSION}/manifests/train.jsonl")
DEFAULT_OUTPUT = Path("data/reports/log_mel_statistics.json")
DEFAULT_PLOT_DIR = Path("data/reports/log_mel_plots")

# Histogram parameters.
#
# The lower bound is fixed by the log-energy floor.
# The upper bound is deliberately above the maximum observed in the
# current clean training dataset. Values outside the range are counted
# separately so future dataset changes do not silently go unnoticed.
HISTOGRAM_BINS = 200
HISTOGRAM_MIN = math.log(LOG_EPSILON)
HISTOGRAM_MAX = 12.0


def load_manifest(path: Path) -> list[dict]:
    records: list[dict] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}"
                ) from exc

    return records


def analyze_log_mel_features(
    manifest_path: Path,
    limit: int | None = None,
) -> dict:
    records = load_manifest(manifest_path)

    if limit is not None:
        records = records[:limit]

    if not records:
        raise ValueError(
            f"No manifest records found in {manifest_path}"
        )

    total_frames = 0
    total_files = 0

    sum_per_bin = torch.zeros(
        N_MELS,
        dtype=torch.float64,
    )

    sum_sq_per_bin = torch.zeros(
        N_MELS,
        dtype=torch.float64,
    )

    min_per_bin = torch.full(
        (N_MELS,),
        float("inf"),
        dtype=torch.float64,
    )

    max_per_bin = torch.full(
        (N_MELS,),
        float("-inf"),
        dtype=torch.float64,
    )

    floor_count_per_bin = torch.zeros(
        N_MELS,
        dtype=torch.int64,
    )
    

    histogram_counts = torch.zeros(
        HISTOGRAM_BINS,
        dtype=torch.int64,
    )

    histogram_underflow = 0
    histogram_overflow = 0

    # log_floor = math.log(LOG_EPSILON)

    log_floor = (
        torch.log(
            torch.tensor(
                LOG_EPSILON,
                dtype=torch.float32,
            )
        )
        .item()
    )

    for index, record in enumerate(records, start=1):
        audio_path_text = record.get("audio_path")

        if not audio_path_text:
            raise ValueError(
                f"Manifest record {index} is missing audio_path"
            )

        audio_path = Path(audio_path_text)

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        waveform = load_waveform(audio_path)

        log_mel = compute_log_mel_spectrogram(
            waveform
        )

        if log_mel.shape[0] != N_MELS:
            raise ValueError(
                f"{audio_path}: expected {N_MELS} Mel bins, "
                f"got shape {tuple(log_mel.shape)}"
            )

        if not torch.isfinite(log_mel).all():
            raise ValueError(
                f"{audio_path}: log-Mel features contain "
                "NaN or Inf"
            )

        features = log_mel.to(torch.float64)

        frame_count = features.shape[1]

        sum_per_bin += features.sum(dim=1)

        sum_sq_per_bin += (
            features * features
        ).sum(dim=1)

        min_per_bin = torch.minimum(
            min_per_bin,
            features.min(dim=1).values,
        )

        max_per_bin = torch.maximum(
            max_per_bin,
            features.max(dim=1).values,
        )

        floor_count_per_bin += (
            features <= log_floor
        ).sum(dim=1)

        flat_features = features.flatten()

        histogram_underflow += int(
            (flat_features < HISTOGRAM_MIN)
            .sum()
            .item()
        )

        histogram_overflow += int(
            (flat_features > HISTOGRAM_MAX)
            .sum()
            .item()
        )

        in_range = flat_features[
            (flat_features >= HISTOGRAM_MIN)
            & (flat_features <= HISTOGRAM_MAX)
        ]

        if in_range.numel() > 0:
            histogram_counts += torch.histc(
                in_range.to(torch.float32),
                bins=HISTOGRAM_BINS,
                min=HISTOGRAM_MIN,
                max=HISTOGRAM_MAX,
            ).to(torch.int64)

        total_frames += frame_count
        total_files += 1

        if (
            index % 250 == 0
            or index == len(records)
        ):
            print(
                f"Processed {index}/{len(records)} files "
                f"({total_frames} frames)"
            )

    mean_per_bin = (
        sum_per_bin / total_frames
    )

    variance_per_bin = (
        sum_sq_per_bin / total_frames
        - mean_per_bin * mean_per_bin
    )

    # Small negative values can occur because of
    # floating-point roundoff when evaluating
    # E[x^2] - E[x]^2.
    variance_per_bin = torch.clamp(
        variance_per_bin,
        min=0.0,
    )

    std_per_bin = torch.sqrt(
        variance_per_bin
    )

    if torch.any(std_per_bin == 0.0):
        zero_bins = torch.nonzero(
            std_per_bin == 0.0,
            as_tuple=False,
        ).flatten()

        raise ValueError(
            "One or more Mel bins have zero "
            "standard deviation: "
            f"{zero_bins.tolist()}"
        )

    inv_std_per_bin = (
        1.0 / std_per_bin
    )

    floor_fraction_per_bin = (
        floor_count_per_bin.to(torch.float64)
        / total_frames
    )

    histogram_edges = torch.linspace(
        HISTOGRAM_MIN,
        HISTOGRAM_MAX,
        HISTOGRAM_BINS + 1,
        dtype=torch.float64,
    )

    result = {
        "source_manifest": str(manifest_path),
        "files_processed": total_files,
        "frames_processed": total_frames,
        "preprocessing": {
            "sample_rate": SAMPLE_RATE,
            "win_length": WIN_LENGTH,
            "hop_length": HOP_LENGTH,
            "n_fft": N_FFT,
            "n_mels": N_MELS,
            "f_min": F_MIN,
            "f_max": F_MAX,
            "log_type": "natural",
            "log_epsilon": LOG_EPSILON,
            "log_floor": log_floor,
        },
        "mean": mean_per_bin.tolist(),
        "std": std_per_bin.tolist(),
        "inv_std": inv_std_per_bin.tolist(),
        "min": min_per_bin.tolist(),
        "max": max_per_bin.tolist(),
        "floor_count": (
            floor_count_per_bin.tolist()
        ),
        "floor_fraction": (
            floor_fraction_per_bin.tolist()
        ),
        "histogram": {
            "bin_count": HISTOGRAM_BINS,
            "min": HISTOGRAM_MIN,
            "max": HISTOGRAM_MAX,
            "edges": histogram_edges.tolist(),
            "counts": histogram_counts.tolist(),
            "underflow_count": (
                histogram_underflow
            ),
            "overflow_count": (
                histogram_overflow
            ),
        },
    }

    return result


def print_summary(result: dict) -> None:
    means = torch.tensor(
        result["mean"]
    )

    stds = torch.tensor(
        result["std"]
    )

    mins = torch.tensor(
        result["min"]
    )

    maxs = torch.tensor(
        result["max"]
    )

    floor_fractions = torch.tensor(
        result["floor_fraction"]
    )

    print()
    print("[log-Mel feature statistics]")
    print(
        f"files:  "
        f"{result['files_processed']}"
    )
    print(
        f"frames: "
        f"{result['frames_processed']}"
    )
    print()

    print(
        "mean range: "
        f"{means.min().item():.4f} to "
        f"{means.max().item():.4f}"
    )

    print(
        "std range:  "
        f"{stds.min().item():.4f} to "
        f"{stds.max().item():.4f}"
    )

    print(
        "min range:  "
        f"{mins.min().item():.4f} to "
        f"{mins.max().item():.4f}"
    )

    print(
        "max range:  "
        f"{maxs.min().item():.4f} to "
        f"{maxs.max().item():.4f}"
    )

    print(
        "floor fraction range: "
        f"{floor_fractions.min().item():.4%} to "
        f"{floor_fractions.max().item():.4%}"
    )

    histogram = result["histogram"]

    print(
        "histogram underflow: "
        f"{histogram['underflow_count']}"
    )

    print(
        "histogram overflow:  "
        f"{histogram['overflow_count']}"
    )

    print()
    print("Per-Mel-bin statistics:")
    print()

    print(
        f"{'bin':>3} "
        f"{'mean':>10} "
        f"{'std':>10} "
        f"{'min':>10} "
        f"{'max':>10} "
        f"{'floor %':>10}"
    )

    for index in range(N_MELS):
        print(
            f"{index:3d} "
            f"{result['mean'][index]:10.4f} "
            f"{result['std'][index]:10.4f} "
            f"{result['min'][index]:10.4f} "
            f"{result['max'][index]:10.4f} "
            f"{100.0 * result['floor_fraction'][index]:9.3f}%"
        )


def save_mean_plot(
    result: dict,
    plot_dir: Path,
) -> None:
    mel_bins = list(range(N_MELS))

    plt.figure(figsize=(10, 5))
    plt.plot(
        mel_bins,
        result["mean"],
        marker="o",
    )

    plt.xlabel("Mel bin")
    plt.ylabel("Mean log-Mel value")
    plt.title(
        "Mean log-Mel value by Mel bin"
    )
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        plot_dir / "log_mel_mean.png",
        dpi=150,
    )

    plt.close()


def save_std_plot(
    result: dict,
    plot_dir: Path,
) -> None:
    mel_bins = list(range(N_MELS))

    plt.figure(figsize=(10, 5))
    plt.plot(
        mel_bins,
        result["std"],
        marker="o",
    )

    plt.xlabel("Mel bin")
    plt.ylabel("Standard deviation")
    plt.title(
        "Log-Mel standard deviation by Mel bin"
    )
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        plot_dir / "log_mel_std.png",
        dpi=150,
    )

    plt.close()


def save_min_max_plot(
    result: dict,
    plot_dir: Path,
) -> None:
    mel_bins = list(range(N_MELS))

    plt.figure(figsize=(10, 5))

    plt.plot(
        mel_bins,
        result["min"],
        marker="o",
        label="Minimum",
    )

    plt.plot(
        mel_bins,
        result["max"],
        marker="o",
        label="Maximum",
    )

    plt.xlabel("Mel bin")
    plt.ylabel("Log-Mel value")
    plt.title(
        "Log-Mel minimum and maximum by Mel bin"
    )
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        plot_dir / "log_mel_min_max.png",
        dpi=150,
    )

    plt.close()


def save_floor_fraction_plot(
    result: dict,
    plot_dir: Path,
) -> None:
    mel_bins = list(range(N_MELS))

    floor_percent = [
        value * 100.0
        for value in result["floor_fraction"]
    ]

    plt.figure(figsize=(10, 5))

    plt.bar(
        mel_bins,
        floor_percent,
    )

    plt.xlabel("Mel bin")
    plt.ylabel("Frames at log floor (%)")
    plt.title(
        "Log-floor occurrence by Mel bin"
    )
    plt.tight_layout()

    plt.savefig(
        plot_dir / "log_mel_floor_fraction.png",
        dpi=150,
    )

    plt.close()


def save_histogram_plot(
    result: dict,
    plot_dir: Path,
) -> None:
    histogram = result["histogram"]

    edges = histogram["edges"]
    counts = histogram["counts"]

    centers = [
        (edges[index] + edges[index + 1]) / 2.0
        for index in range(len(counts))
    ]

    widths = [
        edges[index + 1] - edges[index]
        for index in range(len(counts))
    ]

    plt.figure(figsize=(10, 5))

    plt.bar(
        centers,
        counts,
        width=widths,
    )

    plt.xlabel("Log-Mel value")
    plt.ylabel("Count")
    plt.title(
        "Overall log-Mel feature distribution"
    )
    plt.tight_layout()

    plt.savefig(
        plot_dir / "log_mel_histogram.png",
        dpi=150,
    )

    plt.close()


def save_plots(
    result: dict,
    plot_dir: Path,
) -> None:
    plot_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_mean_plot(
        result,
        plot_dir,
    )

    save_std_plot(
        result,
        plot_dir,
    )

    save_min_max_plot(
        result,
        plot_dir,
    )

    save_floor_fraction_plot(
        result,
        plot_dir,
    )

    save_histogram_plot(
        result,
        plot_dir,
    )

    print(
        f"Wrote plots to {plot_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute per-Mel-bin log-Mel statistics "
            "from a speech manifest."
        )
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=(
            "Manifest to analyze. Defaults to the "
            "training manifest."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=(
            "JSON file for the resulting statistics."
        ),
    )

    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=DEFAULT_PLOT_DIR,
        help=(
            "Directory where analysis plots are saved."
        ),
    )

    parser.add_argument(
        "--no-plots",
        action="store_true",
        help=(
            "Do not generate analysis plots."
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Analyze only the first N files."
        ),
    )

    args = parser.parse_args()

    if (
        args.limit is not None
        and args.limit <= 0
    ):
        parser.error(
            "--limit must be greater than zero"
        )

    result = analyze_log_mel_features(
        manifest_path=args.manifest,
        limit=args.limit,
    )

    print_summary(result)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            indent=2,
        )
        file.write("\n")

    print()
    print(
        f"Wrote statistics to {args.output}"
    )

    if not args.no_plots:
        save_plots(
            result,
            args.plot_dir,
        )


if __name__ == "__main__":
    main()