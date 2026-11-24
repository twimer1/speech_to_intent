from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from speech_to_intent.speech.kokoro_tts import (
    NATIVE_SAMPLE_RATE,
    TARGET_SAMPLE_RATE,
    KokoroSynthesizer,
    resample_audio,
)
from speech_to_intent.config.data_versions import (
    SPEECH_DATASET_NAME,
)

DEFAULT_KOKORO_DIR = Path("src/speech_to_intent/data/models/kokoro")
DATA_VERSION = "v1"
DEFAULT_MANIFEST_DIR = Path("data/speech") / SPEECH_DATASET_NAME / "manifests"


def load_manifest(path: Path) -> list[dict]:
    records: list[dict] = []

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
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


def validate_record(record: dict, split: str) -> None:
    required = ("manifest_id", "split", "tts_text", "voice", "audio_path")
    missing = [key for key in required if not record.get(key)]

    if missing:
        raise ValueError(
            f"Manifest record is missing required fields {missing}: {record}"
        )

    if record["split"] != split:
        raise ValueError(
            f"Expected split {split!r}, got {record['split']!r} "
            f"for manifest_id={record['manifest_id']}"
        )


def audio_metrics(audio: np.ndarray) -> tuple[float, float]:
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(np.square(audio))))
    return peak, rms


def generate_split(
    *,
    split: str,
    manifest_path: Path,
    synthesizer: KokoroSynthesizer,
    limit: int | None,
    overwrite: bool,
) -> None:
    records = load_manifest(manifest_path)

    if limit is not None:
        records = records[:limit]

    if not records:
        raise ValueError(f"No records found in {manifest_path}")

    print(f"Generating {len(records)} {split} clips from {manifest_path}")

    durations: list[float] = []

    for index, record in enumerate(records, start=1):
        validate_record(record, split)

        output_path = Path(record["audio_path"])
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.exists() and not overwrite:
            print(
                f"[{index:03d}/{len(records):03d}] SKIP "
                f"{record['manifest_id']} (already exists)"
            )
            continue

        print(
            f"[{index:03d}/{len(records):03d}] "
            f"{record['voice']}: {record['tts_text']}"
        )

        start = time.perf_counter()
        result = synthesizer.synthesize(
            text=record["tts_text"],
            voice=record["voice"],
        )

        audio_16k = resample_audio(
            result.audio_24k,
            source_rate=NATIVE_SAMPLE_RATE,
            target_rate=TARGET_SAMPLE_RATE,
        )

        sf.write(
            output_path,
            audio_16k,
            TARGET_SAMPLE_RATE,
            subtype="PCM_16",
        )

        elapsed = time.perf_counter() - start
        duration_s = len(audio_16k) / TARGET_SAMPLE_RATE
        peak, rms = audio_metrics(audio_16k)
        durations.append(duration_s)

        print(
            f"    duration={duration_s:.3f}s "
            f"peak={peak:.4f} rms={rms:.4f} "
            f"synthesis={elapsed:.2f}s"
        )

    if durations:
        print(
            "Generated duration min/avg/max: "
            f"{min(durations):.2f} / "
            f"{sum(durations) / len(durations):.2f} / "
            f"{max(durations):.2f} s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate speech WAV files from a version-selected speech manifest."
    )
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test"),
        default="train",
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=DEFAULT_MANIFEST_DIR,
    )
    parser.add_argument(
        "--kokoro-dir",
        type=Path,
        default=DEFAULT_KOKORO_DIR,
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Generate only the first N manifest records.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite WAV files that already exist.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="PyTorch device used for Kokoro inference.",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than zero")

    manifest_path = args.manifest_dir / f"{args.split}.jsonl"

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    synthesizer = KokoroSynthesizer(
        kokoro_dir=args.kokoro_dir,
        device=args.device,
    )

    generate_split(
        split=args.split,
        manifest_path=manifest_path,
        synthesizer=synthesizer,
        limit=args.limit,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
