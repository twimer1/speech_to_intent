from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from speech_to_intent.speech.voices import VOICES_BY_SPLIT
from speech_to_intent.config.data_versions import (
    SPEECH_DATASET_NAME,
)

EXPECTED_SAMPLE_RATE = 16000
EXPECTED_CHANNELS = 1
EXPECTED_SUBTYPE = "PCM_16"
MIN_DURATION_S = 1.0
WARN_DURATION_S = 6.0
MAX_DURATION_S = 6.5
CLIPPING_THRESHOLD = 0.999


@dataclass
class ValidationReport:
    split: str
    manifest_records: int = 0
    valid_audio_files: int = 0
    missing_audio_files: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    durations: list[float] = field(default_factory=list)
    voice_counts: Counter = field(default_factory=Counter)
    manifest_ids: set[str] = field(default_factory=set)
    audio_paths: set[str] = field(default_factory=set)
    audio_hashes: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def load_manifest(path: Path) -> list[dict]:
    records = []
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_split(
    manifest_path: Path,
    split: str,
    limit: int | None = None,
) -> ValidationReport:
    report = ValidationReport(split=split)
    records = load_manifest(manifest_path)
    if limit is not None:
        records = records[:limit]
    report.manifest_records = len(records)
    allowed_voices = set(VOICES_BY_SPLIT[split])

    for record_index, record in enumerate(records):
        manifest_id = record.get("manifest_id")
        audio_path_text = record.get("audio_path")
        voice = record.get("voice")

        if not manifest_id:
            report.errors.append(f"record {record_index}: missing manifest_id")
            continue

        if manifest_id in report.manifest_ids:
            report.errors.append(f"duplicate manifest_id: {manifest_id}")
        report.manifest_ids.add(manifest_id)

        if record.get("split") != split:
            report.errors.append(
                f"{manifest_id}: manifest split {record.get('split')!r} "
                f"does not match expected split {split!r}"
            )

        if voice not in allowed_voices:
            report.errors.append(
                f"{manifest_id}: voice {voice!r} is not allowed for split "
                f"{split!r}; allowed={sorted(allowed_voices)}"
            )
        else:
            report.voice_counts[voice] += 1

        if not audio_path_text:
            report.errors.append(f"{manifest_id}: missing audio_path")
            continue

        if audio_path_text in report.audio_paths:
            report.errors.append(f"duplicate audio_path: {audio_path_text}")
        report.audio_paths.add(audio_path_text)

        audio_path = Path(audio_path_text)
        if not audio_path.is_file():
            report.missing_audio_files += 1
            report.errors.append(f"{manifest_id}: missing audio file {audio_path}")
            continue

        try:
            info = sf.info(audio_path)
            audio, sample_rate = sf.read(
                audio_path,
                dtype="float32",
                always_2d=False,
            )
        except Exception as exc:
            report.errors.append(
                f"{manifest_id}: cannot decode {audio_path}: {exc}"
            )
            continue

        if info.samplerate != EXPECTED_SAMPLE_RATE:
            report.errors.append(
                f"{manifest_id}: sample_rate={info.samplerate}, "
                f"expected={EXPECTED_SAMPLE_RATE}"
            )

        if info.channels != EXPECTED_CHANNELS:
            report.errors.append(
                f"{manifest_id}: channels={info.channels}, "
                f"expected={EXPECTED_CHANNELS}"
            )

        if info.subtype != EXPECTED_SUBTYPE:
            report.errors.append(
                f"{manifest_id}: subtype={info.subtype}, "
                f"expected={EXPECTED_SUBTYPE}"
            )

        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1:
            report.errors.append(
                f"{manifest_id}: decoded audio is not mono 1-D, shape={audio.shape}"
            )
            continue

        if audio.size == 0:
            report.errors.append(f"{manifest_id}: audio is empty")
            continue

        if not np.isfinite(audio).all():
            report.errors.append(f"{manifest_id}: audio contains NaN or Inf")
            continue

        duration_s = audio.size / sample_rate
        report.durations.append(duration_s)

        if duration_s < MIN_DURATION_S:
            report.warnings.append(
                f"{manifest_id}: duration {duration_s:.3f}s "
                f"is below {MIN_DURATION_S:.1f}s"
            )

        if duration_s > MAX_DURATION_S:
            report.errors.append(
                f"{manifest_id}: duration {duration_s:.3f}s "
                f"exceeds {MAX_DURATION_S:.1f}s"
            )
        elif duration_s > WARN_DURATION_S:
            report.warnings.append(
                f"{manifest_id}: duration {duration_s:.3f}s "
                f"exceeds expected {WARN_DURATION_S:.1f}s"
            )

        peak = float(np.max(np.abs(audio)))
        if peak >= CLIPPING_THRESHOLD:
            report.warnings.append(
                f"{manifest_id}: peak amplitude {peak:.6f} is near clipping"
            )

        report.audio_hashes[audio_path_text] = _sha256_file(audio_path)
        report.valid_audio_files += 1

    return report


def find_cross_split_duplicates(reports: list[ValidationReport]) -> list[str]:
    errors = []
    path_owner = {}
    hash_owner = {}

    for report in reports:
        for path in report.audio_paths:
            if path in path_owner:
                errors.append(
                    f"audio path appears in multiple splits: {path} "
                    f"({path_owner[path]} and {report.split})"
                )
            else:
                path_owner[path] = report.split

        for path, digest in report.audio_hashes.items():
            if digest in hash_owner:
                other_split, other_path = hash_owner[digest]
                if other_split != report.split:
                    errors.append(
                        "identical WAV content across splits: "
                        f"{other_path} ({other_split}) and "
                        f"{path} ({report.split})"
                    )
            else:
                hash_owner[digest] = (report.split, path)

    return errors


def print_report(report: ValidationReport) -> None:
    print(f"\n[{report.split}]")
    print(f"manifest records:  {report.manifest_records}")
    print(f"valid audio files: {report.valid_audio_files}")
    print(f"missing files:     {report.missing_audio_files}")
    print(f"voice counts:      {dict(report.voice_counts)}")

    if report.durations:
        avg = sum(report.durations) / len(report.durations)
        print(
            "duration min/avg/max: "
            f"{min(report.durations):.3f} / {avg:.3f} / "
            f"{max(report.durations):.3f} s"
        )

    if report.warnings:
        print(f"warnings:          {len(report.warnings)}")
        for warning in report.warnings[:20]:
            print(f"  WARNING: {warning}")

    if report.errors:
        print(f"errors:            {len(report.errors)}")
        for error in report.errors[:20]:
            print(f"  ERROR: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate generated speech WAV files."
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("data/speech") / SPEECH_DATASET_NAME / "manifests",
    )
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test", "all"),
        default="all",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Validate only the first N manifest records in each selected split.",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than zero")

    splits = (
        ("train", "validation", "test")
        if args.split == "all"
        else (args.split,)
    )

    reports = []
    for split in splits:
        manifest_path = args.manifest_dir / f"{split}.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        report = validate_split(manifest_path, split, limit=args.limit)
        reports.append(report)
        print_report(report)

    cross_split_errors = find_cross_split_duplicates(reports)
    if cross_split_errors:
        print("\n[cross-split]")
        for error in cross_split_errors:
            print(f"  ERROR: {error}")

    error_count = sum(len(r.errors) for r in reports) + len(cross_split_errors)
    warning_count = sum(len(r.warnings) for r in reports)

    print("\n[summary]")
    print(f"errors:   {error_count}")
    print(f"warnings: {warning_count}")

    if error_count:
        raise SystemExit(1)

    print("Speech validation PASSED.")


if __name__ == "__main__":
    main()
