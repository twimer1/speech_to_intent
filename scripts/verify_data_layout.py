from __future__ import annotations

import json
from pathlib import Path
from collections import Counter

SPLITS = (
    "train",
    "validation",
    "test",
)


SEMANTIC_FIELDS = (
    "intent",
    "channel",
    "gain_db",
    "direction",
    "amount_db",
    "filter_type",
    "cutoff_hz",
    "feature",
    "threshold_db",
    "power_mode",
    "query_target",
    "reset_scope",
    "template_family",
)


def get_text_value(
    record: dict,
) -> str:
    """
    Return the source command text from either the canonical
    text record or the generated speech manifest record.
    """

    if "text" in record:
        return record["text"]

    if "source_text" in record:
        return record["source_text"]

    raise ValueError(
        "Record contains neither 'text' nor 'source_text'"
    )


def verify_text_speech_record_match(
    text_record: dict,
    speech_record: dict,
    *,
    split: str,
    record_index: int,
) -> None:
    """
    Verify that one speech-manifest record still corresponds
    to the canonical text record from which it was generated.
    """

    text_value = get_text_value(
        text_record
    )

    speech_text_value = get_text_value(
        speech_record
    )

    if text_value != speech_text_value:
        raise ValueError(
            f"{split}: text mismatch at record "
            f"{record_index}:\n"
            f"  text dataset:   {text_value!r}\n"
            f"  speech manifest:{speech_text_value!r}"
        )

    for field_name in SEMANTIC_FIELDS:
        #
        # Some generated manifests may intentionally omit
        # fields that are only needed in the canonical text
        # dataset. Only compare fields that exist in both.
        #
        if (
            field_name not in text_record
            or field_name not in speech_record
        ):
            continue

        text_field_value = (
            text_record[field_name]
        )

        speech_field_value = (
            speech_record[field_name]
        )

        if (
            text_field_value
            != speech_field_value
        ):
            raise ValueError(
                f"{split}: field mismatch at record "
                f"{record_index} for "
                f"'{field_name}':\n"
                f"  text dataset:    "
                f"{text_field_value!r}\n"
                f"  speech manifest: "
                f"{speech_field_value!r}"
            )

def require_directory(
    path: Path,
) -> None:
    if not path.is_dir():
        raise FileNotFoundError(
            f"Required directory not found: {path}"
        )


def require_file(
    path: Path,
) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


def count_jsonl_records(
    path: Path,
) -> int:
    count = 0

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
                json.loads(
                    line
                )
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path} "
                    f"at line {line_number}"
                ) from error

            count += 1

    return count


def count_wav_files(
    path: Path,
) -> int:
    return sum(
        1
        for file_path in path.rglob(
            "*.wav"
        )
        if file_path.is_file()
    )


def verify_speech_layout(
    repository_root: Path,
    version: str,
) -> None:
    speech_root = (
        repository_root
        / "data"
        / "speech"
        / version
    )

    manifest_root = (
        speech_root
        / "manifests"
    )

    require_directory(
        speech_root
    )

    require_directory(
        manifest_root
    )

    print()
    print(
        f"Speech layout: {version}"
    )
    print(
        "=" * 60
    )

    for split in SPLITS:
        split_directory = (
            speech_root
            / split
        )

        manifest_path = (
            manifest_root
            / f"{split}.jsonl"
        )

        require_directory(
            split_directory
        )

        require_file(
            manifest_path
        )

        record_count = (
            count_jsonl_records(
                manifest_path
            )
        )

        wav_count = (
            count_wav_files(
                split_directory
            )
        )

        print(
            f"{split:<12}"
            f"manifest records={record_count:<6} "
            f"wav files={wav_count:<6}"
        )

        if record_count != wav_count:
            print(
                f"  WARNING: manifest/WAV count "
                f"mismatch for {split}"
            )


def verify_preprocessing_layout(
    repository_root: Path,
    version: str,
) -> None:
    preprocessing_root = (
        repository_root
        / "data"
        / "preprocessing"
        / version
    )

    normalization_path = (
        preprocessing_root
        / "normalization.json"
    )

    reference_root = (
        preprocessing_root
        / "reference"
    )

    require_directory(
        preprocessing_root
    )

    require_file(
        normalization_path
    )

    require_directory(
        reference_root
    )

    print()
    print(
        f"Preprocessing layout: {version}"
    )
    print(
        "=" * 60
    )

    for split in SPLITS:
        split_directory = (
            reference_root
            / split
        )

        require_directory(
            split_directory
        )

        file_count = sum(
            1
            for file_path in split_directory.rglob(
                "*"
            )
            if file_path.is_file()
        )

        print(
            f"{split:<12}"
            f"reference files={file_count}"
        )

    with normalization_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        normalization = json.load(
            file
        )

    if not isinstance(
        normalization,
        dict,
    ):
        raise ValueError(
            "normalization.json must contain "
            "a JSON object"
        )

    print(
        f"normalization file: "
        f"{normalization_path}"
    )


def verify_text_layout(
    repository_root: Path,
    version: str,
) -> None:
    text_root = (
        repository_root
        / "data"
        / "text"
        / version
    )

    require_directory(
        text_root
    )

    print()
    print(
        f"Text layout: {version}"
    )
    print(
        "=" * 60
    )

    total_records = 0

    for split in SPLITS:
        manifest_path = (
            text_root
            / f"{split}.jsonl"
        )

        require_file(
            manifest_path
        )

        record_count = (
            count_jsonl_records(
                manifest_path
            )
        )

        total_records += (
            record_count
        )

        print(
            f"{split:<12}"
            f"records={record_count:<6}"
        )

    print(
        f"{'total':<12}"
        f"records={total_records:<6}"
    )


def verify_no_legacy_paths(
    repository_root: Path,
) -> None:
    legacy_paths = [
        (
            repository_root
            / "data"
            / "preprocessing"
            / "v1_normalization.json"
        ),
        (
            repository_root
            / "data"
            / "preprocessing"
            / "reference"
            / "v1"
        ),
    ]

    existing_legacy_paths = [
        path
        for path in legacy_paths
        if path.exists()
    ]

    print()
    print(
        "Legacy path check"
    )
    print(
        "=" * 60
    )

    if not existing_legacy_paths:
        print(
            "No known legacy V1 paths found."
        )
        return

    for path in existing_legacy_paths:
        print(
            f"WARNING: legacy path still exists: "
            f"{path}"
        )


def load_jsonl_records(
    path: Path,
) -> list[dict]:
    records = []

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
                record = json.loads(
                    line
                )
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path} "
                    f"at line {line_number}"
                ) from error

            if not isinstance(
                record,
                dict,
            ):
                raise ValueError(
                    f"Expected JSON object in {path} "
                    f"at line {line_number}"
                )

            records.append(
                record
            )

    return records


def verify_unique_field(
    records: list[dict],
    field_name: str,
    source_name: str,
) -> None:
    values = []

    for index, record in enumerate(
        records
    ):
        if field_name not in record:
            raise ValueError(
                f"{source_name} record {index} "
                f"is missing '{field_name}'"
            )

        values.append(
            record[field_name]
        )

    duplicates = [
        value
        for value, count in Counter(
            values
        ).items()
        if count > 1
    ]

    if duplicates:
        preview = duplicates[
            :10
        ]

        raise ValueError(
            f"{source_name} contains duplicate "
            f"'{field_name}' values: {preview}"
        )


def verify_manifest_relationships(
    repository_root: Path,
    version: str,
) -> None:
    text_root = (
        repository_root
        / "data"
        / "text"
        / version
    )

    speech_root = (
        repository_root
        / "data"
        / "speech"
        / version
    )

    manifest_root = (
        speech_root
        / "manifests"
    )

    print()
    print(
        f"Manifest relationship checks: {version}"
    )
    print(
        "=" * 60
    )

    for split in SPLITS:
        text_manifest_path = (
            text_root
            / f"{split}.jsonl"
        )

        speech_manifest_path = (
            manifest_root
            / f"{split}.jsonl"
        )

        text_records = (
            load_jsonl_records(
                text_manifest_path
            )
        )

        speech_records = (
            load_jsonl_records(
                speech_manifest_path
            )
        )

        if len(
            text_records
        ) != len(
            speech_records
        ):
            raise ValueError(
                f"{split}: text/speech record count "
                f"mismatch: "
                f"text={len(text_records)}, "
                f"speech={len(speech_records)}"
            )

        #
        # Speech records do have generated IDs, so verify
        # uniqueness within the speech manifest.
        #
        if (
            speech_records
            and "manifest_id"
            in speech_records[0]
        ):
            verify_unique_field(
                records=speech_records,
                field_name="manifest_id",
                source_name=f"speech {split}",
            )

        verify_unique_field(
            records=speech_records,
            field_name="audio_path",
            source_name=f"speech {split}",
        )

        #
        # Verify that the speech manifest still corresponds
        # exactly to the canonical text dataset in record
        # order.
        #
        for record_index, (
            text_record,
            speech_record,
        ) in enumerate(
            zip(
                text_records,
                speech_records,
            )
        ):
            verify_text_speech_record_match(
                text_record=text_record,
                speech_record=speech_record,
                split=split,
                record_index=record_index,
            )

        expected_audio_root = (
            speech_root
            / split
        ).resolve()

        missing_audio = []

        wrong_audio_root = []

        for record in speech_records:
            audio_path_value = (
                record["audio_path"]
            )

            audio_path = Path(
                audio_path_value
            )

            if not audio_path.is_absolute():
                audio_path = (
                    repository_root
                    / audio_path
                )

            audio_path = (
                audio_path.resolve()
            )

            if not audio_path.is_file():
                missing_audio.append(
                    str(
                        audio_path
                    )
                )

                continue

            try:
                audio_path.relative_to(
                    expected_audio_root
                )
            except ValueError:
                wrong_audio_root.append(
                    str(
                        audio_path
                    )
                )

        if missing_audio:
            raise FileNotFoundError(
                f"{split}: {len(missing_audio)} "
                f"manifest audio files were not found. "
                f"Examples: {missing_audio[:5]}"
            )

        if wrong_audio_root:
            raise ValueError(
                f"{split}: {len(wrong_audio_root)} "
                f"audio paths are outside "
                f"{expected_audio_root}. "
                f"Examples: {wrong_audio_root[:5]}"
            )

        print(
            f"{split:<12}"
            f"records={len(speech_records):<6} "
            f"text match=yes  "
            f"audio paths=valid"
        )

    print(
        "All text/speech records correspond."
    )

    print(
        "All speech manifest audio paths exist."
    )


def main() -> None:
    repository_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    version = "v1"

    print(
        f"Repository root: "
        f"{repository_root}"
    )

    verify_text_layout(
        repository_root=repository_root,
        version=version,
    )

    verify_speech_layout(
        repository_root=repository_root,
        version=version,
    )

    verify_preprocessing_layout(
        repository_root=repository_root,
        version=version,
    )

    verify_manifest_relationships(
        repository_root=repository_root,
        version=version,
    )

    verify_no_legacy_paths(
        repository_root=repository_root,
    )

    print()
    print(
        "Data layout verification complete."
    )


if __name__ == "__main__":
    main()