from __future__ import annotations

import json
from pathlib import Path


SPLITS = (
    "train",
    "validation",
    "test",
)


def migrate_manifest(
    repository_root: Path,
    split: str,
) -> None:
    manifest_path = (
        repository_root
        / "data"
        / "speech"
        / "v1"
        / "manifests"
        / f"{split}.jsonl"
    )

    records = []

    with manifest_path.open(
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

            record = json.loads(
                line
            )

            old_path = Path(
                record["audio_path"]
            )

            #
            # Expected legacy form:
            #
            # data/speech/train/<file>.wav
            #
            expected_prefix = Path(
                "data"
            ) / "speech" / split

            try:
                relative_audio_path = (
                    old_path.relative_to(
                        expected_prefix
                    )
                )
            except ValueError as error:
                raise ValueError(
                    f"{manifest_path}, line {line_number}: "
                    f"unexpected audio_path: "
                    f"{record['audio_path']!r}"
                ) from error

            new_path = (
                Path("data")
                / "speech"
                / "v1"
                / split
                / relative_audio_path
            )

            record["audio_path"] = (
                new_path.as_posix()
            )

            records.append(
                record
            )

    #
    # Verify all new paths before overwriting the manifest.
    #
    for record in records:
        absolute_audio_path = (
            repository_root
            / record["audio_path"]
        )

        if not absolute_audio_path.is_file():
            raise FileNotFoundError(
                f"Audio file not found after migration: "
                f"{absolute_audio_path}"
            )

    backup_path = (
        manifest_path.with_suffix(
            ".jsonl.bak"
        )
    )

    if backup_path.exists():
        raise FileExistsError(
            f"Backup already exists: {backup_path}"
        )

    manifest_path.replace(
        backup_path
    )

    with manifest_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for record in records:
            json.dump(
                record,
                file,
                ensure_ascii=False,
            )

            file.write(
                "\n"
            )

    print(
        f"{split:<12}"
        f"records={len(records):<6} "
        f"updated"
    )


def main() -> None:
    repository_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    print(
        "Migrating speech V1 manifest paths"
    )
    print(
        "=" * 60
    )

    for split in SPLITS:
        migrate_manifest(
            repository_root=repository_root,
            split=split,
        )

    print()
    print(
        "Migration complete."
    )
    print(
        "Backup manifests were retained as *.jsonl.bak."
    )


if __name__ == "__main__":
    main()