from __future__ import annotations

import csv
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import torch
from torch.utils.data import DataLoader

from speech_to_intent.models.transformer.model import (
    SpeechToIntentTransformer,
)
from speech_to_intent.config.intent_names import (
    INTENT_NAMES,
)
from speech_to_intent.training.train import (
    load_normalization,
)
from speech_to_intent.training.training_data_bridge import (
    SpeechToIntentDataset,
    collate_training_batch,
)


def select_run_directory() -> Path | None:
    root = tk.Tk()
    root.withdraw()

    repository_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    runs_directory = (
        repository_root
        / "models"
        / "runs"
    )

    selected = filedialog.askdirectory(
        title="Select training run",
        initialdir=runs_directory,
    )

    root.destroy()

    if not selected:
        return None

    return Path(selected)


def load_json(
    path: Path,
) -> dict:
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def load_jsonl(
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
                records.append(
                    json.loads(line)
                )
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line "
                    f"{line_number} of {path}"
                ) from error

    return records


def resolve_repository_path(
    repository_root: Path,
    path_value: str,
) -> Path:
    path = Path(path_value)

    if not path.is_absolute():
        path = (
            repository_root
            / path
        )

    return path.resolve()


def build_model(
    model_config: dict,
) -> SpeechToIntentTransformer:
    return SpeechToIntentTransformer(
        **model_config
    )


def load_model_checkpoint(
    model: SpeechToIntentTransformer,
    checkpoint_path: Path,
) -> int:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return int(
        checkpoint[
            "completed_epoch"
        ]
    )


def get_top_predictions(
    logits: torch.Tensor,
    count: int = 2,
) -> list[tuple[int, float]]:
    probabilities = torch.softmax(
        logits,
        dim=-1,
    )

    values, indices = torch.topk(
        probabilities,
        k=count,
        dim=-1,
    )

    return [
        (
            int(index),
            float(value),
        )
        for index, value in zip(
            indices[0],
            values[0],
        )
    ]


def analyze_validation_predictions(
    repository_root: Path,
    run_directory: Path,
) -> list[dict]:
    run_metadata = load_json(
        run_directory
        / "run.json"
    )

    validation_manifest_path = (
        resolve_repository_path(
            repository_root,
            run_metadata[
                "dataset"
            ][
                "validation_manifest"
            ],
        )
    )

    normalization_path = (
        resolve_repository_path(
            repository_root,
            run_metadata[
                "preprocessing"
            ][
                "normalization_file"
            ],
        )
    )

    checkpoint_path = (
        run_directory
        / "checkpoints"
        / "best.pt"
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Best checkpoint not found: "
            f"{checkpoint_path}"
        )

    manifest_records = load_jsonl(
        validation_manifest_path
    )

    mean, inv_std = load_normalization(
        normalization_path
    )

    dataset = SpeechToIntentDataset(
        manifest_path=validation_manifest_path,
        repository_root=repository_root,
        normalization_mean=mean,
        normalization_inv_std=inv_std,
    )

    if len(dataset) != len(
        manifest_records
    ):
        raise ValueError(
            "Validation dataset size does not match "
            "validation manifest size"
        )

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_training_batch,
    )

    model = build_model(
        run_metadata["model"]
    )

    completed_epoch = (
        load_model_checkpoint(
            model=model,
            checkpoint_path=checkpoint_path,
        )
    )

    print(
        f"Loaded best checkpoint from "
        f"epoch {completed_epoch}"
    )

    rows = []

    with torch.no_grad():
        for index, batch in enumerate(
            dataloader
        ):
            output = model(
                features=batch.model_inputs.features,
                lengths=batch.model_inputs.lengths,
                valid_mask=batch.model_inputs.valid_mask,
            )

            # print(output)
            # print(vars(output))

            top_predictions = (
                get_top_predictions(
                    output.intent,
                    count=2,
                )
            )

            predicted_index = (
                top_predictions[0][0]
            )

            predicted_confidence = (
                top_predictions[0][1]
            )

            second_index = (
                top_predictions[1][0]
            )

            second_confidence = (
                top_predictions[1][1]
            )

            true_index = int(
                batch.targets.intent[
                    0
                ].item()
            )

            record = (
                manifest_records[index]
            )

            rows.append(
                {
                    "manifest_id": (
                        record.get(
                            "manifest_id"
                        )
                    ),
                    "source_text": (
                        record.get(
                            "source_text"
                        )
                    ),
                    "tts_text": (
                        record.get(
                            "tts_text"
                        )
                    ),
                    "audio_path": (
                        record.get(
                            "audio_path"
                        )
                    ),
                    "voice": (
                        record.get(
                            "voice"
                        )
                    ),
                    "true_intent": (
                        INTENT_NAMES[
                            true_index
                        ]
                    ),
                    "predicted_intent": (
                        INTENT_NAMES[
                            predicted_index
                        ]
                    ),
                    "correct": (
                        predicted_index
                        == true_index
                    ),
                    "confidence": (
                        predicted_confidence
                    ),
                    "second_prediction": (
                        INTENT_NAMES[
                            second_index
                        ]
                    ),
                    "second_confidence": (
                        second_confidence
                    ),
                }
            )

    return rows


def write_csv(
    output_path: Path,
    rows: list[dict],
) -> None:
    if not rows:
        raise ValueError(
            "No prediction rows were generated"
        )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            rows
        )


def write_json(
    output_path: Path,
    rows: list[dict],
) -> None:
    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            rows,
            file,
            indent=2,
        )

        file.write(
            "\n"
        )


def print_summary(
    rows: list[dict],
) -> None:
    total = len(
        rows
    )

    correct = sum(
        1
        for row in rows
        if row["correct"]
    )

    print()
    print(
        f"Validation samples: {total}"
    )

    print(
        f"Correct predictions: {correct}"
    )

    print(
        f"Intent accuracy: "
        f"{correct / total * 100:.1f}%"
    )


def main() -> None:
    run_directory = (
        select_run_directory()
    )

    if run_directory is None:
        print(
            "No run selected."
        )
        return

    repository_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    rows = (
        analyze_validation_predictions(
            repository_root=repository_root,
            run_directory=run_directory,
        )
    )

    csv_path = (
        run_directory
        / "validation_predictions.csv"
    )

    json_path = (
        run_directory
        / "validation_predictions.json"
    )

    write_csv(
        output_path=csv_path,
        rows=rows,
    )

    write_json(
        output_path=json_path,
        rows=rows,
    )

    print_summary(
        rows
    )

    print(
        f"Saved: {csv_path}"
    )

    print(
        f"Saved: {json_path}"
    )


if __name__ == "__main__":
    main()