from __future__ import annotations

import csv
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import numpy as np

from speech_to_intent.config.intent_names import (
    INTENT_NAMES,
)


def select_history_file() -> Path | None:
    """
    Open a GUI file picker starting in models/runs.
    """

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

    file_path = filedialog.askopenfilename(
        title="Select training history.json",
        initialdir=runs_directory,
        filetypes=[
            (
                "JSON files",
                "*.json",
            ),
            (
                "All files",
                "*.*",
            ),
        ],
    )

    root.destroy()

    if not file_path:
        return None

    return Path(file_path)


def load_history(
    file_path: Path,
) -> dict:
    """
    Load and perform basic validation of history.json.
    """

    with file_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if "epochs" not in data:
        raise ValueError(
            "Selected JSON does not contain an 'epochs' field. "
            "Please select history.json."
        )

    if not data["epochs"]:
        raise ValueError(
            "Training history contains no epochs."
        )

    return data


def safe_ratio(
    numerator: int,
    denominator: int,
) -> float | None:
    """
    Divide safely.

    Returns None when the denominator is zero.
    """

    if denominator == 0:
        return None

    return numerator / denominator


def top_confusions(
    matrix: np.ndarray,
    true_index: int,
    count: int = 2,
) -> list[tuple[int, int]]:
    """
    Return the largest incorrect prediction targets for one
    true intent.

    The diagonal entry is excluded.
    """

    row = matrix[
        true_index
    ].copy()

    row[
        true_index
    ] = -1

    ordered_indices = np.argsort(
        row
    )[::-1]

    results: list[
        tuple[int, int]
    ] = []

    for predicted_index in ordered_indices:
        confusion_count = int(
            row[predicted_index]
        )

        if confusion_count <= 0:
            continue

        results.append(
            (
                int(predicted_index),
                confusion_count,
            )
        )

        if len(results) == count:
            break

    return results


def analyze_matrix(
    matrix: np.ndarray,
) -> list[dict]:
    """
    Calculate per-intent metrics from a confusion matrix.

    Matrix orientation:

        rows    = true intent
        columns = predicted intent
    """

    expected_shape = (
        len(INTENT_NAMES),
        len(INTENT_NAMES),
    )

    if matrix.shape != expected_shape:
        raise ValueError(
            f"Expected confusion matrix shape "
            f"{expected_shape}, got {matrix.shape}"
        )

    row_totals = matrix.sum(
        axis=1
    )

    column_totals = matrix.sum(
        axis=0
    )

    results = []

    for index, intent_name in enumerate(
        INTENT_NAMES
    ):
        correct = int(
            matrix[index, index]
        )

        support = int(
            row_totals[index]
        )

        predicted_count = int(
            column_totals[index]
        )

        recall = safe_ratio(
            correct,
            support,
        )

        precision = safe_ratio(
            correct,
            predicted_count,
        )

        confusions = top_confusions(
            matrix=matrix,
            true_index=index,
            count=2,
        )

        first_confusion = (
            confusions[0]
            if len(confusions) >= 1
            else None
        )

        second_confusion = (
            confusions[1]
            if len(confusions) >= 2
            else None
        )

        results.append(
            {
                "intent": intent_name,
                "support": support,
                "correct": correct,
                "recall": recall,
                "precision": precision,
                "predicted_count": predicted_count,
                "top_confusion": (
                    None
                    if first_confusion is None
                    else INTENT_NAMES[
                        first_confusion[0]
                    ]
                ),
                "top_confusion_count": (
                    0
                    if first_confusion is None
                    else first_confusion[1]
                ),
                "second_confusion": (
                    None
                    if second_confusion is None
                    else INTENT_NAMES[
                        second_confusion[0]
                    ]
                ),
                "second_confusion_count": (
                    0
                    if second_confusion is None
                    else second_confusion[1]
                ),
            }
        )

    return results


def analyze_epoch(
    epoch_data: dict,
) -> list[dict]:
    """
    Analyze training and validation intent behavior for one
    epoch.
    """

    epoch_number = int(
        epoch_data["epoch"]
    )

    training = epoch_data[
        "training"
    ]

    validation = epoch_data[
        "validation"
    ]

    training_matrix = np.asarray(
        training[
            "intent_confusion_matrix"
        ],
        dtype=np.int64,
    )

    validation_matrix = np.asarray(
        validation[
            "intent_confusion_matrix"
        ],
        dtype=np.int64,
    )

    training_results = analyze_matrix(
        training_matrix
    )

    validation_results = analyze_matrix(
        validation_matrix
    )

    combined_results = []

    for training_result, validation_result in zip(
        training_results,
        validation_results,
    ):
        train_recall = training_result[
            "recall"
        ]

        validation_recall = validation_result[
            "recall"
        ]

        generalization_gap = None

        if (
            train_recall is not None
            and validation_recall is not None
        ):
            generalization_gap = (
                train_recall
                - validation_recall
            )

        combined_results.append(
            {
                "epoch": epoch_number,
                "intent": training_result[
                    "intent"
                ],
                "train_support": training_result[
                    "support"
                ],
                "validation_support": validation_result[
                    "support"
                ],
                "train_recall": train_recall,
                "validation_recall": validation_recall,
                "validation_precision": validation_result[
                    "precision"
                ],
                "validation_predicted_count": (
                    validation_result[
                        "predicted_count"
                    ]
                ),
                "generalization_gap": (
                    generalization_gap
                ),
                "top_confusion": validation_result[
                    "top_confusion"
                ],
                "top_confusion_count": (
                    validation_result[
                        "top_confusion_count"
                    ]
                ),
                "second_confusion": validation_result[
                    "second_confusion"
                ],
                "second_confusion_count": (
                    validation_result[
                        "second_confusion_count"
                    ]
                ),
            }
        )

    return combined_results


def find_best_epoch(
    history: dict,
) -> dict:
    """
    Return the epoch having the lowest validation total loss.
    """

    return min(
        history["epochs"],
        key=lambda epoch: (
            epoch["validation"]["total_loss"]
        ),
    )


def percentage_string(
    value: float | None,
) -> str:
    """
    Format a ratio as a percentage.
    """

    if value is None:
        return "N/A"

    return f"{value * 100:.1f}%"


def print_best_epoch_report(
    best_epoch: dict,
    results: list[dict],
) -> None:
    """
    Print a readable console report for the selected epoch.
    """

    epoch_number = best_epoch[
        "epoch"
    ]

    validation = best_epoch[
        "validation"
    ]

    print()
    print(
        "=" * 120
    )
    print(
        f"BEST VALIDATION-LOSS EPOCH: "
        f"{epoch_number}"
    )
    print(
        f"Validation total loss: "
        f"{validation['total_loss']:.4f}"
    )
    print(
        f"Validation intent accuracy: "
        f"{validation['intent_accuracy'] * 100:.1f}%"
    )
    print(
        "=" * 120
    )

    header = (
        f"{'Intent':<22}"
        f"{'Train N':>9}"
        f"{'Val N':>8}"
        f"{'Train Rec':>12}"
        f"{'Val Rec':>11}"
        f"{'Val Prec':>11}"
        f"{'Pred N':>9}"
        f"{'Gap':>10}"
        f"  {'Top confusion'}"
    )

    print(
        header
    )

    print(
        "-" * 120
    )

    for result in results:
        top_confusion = (
            result["top_confusion"]
            or "-"
        )

        top_count = (
            result[
                "top_confusion_count"
            ]
        )

        print(
            f"{result['intent']:<22}"
            f"{result['train_support']:>9}"
            f"{result['validation_support']:>8}"
            f"{percentage_string(result['train_recall']):>12}"
            f"{percentage_string(result['validation_recall']):>11}"
            f"{percentage_string(result['validation_precision']):>11}"
            f"{result['validation_predicted_count']:>9}"
            f"{percentage_string(result['generalization_gap']):>10}"
            f"  {top_confusion} ({top_count})"
        )

    print()


def write_epoch_csv(
    output_path: Path,
    rows: list[dict],
) -> None:
    """
    Write analysis rows to CSV.
    """

    fieldnames = [
        "epoch",
        "intent",
        "train_support",
        "validation_support",
        "train_recall",
        "validation_recall",
        "validation_precision",
        "validation_predicted_count",
        "generalization_gap",
        "top_confusion",
        "top_confusion_count",
        "second_confusion",
        "second_confusion_count",
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


def write_best_epoch_json(
    output_path: Path,
    best_epoch: dict,
    results: list[dict],
) -> None:
    """
    Write a machine-readable analysis of the best epoch.
    """

    data = {
        "epoch": int(
            best_epoch["epoch"]
        ),
        "selection_metric": (
            "validation_total_loss"
        ),
        "validation_total_loss": (
            best_epoch[
                "validation"
            ][
                "total_loss"
            ]
        ),
        "validation_intent_accuracy": (
            best_epoch[
                "validation"
            ][
                "intent_accuracy"
            ]
        ),
        "intents": results,
    }

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
        )

        file.write(
            "\n"
        )


def main() -> None:
    print(f"Test")
    history_path = (
        select_history_file()
    )

    if history_path is None:
        print(
            "No file selected."
        )
        return

    history = load_history(
        history_path
    )

    all_epoch_results = []

    for epoch_data in history[
        "epochs"
    ]:
        epoch_results = analyze_epoch(
            epoch_data
        )

        all_epoch_results.extend(
            epoch_results
        )

    best_epoch = find_best_epoch(
        history
    )

    best_epoch_results = analyze_epoch(
        best_epoch
    )

    output_directory = (
        history_path.parent
    )

    all_epochs_csv = (
        output_directory
        / "intent_performance_by_epoch.csv"
    )

    best_epoch_csv = (
        output_directory
        / "intent_performance_best_epoch.csv"
    )

    best_epoch_json = (
        output_directory
        / "intent_performance_best_epoch.json"
    )

    write_epoch_csv(
        output_path=all_epochs_csv,
        rows=all_epoch_results,
    )

    write_epoch_csv(
        output_path=best_epoch_csv,
        rows=best_epoch_results,
    )

    write_best_epoch_json(
        output_path=best_epoch_json,
        best_epoch=best_epoch,
        results=best_epoch_results,
    )

    print_best_epoch_report(
        best_epoch=best_epoch,
        results=best_epoch_results,
    )

    print(
        f"Saved: {all_epochs_csv}"
    )

    print(
        f"Saved: {best_epoch_csv}"
    )

    print(
        f"Saved: {best_epoch_json}"
    )


if __name__ == "__main__":
    main()