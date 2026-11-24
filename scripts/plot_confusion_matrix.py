from pathlib import Path
import json
import tkinter as tk
from tkinter import filedialog

import matplotlib.pyplot as plt
import numpy as np


def select_confusion_matrix_file() -> Path | None:
    """
    Open a GUI file picker and return the selected JSON file.
    """

    root = tk.Tk()
    root.withdraw()

    file_path = filedialog.askopenfilename(
        title="Select validation confusion matrix",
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


def load_confusion_matrix(
    file_path: Path,
) -> tuple[
    np.ndarray,
    list[str],
    int,
    float,
]:
    """
    Load confusion-matrix data from a run-tracking JSON file.
    """

    with file_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    matrix = np.asarray(
        data["matrix"],
        dtype=np.int64,
    )

    intent_names = data[
        "intent_names"
    ]

    epoch = int(
        data["epoch"]
    )

    overall_accuracy = float(
        data["overall_intent_accuracy"]
    )

    if matrix.shape != (
        len(intent_names),
        len(intent_names),
    ):
        raise ValueError(
            "Confusion matrix dimensions do not match "
            "the number of intent names"
        )

    return (
        matrix,
        intent_names,
        epoch,
        overall_accuracy,
    )


def normalize_rows(
    matrix: np.ndarray,
) -> np.ndarray:
    """
    Convert each row to fractions of its true-class total.
    """

    row_totals = matrix.sum(
        axis=1,
        keepdims=True,
    )

    normalized = np.zeros(
        matrix.shape,
        dtype=np.float64,
    )

    np.divide(
        matrix,
        row_totals,
        out=normalized,
        where=row_totals != 0,
    )

    return normalized


def plot_matrix(
    matrix: np.ndarray,
    intent_names: list[str],
    title: str,
    output_path: Path,
    *,
    normalized: bool,
) -> None:
    """
    Plot and save one confusion-matrix heatmap.
    """

    figure, axis = plt.subplots(
        figsize=(12, 10),
    )

    image = axis.imshow(
        matrix,
        aspect="auto",
    )

    figure.colorbar(
        image,
        ax=axis,
    )

    axis.set_xticks(
        range(len(intent_names))
    )

    axis.set_yticks(
        range(len(intent_names))
    )

    axis.set_xticklabels(
        intent_names,
        rotation=45,
        ha="right",
    )

    axis.set_yticklabels(
        intent_names
    )

    axis.set_xlabel(
        "Predicted intent"
    )

    axis.set_ylabel(
        "True intent"
    )

    axis.set_title(
        title
    )

    for row in range(
        matrix.shape[0]
    ):
        for column in range(
            matrix.shape[1]
        ):
            value = matrix[
                row,
                column,
            ]

            if normalized:
                label = (
                    f"{value * 100:.1f}%"
                )
            else:
                label = str(
                    int(value)
                )

            axis.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                fontsize=8,
            )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )


def select_confusion_matrix_file() -> Path | None:
    """
    Open a GUI file picker and return the selected JSON file.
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
        title="Select validation confusion matrix",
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


def main():
    file_path = select_confusion_matrix_file()

    if file_path is None:
        print(
            "No file selected."
        )
        return

    (
        matrix,
        intent_names,
        epoch,
        overall_accuracy,
    ) = load_confusion_matrix(
        file_path
    )

    normalized_matrix = (
        normalize_rows(
            matrix
        )
    )

    output_directory = (
        file_path.parent
    )

    counts_path = (
        output_directory
        / "validation_confusion_matrix_counts.png"
    )

    normalized_path = (
        output_directory
        / "validation_confusion_matrix_normalized.png"
    )

    title_suffix = (
        f"Epoch {epoch} | "
        f"Intent accuracy "
        f"{overall_accuracy * 100:.1f}%"
    )

    plot_matrix(
        matrix=matrix,
        intent_names=intent_names,
        title=(
            "Validation Confusion Matrix - Counts\n"
            f"{title_suffix}"
        ),
        output_path=counts_path,
        normalized=False,
    )

    plot_matrix(
        matrix=normalized_matrix,
        intent_names=intent_names,
        title=(
            "Validation Confusion Matrix - "
            "Row Normalized\n"
            f"{title_suffix}"
        ),
        output_path=normalized_path,
        normalized=True,
    )

    print(
        f"Saved: {counts_path}"
    )

    print(
        f"Saved: {normalized_path}"
    )

    plt.show()


if __name__ == "__main__":
    main()