"""Visualize speech_to_intent training history and intent confusion matrices.

Usage (from repository root):
  python scripts/visualize_training.py --history models/runs/RUN_ID/history.json
  python scripts/visualize_training.py --history models/runs/RUN_ID/history.json --epochs 7 15
  python scripts/visualize_training.py --history models/runs/RUN_ID/history.json --epochs 7 15 --output-dir plots

Requirements: matplotlib (pip install matplotlib if not installed).
The tool reads JSON only, never imports torch or modifies training artifacts.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PARAMETERS = (
    "channel", "gain_db", "direction", "amount_db", "filter_type",
    "cutoff_hz", "feature", "threshold_db", "power_mode",
    "query_target", "reset_scope",
)


def has_command_metrics(epochs: list[dict]) -> bool:
    return all(
        "complete_command_accuracy" in e[split]
        for e in epochs for split in ("training", "validation")
    )


def available_parameter_metrics(epochs: list[dict]) -> list[str]:
    return [name for name in PARAMETERS if all(
        name in e[split].get("parameter_accuracy", {})
        for e in epochs for split in ("training", "validation")
    )]


def accuracy_percent(metrics: dict, name: str) -> float:
    value = metrics.get("parameter_accuracy", {}).get(name)
    return float("nan") if value is None else 100.0 * value

INTENTS = [
    "SET_GAIN", "ADJUST_GAIN", "SET_FILTER", "DISABLE_FILTER",
    "ENABLE_FEATURE", "DISABLE_FEATURE", "SET_THRESHOLD", "SET_POWER_MODE",
    "QUERY_STATUS", "RESET_CONFIGURATION", "UNKNOWN",
]


def load_history(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    entries = data["epochs"]
    if not entries:
        raise ValueError("History has no epochs")
    for record in entries:
        if not all(key in record for key in ("epoch", "training", "validation")):
            raise ValueError("Invalid history epoch record")
    return sorted(entries, key=lambda e: e["epoch"])


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"Created: {path}")


def plot_overview(epochs: list[dict], out: Path) -> None:
    x = [e["epoch"] for e in epochs]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for ax, metric, name in [
        (axes[0, 0], "total_loss", "Total loss"),
        (axes[0, 1], "intent_loss", "Intent cross-entropy loss"),
        (axes[1, 0], "intent_accuracy", "Intent accuracy"),
    ]:
        scale = 100 if metric == "intent_accuracy" else 1
        ax.plot(x, [e["training"][metric] * scale for e in epochs], marker="o", ms=3, label="Training")
        ax.plot(x, [e["validation"][metric] * scale for e in epochs], marker="o", ms=3, label="Validation")
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)" if scale == 100 else "Loss")
        ax.grid(alpha=0.25)
        ax.legend()
    ax = axes[1, 1]
    ax.plot(x, [e["validation"]["total_loss"] for e in epochs], marker="o", ms=3)
    best_loss = min(epochs, key=lambda e: e["validation"]["total_loss"])
    best_acc = max(epochs, key=lambda e: e["validation"]["intent_accuracy"])
    ax.axvline(best_loss["epoch"], ls="--", label=f"Lowest loss: epoch {best_loss['epoch']}")
    ax.axvline(best_acc["epoch"], ls=":", label=f"Highest accuracy: epoch {best_acc['epoch']}")
    ax.set_title("Checkpoint selection: validation total loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation total loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.suptitle("Speech-to-intent training overview", fontsize=15)
    save_figure(fig, out / "01_training_overview.png")


def plot_command_accuracy(epochs: list[dict], out: Path) -> None:
    if not has_command_metrics(epochs):
        print("Skipping command-accuracy plot (not recorded in this history).")
        return
    x = [e["epoch"] for e in epochs]
    fig, ax = plt.subplots(figsize=(11, 6))
    for split, linestyle in [("training", "-"), ("validation", "--")]:
        for metric, label in [("intent_accuracy", "Intent"),
                              ("complete_command_accuracy", "Complete command")]:
            ax.plot(x, [100 * e[split][metric] for e in epochs], marker="o", ms=3,
                    ls=linestyle, label=f"{split.title()} — {label}")
    best_loss = min(epochs, key=lambda e: e["validation"]["total_loss"])["epoch"]
    best_command = max(epochs, key=lambda e: e["validation"]["complete_command_accuracy"])["epoch"]
    ax.axvline(best_loss, alpha=0.55, ls=":", label=f"Lowest loss: {best_loss}")
    ax.axvline(best_command, alpha=0.55, ls="-.", label=f"Best command accuracy: {best_command}")
    ax.set(xlabel="Epoch", ylabel="Accuracy (%)", title="Intent vs complete-command accuracy")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25)
    ax.legend(ncol=2)
    save_figure(fig, out / "06_command_accuracy.png")


def plot_parameter_accuracy(epochs: list[dict], out: Path) -> None:
    keys = available_parameter_metrics(epochs)
    if not keys:
        print("Skipping parameter-accuracy plots (not recorded in this history).")
        return
    x = [e["epoch"] for e in epochs]
    fig, axes = plt.subplots(4, 3, figsize=(15, 13), constrained_layout=True)
    for ax, name in zip(axes.flat, keys):
        for split in ("training", "validation"):
            ax.plot(x, [accuracy_percent(e[split], name) for e in epochs],
                    marker=".", label=split.title())
        ax.set(xlabel="Epoch", ylabel="Active-sample accuracy (%)",
               title=name.replace("_", " ").title())
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)
    for ax in list(axes.flat)[len(keys):]:
        ax.set_visible(False)
    axes[0, 0].legend()
    fig.suptitle("Per-parameter accuracy on applicable samples (gaps = no active samples)", fontsize=14)
    save_figure(fig, out / "07_parameter_accuracy_curves.png")


def plot_parameter_accuracy_comparison(epochs: list[dict], chosen: list[int], out: Path) -> None:
    keys = available_parameter_metrics(epochs)
    if not keys:
        return
    by_epoch = {e["epoch"]: e for e in epochs}
    fig, ax = plt.subplots(figsize=(12, 7))
    positions = np.arange(len(keys))
    width = 0.8 / len(chosen)
    for i, epoch in enumerate(chosen):
        values = [accuracy_percent(by_epoch[epoch]["validation"], name) for name in keys]
        ax.bar(positions + (i - (len(chosen)-1)/2)*width, values,
               width=width, label=f"Epoch {epoch}")
    ax.set_xticks(positions, [name.replace("_", " ") for name in keys], rotation=45, ha="right")
    ax.set(xlabel="Parameter", ylabel="Validation accuracy (%)",
           title="Parameter accuracy by epoch (active samples only)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    save_figure(fig, out / "08_parameter_accuracy_comparison.png")


def plot_parameter_curves(epochs: list[dict], out: Path) -> None:
    keys = [key for key in epochs[0]["validation"] if key.endswith("_loss") and key not in ("total_loss", "intent_loss")]
    x = [e["epoch"] for e in epochs]
    fig, axes = plt.subplots(4, 3, figsize=(15, 13), constrained_layout=True)
    for ax, key in zip(axes.flat, keys):
        ax.plot(x, [e["training"][key] for e in epochs], label="Training")
        ax.plot(x, [e["validation"][key] for e in epochs], label="Validation")
        ax.set_title(key.removesuffix("_loss").replace("_", " ").title())
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-entropy")
        ax.grid(alpha=0.25)
    for ax in list(axes.flat)[len(keys):]:
        ax.set_visible(False)
    axes[0, 0].legend()
    fig.suptitle("Individual parameter-head losses (not parameter accuracy)", fontsize=15)
    save_figure(fig, out / "02_parameter_loss_curves.png")


def plot_epoch_comparison(epochs: list[dict], chosen: list[int], out: Path) -> None:
    by_epoch = {e["epoch"]: e for e in epochs}
    if any(e not in by_epoch for e in chosen):
        raise ValueError(f"Requested epoch not in history: {chosen}; available={sorted(by_epoch)}")
    keys = [key for key in epochs[0]["validation"] if key.endswith("_loss") and key != "total_loss"]
    labels = [key.removesuffix("_loss").replace("_", " ") for key in keys]
    fig, ax = plt.subplots(figsize=(12, 7))
    positions = np.arange(len(keys))
    width = 0.8 / len(chosen)
    for i, epoch in enumerate(chosen):
        values = [by_epoch[epoch]["validation"][key] for key in keys]
        ax.bar(positions + (i - (len(chosen) - 1) / 2) * width, values, width=width, label=f"Epoch {epoch}")
    ax.set_xticks(positions, labels, rotation=45, ha="right")
    ax.set_ylabel("Validation cross-entropy loss")
    ax.set_title("Validation loss components by epoch (unweighted head values)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    save_figure(fig, out / "03_epoch_loss_comparison.png")


def plot_intent_recall(epochs: list[dict], chosen: list[int], out: Path) -> None:
    by_epoch = {e["epoch"]: e for e in epochs}
    fig, ax = plt.subplots(figsize=(13, 7))
    positions = np.arange(len(INTENTS))
    width = 0.8 / len(chosen)
    for i, epoch in enumerate(chosen):
        matrix = np.asarray(by_epoch[epoch]["validation"]["intent_confusion_matrix"], dtype=float)
        recall = 100 * np.diag(matrix) / np.maximum(matrix.sum(axis=1), 1)
        ax.bar(positions + (i - (len(chosen) - 1) / 2) * width, recall, width=width, label=f"Epoch {epoch}")
    ax.set_xticks(positions, INTENTS, rotation=50, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Recall / per-intent accuracy (%)")
    ax.set_title("Per-intent validation recall")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    save_figure(fig, out / "04_per_intent_comparison.png")


def plot_confusion(epochs: list[dict], chosen: list[int], out: Path) -> None:
    by_epoch = {e["epoch"]: e for e in epochs}
    for epoch in chosen:
        matrix = np.asarray(by_epoch[epoch]["validation"]["intent_confusion_matrix"], dtype=float)
        normalized = 100 * matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(11, 9))
        im = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(len(INTENTS)), INTENTS, rotation=60, ha="right")
        ax.set_yticks(range(len(INTENTS)), INTENTS)
        ax.set_xlabel("Predicted intent")
        ax.set_ylabel("Actual intent")
        ax.set_title(f"Validation confusion matrix, epoch {epoch} (% of actual intent)")
        for row in range(len(INTENTS)):
            for col in range(len(INTENTS)):
                val = normalized[row, col]
                if val >= 5:
                    ax.text(col, row, f"{val:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if val >= 55 else "black")
        fig.colorbar(im, ax=ax, label="Row percentage")
        save_figure(fig, out / f"05_confusion_epoch_{epoch}.png")


def export_csv(epochs: list[dict], out: Path) -> None:
    # Stable, explicit scalar columns plus optional per-head accuracy and counts.
    fields = list(dict.fromkeys(
        key for e in epochs for split in ("training", "validation")
        for key, value in e[split].items() if isinstance(value, (int, float))
    ))
    params = available_parameter_metrics(epochs)
    extra = [f"{name}_{suffix}" for name in params
             for suffix in ("accuracy", "correct", "total")]
    path = out / "epoch_metrics.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch"] + [f"{split}_{name}" for split in ("training", "validation")
                    for name in fields + extra])
        for e in epochs:
            row = [e["epoch"]]
            for split in ("training", "validation"):
                metrics = e[split]
                row.extend(metrics.get(name, "") for name in fields)
                for name in params:
                    for suffix in ("accuracy", "correct", "total"):
                        val = metrics.get(f"parameter_{suffix}", {}).get(name)
                        row.append("" if val is None else val)
            writer.writerow(row)
    print(f"Created: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--history", type=Path, required=True, help="Path to training history.json")
    parser.add_argument("--epochs", type=int, nargs="+", default=None, help="Epochs to compare; default is best-loss and best-accuracy epochs")
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: <history directory>/plots")
    args = parser.parse_args()
    epochs = load_history(args.history)
    output_dir = args.output_dir or (args.history.parent / "plots")
    output_dir.mkdir(parents=True, exist_ok=True)
    lowest = min(epochs, key=lambda e: e["validation"]["total_loss"])
    highest = max(epochs, key=lambda e: e["validation"]["intent_accuracy"])
    chosen = list(dict.fromkeys(args.epochs or [lowest["epoch"], highest["epoch"]]))
    print(f"Minimum validation total loss: epoch {lowest['epoch']} ({lowest['validation']['total_loss']:.4f})")
    print(f"Maximum validation intent accuracy: epoch {highest['epoch']} ({highest['validation']['intent_accuracy']:.2%})")
    plot_overview(epochs, output_dir)
    plot_parameter_curves(epochs, output_dir)
    plot_command_accuracy(epochs, output_dir)
    plot_parameter_accuracy(epochs, output_dir)
    plot_parameter_accuracy_comparison(epochs, chosen, output_dir)
    plot_epoch_comparison(epochs, chosen, output_dir)
    plot_intent_recall(epochs, chosen, output_dir)
    plot_confusion(epochs, chosen, output_dir)
    export_csv(epochs, output_dir)
    if has_command_metrics(epochs):
        best_cmd = max(epochs, key=lambda e: e["validation"]["complete_command_accuracy"])
        print(f"Maximum validation complete-command accuracy: epoch {best_cmd['epoch']} "
              f"({best_cmd['validation']['complete_command_accuracy']:.2%})")
    print("Note: parameter accuracies exclude inactive targets. Per-intent recall derives from confusion matrices.")


if __name__ == "__main__":
    main()
