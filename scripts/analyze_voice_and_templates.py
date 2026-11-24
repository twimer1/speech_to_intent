from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import tkinter as tk
from tkinter import filedialog


MIN_CROSS_VOICE_SAMPLES = 2


NUMBER_WORDS = (
    "zero|one|two|three|four|five|six|seven|eight|nine|"
    "ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    "seventeen|eighteen|nineteen|twenty|thirty|forty|"
    "fifty|sixty|seventy|eighty|ninety|hundred|thousand"
)


def select_validation_predictions_file() -> Path | None:
    """
    Select validation_predictions.json using a GUI file picker.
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
        title="Select validation_predictions.json",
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


def load_predictions(
    file_path: Path,
) -> list[dict]:
    """
    Load validation prediction records.
    """

    with file_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if not isinstance(
        data,
        list,
    ):
        raise ValueError(
            "Expected validation_predictions.json "
            "to contain a list."
        )

    if not data:
        raise ValueError(
            "Prediction file contains no records."
        )

    required_fields = {
        "source_text",
        "voice",
        "true_intent",
        "predicted_intent",
        "correct",
        "confidence",
    }

    for index, record in enumerate(
        data
    ):
        missing = (
            required_fields
            - set(record)
        )

        if missing:
            raise ValueError(
                f"Record {index} is missing fields: "
                f"{sorted(missing)}"
            )

    return data


def normalize_whitespace(
    text: str,
) -> str:
    return " ".join(
        text.split()
    )


def normalize_phrase_pattern(
    text: str,
) -> str:
    """
    Convert a generated command phrase into a rough
    linguistic/template pattern.

    Semantic slot values are replaced while the surrounding
    command wording is retained.

    This is intentionally an analysis heuristic. It does not
    affect training data or model inputs.
    """

    text = text.lower().strip()

    text = text.replace(
        "–",
        "-",
    )

    text = text.replace(
        "—",
        "-",
    )

    #
    # Normalize common abbreviations first.
    #
    text = re.sub(
        r"\ba\s+g\s+c\b",
        "agc",
        text,
    )

    text = re.sub(
        r"\bd\s+b\b",
        "db",
        text,
    )

    text = re.sub(
        r"\bk\s+hz\b",
        "khz",
        text,
    )

    #
    # Channel/input identifiers.
    #
    text = re.sub(
        rf"\b(channel|input)\s+"
        rf"(?:[1-4]|one|two|three|four)\b",
        r"\1 {channel}",
        text,
    )

    #
    # Feature names.
    #
    text = re.sub(
        r"\bautomatic gain control\b",
        "{feature}",
        text,
    )

    text = re.sub(
        r"\bagc\b",
        "{feature}",
        text,
    )

    text = re.sub(
        r"\bnoise suppression\b",
        "{feature}",
        text,
    )

    text = re.sub(
        r"\bnoise reduction\b",
        "{feature}",
        text,
    )

    text = re.sub(
        r"\bcompress(?:ion|or)\b",
        "{feature}",
        text,
    )

    #
    # Filter type.
    #
    text = re.sub(
        r"\bhigh[\s-]*pass\b",
        "{filter_type}",
        text,
    )

    text = re.sub(
        r"\blow[\s-]*pass\b",
        "{filter_type}",
        text,
    )

    #
    # Power-mode values.
    #
    text = re.sub(
        r"\bhigh performance\b",
        "{power_mode}",
        text,
    )

    text = re.sub(
        r"\bperformance\b",
        "{power_mode}",
        text,
    )

    text = re.sub(
        r"\blow power\b",
        "{power_mode}",
        text,
    )

    text = re.sub(
        r"\bstandard\b",
        "{power_mode}",
        text,
    )

    #
    # Numeric frequency values.
    #
    text = re.sub(
        r"\b[+-]?\d+(?:\.\d+)?\s*khz\b",
        "{frequency}",
        text,
    )

    text = re.sub(
        r"\b[+-]?\d+(?:\.\d+)?\s*hz\b",
        "{frequency}",
        text,
    )

    text = re.sub(
        rf"\b(?:{NUMBER_WORDS})(?:[\s-]+"
        rf"(?:{NUMBER_WORDS}))*\s+kilohertz\b",
        "{frequency}",
        text,
    )

    text = re.sub(
        rf"\b(?:{NUMBER_WORDS})(?:[\s-]+"
        rf"(?:{NUMBER_WORDS}))*\s+hertz\b",
        "{frequency}",
        text,
    )

    #
    # dB values.
    #
    text = re.sub(
        r"\b(?:positive|negative|plus|minus)\s+"
        rf"(?:{NUMBER_WORDS})(?:[\s-]+"
        rf"(?:{NUMBER_WORDS}))*\s+decibels?\b",
        "{value} decibels",
        text,
    )

    text = re.sub(
        rf"\b(?:{NUMBER_WORDS})(?:[\s-]+"
        rf"(?:{NUMBER_WORDS}))*\s+decibels?\b",
        "{value} decibels",
        text,
    )

    text = re.sub(
        r"(?<!\w)[+-]?\d+(?:\.\d+)?\s*db\b",
        "{value} db",
        text,
    )

    #
    # Remaining bare numeric values.
    #
    text = re.sub(
        r"(?<!\w)[+-]?\d+(?:\.\d+)?(?!\w)",
        "{number}",
        text,
    )

    #
    # Remove punctuation that is not useful for grouping.
    #
    text = re.sub(
        r"[?.!,;:]",
        "",
        text,
    )

    return normalize_whitespace(
        text
    )


def safe_ratio(
    numerator: int,
    denominator: int,
) -> float | None:
    if denominator == 0:
        return None

    return numerator / denominator


def percentage_string(
    value: float | None,
) -> str:
    if value is None:
        return "N/A"

    return f"{value * 100:.1f}%"


def most_common_wrong_prediction(
    records: list[dict],
) -> tuple[str | None, int]:
    wrong_predictions = Counter(
        record["predicted_intent"]
        for record in records
        if not record["correct"]
    )

    if not wrong_predictions:
        return None, 0

    intent, count = (
        wrong_predictions.most_common(
            1
        )[0]
    )

    return intent, count


def summarize_records(
    records: list[dict],
) -> dict:
    total = len(
        records
    )

    correct = sum(
        1
        for record in records
        if record["correct"]
    )

    mean_confidence = (
        sum(
            float(
                record["confidence"]
            )
            for record in records
        )
        / total
    )

    top_error, top_error_count = (
        most_common_wrong_prediction(
            records
        )
    )

    return {
        "samples": total,
        "correct": correct,
        "accuracy": safe_ratio(
            correct,
            total,
        ),
        "mean_confidence": (
            mean_confidence
        ),
        "top_error_prediction": (
            top_error
        ),
        "top_error_count": (
            top_error_count
        ),
    }


def analyze_by_voice(
    records: list[dict],
) -> list[dict]:
    groups = defaultdict(
        list
    )

    for record in records:
        groups[
            record["voice"]
        ].append(
            record
        )

    rows = []

    for voice in sorted(
        groups
    ):
        summary = summarize_records(
            groups[voice]
        )

        rows.append(
            {
                "voice": voice,
                **summary,
            }
        )

    return rows


def analyze_by_intent_and_voice(
    records: list[dict],
) -> list[dict]:
    groups = defaultdict(
        list
    )

    for record in records:
        key = (
            record["true_intent"],
            record["voice"],
        )

        groups[key].append(
            record
        )

    rows = []

    for (
        intent,
        voice,
    ) in sorted(
        groups
    ):
        summary = summarize_records(
            groups[
                (
                    intent,
                    voice,
                )
            ]
        )

        rows.append(
            {
                "intent": intent,
                "voice": voice,
                **summary,
            }
        )

    return rows


def add_phrase_patterns(
    records: list[dict],
) -> list[dict]:
    result = []

    for record in records:
        updated = dict(
            record
        )

        updated[
            "phrase_pattern"
        ] = normalize_phrase_pattern(
            record["source_text"]
        )

        result.append(
            updated
        )

    return result


def analyze_templates(
    records: list[dict],
) -> list[dict]:
    """
    Summarize each true-intent / phrase-pattern / voice group.
    """

    groups = defaultdict(
        list
    )

    for record in records:
        key = (
            record["true_intent"],
            record["phrase_pattern"],
            record["voice"],
        )

        groups[key].append(
            record
        )

    rows = []

    for (
        intent,
        phrase_pattern,
        voice,
    ) in sorted(
        groups
    ):
        group_records = groups[
            (
                intent,
                phrase_pattern,
                voice,
            )
        ]

        summary = summarize_records(
            group_records
        )

        rows.append(
            {
                "intent": intent,
                "phrase_pattern": (
                    phrase_pattern
                ),
                "voice": voice,
                **summary,
            }
        )

    return rows


def analyze_cross_voice_templates(
    template_rows: list[dict],
) -> list[dict]:
    """
    Compare the same intent/template pattern across voices.

    Only patterns with sufficient samples for at least two
    voices are included.
    """

    groups = defaultdict(
        dict
    )

    for row in template_rows:
        key = (
            row["intent"],
            row["phrase_pattern"],
        )

        groups[key][
            row["voice"]
        ] = row

    output = []

    for (
        intent,
        phrase_pattern,
    ), voice_rows in sorted(
        groups.items()
    ):
        eligible = {
            voice: row
            for voice, row in voice_rows.items()
            if (
                row["samples"]
                >= MIN_CROSS_VOICE_SAMPLES
            )
        }

        if len(
            eligible
        ) < 2:
            continue

        ordered = sorted(
            eligible.items()
        )

        voice_a, row_a = (
            ordered[0]
        )

        voice_b, row_b = (
            ordered[1]
        )

        accuracy_a = row_a[
            "accuracy"
        ]

        accuracy_b = row_b[
            "accuracy"
        ]

        accuracy_gap = (
            accuracy_a
            - accuracy_b
        )

        output.append(
            {
                "intent": intent,
                "phrase_pattern": (
                    phrase_pattern
                ),
                "voice_a": voice_a,
                "voice_a_samples": (
                    row_a["samples"]
                ),
                "voice_a_accuracy": (
                    accuracy_a
                ),
                "voice_b": voice_b,
                "voice_b_samples": (
                    row_b["samples"]
                ),
                "voice_b_accuracy": (
                    accuracy_b
                ),
                "accuracy_gap_a_minus_b": (
                    accuracy_gap
                ),
                "absolute_accuracy_gap": (
                    abs(
                        accuracy_gap
                    )
                ),
            }
        )

    output.sort(
        key=lambda row: (
            row[
                "absolute_accuracy_gap"
            ]
        ),
        reverse=True,
    )

    return output


def write_csv(
    output_path: Path,
    rows: list[dict],
) -> None:
    if not rows:
        print(
            f"No rows generated for "
            f"{output_path.name}"
        )
        return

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
    data: dict,
) -> None:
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


def print_voice_summary(
    rows: list[dict],
) -> None:
    print()
    print(
        "VOICE SUMMARY"
    )
    print(
        "=" * 70
    )

    for row in rows:
        print(
            f"{row['voice']:<16}"
            f"samples={row['samples']:>5}  "
            f"accuracy="
            f"{percentage_string(row['accuracy']):>7}  "
            f"mean_confidence="
            f"{percentage_string(row['mean_confidence']):>7}"
        )


def print_intent_voice_summary(
    rows: list[dict],
) -> None:
    print()
    print(
        "INTENT / VOICE SUMMARY"
    )
    print(
        "=" * 100
    )

    print(
        f"{'Intent':<22}"
        f"{'Voice':<14}"
        f"{'N':>6}"
        f"{'Accuracy':>12}"
        f"{'Confidence':>13}"
        f"  {'Top error'}"
    )

    print(
        "-" * 100
    )

    for row in rows:
        top_error = (
            row[
                "top_error_prediction"
            ]
            or "-"
        )

        print(
            f"{row['intent']:<22}"
            f"{row['voice']:<14}"
            f"{row['samples']:>6}"
            f"{percentage_string(row['accuracy']):>12}"
            f"{percentage_string(row['mean_confidence']):>13}"
            f"  {top_error}"
        )


def print_cross_voice_summary(
    rows: list[dict],
    limit: int = 20,
) -> None:
    print()
    print(
        "LARGEST SAME-TEMPLATE VOICE GAPS"
    )
    print(
        "=" * 120
    )

    if not rows:
        print(
            "No template patterns had enough "
            "samples for cross-voice comparison."
        )
        return

    for row in rows[
        :limit
    ]:
        print()
        print(
            f"{row['intent']} | "
            f"{row['phrase_pattern']}"
        )

        print(
            f"  {row['voice_a']}: "
            f"{row['voice_a_samples']} samples, "
            f"{percentage_string(row['voice_a_accuracy'])}"
        )

        print(
            f"  {row['voice_b']}: "
            f"{row['voice_b_samples']} samples, "
            f"{percentage_string(row['voice_b_accuracy'])}"
        )

        print(
            f"  absolute gap: "
            f"{percentage_string(row['absolute_accuracy_gap'])}"
        )


def main() -> None:
    predictions_path = (
        select_validation_predictions_file()
    )

    if predictions_path is None:
        print(
            "No file selected."
        )
        return

    records = load_predictions(
        predictions_path
    )

    records_with_patterns = (
        add_phrase_patterns(
            records
        )
    )

    voice_rows = analyze_by_voice(
        records_with_patterns
    )

    intent_voice_rows = (
        analyze_by_intent_and_voice(
            records_with_patterns
        )
    )

    template_rows = (
        analyze_templates(
            records_with_patterns
        )
    )

    cross_voice_rows = (
        analyze_cross_voice_templates(
            template_rows
        )
    )

    output_directory = (
        predictions_path.parent
    )

    voice_csv = (
        output_directory
        / "voice_performance.csv"
    )

    intent_voice_csv = (
        output_directory
        / "intent_voice_performance.csv"
    )

    template_csv = (
        output_directory
        / "phrase_pattern_voice_performance.csv"
    )

    cross_voice_csv = (
        output_directory
        / "cross_voice_phrase_comparison.csv"
    )

    analysis_json = (
        output_directory
        / "voice_template_analysis.json"
    )

    write_csv(
        voice_csv,
        voice_rows,
    )

    write_csv(
        intent_voice_csv,
        intent_voice_rows,
    )

    write_csv(
        template_csv,
        template_rows,
    )

    write_csv(
        cross_voice_csv,
        cross_voice_rows,
    )

    write_json(
        analysis_json,
        {
            "source_file": (
                predictions_path.name
            ),
            "minimum_cross_voice_samples": (
                MIN_CROSS_VOICE_SAMPLES
            ),
            "voice_performance": (
                voice_rows
            ),
            "intent_voice_performance": (
                intent_voice_rows
            ),
            "phrase_pattern_voice_performance": (
                template_rows
            ),
            "cross_voice_phrase_comparison": (
                cross_voice_rows
            ),
        },
    )

    print_voice_summary(
        voice_rows
    )

    print_intent_voice_summary(
        intent_voice_rows
    )

    print_cross_voice_summary(
        cross_voice_rows
    )

    print()
    print(
        f"Saved: {voice_csv}"
    )
    print(
        f"Saved: {intent_voice_csv}"
    )
    print(
        f"Saved: {template_csv}"
    )
    print(
        f"Saved: {cross_voice_csv}"
    )
    print(
        f"Saved: {analysis_json}"
    )


if __name__ == "__main__":
    main()