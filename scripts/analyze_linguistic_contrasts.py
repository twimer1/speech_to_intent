from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PAIR_DEFINITIONS = {
    "feature_enable_disable": {
        "intents": (
            "ENABLE_FEATURE",
            "DISABLE_FEATURE",
        ),
        "markers": {
            "ENABLE_FEATURE": [
                r"\benable\b",
                r"\bturn on\b",
                r"\bswitch on\b",
                r"\brunning\b",
                r"\bactivate\b",
            ],
            "DISABLE_FEATURE": [
                r"\bdisable\b",
                r"\bturn off\b",
                r"\bswitch off\b",
                r"\bdisabled\b",
                r"\bneeds to be off\b",
                r"\bno longer needs\b",
                r"\bdeactivate\b",
            ],
        },
        "object_markers": [
            r"\bautomatic gain control\b",
            r"\bA G C\b",
            r"\bAGC\b",
            r"\bnoise suppression\b",
            r"\bnoise reduction\b",
            r"\bcompression\b",
            r"\bcompressor\b",
        ],
    },
    "gain_set_adjust": {
        "intents": (
            "SET_GAIN",
            "ADJUST_GAIN",
        ),
        "markers": {
            "SET_GAIN": [
                r"\bset\b",
                r"\bconfigure\b",
                r"\bput\b",
                r"\bgive\b",
                r"\bneeds to be\b",
                r"\bshould be\b",
                r"\bat\b",
            ],
            "ADJUST_GAIN": [
                r"\badjust\b",
                r"\bincrease\b",
                r"\bdecrease\b",
                r"\braise\b",
                r"\blower\b",
                r"\badd\b",
                r"\btake off\b",
                r"\bmove up\b",
                r"\bmove down\b",
                r"\bup by\b",
                r"\bdown by\b",
            ],
        },
        "object_markers": [
            r"\bgain\b",
            r"\bdecibel\b",
            r"\bdecibels\b",
            r"\bdB\b",
            r"\bD B\b",
        ],
    },
}


@dataclass
class MarkerMatch:
    label: str
    matched_text: str
    token_index: int
    relative_position: float


def load_predictions(path: Path) -> list[dict[str, Any]]:
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(
            f"Expected a JSON list in {path}"
        )

    return data


def tokenize(text: str) -> list[str]:
    return re.findall(
        r"[A-Za-z0-9+\-]+",
        text,
    )


def find_pattern(
    text: str,
    patterns: list[str],
) -> MarkerMatch | None:
    """
    Find the earliest matching pattern in text.

    Returns the token position of the start of the match
    and its relative position within the utterance.
    """

    earliest: tuple[int, re.Match[str], str] | None = None

    for pattern in patterns:
        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE,
        )

        if match is None:
            continue

        if (
            earliest is None
            or match.start() < earliest[0]
        ):
            earliest = (
                match.start(),
                match,
                pattern,
            )

    if earliest is None:
        return None

    _, match, pattern = earliest

    prefix = text[: match.start()]
    token_index = len(
        tokenize(prefix)
    )

    tokens = tokenize(text)

    if len(tokens) <= 1:
        relative_position = 0.0
    else:
        relative_position = (
            token_index
            / (len(tokens) - 1)
        )

    return MarkerMatch(
        label=pattern,
        matched_text=match.group(0),
        token_index=token_index,
        relative_position=relative_position,
    )


def find_action_marker(
    text: str,
    pair_definition: dict[str, Any],
) -> MarkerMatch | None:
    candidates = []

    for intent, patterns in (
        pair_definition["markers"].items()
    ):
        match = find_pattern(
            text,
            patterns,
        )

        if match is None:
            continue

        candidates.append(
            (
                match.token_index,
                intent,
                match,
            )
        )

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: item[0]
    )

    _, intent, match = candidates[0]

    return MarkerMatch(
        label=intent,
        matched_text=match.matched_text,
        token_index=match.token_index,
        relative_position=match.relative_position,
    )


def find_object_marker(
    text: str,
    pair_definition: dict[str, Any],
) -> MarkerMatch | None:
    return find_pattern(
        text,
        pair_definition["object_markers"],
    )


def position_bin(
    relative_position: float | None,
) -> str:
    if relative_position is None:
        return "not_found"

    if relative_position < 1.0 / 3.0:
        return "early"

    if relative_position < 2.0 / 3.0:
        return "middle"

    return "late"


def normalize_text_for_pairing(
    text: str,
    pair_definition: dict[str, Any],
) -> str:
    """
    Produce a simplified phrase skeleton.

    Action words, channel/input numbers, and numeric
    parameter values are normalized. This is useful for
    locating closely related validation phrases.
    """

    normalized = text.lower()

    all_action_patterns = []

    for patterns in (
        pair_definition["markers"].values()
    ):
        all_action_patterns.extend(
            patterns
        )

    # Longer expressions first.
    all_action_patterns.sort(
        key=len,
        reverse=True,
    )

    for pattern in all_action_patterns:
        normalized = re.sub(
            pattern,
            " <ACTION> ",
            normalized,
            flags=re.IGNORECASE,
        )

    normalized = re.sub(
        r"\b(channel|input)\s+"
        r"(one|two|three|four|[1-4])\b",
        r"\1 <CHANNEL>",
        normalized,
        flags=re.IGNORECASE,
    )

    normalized = re.sub(
        r"(?<![A-Za-z])"
        r"[+\-]?\d+(?:\.\d+)?"
        r"(?![A-Za-z])",
        "<VALUE>",
        normalized,
    )

    number_words = (
        "zero|one|two|three|four|five|six|"
        "seven|eight|nine|ten|twelve|"
        "eighteen|twenty|twenty four|"
        "thirty"
    )

    normalized = re.sub(
        rf"\b(?:negative|minus|positive|plus)?\s*"
        rf"(?:{number_words})\b",
        "<VALUE>",
        normalized,
        flags=re.IGNORECASE,
    )

    normalized = re.sub(
        r"\s+",
        " ",
        normalized,
    ).strip()

    return normalized


def analyze_record(
    record: dict[str, Any],
    model_label: str,
    pair_name: str,
    pair_definition: dict[str, Any],
) -> dict[str, Any] | None:
    true_intent = record["true_intent"]

    if true_intent not in pair_definition["intents"]:
        return None

    text = (
        record.get("source_text")
        or record.get("tts_text")
        or ""
    )

    predicted_intent = (
        record["predicted_intent"]
    )

    action_marker = find_action_marker(
        text,
        pair_definition,
    )

    object_marker = find_object_marker(
        text,
        pair_definition,
    )

    opposite_intent = next(
        intent
        for intent in pair_definition["intents"]
        if intent != true_intent
    )

    pair_prediction = (
        predicted_intent
        in pair_definition["intents"]
    )

    opposite_prediction = (
        predicted_intent
        == opposite_intent
    )

    if (
        action_marker is not None
        and object_marker is not None
    ):
        action_before_object = (
            action_marker.token_index
            < object_marker.token_index
        )

        action_object_distance = (
            object_marker.token_index
            - action_marker.token_index
        )
    else:
        action_before_object = None
        action_object_distance = None

    return {
        "model": model_label,
        "pair": pair_name,
        "manifest_id": record["manifest_id"],
        "voice": record.get("voice"),
        "text": text,
        "true_intent": true_intent,
        "predicted_intent": predicted_intent,
        "correct": bool(record["correct"]),
        "confidence": record.get("confidence"),
        "opposite_intent": opposite_intent,
        "opposite_prediction": opposite_prediction,
        "pair_prediction": pair_prediction,
        "action_marker_found": (
            action_marker is not None
        ),
        "action_marker_intent": (
            action_marker.label
            if action_marker
            else None
        ),
        "action_marker_text": (
            action_marker.matched_text
            if action_marker
            else None
        ),
        "action_token_index": (
            action_marker.token_index
            if action_marker
            else None
        ),
        "action_relative_position": (
            action_marker.relative_position
            if action_marker
            else None
        ),
        "action_position_bin": position_bin(
            action_marker.relative_position
            if action_marker
            else None
        ),
        "object_marker_found": (
            object_marker is not None
        ),
        "object_marker_text": (
            object_marker.matched_text
            if object_marker
            else None
        ),
        "object_token_index": (
            object_marker.token_index
            if object_marker
            else None
        ),
        "object_relative_position": (
            object_marker.relative_position
            if object_marker
            else None
        ),
        "action_before_object": (
            action_before_object
        ),
        "action_object_distance": (
            action_object_distance
        ),
        "phrase_skeleton": (
            normalize_text_for_pairing(
                text,
                pair_definition,
            )
        ),
    }


def safe_accuracy(
    correct: int,
    total: int,
) -> float | None:
    if total == 0:
        return None

    return correct / total


def summarize_rows(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    summary: dict[str, Any] = {}

    grouped = defaultdict(list)

    for row in rows:
        key = (
            row["model"],
            row["pair"],
            row["true_intent"],
        )

        grouped[key].append(row)

    intent_summary = []

    for (
        model,
        pair,
        true_intent,
    ), group_rows in sorted(
        grouped.items()
    ):
        total = len(group_rows)

        correct = sum(
            row["correct"]
            for row in group_rows
        )

        opposite = sum(
            row["opposite_prediction"]
            for row in group_rows
        )

        pair_predictions = sum(
            row["pair_prediction"]
            for row in group_rows
        )

        markers_found = sum(
            row["action_marker_found"]
            for row in group_rows
        )

        intent_summary.append(
            {
                "model": model,
                "pair": pair,
                "true_intent": true_intent,
                "total": total,
                "correct": correct,
                "accuracy": safe_accuracy(
                    correct,
                    total,
                ),
                "opposite_intent_predictions": (
                    opposite
                ),
                "opposite_intent_rate": (
                    opposite / total
                ),
                "predictions_within_pair": (
                    pair_predictions
                ),
                "within_pair_rate": (
                    pair_predictions / total
                ),
                "action_markers_found": (
                    markers_found
                ),
                "action_marker_coverage": (
                    markers_found / total
                ),
            }
        )

    summary["intent_summary"] = (
        intent_summary
    )

    return summary


def build_position_summary(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped = defaultdict(list)

    for row in rows:
        key = (
            row["model"],
            row["pair"],
            row["true_intent"],
            row["action_position_bin"],
        )

        grouped[key].append(row)

    results = []

    for key, group_rows in sorted(
        grouped.items()
    ):
        (
            model,
            pair,
            true_intent,
            position,
        ) = key

        total = len(group_rows)

        correct = sum(
            row["correct"]
            for row in group_rows
        )

        opposite = sum(
            row["opposite_prediction"]
            for row in group_rows
        )

        results.append(
            {
                "model": model,
                "pair": pair,
                "true_intent": true_intent,
                "action_position_bin": position,
                "count": total,
                "correct": correct,
                "accuracy": safe_accuracy(
                    correct,
                    total,
                ),
                "opposite_predictions": opposite,
                "opposite_rate": (
                    opposite / total
                ),
            }
        )

    return results


def build_voice_summary(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped = defaultdict(list)

    for row in rows:
        key = (
            row["model"],
            row["pair"],
            row["true_intent"],
            row["voice"],
        )

        grouped[key].append(row)

    results = []

    for key, group_rows in sorted(
        grouped.items()
    ):
        (
            model,
            pair,
            true_intent,
            voice,
        ) = key

        total = len(group_rows)

        correct = sum(
            row["correct"]
            for row in group_rows
        )

        opposite = sum(
            row["opposite_prediction"]
            for row in group_rows
        )

        results.append(
            {
                "model": model,
                "pair": pair,
                "true_intent": true_intent,
                "voice": voice,
                "count": total,
                "correct": correct,
                "accuracy": safe_accuracy(
                    correct,
                    total,
                ),
                "opposite_predictions": opposite,
                "opposite_rate": (
                    opposite / total
                ),
            }
        )

    return results


def build_marker_summary(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped = defaultdict(list)

    for row in rows:
        key = (
            row["model"],
            row["pair"],
            row["true_intent"],
            row["action_marker_text"],
        )

        grouped[key].append(row)

    results = []

    for key, group_rows in sorted(
        grouped.items(),
        key=lambda item: str(item[0]),
    ):
        (
            model,
            pair,
            true_intent,
            marker_text,
        ) = key

        total = len(group_rows)

        correct = sum(
            row["correct"]
            for row in group_rows
        )

        opposite = sum(
            row["opposite_prediction"]
            for row in group_rows
        )

        results.append(
            {
                "model": model,
                "pair": pair,
                "true_intent": true_intent,
                "marker_text": marker_text,
                "count": total,
                "correct": correct,
                "accuracy": safe_accuracy(
                    correct,
                    total,
                ),
                "opposite_predictions": opposite,
                "opposite_rate": (
                    opposite / total
                ),
            }
        )

    return results


def build_confusion_summary(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    counts = Counter()

    for row in rows:
        counts[
            (
                row["model"],
                row["pair"],
                row["true_intent"],
                row["predicted_intent"],
            )
        ] += 1

    results = []

    for key, count in sorted(
        counts.items()
    ):
        (
            model,
            pair,
            true_intent,
            predicted_intent,
        ) = key

        results.append(
            {
                "model": model,
                "pair": pair,
                "true_intent": true_intent,
                "predicted_intent": (
                    predicted_intent
                ),
                "count": count,
            }
        )

    return results


def build_skeleton_summary(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Find phrase skeletons that occur under both
    intents in the same semantic pair.

    These are especially useful for looking for
    near-minimal linguistic contrasts.
    """

    grouped = defaultdict(list)

    for row in rows:
        key = (
            row["model"],
            row["pair"],
            row["phrase_skeleton"],
        )

        grouped[key].append(row)

    results = []

    for (
        model,
        pair,
        skeleton,
    ), group_rows in sorted(
        grouped.items()
    ):
        intents = {
            row["true_intent"]
            for row in group_rows
        }

        if len(intents) < 2:
            continue

        correct = sum(
            row["correct"]
            for row in group_rows
        )

        results.append(
            {
                "model": model,
                "pair": pair,
                "phrase_skeleton": skeleton,
                "count": len(group_rows),
                "true_intents": sorted(
                    intents
                ),
                "correct": correct,
                "accuracy": safe_accuracy(
                    correct,
                    len(group_rows),
                ),
                "examples": [
                    {
                        "text": row["text"],
                        "true_intent": (
                            row["true_intent"]
                        ),
                        "predicted_intent": (
                            row["predicted_intent"]
                        ),
                        "voice": row["voice"],
                        "correct": row["correct"],
                    }
                    for row in group_rows
                ],
            }
        )

    return results


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(
        rows[0].keys()
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def write_json(
    path: Path,
    data: Any,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
        )

        file.write("\n")


def parse_input_argument(
    value: str,
) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            "--input must have the form "
            "LABEL=PATH"
        )

    label, path_text = value.split(
        "=",
        1,
    )

    label = label.strip()
    path_text = path_text.strip()

    if not label:
        raise argparse.ArgumentTypeError(
            "Input label cannot be empty"
        )

    path = Path(path_text)

    if not path.is_file():
        raise argparse.ArgumentTypeError(
            f"Input file does not exist: {path}"
        )

    return label, path


def print_summary(
    rows: list[dict[str, Any]],
) -> None:
    print()
    print("Experiment B: linguistic contrast analysis")
    print("=" * 72)

    grouped = defaultdict(list)

    for row in rows:
        grouped[
            (
                row["model"],
                row["pair"],
                row["true_intent"],
            )
        ].append(row)

    for key, group_rows in sorted(
        grouped.items()
    ):
        model, pair, intent = key

        total = len(group_rows)

        correct = sum(
            row["correct"]
            for row in group_rows
        )

        opposite = sum(
            row["opposite_prediction"]
            for row in group_rows
        )

        marker_found = sum(
            row["action_marker_found"]
            for row in group_rows
        )

        print(
            f"{model:<8} "
            f"{pair:<24} "
            f"{intent:<22} "
            f"accuracy={correct / total:6.2%} "
            f"opposite={opposite / total:6.2%} "
            f"marker={marker_found / total:6.2%}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze linguistic contrasts and action-word "
            "position in speech-to-intent validation "
            "predictions."
        )
    )

    parser.add_argument(
        "--input",
        action="append",
        required=True,
        type=parse_input_argument,
        metavar="LABEL=PATH",
        help=(
            "Prediction JSON to analyze. May be repeated. "
            "Example: "
            "--input v1=models/.../validation_predictions.json"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "data/reports/linguistic_contrasts"
        ),
        help=(
            "Directory for experiment output files."
        ),
    )

    args = parser.parse_args()

    all_rows = []

    for model_label, input_path in args.input:
        predictions = load_predictions(
            input_path
        )

        print(
            f"Loaded {len(predictions)} records "
            f"for {model_label}: {input_path}"
        )

        for record in predictions:
            for (
                pair_name,
                pair_definition,
            ) in PAIR_DEFINITIONS.items():
                row = analyze_record(
                    record=record,
                    model_label=model_label,
                    pair_name=pair_name,
                    pair_definition=pair_definition,
                )

                if row is not None:
                    all_rows.append(row)

    output_dir = args.output_dir

    summary = summarize_rows(
        all_rows
    )

    position_summary = (
        build_position_summary(
            all_rows
        )
    )

    voice_summary = (
        build_voice_summary(
            all_rows
        )
    )

    marker_summary = (
        build_marker_summary(
            all_rows
        )
    )

    confusion_summary = (
        build_confusion_summary(
            all_rows
        )
    )

    skeleton_summary = (
        build_skeleton_summary(
            all_rows
        )
    )

    write_csv(
        output_dir
        / "linguistic_contrast_records.csv",
        all_rows,
    )

    write_csv(
        output_dir
        / "position_summary.csv",
        position_summary,
    )

    write_csv(
        output_dir
        / "voice_summary.csv",
        voice_summary,
    )

    write_csv(
        output_dir
        / "marker_summary.csv",
        marker_summary,
    )

    write_csv(
        output_dir
        / "confusion_summary.csv",
        confusion_summary,
    )

    write_json(
        output_dir
        / "summary.json",
        summary,
    )

    write_json(
        output_dir
        / "matched_phrase_skeletons.json",
        skeleton_summary,
    )

    print_summary(
        all_rows
    )

    print()
    print(
        f"Reports written to: "
        f"{output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()