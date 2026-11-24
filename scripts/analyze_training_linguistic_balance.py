from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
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
                r"\bshould not use\b",
                r"\bdeactivate\b",
            ],
        },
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
    },
}


def load_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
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
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at "
                    f"{path}:{line_number}"
                ) from exc

            records.append(record)

    return records


def get_text(
    record: dict[str, Any],
) -> str:
    return (
        record.get("source_text")
        or record.get("text")
        or record.get("tts_text")
        or ""
    )


def get_intent(
    record: dict[str, Any],
) -> str:
    intent = (
        record.get("intent")
        or record.get("true_intent")
    )

    if intent is None:
        raise ValueError(
            "Record is missing intent field"
        )

    return intent


def tokenize(
    text: str,
) -> list[str]:
    return re.findall(
        r"[A-Za-z0-9+\-]+",
        text,
    )


def find_matches(
    text: str,
    patterns: list[str],
) -> list[dict[str, Any]]:
    matches = []
    tokens = tokenize(text)

    for pattern_order, pattern in enumerate(
        patterns
    ):
        for match in re.finditer(
            pattern,
            text,
            flags=re.IGNORECASE,
        ):
            token_index = len(
                tokenize(
                    text[: match.start()]
                )
            )

            if len(tokens) <= 1:
                relative_position = 0.0
            else:
                relative_position = (
                    token_index
                    / (len(tokens) - 1)
                )

            matches.append(
                {
                    "pattern": pattern,
                    "pattern_order": (
                        pattern_order
                    ),
                    "matched_text": (
                        match.group(0)
                    ),
                    "start_char": match.start(),
                    "end_char": match.end(),
                    "token_index": token_index,
                    "relative_position": (
                        relative_position
                    ),
                }
            )

    matches.sort(
        key=lambda item: (
            item["start_char"],
            item["pattern_order"],
        )
    )

    return matches


def find_primary_marker(
    text: str,
    patterns: list[str],
) -> dict[str, Any] | None:
    """
    Return one primary marker for an utterance.

    The earliest semantic action phrase is used.
    If multiple patterns begin at the same location,
    the earlier pattern in PAIR_DEFINITIONS wins.
    """

    matches = find_matches(
        text,
        patterns,
    )

    if not matches:
        return None

    return matches[0]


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


def normalize_numbers(
    text: str,
) -> str:
    text = re.sub(
        r"\b(channel|input)\s+"
        r"(one|two|three|four|[1-4])\b",
        r"\1 <CHANNEL>",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"(?<![A-Za-z])"
        r"[+\-]?\d+(?:\.\d+)?"
        r"(?![A-Za-z])",
        "<VALUE>",
        text,
    )

    number_words = (
        "zero|one|two|three|four|five|six|"
        "seven|eight|nine|ten|twelve|"
        "eighteen|twenty|twenty four|"
        "thirty|forty|fifty|sixty|"
        "eighty|hundred|thousand"
    )

    text = re.sub(
        rf"\b(?:negative|minus|positive|plus)?\s*"
        rf"(?:{number_words})\b",
        "<VALUE>",
        text,
        flags=re.IGNORECASE,
    )

    return text


def build_phrase_skeleton(
    text: str,
    primary_marker: dict[str, Any] | None,
) -> str:
    """
    Construct a template skeleton using only one
    semantic action replacement.

    This avoids producing templates such as:
        <ACTION> ... <ACTION> ...
    from phrases like:
        "Set channel 1 gain at 6 dB"
    """

    normalized = text.lower()

    if primary_marker is not None:
        start = primary_marker["start_char"]
        end = primary_marker["end_char"]

        normalized = (
            normalized[:start]
            + " <ACTION> "
            + normalized[end:]
        )

    normalized = normalize_numbers(
        normalized
    )

    normalized = re.sub(
        r"\s+",
        " ",
        normalized,
    ).strip()

    normalized = re.sub(
        r"\s+([?.!,])",
        r"\1",
        normalized,
    )

    return normalized


def analyze_record(
    record: dict[str, Any],
    split: str,
) -> list[dict[str, Any]]:
    text = get_text(record)
    true_intent = get_intent(record)

    rows = []

    for (
        pair_name,
        pair_definition,
    ) in PAIR_DEFINITIONS.items():
        if true_intent not in (
            pair_definition["intents"]
        ):
            continue

        patterns = (
            pair_definition["markers"][
                true_intent
            ]
        )

        all_matches = find_matches(
            text,
            patterns,
        )

        primary_marker = (
            all_matches[0]
            if all_matches
            else None
        )

        phrase_skeleton = (
            build_phrase_skeleton(
                text,
                primary_marker,
            )
        )

        rows.append(
            {
                "split": split,
                "pair": pair_name,
                "true_intent": true_intent,
                "text": text,
                "marker_found": (
                    primary_marker
                    is not None
                ),
                "primary_marker_pattern": (
                    primary_marker["pattern"]
                    if primary_marker
                    else None
                ),
                "primary_marker_text": (
                    primary_marker[
                        "matched_text"
                    ]
                    if primary_marker
                    else None
                ),
                "primary_token_index": (
                    primary_marker[
                        "token_index"
                    ]
                    if primary_marker
                    else None
                ),
                "primary_relative_position": (
                    primary_marker[
                        "relative_position"
                    ]
                    if primary_marker
                    else None
                ),
                "position_bin": (
                    position_bin(
                        primary_marker[
                            "relative_position"
                        ]
                        if primary_marker
                        else None
                    )
                ),
                "marker_match_count": len(
                    all_matches
                ),
                "all_marker_texts": (
                    "; ".join(
                        match[
                            "matched_text"
                        ].lower()
                        for match
                        in all_matches
                    )
                ),
                "phrase_skeleton": (
                    phrase_skeleton
                ),
            }
        )

    return rows


def build_marker_summary(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Count primary marker usage by split and intent.

    Each utterance contributes at most once.
    """

    grouped = defaultdict(list)

    for row in rows:
        marker = row[
            "primary_marker_text"
        ]

        if marker is None:
            continue

        key = (
            row["split"],
            row["pair"],
            row["true_intent"],
            marker.lower(),
        )

        grouped[key].append(row)

    results = []

    for (
        split,
        pair,
        intent,
        marker,
    ), group_rows in sorted(
        grouped.items()
    ):
        positions = [
            row[
                "primary_relative_position"
            ]
            for row in group_rows
        ]

        results.append(
            {
                "split": split,
                "pair": pair,
                "true_intent": intent,
                "marker_text": marker,
                "utterance_count": len(
                    group_rows
                ),
                "mean_relative_position": (
                    sum(positions)
                    / len(positions)
                ),
                "min_relative_position": (
                    min(positions)
                ),
                "max_relative_position": (
                    max(positions)
                ),
            }
        )

    return results


def build_position_summary(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped = Counter()

    for row in rows:
        key = (
            row["split"],
            row["pair"],
            row["true_intent"],
            row["position_bin"],
        )

        grouped[key] += 1

    totals = Counter()

    for (
        split,
        pair,
        intent,
        _,
    ), count in grouped.items():
        totals[
            (
                split,
                pair,
                intent,
            )
        ] += count

    results = []

    for (
        split,
        pair,
        intent,
        position,
    ), count in sorted(
        grouped.items()
    ):
        total = totals[
            (
                split,
                pair,
                intent,
            )
        ]

        results.append(
            {
                "split": split,
                "pair": pair,
                "true_intent": intent,
                "position_bin": position,
                "utterance_count": count,
                "fraction": (
                    count / total
                    if total
                    else None
                ),
            }
        )

    return results


def build_intent_summary(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped = defaultdict(list)

    for row in rows:
        key = (
            row["split"],
            row["pair"],
            row["true_intent"],
        )

        grouped[key].append(row)

    results = []

    for (
        split,
        pair,
        intent,
    ), group_rows in sorted(
        grouped.items()
    ):
        total = len(group_rows)

        marker_count = sum(
            row["marker_found"]
            for row in group_rows
        )

        multi_marker_count = sum(
            row["marker_match_count"] > 1
            for row in group_rows
        )

        results.append(
            {
                "split": split,
                "pair": pair,
                "true_intent": intent,
                "utterance_count": total,
                "utterances_with_marker": (
                    marker_count
                ),
                "marker_coverage": (
                    marker_count / total
                    if total
                    else None
                ),
                "utterances_with_multiple_matches": (
                    multi_marker_count
                ),
            }
        )

    return results


def build_template_summary(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Count each utterance once by normalized template.
    """

    grouped = Counter()

    for row in rows:
        key = (
            row["split"],
            row["pair"],
            row["true_intent"],
            row["phrase_skeleton"],
        )

        grouped[key] += 1

    results = []

    for (
        split,
        pair,
        intent,
        skeleton,
    ), count in sorted(
        grouped.items()
    ):
        results.append(
            {
                "split": split,
                "pair": pair,
                "true_intent": intent,
                "phrase_skeleton": skeleton,
                "utterance_count": count,
            }
        )

    return results


def build_cross_intent_template_balance(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Compare equivalent phrase skeletons across the
    two intents of each pair.

    Each source utterance contributes exactly once.
    """

    grouped = defaultdict(
        lambda: Counter()
    )

    for row in rows:
        key = (
            row["split"],
            row["pair"],
            row["phrase_skeleton"],
        )

        grouped[key][
            row["true_intent"]
        ] += 1

    results = []

    for (
        split,
        pair,
        skeleton,
    ), counts in sorted(
        grouped.items()
    ):
        intent_a, intent_b = (
            PAIR_DEFINITIONS[pair][
                "intents"
            ]
        )

        count_a = counts[intent_a]
        count_b = counts[intent_b]

        total = (
            count_a
            + count_b
        )

        if (
            count_a > 0
            and count_b > 0
        ):
            imbalance_ratio = (
                max(
                    count_a,
                    count_b,
                )
                / min(
                    count_a,
                    count_b,
                )
            )
        else:
            imbalance_ratio = None

        results.append(
            {
                "split": split,
                "pair": pair,
                "phrase_skeleton": skeleton,
                "intent_a": intent_a,
                "intent_a_count": count_a,
                "intent_b": intent_b,
                "intent_b_count": count_b,
                "total_count": total,
                "absolute_difference": abs(
                    count_a - count_b
                ),
                "imbalance_ratio": (
                    imbalance_ratio
                ),
                "present_in_both_intents": (
                    count_a > 0
                    and count_b > 0
                ),
            }
        )

    return results


def build_train_validation_template_comparison(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Compare validation templates against training
    coverage for the same intent.

    This directly identifies validation phrase
    structures that are absent or rare in training.
    """

    counts = Counter()

    for row in rows:
        key = (
            row["pair"],
            row["true_intent"],
            row["phrase_skeleton"],
            row["split"],
        )

        counts[key] += 1

    keys = {
        (
            row["pair"],
            row["true_intent"],
            row["phrase_skeleton"],
        )
        for row in rows
    }

    results = []

    for (
        pair,
        intent,
        skeleton,
    ) in sorted(keys):
        train_count = counts[
            (
                pair,
                intent,
                skeleton,
                "train",
            )
        ]

        validation_count = counts[
            (
                pair,
                intent,
                skeleton,
                "validation",
            )
        ]

        if validation_count == 0:
            continue

        if train_count == 0:
            coverage_status = (
                "absent_from_training"
            )
        elif train_count <= 2:
            coverage_status = (
                "rare_in_training"
            )
        else:
            coverage_status = (
                "present_in_training"
            )

        results.append(
            {
                "pair": pair,
                "true_intent": intent,
                "phrase_skeleton": skeleton,
                "train_count": train_count,
                "validation_count": (
                    validation_count
                ),
                "coverage_status": (
                    coverage_status
                ),
            }
        )

    results.sort(
        key=lambda row: (
            row["coverage_status"]
            != "absent_from_training",
            row["coverage_status"]
            != "rare_in_training",
            -row["validation_count"],
            row["pair"],
            row["true_intent"],
        )
    )

    return results


def build_unmatched_examples(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Show examples not recognized by the current
    marker vocabulary.

    Useful for improving the analysis itself.
    """

    results = []

    for row in rows:
        if row["marker_found"]:
            continue

        results.append(
            {
                "split": row["split"],
                "pair": row["pair"],
                "true_intent": (
                    row["true_intent"]
                ),
                "text": row["text"],
                "phrase_skeleton": (
                    row["phrase_skeleton"]
                ),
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


def print_intent_counts(
    rows: list[dict[str, Any]],
) -> None:
    counts = Counter(
        (
            row["split"],
            row["true_intent"],
        )
        for row in rows
    )

    print()
    print(
        "Analyzed utterance counts"
    )
    print("-" * 60)

    for key, count in sorted(
        counts.items()
    ):
        split, intent = key

        print(
            f"{split:<12} "
            f"{intent:<22} "
            f"{count:>5}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze linguistic balance, action-word "
            "position, and train/validation template "
            "coverage."
        )
    )

    parser.add_argument(
        "--train",
        type=Path,
        required=True,
        help=(
            "Training text manifest JSONL."
        ),
    )

    parser.add_argument(
        "--validation",
        type=Path,
        default=None,
        help=(
            "Optional validation text manifest JSONL."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "data/reports/"
            "training_linguistic_balance"
        ),
    )

    args = parser.parse_args()

    datasets = [
        (
            "train",
            args.train,
        )
    ]

    if args.validation is not None:
        datasets.append(
            (
                "validation",
                args.validation,
            )
        )

    all_rows = []

    for split, path in datasets:
        records = load_jsonl(path)

        print(
            f"Loaded {len(records)} "
            f"{split} records from {path}"
        )

        for record in records:
            all_rows.extend(
                analyze_record(
                    record,
                    split,
                )
            )

    print_intent_counts(
        all_rows
    )

    output_dir = args.output_dir

    write_csv(
        output_dir
        / "training_marker_summary.csv",
        build_marker_summary(
            all_rows
        ),
    )

    write_csv(
        output_dir
        / "training_position_summary.csv",
        build_position_summary(
            all_rows
        ),
    )

    write_csv(
        output_dir
        / "training_intent_summary.csv",
        build_intent_summary(
            all_rows
        ),
    )

    write_csv(
        output_dir
        / "training_template_summary.csv",
        build_template_summary(
            all_rows
        ),
    )

    write_csv(
        output_dir
        / "cross_intent_template_balance.csv",
        build_cross_intent_template_balance(
            all_rows
        ),
    )

    write_csv(
        output_dir
        / "train_validation_template_coverage.csv",
        build_train_validation_template_comparison(
            all_rows
        ),
    )

    write_csv(
        output_dir
        / "unmatched_marker_examples.csv",
        build_unmatched_examples(
            all_rows
        ),
    )

    print()
    print(
        "Reports written to:"
    )
    print(
        f"  {output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()