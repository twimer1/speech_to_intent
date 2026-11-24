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
        "actions": {
            "ENABLE_FEATURE": [
                r"\benable\b",
                r"\bturn on\b",
                r"\bswitch on\b",
                r"\bactivate\b",
                r"\brunning\b",
            ],
            "DISABLE_FEATURE": [
                r"\bdisable\b",
                r"\bturn off\b",
                r"\bswitch off\b",
                r"\bdeactivate\b",
                r"\bdisabled\b",
                r"\bneeds to be off\b",
                r"\bshould not use\b",
                r"\bno longer needs\b",
            ],
        },
    },

    "gain_set_adjust": {
        "intents": (
            "SET_GAIN",
            "ADJUST_GAIN",
        ),
        "actions": {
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


NUMBER_WORDS = (
    "zero|one|two|three|four|five|six|"
    "seven|eight|nine|ten|eleven|twelve|"
    "thirteen|fourteen|fifteen|sixteen|"
    "seventeen|eighteen|nineteen|twenty|"
    "thirty|forty|fifty|sixty|seventy|"
    "eighty|ninety|hundred|thousand"
)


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


def find_primary_action(
    text: str,
    patterns: list[str],
) -> dict[str, Any] | None:
    matches = []

    for pattern_order, pattern in enumerate(
        patterns
    ):
        for match in re.finditer(
            pattern,
            text,
            flags=re.IGNORECASE,
        ):
            matches.append(
                {
                    "pattern": pattern,
                    "pattern_order": pattern_order,
                    "matched_text": (
                        match.group(0)
                    ),
                    "start": match.start(),
                    "end": match.end(),
                }
            )

    if not matches:
        return None

    matches.sort(
        key=lambda item: (
            item["start"],
            item["pattern_order"],
        )
    )

    return matches[0]


def normalize_channel(
    text: str,
) -> str:
    return re.sub(
        r"\b(channel|input)\s+"
        r"(?:one|two|three|four|[1-4])\b",
        r"\1 <CHANNEL>",
        text,
        flags=re.IGNORECASE,
    )


def normalize_numeric_values(
    text: str,
) -> str:
    # Numeric forms:
    # +6, -9, 12, 4000, etc.
    text = re.sub(
        r"(?<![A-Za-z])"
        r"[+\-]?\d+(?:\.\d+)?"
        r"(?![A-Za-z])",
        "<VALUE>",
        text,
    )

    # Spoken numeric forms.
    text = re.sub(
        rf"\b(?:negative|minus|positive|plus)?\s*"
        rf"(?:{NUMBER_WORDS})(?:[\s-]+(?:{NUMBER_WORDS}))*\b",
        "<VALUE>",
        text,
        flags=re.IGNORECASE,
    )

    return text


def normalize_units(
    text: str,
) -> str:
    text = re.sub(
        r"\b(?:d\s*b|db|decibel|decibels)\b",
        "<UNIT>",
        text,
        flags=re.IGNORECASE,
    )

    return text


def normalize_gain_relation(
    text: str,
) -> str:
    """
    Normalize grammatical words that often differ
    between absolute and relative gain commands.

    Examples:
        set gain TO 6 dB
        set gain AT 6 dB
        increase gain BY 6 dB

    become:
        ... gain <RELATION> <VALUE> <UNIT>
    """

    return re.sub(
        r"\b(?:to|at|by)\b",
        "<RELATION>",
        text,
        flags=re.IGNORECASE,
    )


def normalize_whitespace(
    text: str,
) -> str:
    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    text = re.sub(
        r"\s+([?.!,])",
        r"\1",
        text,
    )

    return text


def build_strict_skeleton(
    text: str,
    action: dict[str, Any] | None,
) -> str:
    """
    Strict normalization replaces only:
      - semantic action
      - channel/input number
      - numeric values
      - units

    It otherwise preserves sentence structure.
    """

    normalized = text.lower()

    if action is not None:
        normalized = (
            normalized[: action["start"]]
            + " <ACTION> "
            + normalized[action["end"] :]
        )

    normalized = normalize_channel(
        normalized
    )

    normalized = normalize_numeric_values(
        normalized
    )

    normalized = normalize_units(
        normalized
    )

    return normalize_whitespace(
        normalized
    )


def build_semantic_skeleton(
    text: str,
    action: dict[str, Any] | None,
    pair_name: str,
) -> str:
    """
    More permissive normalization intended to expose
    semantic contrast families.

    Gain commands additionally normalize grammatical
    relation terms such as 'to', 'at', and 'by'.
    """

    normalized = build_strict_skeleton(
        text,
        action,
    )

    if pair_name == "gain_set_adjust":
        normalized = normalize_gain_relation(
            normalized
        )

    return normalize_whitespace(
        normalized
    )


def analyze_record(
    record: dict[str, Any],
    split: str,
) -> dict[str, Any] | None:
    text = get_text(record)
    intent = get_intent(record)

    for (
        pair_name,
        definition,
    ) in PAIR_DEFINITIONS.items():

        if intent not in definition["intents"]:
            continue

        action = find_primary_action(
            text,
            definition["actions"][intent],
        )

        return {
            "split": split,
            "pair": pair_name,
            "intent": intent,
            "text": text,
            "action_found": (
                action is not None
            ),
            "action_text": (
                action["matched_text"].lower()
                if action
                else None
            ),
            "strict_skeleton": (
                build_strict_skeleton(
                    text,
                    action,
                )
            ),
            "semantic_skeleton": (
                build_semantic_skeleton(
                    text,
                    action,
                    pair_name,
                )
            ),
        }

    return None


def build_contrast_summary(
    rows: list[dict[str, Any]],
    skeleton_key: str,
) -> list[dict[str, Any]]:
    """
    For every skeleton, count examples from both
    intents in its semantic pair.
    """

    grouped = defaultdict(
        lambda: Counter()
    )

    examples = defaultdict(
        lambda: defaultdict(list)
    )

    for row in rows:
        key = (
            row["split"],
            row["pair"],
            row[skeleton_key],
        )

        grouped[key][
            row["intent"]
        ] += 1

        examples[key][
            row["intent"]
        ].append(
            row["text"]
        )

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

        shared = (
            count_a > 0
            and count_b > 0
        )

        if shared:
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
                "skeleton_type": (
                    skeleton_key
                ),
                "skeleton": skeleton,
                "intent_a": intent_a,
                "intent_a_count": count_a,
                "intent_b": intent_b,
                "intent_b_count": count_b,
                "total_count": (
                    count_a + count_b
                ),
                "shared_contrast": shared,
                "imbalance_ratio": (
                    imbalance_ratio
                ),
            }
        )

    return results


def build_pair_coverage_summary(
    contrast_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Summarize how much of each intent is represented
    by skeletons that exist under BOTH intents.
    """

    grouped = defaultdict(list)

    for row in contrast_rows:
        key = (
            row["split"],
            row["pair"],
            row["skeleton_type"],
        )

        grouped[key].append(row)

    results = []

    for (
        split,
        pair,
        skeleton_type,
    ), group_rows in sorted(
        grouped.items()
    ):
        intent_a, intent_b = (
            PAIR_DEFINITIONS[pair][
                "intents"
            ]
        )

        total_a = sum(
            row["intent_a_count"]
            for row in group_rows
        )

        total_b = sum(
            row["intent_b_count"]
            for row in group_rows
        )

        shared_a = sum(
            row["intent_a_count"]
            for row in group_rows
            if row["shared_contrast"]
        )

        shared_b = sum(
            row["intent_b_count"]
            for row in group_rows
            if row["shared_contrast"]
        )

        shared_templates = sum(
            row["shared_contrast"]
            for row in group_rows
        )

        total_templates = len(
            group_rows
        )

        results.append(
            {
                "split": split,
                "pair": pair,
                "skeleton_type": (
                    skeleton_type
                ),
                "intent_a": intent_a,
                "intent_a_total": total_a,
                "intent_a_shared_examples": (
                    shared_a
                ),
                "intent_a_shared_fraction": (
                    shared_a / total_a
                    if total_a
                    else None
                ),
                "intent_b": intent_b,
                "intent_b_total": total_b,
                "intent_b_shared_examples": (
                    shared_b
                ),
                "intent_b_shared_fraction": (
                    shared_b / total_b
                    if total_b
                    else None
                ),
                "shared_template_count": (
                    shared_templates
                ),
                "total_template_count": (
                    total_templates
                ),
                "shared_template_fraction": (
                    shared_templates
                    / total_templates
                    if total_templates
                    else None
                ),
            }
        )

    return results


def build_shared_examples(
    rows: list[dict[str, Any]],
    skeleton_key: str,
) -> list[dict[str, Any]]:
    """
    Produce human-readable examples for skeletons
    that occur under both intents.
    """

    grouped = defaultdict(
        lambda: defaultdict(list)
    )

    for row in rows:
        key = (
            row["split"],
            row["pair"],
            row[skeleton_key],
        )

        grouped[key][
            row["intent"]
        ].append(
            row["text"]
        )

    results = []

    for (
        split,
        pair,
        skeleton,
    ), intent_examples in sorted(
        grouped.items()
    ):
        intent_a, intent_b = (
            PAIR_DEFINITIONS[pair][
                "intents"
            ]
        )

        examples_a = intent_examples[
            intent_a
        ]

        examples_b = intent_examples[
            intent_b
        ]

        if not examples_a or not examples_b:
            continue

        results.append(
            {
                "split": split,
                "pair": pair,
                "skeleton_type": (
                    skeleton_key
                ),
                "skeleton": skeleton,
                "intent_a": intent_a,
                "intent_a_count": len(
                    examples_a
                ),
                "intent_a_examples": (
                    examples_a[:5]
                ),
                "intent_b": intent_b,
                "intent_b_count": len(
                    examples_b
                ),
                "intent_b_examples": (
                    examples_b[:5]
                ),
            }
        )

    return results


def build_one_sided_templates(
    contrast_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    results = []

    for row in contrast_rows:
        if row["shared_contrast"]:
            continue

        results.append(row)

    results.sort(
        key=lambda row: (
            row["split"],
            row["pair"],
            -row["total_count"],
            row["skeleton"],
        )
    )

    return results


def build_action_summary(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    counts = Counter()

    for row in rows:
        key = (
            row["split"],
            row["pair"],
            row["intent"],
            row["action_text"]
            if row["action_text"]
            else "<NOT_FOUND>",
        )

        counts[key] += 1

    results = []

    for (
        split,
        pair,
        intent,
        action,
    ), count in sorted(
        counts.items()
    ):
        results.append(
            {
                "split": split,
                "pair": pair,
                "intent": intent,
                "action": action,
                "count": count,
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


def print_summary(
    coverage_rows: list[dict[str, Any]],
) -> None:
    print()
    print(
        "Semantic Contrast Coverage"
    )
    print("=" * 78)

    for row in coverage_rows:
        print()
        print(
            f"{row['split']} | "
            f"{row['pair']} | "
            f"{row['skeleton_type']}"
        )

        print(
            f"  {row['intent_a']}: "
            f"{row['intent_a_shared_examples']}/"
            f"{row['intent_a_total']} "
            f"({row['intent_a_shared_fraction']:.1%}) "
            f"in shared contrast templates"
        )

        print(
            f"  {row['intent_b']}: "
            f"{row['intent_b_shared_examples']}/"
            f"{row['intent_b_total']} "
            f"({row['intent_b_shared_fraction']:.1%}) "
            f"in shared contrast templates"
        )

        print(
            f"  shared templates: "
            f"{row['shared_template_count']}/"
            f"{row['total_template_count']} "
            f"({row['shared_template_fraction']:.1%})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze whether paired speech intents use "
            "shared linguistic structures that force the "
            "model to learn the semantic contrast."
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
            "semantic_contrast_analysis"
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

    analyzed_rows = []

    for split, path in datasets:
        records = load_jsonl(path)

        print(
            f"Loaded {len(records)} "
            f"{split} records from {path}"
        )

        for record in records:
            row = analyze_record(
                record,
                split,
            )

            if row is not None:
                analyzed_rows.append(row)

    strict_contrasts = (
        build_contrast_summary(
            analyzed_rows,
            "strict_skeleton",
        )
    )

    semantic_contrasts = (
        build_contrast_summary(
            analyzed_rows,
            "semantic_skeleton",
        )
    )

    all_contrasts = (
        strict_contrasts
        + semantic_contrasts
    )

    coverage = (
        build_pair_coverage_summary(
            all_contrasts
        )
    )

    strict_examples = (
        build_shared_examples(
            analyzed_rows,
            "strict_skeleton",
        )
    )

    semantic_examples = (
        build_shared_examples(
            analyzed_rows,
            "semantic_skeleton",
        )
    )

    output_dir = args.output_dir

    write_csv(
        output_dir
        / "contrast_template_summary.csv",
        all_contrasts,
    )

    write_csv(
        output_dir
        / "contrast_coverage_summary.csv",
        coverage,
    )

    write_csv(
        output_dir
        / "one_sided_templates.csv",
        build_one_sided_templates(
            all_contrasts
        ),
    )

    write_csv(
        output_dir
        / "action_word_summary.csv",
        build_action_summary(
            analyzed_rows
        ),
    )

    write_json(
        output_dir
        / "shared_contrast_examples.json",
        {
            "strict": strict_examples,
            "semantic": (
                semantic_examples
            ),
        },
    )

    print_summary(
        coverage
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