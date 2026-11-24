from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from speech_to_intent.data.linguistic_balance import (
    ContrastStatistics,
    DEFAULT_LINGUISTIC_BALANCE_POLICY,
    IntentBalanceStatistics,
    ValidationCoverageStatistics,
    validate_contrast_balance,
    validate_intent_balance,
    validate_validation_coverage,
)
from speech_to_intent.data.linguistic_analysis import (
    analyze_records,
    build_contrast_statistics,
    build_intent_statistics,
    build_related_operation_statistics,
    build_validation_coverage_statistics,
)

# ---------------------------------------------------------------------------
# Intent-specific semantic action phrases
#
# These are analysis rules, not generation rules.
#
# Ordering matters when one phrase is a prefix/subset of another.
# Longer/more-specific phrases should appear first.
# ---------------------------------------------------------------------------

ACTION_PATTERNS: dict[str, tuple[str, ...]] = {
    "SET_GAIN": (
        r"\bneeds to be\b",
        r"\bshould be\b",
        r"\bconfigure\b",
        r"\bset\b",
        r"\bput\b",
        r"\bgive\b",
    ),

    "ADJUST_GAIN": (
        r"\bmove down\b",
        r"\bmove up\b",
        r"\btake off\b",
        r"\bdown by\b",
        r"\bup by\b",
        r"\bdecrease\b",
        r"\bincrease\b",
        r"\badjust\b",
        r"\blower\b",
        r"\braise\b",
        r"\breduce\b",
        r"\badd\b",
    ),

    "SET_FILTER": (
        r"\bconfigure\b",
        r"\bset\b",
        r"\bapply\b",
        r"\buse\b",
        r"\benable\b",
    ),

    "DISABLE_FILTER": (
        r"\bturn off\b",
        r"\bswitch off\b",
        r"\bdisable\b",
        r"\bremove\b",
        r"\bbypass\b",
    ),

    "ENABLE_FEATURE": (
        r"\bswitch on\b",
        r"\bturn on\b",
        r"\bactivate\b",
        r"\benable\b",
        r"\brunning\b",
    ),

    "DISABLE_FEATURE": (
        r"\bneeds to be off\b",
        r"\bshould not use\b",
        r"\bno longer needs\b",
        r"\bswitch off\b",
        r"\bturn off\b",
        r"\bdeactivate\b",
        r"\bdisable\b",
        r"\bdisabled\b",
    ),

    "SET_THRESHOLD": (
        r"\bthreshold should be\b",
        r"\bset the threshold\b",
        r"\bset threshold\b",
        r"\bconfigure\b",
        r"\bset\b",
        r"\bput\b",
    ),

    "SET_POWER_MODE": (
        r"\bswitch to\b",
        r"\bchange to\b",
        r"\bset\b",
        r"\buse\b",
        r"\brun in\b",
        r"\bgo to\b",
    ),

    "QUERY_STATUS": (
        r"\bwhat is\b",
        r"\bwhat's\b",
        r"\bshow me\b",
        r"\btell me\b",
        r"\breport\b",
        r"\bcheck\b",
        r"\bquery\b",
        r"\bstatus\b",
        r"\bis\b",
        r"\bare\b",
    ),

    "RESET_CONFIGURATION": (
        r"\brestore\b",
        r"\breset\b",
        r"\bclear\b",
        r"\breturn\b",
    ),

    # UNKNOWN intentionally has no semantic action vocabulary.
    "UNKNOWN": (),
}


# These intents do not naturally support the same "action-position"
# interpretation as imperative device-control intents.
POSITION_APPLICABLE_INTENTS = {
    "SET_GAIN",
    "ADJUST_GAIN",
    "SET_FILTER",
    "DISABLE_FILTER",
    "ENABLE_FEATURE",
    "DISABLE_FEATURE",
    "SET_THRESHOLD",
    "SET_POWER_MODE",
    "RESET_CONFIGURATION",
}


NUMBER_WORDS = (
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
    r"sixty|seventy|eighty|ninety|hundred|thousand"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}"
                ) from exc

            if "text" not in record:
                raise ValueError(
                    f"Missing text field at {path}:{line_number}"
                )

            if "intent" not in record:
                raise ValueError(
                    f"Missing intent field at {path}:{line_number}"
                )

            records.append(record)

    return records


def find_action(
    text: str,
    intent: str,
) -> dict[str, Any] | None:
    patterns = ACTION_PATTERNS.get(intent, ())

    matches: list[dict[str, Any]] = []

    for order, pattern in enumerate(patterns):
        for match in re.finditer(
            pattern,
            text,
            flags=re.IGNORECASE,
        ):
            matches.append(
                {
                    "text": match.group(0).lower(),
                    "start": match.start(),
                    "end": match.end(),
                    "order": order,
                }
            )

    if not matches:
        return None

    matches.sort(
        key=lambda item: (
            item["start"],
            item["order"],
        )
    )

    return matches[0]


def tokenize(text: str) -> list[str]:
    return re.findall(
        r"[A-Za-z0-9+\-]+",
        text,
    )


def action_position(
    text: str,
    action: dict[str, Any] | None,
) -> str:
    if action is None:
        return "not_found"

    tokens = tokenize(text)

    if not tokens:
        return "not_found"

    before = tokenize(
        text[: action["start"]]
    )

    relative = len(before) / len(tokens)

    if relative < 1.0 / 3.0:
        return "early"

    if relative < 2.0 / 3.0:
        return "middle"

    return "late"


def replace_action(
    text: str,
    action: dict[str, Any] | None,
) -> str:
    if action is None:
        return text

    return (
        text[: action["start"]]
        + "<ACTION>"
        + text[action["end"] :]
    )


def normalize_channels(text: str) -> str:
    text = re.sub(
        r"\b(channel|input)\s+"
        r"(?:one|two|three|four|[1-4])\b",
        r"\1 <CHANNEL>",
        text,
        flags=re.IGNORECASE,
    )

    return text


def normalize_numeric_values(text: str) -> str:
    # Signed and unsigned numeric values.
    text = re.sub(
        r"(?<![A-Za-z])"
        r"[+\-]?\d+(?:\.\d+)?"
        r"(?![A-Za-z])",
        "<VALUE>",
        text,
    )

    # Spoken numeric values.
    text = re.sub(
        rf"\b(?:negative|minus|positive|plus)?\s*"
        rf"(?:{NUMBER_WORDS})"
        rf"(?:[\s-]+(?:{NUMBER_WORDS}))*\b",
        "<VALUE>",
        text,
        flags=re.IGNORECASE,
    )

    return text


def normalize_units(text: str) -> str:
    substitutions = (
        (
            r"\b(?:db|decibel|decibels)\b",
            "<DB_UNIT>",
        ),
        (
            r"\b(?:hz|hertz)\b",
            "<HZ_UNIT>",
        ),
        (
            r"\b(?:khz|kilohertz)\b",
            "<KHZ_UNIT>",
        ),
    )

    for pattern, replacement in substitutions:
        text = re.sub(
            pattern,
            replacement,
            text,
            flags=re.IGNORECASE,
        )

    return text


def normalize_known_semantic_values(
    text: str,
) -> str:
    """
    Normalize selected semantic slot values so the analyzer measures
    sentence structure rather than parameter identity.

    We intentionally retain many ordinary words because over-normalizing
    would make unrelated sentence structures appear equivalent.
    """

    replacements = (
        # Feature names.
        (
            r"\bautomatic gain control\b",
            "<FEATURE>",
        ),
        (
            r"\bnoise suppression\b",
            "<FEATURE>",
        ),
        (
            r"\bnoise reduction\b",
            "<FEATURE>",
        ),
        (
            r"\bcompressor\b",
            "<FEATURE>",
        ),
        (
            r"\bcompression\b",
            "<FEATURE>",
        ),
        (
            r"\bagc\b",
            "<FEATURE>",
        ),

        # Power modes.
        (
            r"\bperformance mode\b",
            "<POWER_MODE>",
        ),
        (
            r"\bnormal mode\b",
            "<POWER_MODE>",
        ),
        (
            r"\blow power mode\b",
            "<POWER_MODE>",
        ),

        # Common filter names.
        (
            r"\bhigh[- ]pass\b",
            "<FILTER>",
        ),
        (
            r"\blow[- ]pass\b",
            "<FILTER>",
        ),
        (
            r"\bband[- ]pass\b",
            "<FILTER>",
        ),
    )

    for pattern, replacement in replacements:
        text = re.sub(
            pattern,
            replacement,
            text,
            flags=re.IGNORECASE,
        )

    return text


def normalize_relations(text: str) -> str:
    """
    Semantic normalization used for contrast groups.

    This intentionally removes a limited amount of grammar that can
    distinguish otherwise comparable absolute/relative commands.
    """

    return re.sub(
        r"\b(?:to|at|by)\b",
        "<RELATION>",
        text,
        flags=re.IGNORECASE,
    )


def normalize_whitespace(text: str) -> str:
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


def flatten_intent_statistics(
    stats: IntentBalanceStatistics,
) -> dict[str, Any]:
    return {
        "intent": stats.intent,
        "example_count": stats.example_count,
        "normalized_template_count": (
            stats.template_count
        ),
        "largest_template_fraction": (
            stats.largest_template_fraction
        ),
        "action_phrase_count": (
            stats.action_phrase_count
        ),
        "largest_action_fraction": (
            stats.largest_action_fraction
        ),
        "early_action_fraction": (
            stats.early_action_fraction
        ),
        "middle_action_fraction": (
            stats.middle_action_fraction
        ),
        "late_action_fraction": (
            stats.late_action_fraction
        ),
        "supported_action_fraction": (
            stats.supported_action_fraction
        ),
        "action_not_found_fraction": (
            stats.action_not_found_fraction
        ),
    }


def flatten_contrast_statistics(
    stats: ContrastStatistics,
) -> dict[str, Any]:
    return {
        "group_name": stats.group_name,
        "intent": stats.intent,
        "example_count": stats.example_count,
        "shared_template_example_count": (
            stats.shared_template_example_count
        ),
        "shared_template_fraction": (
            stats.shared_template_fraction
        ),
    }


def flatten_validation_statistics(
    stats: ValidationCoverageStatistics,
) -> dict[str, Any]:
    return {
        "intent": stats.intent,

        "validation_example_count": (
            stats.validation_example_count
        ),

        "unseen_template_example_count": (
            stats.unseen_template_example_count
        ),

        "unseen_template_fraction": (
            stats.unseen_template_fraction
        ),

        "action_not_found_count": (
            stats.action_not_found_count
        ),

        "action_not_found_fraction": (
            stats.action_not_found_fraction
        ),

        "recognized_action_example_count": (
            stats.recognized_action_example_count
        ),

        "recognized_but_unseen_action_count": (
            stats
            .recognized_but_unseen_action_count
        ),

        "recognized_but_unseen_action_fraction": (
            stats
            .recognized_but_unseen_action_fraction
        ),
    }


def flatten_related_operation_statistics(
    stats: RelatedOperationStatistics,
) -> dict[str, Any]:
    return {
        "group_name": stats.group_name,
        "intent": stats.intent,
        "example_count": stats.example_count,
        "recognized_action_example_count": (
            stats.recognized_action_example_count
        ),
        "action_phrase_count": (
            stats.action_phrase_count
        ),
        "shared_action_phrase_count": (
            stats.shared_action_phrase_count
        ),
        "exclusive_action_phrase_count": (
            stats.exclusive_action_phrase_count
        ),
        "shared_action_example_count": (
            stats.shared_action_example_count
        ),
        "shared_action_example_fraction": (
            stats.shared_action_example_fraction
        ),
    }


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not rows:
        path.write_text(
            "",
            encoding="utf-8",
        )
        return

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


def build_findings(
    intent_statistics: list[IntentBalanceStatistics],
    contrast_statistics: list[ContrastStatistics],
    validation_statistics: list[
        ValidationCoverageStatistics
    ],
    policy: LinguisticBalancePolicy,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []

    for stats in intent_statistics:
        findings.extend(
            asdict(finding)
            for finding in validate_intent_balance(
                stats,
                policy,
            )
        )

    for stats in contrast_statistics:
        findings.extend(
            asdict(finding)
            for finding in validate_contrast_balance(
                stats,
                policy,
            )
        )

    for stats in validation_statistics:
        findings.extend(
            asdict(finding)
            for finding in validate_validation_coverage(
                stats,
                policy,
            )
        )

    return findings


def build_action_vocabulary_rows(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    counts = Counter(
        (
            row["split"],
            row["intent"],
            row["action"]
            if row["action"] is not None
            else "<NOT_FOUND>",
        )
        for row in rows
    )

    totals = Counter(
        (
            row["split"],
            row["intent"],
        )
        for row in rows
    )

    return [
        {
            "split": split,
            "intent": intent,
            "action": action,
            "count": count,
            "fraction_of_intent": (
                count / totals[(split, intent)]
            ),
        }
        for (
            split,
            intent,
            action,
        ), count in sorted(
            counts.items()
        )
    ]


def build_template_rows(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    counts = Counter(
        (
            row["split"],
            row["intent"],
            row["strict_skeleton"],
        )
        for row in rows
    )

    return [
        {
            "split": split,
            "intent": intent,
            "skeleton": skeleton,
            "count": count,
        }
        for (
            split,
            intent,
            skeleton,
        ), count in sorted(
            counts.items()
        )
    ]


def build_action_not_found_rows(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "split": row["split"],
            "intent": row["intent"],
            "text": row["text"],
            "template_family": (
                row["template_family"]
            ),
            "strict_skeleton": (
                row["strict_skeleton"]
            ),
        }
        for row in rows
        if row["action"] is None
        and row["intent"] != "UNKNOWN"
    ]


def print_summary(
    train_stats: list[IntentBalanceStatistics],
    validation_stats: list[
        ValidationCoverageStatistics
    ],
    contrast_stats: list[ContrastStatistics],
    findings: list[dict[str, Any]],
) -> None:
    validation_lookup = {
        item.intent: item
        for item in validation_stats
    }

    print()
    print("V1 Linguistic Balance Summary")
    print("=" * 110)

    print(
        f"{'Intent':<24}"
        f"{'Train':>7}"
        f"{'Templates':>11}"
        f"{'Actions':>9}"
        f"{'Top tmpl':>11}"
        f"{'Top action':>12}"
        f"{'Val tmpl':>11}"
        f"{'Val NF':>9}"
        f"{'Val unseen act':>15}"
    )

    print("-" * 110)

    for stats in train_stats:
        validation = validation_lookup.get(
            stats.intent
        )

        unseen_template = (
            validation.unseen_template_fraction
            if validation
            else 0.0
        )

        action_not_found = (
            validation.action_not_found_fraction
            if validation
            else 0.0
        )

        unseen_action = (
            validation.recognized_but_unseen_action_fraction
            if validation
            else 0.0
        )

        print(
            f"{stats.intent:<24}"
            f"{stats.example_count:>7}"
            f"{stats.template_count:>11}"
            f"{stats.action_phrase_count:>9}"
            f"{stats.largest_template_fraction:>10.1%}"
            f"{stats.largest_action_fraction:>11.1%}"
            f"{unseen_template:>10.1%}"
            f"{action_not_found:>8.1%}"
            f"{unseen_action:>14.1%}"
        )

    print()
    print("Contrast coverage")
    print("-" * 80)

    for stats in contrast_stats:
        print(
            f"{stats.group_name:<28} "
            f"{stats.intent:<20} "
            f"{stats.shared_template_example_count:>4}/"
            f"{stats.example_count:<4} "
            f"({stats.shared_template_fraction:.1%})"
        )

    error_count = sum(
        finding["severity"] == "error"
        for finding in findings
    )

    warning_count = sum(
        finding["severity"] == "warning"
        for finding in findings
    )

    print()
    print(
        "Policy findings: "
        f"{error_count} errors, "
        f"{warning_count} warnings"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Measure V1 linguistic balance across all intents "
            "and compare training with validation."
        )
    )

    parser.add_argument(
        "--train",
        type=Path,
        default=Path(
            "data/text/v1/train.jsonl"
        ),
    )

    parser.add_argument(
        "--validation",
        type=Path,
        default=Path(
            "data/text/v1/validation.jsonl"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "data/reports/"
            "linguistic_balance/v1"
        ),
    )

    args = parser.parse_args()

    train_records = load_jsonl(
        args.train
    )

    validation_records = load_jsonl(
        args.validation
    )

    print(
        f"Loaded {len(train_records)} "
        f"training records."
    )

    print(
        f"Loaded {len(validation_records)} "
        f"validation records."
    )

    policy = DEFAULT_LINGUISTIC_BALANCE_POLICY

    train_rows = analyze_records(
        train_records,
        "train",
    )

    validation_rows = analyze_records(
        validation_records,
        "validation",
    )

    train_stats = build_intent_statistics(
        train_rows
    )

    validation_stats = (
        build_validation_coverage_statistics(
            train_rows,
            validation_rows,
        )
    )

    contrast_stats = (
        build_contrast_statistics(
            train_rows
        )
    )

    related_operation_stats = (
        build_related_operation_statistics(
            train_rows
        )
    )

    findings = build_findings(
        train_stats,
        contrast_stats,
        validation_stats,
        policy,
    )

    output_dir = args.output_dir

    write_csv(
        output_dir
        / "related_operation_summary.csv",
        [
            flatten_related_operation_statistics(
                stats
            )
            for stats in related_operation_stats
        ],
    )

    write_csv(
        output_dir
        / "action_not_found_examples.csv",
        build_action_not_found_rows(
            train_rows
            + validation_rows
        ),
    )

    write_csv(
        output_dir
        / "intent_balance_summary.csv",
        [
            flatten_intent_statistics(
                stats
            )
            for stats in train_stats
        ],
    )

    write_csv(
        output_dir
        / "validation_coverage_summary.csv",
        [
            flatten_validation_statistics(
                stats
            )
            for stats in validation_stats
        ],
    )

    write_csv(
        output_dir
        / "contrast_balance_summary.csv",
        [
            flatten_contrast_statistics(
                stats
            )
            for stats in contrast_stats
        ],
    )

    write_csv(
        output_dir
        / "action_vocabulary.csv",
        build_action_vocabulary_rows(
            train_rows
            + validation_rows
        ),
    )

    write_csv(
        output_dir
        / "template_distribution.csv",
        build_template_rows(
            train_rows
            + validation_rows
        ),
    )

    write_csv(
        output_dir
        / "policy_findings.csv",
        findings,
    )

    print_summary(
        train_stats,
        validation_stats,
        contrast_stats,
        findings,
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