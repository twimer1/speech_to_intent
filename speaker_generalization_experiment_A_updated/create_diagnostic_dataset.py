"""Build an independent, paired speaker-generalization diagnostic dataset.

Run from speech_to_intent repository root with PYTHONPATH=src (or editable install).
Does NOT change official train/validation/test datasets or synthesize WAVs.
The original Text V2 candidate grammar is reused without generating official splits.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Required official manifest not found: {path}")
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def build_dataset(args: argparse.Namespace) -> dict:
    # Delay project imports so --help works without installing the project.
    from speech_to_intent.data.dataset_schema import Intent, validate_record
    from speech_to_intent.data.generator import _records_for_family
    from speech_to_intent.data.templates import DatasetSplit, get_template_families
    from speech_to_intent.speech.speech_surface import render_speech_surface

    official = {name: load_jsonl(args.manifest_dir / f"{name}.jsonl")
                for name in ("train", "validation", "test")}
    used_text = {normalize(r.get("source_text", r.get("text", "")))
                 for rows in official.values() for r in rows}
    used_tts = {normalize(r.get("tts_text", ""))
                for rows in official.values() for r in rows}
    train_voices = sorted({r["voice"] for r in official["train"]})
    unseen_voices = list(dict.fromkeys(args.unseen_voices))
    if not unseen_voices or len(unseen_voices) != len(args.unseen_voices):
        raise ValueError("--unseen-voices must contain distinct voice IDs")
    test_voices = {r["voice"] for r in official["test"]}
    if not train_voices or not unseen_voices:
        raise ValueError("Missing training or validation voice IDs")
    validation_voices = {r["voice"] for r in official["validation"]}
    if set(train_voices) & validation_voices or set(train_voices) & test_voices or validation_voices & test_voices:
        raise ValueError("Official speaker sets overlap")
    forbidden = set(train_voices) | validation_voices | test_voices
    reused = set(unseen_voices) & forbidden
    if reused:
        raise ValueError(f"Diagnostic unseen voices must be unused in official splits: {sorted(reused)}")

    # Reuse the accepted Text V2 grammar. Pool candidates by family so the
    # diagnostic isn't dominated by high-combinatorics families.
    rng = random.Random(args.seed)
    per_family = defaultdict(list)
    # Generator iterates valid candidate combinations; reservoir memory is bounded.
    families = get_template_families(split=DatasetSplit.TRAIN)
    for family in families:
        reservoir = []
        seen = 0
        for candidate in _records_for_family(family):
            if normalize(candidate.text) in used_text:
                continue
            tts = render_speech_surface(candidate.to_dict())
            if normalize(tts) in used_tts:
                continue
            seen += 1
            if len(reservoir) < args.pool_per_family:
                reservoir.append(candidate)
            else:
                j = rng.randrange(seen)
                if j < args.pool_per_family:
                    reservoir[j] = candidate
        rng.shuffle(reservoir)
        per_family[family.intent.value].append(reservoir)

    selected = []
    selected_spoken = set()
    for intent in Intent:
        groups = per_family[intent.value]
        if not groups:
            raise ValueError(f"No candidate families for {intent.value}")
        chosen = []
        seen_text = set()
        # Round-robin across families for structural diversity.
        while len(chosen) < args.per_intent and any(groups):
            for group in groups:
                while group:
                    row = group.pop()
                    text = normalize(row.text)
                    spoken = normalize(render_speech_surface(row.to_dict()))
                    if text not in seen_text and spoken not in selected_spoken:
                        chosen.append(row)
                        seen_text.add(text)
                        selected_spoken.add(spoken)
                        break
                if len(chosen) == args.per_intent:
                    break
        if len(chosen) != args.per_intent:
            raise ValueError(f"Insufficient new candidates for {intent.value}: "
                             f"{len(chosen)} of {args.per_intent}; increase --pool-per-family")
        selected.extend(chosen)
    # Make global text deduplication explicit (different intents should not share text).
    if len({normalize(r.text) for r in selected}) != len(selected):
        raise ValueError("Diagnostic selected duplicate text across intents")
    for r in selected:
        validate_record(r)
    selected.sort(key=lambda r: (r.intent.value, r.text))

    root = args.output_dir
    paths = [root / "text.jsonl", root / "familiar" / "validation.jsonl",
             root / "unseen" / "validation.jsonl", root / "experiment_metadata.json"]
    if not args.overwrite and any(p.exists() for p in paths):
        raise FileExistsError("Diagnostic files already exist; use --overwrite intentionally")

    text_rows, familiar_rows, unseen_rows = [], [], []
    for idx, record in enumerate(selected):
        semantic = record.to_dict()
        text_rows.append(semantic)
        tts_text = render_speech_surface(semantic)
        # Cycle within each intent to prevent intent/voice correlation.
        within_intent = idx % args.per_intent
        # Rotate the voice assignment by intent as well.
        intent_index = list(Intent).index(record.intent)
        familiar_voice = train_voices[(within_intent + intent_index) % len(train_voices)]
        unseen_voice = unseen_voices[(within_intent + intent_index) % len(unseen_voices)]
        pair_id = hashlib.sha256(f"speaker_probe_v1|{record.text}|{args.seed}".encode()).hexdigest()[:20]
        for arm, voice, destination in (
            ("familiar", familiar_voice, familiar_rows),
            ("unseen", unseen_voice, unseen_rows),
        ):
            uid = hashlib.sha256(f"{pair_id}|{arm}|{voice}".encode()).hexdigest()[:20]
            row = dict(semantic)
            row.update({
                "manifest_id": uid,
                "split": "validation",  # Existing generator CLI expects this literal.
                "source_index": idx,
                "source_text": record.text,
                "tts_text": tts_text,
                "voice": voice,
                "tts_engine": "kokoro-82m",
                "manifest_version": "speaker_probe_v1",
                "probe_id": pair_id,
                "probe_arm": arm,
                "audio_path": (root / "audio" / arm / f"{uid}.wav").as_posix(),
            })
            destination.append(row)
    assert len(text_rows) == len(familiar_rows) == len(unseen_rows)
    for a, b in zip(familiar_rows, unseen_rows):
        assert a["probe_id"] == b["probe_id"]
        assert a["tts_text"] == b["tts_text"]
        assert a["voice"] != b["voice"]
        assert all(a.get(field) == b.get(field) for field in (
            "intent", "channel", "gain_db", "direction", "amount_db",
            "filter_type", "cutoff_hz", "feature", "threshold_db",
            "power_mode", "query_target", "reset_scope"))
    metadata = {
        "experiment": "speaker_generalization_v1", "seed": args.seed,
        "unique_text_commands": len(selected), "paired_wavs_to_generate": 2 * len(selected),
        "intent_counts": dict(Counter(r.intent.value for r in selected)),
        "familiar_voice_counts": dict(Counter(r["voice"] for r in familiar_rows)),
        "unseen_voice_counts": dict(Counter(r["voice"] for r in unseen_rows)),
        "source_manifest_directory": str(args.manifest_dir),
        "test_voice_ids_reserved": sorted(test_voices),
        "new_diagnostic_unseen_voices": unseen_voices,
        "exact_text_and_tts_excluded_from_official_splits": True,
        "same_tts_and_semantic_labels_across_pairs": True,
        "notes": ["Diagnostic only; never use for training or checkpoint selection.",
                  "Unseen voices are new voices absent from all official splits.",
                  "This probe is new text drawn from existing Text V2 grammar; not independent new grammar."],
    }
    write_jsonl(paths[0], text_rows)
    write_jsonl(paths[1], familiar_rows)
    write_jsonl(paths[2], unseen_rows)
    paths[3].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-dir", type=Path, default=Path("data/speech/v2/manifests"))
    p.add_argument("--output-dir", type=Path,
                   default=Path("data/diagnostics/speaker_generalization_v1"))
    p.add_argument("--unseen-voices", nargs="+",
                   default=["af_sarah", "am_puck", "bf_isabella", "bm_fable"],
                   help="New Kokoro voice IDs not used in train/validation/test")
    p.add_argument("--per-intent", type=int, default=20)
    p.add_argument("--pool-per-family", type=int, default=40)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.per_intent <= 0 or args.pool_per_family <= 0:
        p.error("--per-intent and --pool-per-family must be positive")
    print(json.dumps(build_dataset(args), indent=2))


if __name__ == "__main__":
    main()
