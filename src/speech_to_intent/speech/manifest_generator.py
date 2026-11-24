"""Generate speech manifests from version-selected canonical text JSONL files."""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .speech_surface import SPEECH_SURFACE_VERSION, render_speech_surface
from .voices import VOICE_ASSIGNMENT_VERSION_BY_SPLIT, VOICES_BY_SPLIT, select_voice
from speech_to_intent.config.data_versions import (
    TEXT_VERSION,
    SPEECH_VERSION,
    SPEECH_DATASET_NAME,
)

MANIFEST_VERSION = "1.0"
TTS_ENGINE = "kokoro-82m"
SPLITS = ("train", "validation", "test")

_ID_FIELDS = (
    "text","intent","channel","gain_db","direction","amount_db","filter_type",
    "cutoff_hz","feature","threshold_db","power_mode","query_target",
    "reset_scope","template_family",
)

def _stable_key(record: dict[str, Any]) -> str:
    payload = {k: record.get(k) for k in _ID_FIELDS}
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()

def build_manifest_record(record: dict[str, Any], split: str, source_index: int) -> dict[str, Any]:
    key = _stable_key(record)
    manifest_id = hashlib.sha256(
        f"{MANIFEST_VERSION}|{split}|{key}".encode()
    ).hexdigest()[:20]

    out = dict(record)
    out.update({
        "manifest_id": manifest_id,
        "split": split,
        "source_index": source_index,
        "source_text": record["text"],
        "tts_text": render_speech_surface(record),
        "voice": select_voice(split, key),
        "manifest_version": MANIFEST_VERSION,
        "speech_surface_version": SPEECH_SURFACE_VERSION,
        "voice_assignment_versions": {split: VOICE_ASSIGNMENT_VERSION_BY_SPLIT[split] for split in SPLITS},
        "tts_engine": TTS_ENGINE,
        "audio_path": f"data/speech/{SPEECH_DATASET_NAME}/{split}/{manifest_id}.wav",
    })
    return out

def generate_split(input_path: Path, output_path: Path, split: str) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    voices = Counter()
    changed = 0
    total = 0

    with input_path.open(encoding="utf-8") as src, output_path.open("w", encoding="utf-8") as dst:
        for index, line in enumerate(src):
            if not line.strip():
                continue
            record = json.loads(line)
            manifest = build_manifest_record(record, split, index)
            dst.write(json.dumps(manifest, ensure_ascii=False) + "\n")
            total += 1
            voices[manifest["voice"]] += 1
            changed += manifest["source_text"] != manifest["tts_text"]

    return {
        "split": split,
        "records": total,
        "speech_surface_changes": changed,
        "voice_counts": dict(sorted(voices.items())),
        "allowed_voices": list(VOICES_BY_SPLIT[split]),
        "output": str(output_path),
    }

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, default=Path("data/text"))
    p.add_argument("--output-dir", type=Path, default=Path("data/speech"))
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    args = p.parse_args()

    summaries = []
    for split in args.splits:
        inp = args.input_dir / TEXT_VERSION / f"{split}.jsonl"
        out = args.output_dir / SPEECH_DATASET_NAME / "manifests" / f"{split}.jsonl"
        if not inp.exists():
            raise FileNotFoundError(inp)
        summaries.append(generate_split(inp, out, split))

    print(json.dumps({
        "manifest_version": MANIFEST_VERSION,
        "speech_surface_version": SPEECH_SURFACE_VERSION,
        "voice_assignment_versions": {split: VOICE_ASSIGNMENT_VERSION_BY_SPLIT[split] for split in SPLITS},
        "tts_engine": TTS_ENGINE,
        "splits": summaries,
    }, indent=2))

if __name__ == "__main__":
    main()
