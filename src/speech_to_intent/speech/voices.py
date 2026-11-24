"""Versioned V1 speaker assignment policy."""
from __future__ import annotations
import hashlib

VOICE_ASSIGNMENT_VERSION_BY_SPLIT = {
    "train": "2.1",
    "validation": "1.0",
    "test": "1.0",
}

VOICES_BY_SPLIT = {
    "train": ("bm_lewis", "bf_lily", "am_onyx", "af_nova", "af_heart", "am_fenrir", "bf_emma"),
    "validation": ("af_bella", "bm_george"),
    "test": ("am_michael",),
}

def select_voice(split: str, stable_key: str) -> str:
    try:
        voices = VOICES_BY_SPLIT[split]
    except KeyError as exc:
        raise ValueError(f"Unknown dataset split: {split!r}") from exc
    assignment_version = (VOICE_ASSIGNMENT_VERSION_BY_SPLIT[split])
    digest = hashlib.sha256(f"{assignment_version}|{split}|{stable_key}".encode()).digest()
    return voices[int.from_bytes(digest[:8], "big") % len(voices)]
