"""Versioned conversion from canonical text to TTS-facing spoken text."""
from __future__ import annotations
import hashlib
import re
from typing import Any, Mapping

SPEECH_SURFACE_VERSION = "1.1"

_HZ = re.compile(r"\b(?P<value>\d+)\s*Hz\b", re.IGNORECASE)
_KHZ = re.compile(r"\b(?P<value>\d+)\s*kHz\b", re.IGNORECASE)
_AGC = re.compile(r"\bAGC\b")
_DB = re.compile(r"\bdB\b")

def _int_to_words(n: int) -> str:
    ones = ["zero","one","two","three","four","five","six","seven","eight","nine",
            "ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen",
            "seventeen","eighteen","nineteen"]
    tens = ["","","twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety"]
    if n < 0 or n >= 1_000_000:
        raise ValueError(f"Unsupported integer: {n}")
    if n < 20:
        return ones[n]
    if n < 100:
        q, r = divmod(n, 10)
        return tens[q] if not r else f"{tens[q]} {ones[r]}"
    if n < 1000:
        q, r = divmod(n, 100)
        head = f"{ones[q]} hundred"
        return head if not r else f"{head} {_int_to_words(r)}"
    q, r = divmod(n, 1000)
    head = f"{_int_to_words(q)} thousand"
    return head if not r else f"{head} {_int_to_words(r)}"

def _stable_index(record: Mapping[str, Any], key: str, count: int) -> int:
    payload = "|".join([
        SPEECH_SURFACE_VERSION,
        key,
        str(record.get("text", "")),
        str(record.get("template_family", "")),
        str(record.get("intent", "")),
        str(record.get("cutoff_hz", "")),
    ])
    digest = hashlib.sha256(payload.encode()).digest()
    return int.from_bytes(digest[:8], "big") % count


def _render_db(record: dict) -> str:
    variants = ("D B", "decibels")
    index = _stable_index(record, "db_variant", len(variants))
    return variants[index]


def _render_khz(match: re.Match[str], record: Mapping[str, Any]) -> str:
    written_khz = int(match.group("value"))
    cutoff_hz = int(record.get("cutoff_hz") or written_khz * 1000)

    if cutoff_hz % 1000 == 0:
        khz = cutoff_hz // 1000
        variants = (
            f"{_int_to_words(khz)} kilohertz",
            f"{_int_to_words(khz)} K hertz",
            f"{_int_to_words(cutoff_hz)} hertz",
        )
        return variants[_stable_index(record, f"khz:{cutoff_hz}", len(variants))]

    return f"{_int_to_words(cutoff_hz)} hertz"

def _render_hz(match: re.Match[str], record: Mapping[str, Any]) -> str:
    written_hz = int(match.group("value"))
    value = int(record.get("cutoff_hz") or written_hz)
    return f"{_int_to_words(value)} hertz"

def render_speech_surface(record: Mapping[str, Any]) -> str:
    source = str(record["text"])
    rendered = _KHZ.sub(lambda m: _render_khz(m, record), source)
    rendered = _HZ.sub(lambda m: _render_hz(m, record), rendered)
    rendered = _AGC.sub("A G C", rendered)
    rendered = _DB.sub(lambda _: _render_db(record), rendered)
    return rendered
