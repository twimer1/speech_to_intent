from pathlib import Path
import json

import numpy as np
import soundfile as sf

from speech_to_intent.speech.speech_validator import validate_split


def _write_manifest(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def test_valid_wav_passes(tmp_path):
    wav_path = tmp_path / "sample.wav"
    sf.write(wav_path, np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
    manifest = tmp_path / "train.jsonl"
    _write_manifest(manifest, {
        "manifest_id": "abc123",
        "split": "train",
        "tts_text": "test",
        "voice": "af_heart",
        "audio_path": str(wav_path),
    })
    report = validate_split(manifest, "train")
    assert report.ok
    assert report.valid_audio_files == 1


def test_wrong_sample_rate_fails(tmp_path):
    wav_path = tmp_path / "sample.wav"
    sf.write(wav_path, np.zeros(8000, dtype=np.float32), 8000, subtype="PCM_16")
    manifest = tmp_path / "train.jsonl"
    _write_manifest(manifest, {
        "manifest_id": "abc123",
        "split": "train",
        "tts_text": "test",
        "voice": "af_heart",
        "audio_path": str(wav_path),
    })
    report = validate_split(manifest, "train")
    assert not report.ok
    assert any("sample_rate" in error for error in report.errors)


def test_invalid_voice_fails(tmp_path):
    wav_path = tmp_path / "sample.wav"
    sf.write(wav_path, np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
    manifest = tmp_path / "train.jsonl"
    _write_manifest(manifest, {
        "manifest_id": "abc123",
        "split": "train",
        "tts_text": "test",
        "voice": "am_michael",
        "audio_path": str(wav_path),
    })
    report = validate_split(manifest, "train")
    assert not report.ok
    assert any("not allowed" in error for error in report.errors)
