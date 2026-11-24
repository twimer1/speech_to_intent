"""Regression tests for text-version-aware speech dataset paths."""

from pathlib import Path

from speech_to_intent.config.data_versions import (
    TEXT_VERSION,
    SPEECH_VERSION,
    SPEECH_DATASET_NAME,
)
from speech_to_intent.speech.audio_generator import DEFAULT_MANIFEST_DIR
from speech_to_intent.speech.manifest_generator import build_manifest_record


def test_speech_dataset_name_includes_both_versions():
    assert SPEECH_DATASET_NAME == (
        f"text_{TEXT_VERSION.lower()}_speech_{SPEECH_VERSION.lower()}"
    )


def test_audio_generator_default_manifest_dir():
    assert DEFAULT_MANIFEST_DIR == (
        Path("data/speech") / SPEECH_DATASET_NAME / "manifests"
    )


def test_manifest_audio_path(monkeypatch):
    import speech_to_intent.speech.manifest_generator as generator

    monkeypatch.setattr(generator, "render_speech_surface", lambda record: record["text"])
    monkeypatch.setattr(generator, "select_voice", lambda split, key: "test_voice")
    record = {"text": "Set channel one gain to zero dB.", "intent": "SET_GAIN"}
    manifest = build_manifest_record(record, "train", 0)
    expected_prefix = Path("data/speech") / SPEECH_DATASET_NAME / "train"
    assert Path(manifest["audio_path"]).parent == expected_prefix
    assert Path(manifest["audio_path"]).name == f"{manifest['manifest_id']}.wav"
