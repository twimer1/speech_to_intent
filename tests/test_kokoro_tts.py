import numpy as np
import pytest

from speech_to_intent.speech.kokoro_tts import (
    lang_code_for_voice,
    resample_audio,
)


def test_lang_code_for_american_voice():
    assert lang_code_for_voice("af_heart") == "a"
    assert lang_code_for_voice("am_fenrir") == "a"


def test_lang_code_for_british_voice():
    assert lang_code_for_voice("bf_emma") == "b"
    assert lang_code_for_voice("bm_george") == "b"


def test_lang_code_rejects_unknown_voice():
    with pytest.raises(ValueError):
        lang_code_for_voice("xx_unknown")


def test_resample_audio_24k_to_16k():
    audio = np.zeros(24_000, dtype=np.float32)
    result = resample_audio(audio, 24_000, 16_000)

    assert result.dtype == np.float32
    assert len(result) == 16_000


def test_resample_audio_requires_mono():
    audio = np.zeros((100, 2), dtype=np.float32)

    with pytest.raises(ValueError):
        resample_audio(audio, 24_000, 16_000)
