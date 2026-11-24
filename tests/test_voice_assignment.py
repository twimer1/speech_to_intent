from speech_to_intent.speech.voices import VOICES_BY_SPLIT, select_voice

def test_voice_assignment_is_deterministic():
    assert select_voice("train", "abc") == select_voice("train", "abc")

def test_voice_stays_within_split():
    for split in VOICES_BY_SPLIT:
        assert select_voice(split, "record-key") in VOICES_BY_SPLIT[split]
