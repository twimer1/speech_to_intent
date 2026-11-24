from pathlib import Path

import soundfile as sf

from speech_to_intent.speech.kokoro_tts import (
    NATIVE_SAMPLE_RATE,
    TARGET_SAMPLE_RATE,
    KokoroSynthesizer,
    resample_audio,
)


NEW_VOICES = (
    "af_nicole",
    "am_onyx",
    "bf_lily",
    "bm_lewis",
)

TEST_TEXT = (
    "Set the gain on channel three to twelve decibels."
)

OUTPUT_DIR = Path(
    "tmp/speech_v2_voice_smoke"
)

KOKORO_DIR = Path(
    "src/speech_to_intent/data/models/kokoro"
)


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    synthesizer = KokoroSynthesizer(
        kokoro_dir=KOKORO_DIR,
        device="cpu",
    )

    print("Kokoro V2 voice smoke test")
    print("=" * 60)

    for voice in NEW_VOICES:
        print(f"Synthesizing {voice}...")

        result = synthesizer.synthesize(
            text=TEST_TEXT,
            voice=voice,
        )

        audio_16k = resample_audio(
            result.audio_24k,
            source_rate=NATIVE_SAMPLE_RATE,
            target_rate=TARGET_SAMPLE_RATE,
        )

        output_path = (
            OUTPUT_DIR
            / f"{voice}.wav"
        )

        sf.write(
            output_path,
            audio_16k,
            TARGET_SAMPLE_RATE,
            subtype="PCM_16",
        )

        duration_s = (
            len(audio_16k)
            / TARGET_SAMPLE_RATE
        )

        print(
            f"  PASS "
            f"duration={duration_s:.2f}s "
            f"path={output_path}"
        )

    print()
    print(
        "All requested voices synthesized successfully."
    )


if __name__ == "__main__":
    main()