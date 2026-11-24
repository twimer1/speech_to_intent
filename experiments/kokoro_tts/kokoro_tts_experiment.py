#!/usr/bin/env python3
from __future__ import annotations

import argparse, csv, json, time
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from kokoro import KPipeline

from pathlib import Path

from kokoro import KModel, KPipeline

MODEL_DIR = Path(__file__).parent / "models"
VOICE_DIR = MODEL_DIR / "voices"

model = KModel(
    repo_id="hexgrad/Kokoro-82M",
    config=str(MODEL_DIR / "config.json"),
    model=str(MODEL_DIR / "kokoro-v1_0.pth"),
).to("cpu").eval()


NATIVE_SAMPLE_RATE = 24000
TARGET_SAMPLE_RATE = 16000

DEFAULT_VOICES = (
    "af_heart",
    "af_bella",
    "am_fenrir",
    "am_michael",
    "bf_emma",
    "bm_george",
)


@dataclass(frozen=True)
class VoiceSpec:
    name: str
    lang_code: str

def lang_code_for_voice(voice: str) -> str:
    if voice.startswith(("af_", "am_")):
        return "a"
    if voice.startswith(("bf_", "bm_")):
        return "b"
    raise ValueError(f"Unsupported English voice: {voice}")

def load_utterances(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def resample_audio(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return np.asarray(audio, dtype=np.float32)
    factor = gcd(source_rate, target_rate)
    return np.asarray(
        resample_poly(audio, target_rate // factor, source_rate // factor),
        dtype=np.float32,
    )

def synthesize_one(pipeline: KPipeline, text: str, voice: str):
    chunks, graphemes, phonemes = [], [], []
    for gs, ps, audio in pipeline(text, voice=voice):
        chunks.append(np.asarray(audio, dtype=np.float32))
        graphemes.append(str(gs))
        phonemes.append(str(ps))
    if not chunks:
        raise RuntimeError(f"No audio returned for {text!r}")
    return np.concatenate(chunks), " | ".join(graphemes), " | ".join(phonemes)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--utterances", type=Path, default=Path(__file__).with_name("utterances.json"))
    parser.add_argument("--output", type=Path, default=Path("data/experiments/kokoro_eval"))
    parser.add_argument("--voices", nargs="+", default=list(DEFAULT_VOICES))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    utterances = load_utterances(args.utterances)
    voices = list(args.voices)
    if args.smoke:
        utterances = utterances[:4]
        voices = voices[:2]

    native_dir = args.output / "native_24k"
    canonical_dir = args.output / "canonical_16k"
    native_dir.mkdir(parents=True, exist_ok=True)
    canonical_dir.mkdir(parents=True, exist_ok=True)

    specs = [VoiceSpec(v, lang_code_for_voice(v)) for v in voices]
    pipelines = {
        c: KPipeline(
            lang_code=c,
            repo_id="hexgrad/Kokoro-82M",
            model=model,
            device="cpu",
        )
        for c in sorted({s.lang_code for s in specs})
    }

    rows = []
    total = len(utterances) * len(specs)
    n = 0
    required_files = [
        MODEL_DIR / "config.json",
        MODEL_DIR / "kokoro-v1_0.pth",
        *[VOICE_DIR / f"{voice}.pt" for voice in voices],
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(f"Required local Kokoro file not found: {path}")
    
    for spec in specs:
        for u in utterances:
            n += 1
            print(f"[{n:03d}/{total:03d}] {spec.name}: {u['text']}")
            t0 = time.perf_counter()
            voice_path = VOICE_DIR / f"{spec.name}.pt"
            audio24, gs, ps = synthesize_one(pipelines[spec.lang_code], u["text"], str(voice_path),)
            synth_s = time.perf_counter() - t0
            audio16 = resample_audio(audio24, NATIVE_SAMPLE_RATE, TARGET_SAMPLE_RATE)

            stem = f"{u['id']}__{spec.name}"
            p24 = native_dir / f"{stem}.wav"
            p16 = canonical_dir / f"{stem}.wav"
            sf.write(p24, audio24, NATIVE_SAMPLE_RATE, subtype="PCM_16")
            sf.write(p16, audio16, TARGET_SAMPLE_RATE, subtype="PCM_16")

            rows.append({
                "utterance_id":u["id"],
                "category":u["category"],
                "voice":spec.name,
                "lang_code":spec.lang_code,
                "text":u["text"],
                "graphemes":gs,
                "phonemes":ps,
                "duration_s":round(len(audio24)/NATIVE_SAMPLE_RATE, 4),
                "synthesis_time_s":round(synth_s, 4),
                "peak_abs":round(float(np.max(np.abs(audio16))), 6),
                "rms":round(float(np.sqrt(np.mean(np.square(audio16)))), 6),
                "wav_24k":str(p24),
                "wav_16k":str(p16),
            })

    meta = args.output/"metadata.csv"
    with meta.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    review_fields = [
        "utterance_id","category","voice","text","duration_s","wav_16k",
        "pronunciation_ok","voice_quality_1_to_5","artifacts_or_notes"
    ]
    with (args.output/"listening_review.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=review_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k:r.get(k,"") for k in review_fields})

    durations = [r["duration_s"] for r in rows]
    print(f"Generated {len(rows)} clips")
    print(f"Duration min/avg/max: {min(durations):.2f} / {sum(durations)/len(durations):.2f} / {max(durations):.2f} s")
    print(f"Output: {args.output}")

if __name__ == "__main__":
    main()
