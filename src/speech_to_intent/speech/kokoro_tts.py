from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import torch
from kokoro import KModel, KPipeline
from scipy.signal import resample_poly


KOKORO_REPO_ID = "hexgrad/Kokoro-82M"
NATIVE_SAMPLE_RATE = 24_000
TARGET_SAMPLE_RATE = 16_000


def lang_code_for_voice(voice: str) -> str:
    if voice.startswith(("af_", "am_")):
        return "a"
    if voice.startswith(("bf_", "bm_")):
        return "b"
    raise ValueError(f"Unsupported English Kokoro voice: {voice}")


def resample_audio(
    audio: np.ndarray,
    source_rate: int = NATIVE_SAMPLE_RATE,
    target_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError(f"Expected mono 1-D audio, got shape {audio.shape}")
    if source_rate == target_rate:
        return audio
    factor = gcd(source_rate, target_rate)
    return np.asarray(
        resample_poly(audio, target_rate // factor, source_rate // factor),
        dtype=np.float32,
    )


@dataclass(frozen=True)
class SynthesisResult:
    audio_24k: np.ndarray
    graphemes: str
    phonemes: str


class KokoroSynthesizer:
    """Local-only Kokoro wrapper for V1 speech-dataset generation."""

    def __init__(self, kokoro_dir: Path, *, device: str = "cpu") -> None:
        self.kokoro_dir = Path(kokoro_dir)
        self.device = device

        self.config_path = self.kokoro_dir / "config.json"
        self.model_path = self.kokoro_dir / "kokoro-v1_0.pth"
        self.voices_dir = self.kokoro_dir / "voices"

        self._validate_assets()

        self.model = (
            KModel(
                repo_id=KOKORO_REPO_ID,
                config=str(self.config_path),
                model=str(self.model_path),
            )
            .to(self.device)
            .eval()
        )

        self._pipelines: dict[str, KPipeline] = {}
        self._voice_tensors: dict[str, torch.Tensor] = {}

    def _validate_assets(self) -> None:
        required = [self.config_path, self.model_path, self.voices_dir]
        missing = [path for path in required if not path.exists()]
        if missing:
            formatted = "\n".join(f"  - {path}" for path in missing)
            raise FileNotFoundError(
                "Missing required local Kokoro assets:\n" + formatted
            )

    def _pipeline(self, lang_code: str) -> KPipeline:
        if lang_code not in self._pipelines:
            self._pipelines[lang_code] = KPipeline(
                lang_code=lang_code,
                model=self.model,
                device=self.device,
            )
        return self._pipelines[lang_code]

    def _voice_tensor(self, voice: str) -> torch.Tensor:
        if voice not in self._voice_tensors:
            voice_path = self.voices_dir / f"{voice}.pt"
            if not voice_path.is_file():
                raise FileNotFoundError(
                    f"Local Kokoro voice file not found: {voice_path}"
                )

            self._voice_tensors[voice] = torch.load(
                voice_path,
                map_location=self.device,
                weights_only=True,
            )

        return self._voice_tensors[voice]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> SynthesisResult:
        if not text.strip():
            raise ValueError("TTS text must not be empty.")

        lang_code = lang_code_for_voice(voice)
        pipeline = self._pipeline(lang_code)
        voice_tensor = self._voice_tensor(voice)

        chunks: list[np.ndarray] = []
        graphemes: list[str] = []
        phonemes: list[str] = []

        for gs, ps, audio in pipeline(
            text,
            voice=voice_tensor,
            speed=speed,
            split_pattern=r"\n+",
        ):
            if audio is None:
                continue

            chunk = np.asarray(audio, dtype=np.float32).reshape(-1)
            if chunk.size == 0:
                continue

            chunks.append(chunk)
            graphemes.append(str(gs))
            phonemes.append(str(ps))

        if not chunks:
            raise RuntimeError(
                f"Kokoro returned no audio for voice={voice!r}, text={text!r}"
            )

        return SynthesisResult(
            audio_24k=np.concatenate(chunks),
            graphemes=" | ".join(graphemes),
            phonemes=" | ".join(phonemes),
        )
