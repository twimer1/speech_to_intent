from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from speech_to_intent.preprocessing.features import (
    SAMPLE_RATE,
    WIN_LENGTH,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    F_MIN,
    F_MAX,
    LOG_EPSILON,
    load_waveform,
    compute_power_spectrogram,
    compute_mel_spectrogram_from_power,
    compute_log_mel_spectrogram_from_mel,
)
from speech_to_intent.preprocessing.normalization import (
    load_normalization_statistics,
    normalize_log_mel,
)
from speech_to_intent.preprocessing.frontend import (
    compute_normalized_log_mel_spectrogram,
)


SPEECH_ROOT = Path("data/speech")

NORMALIZATION_PATH = Path(
    "data/preprocessing/v1_normalization.json"
)

OUTPUT_ROOT = Path(
    "data/preprocessing/reference/v1"
)

SPLITS = (
    "train",
    "validation",
    "test",
)


def find_reference_wav(
    split: str,
) -> Path:
    wav_files = sorted(
        (SPEECH_ROOT / split).rglob("*.wav")
    )

    if not wav_files:
        raise FileNotFoundError(
            f"No WAV files found for split: {split}"
        )

    return wav_files[0]


def to_numpy(
    tensor,
) -> np.ndarray:
    return (
        tensor.detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )


def export_reference(
    split: str,
    mean,
    inv_std,
) -> None:
    wav_path = find_reference_wav(
        split
    )

    waveform = load_waveform(
        wav_path
    )

    power = compute_power_spectrogram(
        waveform
    )

    mel = compute_mel_spectrogram_from_power(
        power
    )

    log_mel = compute_log_mel_spectrogram_from_mel(
        mel
    )

    normalized_log_mel = normalize_log_mel(
        log_mel=log_mel,
        mean=mean,
        inv_std=inv_std,
    )

    output_dir = (
        OUTPUT_ROOT / split
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez(
        output_dir / "reference.npz",
        waveform=to_numpy(
            waveform
        ),
        power=to_numpy(
            power
        ),
        mel=to_numpy(
            mel
        ),
        log_mel=to_numpy(
            log_mel
        ),
        normalized_log_mel=to_numpy(
            normalized_log_mel
        ),
    )

    metadata = {
        "version": "1.0",
        "split": split,
        "source_wav": wav_path.as_posix(),
        "normalization_artifact": (
            NORMALIZATION_PATH.as_posix()
        ),
        "dtype": "float32",
        "preprocessing": {
            "sample_rate": SAMPLE_RATE,
            "win_length": WIN_LENGTH,
            "hop_length": HOP_LENGTH,
            "n_fft": N_FFT,
            "n_mels": N_MELS,
            "f_min": F_MIN,
            "f_max": F_MAX,
            "log_epsilon": LOG_EPSILON,
        },
        "shapes": {
            "waveform": list(
                waveform.shape
            ),
            "power": list(
                power.shape
            ),
            "mel": list(
                mel.shape
            ),
            "log_mel": list(
                log_mel.shape
            ),
            "normalized_log_mel": list(
                normalized_log_mel.shape
            ),
        },
    }

    with (
        output_dir / "metadata.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
        )

    print(
        f"[{split}]"
    )
    print(
        f"  source: {wav_path}"
    )
    print(
        f"  waveform: {tuple(waveform.shape)}"
    )
    print(
        f"  power: {tuple(power.shape)}"
    )
    print(
        f"  mel: {tuple(mel.shape)}"
    )
    print(
        f"  log_mel: {tuple(log_mel.shape)}"
    )
    print(
        f"  normalized: "
        f"{tuple(normalized_log_mel.shape)}"
    )
    print(
        f"  output: {output_dir}"
    )


def main() -> None:
    mean, inv_std = (
        load_normalization_statistics(
            NORMALIZATION_PATH
        )
    )

    for split in SPLITS:
        export_reference(
            split=split,
            mean=mean,
            inv_std=inv_std,
        )

    print()
    print(
        "Preprocessing reference data exported."
    )


if __name__ == "__main__":
    main()