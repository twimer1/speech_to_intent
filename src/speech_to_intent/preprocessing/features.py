from __future__ import annotations

from pathlib import Path

import soundfile as sf
import torch

from speech_to_intent.preprocessing.mel_filterbank import (
    create_mel_filterbank,
)


SAMPLE_RATE = 16_000
WIN_LENGTH = 400
HOP_LENGTH = 160
N_FFT = 512
N_MELS = 40
F_MIN = 20.0
F_MAX = 8_000.0
LOG_EPSILON = 1e-10


def load_waveform(
    path: Path,
) -> torch.Tensor:
    """
    Load a 16 kHz mono waveform.

    Returns:
        Tensor with shape [samples].
    """

    audio, sample_rate = sf.read(
        path,
        dtype="float32",
        always_2d=False,
    )

    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Expected {SAMPLE_RATE} Hz audio, "
            f"got {sample_rate} Hz"
        )

    waveform = torch.from_numpy(audio)

    if waveform.ndim != 1:
        raise ValueError(
            f"Expected mono audio, "
            f"got shape {tuple(waveform.shape)}"
        )

    return waveform


def compute_power_spectrogram(
    waveform: torch.Tensor,
) -> torch.Tensor:
    """
    Compute the power spectrogram using explicit
    400-sample framing.

    Processing:
        1. Extract overlapping 400-sample frames.
        2. Apply a 400-point Hann window.
        3. Zero-pad each frame to 512 samples.
        4. Compute a 512-point real FFT.
        5. Convert the complex FFT output to power.

    Returns:
        Tensor with shape [257, time_frames].
    """

    if waveform.ndim != 1:
        raise ValueError(
            f"Expected 1-D mono waveform, "
            f"got shape {tuple(waveform.shape)}"
        )

    if waveform.numel() < WIN_LENGTH:
        raise ValueError(
            f"Waveform must contain at least "
            f"{WIN_LENGTH} samples"
        )

    # Shape: [time_frames, 400]
    frames = waveform.unfold(
        dimension=0,
        size=WIN_LENGTH,
        step=HOP_LENGTH,
    )

    window = torch.hann_window(
        WIN_LENGTH,
        dtype=waveform.dtype,
        device=waveform.device,
    )

    windowed_frames = frames * window

    # torch.fft.rfft() performs a 512-point FFT and
    # implicitly zero-pads each 400-sample frame.
    spectrum = torch.fft.rfft(
        windowed_frames,
        n=N_FFT,
        dim=-1,
    )

    # |X|^2 = real^2 + imaginary^2
    power = spectrum.abs().pow(2)

    # Current shape: [time_frames, 257]
    # Desired shape: [257, time_frames]
    return power.transpose(0, 1)


def compute_mel_spectrogram_from_power(
    power: torch.Tensor,
) -> torch.Tensor:
    """
    Convert a power spectrogram to a Mel spectrogram.

    Args:
        power:
            Power spectrogram shaped
            [257, time_frames].

    Returns:
        Mel spectrogram shaped
        [40, time_frames].
    """

    if power.ndim != 2:
        raise ValueError(
            f"Expected 2-D power spectrogram, "
            f"got shape {tuple(power.shape)}"
        )

    expected_bins = (
        N_FFT // 2
    ) + 1

    if power.shape[0] != expected_bins:
        raise ValueError(
            f"Expected {expected_bins} FFT bins, "
            f"got {power.shape[0]}"
        )

    filterbank = create_mel_filterbank(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        n_mels=N_MELS,
        f_min=F_MIN,
        f_max=F_MAX,
    ).to(
        dtype=power.dtype,
        device=power.device,
    )

    return filterbank @ power


def compute_mel_spectrogram(
    waveform: torch.Tensor,
) -> torch.Tensor:
    """
    Compute a Mel spectrogram directly from a waveform.

    Returns:
        Tensor with shape [40, time_frames].
    """

    power = compute_power_spectrogram(
        waveform
    )

    return compute_mel_spectrogram_from_power(
        power
    )


def compute_log_mel_spectrogram_from_mel(
    mel: torch.Tensor,
) -> torch.Tensor:
    """
    Apply natural-log compression to Mel features.

    Args:
        mel:
            Mel spectrogram shaped
            [40, time_frames].

    Returns:
        Natural-log Mel spectrogram shaped
        [40, time_frames].
    """

    if mel.ndim != 2:
        raise ValueError(
            f"Expected 2-D Mel spectrogram, "
            f"got shape {tuple(mel.shape)}"
        )

    if mel.shape[0] != N_MELS:
        raise ValueError(
            f"Expected {N_MELS} Mel bins, "
            f"got {mel.shape[0]}"
        )

    mel = torch.clamp(
        mel,
        min=LOG_EPSILON,
    )

    return torch.log(
        mel
    )


def compute_log_mel_spectrogram(
    waveform: torch.Tensor,
) -> torch.Tensor:
    """
    Compute a 40-band natural-log Mel spectrogram
    directly from a waveform.

    Returns:
        Tensor with shape [40, time_frames].
    """

    mel = compute_mel_spectrogram(
        waveform
    )

    return compute_log_mel_spectrogram_from_mel(
        mel
    )