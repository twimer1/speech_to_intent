import math

import torch


def hz_to_mel(frequency_hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + frequency_hz / 700.0)


def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (torch.pow(10.0, mel / 2595.0) - 1.0)


def create_mel_filterbank(
    sample_rate: int = 16_000,
    n_fft: int = 512,
    n_mels: int = 40,
    f_min: float = 20.0,
    f_max: float = 8_000.0,
) -> torch.Tensor:
    """
    Create an HTK-style triangular Mel filter bank.

    Returns:
        Tensor of shape [n_mels, n_fft // 2 + 1].
    """

    n_freq_bins = n_fft // 2 + 1

    min_mel = hz_to_mel(torch.tensor(f_min))
    max_mel = hz_to_mel(torch.tensor(f_max))

    # We need n_mels + 2 points because each triangular filter
    # requires a left edge, center, and right edge.
    mel_points = torch.linspace(
        min_mel,
        max_mel,
        n_mels + 2,
    )

    hz_points = mel_to_hz(mel_points)

    fft_frequencies = torch.linspace(
        0.0,
        sample_rate / 2,
        n_freq_bins,
    )

    filterbank = torch.zeros(
        n_mels,
        n_freq_bins,
        dtype=torch.float32,
    )

    for mel_index in range(n_mels):
        left = hz_points[mel_index]
        center = hz_points[mel_index + 1]
        right = hz_points[mel_index + 2]

        rising = (fft_frequencies - left) / (center - left)
        falling = (right - fft_frequencies) / (right - center)

        filterbank[mel_index] = torch.clamp(
            torch.minimum(rising, falling),
            min=0.0,
        )

    return filterbank