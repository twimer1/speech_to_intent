from __future__ import annotations

import torch

from speech_to_intent.preprocessing.features import (
    compute_log_mel_spectrogram,
)
from speech_to_intent.preprocessing.normalization import (
    normalize_log_mel,
)


def compute_normalized_log_mel_spectrogram(
    waveform: torch.Tensor,
    mean: torch.Tensor,
    inv_std: torch.Tensor,
) -> torch.Tensor:
    """
    Convert a waveform into the normalized log-Mel
    feature tensor used as model input.

    Args:
        waveform:
            Mono waveform tensor shaped [samples].

        mean:
            Per-Mel-bin normalization mean shaped [n_mels].

        inv_std:
            Per-Mel-bin inverse standard deviation shaped
            [n_mels].

    Returns:
        Normalized log-Mel tensor shaped:

            [n_mels, time_frames]

        For V1:

            [40, time_frames]
    """

    log_mel = compute_log_mel_spectrogram(
        waveform
    )

    return normalize_log_mel(
        log_mel=log_mel,
        mean=mean,
        inv_std=inv_std,
    )