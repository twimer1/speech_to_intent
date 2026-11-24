from __future__ import annotations

import json
from pathlib import Path

import torch


def load_normalization_statistics(
    path: Path,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Load per-Mel-bin normalization statistics.

    The JSON file is expected to contain:
        - "mean": per-Mel-bin mean values
        - "inv_std": per-Mel-bin inverse standard deviations

    Args:
        path:
            Path to the normalization JSON file.

    Returns:
        Tuple of:
            mean: Tensor shaped [n_mels]
            inv_std: Tensor shaped [n_mels]
    """

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if "mean" not in data:
        raise ValueError(
            f"{path} does not contain a 'mean' field"
        )

    if "inv_std" not in data:
        raise ValueError(
            f"{path} does not contain an 'inv_std' field"
        )

    mean = torch.tensor(
        data["mean"],
        dtype=torch.float32,
    )

    inv_std = torch.tensor(
        data["inv_std"],
        dtype=torch.float32,
    )

    if mean.ndim != 1:
        raise ValueError(
            f"Expected mean to be one-dimensional, "
            f"got shape {tuple(mean.shape)}"
        )

    if inv_std.ndim != 1:
        raise ValueError(
            f"Expected inv_std to be one-dimensional, "
            f"got shape {tuple(inv_std.shape)}"
        )

    if mean.shape != inv_std.shape:
        raise ValueError(
            "mean and inv_std must have the same shape, "
            f"got {tuple(mean.shape)} and "
            f"{tuple(inv_std.shape)}"
        )

    if not torch.isfinite(mean).all():
        raise ValueError(
            "Normalization mean contains NaN or Inf"
        )

    if not torch.isfinite(inv_std).all():
        raise ValueError(
            "Normalization inv_std contains NaN or Inf"
        )

    if torch.any(inv_std <= 0):
        raise ValueError(
            "Normalization inv_std values must be positive"
        )

    return mean, inv_std


def normalize_log_mel(
    log_mel: torch.Tensor,
    mean: torch.Tensor,
    inv_std: torch.Tensor,
) -> torch.Tensor:
    """
    Apply per-Mel-bin normalization to a log-Mel spectrogram.

    Args:
        log_mel:
            Log-Mel tensor shaped [n_mels, time_frames].

        mean:
            Per-Mel-bin mean tensor shaped [n_mels].

        inv_std:
            Per-Mel-bin inverse-standard-deviation tensor
            shaped [n_mels].

    Returns:
        Normalized log-Mel tensor with the same shape as
        log_mel.
    """

    if log_mel.ndim != 2:
        raise ValueError(
            "Expected log_mel to have shape "
            "[n_mels, time_frames], "
            f"got {tuple(log_mel.shape)}"
        )

    n_mels = log_mel.shape[0]

    if mean.shape != (n_mels,):
        raise ValueError(
            f"Expected mean shape {(n_mels,)}, "
            f"got {tuple(mean.shape)}"
        )

    if inv_std.shape != (n_mels,):
        raise ValueError(
            f"Expected inv_std shape {(n_mels,)}, "
            f"got {tuple(inv_std.shape)}"
        )

    if not torch.isfinite(log_mel).all():
        raise ValueError(
            "log_mel contains NaN or Inf"
        )

    if not torch.isfinite(mean).all():
        raise ValueError(
            "Normalization mean contains NaN or Inf"
        )

    if not torch.isfinite(inv_std).all():
        raise ValueError(
            "Normalization inv_std contains NaN or Inf"
        )

    if torch.any(inv_std <= 0):
        raise ValueError(
            "Normalization inv_std values must be positive"
        )

    mean = mean.to(
        dtype=log_mel.dtype,
        device=log_mel.device,
    )

    inv_std = inv_std.to(
        dtype=log_mel.dtype,
        device=log_mel.device,
    )

    return (
        log_mel - mean[:, None]
    ) * inv_std[:, None]