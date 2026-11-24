from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence


N_MELS = 40
PADDING_VALUE = 0.0


@dataclass(frozen=True)
class TransformerBatch:
    """
    Batched transformer input.

    Attributes:
        features:
            Padded normalized log-Mel features with shape:

                [batch, time, n_mels]

        lengths:
            Number of valid time frames for each sample.

            Shape:

                [batch]

        valid_mask:
            Boolean mask identifying valid, non-padded frames.

            Shape:

                [batch, time]

            Convention:

                True  = valid frame
                False = padding
    """

    features: torch.Tensor
    lengths: torch.Tensor
    valid_mask: torch.Tensor


def collate_transformer_batch(
    samples: list[torch.Tensor],
) -> TransformerBatch:
    """
    Pad variable-length normalized log-Mel features
    into a transformer batch.

    Each input sample is expected to have shape:

        [time, n_mels]

    For V1:

        n_mels = 40

    The output uses dynamic per-batch padding to the
    longest sequence in the supplied sample list.

    Padding is applied after normalized log-Mel
    preprocessing and uses a value of 0.0.

    Args:
        samples:
            List of normalized log-Mel feature tensors.

    Returns:
        TransformerBatch containing:

            features:
                [batch, max_time, 40]

            lengths:
                [batch]

            valid_mask:
                [batch, max_time]

    Raises:
        ValueError:
            If the sample list is empty or if a sample
            does not have the expected shape.
    """

    if not samples:
        raise ValueError(
            "At least one sample is required"
        )

    for index, sample in enumerate(samples):
        if sample.ndim != 2:
            raise ValueError(
                f"Sample {index} must have shape "
                f"[time, {N_MELS}], "
                f"got {tuple(sample.shape)}"
            )

        if sample.shape[0] == 0:
            raise ValueError(
                f"Sample {index} contains no time frames"
            )

        if sample.shape[1] != N_MELS:
            raise ValueError(
                f"Sample {index} must contain "
                f"{N_MELS} Mel features per frame, "
                f"got {sample.shape[1]}"
            )

    reference_dtype = samples[0].dtype
    reference_device = samples[0].device

    for index, sample in enumerate(
        samples[1:],
        start=1,
    ):
        if sample.dtype != reference_dtype:
            raise ValueError(
                f"Sample {index} has dtype "
                f"{sample.dtype}, expected "
                f"{reference_dtype}"
            )

        if sample.device != reference_device:
            raise ValueError(
                f"Sample {index} is on device "
                f"{sample.device}, expected "
                f"{reference_device}"
            )

    lengths = torch.tensor(
        [
            sample.shape[0]
            for sample in samples
        ],
        dtype=torch.int64,
        device=reference_device,
    )

    features = pad_sequence(
        samples,
        batch_first=True,
        padding_value=PADDING_VALUE,
    )

    max_time = features.shape[1]

    time_indices = torch.arange(
        max_time,
        device=reference_device,
    )

    valid_mask = (
        time_indices.unsqueeze(0)
        < lengths.unsqueeze(1)
    )

    return TransformerBatch(
        features=features,
        lengths=lengths,
        valid_mask=valid_mask,
    )