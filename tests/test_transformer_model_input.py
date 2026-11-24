from __future__ import annotations

import pytest
import torch

from pathlib import Path

from speech_to_intent.preprocessing.features import (
    load_waveform,
)
from speech_to_intent.preprocessing.frontend import (
    compute_normalized_log_mel_spectrogram,
)
from speech_to_intent.preprocessing.normalization import (
    load_normalization_statistics,
)
from speech_to_intent.models.transformer.model_input import (
    N_MELS,
    PADDING_VALUE,
    collate_transformer_batch,
)
from speech_to_intent.config.data_versions import (
    TEXT_VERSION,
    SPEECH_VERSION,
    PREPROCESSING_VERSION,
)

def make_sample(
    time_frames: int,
    value: float,
) -> torch.Tensor:
    return torch.full(
        (time_frames, N_MELS),
        value,
        dtype=torch.float32,
    )


def test_collate_transformer_batch_shapes():
    samples = [
        make_sample(3, 1.0),
        make_sample(5, 2.0),
        make_sample(4, 3.0),
    ]

    batch = collate_transformer_batch(
        samples
    )

    assert batch.features.shape == (
        3,
        5,
        N_MELS,
    )

    assert batch.lengths.shape == (
        3,
    )

    assert batch.valid_mask.shape == (
        3,
        5,
    )


def test_collate_transformer_batch_lengths():
    samples = [
        make_sample(3, 1.0),
        make_sample(5, 2.0),
        make_sample(4, 3.0),
    ]

    batch = collate_transformer_batch(
        samples
    )

    expected_lengths = torch.tensor(
        [3, 5, 4],
        dtype=torch.int64,
    )

    assert torch.equal(
        batch.lengths,
        expected_lengths,
    )


def test_collate_transformer_batch_valid_mask():
    samples = [
        make_sample(3, 1.0),
        make_sample(5, 2.0),
        make_sample(4, 3.0),
    ]

    batch = collate_transformer_batch(
        samples
    )

    expected_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, True, True, True],
            [True, True, True, True, False],
        ],
        dtype=torch.bool,
    )

    assert torch.equal(
        batch.valid_mask,
        expected_mask,
    )


def test_collate_transformer_batch_padding_is_zero():
    samples = [
        make_sample(2, 1.0),
        make_sample(4, 2.0),
    ]

    batch = collate_transformer_batch(
        samples
    )

    assert torch.all(
        batch.features[0, 2:, :]
        == PADDING_VALUE
    )


def test_collate_transformer_batch_preserves_values():
    samples = [
        make_sample(2, 1.0),
        make_sample(4, 2.0),
    ]

    batch = collate_transformer_batch(
        samples
    )

    assert torch.all(
        batch.features[0, :2, :]
        == 1.0
    )

    assert torch.all(
        batch.features[1, :4, :]
        == 2.0
    )


def test_collate_transformer_batch_single_sample():
    sample = make_sample(
        6,
        1.5,
    )

    batch = collate_transformer_batch(
        [sample]
    )

    assert batch.features.shape == (
        1,
        6,
        N_MELS,
    )

    assert torch.equal(
        batch.lengths,
        torch.tensor(
            [6],
            dtype=torch.int64,
        ),
    )

    assert torch.all(
        batch.valid_mask
    )


def test_collate_transformer_batch_preserves_order():
    samples = [
        make_sample(2, 1.0),
        make_sample(2, 2.0),
        make_sample(2, 3.0),
    ]

    batch = collate_transformer_batch(
        samples
    )

    assert torch.all(
        batch.features[0] == 1.0
    )

    assert torch.all(
        batch.features[1] == 2.0
    )

    assert torch.all(
        batch.features[2] == 3.0
    )


def test_collate_transformer_batch_rejects_empty_list():
    with pytest.raises(
        ValueError,
        match="At least one sample",
    ):
        collate_transformer_batch(
            []
        )


def test_collate_transformer_batch_rejects_wrong_rank():
    sample = torch.zeros(
        N_MELS
    )

    with pytest.raises(
        ValueError,
        match="must have shape",
    ):
        collate_transformer_batch(
            [sample]
        )


def test_collate_transformer_batch_rejects_wrong_mel_count():
    sample = torch.zeros(
        10,
        N_MELS - 1,
    )

    with pytest.raises(
        ValueError,
        match="Mel features",
    ):
        collate_transformer_batch(
            [sample]
        )


def test_collate_transformer_batch_rejects_zero_length_sample():
    sample = torch.empty(
        0,
        N_MELS,
    )

    with pytest.raises(
        ValueError,
        match="contains no time frames",
    ):
        collate_transformer_batch(
            [sample]
        )


def test_collate_transformer_batch_rejects_mixed_dtypes():
    samples = [
        torch.zeros(
            3,
            N_MELS,
            dtype=torch.float32,
        ),
        torch.zeros(
            4,
            N_MELS,
            dtype=torch.float64,
        ),
    ]

    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        collate_transformer_batch(
            samples
        )


def test_real_frontend_output_collates_into_transformer_batch():
    normalization_path = Path(
        f"data/preprocessing/{PREPROCESSING_VERSION}/normalization.json"
    )

    mean, inv_std = load_normalization_statistics(
        normalization_path
    )

    wav_files = sorted(
        Path(f"data/speech/{SPEECH_VERSION}/train").rglob("*.wav")
    )

    assert len(wav_files) >= 2

    samples = []

    for wav_path in wav_files[:2]:
        waveform = load_waveform(
            wav_path
        )

        normalized_log_mel = (
            compute_normalized_log_mel_spectrogram(
                waveform=waveform,
                mean=mean,
                inv_std=inv_std,
            )
        )

        model_input = normalized_log_mel.transpose(
            0,
            1,
        )

        samples.append(
            model_input
        )

    batch = collate_transformer_batch(
        samples
    )

    assert batch.features.ndim == 3
    assert batch.features.shape[0] == 2
    assert batch.features.shape[2] == N_MELS

    assert batch.lengths.shape == (
        2,
    )

    assert batch.valid_mask.shape == (
        2,
        batch.features.shape[1],
    )

    assert torch.equal(
        batch.lengths,
        torch.tensor(
            [
                samples[0].shape[0],
                samples[1].shape[0],
            ],
            dtype=torch.int64,
        ),
    )

    for index, sample in enumerate(samples):
        valid_length = sample.shape[0]

        assert torch.equal(
            batch.features[
                index,
                :valid_length,
                :,
            ],
            sample,
        )

        assert torch.all(
            batch.valid_mask[
                index,
                :valid_length,
            ]
        )

        assert not torch.any(
            batch.valid_mask[
                index,
                valid_length:,
            ]
        )

        if valid_length < batch.features.shape[1]:
            assert torch.all(
                batch.features[
                    index,
                    valid_length:,
                    :,
                ]
                == PADDING_VALUE
            )


def test_collate_transformer_batch_long_sequences():
    samples = [
        make_sample(
            time_frames=800,
            value=1.0,
        ),
        make_sample(
            time_frames=400,
            value=2.0,
        ),
    ]

    batch = collate_transformer_batch(
        samples
    )

    assert batch.features.shape == (
        2,
        800,
        N_MELS,
    )

    assert torch.equal(
        batch.lengths,
        torch.tensor(
            [800, 400],
            dtype=torch.int64,
        ),
    )

    assert batch.valid_mask.shape == (
        2,
        800,
    )

    # The longer sequence is entirely valid.
    assert torch.all(
        batch.valid_mask[0]
    )

    # Only the first 400 frames of the
    # shorter sequence are valid.
    assert torch.all(
        batch.valid_mask[1, :400]
    )

    assert not torch.any(
        batch.valid_mask[1, 400:]
    )

    # Valid data must be preserved.
    assert torch.all(
        batch.features[0] == 1.0
    )

    assert torch.all(
        batch.features[1, :400, :] == 2.0
    )

    # Padded frames must remain zero.
    assert torch.all(
        batch.features[1, 400:, :]
        == PADDING_VALUE
    )


def test_collate_transformer_batch_maximum_supported_length():
    sample = make_sample(
        time_frames=896,
        value=1.0,
    )

    batch = collate_transformer_batch(
        [sample]
    )

    assert batch.features.shape == (
        1,
        896,
        N_MELS,
    )

    assert batch.lengths.item() == 896

    assert torch.all(
        batch.valid_mask
    )

    assert torch.equal(
        batch.features[0],
        sample,
    )