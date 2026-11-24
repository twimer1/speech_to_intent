from pathlib import Path

import pytest
import torch

from speech_to_intent.preprocessing.normalization import (
    load_normalization_statistics,
    normalize_log_mel,
)
from speech_to_intent.preprocessing.features import (
    compute_log_mel_spectrogram,
    load_waveform,
)

from speech_to_intent.config.data_versions import (
    TEXT_VERSION,
    SPEECH_VERSION,
    PREPROCESSING_VERSION,
)

NORMALIZATION_PATH = Path(
    f"data/preprocessing/{PREPROCESSING_VERSION}/normalization.json"
)


def test_normalization_preserves_shape():
    log_mel = torch.randn(40, 100)

    mean = torch.zeros(40)
    inv_std = torch.ones(40)

    normalized = normalize_log_mel(
        log_mel,
        mean,
        inv_std,
    )

    assert normalized.shape == log_mel.shape


def test_normalization_identity():
    log_mel = torch.randn(40, 100)

    mean = torch.zeros(40)
    inv_std = torch.ones(40)

    normalized = normalize_log_mel(
        log_mel,
        mean,
        inv_std,
    )

    assert torch.allclose(
        normalized,
        log_mel,
    )


def test_normalization_mean_subtraction():
    log_mel = torch.tensor(
        [
            [2.0, 4.0],
            [10.0, 14.0],
        ]
    )

    mean = torch.tensor(
        [
            3.0,
            12.0,
        ]
    )

    inv_std = torch.ones(2)

    normalized = normalize_log_mel(
        log_mel,
        mean,
        inv_std,
    )

    expected = torch.tensor(
        [
            [-1.0, 1.0],
            [-2.0, 2.0],
        ]
    )

    assert torch.allclose(
        normalized,
        expected,
    )


def test_normalization_inverse_std_scaling():
    log_mel = torch.tensor(
        [
            [1.0, 3.0],
            [2.0, 6.0],
        ]
    )

    mean = torch.tensor(
        [
            2.0,
            4.0,
        ]
    )

    inv_std = torch.tensor(
        [
            0.5,
            0.25,
        ]
    )

    normalized = normalize_log_mel(
        log_mel,
        mean,
        inv_std,
    )

    expected = torch.tensor(
        [
            [-0.5, 0.5],
            [-0.5, 0.5],
        ]
    )

    assert torch.allclose(
        normalized,
        expected,
    )


def test_normalization_output_is_finite():
    log_mel = torch.randn(40, 100)

    mean = torch.randn(40)
    inv_std = torch.rand(40) + 0.1

    normalized = normalize_log_mel(
        log_mel,
        mean,
        inv_std,
    )

    assert torch.isfinite(
        normalized
    ).all()


def test_normalization_rejects_invalid_log_mel_shape():
    log_mel = torch.randn(40)

    mean = torch.zeros(40)
    inv_std = torch.ones(40)

    with pytest.raises(
        ValueError,
        match="Expected log_mel",
    ):
        normalize_log_mel(
            log_mel,
            mean,
            inv_std,
        )


def test_normalization_rejects_invalid_mean_shape():
    log_mel = torch.randn(40, 100)

    mean = torch.zeros(39)
    inv_std = torch.ones(40)

    with pytest.raises(
        ValueError,
        match="Expected mean shape",
    ):
        normalize_log_mel(
            log_mel,
            mean,
            inv_std,
        )


def test_normalization_rejects_invalid_inv_std_shape():
    log_mel = torch.randn(40, 100)

    mean = torch.zeros(40)
    inv_std = torch.ones(39)

    with pytest.raises(
        ValueError,
        match="Expected inv_std shape",
    ):
        normalize_log_mel(
            log_mel,
            mean,
            inv_std,
        )


def test_normalization_rejects_nonfinite_log_mel():
    log_mel = torch.zeros(40, 100)

    log_mel[0, 0] = float("nan")

    mean = torch.zeros(40)
    inv_std = torch.ones(40)

    with pytest.raises(
        ValueError,
        match="log_mel contains NaN or Inf",
    ):
        normalize_log_mel(
            log_mel,
            mean,
            inv_std,
        )


def test_normalization_rejects_nonfinite_mean():
    log_mel = torch.zeros(40, 100)

    mean = torch.zeros(40)
    mean[0] = float("inf")

    inv_std = torch.ones(40)

    with pytest.raises(
        ValueError,
        match="Normalization mean contains NaN or Inf",
    ):
        normalize_log_mel(
            log_mel,
            mean,
            inv_std,
        )


def test_normalization_rejects_nonfinite_inv_std():
    log_mel = torch.zeros(40, 100)

    mean = torch.zeros(40)

    inv_std = torch.ones(40)
    inv_std[0] = float("nan")

    with pytest.raises(
        ValueError,
        match="Normalization inv_std contains NaN or Inf",
    ):
        normalize_log_mel(
            log_mel,
            mean,
            inv_std,
        )


def test_normalization_rejects_nonpositive_inv_std():
    log_mel = torch.zeros(40, 100)

    mean = torch.zeros(40)

    inv_std = torch.ones(40)
    inv_std[0] = 0.0

    with pytest.raises(
        ValueError,
        match="inv_std values must be positive",
    ):
        normalize_log_mel(
            log_mel,
            mean,
            inv_std,
        )


def test_load_normalization_statistics():
    mean, inv_std = load_normalization_statistics(
        NORMALIZATION_PATH
    )

    assert mean.shape == (40,)
    assert inv_std.shape == (40,)

    assert mean.dtype == torch.float32
    assert inv_std.dtype == torch.float32

    assert torch.isfinite(mean).all()
    assert torch.isfinite(inv_std).all()

    assert torch.all(
        inv_std > 0
    )

def test_real_waveform_preprocessing_integration():
    audio_path = Path(
        f"data/speech/{SPEECH_VERSION}/train"
    )

    wav_files = sorted(
        audio_path.rglob("*.wav")
    )

    assert wav_files, (
        "No training WAV files found under "
        f"data/speech/{SPEECH_VERSION}/train"
    )

    waveform = load_waveform(
        wav_files[0]
    )

    log_mel = compute_log_mel_spectrogram(
        waveform
    )

    mean, inv_std = load_normalization_statistics(
        Path(
            f"data/preprocessing/{PREPROCESSING_VERSION}/"
            "normalization.json"
        )
    )

    normalized = normalize_log_mel(
        log_mel,
        mean,
        inv_std,
    )

    assert normalized.ndim == 2
    assert normalized.shape[0] == 40
    assert normalized.shape == log_mel.shape

    assert torch.isfinite(
        normalized
    ).all()