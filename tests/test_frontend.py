from pathlib import Path

import torch

from speech_to_intent.preprocessing.features import (
    load_waveform,
    compute_power_spectrogram,
    compute_mel_spectrogram_from_power,
    compute_log_mel_spectrogram,
    compute_log_mel_spectrogram_from_mel,
)

from speech_to_intent.preprocessing.normalization import (
    load_normalization_statistics,
    normalize_log_mel,
)
from speech_to_intent.preprocessing.frontend import (
    compute_normalized_log_mel_spectrogram,
)

from speech_to_intent.config.data_versions import (
    TEXT_VERSION,
    SPEECH_VERSION,
    PREPROCESSING_VERSION,
)

NORMALIZATION_PATH = Path(
    f"data/preprocessing/{PREPROCESSING_VERSION}/normalization.json"
)


def test_frontend_preserves_expected_shape():
    waveform = torch.randn(16_000)

    mean = torch.zeros(40)
    inv_std = torch.ones(40)

    features = compute_normalized_log_mel_spectrogram(
        waveform=waveform,
        mean=mean,
        inv_std=inv_std,
    )

    assert features.ndim == 2
    assert features.shape[0] == 40


def test_frontend_output_is_finite():
    waveform = torch.randn(16_000)

    mean = torch.zeros(40)
    inv_std = torch.ones(40)

    features = compute_normalized_log_mel_spectrogram(
        waveform=waveform,
        mean=mean,
        inv_std=inv_std,
    )

    assert torch.isfinite(features).all()


def test_frontend_matches_separate_processing_steps():
    waveform = torch.randn(16_000)

    mean = torch.randn(40)
    inv_std = torch.rand(40) + 0.1

    frontend_features = compute_normalized_log_mel_spectrogram(
        waveform=waveform,
        mean=mean,
        inv_std=inv_std,
    )

    log_mel = compute_log_mel_spectrogram(
        waveform
    )

    expected = normalize_log_mel(
        log_mel=log_mel,
        mean=mean,
        inv_std=inv_std,
    )

    assert torch.allclose(
        frontend_features,
        expected,
    )


def test_frontend_real_training_waveform():
    wav_files = sorted(
        Path(f"data/speech/{SPEECH_VERSION}/train").rglob("*.wav")
    )

    assert wav_files, (
        "No training WAV files found under "
        f"data/speech/{SPEECH_VERSION}/train"
    )

    waveform = load_waveform(
        wav_files[0]
    )

    mean, inv_std = load_normalization_statistics(
        NORMALIZATION_PATH
    )

    features = compute_normalized_log_mel_spectrogram(
        waveform=waveform,
        mean=mean,
        inv_std=inv_std,
    )

    assert features.ndim == 2
    assert features.shape[0] == 40
    assert features.shape[1] > 0
    assert torch.isfinite(features).all()

def test_frontend_matches_single_pass_reference_path():
    wav_files = sorted(
        Path(f"data/speech/{SPEECH_VERSION}/train").rglob("*.wav")
    )

    assert wav_files

    waveform = load_waveform(
        wav_files[0]
    )

    mean, inv_std = load_normalization_statistics(
        Path(
            f"data/preprocessing/{PREPROCESSING_VERSION}/"
            "normalization.json"
        )
    )

    frontend_features = (
        compute_normalized_log_mel_spectrogram(
            waveform=waveform,
            mean=mean,
            inv_std=inv_std,
        )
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

    reference_features = normalize_log_mel(
        log_mel=log_mel,
        mean=mean,
        inv_std=inv_std,
    )

    assert torch.equal(
        frontend_features,
        reference_features,
    )