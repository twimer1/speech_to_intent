import torch

from speech_to_intent.preprocessing.features import (
    compute_mel_spectrogram,
    compute_power_spectrogram,
    compute_log_mel_spectrogram,
)


def test_power_spectrogram_shape():
    waveform = torch.zeros(104_000)

    power = compute_power_spectrogram(waveform)

    assert power.shape == (257, 648)


def test_power_spectrogram_is_nonnegative():
    waveform = torch.randn(16_000)

    power = compute_power_spectrogram(waveform)

    assert torch.all(power >= 0.0)


def test_mel_spectrogram_shape():
    waveform = torch.zeros(104_000)

    mel = compute_mel_spectrogram(waveform)

    assert mel.shape == (40, 648)


def test_mel_spectrogram_is_nonnegative():
    waveform = torch.randn(16_000)

    mel = compute_mel_spectrogram(waveform)

    assert torch.all(mel >= 0.0)


def test_silence_produces_zero_energy():
    waveform = torch.zeros(16_000)

    mel = compute_mel_spectrogram(waveform)

    assert torch.allclose(
        mel,
        torch.zeros_like(mel),
    )


def test_log_mel_shape():
    waveform = torch.zeros(104_000)

    log_mel = compute_log_mel_spectrogram(waveform)

    assert log_mel.shape == (40, 648)


def test_log_mel_is_finite():
    waveform = torch.randn(16_000)

    log_mel = compute_log_mel_spectrogram(waveform)

    assert torch.isfinite(log_mel).all()


def test_silence_log_mel_is_finite():
    waveform = torch.zeros(16_000)

    log_mel = compute_log_mel_spectrogram(waveform)

    assert torch.isfinite(log_mel).all()