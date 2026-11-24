import torch

from speech_to_intent.preprocessing.mel_filterbank import (
    create_mel_filterbank,
    hz_to_mel,
    mel_to_hz,
)


def test_hz_mel_round_trip():
    frequencies = torch.tensor(
        [20.0, 100.0, 1000.0, 4000.0, 8000.0]
    )

    mel = hz_to_mel(frequencies)
    reconstructed = mel_to_hz(mel)

    assert torch.allclose(
        frequencies,
        reconstructed,
        rtol=1e-5,
        atol=1e-3,
    )


def test_mel_filterbank_shape():
    filterbank = create_mel_filterbank()

    assert filterbank.shape == (40, 257)


def test_mel_filterbank_is_nonnegative():
    filterbank = create_mel_filterbank()

    assert torch.all(filterbank >= 0.0)


def test_mel_filterbank_does_not_exceed_one():
    filterbank = create_mel_filterbank()

    assert torch.all(filterbank <= 1.0)


def test_every_filter_has_energy():
    filterbank = create_mel_filterbank()

    energy_per_filter = filterbank.sum(dim=1)

    assert torch.all(energy_per_filter > 0.0)


def test_filter_peaks_progress_upward_in_frequency():
    filterbank = create_mel_filterbank()

    peak_bins = torch.argmax(filterbank, dim=1)

    assert torch.all(peak_bins[1:] > peak_bins[:-1])


def test_low_frequency_filters_are_narrower_than_high_frequency_filters():
    filterbank = create_mel_filterbank()

    active_bins = filterbank > 0.0
    widths = active_bins.sum(dim=1)

    assert widths[-1] > widths[0]