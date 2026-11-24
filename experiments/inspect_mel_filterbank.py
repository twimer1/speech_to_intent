import matplotlib.pyplot as plt
import torch

from speech_to_intent.preprocessing.mel_filterbank import create_mel_filterbank


sample_rate = 16_000
n_fft = 512

filterbank = create_mel_filterbank(
    sample_rate=sample_rate,
    n_fft=n_fft,
)

frequencies = torch.linspace(
    0.0,
    sample_rate / 2,
    n_fft // 2 + 1,
)

for mel_filter in filterbank:
    plt.plot(frequencies.numpy(), mel_filter.numpy())

plt.xlabel("Frequency (Hz)")
plt.ylabel("Filter weight")
plt.title("40-Band HTK Mel Filter Bank")
plt.grid(True)
plt.show()