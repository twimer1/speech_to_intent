# Audio Preprocessing Design

## 1. Purpose

This document defines the audio preprocessing pipeline for the `speech_to_intent` project.

The preprocessing stage converts raw speech audio into normalized log-Mel spectrogram features that will be used as input to the speech-to-intent transformer model.

The initial implementation will be developed and validated in Python/PyTorch. A later project stage will reproduce the same preprocessing behavior on an MCU/DSP implementation. The embedded implementation does not need to use the same code, but it must produce sufficiently equivalent feature tensors for the trained model.

This document is intended to be a living design specification and should be updated as preprocessing decisions are finalized.

---

## 2. Processing Pipeline

The V1 preprocessing pipeline is:

```text
16 kHz mono audio
    ↓
frame into overlapping windows
    ↓
apply Hann window
    ↓
zero-pad each frame
    ↓
Short-Time Fourier Transform (STFT)
    ↓
power spectrum
    ↓
Mel filter bank
    ↓
log compression
    ↓
per-Mel-bin normalization
    ↓
normalized log-Mel spectrogram
    ↓
temporal downsampling
    ↓
transformer input sequence
```

The log-Mel preprocessing will be implemented and validated before development of the transformer model begins.

---

## 3. Input Audio Requirements

V1 generated speech audio uses the following format:

| Parameter | Value |
|---|---|
| Sample rate | 16,000 Hz |
| Channels | 1 (mono) |
| Storage format | WAV |
| Sample encoding | PCM-16 |
| Expected duration | approximately 1.5–6.0 seconds |
| Hard maximum duration | 6.5 seconds |

The speech dataset validator treats audio longer than 6.0 seconds as a warning and audio longer than 6.5 seconds as an error.

The current generated speech dataset has already been validated against these requirements.

---

## 4. STFT Configuration

The initial V1 STFT configuration is:

| Parameter | Value |
|---|---:|
| Sample rate | 16,000 Hz |
| Window length | 400 samples |
| Window duration | 25 ms |
| Hop length | 160 samples |
| Hop duration | 10 ms |
| FFT size | 512 samples |
| Window function | Hann |
| `center` | `False` |
| One-sided FFT bins | 257 |

The 400-sample analysis frame is multiplied by a Hann window and then zero-padded to 512 samples before the FFT.

For a real-valued waveform, a 512-point FFT produces:

```text
512 / 2 + 1 = 257
```

unique frequency bins covering frequencies from 0 Hz through the 8 kHz Nyquist frequency.

### 4.1 Why use a 25 ms window?

A 25 ms analysis window is commonly used for speech because it is short enough to approximately treat the speech signal as locally stationary while still providing useful frequency resolution.

At 16 kHz:

```text
0.025 s × 16,000 samples/s = 400 samples
```

### 4.2 Why use a 10 ms hop?

The 10 ms hop creates overlapping analysis frames:

```text
0.010 s × 16,000 samples/s = 160 samples
```

Because the analysis window is 400 samples and the hop is only 160 samples, adjacent frames overlap substantially.

This overlap reduces information loss caused by the Hann window tapering each frame toward zero near its boundaries.

### 4.3 Why use a Hann window?

Taking a hard rectangular segment of a waveform creates discontinuities at the frame boundaries unless the signal happens to align perfectly at those boundaries.

Those discontinuities produce spectral leakage in the FFT.

The Hann window reduces this leakage by smoothly tapering the frame toward zero at both ends.

Conceptually:

```text
windowed_sample[n] = waveform_sample[n] × hann_window[n]
```

### 4.4 Why use a 512-point FFT?

The actual speech frame contains 400 samples.

The frame is zero-padded to 512 samples before the FFT.

A 512-point FFT is useful because:

- 512 is a power of two and maps efficiently to FFT implementations.
- It provides 257 one-sided frequency bins.
- It is convenient for eventual use with optimized DSP FFT libraries.

Zero-padding does not add new information to the signal. It increases the sampling density of the FFT output.

---

## 5. `center=False`

The V1 reference implementation uses explicit framing without boundary padding. This is equivalent to the intended `center=False` behavior: only complete analysis frames from the original waveform are processed, and no samples are added before the beginning or after the end of the waveform.

The first analysis frame therefore begins at sample 0.

This choice is preferred for this project because it maps naturally to a streaming embedded implementation:

```text
collect 400 samples
    ↓
apply Hann window
    ↓
zero-pad to 512
    ↓
compute FFT
    ↓
advance by 160 samples
    ↓
repeat
```

Using `center=False` also avoids requiring the MCU implementation to reproduce artificial boundary padding behavior.

---

## 6. Short-Time Fourier Transform

The Short-Time Fourier Transform converts the time-domain waveform into a time-frequency representation.

Rather than performing one FFT over the entire speech utterance, the STFT performs an FFT on each short overlapping frame.

Conceptually:

```text
waveform
    ↓
frame 0 → FFT → spectrum 0
frame 1 → FFT → spectrum 1
frame 2 → FFT → spectrum 2
...
```

The result is a two-dimensional representation:

```text
frequency × time
```

For the initial configuration, the raw complex STFT has approximately:

```text
257 frequency bins × N time frames
```

where `N` depends on the duration of the audio.

The V1 PyTorch reference explicitly performs the framing, windowing, zero-padding, and FFT operations rather than using `torch.stft()`.

The reference sequence is equivalent to:

```python
frames = waveform.unfold(
    0,
    WIN_LENGTH,
    HOP_LENGTH,
)

window = torch.hann_window(
    WIN_LENGTH,
)

windowed = frames * window

spectrum = torch.fft.rfft(
    windowed,
    n=N_FFT,
    dim=-1,
)

power = spectrum.abs().pow(2)

power = power.transpose(0, 1)
```

This implementation was selected because frame placement is based explicitly on the 400-sample analysis window.

Using `torch.stft()` with:

```text
n_fft = 512
win_length = 400
center = False
```

causes PyTorch to determine frame placement using the 512-sample FFT region rather than the desired 400-sample analysis-frame length. For a maximum-length 104,000-sample waveform, this produced 647 frames rather than the intended 648 frames.

The explicit implementation therefore provides a clearer numerical definition for both the Python reference and eventual MCU/DSP implementation:

```text
take 400 samples
    ↓
apply 400-point Hann window
    ↓
zero-pad to 512 samples
    ↓
512-point real FFT
    ↓
retain 257 one-sided frequency bins
    ↓
advance by 160 samples
```

---

## 7. Power Spectrum

The STFT output is complex-valued.

The log-Mel pipeline does not use the complex values directly. Instead, the complex STFT values are converted to spectral power.

For each complex STFT value:

```text
X = real + j × imag
```

the power is:

```text
power = |X|²
      = real² + imag²
```

This produces a non-negative power spectrum for each time frame.

The resulting tensor is approximately:

```text
257 frequency bins × N time frames
```

---

## 8. Mel Filter Bank

The linear-frequency FFT bins will be converted into Mel-frequency bands.

The Mel scale provides more frequency resolution at lower frequencies and less resolution at higher frequencies, approximately reflecting aspects of human auditory frequency perception.

The initial V1 design will use:

```text
40 Mel bands
```

The Mel filter bank maps:

```text
257 FFT power bins
        ↓
40 Mel-band energies
```

for every time frame.

The result before log compression will have shape approximately:

```text
40 Mel bands × N time frames
```

### 8.1 Mel filter-bank decisions

V1 Mel filter-bank parameters:

n_mels          = 40
f_min           = 20 Hz
f_max           = 8000 Hz
mel_scale       = HTK
filter_shape    = triangular
filter_peak     = 1.0
normalization   = none

The HTK Mel conversion is:

mel(f) = 2595 * log10(1 + f / 700)

with inverse:

f(mel) = 700 * (10^(mel / 2595) - 1)

The 40 Mel filters are spaced uniformly in Mel space and mapped back to
linear frequency. This results in narrower filters at lower frequencies
and progressively wider filters at higher frequencies.

The filter bank operates on the 257 one-sided FFT power bins produced by
the 512-point FFT.

### 8.1.1 Mel Filter-Bank Implementation

The ideal Mel filters are continuous triangular functions, but the implementation operates on the discrete frequency bins produced by the FFT. With a 16 kHz sample rate and a 512-point FFT, the FFT-bin spacing is 31.25 Hz. At low frequencies, some Mel filters are narrow enough that only a few FFT bins fall inside the triangle.

Because the ideal center frequency of a Mel filter will not usually align exactly with an FFT-bin frequency, the sampled maximum coefficient can be less than 1.0. For example, an ideal filter may peak at a frequency between two FFT bins, causing the largest discrete coefficient to be approximately 0.75–0.9 instead of 1.0. This is expected and is a consequence of discretizing a continuous filter response.

This does not mean that the resulting Mel energy has the same percentage error as the reduction in the sampled peak coefficient. Each Mel value is calculated as a weighted sum across multiple FFT power bins:

Mel energy = P0 × W0 + P1 × W1 + P2 × W2 + ...

Therefore, the Mel output represents energy over a frequency region rather than the value at a single filter peak.

Several properties make the discretized filter bank suitable for speech processing:

- Adjacent Mel filters overlap, so spectral information near a filter boundary contributes to more than one Mel band.
- Speech spectra naturally have a large dynamic range, so modest coefficient differences are generally small compared with the variation in spectral energy across speech sounds, speakers, and time.
- Log compression reduces the effect of multiplicative amplitude differences. For example, a 24% difference in linear energy produces a much smaller difference after taking the logarithm.
- The same discrete filter bank is used for all training and inference data. The model therefore learns directly from the actual implemented feature representation rather than from an ideal continuous Mel response.

The discrete Mel filter bank should therefore be viewed as a fixed approximation of the ideal continuous response, not as an error that must be corrected. The important requirements are that the frequency coverage is adequate, adjacent filters overlap appropriately, and the same filter-bank coefficients are reproduced during training and embedded inference.

### 8.1.2 Audio Preprocessing Resolution

The selected preprocessing parameters are:

```text
win_length  = 400 samples
hop_length  = 160 samples
n_fft       = 512
sample_rate = 16,000 Hz
```

These values serve different purposes and should not be treated as interchangeable.

The 400-sample window was selected because it corresponds to a 25 ms analysis interval:

```text
400 / 16000 = 0.025 s = 25 ms
```

A 25 ms window is commonly used for speech because speech can be treated as approximately stationary over short intervals of this size. This provides a useful balance between time resolution and frequency resolution.

The window length determines how much real audio contributes to each spectral estimate. A shorter window provides better localization in time, while a longer window provides better frequency resolution but averages the signal over a longer period.

For comparison:

```text
400 samples = 25 ms
512 samples = 32 ms
```

Using a 512-sample analysis window would therefore change the signal-processing behavior by analyzing 32 ms of real speech instead of 25 ms. This could slightly improve frequency resolution but would reduce temporal localization and include more neighboring speech content within each frame.

The 160-sample hop corresponds to 10 ms:

```text
160 / 16000 = 0.010 s = 10 ms
```

This means each new analysis frame begins 10 ms after the previous one, producing substantial overlap between adjacent 25 ms windows.

The 512-point FFT is a separate implementation choice. Each 400-sample window is multiplied by the Hann window and then zero-padded with 112 samples before computing the FFT:

```text
400 real audio samples
        ↓
400-point Hann window
        ↓
add 112 zeros
        ↓
512-point FFT
```

The zero-padding does not add new information or provide the same physical frequency resolution that would result from observing 512 real audio samples. Instead, it provides a denser sampling of the spectrum implied by the original 25 ms window and allows the use of an efficient power-of-two FFT size.

At a 16 kHz sample rate, a 512-point FFT produces frequency-bin spacing of:

```text
16000 / 512 = 31.25 Hz
```

The key distinction is:

- `win_length = 400` determines the amount of real audio analyzed and therefore the time/frequency resolution tradeoff.
- `hop_length = 160` determines how far the analysis advances between frames.
- `n_fft = 512` determines the FFT computation size and the spacing of the reported FFT bins.

The current V1 design therefore intentionally uses a 25 ms speech-analysis window, a 10 ms hop, and a 512-point FFT rather than using a 512-sample analysis window.

---

## 9. Log Compression

After the Mel filter bank, the Mel energies will be converted to logarithmic values.

Conceptually:

```text
log_mel = ln(max(mel_energy, 1e-10))
```

The logarithm compresses the large dynamic range of spectral energy and produces a representation that is more suitable for machine-learning models.

### 9.1 Log-Compression Decisions

The V1 preprocessing pipeline will use the natural logarithm:

log_mel = ln(max(mel_energy, 1e-10))

The minimum Mel energy is clamped to `1e-10` before applying the logarithm. This prevents zero-energy values from producing `-inf`.

The V1 pipeline will not convert Mel energies to decibels. Natural-log values will be used directly as model features.

The exact embedded implementation of the logarithm is not yet finalized. The Python/PyTorch implementation will serve as the numerical reference. During embedded deployment, the target MCU/DSP may use a vendor math-library implementation, lookup table, polynomial approximation, fixed-point approximation, or another optimized method, provided that its output is sufficiently equivalent to the reference preprocessing.
---

## 10. Feature Normalization

The V1 preprocessing pipeline uses **per-Mel-bin mean and standard-deviation normalization**.

For each Mel bin `m` and time frame `t`:

```text
normalized[m, t] =
    (log_mel[m, t] - mean[m]) / std[m]
```

For runtime implementation, the reciprocal standard deviation is precomputed:

```text
inv_std[m] = 1 / std[m]

normalized[m, t] =
    (log_mel[m, t] - mean[m]) * inv_std[m]
```

This requires only one subtraction and one multiplication per log-Mel feature value during inference.

The normalization statistics are computed from the **training split only**. Validation, test, and deployed inference all use the same frozen training-derived constants.

For the 40-band V1 frontend, the normalization artifact therefore contains:

- 40 per-Mel-bin mean values
- 40 per-Mel-bin inverse-standard-deviation values

The normalization constants are part of the preprocessing definition associated with a trained model and must remain fixed during validation, test, and deployment.

### 10.1 Rationale

Analysis of the full V1 training dataset showed meaningful differences in both the mean and standard deviation of the 40 log-Mel bins.

Per-Mel-bin normalization was selected because it:

- centers each Mel band independently;
- scales each Mel band to a comparable numerical range;
- reduces systematic per-band offsets and scale differences;
- partially compensates for differences caused by the discrete implementation of the Mel filters, including differences in sampled filter peaks and effective filter gains;
- provides a well-conditioned input representation for model training; and
- has low embedded implementation cost.

The normalization does not reconstruct the ideal continuous Mel filters or recover information lost through FFT-bin sampling. It only compensates for systematic statistical differences in the resulting feature channels.

### 10.2 Alternatives Considered

**No normalization**

No normalization remains a possible future optimization if MCU/DSP resource constraints require reducing preprocessing operations.

It is not the selected V1 approach because the measured log-Mel statistics show significant per-bin differences in mean and variance.

If embedded optimization later motivates removing normalization, model accuracy and training behavior must be reevaluated using a model trained without normalization. Normalization must not simply be removed from a model that was trained with normalized features.

**Global mean/std normalization**

Global normalization would require only one mean and one standard-deviation value, but it would preserve systematic statistical differences between Mel bins.

This was not selected because per-Mel-bin normalization better compensates for the different distributions of individual Mel channels, including some compensation for discrete Mel-filter non-idealities.

**Per-utterance normalization**

Per-utterance normalization was not selected because it requires calculating statistics for every input utterance at runtime. It also reduces sensitivity to absolute signal-level information and is less convenient for streaming or incremental embedded processing.

**Per-frame normalization**

Per-frame normalization was not selected because it requires runtime statistics for every frame and can alter meaningful relative energy relationships among the Mel bands within a frame.

### 10.3 Normalization Artifact Generation

Normalization is generated through a reproducible offline calibration flow.

The training speech dataset is first processed by:

```text
src/speech_to_intent/audio/analyze_features.py
```

This script applies the same log-Mel preprocessing used by the application and produces:

```text
data/reports/log_mel_statistics.json
data/reports/log_mel_plots/
```

The statistics report contains diagnostic information including:

- per-Mel-bin mean
- per-Mel-bin standard deviation
- per-Mel-bin inverse standard deviation
- minimum and maximum
- log-floor occurrence
- overall log-Mel histogram
- preprocessing configuration metadata

The runtime normalization artifact is then generated by:

```text
src/speech_to_intent/audio/export_normalization.py
```

which extracts the required runtime values and writes:

```text
data/preprocessing/v1_normalization.json
```

The normalization artifact contains the frozen:

```text
mean[40]
inv_std[40]
```

along with preprocessing metadata and normalization-version information.

This separates diagnostic analysis data from the smaller artifact required by training and inference:

```text
data/reports/
    analysis and diagnostic output

data/preprocessing/
    frozen model-input preprocessing artifacts
```

### 10.4 Runtime Implementation

Runtime normalization is implemented in:

```text
src/speech_to_intent/preprocessing/normalization.py
```

The runtime operation is:

```text
normalized = (log_mel - mean) * inv_std
```

using the constants loaded from:

```text
data/preprocessing/v1_normalization.json
```

The same constants must be used for:

```text
training
validation
test
embedded inference
```

The normalization values must not be recomputed independently for validation or test data.

During later embedded optimization, normalization may be folded into the first model projection layer when mathematically and numerically appropriate. This could eliminate some or all explicit normalization arithmetic during inference.

### 10.5 Normalization Validation

Normalization behavior is validated at several levels.

Unit tests in:

```text
tests/test_normalization.py
```

verify:

- output shape preservation;
- identity behavior for zero mean and unit scale;
- mean subtraction;
- inverse-standard-deviation scaling;
- finite outputs;
- input-shape validation;
- invalid normalization-value rejection;
- loading of the frozen normalization artifact; and
- end-to-end preprocessing of a real training WAV.

Dataset-level validation is performed with:

```text
src/speech_to_intent/audio/validate_normalization.py
```

The full 4,984-file training set was processed through the frozen V1 normalization artifact.

The resulting normalized training distribution was:

```text
Observed mean range:
approximately -4e-8 to +5e-8

Observed standard-deviation range:
approximately 0.99999994 to 1.00000006
```

This confirms that the generated normalization artifact reproduces the intended approximately zero-mean, unit-standard-deviation distribution for every Mel bin.

Small differences from exact zero and one are due to floating-point arithmetic.

Subset runs such as `--limit 25` are useful as integration smoke tests but are not expected to have exactly zero mean and unit standard deviation because the normalization constants are derived from the complete training dataset.

### 10.6 Preprocessing Reference Artifacts

A small frozen preprocessing reference set is exported for regression testing and later MCU/DSP numerical-equivalence testing.

The export script is:

```text
experiments/export_preprocessing_reference.py
```

It selects one representative WAV from each dataset split and writes reference artifacts under:

```text
data/preprocessing/reference/v1/
├── train/
│   ├── reference.npz
│   └── metadata.json
├── validation/
│   ├── reference.npz
│   └── metadata.json
└── test/
    ├── reference.npz
    └── metadata.json
```

Each `reference.npz` stores the intermediate and final tensors for the same input waveform:

```text
waveform
power
mel
log_mel
normalized_log_mel
```

The corresponding `metadata.json` records the source WAV, preprocessing configuration, normalization artifact, tensor shapes, data type, and reference version.

The reference exporter uses the explicit single-pass preprocessing sequence:

```text
waveform
    ↓
compute_power_spectrogram()
    ↓
compute_mel_spectrogram_from_power()
    ↓
compute_log_mel_spectrogram_from_mel()
    ↓
normalize_log_mel()
    ↓
normalized_log_mel
```

The application-facing frontend remains:

```text
compute_normalized_log_mel_spectrogram()
```

A regression test in:

```text
tests/test_preprocessing_reference.py
```

reloads each saved reference artifact, recomputes all preprocessing stages, and requires exact tensor equality with the stored reference values.

This gives the project two protections:

1. Future Python preprocessing changes that alter the V1 numerical definition are detected immediately.
2. The same saved tensors can later be used to locate the first point of divergence between Python and an MCU/DSP implementation.

The canonical frontend path and the explicit single-pass reference path are also tested for exact equality.

---

## 11. Expected Feature Shape

Before temporal downsampling, each time frame contains:

```text
40 log-Mel features
```

A 6.5-second waveform contains:

```text
6.5 × 16,000 = 104,000 samples
```

With:

```text
win_length = 400
hop_length = 160
center = False
```

the maximum number of complete frames is:

```text
floor((104000 - 400) / 160) + 1
= 648 frames
```

Therefore the maximum log-Mel representation is approximately:

```text
40 × 648
```

depending on the exact input duration and any final padding policy.

The planned transformer design will likely use approximately 4× temporal downsampling before self-attention.

That would reduce a maximum-length utterance from approximately:

```text
648 frames
```

to approximately:

```text
162 time steps
```

The exact downsampling implementation will be finalized with the model architecture.

---

## 12. Padding and Masking

Speech utterances have variable duration.

The final batching strategy has not yet been frozen.

Likely options include:

1. Pad each utterance to the longest sample in the training batch and provide a mask to the transformer.
2. Pad all utterances to a fixed V1 maximum length.
3. Use a combination of dynamic batching during training and fixed-size buffers for embedded inference.

The chosen strategy must ensure that padding does not influence the model's learned representation.

No audio should be truncated merely because it exceeds the original 6.0-second expected duration. The V1 hard maximum is 6.5 seconds.

---

## 13. Reference Implementation and Embedded Implementation

The initial implementation will use PyTorch as the numerical reference.

The expected development sequence is:

```text
WAV file
    ↓
PyTorch preprocessing
    ↓
reference log-Mel tensor
    ↓
transformer
```

The eventual MCU/DSP implementation is expected to look approximately like:

```text
microphone / ADC
    ↓
sample buffer
    ↓
Hann window
    ↓
optimized 512-point FFT
    ↓
power calculation
    ↓
40-band Mel filter bank
    ↓
log approximation
    ↓
normalization
    ↓
model input tensor
    ↓
ExecuTorch / target inference runtime
```

At this stage, the expectation is that the audio frontend will most likely be implemented using MCU/DSP code rather than relying on ExecuTorch to implement the entire STFT and log-Mel pipeline.

This decision can be revisited after the Python model is complete and a specific target MCU/DSP/NPU backend is selected.

---

## 14. Embedded Equivalence Testing

The Python implementation serves as the numerical reference for later MCU/DSP validation.

A frozen V1 preprocessing reference set already exists under:

```text
data/preprocessing/reference/v1/
```

For one representative WAV from each train, validation, and test split, the reference set stores:

```text
waveform
power
mel
log_mel
normalized_log_mel
```

This allows later embedded bring-up to compare the pipeline stage by stage rather than comparing only the final model-input tensor.

The saved references can be used to identify the first point of divergence between the Python implementation and the MCU/DSP implementation.

The Python regression test:

```text
tests/test_preprocessing_reference.py
```

currently requires exact equality between the saved V1 references and recomputed Python tensors.

Later Python-versus-embedded validation should include:

- tensor shape equality
- maximum absolute error
- mean absolute error
- relative error where meaningful
- per-Mel-band comparison
- intermediate-stage comparison
- selected spectrogram visualization
- final model-output comparison

Tolerance requirements for the embedded implementation will depend on whether the target preprocessing uses floating-point, fixed-point, quantized arithmetic, vendor DSP kernels, or approximate logarithm implementations.

---

## 15. Initial V1 Parameters

The currently selected preprocessing parameters are:

```text
sample_rate       = 16000 Hz
channels          = 1
max_duration      = 6.5 s

win_length        = 400 samples
window_duration   = 25 ms

hop_length        = 160 samples
hop_duration      = 10 ms

window_function   = Hann
n_fft             = 512
center            = False

fft_bins          = 257

n_mels            = 40
f_min             = 20 Hz
f_max             = 8000 Hz
mel_scale         = HTK
filter_shape      = triangular
mel_normalization = none

log_type          = natural logarithm
log_epsilon       = 1e-10

feature_normalization = per-Mel-bin mean/std
normalization_source  = training split only
```

These parameters define the V1 reference preprocessing pipeline and should remain fixed for a trained model unless a subsequent experiment explicitly creates a new preprocessing configuration.

Training-set normalization constants are model-associated preprocessing artifacts and must also remain fixed for validation, test, and inference.

---

## 16. Remaining Work and Decisions

The V1 normalized log-Mel frontend is now implemented, numerically validated, visually inspected, and protected by frozen preprocessing reference artifacts.

### 16.1 Finalized Decisions and Completed Frontend Work

The following preprocessing work is complete:

1. Mel minimum frequency: `20 Hz`.
2. Mel maximum frequency: `8000 Hz`.
3. Mel filter-bank convention:
   - 40 bands
   - HTK Mel scale
   - triangular filters
   - no filter normalization
4. Log compression:
   - natural logarithm
   - Mel-energy floor of `1e-10`
   - no conversion to dB
5. Feature normalization:
   - per-Mel-bin mean/std normalization
   - statistics calculated from the training split only
   - runtime form `(x - mean) * inv_std`
6. Normalization calibration flow:
   - training features analyzed by `audio/analyze_features.py`
   - diagnostic statistics written to `data/reports/`
   - frozen normalization artifact generated by `audio/export_normalization.py`
   - runtime artifact stored as `data/preprocessing/v1_normalization.json`
7. Reference spectral implementation:
   - explicit 400-sample framing
   - Hann window
   - zero-padding to 512
   - `torch.fft.rfft`
   - power spectrum from magnitude squared
8. Runtime/reference preprocessing modules are separated under `src/speech_to_intent/preprocessing/`.
9. The canonical model-facing frontend is implemented in `preprocessing/frontend.py`.
10. The canonical frontend produces normalized log-Mel tensors with shape `[40, time_frames]`.
11. Representative normalized log-Mel spectrograms from train, validation, and test have been visually inspected using a fixed `[-4, 4]` display range.
12. The inspected normalized spectrograms show expected quiet intervals, speech-dependent temporal and spectral variation, and no obvious clipping, saturation, band collapse, or normalization artifact.
13. Frozen preprocessing references have been exported for one WAV from each train, validation, and test split.
14. Each preprocessing reference stores `waveform`, `power`, `mel`, `log_mel`, and `normalized_log_mel`.
15. Exact regression tests verify that recomputed Python preprocessing matches the frozen reference tensors.
16. The canonical frontend and the explicit single-pass preprocessing path are tested for exact equality.
17. The complete automated test suite currently passes with 49 tests.

### 16.2 Remaining Work

The core normalized log-Mel frontend is complete for the current V1 Python reference implementation.

The remaining preprocessing/model-interface work is:

1. Finalize variable-length padding behavior.
2. Finalize transformer attention-mask behavior.
3. Finalize temporal downsampling together with the transformer architecture.
4. Determine the numerical implementation of the logarithm and normalization on the eventual MCU/DSP target.
5. Establish acceptable Python-versus-embedded numerical-equivalence tolerances for the selected target implementation.
6. Use the frozen preprocessing references during eventual MCU/DSP frontend bring-up.

Padding, masking, and temporal downsampling are now the next model-interface topics. Embedded numerical implementation remains deferred until a target MCU/DSP architecture is selected.

---

## 17. Implementation Status

Current status:

- Generated speech dataset is complete.
- Train, validation, and test speech splits have been generated.
- Full speech dataset validation passes with zero errors.
- 29 clips exceed the expected 6.0-second duration and are accepted as warnings.
- All generated speech remains within the 6.5-second V1 hard maximum.
- Explicit 400-sample framing with a 160-sample hop has been implemented.
- Hann windowing and zero-padding to a 512-point FFT have been implemented.
- 257-bin power-spectrum generation has been implemented and tested.
- The 40-band HTK Mel filter bank has been implemented and tested.
- Mel filter-bank parameters are finalized at 20 Hz to 8 kHz with no filter normalization.
- Natural-log compression with a `1e-10` energy floor has been implemented and tested.
- Full training-set log-Mel statistics have been generated.
- Diagnostic plots have been generated for mean, standard deviation, minimum/maximum, log-floor occurrence, and overall log-Mel distribution.
- Approximately 0.25% of the clean synthetic training features reach the `1e-10` log floor; this behavior is considered acceptable for the V1 clean dataset.
- Per-Mel-bin mean/std normalization has been selected for V1.
- Runtime preprocessing code has been separated into `src/speech_to_intent/preprocessing/`.
- `preprocessing/features.py` provides explicit power, Mel, and log-Mel preprocessing stages.
- `preprocessing/normalization.py` implements the application/reference normalization operation.
- `preprocessing/frontend.py` provides the canonical waveform-to-normalized-log-Mel model-input API.
- `audio/export_normalization.py` generates the frozen normalization artifact.
- `data/preprocessing/v1_normalization.json` has been generated.
- Normalization unit and real-WAV integration tests pass.
- Full 4,984-file training-set normalization validation passes.
- Normalized training features have approximately zero mean and unit standard deviation in every Mel bin.
- Representative normalized spectrograms from train, validation, and test have been visually inspected.
- A common fixed display range of `[-4, 4]` was used for cross-sample visual comparison.
- The inspected features show expected quiet regions and distinct speech-dependent time-frequency structure without obvious preprocessing artifacts.
- `experiments/export_preprocessing_reference.py` exports frozen V1 preprocessing references.
- Reference artifacts are stored under `data/preprocessing/reference/v1/`.
- Each reference stores waveform, power, Mel, log-Mel, and normalized log-Mel tensors plus metadata.
- `tests/test_preprocessing_reference.py` verifies exact equality between recomputed preprocessing tensors and the frozen reference artifacts.
- The canonical frontend and explicit single-pass reference pipeline produce exactly equal normalized outputs.
- The full automated test suite currently passes with 49 tests.
- The core V1 Python normalized log-Mel frontend is considered complete.
- The next model-interface work is variable-length handling, padding, attention masking, and temporal downsampling.
- Transformer implementation will begin after those input-interface decisions are finalized.

