# Speech-to-Intent Project Plan

## 1. Project Objective

Develop a small transformer-based speech-to-intent system in PyTorch that converts spoken device-configuration requests into structured intents and parameters.

The project will begin with a floating-point reference model and then evaluate two deployment paths:

- ExecuTorch
- LiteRT / TFLite

The initial focus is model development and characterization, not immediate optimization for a specific MCU or accelerator. Embedded constraints will be introduced after the FP32 reference implementation is working and understood.

---

## 2. Core Use Case

A user speaks naturally to an embedded device and asks it to configure itself.

Example:

> “Set channel two gain to minus six dB.”

Expected structured output:

```text
intent  = SET_GAIN
channel = 2
gain_db = -6
```

The AI model will not directly manipulate device registers. Instead, it will produce a constrained semantic command that is passed to deterministic configuration and validation software.

Target architecture:

```text
Microphone
   |
   v
Audio Capture
   |
   v
Feature Extraction
(Log-Mel Spectrogram)
   |
   v
Small Transformer Encoder
   |
   +--> Intent Head
   +--> Parameter Head(s)
   |
   v
Structured Command
   |
   v
Validation / Configuration Logic
   |
   v
Device APIs / Registers / DSP Configuration
```

---

## 3. Project Principles

1. **PyTorch is the canonical model-development framework.**
2. **The FP32 PyTorch model is the reference implementation.**
3. **ExecuTorch and LiteRT/TFLite are deployment targets, not separate model-development environments.**
4. **The same model and test corpus should be used when comparing deployment paths.**
5. **The model should output structured intents and parameters rather than generated text.**
6. **Device configuration remains deterministic and outside the neural network.**
7. **Embedded compatibility should influence architecture choices, but should not dominate the first modeling phase.**
8. **Export compatibility should be tested throughout development rather than postponed until the end.**

---

## 4. Initial Problem Definition

### 4.1 V1 Intent Set

The V1 intent vocabulary has been finalized.

The accepted intents are:

- `SET_GAIN`
- `ADJUST_GAIN`
- `SET_FILTER`
- `DISABLE_FILTER`
- `ENABLE_FEATURE`
- `DISABLE_FEATURE`
- `SET_THRESHOLD`
- `SET_POWER_MODE`
- `QUERY_STATUS`
- `RESET_CONFIGURATION`
- `UNKNOWN`

The intent vocabulary is now treated as part of the frozen V1 semantic dataset definition.

The model should predict one intent together with the semantic parameters required by that intent.

### 4.2 V1 Parameters

The V1 semantic parameter schema has been finalized.

Supported fields are:

- `channel`
- `gain_db`
- `direction`
- `amount_db`
- `filter_type`
- `cutoff_hz`
- `feature`
- `threshold_db`
- `power_mode`
- `query_target`
- `reset_scope`

The required parameter set depends on the predicted intent.

Examples include:

    SET_GAIN
        channel
        gain_db

    ADJUST_GAIN
        channel
        direction
        amount_db

    SET_FILTER
        channel
        filter_type
        cutoff_hz

    SET_THRESHOLD
        feature
        threshold_db
        optional channel

    QUERY_STATUS
        query_target
        optional channel

    RESET_CONFIGURATION
        reset_scope
        optional channel

The semantic model output should remain constrained to this structured schema rather than generating unrestricted text.

### 4.3 Initial Parameter Representation

For the first model, discrete classification should be preferred over unrestricted regression.

Example gain classes:

```text
-12, -9, -6, -3, 0, +3, +6, +9, +12 dB
```

This simplifies:

- training,
- evaluation,
- quantization,
- embedded validation,
- error analysis.

Continuous regression can be explored later.

---

## 5. Dataset Strategy

### 5.1 Text-Level Dataset

The V1 text dataset has been implemented and frozen.

The dataset is generated from controlled intent-specific template families while preserving semantic correctness and split-specific linguistic separation.

Major linguistic styles include:

- direct
- polite
- request
- declarative
- informal

Template families are exclusive to a single dataset split, while all major linguistic styles appear in train, validation, and test.

Exact rendered text is also prevented from appearing across multiple splits.

The accepted V1 text dataset contains:

    Training:    4984 samples
    Validation:  2519 samples
    Test:        2496 samples

Each record contains the canonical text together with the complete structured semantic target.

The text dataset is now treated as the semantic source of truth for all later speech generation.

See [Dataset Design](docs/dataset_design.md) for the detailed semantic-dataset design and generation rules.

### 5.2 Speech Dataset

The V1 speech dataset is generated from the frozen canonical text dataset.

Kokoro-82M has been selected as the V1 TTS engine.

The speech-generation pipeline is:

    canonical text record
            |
            v
    versioned speech-surface rendering
            |
            v
    speech manifest
            |
            v
    Kokoro TTS synthesis
            |
            v
    clean speech waveform
            |
            v
    16 kHz mono PCM WAV

The speech-surface stage allows written technical forms to be converted into reliable spoken forms without changing the canonical semantic dataset.

Examples include:

    Hz   -> hertz
    AGC  -> A G C

Exact-thousand `kHz` values may use valid spoken variants such as:

    eight kilohertz
    eight K hertz
    eight thousand hertz

Canonical `dB` values are deterministically rendered as either:

    D B
    decibels

Canonical `decibels` values remain unchanged.

Literal `dB` is not passed to the V1 TTS engine. This provides true acoustic variation while avoiding dependence on the TTS engine's interpretation of the abbreviation.

V1 uses one synthesized realization per canonical text record.

The V1 voice sets are fully disjoint:

    Train:
    af_heart
    am_fenrir
    bf_emma

    Validation:
    af_bella
    bm_george

    Test:
    am_michael

Voice assignment is deterministic and approximately balanced within each split.

V1 uses clean synthesized speech only.

Background noise, reverberation, microphone-response simulation, and other acoustic augmentation are deferred until after the clean-speech baseline is validated.

See [Speech Dataset Design](docs/speech_dataset_design.md) for the detailed speech-generation, pronunciation, voice-allocation, and manifest design.


### 5.3 Train / Validation / Test Separation

The V1 dataset uses both linguistic and speaker separation.

At the text level:

- template families are exclusive to a split,
- exact rendered utterances are exclusive across splits,
- all major linguistic styles appear in all splits.

At the speech level:

- training, validation, and test use fully disjoint Kokoro voice sets,
- each canonical text record produces one speech realization,
- voice assignment is deterministic.

This design evaluates generalization across both:

    unseen linguistic constructions
    +
    unseen speakers

The accepted V1 sample counts are:

    Training:    4984
    Validation:  2519
    Test:        2496

The original percentage-based split target is no longer used as the primary definition; the frozen dataset and its validated counts are now authoritative.

---

## 6. Audio Frontend

### 6.1 Initial Audio Format

The V1 target audio format is:

    Sample rate:      16 kHz
    Channels:         Mono
    Encoding:         16-bit PCM
    Container:        WAV
    Expected duration: Approximately 1.5–6.0 seconds
    Hard maximum:      6.5 seconds

Generated clips longer than 6.0 seconds are accepted with a validation warning. Clips longer than 6.5 seconds are treated as errors.

The complete V1 generated speech dataset has been validated:

- all 9,999 generated clips pass validation,
- 29 clips exceed 6.0 seconds,
- all clips remain within the 6.5-second hard maximum,
- the longest observed clip is 6.4 seconds.

Kokoro generates speech at a higher native sample rate. The speech-generation pipeline resamples the synthesized audio to the canonical 16 kHz format and stores it as mono PCM-16 WAV before frontend processing.

The actual duration of each synthesized utterance is preserved rather than forcing every sample to a fixed duration.

### 6.2 Feature Extraction

The V1 frontend uses the following normalized log-Mel processing pipeline:

```text
PCM Audio
   |
   v
400-Sample Framing
25 ms
   |
   v
Hann Window
   |
   v
Zero-Pad to 512
   |
   v
512-Point Real FFT
   |
   v
Power Spectrum
257 bins
   |
   v
40-Band HTK Mel Filter Bank
20 Hz – 8 kHz
   |
   v
Natural Log Compression
floor = 1e-10
   |
   v
Per-Mel-Bin Normalization
   |
   v
Normalized Log-Mel Spectrogram
```

Selected V1 parameters:

```text
sample_rate       = 16000 Hz

win_length        = 400 samples
window_duration   = 25 ms

hop_length        = 160 samples
hop_duration      = 10 ms

window_function   = Hann
n_fft             = 512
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

The neural-network input contract is initially:

```text
float32 [batch, time, mel_bins]
```

rather than raw PCM audio.

Runtime/reference preprocessing code is located under:

```text
src/speech_to_intent/preprocessing/
```

and includes:

```text
features.py
mel_filterbank.py
normalization.py
frontend.py
```

The lower-level frontend exposes explicit intermediate stages:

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
```

The application-facing canonical preprocessing API is:

```text
compute_normalized_log_mel_spectrogram()
```

in:

```text
src/speech_to_intent/preprocessing/frontend.py
```

Offline audio calibration and analysis tools are located under:

```text
src/speech_to_intent/audio/
```

and include:

```text
analyze_features.py
export_normalization.py
validate_normalization.py
```

The normalization calibration flow is:

```text
training WAVs
    |
    v
analyze_features.py
    |
    v
data/reports/log_mel_statistics.json
    |
    v
export_normalization.py
    |
    v
data/preprocessing/v1_normalization.json
    |
    v
preprocessing/normalization.py
    |
    v
normalized model features
```

The frozen normalization artifact contains 40 per-Mel-bin mean values and 40 inverse-standard-deviation values derived from the complete training split.

The full training set has been reprocessed through the frozen artifact and produces approximately zero mean and unit standard deviation in all 40 Mel bins.

Representative normalized log-Mel spectrograms from train, validation, and test have also been visually inspected using a common `[-4, 4]` display range. The inspected examples show expected quiet regions, distinct speech-dependent temporal and spectral structure, and no obvious clipping, saturation, band collapse, or normalization artifact.

A frozen preprocessing reference set is generated by:

```text
experiments/export_preprocessing_reference.py
```

and stored under:

```text
data/preprocessing/reference/v1/
```

One representative WAV from each train, validation, and test split is stored with the following reference tensors:

```text
waveform
power
mel
log_mel
normalized_log_mel
```

These references support both Python regression testing and future MCU/DSP numerical-equivalence testing.

The regression test:

```text
tests/test_preprocessing_reference.py
```

recomputes all preprocessing stages and requires exact equality with the saved Python reference tensors.

The canonical frontend and the explicit single-pass reference path are also tested for exact equality.

No normalization remains a possible future MCU/DSP optimization if preprocessing cost must be reduced. Global, per-utterance, and per-frame normalization are not planned for V1.

Keeping feature extraction outside the model allows later evaluation of whether it should run on:

- MCU CPU,
- DSP,
- vendor DSP library,
- NPU,
- or inside the neural graph.

See [Audio Preprocessing](docs/audio_preprocessing.md) for the detailed preprocessing definition, calibration process, normalization rationale, regression-reference design, and embedded implementation considerations.

---

## 7. Initial Transformer Architecture

The initial V1 transformer architecture is now implemented.

The model is intentionally small, explicit, and easy to analyze.

The implemented architecture is:

```text
Normalized Log-Mel Input
[batch, time, 40]
        |
        v
Dynamic Padding
        |
        +--> lengths
        |
        +--> valid_mask
        |
        v
Temporal Downsampling
Conv1d 40 -> 40
kernel=3, stride=2, padding=1
        |
        v
ReLU
        |
        v
Conv1d 40 -> 40
kernel=3, stride=2, padding=1
        |
        v
ReLU
approximately 4x temporal reduction
        |
        v
[batch, reduced_time, 40]
        |
        v
Input Projection
Linear(40 -> 64)
        |
        v
[batch, reduced_time, 64]
        |
        v
Fixed Sinusoidal Positional Encoding
        |
        v
[batch, reduced_time, 64]
        |
        v
Transformer Encoder Block 1
        |
        v
Transformer Encoder Block 2
        |
        v
[batch, reduced_time, 64]
        |
        v
Masked Mean Pooling
        |
        v
[batch, 64]
        |
        +--> Intent Head
        +--> Channel Head
        +--> Gain Head
        +--> Direction Head
        +--> Amount Head
        +--> Filter-Type Head
        +--> Cutoff Head
        +--> Feature Head
        +--> Threshold Head
        +--> Power-Mode Head
        +--> Query-Target Head
        +--> Reset-Scope Head
```

The frozen initial transformer dimensions are:

```text
frontend feature width = 40

temporal downsampling:
    2 x Conv1d

temporal reduction:
    approximately 4x

d_model:
    64

attention heads:
    4

head dimension:
    16

encoder layers:
    2

FFN dimension:
    128

FFN activation:
    ReLU

transformer normalization:
    pre-norm

positional encoding:
    fixed sinusoidal

temporal pooling:
    masked mean

dropout:
    none in the initial implementation
```

The model uses explicit Q, K, and V projections rather than a high-level transformer module.

The V1 output heads are:

```text
intent          11 classes
channel          4 classes
gain_db          9 classes
direction        2 classes
amount_db        4 classes
filter_type      2 classes
cutoff_hz        7 classes
feature          3 classes
threshold_db     5 classes
power_mode       3 classes
query_target     5 classes
reset_scope      3 classes
```

All heads return raw logits.

Parameter heads do not include an additional NULL class.

Instead, samples for which a parameter is not applicable will exclude that parameter head from the training loss.

The complete architecture is implemented under:

```text
src/speech_to_intent/models/transformer/
```

Detailed design rationale and tensor behavior are documented in:

```text
docs/model_design.md
```

### 7.1 Temporal Downsampling

At the V1 hard maximum duration of 6.5 seconds:

```text
6.5 s x 16,000 samples/s
=
104,000 samples
```

Using a 400-sample analysis window and a 160-sample hop produces:

```text
floor((104000 - 400) / 160) + 1
=
648 Mel frames
```

The V1 model uses two learned temporal `Conv1d` stages.

Each stage uses:

```text
kernel_size = 3
stride      = 2
padding     = 1
```

Each stage reduces sequence length according to approximately:

```text
L_out = ceil(L / 2)
```

Therefore:

```text
648
 ↓
324
 ↓
162
```

The maximum V1 transformer sequence is therefore:

```text
162 tokens
```

This substantially reduces the quadratic cost of self-attention while retaining temporal resolution appropriate for short spoken commands.

The final V1 choice should still be validated after training against:

- intent accuracy,
- parameter accuracy,
- exact-command accuracy,
- peak activation memory,
- attention memory,
- inference latency,
- later MCU/DSP/NPU constraints.

The current approximately 4x reduction is the reference baseline rather than an irreversible optimization choice.

### 7.1 Temporal Downsampling

At the V1 hard maximum duration of 6.5 seconds:

```text
6.5 s × 16,000 samples/s = 104,000 samples
```

Using a 400-sample analysis window and a 160-sample hop produces:
floor((104000 - 400) / 160) + 1
= 648 Mel frames

Standard self-attention scales approximately with:
O(N^2)

Temporal reduction should therefore occur before transformer self-attention.

The current initial target is approximately 4x temporal downsampling:

648 Mel frames
      |
      v
temporal downsampling
      |
      v
approximately 162 transformer tokens

This substantially reduces attention cost while retaining useful temporal resolution for short spoken commands.

The 6.5-second maximum is an engineering limit rather than an expectation that every utterance will approach the maximum duration.

The final downsampling factor should be validated against:

model accuracy,
peak activation memory,
attention memory,
target MCU/NPU/DSP SRAM,
inference latency.

---

## 8. Transformer Implementation Strategy

The V1 transformer is implemented using explicit PyTorch primitives rather than hiding the attention calculation inside a high-level transformer module.

This was chosen for both learning and deployment visibility.

The major implemented components are:

```text
TemporalDownsampler
InputProjection
SinusoidalPositionalEncoding
MultiHeadSelfAttention
TransformerEncoderBlock
TransformerEncoder
MaskedMeanPooling
OutputHeads
```

The self-attention path is explicitly implemented as:

```text
Input
  |
  v
Q Projection
K Projection
V Projection
  |
  v
Split Into 4 Heads
  |
  v
Q x K^T
  |
  v
Scale by 1 / sqrt(head_dim)
  |
  v
Apply Padding Mask
  |
  v
Softmax
  |
  v
Attention Weights x V
  |
  v
Combine Heads
  |
  v
Output Projection
```

For the V1 configuration:

```text
d_model   = 64
num_heads = 4
head_dim  = 16
```

The encoder block uses a pre-norm structure:

```text
x
 |
 +----------------------+
 |                      |
 v                      |
LayerNorm               |
 |                      |
 v                      |
Self-Attention          |
 |                      |
 v                      |
attention_output        |
 |                      |
 +------ add x <---------+
 |
 v
x1
 |
 +----------------------+
 |                      |
 v                      |
LayerNorm               |
 |                      |
 v                      |
Linear 64 -> 128        |
 |                      |
 v                      |
ReLU                    |
 |                      |
 v                      |
Linear 128 -> 64        |
 |                      |
 v                      |
ffn_output              |
 |                      |
 +------ add x1 <--------+
 |
 v
output
```

Two independent encoder blocks are stacked.

The encoder layers do not share parameters.

Padding behavior is explicit throughout the model:

```text
True  = valid token
False = padded token
```

Invalid key positions are masked before attention softmax.

Padded query positions are returned to zero after attention and encoder sublayers.

Tests verify that changing numerical values in padded positions does not change valid transformer outputs.

The attention implementation is intentionally based primarily on:

- linear layers,
- matrix multiplication,
- element-wise scaling,
- masking,
- softmax,
- residual addition,
- LayerNorm.

This exposes the operations that will later require MCU, DSP, NPU, and quantization analysis.

In particular, attention softmax is treated differently from the final classification outputs.

Final intent and parameter heads return raw logits, and their winning class can be selected by `argmax` when probabilities are not required.

Attention softmax cannot simply be removed because its outputs are used as weights when combining the value vectors.

Future embedded work should therefore characterize attention components individually:

```text
Q/K/V projections
QK^T matrix multiplication
attention scaling
softmax
attention-weight x V
output projection
LayerNorm
feed-forward layers
```

The explicit implementation makes those measurements and later integer-math experiments possible without restructuring the reference model first.

Benefits:

- exposes transformer internals,
- makes tensor shapes understandable,
- simplifies operator analysis,
- helps determine which operations map to embedded accelerators,
- makes memory and compute bottlenecks easier to identify.

---

## 9. Export Compatibility Requirement

Exportability should be treated as a development requirement.

The model should regularly be tested using:

```python
torch.export.export(model, example_inputs)
```

Recommended automated tests:

```text
test_training_forward()
test_inference_forward()
test_output_shapes()
test_torch_export()
test_saved_model_reload()
```

Avoid unnecessary Python-side control flow based on tensor values when it would interfere with model export.

---

## 10. Evaluation Metrics

Model evaluation should separate optimization metrics from end-system correctness.

### 10.1 Implemented Training Metrics

The current training loop records the following metrics for both training and validation:

- total loss,
- intent loss,
- each parameter-head loss,
- overall intent accuracy,
- intent confusion matrix.

Intent accuracy is calculated using sample counts across the complete epoch.

The intent confusion matrix has shape:

    [11, 11]

with:

    rows    = true intent
    columns = predicted intent

The matrix is accumulated across the complete epoch rather than averaged across batches.

### 10.2 Per-Intent Accuracy

Per-intent accuracy is derived from the confusion matrix.

For intent `i`:

    per_intent_accuracy[i]
        =
    confusion_matrix[i, i]
        /
    sum(confusion_matrix[i, :])

This measures how often samples belonging to a particular true intent are classified correctly.

If an evaluated dataset contains no samples for an intent, its per-intent accuracy is undefined and is represented as `null` rather than zero.

Per-intent accuracy is useful for distinguishing:

- broadly poor generalization,
- a small number of difficult intents,
- asymmetric confusion between intent pairs,
- class-specific data or language problems.

### 10.3 Validation Confusion-Matrix Artifact

Every completed training invocation produces:

    validation_confusion_matrix.json

The file describes the validation confusion matrix from the epoch having the lowest validation total loss within that invocation.

It stores:

- selected epoch,
- validation total loss,
- overall validation intent accuracy,
- ordered intent names,
- raw confusion matrix,
- per-intent correct counts,
- per-intent sample counts,
- per-intent accuracy.

The selection criterion matches the current `best.pt` checkpoint criterion.

### 10.4 Parameter Accuracy

Parameter-head accuracy remains to be added.

For each active parameter field, evaluation should measure classification accuracy only for examples where that parameter is semantically active.

Examples include:

- channel accuracy,
- gain accuracy,
- direction accuracy,
- amount accuracy,
- filter-type accuracy,
- cutoff-frequency accuracy,
- feature accuracy,
- threshold accuracy,
- power-mode accuracy,
- query-target accuracy,
- reset-scope accuracy.

Inactive semantic fields must not be treated as classification errors.

### 10.5 Exact-Command Accuracy

Exact-command accuracy remains a required system-level metric.

An output is correct only when:

1. the predicted intent is correct, and
2. every parameter required by that intent is correct.

Example:

    Expected:
    SET_GAIN / channel=2 / gain=-6

    Predicted:
    SET_GAIN / channel=2 / gain=-6

This counts as an exact-command success.

If either the intent or any required parameter is incorrect, the complete command is incorrect.

Exact-command accuracy will ultimately be one of the primary measures of whether the model is suitable for device control.

### 10.6 Generalization Metrics

After the clean baseline is stable, evaluation should also measure:

- performance by speaker,
- performance by linguistic construction,
- performance on the held-out test voices,
- performance on unseen phrasing,
- performance under acoustic noise,
- performance under reverberation,
- performance under microphone-response variation.

Noise and acoustic-augmentation evaluation remain deferred until the clean-speech reference model is understood.

### 10.7 Metric Interpretation

Training metrics are useful for optimization.

Validation metrics are used for model-development decisions.

The frozen test split should not be repeatedly used for model-selection decisions.

The intended progression is:

    training
        ↓
    validation-driven development
        ↓
    architecture and training decisions stabilized
        ↓
    final test evaluation

This preserves the usefulness of the test split as an estimate of performance on previously unseen linguistic constructions and speakers.

---

## 11. Model Characterization

Before quantization or embedded deployment, characterize the FP32 reference model.

Track:

- number of parameters,
- model file size,
- MACs / FLOPs,
- peak activation size,
- major intermediate tensor sizes,
- input feature memory,
- host CPU inference latency,
- operator composition.

Create a model-comparison table as architectures are explored.

Example:

| Model | Params | MACs | Peak Activation | Accuracy | Exact Command |
|---|---:|---:|---:|---:|---:|
| T64-2L | TBD | TBD | TBD | TBD | TBD |
| T96-2L | TBD | TBD | TBD | TBD | TBD |
| T96-4L | TBD | TBD | TBD | TBD | TBD |

---

## 12. Milestones

### Milestone 1 — FP32 Speech-to-Intent Reference Model

#### Goals

Build, train, evaluate, export, and characterize a working floating-point speech-to-intent model in PyTorch using the accepted V1 semantic and speech datasets.

#### Completed Foundations

The following dataset and preprocessing work is complete:

- finalized V1 intent vocabulary,
- finalized semantic parameter schema,
- frozen V1 text dataset,
- text dataset generation and validation,
- Kokoro-82M V1 TTS pipeline,
- six selected Kokoro voices,
- fully disjoint train/validation/test voice allocation,
- deterministic speech-surface rendering,
- deterministic voice assignment,
- train/validation/test speech manifests,
- complete clean V1 speech synthesis,
- canonical 16 kHz mono PCM WAV generation,
- complete speech-level validation,
- 6.5-second hard audio-duration limit,
- explicit 400-sample framing,
- 160-sample frame hop,
- Hann window,
- zero-padding to a 512-point FFT,
- 512-point real FFT,
- 257-bin power spectrum,
- 40-band HTK Mel filter bank,
- 20 Hz to 8 kHz Mel-frequency range,
- natural-log compression,
- `1e-10` Mel-energy floor,
- training-set feature analysis,
- per-Mel-bin training-set normalization,
- frozen normalization artifact,
- canonical waveform-to-normalized-log-Mel preprocessing.

The following model-interface and model work is complete:

- variable-length sample representation,
- dynamic batch padding,
- explicit sequence lengths,
- valid-sample masks,
- approximately 4x temporal downsampling,
- input projection,
- sinusoidal positional encoding,
- explicit multi-head self-attention,
- two pre-norm transformer encoder blocks,
- masked temporal mean pooling,
- intent classification head,
- parameter classification heads,
- model-output structure,
- model configuration reporting through the model itself.

The following training infrastructure is complete:

- semantic target encoding,
- inactive-target masking,
- masked parameter cross-entropy,
- training data bridge,
- training batch collation,
- AdamW optimizer configuration,
- training step,
- training epoch,
- validation epoch,
- multi-epoch training loop,
- checkpoint saving,
- checkpoint loading,
- resume support,
- command-line training entry point,
- deterministic random-seed control,
- intent accuracy,
- intent confusion matrix,
- per-intent accuracy,
- run-level experiment tracking,
- manifest SHA-256 fingerprinting,
- normalization-artifact SHA-256 fingerprinting,
- model configuration recording,
- training-history recording,
- validation confusion-matrix artifact.

#### Current Run Structure

Each training invocation creates an independent experiment directory:

    models/runs/<run_id>/
        run.json
        history.json
        validation_confusion_matrix.json
        checkpoints/
            latest.pt
            best.pt

Every invocation creates a new run, including resumed training.

A resumed run records the checkpoint from which it originated.

This keeps experiments immutable and provides an explicit history of training decisions.

#### Reproducibility

Training supports explicit seed control.

The seed currently controls:

- model initialization,
- training DataLoader shuffle order.

Repeated fresh CPU runs using the same seed have produced identical observed training metrics.

Different seeds produce different optimization trajectories.

Exact bit-for-bit continuation after resume is not yet guaranteed because complete random-number-generator state is not stored in checkpoints.

#### Initial Training Result

The implemented V1 model successfully learns the training problem.

Initial experiments show:

- decreasing training loss,
- increasing training intent accuracy,
- early validation improvement,
- validation degradation after approximately epoch 5.

This is evidence that the training pipeline is functioning and also indicates overfitting in the current baseline configuration.

A representative initial experiment reached:

    epoch 5:
        validation intent accuracy ≈ 40.7%

    epoch 10:
        training intent accuracy ≈ 68.8%
        validation intent accuracy ≈ 32.6%

The next step is diagnosis through per-intent metrics and confusion matrices rather than immediate architectural modification.

#### Remaining Milestone 1 Deliverables

The remaining FP32-reference work is:

1. Establish a formally recorded baseline training run using the completed run-tracking infrastructure.
2. Analyze validation intent confusion and per-intent accuracy.
3. Add parameter-head accuracy metrics.
4. Add exact-command accuracy.
5. Determine whether loss weighting is required.
6. Evaluate regularization such as dropout.
7. Evaluate learning-rate and weight-decay sensitivity.
8. Select the best validated FP32 training configuration.
9. Evaluate the frozen test split.
10. Verify `torch.export`.
11. Characterize parameter count.
12. Characterize model file size.
13. Characterize MACs / FLOPs.
14. Characterize major intermediate tensors.
15. Characterize peak activation memory.
16. Measure host CPU inference latency.
17. Record the FP32 reference baseline.

#### Milestone 1 Success Criteria

Milestone 1 is complete when:

- the model reliably learns the speech-to-intent task,
- validation behavior is understood,
- intent accuracy is measured,
- per-intent behavior is measured,
- parameter accuracy is measured,
- exact-command accuracy is measured,
- the frozen test set has been evaluated,
- the model successfully passes `torch.export`,
- model compute and memory characteristics are recorded,
- the selected FP32 baseline is reproducible from recorded configuration and dataset fingerprints.

---

### Milestone 2 — FP32 ExecuTorch Export

#### Goals

Deploy the selected FP32 PyTorch reference model through the ExecuTorch workflow without intentionally changing model behavior.

The conceptual flow is:

    PyTorch FP32 reference
        ↓
    torch.export
        ↓
    ExecuTorch conversion
        ↓
    host runtime validation
        ↓
    target backend evaluation

#### Deliverables

- successful ExecuTorch conversion,
- exported-model artifact,
- output comparison against the PyTorch reference,
- operator compatibility analysis,
- runtime memory analysis,
- host inference measurement,
- identification of unsupported or inefficient operators.

#### Success Criteria

- converted model executes correctly,
- outputs remain within defined numerical tolerances,
- semantic predictions match the FP32 reference on the validation corpus,
- memory and runtime characteristics are recorded.

---

### Milestone 3 — FP32 LiteRT / TFLite Evaluation

#### Goals

Evaluate LiteRT/TFLite as an independent deployment path for the same reference model.

#### Deliverables

- model conversion,
- compatibility analysis,
- reference-output comparison,
- host inference measurement,
- operator inspection,
- memory characterization.

#### Success Criteria

- the model converts and executes successfully,
- behavior remains consistent with the PyTorch reference,
- differences from the ExecuTorch path are documented.

---

### Milestone 4 — Quantization

#### Goals

Evaluate reduced-precision forms of the validated FP32 model.

Initial candidates include:

- INT8,
- FP16 where supported.

#### Deliverables

- quantized model artifacts,
- accuracy comparison,
- exact-command comparison,
- model-size comparison,
- activation-memory comparison,
- latency comparison where meaningful.

Quantization should be evaluated against the frozen FP32 reference rather than combined with unrelated architecture changes.

---

### Milestone 5 — Embedded Deployment

#### Goals

Deploy the selected model/runtime combination on an MCU-class target containing an appropriate NPU or DSP acceleration path.

#### Deliverables

- target integration,
- embedded preprocessing implementation or integration,
- Python-versus-embedded preprocessing equivalence testing,
- model-output equivalence testing,
- target latency measurement,
- SRAM and flash usage,
- accelerator utilization analysis,
- power measurement where practical.

The final deployment path should be selected using measured system behavior rather than framework preference alone.

---

## 13. Deployment Comparison Framework

The PyTorch model and evaluation corpus should remain fixed while deployment technologies are compared.

Initial comparison table:

| Metric | PyTorch FP32 | ExecuTorch FP32 | LiteRT FP32 | ExecuTorch INT8 | LiteRT INT8 |
|---|---:|---:|---:|---:|---:|
| Intent Accuracy | | | | | |
| Parameter Accuracy | | | | | |
| Exact-Command Accuracy | | | | | |
| Model / Artifact Size | | | | | |
| Peak RAM | | | | | |
| MACs | | | | | |
| Latency | | | | | |
| Accelerator Coverage | N/A | | | | |

This is intended to separate:

- model quality,
- conversion effects,
- quantization effects,
- runtime overhead,
- hardware acceleration.

---

## 14. Questions Intentionally Deferred

The following should not constrain Milestone 1 unless required:

- final MCU selection,
- final NPU selection,
- ExecuTorch vs LiteRT as the winning deployment path,
- TFLite Micro,
- wake-word engine,
- streaming inference,
- continuous listening,
- multilingual support,
- on-device text generation,
- LLM-based configuration planning,
- FP16 vs INT8 final format.

These questions should be revisited after the baseline model is characterized.

---

## 15. Future Extensions

Once the baseline is working, possible research directions include:

### Model Architecture

- deeper transformer encoders,
- reduced-width transformers,
- Conformer-style encoders,
- local attention,
- windowed attention,
- linear-attention variants,
- alternate pooling strategies.

### Speech Processing

- streaming inference,
- voice-activity detection,
- wake word,
- noise robustness,
- multilingual speech-to-intent,
- speaker-independent evaluation.

### Intent Modeling

- continuous parameter regression,
- hierarchical intents,
- semantic slot filling,
- confidence estimation,
- out-of-distribution rejection,
- ambiguous-command handling.

### Configuration Intelligence

Future systems could add a constrained planning layer.

Example:

```text
User:
“Configure this for speech in a noisy room.”

Speech-to-intent output:
application = speech
environment = noisy

Configuration planner:
enable noise reduction
enable AGC
enable high-pass filtering
select speech-oriented filter parameters
```

The planner should remain separated from the low-level device-control interface.

---

## 16. Repository Structure

The project uses a `src`-layout Python package and separates dataset generation, runtime preprocessing, model definition, training, export, and generated model artifacts.

The current relevant structure is:

    speech_to_intent/
    |
    +-- pyproject.toml
    +-- requirements.txt
    +-- embedded_speech_to_intent_transformer_project_plan.md
    |
    +-- docs/
    |   +-- dataset_design.md
    |   +-- speech_dataset_design.md
    |   +-- audio_preprocessing.md
    |   +-- model_design.md
    |
    +-- data/
    |   |
    |   +-- text/
    |   |   +-- train.jsonl
    |   |   +-- validation.jsonl
    |   |   +-- test.jsonl
    |   |
    |   +-- speech/
    |   |   +-- manifests/
    |   |   |   +-- train.jsonl
    |   |   |   +-- validation.jsonl
    |   |   |   +-- test.jsonl
    |   |   |
    |   |   +-- train/
    |   |   +-- validation/
    |   |   +-- test/
    |   |
    |   +-- preprocessing/
    |   |   +-- v1_normalization.json
    |   |
    |   +-- external_models/
    |       +-- kokoro/
    |
    +-- src/
    |   +-- speech_to_intent/
    |       |
    |       +-- audio/
    |       |
    |       +-- preprocessing/
    |       |
    |       +-- models/
    |       |   +-- transformer/
    |       |       +-- model_input.py
    |       |       +-- model.py
    |       |
    |       +-- training/
    |       |   +-- targets.py
    |       |   +-- loss.py
    |       |   +-- training_data_bridge.py
    |       |   +-- train_step.py
    |       |   +-- checkpoint.py
    |       |   +-- metrics.py
    |       |   +-- run_tracking.py
    |       |   +-- train.py
    |       |
    |       +-- export/
    |
    +-- tests/
    |   +-- test_preprocessing_reference.py
    |   +-- test_transformer_model_input.py
    |   +-- test_transformer_model.py
    |   +-- test_training_targets.py
    |   +-- test_training_target_batching.py
    |   +-- test_training_loss.py
    |   +-- test_training_data_bridge.py
    |   +-- test_train_step.py
    |   +-- test_checkpoint.py
    |   +-- test_metrics.py
    |   +-- test_run_tracking.py
    |   +-- test_training_cli.py
    |   +-- test_training_entrypoint.py
    |
    +-- models/
        +-- runs/
        |   +-- <run_id>/
        |       +-- run.json
        |       +-- history.json
        |       +-- validation_confusion_matrix.json
        |       +-- checkpoints/
        |           +-- latest.pt
        |           +-- best.pt
        |
        +-- exported/
        +-- quantized/

The top-level `models/` directory contains artifacts produced by this project.

Training experiments are isolated under:

    models/runs/

Each training invocation creates a new timestamp-based run directory.

Run directories contain both experiment metadata and the checkpoints generated by that invocation.

Third-party model assets used for dataset creation, such as Kokoro, remain under:

    data/external_models/

They are intentionally separated from models produced by the speech-to-intent project itself.

The source-code responsibilities are intentionally separated:

    audio/
        offline dataset analysis and calibration

    preprocessing/
        canonical runtime/reference waveform-to-feature processing

    models/
        learned model definition and model-input behavior

    training/
        target encoding, losses, dataset bridge, optimization,
        metrics, checkpointing, experiment tracking, and CLI

    export/
        later torch.export, ExecuTorch, LiteRT, and deployment flows

This separation should be preserved as the project moves from model development into export and embedded deployment.

---

## 17. Immediate Next Steps

The semantic dataset, speech-generation pipeline, clean V1 speech dataset, audio validation, normalized log-Mel frontend, model-input interface, transformer model, training pipeline, checkpoint system, reproducibility controls, intent metrics, confusion-matrix metrics, resume behavior, and experiment run tracking are now implemented and validated.

The project has moved from infrastructure development into FP32 model evaluation.

The current work sequence is:

1. Inspect the validation confusion matrix from a controlled baseline training run.
2. Analyze per-intent validation accuracy.
3. Identify the dominant intent-confusion pairs.
4. Determine whether validation degradation is broad or concentrated in specific classes.
5. Establish a formally recorded multi-epoch baseline using the completed run-tracking system.
6. Add parameter-head accuracy metrics.
7. Add exact-command accuracy.
8. Evaluate whether parameter-loss weighting should remain uniform or become head-specific.
9. Evaluate regularization, beginning with dropout if validation analysis supports it.
10. Evaluate learning-rate and weight-decay sensitivity through controlled runs.
11. Compare experiments using fixed dataset fingerprints and explicit random seeds.
12. Select the strongest validation configuration without repeatedly consulting the frozen test split.
13. Evaluate the selected configuration on the frozen test split.
14. Verify `torch.export`.
15. Characterize parameter count, model size, compute, intermediate tensor sizes, and peak activation memory.
16. Measure host CPU inference latency.
17. Record the completed FP32 reference baseline.
18. After the FP32 reference model is stable, begin ExecuTorch and LiteRT evaluation.
19. Begin quantization only after conversion behavior and FP32 reference behavior are understood.

The first immediate analysis task is the validation intent confusion matrix.

The initial multi-epoch experiment showed increasing training accuracy while validation performance degraded after approximately epoch 5. Before changing the architecture, the project should determine whether this behavior results from:

- broad overfitting,
- a small number of frequently confused intents,
- unequal difficulty across intents,
- linguistic overlap between intent classes,
- speaker generalization,
- or interactions between the intent and parameter-learning objectives.

Architecture and regularization changes should be evaluated as controlled experiments using:

    random seed
    +
    model configuration
    +
    training configuration
    +
    dataset manifest hashes
    +
    normalization hash
    +
    epoch history
    +
    validation confusion matrix

The frozen test split should remain reserved until validation-driven model-development choices are sufficiently stable.

Acoustic augmentation remains deferred until the clean-speech FP32 baseline is understood.

The exact MCU/DSP implementations of logarithm, normalization, and other preprocessing operations remain deferred until a target hardware platform is selected.

---

## 18. First Project Checkpoint

The first major checkpoint is complete when the following statement is true:

> A small FP32 PyTorch transformer can take a log-Mel representation of a previously unheard spoken command and reliably produce the correct structured device intent and parameters, while also exporting successfully through `torch.export`.

Everything after that checkpoint is deployment engineering and optimization built around a known reference model.
