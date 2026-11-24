# Speech Dataset Design — Embedded Speech-to-Intent Transformer

## 1. Purpose

This document defines the speech-dataset design for the Embedded Speech-to-Intent Transformer project.

The text-level semantic dataset is defined in:

- `dataset_design.md`

The overall project plan is maintained in:

- `speech_to_intent_plan.md`

This document is the authoritative reference for:

- conversion of accepted text utterances into speech,
- TTS generation strategy,
- speaker and voice allocation,
- train/validation/test speaker separation,
- audio file format,
- pronunciation handling,
- speaking-rate and loudness variation,
- silence and utterance boundaries,
- acoustic augmentation,
- background noise,
- reverberation,
- microphone/channel variation,
- speech manifests and metadata,
- reproducibility,
- speech-level validation,
- dataset analysis,
- criteria for freezing the current speech dataset.

The speech stage must preserve the semantic integrity and split strategy of its selected canonical text dataset. **The current accepted dataset is Text V2 / Speech V2**, derived from `data/text/v2/` and stored under `data/speech/text_v2_speech_v2/`. V1 material below is retained as design history; the current implementation and acceptance status are specified in the current-baseline sections.

---

## 2. Speech Dataset Objective

The goal is to convert the accepted text semantic dataset into a realistic but controlled speech dataset suitable for training and evaluating a small embedded speech-to-intent transformer.

The text dataset remains the semantic source of truth. Speech-specific processing may change how an utterance is rendered for synthesis, but it must not change the intended semantic label.

The speech-generation pipeline is:

    accepted canonical text utterance
            |
            v
    speech-surface rendering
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
    audio-format conversion / validation
            |
            v
    speech sample + semantic target
            |
            v
    feature extraction
            |
            v
    small transformer model

The accepted current baseline uses clean synthesized speech only.

Acoustic augmentation such as background noise, reverberation, microphone-response variation, and other robustness-oriented processing is deferred until after the clean-speech baseline is validated.

The speech dataset should introduce controlled speaker and linguistic variation without changing the intended semantic label.

---

## 3. Relationship to the Text Dataset

For the current baseline, canonical source files are `data/text/v2/{train,validation,test}.jsonl`. Audio records refer back to these records through the manifest, while the approved audio dataset omits a small number of recordings that exceeded the 6.5-second duration limit. The canonical text dataset remains unchanged.

The text dataset remains the semantic source of truth.

Every speech sample should be traceable to one accepted text record containing fields such as:

```text
text
intent
channel
gain_db
direction
amount_db
filter_type
cutoff_hz
feature
threshold_db
power_mode
query_target
reset_scope
template_family
```

Speech generation may add metadata, but it must not alter the semantic target.

Examples of speech-specific metadata include:

```text
audio_path
speaker_id
tts_voice
sample_rate_hz
speaking_rate
pitch_shift
gain_dbfs
noise_type
snr_db
reverb
augmentation_id
```

---

## 4. Speech Generation Strategy (V1 foundation and current V2)

The initial speech dataset should use text-to-speech generation.

TTS is preferred for V1 because it provides:

- repeatability,
- low collection cost,
- controlled speaker diversity,
- exact semantic correspondence with the text dataset,
- rapid iteration,
- easy regeneration when text changes,
- a practical path to several thousand labeled utterances.

Human recordings may be added later to test realism and domain transfer.

The initial objective is not to perfectly reproduce all human speech variability.

The objective is to create a controlled baseline that supports:

- model development,
- feature-pipeline validation,
- quantization experiments,
- embedded deployment experiments,
- comparison of deployment frameworks.

Before TTS synthesis, each canonical text record should be converted to a speech-rendering form using the pronunciation-normalization rules defined in Section 8.

### 4.1 Kokoro TTS Engine

Kokoro-82M is selected as the TTS engine for the V1 speech dataset.

Kokoro was selected because it can run locally, supports multiple English voices and accents, can be automated from Python, and does not introduce a per-utterance synthesis cost. This makes it suitable for repeated dataset generation while the speech-to-intent proof of concept is being developed.

An initial listening experiment was performed using six Kokoro voices:

```text
af_heart
af_bella
am_fenrir
am_michael
bf_emma
bm_george
```

The experiment generated 120 clips from 20 representative utterances across all six voices.

Observed utterance durations were:

```text
Minimum:  1.45 seconds
Average:  3.41 seconds
Maximum:  5.58 seconds
```

The synthesized voices sounded natural and did not exhibit significant audible artifacts during the initial listening review. American and British accents were both considered acceptable for the V1 dataset.

The primary issue identified during the experiment was pronunciation of written technical abbreviations rather than general voice quality. In particular, `Hz` and `kHz` were not consistently pronounced as the intended spoken forms across voices.

These findings resulted in the pronunciation-normalization rules defined in Section 8, including:

```text
Hz   -> hertz
kHz  -> kilohertz
AGC  -> A G C
```

`dB` and `decibels` are both retained as valid spoken forms.

The duration measurements also contributed to setting approximately 1.5–6 seconds as the expected V1 utterance range and 6 seconds as the initial maximum supported duration.

Based on the listening experiment, Kokoro and all six evaluated voices are accepted for the V1 clean-speech dataset.

---

## 5. Speaker and Voice Strategy

**Historical V1 baseline:** V1 used six Kokoro voices evaluated during the listening experiment. **Current Text V2 / Speech V2 assignments are listed in Section 5.4.**

The selected voices are:

```text
af_heart
af_bella
am_fenrir
am_michael
bf_emma
bm_george
```

The listening review found these voices to sound natural and did not identify significant accent-related artifacts or synthesis-quality problems.

The primary pronunciation issue discovered during the review was related to technical abbreviations such as `Hz` and `kHz`. Those issues are addressed separately by the pronunciation-normalization rules defined in Section 8 and are not treated as voice-quality failures.

For V1, train, validation, and test use fully disjoint speaker sets.

The accepted V1 allocation is:

    Train:
    af_heart
    am_fenrir
    bf_emma

    Validation:
    af_bella
    bm_george

    Test:
    am_michael

This split tests whether the model generalizes to speakers that were not present during training.

Voice assignment is deterministic and approximately balanced within each split, as described in Section 5.3.

All six voices passed the initial listening evaluation and are accepted for V1. If later synthesis validation reveals a systematic problem with a particular voice, that issue should be documented and resolved before the V1 speech dataset is frozen.

### 5.2 Speaker split strategy

Speaker identity is separated from text-template separation.

V1 uses fully disjoint TTS voice sets for train, validation, and test:

    training voices
    validation voices
    test voice

with no voice shared across splits.

This provides evaluation across both:

    unseen sentence structures
    +
    unseen speakers

The V1 test split currently contains one held-out voice. This is sufficient for the initial proof-of-concept but limits how broadly speaker generalization can be characterized.

Later dataset versions may increase the number of held-out evaluation voices if broader speaker-generalization measurement is required.

### 5.3 Voice assignment

For V1, each canonical text record produces one synthesized speech realization.

Voice assignment is deterministic, split-specific, and versioned.

The current implementation uses:

    voice_assignment_version = "1.0"

The V1 voice allocation is:

    Train:
    af_heart
    am_fenrir
    bf_emma

    Validation:
    af_bella
    bm_george

    Test:
    am_michael

The voice sets are fully disjoint across train, validation, and test.

Each record is assigned a voice only from the set allowed for its split.

Voice selection is based on a stable record key rather than source-file row ordering. Therefore, regenerating the speech manifest produces the same voice assignment even if the canonical text records are reordered.

The assignment method is intended to produce approximately balanced voice usage within each split rather than exact equal counts.

This preserves the text-level semantic balance while also supporting evaluation on voices that were not present during training.

### 5.4 Current Text V2 / Speech V2 voice assignment (accepted)

The current clean speech dataset uses **seven training voices, two validation voices, and one held-out test voice**. These sets are disjoint.

| Split | Assigned voices | Final count per voice |
|---|---|---|
| Train | `af_nova`, `am_fenrir`, `af_heart`, `bm_lewis`, `bf_lily`, `bf_emma`, `am_onyx` | 859, 939, 921, 882, 886, 851, 861, respectively |
| Validation | `bm_george`, `af_bella` | 1,319 and 1,208 |
| Test | `am_michael` | 2,518 |

The expanded training voices originated with Speech V2, while validation and test voices remained held out. During Text V2 speech generation, `af_nicole` produced unusually long utterances and was replaced with `af_nova` after a same-text listening comparison. Only the affected voice recordings were regenerated; the other training audio was preserved. The training voice-assignment policy was updated to version **`2.1`**; validation/test voice-assignment policy remained **`1.0`**. Manifest metadata uses `voice_assignment_versions` to describe these rules. An archived or regenerated manifest must match the exact voice policy in effect rather than silently changing the speaker assignments.

The intended manifest version information for the accepted dataset is:

```json
"voice_assignment_versions": {"train": "2.1", "validation": "1.0", "test": "1.0"}
```

**Provenance caution:** the final validation output establishes the assigned voices and counts, but does not itself verify metadata contents. Confirm version labels against the frozen manifest and `voices.py` when archiving the dataset.

---

## 6. Audio Format

The target embedded frontend is expected to operate on mono speech.

Initial V1 target format:

```text
sample rate:  16 kHz
channels:     mono
encoding:     PCM
bit depth:    16-bit
container:    WAV
```

Rationale:

- 16 kHz is sufficient for speech-command recognition,
- it reduces storage and compute relative to higher sample rates,
- it is compatible with common embedded speech frontends,
- it matches the expected log-Mel feature pipeline.

If a TTS system produces a higher sample rate, audio should be resampled to 16 kHz using a consistent, documented method.

---

## 7. Utterance Duration

The text dataset is expected to produce mostly short configuration commands, but natural phrasing may require more than three seconds for some utterances.

The current clean-speech baseline accepts utterances approximately in the range:

```text
approximately 1.0–6.5 seconds (actual accepted minimum: 1.375 seconds)
```

The accepted **hard maximum is 6.5 seconds**. Durations above **6.0 seconds** receive warnings; durations above **6.5 seconds** are errors and the corresponding audio realizations are excluded from the active speech manifests. The validator also warns about unexpectedly short audio below 1.0 second. Recordings are not truncated to meet the limit.

Speech generation preserves natural utterance duration; actual duration is measured from the WAV during validation and duration analysis (it is not necessarily stored as a manifest field).

Samples significantly outside the expected range should be flagged for review.

### 7.1 Embedded-memory considerations

The maximum supported utterance duration affects embedded memory and compute requirements.

With a typical speech frontend using approximately a 10 ms feature-frame hop, a 6.5-second utterance may initially produce roughly:

    650 feature frames

The planned model architecture should reduce this temporal dimension before transformer self-attention.

For example, a 4× temporal downsampling factor would reduce approximately:

    650 feature frames
            |
            v
    163 transformer tokens

Temporal downsampling is important because most activation storage grows with sequence length, while conventional self-attention also includes components whose memory and computation grow approximately with the square of the transformer sequence length.

The final maximum duration should therefore be validated against the actual target implementation, including:

* feature-buffer memory,
* temporal downsampling factor,
* transformer activation memory,
* attention implementation,
* model precision and quantization,
* runtime buffer reuse,
* available MCU/NPU/DSP SRAM.

The 6.5-second limit is the accepted dataset constraint. It remains an engineering assumption for the MCU target until peak runtime memory and latency are measured on the selected deployment architecture; satisfying the duration constraint alone does not establish hardware feasibility.

### 7.2 Variable-length handling

Speech samples should not be stretched or padded to the 6.5 second maximum during dataset generation merely to create a uniform duration.

The dataset should preserve naturally shorter utterances.

The model pipeline may later use one of several strategies for variable-length inputs:

* padding shorter utterances and using an appropriate mask,
* padding to a fixed deployment window,
* supporting dynamic sequence lengths during development,
* excluding or regenerating audio realizations that exceed the defined maximum duration (no silent truncation),
* streaming or chunked processing if future requirements demand longer commands.

For the current baseline, utterances longer than the configured maximum are flagged, then excluded by removing both the relevant manifest record and the WAV. The canonical text record is retained.

This keeps the semantic dataset intact while making the embedded duration limit an explicit and measurable system constraint.

---

## 8. Pronunciation Strategy

TTS pronunciation must preserve the intended spoken form of the command while remaining faithful to the semantic meaning of the canonical text dataset.

The canonical text representation and the text passed to the TTS engine do not always need to be identical.

Some technical abbreviations and symbolic forms are natural in written commands but may be pronounced inconsistently by TTS systems or across accents. The speech-generation pipeline may therefore apply pronunciation normalization before synthesis.

Special attention is required for technical language such as:

```text
dB
Hz
kHz
AGC
high-pass
low-pass
negative values
positive values
channel numbers
```

Examples that require validation include:

```text
"-6 dB"
"minus six dB"
"negative six decibels"
"8 kHz"
"eight kilohertz"
"AGC"
"A G C"
"automatic gain control"
```

### 8.1 Technical-term pronunciation normalization

The V1 speech-generation pipeline should apply explicit pronunciation rules for technical terms that were found to be ambiguous or inconsistently synthesized during the Kokoro listening experiment.

For V1:

* `Hz` should always be rendered to the TTS engine as `hertz`.
* `kHz` should always be rendered to the TTS engine as `kilohertz` or `K hertz`.
* Frequencies that are exact multiples of 1000 Hz may also be spoken directly in hertz, such as eight thousand hertz.
* `AGC` should be rendered explicitly as `A G C` when the intended spoken form is the acronym.
* `automatic gain control` should remain available as a separate natural-language surface form.
* `dB` may be rendered either as `dB` or `decibels`, because both are realistic spoken forms and should be represented in the speech dataset.

Examples:

```text
Canonical text:
Set the high-pass filter to 120 Hz.

TTS text:
Set the high-pass filter to one hundred twenty hertz.
```

```text
Canonical text:
Set the low-pass filter to 8 kHz.

TTS text:
Set the low-pass filter to eight kilohertz.
```

```text
Canonical text:
Enable AGC on channel one.

TTS text:
Enable A G C on channel one.
```

```text
Canonical text:
Set the gain to -6 dB.

Possible TTS forms:
Set the gain to minus six dB.
Set the gain to minus six decibels.
```

The pronunciation-normalization step is implemented as a versioned speech-surface transformation between the canonical text dataset and TTS synthesis.

The V1 flow is:

    canonical text record
            |
            v
    speech-surface rendering
            |
            v
    speech manifest
            |
            v
    TTS synthesis

The current implementation uses:

    speech_surface_version = "1.0"

The renderer is deterministic. The same canonical record and speech-surface version produce the same `tts_text`.

The renderer changes only the speech-facing representation needed for reliable synthesis. It does not alter the semantic fields or the canonical source text.

For V1, the implemented rules include:

    Hz   -> hertz
    AGC  -> A G C

Exact-thousand frequency values represented using `kHz` may be rendered using multiple valid spoken forms, including:

    1 kHz -> one kilohertz
    1 kHz -> one K hertz
    1 kHz -> one thousand hertz

    4 kHz -> four kilohertz
    4 kHz -> four K hertz
    4 kHz -> four thousand hertz

    8 kHz -> eight kilohertz
    8 kHz -> eight K hertz
    8 kHz -> eight thousand hertz

Existing natural-language forms such as `four kilohertz` or `automatic gain control` are preserved.

`dB` and `decibels` are also preserved rather than normalized to a single form because both are valid spoken representations.

### 8.2 Pronunciation validation

The speech-generation pipeline should verify that the selected TTS system pronounces important technical forms correctly.

Validation should include representative samples across the selected voices and accents.

If pronunciation differs between TTS providers or voices, the text or synthesis controls may need adjustment.

Possible methods include:

* writing spoken forms explicitly,
* applying pronunciation-normalization rules before synthesis,
* using TTS pronunciation controls or SSML where supported,
* maintaining pronunciation-specific surface variants,
* rejecting or regenerating mispronounced samples.

Pronunciation changes must not change the semantic target.

Pronunciation behavior discovered during speech-generation experiments should be documented and incorporated into the normalization rules before generating the full speech dataset.

---

## 9. Speaking-Rate Variation

Real speakers do not speak at a single rate.

Controlled speaking-rate variation was originally considered for V1. The **current accepted V2 baseline uses Kokoro default `speed=1.0`** and relies on different voices for natural variation, rather than modifying speaking rates to enforce a duration limit.

Potential categories:

```text
slow
normal
fast
```

or a continuous TTS rate parameter if supported.

A non-default rate range is not selected for this baseline; any later change requires a separately versioned experiment.

Rate variation should remain intelligible and realistic.

Excessive time-stretching that creates obvious artifacts should be avoided.

---

## 10. Pitch and Prosody Variation

Pitch and prosody may vary naturally across TTS voices.

Additional pitch manipulation is optional for V1.

If explicit pitch augmentation is used, it should remain within a realistic range and should not create synthetic artifacts that dominate the training data.

Prosody diversity should preferably come first from:

- multiple voices,
- TTS style differences,
- speaking-rate variation.

Explicit post-processing should be introduced only when useful.

---

## 11. Loudness and Gain Variation

Speech amplitude should not become a shortcut for intent or split identity.

The dataset should include modest loudness variation while preventing clipping.

The generation pipeline should record or derive a consistent loudness metric.

Possible approaches include:

- RMS normalization,
- peak normalization,
- LUFS-based normalization,
- controlled random gain variation.

The exact V1 normalization approach remains open.

---

## 12. Silence and Utterance Boundaries

Real captured speech usually contains silence before and after an utterance.

The V1 dataset should define how much leading and trailing silence to preserve or introduce.

Potential approach:

```text
leading silence:   randomized small interval
trailing silence:  randomized small interval
```

This helps avoid a model that depends on perfectly aligned utterance boundaries.

Silence distributions should be similar across train, validation, and test.

Excessive silence should be avoided because it increases sequence length and embedded compute without adding useful information.

---

## 13. Clean Speech Baseline

The first generated speech dataset should preserve a clean version of every synthesized sample before augmentation.

Recommended conceptual structure:

```text
clean TTS speech
        |
        +--> retained as clean reference
        |
        +--> augmentation pipeline - Deferred beyond V1
                |
                +--> noisy variants
                +--> reverberant variants
                +--> gain variants
```

Keeping a clean reference supports:

- debugging,
- waveform inspection,
- baseline accuracy,
- augmentation comparisons,
- reproducibility.

---

## 14. Acoustic Augmentation Strategy - Deferred beyond V1

Acoustic augmentation may improve robustness while preserving semantics, but it is not part of the V1 clean-speech dataset.

Potential augmentations for later dataset versions include:

- additive background noise,
- reverberation,
- gain variation,
- limited time-scale variation,
- microphone/frequency-response simulation.

Augmentations should be introduced incrementally.

The recommended sequence is:

```text
1. clean TTS baseline
2. validate model pipeline
3. add one augmentation category
4. measure impact
5. add additional augmentation categories
```

This prevents multiple acoustic effects from obscuring the cause of model failures.

---

## 15. Background Noise - Deferred beyond V1

Background noise is expected in real embedded applications.

Potential noise categories include:

```text
office
home
fan/HVAC
street
vehicle
crowd
music
keyboard
mechanical equipment
```

Noise should be mixed with speech at controlled signal-to-noise ratios.

Possible future SNR values:

```text
20 dB
15 dB
10 dB
5 dB
```

The SNR range for a future augmented dataset should be selected only after the clean V1 baseline is working and characterized.

Noise data should be split carefully to avoid using the exact same noise segments in training and evaluation if the goal is to measure acoustic generalization.

---

## 16. Reverberation - Deferred beyond V1

Reverberation can simulate room acoustics and microphone distance.

Possible approaches:

- real room impulse responses,
- synthetic room impulse responses,
- TTS provider room effects if available.

Reverberation should be introduced only after the clean speech baseline is validated.

Train, validation, and test should not rely on identical room impulse responses if reverberation generalization is being evaluated.

---

## 17. Microphone and Frequency-Response Variation - Deferred beyond V1

Embedded products may use microphones with different frequency responses.

A future robustness stage may simulate:

- high-frequency rolloff,
- low-frequency attenuation,
- simple EQ curves,
- microphone coloration,
- bandwidth limitation.

This is not required for the first clean-speech baseline.

It should be introduced only if it supports the target embedded use case.

---

## 18. Speech Dataset Balance

Speech generation must preserve the semantic balance established by the text dataset.

For V1, balance should be monitored for:

- intent,
- linguistic style,
- semantic parameters,
- speaker/voice.

For later dataset versions that introduce acoustic variation, balance should additionally be monitored for factors such as:

- speaking rate,
- augmentation type,
- noise condition,
- SNR,
- reverberation condition.

A large number of audio variants in future dataset versions should not allow one intent or style to become overrepresented simply because it received more voices or augmentations.


A large number of audio variants should not allow one intent or style to become overrepresented simply because it received more voices or augmentations.

### 18.1 Replication policy

If multiple audio realizations are created for each text record, the replication count should be controlled.

For example:

```text
one clean realization per selected voice
+
optional controlled augmented realizations
```

The speech generator should avoid uncontrolled combinatorial expansion such as:

```text
all voices
× all speaking rates
× all noise types
× all SNR values
× all reverb conditions
```

As with the text generator, the final speech dataset should use controlled sampling.

### 18.2 Speech realizations per text record

For V1, each canonical text record should produce one synthesized speech realization.

The voice used for a record must come only from the voice set assigned to that dataset split.

Voice assignment should be deterministic and approximately balanced within each split so that repeated dataset generation produces the same speaker allocation.

For example:

```text
Train:
af_heart
am_fenrir
bf_emma

Validation:
af_bella
bm_george

Test:
am_michael
```

Training and validation records should be distributed approximately evenly across their assigned voices.

The test split currently uses one held-out voice. This is acceptable for the initial proof-of-concept but should be reconsidered in later dataset versions if broader speaker-generalization measurement is required.

V1 will not synthesize every canonical text record using every available voice. Additional acoustic realizations per text are deferred until the clean-speech baseline has been evaluated.


---

## 19. Train/Validation/Test Leakage Prevention

Speech-level leakage must be considered in addition to text-level leakage.

Potential leakage sources include:

- identical TTS voice across all splits,
- identical noise recordings across splits,
- identical room impulse responses across splits,
- identical augmentation seeds,
- duplicated audio files,
- regenerated versions of the same text in multiple splits.

The text dataset already guarantees split-exclusive rendered utterances.

The speech pipeline should preserve that property and add acoustic leakage checks where appropriate.

---

## 20. Speech Manifest Format

The speech manifest is the versioned generated artifact that connects the frozen canonical text dataset to the speech-generation pipeline.

Each manifest record preserves the complete canonical semantic record and adds the metadata required to reproduce speech synthesis.

The manifest is generated before audio synthesis.

The manifest flow (also used by the current baseline) is:

    frozen canonical text dataset
            |
            + speech-surface rules
            |
            + voice-assignment rules
            |
            v
    speech manifest
            |
            v
    Kokoro synthesis
            |
            v
    WAV files

The current manifest implementation uses:

    manifest_version = "1.0"
    speech_surface_version = "1.0"
    voice_assignment_versions = {"train": "2.1", "validation": "1.0", "test": "1.0"}  # current V2 policy
    tts_engine = "kokoro-82m"

Each manifest record contains the original semantic fields plus speech-generation fields including:

    manifest_id
    split
    source_index
    source_text
    tts_text
    voice
    manifest_version
    speech_surface_version
    voice_assignment_versions
    tts_engine
    audio_path

Historical V1-format example (paths and voice version shown here are not the active V2 paths):

    {
      "text": "Set a high pass filter at 8 kHz on channel one.",
      "intent": "SET_FILTER",
      "channel": 1,
      "gain_db": null,
      "direction": null,
      "amount_db": null,
      "filter_type": "HIGH_PASS",
      "cutoff_hz": 8000,
      "feature": null,
      "threshold_db": null,
      "power_mode": null,
      "query_target": null,
      "reset_scope": null,
      "template_family": "set_filter_direct_01",
      "manifest_id": "14560066e4faed0e0537",
      "split": "train",
      "source_index": 88,
      "source_text": "Set a high pass filter at 8 kHz on channel one.",
      "tts_text": "Set a high pass filter at eight kilohertz on channel one.",
      "voice": "am_fenrir",
      "manifest_version": "1.0",
      "speech_surface_version": "1.0",
      "voice_assignment_version": "1.0",
      "tts_engine": "kokoro-82m",
      "audio_path": "data/speech/train/14560066e4faed0e0537.wav"
    }

`source_text` preserves the canonical utterance from the accepted text dataset.

`tts_text` contains the speech-rendered form that will be supplied to Kokoro.

The semantic fields remain unchanged from the canonical source record.

`manifest_id` provides a stable identifier for the generated speech record.

`audio_path` defines the expected output location of the synthesized WAV file.

The speech manifest acts as the reproducibility boundary between semantic text generation and audio synthesis. This allows pronunciation rules, voice assignment, and TTS implementation details to evolve without modifying the frozen canonical text dataset.

The manifest should be treated as the primary index for speech generation, validation, training, and later speech-dataset analysis.

---

## 21. File Layout

The active dataset identifier is **derived** from the selected text and speech versions, rather than hard-coded in each generator:

```python
TEXT_VERSION = "v2"
SPEECH_VERSION = "v2"
SPEECH_DATASET_NAME = f"text_{TEXT_VERSION}_speech_{SPEECH_VERSION}"
```

Active directory layout:

```text
data/
├── text/
│   ├── v1/                            # Historical canonical text
│   └── v2/
│       ├── train.jsonl
│       ├── validation.jsonl
│       └── test.jsonl
└── speech/
    ├── v2/                            # Preserved earlier Speech V2 experiment
    └── text_v2_speech_v2/
        ├── manifests/
        │   ├── train.jsonl
        │   ├── validation.jsonl
        │   └── test.jsonl
        ├── train/<manifest_id>.wav
        ├── validation/<manifest_id>.wav
        ├── test/<manifest_id>.wav
        └── reports/                    # Duration and analysis reports as generated
```

Manifest records contain the path to their WAV, for example:

```json
"audio_path": "data/speech/text_v2_speech_v2/train/2f3d8d8c8e965e291b4c.wav"
```

Manifest generation consumes `data/text/v2/`; Kokoro synthesis consumes the manifests and writes each `audio_path`. The validator reads the same manifests, so the manifests and WAV directories must always be updated together. The active speech dataset excludes 16 over-duration realizations without changing the canonical text files.

Keep prior dataset versions and their artifacts unchanged for experimental comparability. The first clean-speech dataset has no separate `clean/` or `augmented/` folders because augmentation remains deferred.

---

## 22. Reproducibility

Speech generation should be reproducible from repository-controlled inputs wherever practical.

For V1, the reproducibility chain is:

    frozen canonical text dataset
    + speech-surface version
    + voice-assignment version
    + speech-manifest version
    + Kokoro model/configuration
    + Kokoro voice assets
    + synthesis settings
    + resampling settings
            |
            v
    generated WAV files

The pipeline should record or preserve:

- source text record,
- speech manifest ID,
- speech-surface version,
- voice-assignment version,
- TTS engine and model version,
- voice identifier,
- synthesis parameters,
- random seed where applicable,
- source sample rate,
- resampling implementation and parameters,
- output sample rate,
- relevant software versions.

Kokoro model, configuration, and selected voice assets are retained in the repository so that speech generation does not depend on the continued availability of an upstream model host or download service.

Future dataset versions that introduce augmentation should additionally record:

- augmentation parameters,
- noise source,
- noise offset,
- SNR,
- reverberation source,
- microphone/channel simulation parameters.

A generated V1 audio file should be reproducible from its canonical text record, speech manifest, retained Kokoro assets, and documented synthesis pipeline.

---

## 23. Speech-Level Validation Checks

The `speech_validator.py` checks the manifest-referenced WAV files for:

- File existence, decoding, nonempty finite 1-D samples, and unique manifest IDs/audio paths.
- **16 kHz**, **mono**, **16-bit PCM WAV** output.
- Permitted split-specific voices and matching split metadata.
- **6.5-second hard maximum** (error); **over 6.0 seconds** (warning); under 1.0 second (warning).
- Peak amplitude approaching clipping (warning at or above the configured threshold).
- Cross-split duplicate audio paths and identical WAV byte content when multiple splits are validated together.

The separate audio and linguistic dataset checks provide additional coverage. A passing audio validator does **not**, by itself, prove every manifest entry still matches a canonical text record or that every waveform is perceptually free from distortion; source lineage and representative listening remain part of acceptance review.

The final Text V2 / Speech V2 validation run reported **zero errors, zero missing WAVs, and 113 nonfatal warnings** (27 train, 39 validation, 47 test). One near-clipping training sample was listened to and judged acceptable. See Section 25 for the final per-split statistics.

---

## 24. Speech Dataset Analysis

A V1 speech dataset analysis script should summarize at least:

- sample count by split,
- sample count by intent,
- sample count by speaker/voice,
- sample count by linguistic style,
- duration distribution,
- minimum, mean, maximum, and percentile durations,
- audio-level distribution,
- sample-rate validation,
- channel-count validation,
- clipping rate,
- speaker overlap between splits,
- total audio duration by split,
- missing or invalid audio count.

Useful later analyses may include:

- spectrogram statistics,
- log-Mel feature distributions,
- silence-duration distributions,
- frequency-response differences.

For future augmented dataset versions, analysis should additionally include:

- clean versus augmented counts,
- speaking-rate distribution,
- noise-condition distribution,
- SNR distribution,
- reverberation distribution,
- augmentation balance.

---

## 25. Current Dataset Acceptance: Text V2 / Speech V2

**Status: accepted clean-speech dataset, speech-level validation passed on 2026-10-26.** Text V2 is the semantic source; Speech V2 is the TTS generation approach. The frozen input to model development is the active manifest set under `data/speech/text_v2_speech_v2/manifests/` and its referenced WAV files.

### 25.1 Final split results

| Metric | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Accepted recordings | 6,199 | 2,527 | 2,518 | **11,244** |
| Missing files | 0 | 0 | 0 | **0** |
| Validation errors | 0 | 0 | 0 | **0** |
| Nonfatal warnings | 27 | 39 | 47 | **113** |
| Minimum duration (s) | 1.375 | 1.850 | 1.825 | — |
| Average duration (s) | 3.763 | 4.119 | 4.086 | — |
| Maximum duration (s) | 6.475 | 6.450 | 6.425 | — |
| Voice count | 7 | 2 | 1 | 10 disjoint voices |

The validator output confirmed `Speech validation PASSED.` The warning threshold remains 6.0 seconds, and the hard maximum remains 6.5 seconds; warnings within the limit are expected and do not fail validation. The training near-clipping sample (`293b458373046531e4f4`) was manually checked by listening and accepted.

### 25.2 Exclusion policy and audit trail

The accepted Text V2 dataset originally contained **6,200 train, 2,530 validation, and 2,530 test records** (11,260 total). To satisfy the hard audio duration limit, **16 acoustic samples** were excluded: **1 training, 3 validation, and 12 test**. This corresponds to about **0.14%** of the original records.

For each exclusion, both the manifest record and corresponding WAV were removed. The canonical `data/text/v2/` text files were **not** modified. Thus, the current audio dataset has fewer realizations than the canonical text source by design. Store excluded manifest IDs and the reason `duration > 6.5 seconds` as a provenance record when archiving the dataset; the full excluded-ID inventory is not contained in the validator summary.

### 25.3 Acceptance and remaining work

- **Accepted:** all 11,244 referenced WAVs exist, pass the format and duration rules, and satisfy split-specific voice restrictions; the validator reports zero errors.
- **Accepted:** the seven-voice training set includes `af_nova` instead of `af_nicole`; validation/test voices remain disjoint.
- **Accepted:** the near-clipping sample was auditioned without audible concern.
- **Not yet demonstrated by this validation run:** new preprocessing normalization, reference artifacts, full training integration, MCU memory/latency feasibility, or model accuracy. These belong to the next stage.

Historical V1 acceptance requirements remain useful as general design principles but the current baseline has advanced beyond the initial V1 planning stage.

---

## 26. Implementation Status and Next Stage

### Completed for the current Text V2 / Speech V2 baseline

1. Generated and reviewed Text V2 with explicit action language, contrastive grammar, and action/style balancing.
2. Produced split-specific speech manifests from canonical Text V2 records using version-derived paths.
3. Generated Kokoro clean-speech audio at 24 kHz and resampled to 16 kHz mono PCM_16 WAV.
4. Preserved disjoint voice sets (7 train, 2 validation, 1 test).
5. Diagnosed excessive training clip durations, replacing slow `af_nicole` with `af_nova` in training; validation/test voice sets were unchanged.
6. Removed 16 audio realizations over 6.5 seconds while retaining their canonical text source records.
7. Validated all three final splits together: **11,244 valid WAVs, 0 errors, 113 warnings**.
8. Manually checked the one near-clipping training recording and accepted it.

### Next stage (not yet complete)

1. Freeze and retain the active manifests, WAVs, and exclusion provenance.
2. Generate log-Mel feature statistics using the **6,199 training WAVs only**.
3. Generate new normalization data and reference artifacts without overwriting the prior speech experiment's preprocessing outputs.
4. Update training/validation/test dataset selectors to the combined speech dataset identifier only after its preprocessing artifacts are ready.
5. Run preprocessing and model-training integration tests; establish a new training baseline.
6. Measure accuracy, peak activation memory, and inference latency for the target MCU/NPU/DSP deployment.

Clean-speech robustness augmentation remains deferred until the baseline model is characterized.

---

## 27. Open Questions

### Current Text V2 / Speech V2 baseline

Resolved: version-derived dataset naming; 16 kHz mono PCM_16 WAV; split-disjoint speakers; training `af_nova` replacing `af_nicole`; normal Kokoro synthesis speed; 6.0-second warning and 6.5-second hard maximum; 16 over-duration samples excluded; all three splits passing audio validation.

Open next-stage questions: how to version the new training-derived preprocessing artifacts without changing earlier baselines; how to configure the training pipeline for the combined dataset identifier; and whether model sequence length, activation memory, and inference latency are acceptable on MCU-class hardware. These were not resolved by the audio validator.

### Historical V1 design questions (retained for context)

The following questions document the historical V1 planning stage; several have subsequently been resolved for the current baseline as described above.

Resolved V1 decisions include:

- Kokoro-82M is the V1 TTS engine.
- Six Kokoro voices are used.
- Train, validation, and test use fully disjoint voice sets.
- Each canonical text record produces one V1 speech realization.
- Voice assignment is deterministic and approximately balanced within each split.
- The first model baseline uses clean synthesized speech only.
- Background noise, reverberation, and microphone-response simulation are deferred beyond V1.
- Technical terms such as `Hz`, `kHz`, `AGC`, and `dB` use the pronunciation rules defined in Section 8.
- The early V1 expected utterance duration was approximately 6 seconds; the **current hard maximum is 6.5 seconds**.
- Speech manifests are generated before TTS synthesis and act as the reproducibility boundary between the canonical text dataset and generated audio.

The remaining V1 questions are:

1. What exact resampling implementation should be used to convert Kokoro output to 16 kHz?
2. Should V1 apply any loudness normalization, or should the clean Kokoro output level be preserved?
3. Should leading and trailing silence be preserved exactly as generated, trimmed, or normalized?
4. Should Kokoro synthesis use only its default speaking rate for V1, or should controlled speaking-rate variation be introduced before the clean baseline is frozen?
5. Should any explicit pitch modification be used in V1, or should pitch variation come only from the selected voices?
6. What automated acoustic checks should be required before the V1 speech dataset is frozen?
7. What duration thresholds should trigger warnings or rejection during speech-level validation?
8. What clipping, silence, or amplitude limits should be treated as invalid audio?
9. What exact speech-dataset summary metrics should be required before baseline training begins?

Questions deferred beyond V1 include:

- Which background-noise dataset should be used?
- What SNR values should be included?
- Which reverberation method or room impulse responses should be used?
- Should microphone-response simulation be added?
- How many additional acoustic realizations per text record are useful?
- Should validation/test acoustic conditions be harder or merely different from training?
- Which robustness-oriented acoustic metrics should be required for later dataset versions?

---

## 28. Decision Log

### 2026-09-07 — Create a separate speech-dataset design document

Speech generation, speaker selection, acoustic augmentation, and audio validation are sufficiently different from semantic text-dataset design to require a separate design document.

`dataset_design.md` remains the authoritative reference for the semantic text dataset.

This document becomes the authoritative reference for speech generation and acoustic dataset design.

### 2026-09-07 — Use the accepted V1 text dataset as the semantic source of truth

Speech generation must preserve the intent and parameter labels of the accepted V1 text dataset.

Audio metadata may be added, but speech generation must not alter semantic targets.

### 2026-09-07 — Start V1 speech generation with TTS

The initial speech dataset will use text-to-speech generation rather than requiring human recordings.

This provides a reproducible and scalable baseline for model, frontend, quantization, and embedded-deployment research.

Human recordings may be introduced later for realism and generalization testing.

### 2026-09-07 — Use 16 kHz mono PCM WAV as the initial canonical audio format

The initial speech pipeline targets:

```text
16 kHz
mono
16-bit PCM
WAV
```

This is appropriate for speech recognition and the planned embedded log-Mel frontend while limiting storage and compute requirements.

### 2026-09-07 — Preserve clean speech before augmentation

Every synthesized speech sample should have a clean reference version before noise, reverberation, or other acoustic augmentation is introduced.

The clean dataset will support baseline training, debugging, and controlled augmentation comparisons.

### 2026-09-07 — Introduce acoustic augmentation incrementally

The initial model should first be validated on clean generated speech.

Noise, reverberation, gain variation, and other acoustic augmentation should be introduced incrementally so their effects can be measured independently.

### 2026-09-07 — Control speech replication rather than exhaustively expanding acoustic combinations

Speech generation should not exhaustively create every combination of:

```text
voice
speaking rate
noise
SNR
reverb
microphone response
```

The speech pipeline should follow the same principle as the accepted text generator:

> Generate candidate variations, then use controlled sampling to create the final dataset.

This prevents acoustic augmentation from accidentally distorting intent, style, or speaker distributions.

### 2026-09-07 — Kokoro listening experiment

The listening experiment identified a changed that are needed to the vocabulary to match what people actually say.

- `Hz` and `kHz` abbreviations were not consistently pronounced as intended across voices, especially British voices.
- `Hz` will be normalized to `hertz`.
- `kHz` values will use natural spoken variants including `kilohertz` and `K hertz`; exact-thousand frequencies may also be expressed directly in `hertz`, such as `eight thousand hertz`.

- `AGC` will be rendered explicitly as `A G C`.
- `dB` will retain both `dB` and `decibels` variants because both are realistic spoken forms.

### 2026-09-08 — V1 acoustic scope

The initial speech-to-intent proof of concept will use clean synthesized speech only.

Background noise, reverberation, and microphone/frequency-response simulation are deferred to a later dataset version.

This keeps V1 focused on validating the speech frontend, transformer architecture, semantic prediction, and embedded deployment path before introducing additional acoustic variability.

### 2026-09-11 — Kokoro selected for V1 speech generation

Kokoro-82M is selected as the V1 TTS engine.

A 120-clip evaluation using six American and British English voices found the generated speech to be natural and free of significant audible artifacts. All six evaluated voices were accepted for V1.

The experiment produced durations from 1.45 to 5.58 seconds, with an average of 3.41 seconds, supporting the V1 duration target of approximately 1.5–6 seconds.

Technical-abbreviation pronunciation issues identified during the experiment are handled through the pronunciation-normalization rules defined separately in Section 8.

### 2026-09-11 — V1 speech realizations per text record

V1 will generate one synthesized speech realization for each canonical text record.

Voices will be selected only from the speaker set assigned to that split and distributed approximately evenly using a deterministic assignment.

Generating multiple voice realizations for every text record is deferred until after the clean-speech baseline has been evaluated.

### 2026-09-11 — Speech manifest Stage 1 validated

Implemented versioned speech-surface rendering and deterministic
split-specific voice assignment. Generated train, validation, and test
speech manifests from the frozen text dataset.

Manual validation confirmed:
- Hz/kHz speech rendering behaves as intended
- AGC is rendered as "A G C"
- dB and decibels remain valid distinct spoken forms
- canonical semantic fields remain unchanged
- voice assignments remain split-disjoint

The speech manifest is now the input to Stage 2 Kokoro synthesis.

### 2026-10-26 — Accept Text V2 / Speech V2 speech dataset

The accepted combined dataset is `data/speech/text_v2_speech_v2/`, sourced from `data/text/v2/`. Training speaker diversity is preserved with seven voices; `af_nicole` was replaced by `af_nova` after paired voice listening and duration analysis. Validation and test retain their held-out voice sets.

The speech duration standard is a 6.0-second warning threshold and a 6.5-second hard maximum. One training, three validation, and twelve test audio realizations above 6.5 seconds were removed from the manifests and WAV folders; canonical text records were retained. The final validation reported 6,199 / 2,527 / 2,518 accepted train/validation/test samples, **zero errors**, **zero missing files**, and **113 nonfatal warnings**. A near-clipping sample was auditioned and accepted. Preprocessing and model training are the next stages.
