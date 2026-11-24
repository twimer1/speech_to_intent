# Dataset Design — Embedded Speech-to-Intent Transformer

## 1. Purpose

This document defines the dataset design for the Embedded Speech-to-Intent Transformer project.

The overall project plan is maintained in:

- `speech_to_intent_plan.md`

This document is the authoritative reference for:

- intent definitions,
- parameter definitions,
- allowed parameter values,
- target record format,
- language-template design,
- dataset-generation rules,
- training/validation/test separation,
- `UNKNOWN` handling,
- dataset balancing,
- dataset validation,
- linguistic analysis,
- future speech and multilingual extensions.

The V1 objective is to create and validate a text-level semantic dataset that can later be converted into speech for training a small transformer-based speech-to-intent model.

The text dataset is treated as a separate design stage so semantic labeling, language coverage, split design, and balancing problems can be resolved before introducing TTS voices, acoustic variation, or audio augmentation.

---

## 2. Dataset Objective

The dataset should teach the model to convert natural spoken requests into structured device commands.

Example:

```text
Input:
"Turn channel two down by six dB."

Target:
intent      = ADJUST_GAIN
channel     = 2
direction   = DECREASE
amount_db   = 6
```

The model should learn semantic equivalence rather than memorizing exact phrases.

For example, all of the following should represent the same underlying operation:

```text
"Turn channel two down by six dB."
"Reduce channel two by six decibels."
"Lower input two by six dB."
"Take six dB off channel two."
```

The intended behavior is:

```text
natural spoken request
        |
        v
small speech-to-intent model
        |
        v
structured semantic command
        |
        v
deterministic validation/configuration logic
        |
        v
device APIs/registers/DSP configuration
```

The ML model should not directly manipulate device hardware.

---

## 3. Initial Device Domain

The first dataset represents a configurable audio-processing device with:

- four input channels,
- programmable gain,
- configurable high-pass and low-pass filters,
- processing features,
- configurable thresholds,
- selectable power modes,
- status queries,
- reset operations.

This is a simulated device domain intended to provide realistic embedded configuration commands while keeping the first dataset bounded and understandable.

---

## 4. Intent Vocabulary

The V1 dataset contains the following intents.

| Intent | Purpose | Required Parameters | Optional Parameters | Example |
|---|---|---|---|---|
| `SET_GAIN` | Set an absolute channel gain | `channel`, `gain_db` | — | “Set channel 2 gain to -6 dB.” |
| `ADJUST_GAIN` | Increase or decrease gain relative to the current value | `channel`, `direction`, `amount_db` | — | “Turn channel 1 down by 3 dB.” |
| `SET_FILTER` | Configure a filter | `channel`, `filter_type`, `cutoff_hz` | — | “Set a 120 Hz high-pass filter on channel 3.” |
| `DISABLE_FILTER` | Disable filtering on a channel | `channel` | `filter_type` | “Turn off the low-pass filter on channel 2.” |
| `ENABLE_FEATURE` | Enable a processing feature | `feature` | `channel` | “Enable noise reduction.” |
| `DISABLE_FEATURE` | Disable a processing feature | `feature` | `channel` | “Turn AGC off.” |
| `SET_THRESHOLD` | Set a processing threshold | `feature`, `threshold_db` | `channel` | “Set the compressor threshold to -18 dB.” |
| `SET_POWER_MODE` | Select the device operating mode | `power_mode` | — | “Switch to low-power mode.” |
| `QUERY_STATUS` | Request the current configuration or state | `query_target` | `channel` | “What is the gain on channel 2?” |
| `RESET_CONFIGURATION` | Restore some configuration to defaults | `reset_scope` | `channel` | “Reset the audio settings.” |
| `UNKNOWN` | Unsupported, unrelated, or sufficiently ambiguous speech | — | — | “What is the weather tomorrow?” |

---

## 5. Parameter Definitions

### 5.1 `channel`

Identifies the input channel.

Allowed values:

```text
1
2
3
4
```

---

### 5.2 `gain_db`

Absolute gain setting.

Allowed values:

```text
-12
-9
-6
-3
0
3
6
9
12
```

Units:

```text
dB
```

---

### 5.3 `direction`

Direction of a relative gain adjustment.

Allowed values:

```text
INCREASE
DECREASE
```

---

### 5.4 `amount_db`

Magnitude of a relative gain change.

Allowed values:

```text
3
6
9
12
```

Units:

```text
dB
```

---

### 5.5 `filter_type`

Filter being configured or disabled.

Allowed values:

```text
HIGH_PASS
LOW_PASS
```

---

### 5.6 `cutoff_hz`

Filter cutoff frequency.

Allowed values:

```text
80
120
200
400
1000
4000
8000
```

Units:

```text
Hz
```

---

### 5.7 `feature`

Audio-processing feature.

Allowed values:

```text
NOISE_REDUCTION
AGC
COMPRESSOR
```

Future versions may add additional features.

---

### 5.8 `threshold_db`

Processing threshold.

Allowed values:

```text
-30
-24
-18
-12
-6
```

Units:

```text
dB
```

For V1, `SET_THRESHOLD` applies only to:

```text
COMPRESSOR
```

This restriction may be revisited in later versions.

---

### 5.9 `power_mode`

Device operating mode.

Allowed values:

```text
LOW
NORMAL
PERFORMANCE
```

---

### 5.10 `query_target`

Configuration item requested by a status query.

Allowed values:

```text
GAIN
FILTER
FEATURE
POWER_MODE
ALL
```

---

### 5.11 `reset_scope`

Scope of a reset command.

Allowed values:

```text
CHANNEL
AUDIO
ALL
```

---

## 6. Intent-to-Parameter Mapping

The valid parameter relationships for V1 are:

| Intent | Active Parameters |
|---|---|
| `SET_GAIN` | `channel`, `gain_db` |
| `ADJUST_GAIN` | `channel`, `direction`, `amount_db` |
| `SET_FILTER` | `channel`, `filter_type`, `cutoff_hz` |
| `DISABLE_FILTER` | `channel`, optional `filter_type` |
| `ENABLE_FEATURE` | `feature`, optional `channel` |
| `DISABLE_FEATURE` | `feature`, optional `channel` |
| `SET_THRESHOLD` | `feature=COMPRESSOR`, `threshold_db`, optional `channel` |
| `SET_POWER_MODE` | `power_mode` |
| `QUERY_STATUS` | `query_target`, optional `channel` |
| `RESET_CONFIGURATION` | `reset_scope`, optional `channel` |
| `UNKNOWN` | none |

Any parameter not applicable to an intent should be represented as `null`.

---

## 7. Dataset Record Format

All records use a common schema.

Example:

```json
{
  "text": "Turn channel two down by six dB.",
  "intent": "ADJUST_GAIN",
  "channel": 2,
  "gain_db": null,
  "direction": "DECREASE",
  "amount_db": 6,
  "filter_type": null,
  "cutoff_hz": null,
  "feature": null,
  "threshold_db": null,
  "power_mode": null,
  "query_target": null,
  "reset_scope": null,
  "template_family": "adjust_gain_direct_01"
}
```

Required record fields:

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

Additional metadata fields may be added later for:

- dataset split,
- linguistic style,
- speaker identity,
- TTS voice,
- language,
- noise condition,
- room condition,
- audio file path,
- augmentation parameters.

---

## 8. Target Representation

The initial model should use separate supervised outputs rather than text generation.

Conceptually:

```text
Transformer embedding
       |
       +--> intent head
       +--> channel head
       +--> gain head
       +--> direction head
       +--> amount head
       +--> filter-type head
       +--> cutoff head
       +--> feature head
       +--> threshold head
       +--> power-mode head
       +--> query-target head
       +--> reset-scope head
```

Only the heads applicable to the target intent should contribute to the parameter loss for a sample.

The exact implementation of masked losses will be defined in the model-design document.

---

## 9. Language Template Design

Each intent is represented by multiple language-template families.

The generator must represent different ways a person could naturally express the same semantic operation. Diversity should not come only from substituting parameter values into one sentence structure.

The five V1 linguistic styles are:

```text
direct
polite
request
declarative
informal
```

Example families for `ADJUST_GAIN`:

### Direct

```text
"Reduce channel {channel} by {amount_db} dB."
"Raise input {channel} by {amount_db} decibels."
```

### Polite

```text
"Please lower channel {channel} by {amount_db} dB."
"Please move input {channel} up by {amount_db} decibels."
```

### Request

```text
"Can you lower channel {channel} by {amount_db} dB?"
"Could you raise input {channel} by {amount_db} decibels?"
"Would you move channel {channel} down by {amount_db} dB?"
```

### Declarative

```text
"Channel {channel} gain should move down by {amount_db} dB."
"Input {channel} should move up by {amount_db} dB."
```

### Informal

```text
"Take {amount_db} dB off channel {channel}."
"Add {amount_db} dB to input {channel}."
```

Each family receives a stable identifier:

```text
<intent>_<style>_<split-index>
```

Examples:

```text
adjust_gain_direct_01
adjust_gain_request_02
adjust_gain_informal_03
```

By convention:

```text
_01 = train
_02 = validation
_03 = test
```

The identifier is used to control dataset splitting and analysis.

---

## 10. Template-Family Split Strategy

Generated samples are not randomly split at the utterance level.

A random split could create an unrealistically easy test set.

Example of a poor split:

```text
Training:
"Set channel 2 gain to -6 dB."

Test:
"Set channel 3 gain to -3 dB."
```

Although the parameter values differ, the linguistic construction is effectively identical.

Instead, template families are assigned to splits:

```text
TRAIN:
adjust_gain_direct_01
adjust_gain_polite_01
adjust_gain_request_01
adjust_gain_declarative_01
adjust_gain_informal_01

VALIDATION:
adjust_gain_direct_02
adjust_gain_polite_02
adjust_gain_request_02
adjust_gain_declarative_02
adjust_gain_informal_02

TEST:
adjust_gain_direct_03
adjust_gain_polite_03
adjust_gain_request_03
adjust_gain_declarative_03
adjust_gain_informal_03
```

Every major linguistic style appears in train, validation, and test, but the exact template families remain split-exclusive.

### 10.1 Rendered-text exclusivity

Template-family exclusivity alone is not sufficient.

Two different template families may still render the same final utterance.

Therefore:

> Exact rendered utterance text must not appear in more than one split.

Dataset generation applies split priority in the following order:

```text
train
  |
  v
validation excludes training text
  |
  v
test excludes training and validation text
```

Filtering occurs before final sampling so later splits can select alternative candidate utterances when available.

### 10.2 Lexical balance across splits

High-frequency lexical choices should not identify a dataset split.

For example, request forms such as:

```text
can you
could you
would you
```

must be mixed across train, validation, and test rather than assigning one modal to each split.

The same principle applies to common command verbs and sentence openings such as:

```text
set
change
configure
channel
input
put
give
make
turn
show
```

The goal is for validation and test to contain unseen sentence constructions without developing a distinct dialect or artificial vocabulary signature.

---

## 11. Dataset Split Targets

For the accepted V1 text dataset, the target split is approximately:

```text
Training:    50%
Validation:  25%
Test:        25%
```

For most intents:

```text
validation ≈ 0.5 × training
test       ≈ 0.5 × training
```

The exact total percentage is secondary to maintaining:

- split-exclusive template families,
- split-exclusive rendered utterances,
- comparable intent distributions,
- comparable linguistic-style distributions,
- adequate semantic coverage.

The accepted V1 text dataset contains approximately:

```text
train       4984 samples
validation  2519 samples
test        2496 samples
```

When speech is introduced, speaker separation should also be considered.

Ideally:

```text
Training speakers
Validation speakers
Test speakers
```

should contain at least partially distinct speakers.

---

## 12. `UNKNOWN` Intent Design

`UNKNOWN` is required because a deployed device should not map every spoken phrase into a valid configuration command.

The `UNKNOWN` dataset should include several categories.

### 12.1 Unrelated speech

Examples:

```text
"What is the weather tomorrow?"
"Play some music."
"What time is it?"
"Tell me a joke."
```

### 12.2 Unsupported device requests

Examples:

```text
"Connect to Wi-Fi."
"Update the firmware."
"Change the display brightness."
"Open the calendar."
```

These may be valid commands for some product, but they are outside the V1 audio-device schema.

### 12.3 Ambiguous commands

Examples:

```text
"Turn it down."
"Change the filter."
"Make that better."
```

These should be used carefully.

Some ambiguous commands may eventually be handled by conversational context, but V1 does not include conversational state.

### 12.4 Invalid parameter requests

Examples:

```text
"Set channel seven gain to six dB."
"Set the high-pass filter to fifty kilohertz."
```

A future schema may distinguish unsupported parameter values from unrelated speech.

For V1, clearly unsupported commands may map to `UNKNOWN`.

### 12.5 `UNKNOWN` balance and diversity

`UNKNOWN` should not be represented by only a small number of fixed utterances.

Because `UNKNOWN` does not naturally expand over device parameters, linguistic diversity must be created explicitly through additional examples and template families.

The training split should contain more `UNKNOWN` examples than validation or test.

The accepted V1 text dataset contains approximately:

```text
Training:    200
Validation:   97
Test:         74
```

Exact counts may change in later revisions, but `UNKNOWN` should remain large enough to teach rejection behavior without dominating training.

---

## 13. Dataset Balance

The generator should avoid extreme imbalance across intents, parameter values, and linguistic styles.

Balance should be monitored for:

- intent,
- linguistic style,
- channel,
- gain values,
- adjustment direction,
- adjustment amount,
- filter type,
- cutoff frequency,
- feature,
- threshold,
- power mode.

The model should not learn unintended shortcuts from skewed parameter or language frequencies.

### 13.1 Controlled candidate sampling

The final dataset does not contain every possible Cartesian-product realization of every semantic parameter combination and surface form.

Generation occurs in two stages:

```text
valid semantic combinations
        |
        v
candidate surface realizations
        |
        v
controlled sampling by:
    intent
    split
    linguistic style
        |
        v
final dataset
```

This prevents intents with many parameter combinations, such as `SET_FILTER`, from overwhelming simpler intents such as `SET_POWER_MODE`.

It also prevents templates containing optional parameters such as `channel` from receiving disproportionately high representation merely because they expand into more candidate combinations.

Dataset size is therefore an explicit design choice rather than an accidental consequence of Cartesian expansion.

### 13.2 Intent count targets

The accepted V1 text dataset has the following approximate distribution:

| Intent | Train | Validation | Test |
|---|---:|---:|---:|
| `SET_GAIN` | 900 | 450 | 450 |
| `ADJUST_GAIN` | 900 | 450 | 450 |
| `SET_FILTER` | 900 | 450 | 450 |
| `DISABLE_FILTER` | 256 | 152 | 152 |
| `ENABLE_FEATURE` | 316 | 160 | 160 |
| `DISABLE_FEATURE` | 316 | 160 | 160 |
| `SET_THRESHOLD` | 500 | 250 | 250 |
| `SET_POWER_MODE` | 132 | 70 | 70 |
| `QUERY_STATUS` | 400 | 200 | 200 |
| `RESET_CONFIGURATION` | 164 | 80 | 80 |
| `UNKNOWN` | 200 | 97 | 74 |

Exact equality across intents is not required.

The objective is to prevent extreme dominance by intents whose schemas naturally produce more combinations.

### 13.3 Style count targets

Each split should contain a comparable mixture of:

```text
direct
polite
request
declarative
informal
```

Exact equality is not required, but large systematic differences should be reviewed.

---

## 14. Text Surface Forms and Normalization

The text dataset should preserve natural written forms rather than normalizing everything into one canonical phrase.

Examples that should all be allowed:

```text
"minus six dB"
"-6 dB"
"negative six decibels"
"six decibels lower"
```

Similarly:

```text
"channel two"
"channel 2"
"input two"
```

Surface forms must be compatible with the grammatical context of the template.

For example, a renderer should not substitute:

```text
"the second"
```

into:

```text
"channel {channel}"
```

because this would produce the unnatural phrase:

```text
"channel the second"
```

If ordinal language is desired, it should appear in a template designed for that form, such as:

```text
"the second channel"
```

The later speech dataset may make some written variations acoustically identical, but they remain useful during dataset construction and inspection.

---

## 15. Numeric Parameter Strategy

V1 treats numeric parameters as discrete classes.

This applies to:

- gain,
- relative gain amount,
- cutoff frequency,
- threshold.

Reasons:

- easier training,
- straightforward accuracy measurement,
- simpler embedded outputs,
- easier quantization,
- easier invalid-value detection,
- simpler comparison of deployment frameworks.

Continuous regression may be investigated after the baseline system is stable.

---

## 16. Text Dataset Generation Goals

The V1 text dataset should contain several thousand utterances with:

- all operational intents plus `UNKNOWN`,
- multiple split-exclusive template families per intent,
- all five linguistic styles represented,
- multiple semantic parameter combinations,
- multiple compatible surface forms,
- controlled intent distributions,
- controlled style distributions,
- sufficient `UNKNOWN` diversity.

The exact sample count should be driven by semantic and linguistic coverage rather than maximizing generated combinations.

A large number of samples produced from a small number of templates does not provide equivalent semantic diversity.

---

## 17. Dataset Review and Linguistic Analysis

Text dataset validation combines automated analysis with manual review.

Manual review should look for:

- unnatural phrasing,
- duplicate templates,
- mislabeled intents,
- ambiguous commands,
- invalid parameter combinations,
- overly repetitive wording,
- template leakage across dataset splits,
- accidental keywords that make classification trivial,
- underspecified text carrying overly specific labels.

Automated analysis currently reports:

- split sample counts,
- intent distributions,
- linguistic-style distributions,
- vocabulary size,
- token counts,
- average/minimum/maximum utterance length,
- most common vocabulary,
- first-word distributions,
- two-word opening distributions,
- three-word opening distributions,
- vocabulary Jaccard similarity,
- token-frequency cosine similarity,
- total-variation distance for first-word distributions,
- total-variation distance for two-word openings,
- total-variation distance for linguistic styles,
- split-specific vocabulary cues,
- vocabulary unique to individual splits.

### 17.1 Interpretation of vocabulary differences

Vocabulary distributions do not need to be identical across splits.

Some unseen vocabulary and unseen sentence constructions are desirable in validation and test.

The goal of linguistic analysis is to identify strong artificial shortcuts, not to force all splits to use identical language.

For example, a word appearing only in validation because it belongs to an unrelated `UNKNOWN` utterance may be acceptable.

A high-frequency operational word appearing almost exclusively in one split should be reviewed more carefully.

### 17.2 Accepted V1 linguistic results

The accepted V1 text dataset has approximately:

```text
First-word TVD:
train vs validation   0.238
train vs test         0.183
validation vs test    0.179

Two-word-opening TVD:
train vs validation   0.450
train vs test         0.392
validation vs test    0.436

Style TVD:
train vs validation   0.030
train vs test         0.030
validation vs test    0.003
```

These values are considered sufficiently balanced for progression to speech generation.

---

## 18. Speech Dataset Extension

After acceptance of the text semantic dataset, the next stage is conversion to speech.

Possible sources:

- text-to-speech voices,
- public speech resources where suitable,
- later human recordings.

Speech diversity should eventually include:

- speaker variation,
- speaking speed,
- loudness variation,
- background noise,
- reverberation,
- room characteristics,
- microphone characteristics.

Audio augmentation must not alter the semantic target.

The speech dataset should preserve the train/validation/test semantic split strategy defined for text.

---

## 19. Audio Metadata

When audio generation begins, records may be extended with fields such as:

```json
{
  "audio_path": "data/generated/sample_000123.wav",
  "speaker_id": "tts_voice_04",
  "language": "en",
  "sample_rate_hz": 16000,
  "noise_type": "office",
  "snr_db": 15,
  "reverb": true
}
```

These fields are metadata and are not model targets.

---

## 20. Multilingual Extension

Multilingual operation is intentionally deferred from V1, but the dataset format should allow it.

A future record may include:

```json
{
  "language": "es",
  "text": "Baja el canal dos seis decibelios.",
  "intent": "ADJUST_GAIN",
  "channel": 2,
  "direction": "DECREASE",
  "amount_db": 6
}
```

The desired long-term behavior is for equivalent commands in different languages to map to the same structured representation.

Conceptually:

```text
English speech -----\
Spanish speech ------+--> shared semantic output --> ADJUST_GAIN
German speech -------/
```

No translation stage is required by the target schema.

---

## 21. Dataset Validation Checks

The generator and tests should enforce:

```text
Every intent is known.
Every parameter value is valid.
Required parameters are populated.
Unused parameters are null.
Template-family identifiers exist.
No record has contradictory parameters.
All dataset splits are valid.
No template family appears in multiple splits.
No exact rendered utterance appears in multiple splits.
No unresolved template placeholders remain.
No duplicate complete records exist within a split.
No identical text maps to conflicting semantic labels.
Every intent appears in every split.
Every required linguistic style is represented.
```

Additional speech-level checks will be added when audio generation begins.

---

## 22. Dataset Files

Recommended layout:

```text
data/
|
+-- text/
|   +-- train.jsonl
|   +-- validation.jsonl
|   +-- test.jsonl
|
+-- audio/
|   +-- train/
|   +-- validation/
|   +-- test/
|
+-- manifests/
|   +-- train.jsonl
|   +-- validation.jsonl
|   +-- test.jsonl
|
+-- reports/
    +-- dataset_summary.md
    +-- linguistic_analysis.md
```

JSON Lines (`.jsonl`) is recommended because:

- each sample is independently readable,
- files can be streamed,
- records are easy to inspect,
- Python support is simple,
- metadata can be extended without changing a table schema.

---

## 23. V1 Text Dataset Implementation Status

The following work is complete for the V1 text dataset:

1. Define intent and parameter enums/constants.
2. Define the common dataset record schema.
3. Implement record validation.
4. Define language-template families for every intent.
5. Define direct, polite, request, declarative, and informal styles.
6. Assign split-exclusive template families.
7. Generate candidate utterances from valid semantic combinations.
8. Generate compatible surface-form variants.
9. Introduce controlled sampling by intent, split, and style.
10. Enforce rendered-text exclusivity across splits.
11. Generate `train.jsonl`, `validation.jsonl`, and `test.jsonl`.
12. Generate `dataset_summary.md`.
13. Generate `linguistic_analysis.md`.
14. Manually review generated utterances.
15. Iterate on template vocabulary and split balance.
16. Expand and rebalance `UNKNOWN`.
17. Correct underspecified semantic utterances.
18. Accept and freeze the V1 text dataset design.

Next implementation stage:

1. Design the TTS/speech generation pipeline.
2. Define speech metadata and manifests.
3. Select speaker/voice strategy.
4. Generate speech data.
5. Analyze speaker and acoustic balance.
6. Begin frontend and model development using the speech dataset.

---

## 24. Open Questions

The following questions remain open for future work.

1. Should `DISABLE_FILTER` without a `filter_type` mean disable all filtering on a channel?
2. Should feature commands without a `channel` apply globally or to all channels?
3. Should invalid parameter requests map to `UNKNOWN`, or should a later schema represent invalid parameters separately?
4. How much informal or conversational phrasing should be introduced beyond the current V1 coverage?
5. Should channel references such as “left,” “right,” “first microphone,” or named channels be introduced in V1 speech generation or deferred?
6. Should queries such as “Is noise reduction enabled?” use `QUERY_STATUS` with `query_target=FEATURE`, or require more detailed query parameters?
7. How should speaker separation be enforced across train, validation, and test during TTS generation?
8. How much acoustic augmentation should be included before the first model baseline?

Template-family sufficiency is no longer treated as a fixed count requirement.

It is determined through:

- automated linguistic analysis,
- manual review,
- split-balance analysis,
- and later model performance.

---

## 25. Decision Log

### 2026-09-05 — Use a simulated configurable audio-processing device

The first dataset will model a four-channel audio front end with gain, filters, processing features, thresholds, power modes, status queries, and reset behavior.

This provides realistic embedded configuration commands without requiring a specific hardware product.

### 2026-09-05 — Separate `SET_GAIN` and `ADJUST_GAIN`

Absolute gain setting and relative gain adjustment are represented as separate intents because they have different semantics and parameter requirements.

### 2026-09-05 — Separate enable and disable intents

`ENABLE_FEATURE` and `DISABLE_FEATURE` are separate intents rather than representing state as a Boolean parameter.

This provides clearer intent supervision in the initial model.

### 2026-09-05 — Use discrete numeric classes in V1

Gain, gain adjustment, cutoff frequency, and threshold use discrete classes rather than continuous regression.

This simplifies training, evaluation, quantization, deployment, and error analysis.

### 2026-09-05 — Include `UNKNOWN`

The model must be able to reject unsupported, unrelated, and sufficiently ambiguous speech rather than forcing every utterance into a valid device command.

### 2026-09-05 — Use a common record schema

All records contain the same parameter fields.

Parameters that are not applicable to a sample are represented as `null`.

### 2026-09-05 — Track template families

Every generated utterance includes a `template_family` identifier.

Train, validation, and test separation occurs primarily by template family to reduce linguistic leakage and better measure semantic generalization.

### 2026-09-05 — Build the text dataset before speech generation

The semantic dataset will be generated and manually reviewed before introducing TTS, audio augmentation, or recordings.

This allows labeling and language-design problems to be corrected before the speech pipeline adds additional complexity.

### 2026-09-06 — Balance linguistic styles across dataset splits

Initial dataset generation revealed that train, validation, and test splits were too strongly correlated with superficial phrasing patterns such as sentence-opening words and language style.

Going forward:

- template families remain exclusive to one split,
- each split contains direct, polite, request, declarative, and informal phrasing,
- sentence constructions differ across splits,
- dataset analysis checks first-word and phrase-style distributions across train, validation, and test.

### 2026-09-07 — Use controlled sampling instead of exhaustive Cartesian expansion

Initial generation produced large differences in intent and style counts because some intents and templates expand over many more parameter and surface-form combinations than others.

The generator therefore creates candidate pools and samples controlled numbers of examples by:

- intent,
- dataset split,
- linguistic style.

Dataset size is an explicit design choice rather than the direct result of Cartesian expansion.

### 2026-09-07 — Prevent rendered-text leakage across dataset splits

Split-exclusive template-family identifiers do not guarantee that two different families cannot render the same final utterance.

Dataset generation therefore enforces exact rendered-text exclusivity in the order:

```text
training
validation
test
```

Later splits exclude utterances already used by earlier splits.

### 2026-09-07 — Mix common lexical openings across splits

Analysis showed that request words such as:

```text
can
could
would
```

could become strong dataset-split identifiers when each was associated primarily with one split.

High-frequency lexical choices and sentence-opening patterns are therefore distributed across train, validation, and test while preserving split-exclusive sentence constructions.

### 2026-09-07 — Expand `UNKNOWN` explicitly

`UNKNOWN` does not naturally receive parameter-based expansion, so a small number of templates results in insufficient rejection-class diversity.

The `UNKNOWN` class therefore contains explicit examples covering:

- unrelated speech,
- unsupported device requests,
- ambiguous commands,
- invalid requests.

Training contains more `UNKNOWN` examples than validation or test.

### 2026-09-07 — Require semantic values to be expressed by the utterance

A generated utterance must contain sufficient information to support its semantic target.

For example, an `ADJUST_GAIN` sample labeled with:

```text
amount_db = 6
```

must express the six-dB adjustment rather than merely saying:

```text
"needs more gain"
```

This prevents identical or underspecified text from mapping to conflicting semantic labels.

### 2026-09-07 — Keep surface forms grammatically compatible with templates

Surface-form generation must consider the grammatical context of the template.

A renderer should not produce constructions such as:

```text
"channel the second"
```

If ordinal language is desired, the sentence template should explicitly support a form such as:

```text
"the second channel"
```

### 2026-09-07 — Accept non-identical vocabulary distributions across splits

Validation and test are expected to contain some vocabulary and constructions not seen in training.

The goal of linguistic analysis is not to make vocabulary distributions identical.

The goal is to identify strong artificial split cues that could allow the model to exploit dataset construction rather than semantic meaning.

### 2026-09-07 — Use linguistic analysis as an acceptance criterion

Dataset review includes:

- intent counts,
- style counts,
- first-word distributions,
- two-word and three-word openings,
- vocabulary overlap,
- token-frequency similarity,
- total-variation distance,
- split-specific vocabulary cues.

Template-family sufficiency is determined through analysis and manual review rather than by requiring a fixed number of templates per intent.

### 2026-09-07 — Freeze the V1 text semantic dataset design

After iterative template balancing, controlled sampling, cross-split leakage checks, `UNKNOWN` expansion, semantic-label validation, and linguistic analysis, the V1 text dataset is considered sufficiently balanced for progression to speech generation.

Further template tuning should be driven by:

- model results,
- newly identified dataset defects,
- or new product requirements,

rather than attempting to force exact statistical equality between splits.
