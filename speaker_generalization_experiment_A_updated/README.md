# Experiment A: speaker-generalization diagnostic (dataset preparation)

This is a **standalone diagnostic**, not a change to the official training,
validation, or test splits. It deliberately does **not** use test texts, test
WAVs, or the reserved test voice. Instead, it draws **new exact utterances**
from the project's existing accepted Text V2 command grammar.

It selects 20 commands per intent (11 intents = 220 text examples), with each
command synthesized twice: one training voice and one newly downloaded voice. Both
arms preserve identical text, pronunciation rendering, intent, and all
parameter labels. It rejects texts and rendered TTS utterances already present
in *any* official split. Both arms use an `validation` manifest filename and
`split` value to work with the existing audio-generator CLI; this does **not**
mean the files are part of your official validation dataset.

## Install

Copy `create_diagnostic_dataset.py` into your repo's `scripts/` directory.
Run from the repository root in the existing Python environment. Use your
editable installation or set `PYTHONPATH=src` on PowerShell if necessary.

## 1. Prepare diagnostic JSONL manifests

```powershell
python scripts/create_diagnostic_dataset.py `
  --manifest-dir data/speech/v2/manifests `
  --output-dir data/diagnostics/speaker_generalization_v1
```

By default the new voices are `af_sarah`, `am_puck`, `bf_isabella`, and `bm_fable`. Pass `--unseen-voices <names...>` to change them. The script rejects any voice that occurs in an official train/validation/test manifest. Make sure the corresponding Kokoro voice assets are installed before synthesizing audio.

The program prints selected intent and voice counts. It refuses to overwrite
existing diagnostic manifests unless you deliberately pass `--overwrite`.

**Note:** This generator uses internal helper `_records_for_family` from your
current Text V2 generator. That helper exists in the version reviewed for this
experiment, but if your repository has since changed it, review compatibility
before running. It may take time to enumerate candidate phrase combinations.

## 2. Generate familiar-voice recordings

```powershell
python -m speech_to_intent.speech.audio_generator `
  --split validation `
  --manifest-dir data/diagnostics/speaker_generalization_v1/familiar
```

## 3. Generate unseen-voice recordings

```powershell
python -m speech_to_intent.speech.audio_generator `
  --split validation `
  --manifest-dir data/diagnostics/speaker_generalization_v1/unseen
```

Both commands create **new** WAV files under:

- `data/diagnostics/speaker_generalization_v1/audio/familiar/`
- `data/diagnostics/speaker_generalization_v1/audio/unseen/`

Existing official WAV files and manifests are not touched.

## 4. Validate and evaluate (next step)

Before running any trained model, verify all 440 audio paths exist, the audio
format is 16 kHz mono PCM16, and matching `probe_id` rows have identical
`tts_text`/semantic labels. Use the *same* frozen normalization and checkpoint
for both evaluation arms, with no gradients or parameter updates.

The existing training run selects `best.pt` based on validation **total loss**.
Use that checkpoint for the initial diagnostic and do not change checkpoint
selection in response to the probe's results.

To make paired analysis possible, evaluation should report, for each
`probe_id`, intent correctness and complete-command correctness in each arm.
Aggregate intent and complete-command accuracies per arm, and also counts:
both correct, only familiar correct, only unseen correct, neither correct.

**Not included yet:** The checkpoint evaluation entry point and the synthetic
WAV files. They depend on the repo's current model/checkpoint/evaluator
interfaces and the locally retained Kokoro assets, respectively.

## Interpretation boundaries

- The four new voices must be absent from the official training, validation, and test manifests. The official test set and voice remain reserved. The diagnostic is not a replacement for final evaluation.
- The diagnostic command structures are drawn from the existing V2 grammar.
  Their exact rendered utterances must be absent from official datasets.
- When commands differ only by a voice, acoustic synthesis characteristics
  (accent, prosody, rate) may change as well. Results measure transfer across
  those Kokoro voice realizations, not pure voice identity in isolation.
