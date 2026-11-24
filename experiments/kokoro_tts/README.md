# Kokoro TTS Evaluation Experiment

## Purpose

This is a small pre-dataset experiment for the Embedded Speech-to-Intent
Transformer project. It is not the final speech-dataset generator.

The experiment is intended to answer:

1. Does Kokoro pronounce the project's technical vocabulary correctly?
2. Which Kokoro voices are usable for this command domain?
3. Are the candidate voices sufficiently distinct?
4. What duration range do representative utterances produce?
5. Do short commands expose synthesis artifacts?
6. Is the 24 kHz to 16 kHz conversion suitable for the project pipeline?

## Default voices

```text
American:
af_heart
af_bella
am_fenrir
am_michael

British:
bf_emma
bm_george
```

These are evaluation candidates only. They are not yet assigned to
train, validation, or test.

## Installation on Ubuntu / WSL

```bash
sudo apt-get update
sudo apt-get install -y espeak-ng

python -m pip install "kokoro>=0.9.4" soundfile scipy
```

Use the project's normal Python virtual environment.

## First run

Start with:

```bash
python kokoro_tts_experiment.py --smoke
```

This generates:

```text
4 utterances x 2 voices = 8 clips
```

If that succeeds, run:

```bash
python kokoro_tts_experiment.py
```

The default full experiment produces:

```text
20 utterances x 6 voices = 120 clips
```

## Output

```text
data/experiments/kokoro_eval/
├── native_24k/
├── canonical_16k/
├── metadata.csv
└── listening_review.csv
```

`native_24k/` preserves Kokoro's native synthesis output.

`canonical_16k/` contains the same audio resampled to the current project
format:

```text
16 kHz
mono
16-bit PCM WAV
```

`metadata.csv` includes the source text, voice, Kokoro grapheme/phoneme output,
duration, synthesis time, peak level, RMS level, and file paths.

`listening_review.csv` is a worksheet for recording:

```text
pronunciation_ok
voice_quality_1_to_5
artifacts_or_notes
```

## Suggested review order

First compare all six voices on these utterances:

```text
u01  -6 dB
u06  120 Hz
u08  8 kHz
u10  AGC
u13  -18 dB
u17  Turn AGC off.
```

Then reject any clearly unsuitable voices before reviewing all remaining clips.

Pay particular attention to:

```text
dB
Hz
kHz
AGC
high-pass
low-pass
negative numbers
very short commands
```

Compare a few `native_24k` and `canonical_16k` files to confirm that resampling
does not create an audible problem.

## Duration review

The script prints minimum, average, and maximum duration.

Use `metadata.csv` to examine examples outside the current expected 2-5 second
range. The five-second value is the more important V1 maximum-design target;
a natural command being shorter than two seconds is not by itself a defect.

## Experiment outcome

After listening, we should be able to decide:

1. whether Kokoro is suitable as the V1 TTS engine,
2. which voices are acceptable,
3. how technical terms should be written for pronunciation,
4. whether the five-second maximum remains appropriate,
5. how to divide voices across train/validation/test.

Those decisions should then be added to `speech_dataset_design.md`.
