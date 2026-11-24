# speech_to_intent — command reference

This project trains and analyzes a small speech-to-intent transformer using generated speech. This README documents the commands and arguments established in the current project workflow. Run commands from the **repository root** (`C:\GitHub\speech_to_intent`) with the project's `.venv` activated. Commands using `python -m` require the `speech_to_intent` package to be installed in that environment.

> **Scope:** The preprocessing commands and options below have been checked against the supplied `analyze_features.py`, `export_normalization.py`, and `validate_normalization.py`. The speech validator and reference-generation entry points have not been audited here; use `--help` for their exact current options. Before running any command that writes data, check `src/speech_to_intent/config/data_versions.py` and the output path.

## 1. Select dataset versions

Edit `src/speech_to_intent/config/data_versions.py`. These are configuration values, not command-line arguments:

```python
TEXT_VERSION = "v1"           # Canonical semantic/text records.
SPEECH_VERSION = "v2"         # Speech manifests and WAV files to generate/use.
PREPROCESSING_VERSION = "v1"  # Normalization/reference data to use.
```

During **speech V2 generation**, text stays at V1 and preprocessing may remain V1. **Do not train on V2 until its new train-only normalization has been generated**, then set `PREPROCESSING_VERSION = "v2"`. Change these constants deliberately; they affect multiple commands.

Data layout:

```text
data/text/v1/{train,validation,test}.jsonl
data/speech/v1/manifests/{train,validation,test}.jsonl
data/speech/v1/{train,validation,test}/*.wav
data/speech/v2/manifests/{train,validation,test}.jsonl
data/speech/v2/{train,validation,test}/*.wav
data/preprocessing/v1/normalization.json
data/preprocessing/v1/reference/{train,validation,test}/
data/preprocessing/v2/normalization.json       # Created after V2 calibration
models/runs/<run_id>/
```

Speech and preprocessing versions are independent of the text version. **Do not regenerate V1 manifests or overwrite V1 audio** when preparing V2.

## 2. Generate speech manifests (no audio synthesis)

```bash
python -m speech_to_intent.speech.manifest_generator
```

Reads version-selected text JSONL files, deterministically assigns voices, and writes speech manifests. This command writes JSONL files; it does **not** synthesize WAVs. Check the printed `voice_counts`, output paths, and split-specific voice-assignment versions before proceeding.

| Argument | Description |
|---|---|
| `--input-dir PATH` | Base text directory; default `data/text`. The configured text version is appended. |
| `--output-dir PATH` | Base speech directory; default `data/speech`. The configured speech version and `manifests/` are appended. |
| `--splits SPLIT [SPLIT ...]` | Generate selected splits: `train`, `validation`, and/or `test`; default is all three. |
| `--help` | Show the module's current command-line help. |

Example, training manifest only:

```bash
python -m speech_to_intent.speech.manifest_generator --splits train
```

The train voice-assignment policy is V2 (seven voices); validation and test voice assignment remain at V1 for a controlled comparison. Inspect `src/speech_to_intent/speech/voices.py` for the actual current voice sets and assignment versions.

## 3. Generate WAV files with Kokoro

```bash
python -m speech_to_intent.speech.audio_generator --split train --limit 10
```

Small generation smoke test. The generator reads the selected speech manifest and writes to each record's `audio_path` (for V2, `data/speech/v2/<split>/...`). It skips WAVs that already exist unless `--overwrite` is supplied.

| Argument | Description |
|---|---|
| `--split {train,validation,test}` | Dataset split to synthesize; default `train`. |
| `--manifest-dir PATH` | Directory containing the speech manifests; default is the version-selected `data/speech/<SPEECH_VERSION>/manifests` in the updated project. |
| `--kokoro-dir PATH` | Folder containing the locally stored Kokoro model and voice assets; default comes from `audio_generator.py`. |
| `--limit N` | Process only the first `N` manifest records; `N` must be positive. Omit for the whole split. |
| `--overwrite` | Regenerate existing WAVs. **Avoid this for a normal continuation or controlled baseline.** |
| `--device DEVICE` | Device for Kokoro synthesis; default `cpu` (subject to supported runtime/device). |
| `--help` | Show current command-line help. |

Full train generation (skips the 10 smoke-test clips already produced):

```bash
python -m speech_to_intent.speech.audio_generator --split train
```

Generate validation/test audio **only if needed**:

```bash
python -m speech_to_intent.speech.audio_generator --split validation
python -m speech_to_intent.speech.audio_generator --split test
```

For the V1-versus-V2 speaker-diversity experiment, prefer reusing existing V1 validation/test WAVs **after comparing the two versions' manifests record-by-record** (`manifest_id`, `tts_text`, `voice`, and relevant generation settings). Do not assume matching voice totals prove identical audio assignments.

## 4. Verify dataset layout and integrity

```bash
python scripts/verify_data_layout.py
```

Checks the configured/script-selected dataset layout, JSONL/WAV counts, text-to-speech record correspondence, manifest audio paths, and normalization/reference structure. **Check the script's `version` or version imports before running**: its initial implementation used a hard-coded `version = "v1"`, so it may still need separate text/speech/preprocessing version selection to verify V2 correctly. A fully generated V2 speech set and V2 normalization are prerequisites for a complete V2 check.

```bash
python -m pytest
python -m pytest tests/test_run_tracking.py -v
python -m pytest tests/test_training_cli.py -v
```

Run all tests, or the named test module with verbose results. Pytest's `-v` prints individual test names. Passing tests verify the code paths they exercise; they do not by themselves establish that every V2 WAV has been generated or validated.

## 5. Validate speech and create normalization

**Order of operations:** Finish and validate the V2 **training WAVs** before computing V2 normalization. Normalization uses training audio only; the validation and test WAVs do **not** need to be completed for calibration. Finish the validation WAVs before evaluating the trained model. Keep `TEXT_VERSION="v1"` and `SPEECH_VERSION="v2"` during this workflow.

### 5.1 Validate the generated V2 speech

```bash
python -m speech_to_intent.speech.speech_validator --help
```

Use the validator's current help to select the V2 training, validation, and (when needed) test manifests. Its exact arguments were not included in the supplied source files, so this README does not invent a `--split` or `--manifest-dir` invocation for it. Confirm missing-file errors and clip-duration errors are resolved before continuing. For the controlled V1/V2 experiment, verify validation/test manifest entries match V1 before copying the corresponding WAVs.

### 5.2 Analyze the V2 **training** features

```bash
python -m speech_to_intent.audio.analyze_features \
  --manifest data/speech/v2/manifests/train.jsonl \
  --output data/reports/v2/log_mel_statistics.json \
  --plot-dir data/reports/v2/log_mel_plots
```

Read **only V2 training audio** and compute per-Mel-bin log-Mel means, standard deviations, inverse standard deviations, min/max, and histograms. Write statistics and PNG plots under version-specific report directories; the module's current built-in report defaults are unversioned and could overwrite the V1 reports.

| Argument | Description |
|---|---|
| `--manifest PATH` | Speech manifest to analyze; default `data/speech/<SPEECH_VERSION>/manifests/train.jsonl`. Use the **training** manifest for normalization. |
| `--output PATH` | Output statistics JSON; built-in default `data/reports/log_mel_statistics.json` (unversioned). |
| `--plot-dir PATH` | Output directory for plots; built-in default `data/reports/log_mel_plots` (unversioned). |
| `--no-plots` | Skip writing plots; statistics JSON is still written. |
| `--limit N` | Process only the first positive `N` records; **do not use for final V2 calibration**. |
| `--help` | Show current options. |

For a short functional smoke test, add `--limit 10` **and** specify a separate temporary `--output`; do not use a partial statistics file for the full-dataset normalization artifact.

### 5.3 Export the V2 normalization artifact

Before using the default output, set `PREPROCESSING_VERSION = "v2"` in `src/speech_to_intent/config/data_versions.py`. Alternatively, the explicit `--output` below is independent of that setting:

```bash
python -m speech_to_intent.audio.export_normalization \
  --input data/reports/v2/log_mel_statistics.json \
  --output data/preprocessing/v2/normalization.json
```

Convert training feature statistics into the frozen per-Mel-bin normalization artifact. This command does **not** recompute statistics: its input must be the output of the preceding full training-feature analysis.

| Argument | Description |
|---|---|
| `--input PATH` | Input statistics JSON; default `data/reports/log_mel_statistics.json` (unversioned). |
| `--output PATH` | Destination normalization JSON; default `data/preprocessing/<PREPROCESSING_VERSION>/normalization.json`. |
| `--help` | Show current options. |

**Do not overwrite** `data/preprocessing/v1/normalization.json`. The JSON artifact's internal `version` (currently `1.0`) is its **format version**, not the `v2` data-directory version.

### 5.4 Validate the V2 normalization using training audio

```bash
python -m speech_to_intent.audio.validate_normalization \
  --manifest data/speech/v2/manifests/train.jsonl \
  --normalization data/preprocessing/v2/normalization.json
```

Recompute normalized log-Mel features over V2 training audio and verify per-bin mean is near zero and standard deviation near one (current absolute tolerances: `1e-4`). The command exits with a nonzero code if normalization validation fails.

| Argument | Description |
|---|---|
| `--manifest PATH` | Manifest to evaluate; default `data/speech/<SPEECH_VERSION>/manifests/train.jsonl`. Use the **training** manifest to check calibration. |
| `--normalization PATH` | Normalization JSON; default `data/preprocessing/<PREPROCESSING_VERSION>/normalization.json`. |
| `--limit N` | Validate only the first positive `N` records; useful for a smoke test but **not** the full-dataset check. |
| `--help` | Show current options. |

The implementation calculates training-set normalization; running this same near-zero/near-one check against held-out validation audio is **not** a requirement, because validation speakers may have a different feature distribution. For all examples, `features.py`, `frontend.py`, `mel_filterbank.py`, and `normalization.py` define the shared preprocessing operations; they are **library modules, not separate CLI commands**.

### 5.5 When validation WAVs finish

Once V2 validation audio is complete and the speech validator reports no blocking errors, confirm that the V2 training normalization was generated and validated as above. Set:

```python
TEXT_VERSION = "v1"
SPEECH_VERSION = "v2"
PREPROCESSING_VERSION = "v2"
```

Run the project tests, then start a **fresh** training run as shown in Section 6. Do not resume a V1 checkpoint for the controlled V2 comparison. Test audio is not needed to calibrate normalization or train the model; preserve the held-out test split for later evaluation.

## 6. Train the transformer

```bash
python -m speech_to_intent.training.train --epochs 10 --seed 12345
```

Start a fresh run using the selected speech manifests and preprocessing normalization; writes metadata, epoch history, confusion-matrix results, and checkpoints under a new `models/runs/<run_id>/` directory.

| Argument | Description |
|---|---|
| `--epochs N` | Final target epoch number (default in the reviewed `train.py`: `5`). On resume, `10` means stop at epoch 10, **not** train ten extra epochs. |
| `--seed N` | Nonnegative random seed for model initialization and DataLoader shuffling; default `12345`. |
| `--resume` | Resume from `latest.pt` in the most recent run directory that contains it. |
| `--resume-from PATH` | Resume from an explicit `.pt` checkpoint, run directory, or `checkpoints/` directory; a directory resolves to its `latest.pt`. |
| `--help` | Display current training CLI options. |

`--resume` and `--resume-from` are mutually exclusive. The current `train.py` does **not** expose `--batch-size`, `--learning-rate`, or `--weight-decay` as CLI arguments; these are currently configured in code (reviewed defaults: batch size `16`, learning rate `0.001`, weight decay `0.0001`).

Examples:

```bash
# Start a new 10-epoch run (do not add --resume).
python -m speech_to_intent.training.train --epochs 10 --seed 12345

# Continue the newest run to a TOTAL of 15 epochs.
python -m speech_to_intent.training.train --epochs 15 --resume

# Continue one chosen run to a TOTAL of 15 epochs.
python -m speech_to_intent.training.train --epochs 15 --resume-from models/runs/<run_id>
```

**Important for version comparisons:** `--resume` selects the newest checkpoint, not necessarily one trained on the currently selected dataset. Prefer a fresh run when changing speech/normalization versions. Record the V1 and V2 version choices alongside the run metadata; do not resume a V1-trained model into the V2 experiment by accident.

Typical run artifacts:

```text
models/runs/<run_id>/
  run.json                       # Model, optimizer, dataset paths/hashes, seed and provenance.
  history.json                   # Training/validation metrics by epoch.
  validation_confusion_matrix.json  # Selected validation epoch's intent matrix.
  checkpoints/latest.pt         # Checkpoint from the most recently completed epoch.
  checkpoints/best.pt           # Checkpoint with lowest validation total loss so far.
```

## 7. Offline analysis tools (GUI file/directory pickers)

Run these from the repository root. They open a file or directory picker, generally starting in `models/runs/` (as implemented in the scripts), so no path argument is required.

| Command | What it does / what to select |
|---|---|
| `python scripts/plot_confusion_matrix.py` | Select `validation_confusion_matrix.json`; display and save raw-count and row-normalized PNG heatmaps beside it. |
| `python scripts/analyze_intent_performance.py` | Select `history.json`; produce per-intent, per-epoch CSV plus best-epoch CSV/JSON reports. |
| `python scripts/analyze_validation_predictions.py` | Select a run directory; load `best.pt`, run validation inference, and export one CSV/JSON row per example. Requires the manifest and normalization recorded by the selected run to be accessible. |
| `python scripts/analyze_voice_and_templates.py` | Select `validation_predictions.json`; summarize intent/voice/template accuracy and cross-voice phrase comparisons as CSV/JSON. |
| `python scripts/smoke_test_kokoro_voices.py` | Synthesize short examples for the four newly added voices and save them under `tmp/speech_v2_voice_smoke/` for listening. |

These scripts were written as project utilities; their current versions do not have a documented shared CLI argument set. In particular, the file-picker analysis scripts take their input via GUI rather than `--input` or a positional path.

## 8. Suggested V2 experiment order

1. Select `TEXT_VERSION="v1"`, `SPEECH_VERSION="v2"`; retain V1 preprocessing until V2 calibration exists.
2. Generate and inspect V2 manifests; confirm seven training voices and that validation/test utterance-to-voice assignments match V1.
3. Generate and listen to a few V2 training WAVs; then generate the full V2 training split without `--overwrite`.
4. Verify the V1/V2 validation and test manifests record by record; only then reuse their WAV files or regenerate them intentionally.
5. Validate all required V2 speech splits and check file counts/audio paths.
6. Run `analyze_features` on the **full V2 training manifest**, writing version-specific reports; run `export_normalization` to create `data/preprocessing/v2/normalization.json`; run `validate_normalization` on the full V2 training manifest. See Section 5 for exact commands.
7. Set `PREPROCESSING_VERSION="v2"`, run appropriate tests, and start a **fresh** model training run with the same seed/epoch settings as V1.
8. Compare validation accuracy, per-intent metrics, and voice/template breakdowns between the two runs. Keep the held-out test set out of routine model selection.

## 9. Find other commands and options

The complete current CLI surface depends on your local source tree. From Git Bash, locate entry points and inspect help:

```bash
git grep -nE 'ArgumentParser|add_argument|if __name__ == .__main__.' -- src scripts
python -m speech_to_intent.speech.audio_generator --help
python -m speech_to_intent.speech.manifest_generator --help
python -m speech_to_intent.training.train --help
```

Run `python -m pytest` after modifying shared versions or path handling. If an entry point lacks a `--help` option, inspect its `main()` and update this README with the exact supported invocation before treating it as a stable CLI.
