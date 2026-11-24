# speech_to_intent — command reference

This project trains and analyzes a small speech-to-intent transformer using generated speech. This README documents the commands and arguments established in the current project workflow. Run commands from the **repository root** (`C:\GitHub\speech_to_intent`) with the project's `.venv` activated. Commands using `python -m` require the `speech_to_intent` package to be installed in that environment.

> **Scope:** This README documents the existing commands and the newly added preprocessing reference generator and orchestration pipeline. The pipeline commands below follow the implementation developed in this project; if your local code differs, check each module’s `--help` and function signatures. Before running commands that write data, check `src/speech_to_intent/config/data_versions.py` and the output paths. The speech validator CLI has not been audited here; use its `--help`.

## 1. Select dataset versions

Edit `src/speech_to_intent/config/data_versions.py`. These are configuration values, not command-line arguments:

```python
TEXT_VERSION = "v1"                # Canonical text records.
SPEECH_VERSION = "v2"              # Active speech generation/utility version.
TRAIN_SPEECH_VERSION = "v2"        # Speech used for training.
VALIDATION_SPEECH_VERSION = "v1"   # Held-out V1 validation recordings.
TEST_SPEECH_VERSION = "v1"         # Held-out V1 test recordings.
PREPROCESSING_VERSION = "v2"      # Normalization and reference artifact version.
```

For the current speaker-diversity experiment, **train on V2 speech, validate and test on the existing V1 speech, and apply V2 training-derived normalization to all three splits**. `SPEECH_VERSION` remains available for generation utilities; it does not override the split-specific versions used by training and the preprocessing reference generator. New speech or preprocessing versions should not overwrite the V1 baseline.

Data layout:

```text
data/text/v1/{train,validation,test}.jsonl
data/speech/v1/manifests/{train,validation,test}.jsonl
data/speech/v1/{train,validation,test}/*.wav
data/speech/v2/manifests/{train,validation,test}.jsonl
data/speech/v2/train/*.wav              # Required for the current V2 experiment
# Validation and test read V1 WAVs; V2 validation/test synthesis is not required.
data/preprocessing/v1/normalization.json
data/preprocessing/v1/reference/{train,validation,test}/
data/preprocessing/v2/normalization.json
data/preprocessing/v2/reference/{train,validation,test}/{metadata.json,reference.npz}
data/reports/v2/log_mel_statistics.json
models/runs/<run_id>/
```

Speech and preprocessing versions are independent of the text version. **Do not regenerate V1 manifests or overwrite V1 audio** when preparing V2. V2 manifests may exist for all splits, but the current training/validation/test configuration reads V2 training and V1 validation/test manifests.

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

For the current speaker-diversity experiment, training and evaluation use the original **V1 validation/test manifests and WAVs directly**. Do not synthesize V2 validation/test WAVs or copy V1 audio into V2 paths merely to make training work. If you later choose to evaluate using V2 manifests, compare their assignments record-by-record (`manifest_id`, `tts_text`, `voice`, and relevant generation settings); matching voice totals alone is insufficient.

## 4. Verify dataset layout and integrity

```bash
python scripts/verify_data_layout.py
```

Checks the configured/script-selected dataset layout, JSONL/WAV counts, text-to-speech record correspondence, manifest audio paths, and normalization/reference structure. **Check the script's `version` or version imports before running**: its initial implementation used a hard-coded `version = "v1"`, so it may still need separate text/speech/preprocessing version selection to verify V2 correctly. The current mixed-version experiment needs full V2 **training** audio, V1 validation/test audio, and V2 preprocessing artifacts; it does not require V2 validation/test WAVs.

```bash
python -m pytest
python -m pytest tests/test_run_tracking.py -v
python -m pytest tests/test_training_cli.py -v
```

Run all tests, or the named test module with verbose results. Pytest's `-v` prints individual test names. Passing tests verify the code paths they exercise; they do not by themselves establish that every V2 WAV has been generated or validated.

## 5. Validate speech and create normalization

**Order of operations:** Finish and validate V2 **training WAVs** before computing V2 normalization. Normalization uses training audio only. Use existing V1 validation and test recordings for references and evaluation; do not generate V2 WAVs for those splits for this experiment. The orchestrated pipeline in Section 5.5 brings the individual analysis, export, validation, reference generation, and completeness checks together.

### 5.1 Validate the generated V2 speech

```bash
python -m speech_to_intent.speech.speech_validator --help
```

Use the validator's current help to select the V2 **training** manifest and the V1 validation/test manifests. Its exact arguments were not included in the supplied source files, so this README does not invent a `--split` or `--manifest-dir` invocation for it. Confirm missing-file errors and clip-duration errors are resolved before continuing. For the controlled V1/V2 experiment, verify validation/test manifest entries match V1 before copying the corresponding WAVs.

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

### 5.5 Complete preprocessing in one command (recommended)

`pipeline.py` is located in `src/speech_to_intent/preprocessing/` and should be run as a module **from the repository root**. It verifies the configured source manifests, produces or reuses training statistics and normalization, validates training normalization, produces or reuses the three reference sets, and checks the resulting artifacts and their provenance. It **does not synthesize speech**.

```bash
# Generate missing preprocessing artifacts; reuse compatible existing ones.
python -m speech_to_intent.preprocessing.pipeline

# Check existing artifacts, including full training normalization, without writing files.
python -m speech_to_intent.preprocessing.pipeline --verify-only

# Explicitly regenerate existing statistics, normalization, and references.
python -m speech_to_intent.preprocessing.pipeline --overwrite
```

| Argument | Description |
|---|---|
| No arguments | Generate missing artifacts, reuse existing complete artifacts, validate normalization, and verify the final layout. |
| `--verify-only` | Validate existing training normalization and verify artifact structure/provenance; do not generate or replace artifacts. This still processes the full training audio and can take time. |
| `--overwrite` | Regenerate statistics, normalization, and all three reference sets. **May replace the current version’s baseline files**; use deliberately. |
| `--help` | Show the installed module’s arguments. |

`--overwrite` and `--verify-only` are mutually exclusive. The pipeline is configured by `TRAIN_SPEECH_VERSION`, `VALIDATION_SPEECH_VERSION`, `TEST_SPEECH_VERSION`, and `PREPROCESSING_VERSION`; it does not take CLI arguments to switch those versions. For the current setup the sources are `speech/v2/train`, `speech/v1/validation`, and `speech/v1/test`, all with `preprocessing/v2/normalization.json`. Existing artifacts should be reused only if they still correspond to the underlying source data; the current metadata path checks do not detect in-place changes to WAV contents.

### 5.6 Generate preprocessing references separately

Use this command when you need to generate references without rerunning the entire pipeline. The reference generator lives in the **Python package**, not the `scripts/` directory:

```bash
# Produce one reference set for each configured split.
python -m speech_to_intent.preprocessing.generate_preprocessing_reference

# Produce only the validation reference set.
python -m speech_to_intent.preprocessing.generate_preprocessing_reference --split validation
```

| Argument | Description |
|---|---|
| `--split {train,validation,test}` | Generate the specified split; omit to generate all three. |
| `--overwrite` | Replace an existing reference for the chosen split(s). |
| `--help` | Display the current generator’s arguments. |

Each split produces `metadata.json` and `reference.npz` under `data/preprocessing/<PREPROCESSING_VERSION>/reference/<split>/`. The NPZ stores `waveform`, `power`, `mel`, `log_mel`, and `normalized_log_mel`; metadata records the source WAV/manifest, speech version, preprocessing version, normalization path, shape, and preprocessing settings. Train references use V2 speech, while validation/test references use **V1 speech with V2 normalization**. Do not copy V1 preprocessing references into V2; their normalized features correspond to different normalization statistics.

### 5.7 Verify the preprocessing pipeline and reference data

```bash
python -m pytest tests/test_preprocessing_reference.py -v
python -m pytest tests/test_preprocessing_pipeline.py -v
python -m pytest
```

`test_preprocessing_reference.py` recomputes feature stages from the reference WAVs and compares them with the stored arrays. The initial `test_preprocessing_pipeline.py` test calls `verify_preprocessing_layout()` and therefore checks **existing artifacts only**. Add isolated pipeline-behavior tests (with `tmp_path` and `monkeypatch`) for missing references, reuse, partial artifacts, stage order, `--verify-only`, and failure handling; do not interpret a layout-only pass as proof that new versions will be generated successfully. `--verify-only` validates the current training normalization and checks artifact structure/provenance, but it does not replace these behavioral unit tests or independently recompute all reference arrays.

## 6. Train the transformer

```bash
python -m speech_to_intent.training.train --epochs 10 --seed 12345
```

Start a fresh run using **V2 training speech, V1 validation speech, and V2 normalization** as selected by the split-specific configuration; writes metadata, epoch history, confusion-matrix results, and checkpoints under a new `models/runs/<run_id>/` directory.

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

## 8. V2 experiment workflow and current checkpoint

1. Configure `TEXT_VERSION="v1"`, `SPEECH_VERSION="v2"`, `TRAIN_SPEECH_VERSION="v2"`, `VALIDATION_SPEECH_VERSION="v1"`, `TEST_SPEECH_VERSION="v1"`, and `PREPROCESSING_VERSION="v2"`.
2. Generate and check V2 **training** manifests/audio; retain the original V1 validation/test manifests/audio. Do not overwrite baseline V1 speech.
3. Run the preprocessing pipeline (Section 5.5). It analyzes V2 training audio, exports and validates V2 normalization, creates V2 references from the configured speech versions, and checks artifact completeness.
4. Run the reference and pipeline tests (Section 5.7), followed by the full pytest suite. Extend the pipeline unit tests to cover generation and error paths, not only layout verification.
5. Train a **fresh** model with the same seed and training settings as the original experiment; avoid resuming a V1 checkpoint. The longer V2 audio requires the updated 224-position model configuration.
6. Analyze the saved `best.pt` and `history.json` on the *same V1 held-out validation audio* as the original experiment. Compare per-intent, per-voice, and phrase-template results before deciding whether to add vocabulary examples or run more epochs. Keep test audio out of routine model selection.

**Current completed V2 work:** the normalization validation and `pipeline --verify-only` checks have passed using 4,984 V2 training clips; V2 references exist for all three splits and use V1 speech for validation/test; the project’s 326-test suite passed before additional pipeline behavior tests were added. The active V2 model has already been trained for 10 epochs. The remaining pipeline-testing task is to test **creation, reuse, overwrite, and failure behavior** using temporary fixtures and mocks.

## 9. Find other commands and options

The complete current CLI surface depends on your local source tree. From Git Bash, locate entry points and inspect help:

```bash
git grep -nE 'ArgumentParser|add_argument|if __name__ == .__main__.' -- 'src/**/*.py' 'scripts/*.py'
python -m speech_to_intent.speech.audio_generator --help
python -m speech_to_intent.speech.manifest_generator --help
python -m speech_to_intent.training.train --help
python -m speech_to_intent.preprocessing.pipeline --help
python -m speech_to_intent.preprocessing.generate_preprocessing_reference --help
```

Run `python -m pytest` after modifying shared versions or path handling. If an entry point lacks a `--help` option, inspect its `main()` and update this README with the exact supported invocation before treating it as a stable CLI.
