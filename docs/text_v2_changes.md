# Text V2 — Dataset Language Improvements

**Project:** `speech_to_intent`  
**Status:** Text V2 generated and linguistic-balance reports reviewed; final qualitative utterance review remains recommended.  
**Scope:** Text command dataset only. This report does not claim improvements in trained-model accuracy or speech recognition performance.

## 1. Purpose

Text V1 provided a working, reproducible intent-and-parameter dataset. Its linguistic design used different template constructions across training, validation, and test, and included some indirect or declarative descriptions of desired device state. Those choices made evaluation depend partly on unfamiliar phrasing rather than on understanding familiar command elements in new combinations.

Text V2 narrows the task to **constrained command-language understanding** appropriate for a small, MCU-targeted speech-to-intent model. The goal is to learn supported actions and parameters, and to evaluate **compositional generalization** rather than broad natural-language understanding. The intent/parameter schema remains shared.

## 2. Main design changes

### Explicit, centrally defined actions

- Each non-`UNKNOWN` utterance contains an explicit supported action phrase.
- `command_language.py` is the canonical source of the action vocabulary; templates must use supported phrases for their intent.
- Indirect operational constructions such as “channel 2 should have …” and “power mode needs to be …” were removed from the V2 language design.
- `UNKNOWN` remains available for utterances outside the supported command language, without emphasizing difficult adversarial near-misses in this version.

### Shared grammar across dataset splits

- Train, validation, and test draw from the **same coarse grammatical frames and supported action vocabulary**.
- Exact *rendered* utterances—not the underlying grammar—are reserved for only one split.
- Parameter values and surface wording are combined in different ways across splits, including channel references, numerical forms, units, feature/filter names, and power modes.
- This shifts the evaluation target from split-specific “dialects” to familiar language elements in previously withheld compositions.

### Deliberate contrastive frames

- `ENABLE_FEATURE` and `DISABLE_FEATURE` use corresponding sentence frames, so the action phrase carries the enable/disable distinction.
- `SET_GAIN` and `ADJUST_GAIN` share coarse frames; action and relation words distinguish absolute settings from relative adjustments (for example, “to” versus “by”).
- `SET_GAIN`, `SET_FILTER`, `SET_THRESHOLD`, and `SET_POWER_MODE` share generic SET-style constructions where grammatically appropriate.
- `TemplateFamily` retains its established name and now carries explicit `action` and `frame_id` metadata for validating intended language structure.

### Controlled action balancing

For an intent with `N` supported action phrases:

```text
ideal fraction per action = 1 / N
maximum allowed fraction = min(1.0, (1 / N) × 1.3)
```

The generator targets approximately equal counts across an intent's actions and checks the upper bound. Examples: three actions imply a maximum of 43.3%; six actions imply 21.7%. The existing analyzer computes the same dynamic limit via `maximum_allowed_action_fraction()`. Action position remains a **descriptive metric**, not a required early/middle/late quota.

## 3. Implementation and compatibility

| Component | V2 role |
|---|---|
| `templates.py` | Current template definitions, action metadata, frame definitions and validation |
| `generator.py` | Current candidate rendering, balancing, split selection, validation and output |
| `command_language.py` | Canonical supported-action list |
| `dataset_schema.py` | Shared intent/parameter record validation |
| `linguistic_analysis.py` | Normalized skeleton and action analysis |
| `linguistic_balance.py` | Action/template limits, coverage and contrast checks |
| `templates_v1.py`, `generator_v1.py` | Intended preserved V1 implementations for reproducibility |

Existing public module/function names were retained for the current unsuffixed implementation rather than creating parallel `templates_v2.py` and `generator_v2.py` APIs. The V1 implementations should import each other explicitly (particularly `generator_v1.py` importing `templates_v1.py`) to avoid silently picking up V2 templates.

The final versioned output layout is:

```text
data/text/
├── v1/                        # preserved V1 text dataset
└── v2/
    ├── train.jsonl
    ├── validation.jsonl
    ├── test.jsonl
    └── reports/
        └── dataset_summary.md
```

Generate V2 from the repository root with:

```bash
python -m speech_to_intent.data.generator
```

The generator uses a fixed random seed (`17`), constructs splits in train → validation → test order, rejects already-used rendered text, validates training action coverage, and checks that validation/test do not introduce actions absent from training. The JSONL writer receives a complete `Path`; its implementation did not need to change when correcting the output layout.

## 4. Generated dataset results

The generated `dataset_summary.md` reports:

| Split | Utterances |
|---|---:|
| Train | 6,200 |
| Validation | 2,530 |
| Test | 2,530 |
| **Total** | **11,260** |

All **11 intents** are represented in each split. The five recorded styles (`direct`, `polite`, `request`, `declarative`, `informal`) each occupy exactly 20% of every split. V2 operational examples must still contain explicit actions regardless of their style label.

The training action distribution is close to ideal. Examples:

| Intent | Training action distribution |
|---|---|
| `SET_GAIN` | 300 each of `configure`, `put`, `set` |
| `ADJUST_GAIN` | 150 each across six supported actions |
| `ENABLE_FEATURE` | 170 `activate`, 165 `enable`, 165 `turn on` |
| `SET_THRESHOLD` | 250 `configure`, 250 `set` |
| `QUERY_STATUS` | 70 each `check`/`report`; 65 each for four other supported actions |

The training set contains 200 `UNKNOWN` examples (3.2%); validation and test each contain 100. This is an intentional small share for the constrained command task, but rejection behavior should be evaluated after model training.

## 5. Linguistic-analysis findings

Analysis of training and validation produced the following observed results:

- **Action recognition:** all 6,000 non-`UNKNOWN` training examples and all non-`UNKNOWN` validation examples had recognized actions. `UNKNOWN` is exempt from this requirement.
- **Unseen action vocabulary:** zero recognized validation actions were absent from training for every supported intent.
- **Action balance:** all reported training action shares stayed within the dynamic `1/N × 1.3` limits.
- **Template dominance:** no intent exceeded the policy's 30% maximum for one normalized template.
- **Contrastive-frame coverage:** the paired-intent results exceeded the configured 50% minimum:

| Contrast group | Intent | Training examples with shared normalized semantic skeleton |
|---|---|---:|
| Feature enable/disable | `ENABLE_FEATURE` | 500/500 (100.0%) |
| Feature enable/disable | `DISABLE_FEATURE` | 497/500 (99.4%) |
| Gain set/adjust | `SET_GAIN` | 900/900 (100.0%) |
| Gain set/adjust | `ADJUST_GAIN` | 750/900 (83.3%) |

Both `policy_findings.csv` and `action_not_found_examples.csv` were empty. This is consistent with **zero enforced policy findings** and **zero non-`UNKNOWN` examples missing a recognized action** in the analyzed train/validation records. The report writer creates an empty file when there are no rows.

### Notable descriptive metric: power-mode novelty

The analyzer classified **59 of 70 validation `SET_POWER_MODE` examples (84.3%)** as having strict normalized templates absent from training. That statistic is currently **descriptive**: the validator does not enforce the nominal unseen-template-fraction policy threshold. The broader template distribution and balanced power-mode action counts did not reveal an obvious distribution problem. Different power-mode surface forms may be counted as distinct skeletons by the normalizer, so the metric alone does not establish that V2 is using inappropriate or genuinely unseen coarse grammar.

The agreed follow-up is a **small qualitative review of rendered power-mode commands** for natural, unambiguous phrasing (for example, avoiding an accidental repetition like “low power power profile”), not a wholesale generator or analyzer rewrite merely to reduce this metric.

## 6. Testing and evidence limits

- The user reported a complete Windows/Python 3.12.4 pytest run with **371 passing tests** after the V2 code changes.
- Dataset generation completed and produced the summary and linguistic CSV reports reviewed above.
- The generator code is designed to enforce exact rendered-text split exclusivity and validation/test action-vocabulary subset rules; the aggregate summary does not independently prove text-by-text disjointness.
- The linguistic-balance reports reviewed here principally cover **training and validation**; they do not constitute a full independent semantic or qualitative audit of the held-out test utterances.
- A passing analyzer policy is limited to **rules actually enforced**. Normalized-template novelty is descriptive in the current implementation.
- No inference has been made about model accuracy, robustness to speech variability, or the actual performance of `UNKNOWN` detection; those require training and evaluation.

## 7. Outcome and next step

**Outcome:** Text V2 is a strong candidate baseline. The key improvements—explicit supported actions, shared coarse grammar, deliberately paired contrast frames, near-uniform action counts, and reproducible split generation—are implemented. The observed balance and contrast results support the design, with no enforced linguistic-policy failures.

**Next step:** Perform a brief manual review of actual rendered commands, particularly `SET_POWER_MODE`, then freeze the accepted Text V2 artifact and proceed to the speech-data stage. Avoid changing dataset scope, analyzer normalization, or quotas unless the utterance review or later model evaluation identifies a concrete defect.

## 8. Evidence consulted

- Generated `dataset_summary.md` (Text V2 counts, intent/style/action distribution).
- `intent_balance_summary.csv` (template and action dominance; action recognition).
- `validation_coverage_summary.csv` (unseen normalized skeletons and actions).
- `contrast_balance_summary.csv` (paired-intent semantic-skeleton overlap).
- `action_vocabulary.csv` and `template_distribution.csv` (observed action and sentence distributions).
- Current `templates.py`, `generator.py`, and `linguistic_balance.py` implementations supplied during the Text V2 work.
- User-reported full test run: 371 passed.
