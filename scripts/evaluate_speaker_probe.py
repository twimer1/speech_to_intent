"""Evaluate paired familiar/unseen speaker probe with a frozen checkpoint.

Run from speech_to_intent repository root, with the project environment active.
No training or checkpoint modification occurs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from speech_to_intent.models.transformer.model import SpeechToIntentTransformer
from speech_to_intent.training.training_data_bridge import (
    SpeechToIntentDataset, collate_training_batch,
)

HEADS = (
    "intent", "channel", "gain_db", "direction", "amount_db", "filter_type",
    "cutoff_hz", "feature", "threshold_db", "power_mode", "query_target",
    "reset_scope",
)
PARAMETERS = HEADS[1:]
INACTIVE_TARGET = -100


def load_normalization(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    mean = torch.tensor(data["mean"], dtype=torch.float32)
    inv_std = torch.tensor(data["inv_std"], dtype=torch.float32)
    if mean.shape != (40,) or inv_std.shape != (40,):
        raise ValueError("Normalization mean and inv_std must each have 40 values")
    return mean, inv_std


def read_manifest(path: Path) -> dict[str, dict]:
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pair_id = row["probe_id"]
        if pair_id in records:
            raise ValueError(f"Duplicate probe_id {pair_id} in {path}")
        records[pair_id] = row
    return records


def check_pairs(familiar: Path, unseen: Path) -> tuple[dict, dict]:
    a, b = read_manifest(familiar), read_manifest(unseen)
    if not a or a.keys() != b.keys():
        raise ValueError("Probe manifests must have identical, nonempty probe_id sets")
    for key in a:
        if a[key]["voice"] == b[key]["voice"]:
            raise ValueError(f"Paired voices identical: {key}")
        for field in ("tts_text", "intent", *PARAMETERS):
            if a[key].get(field) != b[key].get(field):
                raise ValueError(f"Pair {key} differs in {field}")
    return a, b


def evaluate_arm(model, manifest_path, repository_root, mean, inv_std, batch_size):
    dataset = SpeechToIntentDataset(
        manifest_path=manifest_path,
        repository_root=repository_root,
        normalization_mean=mean,
        normalization_inv_std=inv_std,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_training_batch,
    )
    manifest_rows = [json.loads(s) for s in manifest_path.read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(manifest_rows) != len(dataset):
        raise ValueError(f"Unexpected dataset length for {manifest_path}")

    results = {}
    offset = 0
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            outputs = model(
                features=batch.model_inputs.features,
                lengths=batch.model_inputs.lengths,
                valid_mask=batch.model_inputs.valid_mask,
            )
            n = int(batch.targets.intent.shape[0])
            correctness = {}
            active = {}
            for head in HEADS:
                predicted = getattr(outputs, head).argmax(dim=-1)
                target = getattr(batch.targets, head)
                correctness[head] = (predicted == target).cpu().tolist()
                active[head] = (target != INACTIVE_TARGET).cpu().tolist()
            for i in range(n):
                row = manifest_rows[offset + i]
                key = row["probe_id"]
                active_parameters = [h for h in PARAMETERS if active[h][i]]
                results[key] = {
                    "voice": row["voice"],
                    "intent": row["intent"],
                    "intent_correct": bool(correctness["intent"][i]),
                    "complete_command_correct": bool(
                        correctness["intent"][i]
                        and all(correctness[h][i] for h in active_parameters)
                    ),
                    "parameters": {
                        h: bool(correctness[h][i]) if active[h][i] else None
                        for h in PARAMETERS
                    },
                }
            offset += n
    if offset != len(manifest_rows):
        raise ValueError("Model predictions did not align with manifest rows")
    return results


def summary(results):
    n = len(results)
    by_voice = {}
    for voice in sorted({v["voice"] for v in results.values()}):
        subset = [x for x in results.values() if x["voice"] == voice]
        by_voice[voice] = {
            "count": len(subset),
            "intent_accuracy": sum(x["intent_correct"] for x in subset) / len(subset),
            "complete_command_accuracy": sum(x["complete_command_correct"] for x in subset) / len(subset),
        }
    by_head = {}
    for head in PARAMETERS:
        values = [x["parameters"][head] for x in results.values() if x["parameters"][head] is not None]
        by_head[head] = {"count": len(values), "accuracy": sum(values) / len(values) if values else None}
    return {
        "n": n,
        "intent_accuracy": sum(x["intent_correct"] for x in results.values()) / n,
        "complete_command_accuracy": sum(x["complete_command_correct"] for x in results.values()) / n,
        "by_voice": by_voice,
        "parameter_accuracy": by_head,
    }


def paired_outcomes(a, b, field):
    counts = Counter(
        ("correct" if a[k][field] else "incorrect",
         "correct" if b[k][field] else "incorrect")
        for k in a
    )
    return {
        f"familiar_{left}__unseen_{right}": counts[(left, right)]
        for left in ("correct", "incorrect") for right in ("correct", "incorrect")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/diagnostics/speaker_generalization_v1"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True,
                        help="Exact normalization JSON used to train this checkpoint")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    familiar_path = args.root / "familiar" / "validation.jsonl"
    unseen_path = args.root / "unseen" / "validation.jsonl"
    familiar_rows, unseen_rows = check_pairs(familiar_path, unseen_path)
    for rows in (familiar_rows, unseen_rows):
        for row in rows.values():
            path = Path(row["audio_path"])
            if not path.is_file():
                raise FileNotFoundError(f"Missing WAV: {path}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise ValueError("Expected model_state_dict in checkpoint")
    model = SpeechToIntentTransformer(
        feature_dim=40, d_model=64, num_heads=4, ffn_dim=128,
        num_layers=2, max_position_length=224,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    mean, inv_std = load_normalization(args.normalization)
    root = Path.cwd()
    a = evaluate_arm(model, familiar_path, root, mean, inv_std, args.batch_size)
    b = evaluate_arm(model, unseen_path, root, mean, inv_std, args.batch_size)
    if a.keys() != b.keys():
        raise ValueError("Evaluation produced mismatched pair IDs")
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("completed_epoch"),
        "normalization": str(args.normalization),
        "familiar": summary(a),
        "unseen": summary(b),
        "paired_intent_outcomes": paired_outcomes(a, b, "intent_correct"),
        "paired_complete_command_outcomes": paired_outcomes(a, b, "complete_command_correct"),
    }
    output = args.output or args.root / "results" / "speaker_comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Evaluated {len(a)} paired commands; checkpoint epoch {report['checkpoint_epoch']}")
    for arm in ("familiar", "unseen"):
        s = report[arm]
        print(f"{arm:8}: intent {s['intent_accuracy']:.2%}, complete command {s['complete_command_accuracy']:.2%}")
    print(f"Paired results saved to {output}")


if __name__ == "__main__":
    main()
