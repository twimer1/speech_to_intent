from pathlib import Path
import json

import pytest
import torch
from torch.utils.data import DataLoader, Subset

from speech_to_intent.models.transformer.model import (
    SpeechToIntentTransformer,
)
from speech_to_intent.training.train import (
    load_normalization,
)
from speech_to_intent.training.train_step import (
    TrainingConfig,
    TrainingHistory,
    create_optimizer,
    train_model,
)
from speech_to_intent.training.training_data_bridge import (
    SpeechToIntentDataset,
    collate_training_batch,
)

from speech_to_intent.config.data_versions import (
    TRAIN_SPEECH_VERSION,
    VALIDATION_SPEECH_VERSION,
    PREPROCESSING_VERSION,
)

@pytest.mark.integration
def test_real_training_smoke_one_epoch(
    tmp_path: Path,
):
    repository_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    train_manifest = (
        repository_root
        / "data"
        / "speech"
        / TRAIN_SPEECH_VERSION
        / "manifests"
        / "train.jsonl"
    )

    validation_manifest = (
        repository_root
        / "data"
        / "speech"
        / VALIDATION_SPEECH_VERSION
        / "manifests"
        / "validation.jsonl"
    )

    normalization_path = (
        repository_root
        / "data"
        / "preprocessing"
        / f"{PREPROCESSING_VERSION}"
        / "normalization.json"
    )

    assert train_manifest.is_file()
    assert validation_manifest.is_file()
    assert normalization_path.is_file()

    mean, inv_std = load_normalization(
        normalization_path
    )

    training_dataset = SpeechToIntentDataset(
        manifest_path=train_manifest,
        repository_root=repository_root,
        normalization_mean=mean,
        normalization_inv_std=inv_std,
    )

    validation_dataset = SpeechToIntentDataset(
        manifest_path=validation_manifest,
        repository_root=repository_root,
        normalization_mean=mean,
        normalization_inv_std=inv_std,
    )

    assert len(training_dataset) >= 4
    assert len(validation_dataset) >= 2

    small_training_dataset = Subset(
        training_dataset,
        [0, 1, 2, 3],
    )

    small_validation_dataset = Subset(
        validation_dataset,
        [0, 1],
    )

    training_dataloader = DataLoader(
        small_training_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_training_batch,
    )

    validation_dataloader = DataLoader(
        small_validation_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_training_batch,
    )

    model = SpeechToIntentTransformer(
        feature_dim=40,
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        max_position_length=162,
    )

    optimizer = create_optimizer(
        model=model,
        config=TrainingConfig(
            learning_rate=1e-3,
            weight_decay=1e-4,
        ),
    )

    before = (
        model.output_heads.intent_head.weight
        .detach()
        .clone()
    )

    history = train_model(
        model=model,
        training_dataloader=training_dataloader,
        validation_dataloader=validation_dataloader,
        optimizer=optimizer,
        num_epochs=1,
        checkpoint_dir=tmp_path,
    )

    after = (
        model.output_heads.intent_head.weight
        .detach()
        .clone()
    )

    assert isinstance(
        history,
        TrainingHistory,
    )

    assert len(history.epochs) == 1

    result = history.epochs[0]

    assert torch.isfinite(
        torch.tensor(
            result.training.total
        )
    )

    assert torch.isfinite(
        torch.tensor(
            result.validation.total
        )
    )

    assert not torch.equal(
        before,
        after,
    )

    assert (
        tmp_path / "latest.pt"
    ).is_file()

    assert (
        tmp_path / "best.pt"
    ).is_file()