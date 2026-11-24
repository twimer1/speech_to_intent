import json
from pathlib import Path

import pytest
import torch

from torch.utils.data import DataLoader

from speech_to_intent.models.transformer.model import (
    SpeechToIntentTransformer,
)
from speech_to_intent.training.loss import (
    compute_speech_to_intent_loss,
)
from speech_to_intent.training.targets import (
    INACTIVE_TARGET,
    INTENT_TO_INDEX,
    POWER_MODE_TO_INDEX,
)
from speech_to_intent.training.training_data_bridge import (
    SpeechToIntentDataset,
    TrainingBatch,
    TrainingSample,
    collate_training_batch,
)

from speech_to_intent.config.data_versions import (
    TEXT_VERSION,
    SPEECH_VERSION,
    PREPROCESSING_VERSION,
)

def test_collate_training_batch_returns_expected_type():
    samples = [
        TrainingSample(
            features=torch.randn(
                5,
                40,
            ),
            targets=_make_power_mode_targets(),
        ),
        TrainingSample(
            features=torch.randn(
                3,
                40,
            ),
            targets=_make_power_mode_targets(),
        ),
    ]

    batch = collate_training_batch(
        samples
    )

    assert isinstance(
        batch,
        TrainingBatch,
    )


def test_collate_training_batch_pads_features():
    sample0_features = torch.randn(
        5,
        40,
    )

    sample1_features = torch.randn(
        3,
        40,
    )

    samples = [
        TrainingSample(
            features=sample0_features,
            targets=_make_power_mode_targets(),
        ),
        TrainingSample(
            features=sample1_features,
            targets=_make_power_mode_targets(),
        ),
    ]

    batch = collate_training_batch(
        samples
    )

    assert batch.model_inputs.features.shape == (
        2,
        5,
        40,
    )

    assert torch.equal(
        batch.model_inputs.lengths,
        torch.tensor(
            [5, 3],
            dtype=torch.int64,
        ),
    )

    assert torch.equal(
        batch.model_inputs.valid_mask,
        torch.tensor(
            [
                [
                    True,
                    True,
                    True,
                    True,
                    True,
                ],
                [
                    True,
                    True,
                    True,
                    False,
                    False,
                ],
            ],
            dtype=torch.bool,
        ),
    )


def test_collate_training_batch_preserves_feature_values():
    sample0_features = torch.randn(
        5,
        40,
    )

    sample1_features = torch.randn(
        3,
        40,
    )

    samples = [
        TrainingSample(
            features=sample0_features,
            targets=_make_power_mode_targets(),
        ),
        TrainingSample(
            features=sample1_features,
            targets=_make_power_mode_targets(),
        ),
    ]

    batch = collate_training_batch(
        samples
    )

    assert torch.equal(
        batch.model_inputs.features[
            0,
            :5,
            :,
        ],
        sample0_features,
    )

    assert torch.equal(
        batch.model_inputs.features[
            1,
            :3,
            :,
        ],
        sample1_features,
    )

    assert torch.all(
        batch.model_inputs.features[
            1,
            3:,
            :,
        ] == 0.0
    )


def test_collate_training_batch_batches_targets():
    samples = [
        TrainingSample(
            features=torch.randn(
                5,
                40,
            ),
            targets=_make_power_mode_targets(
                power_mode=0,
            ),
        ),
        TrainingSample(
            features=torch.randn(
                3,
                40,
            ),
            targets=_make_power_mode_targets(
                power_mode=2,
            ),
        ),
    ]

    batch = collate_training_batch(
        samples
    )

    assert torch.equal(
        batch.targets.intent,
        torch.tensor(
            [
                INTENT_TO_INDEX[
                    "SET_POWER_MODE"
                ],
                INTENT_TO_INDEX[
                    "SET_POWER_MODE"
                ],
            ],
            dtype=torch.int64,
        ),
    )

    assert torch.equal(
        batch.targets.power_mode,
        torch.tensor(
            [
                0,
                2,
            ],
            dtype=torch.int64,
        ),
    )

    assert torch.equal(
        batch.targets.channel,
        torch.tensor(
            [
                INACTIVE_TARGET,
                INACTIVE_TARGET,
            ],
            dtype=torch.int64,
        ),
    )


def test_collate_training_batch_rejects_empty_list():
    with pytest.raises(
        ValueError,
        match="samples must not be empty",
    ):
        collate_training_batch(
            []
        )


def test_dataset_loads_manifest_records(
    tmp_path,
):
    manifest_path = (
        tmp_path
        / "manifest.jsonl"
    )

    records = [
        {
            "audio_path": "audio/a.wav",
            "intent": "SET_POWER_MODE",
            "channel": None,
            "gain_db": None,
            "direction": None,
            "amount_db": None,
            "filter_type": None,
            "cutoff_hz": None,
            "feature": None,
            "threshold_db": None,
            "power_mode": "LOW",
            "query_target": None,
            "reset_scope": None,
        },
        {
            "audio_path": "audio/b.wav",
            "intent": "SET_POWER_MODE",
            "channel": None,
            "gain_db": None,
            "direction": None,
            "amount_db": None,
            "filter_type": None,
            "cutoff_hz": None,
            "feature": None,
            "threshold_db": None,
            "power_mode": "PERFORMANCE",
            "query_target": None,
            "reset_scope": None,
        },
    ]

    with manifest_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for record in records:
            file.write(
                json.dumps(record)
                + "\n"
            )

    dataset = SpeechToIntentDataset(
        manifest_path=manifest_path,
        repository_root=tmp_path,
        normalization_mean=torch.zeros(
            40
        ),
        normalization_inv_std=torch.ones(
            40
        ),
    )

    assert len(dataset) == 2

    assert dataset.records == records


def test_dataset_rejects_missing_manifest(
    tmp_path,
):
    manifest_path = (
        tmp_path
        / "missing.jsonl"
    )

    with pytest.raises(
        FileNotFoundError,
        match="Manifest does not exist",
    ):
        SpeechToIntentDataset(
            manifest_path=manifest_path,
            repository_root=tmp_path,
            normalization_mean=torch.zeros(
                40
            ),
            normalization_inv_std=torch.ones(
                40
            ),
        )


def test_dataset_rejects_empty_manifest(
    tmp_path,
):
    manifest_path = (
        tmp_path
        / "manifest.jsonl"
    )

    manifest_path.write_text(
        "",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Manifest contains no records",
    ):
        SpeechToIntentDataset(
            manifest_path=manifest_path,
            repository_root=tmp_path,
            normalization_mean=torch.zeros(
                40
            ),
            normalization_inv_std=torch.ones(
                40
            ),
        )


def test_dataset_rejects_invalid_json(
    tmp_path,
):
    manifest_path = (
        tmp_path
        / "manifest.jsonl"
    )

    manifest_path.write_text(
        "{not valid json}\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Invalid JSON",
    ):
        SpeechToIntentDataset(
            manifest_path=manifest_path,
            repository_root=tmp_path,
            normalization_mean=torch.zeros(
                40
            ),
            normalization_inv_std=torch.ones(
                40
            ),
        )


def test_dataset_rejects_record_without_audio_path(
    tmp_path,
):
    manifest_path = (
        tmp_path
        / "manifest.jsonl"
    )

    record = {
        "intent": "SET_POWER_MODE",
        "power_mode": "LOW",
    }

    manifest_path.write_text(
        json.dumps(record)
        + "\n",
        encoding="utf-8",
    )

    dataset = SpeechToIntentDataset(
        manifest_path=manifest_path,
        repository_root=tmp_path,
        normalization_mean=torch.zeros(
            40
        ),
        normalization_inv_std=torch.ones(
            40
        ),
    )

    with pytest.raises(
        ValueError,
        match="does not contain audio_path",
    ):
        dataset[0]


def test_dataset_rejects_missing_audio_file(
    tmp_path,
):
    manifest_path = (
        tmp_path
        / "manifest.jsonl"
    )

    record = {
        "audio_path": "audio/missing.wav",
        "intent": "SET_POWER_MODE",
        "channel": None,
        "gain_db": None,
        "direction": None,
        "amount_db": None,
        "filter_type": None,
        "cutoff_hz": None,
        "feature": None,
        "threshold_db": None,
        "power_mode": "LOW",
        "query_target": None,
        "reset_scope": None,
    }

    manifest_path.write_text(
        json.dumps(record)
        + "\n",
        encoding="utf-8",
    )

    dataset = SpeechToIntentDataset(
        manifest_path=manifest_path,
        repository_root=tmp_path,
        normalization_mean=torch.zeros(
            40
        ),
        normalization_inv_std=torch.ones(
            40
        ),
    )

    with pytest.raises(
        FileNotFoundError,
        match="Audio file does not exist",
    ):
        dataset[0]


def _make_power_mode_targets(
    power_mode: int = 0,
):
    from speech_to_intent.training.targets import (
        EncodedTargets,
    )

    return EncodedTargets(
        intent=INTENT_TO_INDEX[
            "SET_POWER_MODE"
        ],
        channel=INACTIVE_TARGET,
        gain_db=INACTIVE_TARGET,
        direction=INACTIVE_TARGET,
        amount_db=INACTIVE_TARGET,
        filter_type=INACTIVE_TARGET,
        cutoff_hz=INACTIVE_TARGET,
        feature=INACTIVE_TARGET,
        threshold_db=INACTIVE_TARGET,
        power_mode=power_mode,
        query_target=INACTIVE_TARGET,
        reset_scope=INACTIVE_TARGET,
    )





def test_dataloader_collates_training_samples():
    samples = [
        TrainingSample(
            features=torch.randn(
                5,
                40,
            ),
            targets=_make_power_mode_targets(
                power_mode=0,
            ),
        ),
        TrainingSample(
            features=torch.randn(
                3,
                40,
            ),
            targets=_make_power_mode_targets(
                power_mode=2,
            ),
        ),
        TrainingSample(
            features=torch.randn(
                4,
                40,
            ),
            targets=_make_power_mode_targets(
                power_mode=1,
            ),
        ),
    ]

    dataloader = DataLoader(
        samples,
        batch_size=3,
        shuffle=False,
        collate_fn=collate_training_batch,
    )

    batch = next(
        iter(dataloader)
    )

    assert isinstance(
        batch,
        TrainingBatch,
    )

    assert batch.model_inputs.features.shape == (
        3,
        5,
        40,
    )

    assert torch.equal(
        batch.model_inputs.lengths,
        torch.tensor(
            [
                5,
                3,
                4,
            ],
            dtype=torch.int64,
        ),
    )

    assert torch.equal(
        batch.model_inputs.valid_mask,
        torch.tensor(
            [
                [
                    True,
                    True,
                    True,
                    True,
                    True,
                ],
                [
                    True,
                    True,
                    True,
                    False,
                    False,
                ],
                [
                    True,
                    True,
                    True,
                    True,
                    False,
                ],
            ],
            dtype=torch.bool,
        ),
    )

    assert torch.equal(
        batch.targets.intent,
        torch.tensor(
            [
                INTENT_TO_INDEX[
                    "SET_POWER_MODE"
                ],
                INTENT_TO_INDEX[
                    "SET_POWER_MODE"
                ],
                INTENT_TO_INDEX[
                    "SET_POWER_MODE"
                ],
            ],
            dtype=torch.int64,
        ),
    )

    assert torch.equal(
        batch.targets.power_mode,
        torch.tensor(
            [
                0,
                2,
                1,
            ],
            dtype=torch.int64,
        ),
    )

@pytest.mark.integration
def test_training_data_bridge_real_training_sample():
    repository_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    manifest_path = (
        repository_root
        / "data"
        / "speech"
        / f"{SPEECH_VERSION}"
        / "manifests"
        / "train.jsonl"
    )

    normalization_path = (
        repository_root
        / "data"
        / "preprocessing"
        / f"{PREPROCESSING_VERSION}"
        / "normalization.json"
    )

    assert manifest_path.is_file()
    assert normalization_path.is_file()

    with normalization_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        normalization = json.load(
            file
        )

    mean = torch.tensor(
        normalization["mean"],
        dtype=torch.float32,
    )

    inv_std = torch.tensor(
        normalization["inv_std"],
        dtype=torch.float32,
    )

    assert mean.shape == (40,)
    assert inv_std.shape == (40,)

    dataset = SpeechToIntentDataset(
        manifest_path=manifest_path,
        repository_root=repository_root,
        normalization_mean=mean,
        normalization_inv_std=inv_std,
    )

    assert len(dataset) > 0

    sample = dataset[0]

    assert isinstance(
        sample,
        TrainingSample,
    )

    # Transformer sample orientation:
    #
    #     [time, 40]
    assert sample.features.ndim == 2

    assert sample.features.shape[1] == 40

    assert sample.features.shape[0] > 0

    assert sample.features.dtype == torch.float32

    assert torch.all(
        torch.isfinite(
            sample.features
        )
    )

    # Intent must always have a real class target.
    assert sample.targets.intent != INACTIVE_TARGET

@pytest.mark.integration
def test_real_training_batch_forward_loss_and_backward():
    repository_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    manifest_path = (
        repository_root
        / "data"
        / "speech"
        / f"{SPEECH_VERSION}"
        / "manifests"
        / "train.jsonl"
    )

    normalization_path = (
        repository_root
        / "data"
        / "preprocessing"
        / f"{PREPROCESSING_VERSION}"
        / "normalization.json"
    )

    assert manifest_path.is_file()
    assert normalization_path.is_file()

    with normalization_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        normalization = json.load(
            file
        )

    mean = torch.tensor(
        normalization["mean"],
        dtype=torch.float32,
    )

    inv_std = torch.tensor(
        normalization["inv_std"],
        dtype=torch.float32,
    )

    dataset = SpeechToIntentDataset(
        manifest_path=manifest_path,
        repository_root=repository_root,
        normalization_mean=mean,
        normalization_inv_std=inv_std,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=3,
        shuffle=False,
        collate_fn=collate_training_batch,
    )

    batch = next(
        iter(dataloader)
    )

    model = SpeechToIntentTransformer(
        feature_dim=40,
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        max_position_length=162,
    )

    outputs = model(
        features=batch.model_inputs.features,
        lengths=batch.model_inputs.lengths,
        valid_mask=batch.model_inputs.valid_mask,
    )

    losses = compute_speech_to_intent_loss(
        outputs=outputs,
        targets=batch.targets,
    )

    assert torch.isfinite(
        losses.total
    )

    assert losses.total.item() > 0.0

    losses.total.backward()

    assert model.downsampler.conv1.weight.grad is not None
    assert model.downsampler.conv2.weight.grad is not None

    assert (
        model.input_projection.projection.weight.grad
        is not None
    )

    for layer in model.encoder.layers:
        assert (
            layer.self_attention.query.weight.grad
            is not None
        )

        assert (
            layer.self_attention.key.weight.grad
            is not None
        )

        assert (
            layer.self_attention.value.weight.grad
            is not None
        )

        assert (
            layer.self_attention.output_projection.weight.grad
            is not None
        )

        assert (
            layer.ffn_linear1.weight.grad
            is not None
        )

        assert (
            layer.ffn_linear2.weight.grad
            is not None
        )

    assert (
        model.output_heads.intent_head.weight.grad
        is not None
    )

    # At least one parameter head used by these real
    # samples should receive a nonzero gradient.
    parameter_gradients = [
        model.output_heads.channel_head.weight.grad,
        model.output_heads.gain_db_head.weight.grad,
        model.output_heads.direction_head.weight.grad,
        model.output_heads.amount_db_head.weight.grad,
        model.output_heads.filter_type_head.weight.grad,
        model.output_heads.cutoff_hz_head.weight.grad,
        model.output_heads.feature_head.weight.grad,
        model.output_heads.threshold_db_head.weight.grad,
        model.output_heads.power_mode_head.weight.grad,
        model.output_heads.query_target_head.weight.grad,
        model.output_heads.reset_scope_head.weight.grad,
    ]

    assert any(
        gradient is not None
        and torch.any(
            gradient != 0.0
        )
        for gradient in parameter_gradients
    )