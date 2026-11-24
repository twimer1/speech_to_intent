import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from speech_to_intent.models.transformer.model_input import (
    TransformerBatch,
    collate_transformer_batch,
)
from speech_to_intent.preprocessing.features import (
    load_waveform,
)
from speech_to_intent.preprocessing.frontend import (
    compute_normalized_log_mel_spectrogram,
)
from speech_to_intent.training.targets import (
    BatchedTargets,
    EncodedTargets,
    batch_targets,
    encode_targets,
)


@dataclass(frozen=True)
class TrainingSample:
    """
    One model-ready training sample.

    features:
        Normalized log-Mel features shaped:

            [time, 40]

    targets:
        Encoded semantic targets for the sample.
    """

    features: torch.Tensor
    targets: EncodedTargets


@dataclass(frozen=True)
class TrainingBatch:
    """
    One complete training batch.

    model_inputs:
        Variable-length transformer input batch containing:

            features
            lengths
            valid_mask

    targets:
        Batched semantic targets.
    """

    model_inputs: TransformerBatch
    targets: BatchedTargets


class SpeechToIntentDataset(Dataset):
    """
    Dataset backed by a speech manifest in the appropriate version directory.

    Each manifest record contains:

        audio_path
        semantic target fields
        speech-generation metadata

    The dataset:

        1. loads the waveform,
        2. computes normalized log-Mel features,
        3. transposes [40, time] -> [time, 40],
        4. encodes the semantic targets.

    Padding is intentionally not performed here.

    Variable-length samples are padded later by the
    DataLoader collate function.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        repository_root: str | Path,
        normalization_mean: torch.Tensor,
        normalization_inv_std: torch.Tensor,
    ) -> None:
        self.manifest_path = Path(
            manifest_path
        )

        self.repository_root = Path(
            repository_root
        )

        self.normalization_mean = (
            normalization_mean
        )

        self.normalization_inv_std = (
            normalization_inv_std
        )

        if not self.manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest does not exist: "
                f"{self.manifest_path}"
            )

        self.records = self._load_manifest(
            self.manifest_path
        )

        if not self.records:
            raise ValueError(
                "Manifest contains no records"
            )

    def __len__(
        self,
    ) -> int:
        return len(
            self.records
        )

    def __getitem__(
        self,
        index: int,
    ) -> TrainingSample:
        record = self.records[
            index
        ]

        audio_path_value = record.get(
            "audio_path"
        )

        if not audio_path_value:
            raise ValueError(
                f"Manifest record {index} "
                f"does not contain audio_path"
            )

        audio_path = (
            self.repository_root
            / audio_path_value
        )

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio file does not exist: "
                f"{audio_path}"
            )

        waveform = load_waveform(
            audio_path
        )

        normalized_log_mel = (
            compute_normalized_log_mel_spectrogram(
                waveform=waveform,
                mean=self.normalization_mean,
                inv_std=self.normalization_inv_std,
            )
        )

        # Canonical preprocessing output:
        #
        #     [40, time]
        #
        # Transformer sample orientation:
        #
        #     [time, 40]

        features = (
            normalized_log_mel
            .transpose(
                0,
                1,
            )
            .contiguous()
        )

        targets = encode_targets(
            record
        )

        return TrainingSample(
            features=features,
            targets=targets,
        )

    @staticmethod
    def _load_manifest(
        manifest_path: Path,
    ) -> list[dict]:
        records = []

        with manifest_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            for line_number, line in enumerate(
                file,
                start=1,
            ):
                line = line.strip()

                if not line:
                    continue

                try:
                    record = json.loads(
                        line
                    )
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in "
                        f"{manifest_path} "
                        f"at line {line_number}"
                    ) from exc

                records.append(
                    record
                )

        return records


def collate_training_batch(
    samples: list[TrainingSample],
) -> TrainingBatch:
    """
    Collate variable-length training samples.

    Feature samples are padded dynamically to the longest
    sequence in the batch.

    Semantic targets are converted into int64 tensors.

    Args:
        samples:
            Non-empty list of TrainingSample objects.

    Returns:
        TrainingBatch
    """

    if not samples:
        raise ValueError(
            "samples must not be empty"
        )

    model_inputs = (
        collate_transformer_batch(
            [
                sample.features
                for sample in samples
            ]
        )
    )

    targets = batch_targets(
        [
            sample.targets
            for sample in samples
        ]
    )

    return TrainingBatch(
        model_inputs=model_inputs,
        targets=targets,
    )