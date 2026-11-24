from dataclasses import dataclass, field
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from speech_to_intent.models.transformer.model import (
    SpeechToIntentTransformer,
)
from speech_to_intent.training.loss import (
    SpeechToIntentLossOutput,
    compute_speech_to_intent_loss,
)
from speech_to_intent.training.training_data_bridge import (
    TrainingBatch,
)
from speech_to_intent.training.metrics import (
    NUM_INTENTS,
    compute_intent_confusion_matrix,
    count_correct_intents,
    count_parameter_predictions,
    PARAMETER_HEADS,
)


@dataclass(frozen=True)
class TrainingConfig:
    """
    Initial FP32 training configuration.
    These values define the first training baseline and
    may later be adjusted based on observed training and
    validation behavior.

    """
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4



@dataclass(frozen=True)
class EpochMetrics:
    """
    Average losses across all batches in one training epoch.
    """
    total: float
    intent: float
    channel: float
    gain_db: float
    direction: float
    amount_db: float
    filter_type: float
    cutoff_hz: float
    feature: float
    threshold_db: float
    power_mode: float
    query_target: float
    reset_scope: float
    intent_accuracy: float
    intent_confusion_matrix: torch.Tensor
    parameter_accuracy: dict[str, float | None] = field(
        default_factory=dict
    )
    parameter_correct: dict[str, int] = field(
        default_factory=dict
    )
    parameter_total: dict[str, int] = field(
        default_factory=dict
    )
    complete_command_accuracy: float = 0.0
    complete_command_correct: int = 0
    complete_command_total: int = 0


@dataclass(frozen=True)
class TrainingEpochResult:
    """
    Training and validation losses for one complete epoch.
    """
    training: EpochMetrics
    validation: EpochMetrics


@dataclass(frozen=True)
class TrainingHistory:
    """
    Results from all completed training epochs.
    """
    epochs: tuple[TrainingEpochResult, ...]



def create_optimizer(
    model: SpeechToIntentTransformer,
    config: TrainingConfig,
) -> torch.optim.Optimizer:
    """
    Create the optimizer for the initial FP32 baseline.
    """

    if config.learning_rate <= 0.0:
        raise ValueError(
            "learning_rate must be greater than zero"
        )

    if config.weight_decay < 0.0:
        raise ValueError(
            "weight_decay must not be negative"
        )

    return torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def train_step(
    model: SpeechToIntentTransformer,
    batch: TrainingBatch,
    optimizer: torch.optim.Optimizer,
) -> SpeechToIntentLossOutput:
    """
    Perform one optimizer update using one TrainingBatch.

    Steps:

        1. Set model to training mode.
        2. Clear existing gradients.
        3. Run the model forward pass.
        4. Compute the masked multi-head loss.
        5. Backpropagate.
        6. Update model parameters.

    Returns:
        SpeechToIntentLossOutput containing the total loss
        and all individual head losses.

    """

    model.train()

    optimizer.zero_grad(
        set_to_none=True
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

    losses.total.backward()

    optimizer.step()

    return outputs, losses


def train_epoch(
    model: SpeechToIntentTransformer,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
) -> EpochMetrics:
    """
    Train the model over one complete DataLoader epoch.

    Each batch performs one optimizer update.

    Returns:
        Average loss values across all batches in the epoch.

    """

    total_loss = 0.0
    intent_loss = 0.0
    channel_loss = 0.0
    gain_db_loss = 0.0
    direction_loss = 0.0
    amount_db_loss = 0.0
    filter_type_loss = 0.0
    cutoff_hz_loss = 0.0
    feature_loss = 0.0
    threshold_db_loss = 0.0
    power_mode_loss = 0.0
    query_target_loss = 0.0
    reset_scope_loss = 0.0
    intent_correct = 0.0
    intent_total = 0.0
    batch_count = 0
    intent_confusion_matrix = torch.zeros(
        NUM_INTENTS,
        NUM_INTENTS,
        dtype=torch.int64,
    )
    parameter_correct = {name: 0 for name in PARAMETER_HEADS}
    parameter_total = {name: 0 for name in PARAMETER_HEADS}
    complete_command_correct = 0
    complete_command_total = 0

    for batch in dataloader:
        outputs, losses = train_step(
            model=model,
            batch=batch,
            optimizer=optimizer,
        )

        total_loss += losses.total.item()
        intent_loss += losses.intent.item()
        channel_loss += losses.channel.item()
        gain_db_loss += losses.gain_db.item()
        direction_loss += losses.direction.item()
        amount_db_loss += losses.amount_db.item()
        filter_type_loss += losses.filter_type.item()
        cutoff_hz_loss += losses.cutoff_hz.item()
        feature_loss += losses.feature.item()
        threshold_db_loss += losses.threshold_db.item()
        power_mode_loss += losses.power_mode.item()
        query_target_loss += losses.query_target.item()
        reset_scope_loss += losses.reset_scope.item()
        
        correct, total = count_correct_intents(
            outputs=outputs,
            targets=batch.targets,
        )

        intent_correct += correct
        intent_total += total

        counts, command_correct, command_total = (
            count_parameter_predictions(
                outputs=outputs,
                targets=batch.targets,
            )
        )

        for name in PARAMETER_HEADS:
            parameter_correct[name] += counts[name]["correct"]
            parameter_total[name] += counts[name]["total"]

        complete_command_correct += command_correct
        complete_command_total += command_total

        batch_confusion_matrix = (
            compute_intent_confusion_matrix(
                outputs=outputs,
                targets=batch.targets,
            )
        )

        intent_confusion_matrix += (
            batch_confusion_matrix.cpu()
        )

        batch_count += 1

    if intent_total > 0:
        intent_accuracy = (
            intent_correct / intent_total
        )
    else:
        intent_accuracy = 0.0

    if batch_count == 0:
        raise ValueError(
            "dataloader produced no training batches"
        )

    parameter_accuracy = {
        name: (
            parameter_correct[name] / parameter_total[name]
            if parameter_total[name] > 0
            else None
        )
        for name in PARAMETER_HEADS
    }

    complete_command_accuracy = (
        complete_command_correct / complete_command_total
        if complete_command_total > 0
        else 0.0
    )

    return EpochMetrics(
        total=total_loss / batch_count,
        intent=intent_loss / batch_count,
        channel=channel_loss / batch_count,
        gain_db=gain_db_loss / batch_count,
        direction=direction_loss / batch_count,
        amount_db=amount_db_loss / batch_count,
        filter_type=filter_type_loss / batch_count,
        cutoff_hz=cutoff_hz_loss / batch_count,
        feature=feature_loss / batch_count,
        threshold_db=threshold_db_loss / batch_count,
        power_mode=power_mode_loss / batch_count,
        query_target=query_target_loss / batch_count,
        reset_scope=reset_scope_loss / batch_count,
        intent_accuracy=intent_accuracy,
        intent_confusion_matrix=intent_confusion_matrix,
        parameter_accuracy=parameter_accuracy,
        parameter_correct=parameter_correct,
        parameter_total=parameter_total,
        complete_command_accuracy=complete_command_accuracy,
        complete_command_correct=complete_command_correct,
        complete_command_total=complete_command_total,
    )

def validate_epoch(
    model: SpeechToIntentTransformer,
    dataloader: DataLoader,

) -> EpochMetrics:
    """
    Evaluate the model over one complete validation epoch.

    No gradients are computed and no model parameters are updated.

    Returns:
        Average loss values across all validation batches.

    """
    model.eval()

    total_loss = 0.0
    intent_loss = 0.0
    channel_loss = 0.0
    gain_db_loss = 0.0
    direction_loss = 0.0
    amount_db_loss = 0.0
    filter_type_loss = 0.0
    cutoff_hz_loss = 0.0
    feature_loss = 0.0
    threshold_db_loss = 0.0
    power_mode_loss = 0.0
    query_target_loss = 0.0
    reset_scope_loss = 0.0
    intent_correct = 0.0
    intent_total = 0.0
    batch_count = 0
    intent_confusion_matrix = torch.zeros(
        NUM_INTENTS,
        NUM_INTENTS,
        dtype=torch.int64,
    )
    parameter_correct = {name: 0 for name in PARAMETER_HEADS}
    parameter_total = {name: 0 for name in PARAMETER_HEADS}

    complete_command_correct = 0
    complete_command_total = 0

    with torch.no_grad():
        for batch in dataloader:
            outputs = model(
                features=batch.model_inputs.features,
                lengths=batch.model_inputs.lengths,
                valid_mask=batch.model_inputs.valid_mask,
            )

            losses = compute_speech_to_intent_loss(
                outputs=outputs,
                targets=batch.targets,
            )

            total_loss += losses.total.item()
            intent_loss += losses.intent.item()
            channel_loss += losses.channel.item()
            gain_db_loss += losses.gain_db.item()
            direction_loss += losses.direction.item()
            amount_db_loss += losses.amount_db.item()
            filter_type_loss += losses.filter_type.item()
            cutoff_hz_loss += losses.cutoff_hz.item()
            feature_loss += losses.feature.item()
            threshold_db_loss += losses.threshold_db.item()
            power_mode_loss += losses.power_mode.item()
            query_target_loss += losses.query_target.item()
            reset_scope_loss += losses.reset_scope.item()

            correct, total = count_correct_intents(
                outputs=outputs,
                targets=batch.targets,
            )

            intent_correct += correct
            intent_total += total

            counts, command_correct, command_total = (
                count_parameter_predictions(
                    outputs=outputs,
                    targets=batch.targets,
                )
            )

            for name in PARAMETER_HEADS:
                parameter_correct[name] += counts[name]["correct"]
                parameter_total[name] += counts[name]["total"]

            complete_command_correct += command_correct
            complete_command_total += command_total

            batch_confusion_matrix = (
                compute_intent_confusion_matrix(
                    outputs=outputs,
                    targets=batch.targets,
                )
            )

            intent_confusion_matrix += (
                batch_confusion_matrix.cpu()
            )

            batch_count += 1


    if intent_total > 0:
        intent_accuracy = (
            intent_correct / intent_total
        )
    else:
        intent_accuracy = 0.0
    
    if batch_count == 0:
        raise ValueError(
            "dataloader produced no validation batches"
        )

    parameter_accuracy = {
        name: (
            parameter_correct[name] / parameter_total[name]
            if parameter_total[name] > 0
            else None
        )
        for name in PARAMETER_HEADS
    }

    complete_command_accuracy = (
        complete_command_correct / complete_command_total
        if complete_command_total > 0
        else 0.0
    )

    return EpochMetrics(
        total=total_loss / batch_count,
        intent=intent_loss / batch_count,
        channel=channel_loss / batch_count,
        gain_db=gain_db_loss / batch_count,
        direction=direction_loss / batch_count,
        amount_db=amount_db_loss / batch_count,
        filter_type=filter_type_loss / batch_count,
        cutoff_hz=cutoff_hz_loss / batch_count,
        feature=feature_loss / batch_count,
        threshold_db=threshold_db_loss / batch_count,
        power_mode=power_mode_loss / batch_count,
        query_target=query_target_loss / batch_count,
        reset_scope=reset_scope_loss / batch_count,
        intent_accuracy=intent_accuracy,
        intent_confusion_matrix=intent_confusion_matrix,
        parameter_accuracy=parameter_accuracy,
        parameter_correct=parameter_correct,
        parameter_total=parameter_total,
        complete_command_accuracy=complete_command_accuracy,
        complete_command_correct=complete_command_correct,
        complete_command_total=complete_command_total,
    )


def run_training_epoch(
    model: SpeechToIntentTransformer,
    training_dataloader: DataLoader,
    validation_dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
) -> TrainingEpochResult:
    """
    Run one complete training epoch.

    The model is first trained over the complete training
    DataLoader and is then evaluated over the complete
    validation DataLoader.

    Returns:
        TrainingEpochResult containing the average training
        and validation losses for the epoch.

    """
    training_losses = train_epoch(
        model=model,
        dataloader=training_dataloader,
        optimizer=optimizer,
    )

    validation_losses = validate_epoch(
        model=model,
        dataloader=validation_dataloader,
    )

    return TrainingEpochResult(
        training=training_losses,
        validation=validation_losses,
    )


def train_model(
    model: SpeechToIntentTransformer,
    training_dataloader: DataLoader,
    validation_dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    num_epochs: int,
    checkpoint_dir: str | Path | None = None,
    resume_checkpoint: str | Path | None = None,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
) -> TrainingHistory:
    """
    Train and validate the model for multiple epochs.

    num_epochs represents the total desired number of epochs.

    If resume_checkpoint is provided, the model and optimizer
    are restored before training continues.

    If checkpoint_dir is provided:
        latest.pt is saved after every completed epoch.
        best.pt is saved whenever validation total loss improves.

    Returns:
        TrainingHistory containing results from epochs
        completed during this invocation.

    """
    if num_epochs <= 0:
        raise ValueError(
            "num_epochs must be greater than zero"
        )

    checkpoint_path = None

    if checkpoint_dir is not None:
        checkpoint_path = Path(
            checkpoint_dir
        )

        checkpoint_path.mkdir(
            parents=True,
            exist_ok=True,
        )


    start_epoch = 0
    best_validation_loss = float("inf")

    if resume_checkpoint is not None:
        from speech_to_intent.training.checkpoint import (
            load_checkpoint,
        )

        loaded_checkpoint = load_checkpoint(
            checkpoint_path=resume_checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
        )

        start_epoch = (
            loaded_checkpoint.completed_epoch
        )

        best_validation_loss = (
            loaded_checkpoint.best_validation_loss
        )

        print(
            f"Resuming from epoch "
            f"{start_epoch}"
        )

    if start_epoch >= num_epochs:
        raise ValueError(
            "checkpoint already completed "
            f"{start_epoch} epochs, which is not less "
            f"than requested num_epochs={num_epochs}"
        )

    epoch_results = []

    for epoch_index in range(
        start_epoch,
        num_epochs,
    ):
        result = run_training_epoch(
            model=model,
            training_dataloader=training_dataloader,
            validation_dataloader=validation_dataloader,
            optimizer=optimizer,
        )

        # Update the learning rate using validation total loss.
        if scheduler is not None:
            scheduler.step(result.validation.total)

        epoch_results.append(
            result
        )

        completed_epoch = (
            epoch_index + 1
        )

        validation_improved = (
            result.validation.total
            < best_validation_loss
        )

        if validation_improved:
            best_validation_loss = (
                result.validation.total
            )

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {completed_epoch}/{num_epochs} "
            f"| train_loss={result.training.total:.4f} "
            f"| val_loss={result.validation.total:.4f} "
            f"| train_intent={result.training.intent:.4f} "
            f"| val_intent={result.validation.intent:.4f} "
            f"| train_intent_acc="
            f"{result.training.intent_accuracy:.1%} "
            f"| val_intent_acc="
            f"{result.validation.intent_accuracy:.1%}"
            f"| train_command_acc="
            f"{result.training.complete_command_accuracy:.1%} "
            f"| val_command_acc="
            f"{result.validation.complete_command_accuracy:.1%}"
            f"| next_lr={current_lr:.6f}"
        )

        if checkpoint_path is not None:
            from speech_to_intent.training.checkpoint import (
                save_checkpoint,
            )

            save_checkpoint(
                checkpoint_path=(
                    checkpoint_path
                    / "latest.pt"
                ),
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                completed_epoch=completed_epoch,
                epoch_result=result,
                best_validation_loss=(
                    best_validation_loss
                ),
            )


            if validation_improved:
                save_checkpoint(
                    checkpoint_path=(
                        checkpoint_path
                        / "best.pt"
                    ),
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    completed_epoch=completed_epoch,
                    epoch_result=result,
                    best_validation_loss=(
                        best_validation_loss
                    ),
                )

    return TrainingHistory(
        epochs=tuple(epoch_results)
    )