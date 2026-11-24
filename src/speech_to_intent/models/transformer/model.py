from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from speech_to_intent.models.transformer.model_input import (
    N_MELS,
)


@dataclass(frozen=True)
class DownsampledFeatures:
    """
    Output of the learned temporal downsampler.

    Attributes:
        features:
            Downsampled feature tensor shaped:

                [batch, time, feature_dim]

        lengths:
            Number of valid downsampled time steps for
            each sample.

            Shape:

                [batch]

        valid_mask:
            Boolean validity mask shaped:

                [batch, time]

            Convention:

                True  = valid time step
                False = padding
    """

    features: torch.Tensor
    lengths: torch.Tensor
    valid_mask: torch.Tensor


def lengths_to_valid_mask(
    lengths: torch.Tensor,
    max_length: int,
) -> torch.Tensor:
    """
    Convert sequence lengths into a boolean validity mask.

    Args:
        lengths:
            Valid sequence lengths shaped [batch].

        max_length:
            Total padded sequence length.

    Returns:
        Boolean tensor shaped [batch, max_length].

        True indicates a valid sequence position.
    """

    if lengths.ndim != 1:
        raise ValueError(
            f"Expected lengths with shape [batch], "
            f"got {tuple(lengths.shape)}"
        )

    time_indices = torch.arange(
        max_length,
        device=lengths.device,
    )

    return (
        time_indices.unsqueeze(0)
        < lengths.unsqueeze(1)
    )


def downsample_lengths_by_two(
    lengths: torch.Tensor,
) -> torch.Tensor:
    """
    Compute output lengths for:

        Conv1d(
            kernel_size=3,
            stride=2,
            padding=1,
        )

    For this convolution configuration:

        L_out = ceil(L_in / 2)

    Integer arithmetic gives:

        (L_in + 1) // 2
    """

    return (
        lengths + 1
    ) // 2


class TemporalDownsampler(
    nn.Module
):
    """
    Learned approximately 4x temporal downsampler.

    Input:
        features:
            [batch, time, 40]

        lengths:
            [batch]

    Processing:

        [B, T, 40]
            ↓ transpose
        [B, 40, T]
            ↓
        Conv1d(
            40 -> 40,
            kernel=3,
            stride=2,
            padding=1,
        )
            ↓
        ReLU
            ↓
        mask invalid positions
            ↓
        Conv1d(
            40 -> 40,
            kernel=3,
            stride=2,
            padding=1,
        )
            ↓
        ReLU
            ↓
        mask invalid positions
            ↓ transpose
        [B, approximately T/4, 40]

    The convolution layers are learned jointly with the
    transformer and output heads through normal
    backpropagation.
    """

    def __init__(
        self,
        feature_dim: int = N_MELS,
    ) -> None:
        super().__init__()

        self.feature_dim = feature_dim

        self.conv1 = nn.Conv1d(
            in_channels=feature_dim,
            out_channels=feature_dim,
            kernel_size=3,
            stride=2,
            padding=1,
        )

        self.activation1 = nn.ReLU()

        self.conv2 = nn.Conv1d(
            in_channels=feature_dim,
            out_channels=feature_dim,
            kernel_size=3,
            stride=2,
            padding=1,
        )

        self.activation2 = nn.ReLU()

    def forward(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> DownsampledFeatures:
        """
        Downsample variable-length padded model inputs.

        Args:
            features:
                Padded normalized log-Mel features:

                    [batch, time, feature_dim]

            lengths:
                Number of valid input frames:

                    [batch]

        Returns:
            DownsampledFeatures containing:

                features:
                    [batch, reduced_time, feature_dim]

                lengths:
                    [batch]

                valid_mask:
                    [batch, reduced_time]
        """

        self._validate_inputs(
            features=features,
            lengths=lengths,
        )

        # Conv1d expects:
        #
        # [batch, channels, time]
        x = features.transpose(
            1,
            2,
        )

        # -------------------------------------------------
        # Downsampling stage 1
        # -------------------------------------------------

        x = self.conv1(
            x
        )

        x = self.activation1(
            x
        )

        lengths = (
            downsample_lengths_by_two(
                lengths
            )
        )

        valid_mask = lengths_to_valid_mask(
            lengths=lengths,
            max_length=x.shape[2],
        )

        # Prevent padded activations, including convolution
        # bias values, from propagating into the next stage.
        x = x * (
            valid_mask
            .unsqueeze(1)
            .to(dtype=x.dtype)
        )

        # -------------------------------------------------
        # Downsampling stage 2
        # -------------------------------------------------

        x = self.conv2(
            x
        )

        x = self.activation2(
            x
        )

        lengths = (
            downsample_lengths_by_two(
                lengths
            )
        )

        valid_mask = lengths_to_valid_mask(
            lengths=lengths,
            max_length=x.shape[2],
        )

        x = x * (
            valid_mask
            .unsqueeze(1)
            .to(dtype=x.dtype)
        )

        # Restore transformer-oriented layout:
        #
        # [batch, time, feature_dim]
        x = x.transpose(
            1,
            2,
        )

        return DownsampledFeatures(
            features=x,
            lengths=lengths,
            valid_mask=valid_mask,
        )

    def _validate_inputs(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> None:
        if features.ndim != 3:
            raise ValueError(
                f"Expected features shaped "
                f"[batch, time, feature_dim], "
                f"got {tuple(features.shape)}"
            )

        if features.shape[2] != self.feature_dim:
            raise ValueError(
                f"Expected feature dimension "
                f"{self.feature_dim}, "
                f"got {features.shape[2]}"
            )

        if lengths.ndim != 1:
            raise ValueError(
                f"Expected lengths shaped [batch], "
                f"got {tuple(lengths.shape)}"
            )

        if lengths.shape[0] != features.shape[0]:
            raise ValueError(
                "Batch dimension mismatch between "
                "features and lengths"
            )

        if torch.any(
            lengths <= 0
        ):
            raise ValueError(
                "All sequence lengths must be "
                "greater than zero"
            )

        if torch.any(
            lengths > features.shape[1]
        ):
            raise ValueError(
                "A sequence length exceeds the "
                "padded feature length"
            )


class InputProjection(
    nn.Module
):
    """
    Project downsampled frontend features into the
    transformer embedding dimension.

    Input:
        features:
            [batch, time, input_dim]

        valid_mask:
            [batch, time]

    Output:
        [batch, time, d_model]

    Padded positions are explicitly zeroed after the
    projection so that the Linear-layer bias does not
    create nonzero padded activations.
    """

    def __init__(
        self,
        input_dim: int = N_MELS,
        d_model: int = 64,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.d_model = d_model

        self.projection = nn.Linear(
            in_features=input_dim,
            out_features=d_model,
        )

    def forward(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Project input features to the transformer
        embedding dimension.

        Args:
            features:
                Tensor shaped:

                    [batch, time, input_dim]

            valid_mask:
                Boolean tensor shaped:

                    [batch, time]

                True  = valid position
                False = padding

        Returns:
            Tensor shaped:

                [batch, time, d_model]
        """

        self._validate_inputs(
            features=features,
            valid_mask=valid_mask,
        )

        projected = self.projection(
            features
        )

        projected = projected * (
            valid_mask
            .unsqueeze(-1)
            .to(dtype=projected.dtype)
        )

        return projected

    def _validate_inputs(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        if features.ndim != 3:
            raise ValueError(
                f"Expected features shaped "
                f"[batch, time, input_dim], "
                f"got {tuple(features.shape)}"
            )

        if features.shape[2] != self.input_dim:
            raise ValueError(
                f"Expected input feature dimension "
                f"{self.input_dim}, "
                f"got {features.shape[2]}"
            )

        if valid_mask.ndim != 2:
            raise ValueError(
                f"Expected valid_mask shaped "
                f"[batch, time], "
                f"got {tuple(valid_mask.shape)}"
            )

        if (
            valid_mask.shape[0]
            != features.shape[0]
        ):
            raise ValueError(
                "Batch dimension mismatch between "
                "features and valid_mask"
            )

        if (
            valid_mask.shape[1]
            != features.shape[1]
        ):
            raise ValueError(
                "Time dimension mismatch between "
                "features and valid_mask"
            )

        if valid_mask.dtype != torch.bool:
            raise ValueError(
                "valid_mask must have dtype torch.bool"
            )


class SinusoidalPositionalEncoding(
    nn.Module
):
    """
    Add fixed sinusoidal positional information to
    transformer token embeddings.

    Input:
        features:
            [batch, time, d_model]

        valid_mask:
            [batch, time]

    Output:
        [batch, time, d_model]

    Positional values are deterministic and contain no
    trainable parameters.
    """

    def __init__(
        self,
        d_model: int = 64,
        max_length: int = 224,
    ) -> None:
        super().__init__()

        if d_model <= 0:
            raise ValueError(
                "d_model must be greater than zero"
            )

        if max_length <= 0:
            raise ValueError(
                "max_length must be greater than zero"
            )

        self.d_model = d_model
        self.max_length = max_length

        position = torch.arange(
            max_length,
            dtype=torch.float32,
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2,
                dtype=torch.float32,
            )
            * (
                -torch.log(
                    torch.tensor(
                        10_000.0,
                        dtype=torch.float32,
                    )
                )
                / d_model
            )
        )

        positional_encoding = torch.zeros(
            max_length,
            d_model,
            dtype=torch.float32,
        )

        positional_encoding[
            :,
            0::2,
        ] = torch.sin(
            position * div_term
        )

        positional_encoding[
            :,
            1::2,
        ] = torch.cos(
            position * div_term[
                :positional_encoding[
                    :,
                    1::2,
                ].shape[1]
            ]
        )

        self.register_buffer(
            "positional_encoding",
            positional_encoding,
            persistent=True,
        )

    def forward(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Add positional encoding to projected features.

        Args:
            features:
                Transformer token embeddings shaped:

                    [batch, time, d_model]

            valid_mask:
                Boolean tensor shaped:

                    [batch, time]

                True  = valid token
                False = padding

        Returns:
            Tensor shaped:

                [batch, time, d_model]
        """

        self._validate_inputs(
            features=features,
            valid_mask=valid_mask,
        )

        time_steps = features.shape[1]

        position = (
            self.positional_encoding[
                :time_steps,
                :
            ]
            .to(
                dtype=features.dtype,
                device=features.device,
            )
        )

        output = (
            features
            + position.unsqueeze(0)
        )

        output = output * (
            valid_mask
            .unsqueeze(-1)
            .to(dtype=output.dtype)
        )

        return output

    def _validate_inputs(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        if features.ndim != 3:
            raise ValueError(
                f"Expected features shaped "
                f"[batch, time, d_model], "
                f"got {tuple(features.shape)}"
            )

        if features.shape[2] != self.d_model:
            raise ValueError(
                f"Expected d_model "
                f"{self.d_model}, "
                f"got {features.shape[2]}"
            )

        if features.shape[1] > self.max_length:
            raise ValueError(
                f"Sequence length "
                f"{features.shape[1]} exceeds "
                f"maximum positional length "
                f"{self.max_length}"
            )

        if valid_mask.ndim != 2:
            raise ValueError(
                f"Expected valid_mask shaped "
                f"[batch, time], "
                f"got {tuple(valid_mask.shape)}"
            )

        if valid_mask.shape[0] != features.shape[0]:
            raise ValueError(
                "Batch dimension mismatch between "
                "features and valid_mask"
            )

        if valid_mask.shape[1] != features.shape[1]:
            raise ValueError(
                "Time dimension mismatch between "
                "features and valid_mask"
            )

        if valid_mask.dtype != torch.bool:
            raise ValueError(
                "valid_mask must have dtype torch.bool"
            )

class MultiHeadSelfAttention(
    nn.Module
):
    """
    Explicit multi-head self-attention.

    Input:
        features:
            [batch, time, d_model]

        valid_mask:
            [batch, time]

            True  = valid token
            False = padding

    Output:
        [batch, time, d_model]

    The implementation uses explicit Q, K, and V
    projections so that the attention calculations and
    tensor shapes remain visible and understandable.
    """

    def __init__(
        self,
        d_model: int = 64,
        num_heads: int = 4,
    ) -> None:
        super().__init__()

        if d_model <= 0:
            raise ValueError(
                "d_model must be greater than zero"
            )

        if num_heads <= 0:
            raise ValueError(
                "num_heads must be greater than zero"
            )

        if d_model % num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = (
            d_model // num_heads
        )

        self.scale = (
            self.head_dim ** -0.5
        )

        self.query = nn.Linear(
            d_model,
            d_model,
        )

        self.key = nn.Linear(
            d_model,
            d_model,
        )

        self.value = nn.Linear(
            d_model,
            d_model,
        )

        self.output_projection = nn.Linear(
            d_model,
            d_model,
        )

    def forward(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply multi-head self-attention.

        Args:
            features:
                Tensor shaped:

                    [batch, time, d_model]

            valid_mask:
                Boolean tensor shaped:

                    [batch, time]

                True  = valid token
                False = padding

        Returns:
            Tensor shaped:

                [batch, time, d_model]
        """

        self._validate_inputs(
            features=features,
            valid_mask=valid_mask,
        )

        batch_size = features.shape[0]
        time_steps = features.shape[1]

        # -------------------------------------------------
        # Learned Q, K, and V projections
        # -------------------------------------------------

        query = self.query(
            features
        )

        key = self.key(
            features
        )

        value = self.value(
            features
        )

        # -------------------------------------------------
        # Split d_model into attention heads
        #
        # [B, T, 64]
        #
        # becomes:
        #
        # [B, T, 4, 16]
        #
        # then:
        #
        # [B, 4, T, 16]
        # -------------------------------------------------

        query = query.view(
            batch_size,
            time_steps,
            self.num_heads,
            self.head_dim,
        ).transpose(
            1,
            2,
        )

        key = key.view(
            batch_size,
            time_steps,
            self.num_heads,
            self.head_dim,
        ).transpose(
            1,
            2,
        )

        value = value.view(
            batch_size,
            time_steps,
            self.num_heads,
            self.head_dim,
        ).transpose(
            1,
            2,
        )

        # -------------------------------------------------
        # Scaled dot-product attention
        #
        # query:
        #     [B, H, T, D]
        #
        # key.transpose:
        #     [B, H, D, T]
        #
        # scores:
        #     [B, H, T, T]
        # -------------------------------------------------

        scores = torch.matmul(
            query,
            key.transpose(
                -2,
                -1,
            ),
        )

        scores = (
            scores * self.scale
        )

        # -------------------------------------------------
        # Mask invalid key positions.
        #
        # valid_mask:
        #     [B, T]
        #
        # key_mask:
        #     [B, 1, 1, T]
        #
        # This prevents valid queries from attending to
        # padded tokens.
        # -------------------------------------------------

        key_mask = (
            valid_mask
            .unsqueeze(1)
            .unsqueeze(2)
        )

        scores = scores.masked_fill(
            ~key_mask,
            torch.finfo(
                scores.dtype
            ).min,
        )

        # -------------------------------------------------
        # Convert attention scores to probabilities.
        # -------------------------------------------------

        attention_weights = torch.softmax(
            scores,
            dim=-1,
        )

        # -------------------------------------------------
        # Weighted combination of values.
        #
        # attention_weights:
        #     [B, H, T, T]
        #
        # value:
        #     [B, H, T, D]
        #
        # attended:
        #     [B, H, T, D]
        # -------------------------------------------------

        attended = torch.matmul(
            attention_weights,
            value,
        )

        # -------------------------------------------------
        # Merge attention heads.
        #
        # [B, H, T, D]
        #     ↓
        # [B, T, H, D]
        #     ↓
        # [B, T, d_model]
        # -------------------------------------------------

        attended = (
            attended
            .transpose(
                1,
                2,
            )
            .contiguous()
            .view(
                batch_size,
                time_steps,
                self.d_model,
            )
        )

        output = self.output_projection(
            attended
        )

        # Padded query positions may have produced values
        # through Linear-layer biases or attention.
        #
        # Explicitly force those positions back to zero.
        output = output * (
            valid_mask
            .unsqueeze(-1)
            .to(dtype=output.dtype)
        )

        return output

    def _validate_inputs(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        if features.ndim != 3:
            raise ValueError(
                f"Expected features shaped "
                f"[batch, time, d_model], "
                f"got {tuple(features.shape)}"
            )

        if features.shape[2] != self.d_model:
            raise ValueError(
                f"Expected d_model "
                f"{self.d_model}, "
                f"got {features.shape[2]}"
            )

        if valid_mask.ndim != 2:
            raise ValueError(
                f"Expected valid_mask shaped "
                f"[batch, time], "
                f"got {tuple(valid_mask.shape)}"
            )

        if valid_mask.shape[0] != features.shape[0]:
            raise ValueError(
                "Batch dimension mismatch between "
                "features and valid_mask"
            )

        if valid_mask.shape[1] != features.shape[1]:
            raise ValueError(
                "Time dimension mismatch between "
                "features and valid_mask"
            )

        if valid_mask.dtype != torch.bool:
            raise ValueError(
                "valid_mask must have dtype torch.bool"
            )

        if not torch.all(
            valid_mask.any(
                dim=1
            )
        ):
            raise ValueError(
                "Every sequence must contain at least "
                "one valid token"
            )


class TransformerEncoderBlock(
    nn.Module
):
    """
    Single pre-norm transformer encoder block.

    Structure:

        x
        ↓
        LayerNorm
        ↓
        Multi-Head Self-Attention
        ↓
        residual add
        ↓
        LayerNorm
        ↓
        Feed-Forward Network
        ↓
        residual add

    Input:
        features:
            [batch, time, d_model]

        valid_mask:
            [batch, time]

            True  = valid token
            False = padding

    Output:
        [batch, time, d_model]
    """

    def __init__(
        self,
        d_model: int = 64,
        num_heads: int = 4,
        ffn_dim: int = 128,
    ) -> None:
        super().__init__()

        if d_model <= 0:
            raise ValueError(
                "d_model must be greater than zero"
            )

        if num_heads <= 0:
            raise ValueError(
                "num_heads must be greater than zero"
            )

        if ffn_dim <= 0:
            raise ValueError(
                "ffn_dim must be greater than zero"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        # -------------------------------------------------
        # Attention sublayer
        # -------------------------------------------------

        self.attention_norm = nn.LayerNorm(
            d_model
        )

        self.self_attention = (
            MultiHeadSelfAttention(
                d_model=d_model,
                num_heads=num_heads,
            )
        )

        # -------------------------------------------------
        # Feed-forward sublayer
        #
        # Each token is processed independently:
        #
        # d_model
        #    ↓
        # ffn_dim
        #    ↓
        # ReLU
        #    ↓
        # d_model
        # -------------------------------------------------

        self.ffn_norm = nn.LayerNorm(
            d_model
        )

        self.ffn_linear1 = nn.Linear(
            d_model,
            ffn_dim,
        )

        self.ffn_activation = nn.ReLU()

        self.ffn_linear2 = nn.Linear(
            ffn_dim,
            d_model,
        )

    def forward(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply one transformer encoder block.

        Args:
            features:
                Tensor shaped:

                    [batch, time, d_model]

            valid_mask:
                Boolean tensor shaped:

                    [batch, time]

                True  = valid token
                False = padding

        Returns:
            Tensor shaped:

                [batch, time, d_model]
        """

        self._validate_inputs(
            features=features,
            valid_mask=valid_mask,
        )

        # -------------------------------------------------
        # Attention sublayer
        #
        # Pre-norm:
        #
        # attention_input = LayerNorm(x)
        #
        # Then compute self-attention and add the original
        # x through the residual connection.
        # -------------------------------------------------

        attention_input = (
            self.attention_norm(
                features
            )
        )

        attention_output = (
            self.self_attention(
                features=attention_input,
                valid_mask=valid_mask,
            )
        )

        features = (
            features
            + attention_output
        )

        # Keep padded positions exactly zero.
        features = features * (
            valid_mask
            .unsqueeze(-1)
            .to(dtype=features.dtype)
        )

        # -------------------------------------------------
        # Feed-forward sublayer
        #
        # Pre-norm:
        #
        # ffn_input = LayerNorm(x)
        #
        # The feed-forward network operates independently
        # on every time step.
        # -------------------------------------------------

        ffn_input = self.ffn_norm(
            features
        )

        ffn_output = self.ffn_linear1(
            ffn_input
        )

        ffn_output = self.ffn_activation(
            ffn_output
        )

        ffn_output = self.ffn_linear2(
            ffn_output
        )

        # -------------------------------------------------
        # Second residual connection
        # -------------------------------------------------

        features = (
            features
            + ffn_output
        )

        # Linear-layer bias can make padded positions
        # nonzero, so explicitly restore them to zero.
        features = features * (
            valid_mask
            .unsqueeze(-1)
            .to(dtype=features.dtype)
        )

        return features

    def _validate_inputs(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        if features.ndim != 3:
            raise ValueError(
                f"Expected features shaped "
                f"[batch, time, d_model], "
                f"got {tuple(features.shape)}"
            )

        if features.shape[2] != self.d_model:
            raise ValueError(
                f"Expected d_model "
                f"{self.d_model}, "
                f"got {features.shape[2]}"
            )

        if valid_mask.ndim != 2:
            raise ValueError(
                f"Expected valid_mask shaped "
                f"[batch, time], "
                f"got {tuple(valid_mask.shape)}"
            )

        if valid_mask.shape[0] != features.shape[0]:
            raise ValueError(
                "Batch dimension mismatch between "
                "features and valid_mask"
            )

        if valid_mask.shape[1] != features.shape[1]:
            raise ValueError(
                "Time dimension mismatch between "
                "features and valid_mask"
            )

        if valid_mask.dtype != torch.bool:
            raise ValueError(
                "valid_mask must have dtype torch.bool"
            )

        if not torch.all(
            valid_mask.any(
                dim=1
            )
        ):
            raise ValueError(
                "Every sequence must contain at least "
                "one valid token"
            )


class TransformerEncoder(
    nn.Module
):
    """
    Stack of transformer encoder blocks.

    Input:
        features:
            [batch, time, d_model]

        valid_mask:
            [batch, time]

            True  = valid token
            False = padding

    Output:
        [batch, time, d_model]
    """

    def __init__(
        self,
        d_model: int = 64,
        num_heads: int = 4,
        ffn_dim: int = 128,
        num_layers: int = 2,
    ) -> None:
        super().__init__()

        if d_model <= 0:
            raise ValueError(
                "d_model must be greater than zero"
            )

        if num_heads <= 0:
            raise ValueError(
                "num_heads must be greater than zero"
            )

        if ffn_dim <= 0:
            raise ValueError(
                "ffn_dim must be greater than zero"
            )

        if num_layers <= 0:
            raise ValueError(
                "num_layers must be greater than zero"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.num_layers = num_layers

        self.layers = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply each transformer encoder block in sequence.

        Args:
            features:
                Tensor shaped:

                    [batch, time, d_model]

            valid_mask:
                Boolean tensor shaped:

                    [batch, time]

                True  = valid token
                False = padding

        Returns:
            Tensor shaped:

                [batch, time, d_model]
        """

        self._validate_inputs(
            features=features,
            valid_mask=valid_mask,
        )

        for layer in self.layers:
            features = layer(
                features=features,
                valid_mask=valid_mask,
            )

        return features

    def _validate_inputs(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        if features.ndim != 3:
            raise ValueError(
                f"Expected features shaped "
                f"[batch, time, d_model], "
                f"got {tuple(features.shape)}"
            )

        if features.shape[2] != self.d_model:
            raise ValueError(
                f"Expected d_model "
                f"{self.d_model}, "
                f"got {features.shape[2]}"
            )

        if valid_mask.ndim != 2:
            raise ValueError(
                f"Expected valid_mask shaped "
                f"[batch, time], "
                f"got {tuple(valid_mask.shape)}"
            )

        if valid_mask.shape[0] != features.shape[0]:
            raise ValueError(
                "Batch dimension mismatch between "
                "features and valid_mask"
            )

        if valid_mask.shape[1] != features.shape[1]:
            raise ValueError(
                "Time dimension mismatch between "
                "features and valid_mask"
            )

        if valid_mask.dtype != torch.bool:
            raise ValueError(
                "valid_mask must have dtype torch.bool"
            )

        if not torch.all(
            valid_mask.any(
                dim=1
            )
        ):
            raise ValueError(
                "Every sequence must contain at least "
                "one valid token"
            )


class MaskedMeanPooling(
    nn.Module
):
    """
    Convert a variable-length transformer sequence into
    one fixed-size vector per utterance.

    Input:
        features:
            [batch, time, d_model]

        valid_mask:
            [batch, time]

            True  = valid token
            False = padding

    Output:
        [batch, d_model]

    The pooled representation is the mean of only the
    valid time steps.
    """

    def __init__(
        self,
        d_model: int = 64,
    ) -> None:
        super().__init__()

        if d_model <= 0:
            raise ValueError(
                "d_model must be greater than zero"
            )

        self.d_model = d_model

    def forward(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply masked mean pooling.

        Args:
            features:
                Tensor shaped:

                    [batch, time, d_model]

            valid_mask:
                Boolean tensor shaped:

                    [batch, time]

                True  = valid token
                False = padding

        Returns:
            Tensor shaped:

                [batch, d_model]
        """

        self._validate_inputs(
            features=features,
            valid_mask=valid_mask,
        )

        # -------------------------------------------------
        # Expand mask across the feature dimension.
        #
        # [B, T]
        #   ↓
        # [B, T, 1]
        # -------------------------------------------------

        mask = (
            valid_mask
            .unsqueeze(-1)
            .to(dtype=features.dtype)
        )

        # -------------------------------------------------
        # Zero invalid time steps.
        # -------------------------------------------------

        masked_features = (
            features * mask
        )

        # -------------------------------------------------
        # Sum valid token representations.
        #
        # [B, T, D]
        #   ↓
        # [B, D]
        # -------------------------------------------------

        feature_sum = masked_features.sum(
            dim=1
        )

        # -------------------------------------------------
        # Count valid tokens.
        #
        # [B, T]
        #   ↓
        # [B]
        #   ↓
        # [B, 1]
        # -------------------------------------------------

        valid_count = (
            valid_mask
            .sum(
                dim=1
            )
            .unsqueeze(-1)
            .to(dtype=features.dtype)
        )

        # -------------------------------------------------
        # Mean over only valid positions.
        # -------------------------------------------------

        pooled = (
            feature_sum
            / valid_count
        )

        return pooled

    def _validate_inputs(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        if features.ndim != 3:
            raise ValueError(
                f"Expected features shaped "
                f"[batch, time, d_model], "
                f"got {tuple(features.shape)}"
            )

        if features.shape[2] != self.d_model:
            raise ValueError(
                f"Expected d_model "
                f"{self.d_model}, "
                f"got {features.shape[2]}"
            )

        if valid_mask.ndim != 2:
            raise ValueError(
                f"Expected valid_mask shaped "
                f"[batch, time], "
                f"got {tuple(valid_mask.shape)}"
            )

        if valid_mask.shape[0] != features.shape[0]:
            raise ValueError(
                "Batch dimension mismatch between "
                "features and valid_mask"
            )

        if valid_mask.shape[1] != features.shape[1]:
            raise ValueError(
                "Time dimension mismatch between "
                "features and valid_mask"
            )

        if valid_mask.dtype != torch.bool:
            raise ValueError(
                "valid_mask must have dtype torch.bool"
            )

        if not torch.all(
            valid_mask.any(
                dim=1
            )
        ):
            raise ValueError(
                "Every sequence must contain at least "
                "one valid token"
            )


from dataclasses import dataclass


@dataclass(frozen=True)
class SpeechToIntentOutput:
    """
    Raw model logits for the V1 semantic output schema.

    Each tensor has shape:

        [batch, num_classes_for_head]

    No softmax is applied here.

    Training losses should operate directly on logits.
    Inference may use argmax when only the selected class
    is required.
    """

    intent: torch.Tensor
    channel: torch.Tensor
    gain_db: torch.Tensor
    direction: torch.Tensor
    amount_db: torch.Tensor
    filter_type: torch.Tensor
    cutoff_hz: torch.Tensor
    feature: torch.Tensor
    threshold_db: torch.Tensor
    power_mode: torch.Tensor
    query_target: torch.Tensor
    reset_scope: torch.Tensor


class OutputHeads(
    nn.Module
):
    """
    Map the pooled utterance representation to the
    V1 intent and parameter logits.

    Input:
        features:
            [batch, d_model]

    Output:
        SpeechToIntentOutput containing:

            intent:
                [batch, 11]

            channel:
                [batch, 4]

            gain_db:
                [batch, 9]

            direction:
                [batch, 2]

            amount_db:
                [batch, 4]

            filter_type:
                [batch, 2]

            cutoff_hz:
                [batch, 7]

            feature:
                [batch, 3]

            threshold_db:
                [batch, 5]

            power_mode:
                [batch, 3]

            query_target:
                [batch, 5]

            reset_scope:
                [batch, 3]

    The heads produce raw logits.

    Parameter heads do not contain a separate NULL class.
    Samples for which a parameter is not applicable will
    simply exclude that head from the parameter loss.
    """

    NUM_INTENTS = 11

    NUM_CHANNELS = 4
    NUM_GAIN_VALUES = 9
    NUM_DIRECTIONS = 2
    NUM_AMOUNT_VALUES = 4
    NUM_FILTER_TYPES = 2
    NUM_CUTOFF_VALUES = 7
    NUM_FEATURES = 3
    NUM_THRESHOLD_VALUES = 5
    NUM_POWER_MODES = 3
    NUM_QUERY_TARGETS = 5
    NUM_RESET_SCOPES = 3

    def __init__(
        self,
        d_model: int = 64,
    ) -> None:
        super().__init__()

        if d_model <= 0:
            raise ValueError(
                "d_model must be greater than zero"
            )

        self.d_model = d_model

        self.intent_head = nn.Linear(
            d_model,
            self.NUM_INTENTS,
        )

        self.channel_head = nn.Linear(
            d_model,
            self.NUM_CHANNELS,
        )

        self.gain_db_head = nn.Linear(
            d_model,
            self.NUM_GAIN_VALUES,
        )

        self.direction_head = nn.Linear(
            d_model,
            self.NUM_DIRECTIONS,
        )

        self.amount_db_head = nn.Linear(
            d_model,
            self.NUM_AMOUNT_VALUES,
        )

        self.filter_type_head = nn.Linear(
            d_model,
            self.NUM_FILTER_TYPES,
        )

        self.cutoff_hz_head = nn.Linear(
            d_model,
            self.NUM_CUTOFF_VALUES,
        )

        self.feature_head = nn.Linear(
            d_model,
            self.NUM_FEATURES,
        )

        self.threshold_db_head = nn.Linear(
            d_model,
            self.NUM_THRESHOLD_VALUES,
        )

        self.power_mode_head = nn.Linear(
            d_model,
            self.NUM_POWER_MODES,
        )

        self.query_target_head = nn.Linear(
            d_model,
            self.NUM_QUERY_TARGETS,
        )

        self.reset_scope_head = nn.Linear(
            d_model,
            self.NUM_RESET_SCOPES,
        )

    def forward(
        self,
        features: torch.Tensor,
    ) -> SpeechToIntentOutput:
        """
        Produce raw logits for all V1 output heads.

        Args:
            features:
                Pooled utterance representation shaped:

                    [batch, d_model]

        Returns:
            SpeechToIntentOutput
        """

        self._validate_inputs(
            features=features,
        )

        return SpeechToIntentOutput(
            intent=self.intent_head(
                features
            ),
            channel=self.channel_head(
                features
            ),
            gain_db=self.gain_db_head(
                features
            ),
            direction=self.direction_head(
                features
            ),
            amount_db=self.amount_db_head(
                features
            ),
            filter_type=self.filter_type_head(
                features
            ),
            cutoff_hz=self.cutoff_hz_head(
                features
            ),
            feature=self.feature_head(
                features
            ),
            threshold_db=self.threshold_db_head(
                features
            ),
            power_mode=self.power_mode_head(
                features
            ),
            query_target=self.query_target_head(
                features
            ),
            reset_scope=self.reset_scope_head(
                features
            ),
        )

    def _validate_inputs(
        self,
        features: torch.Tensor,
    ) -> None:
        if features.ndim != 2:
            raise ValueError(
                f"Expected features shaped "
                f"[batch, d_model], "
                f"got {tuple(features.shape)}"
            )

        if features.shape[1] != self.d_model:
            raise ValueError(
                f"Expected d_model "
                f"{self.d_model}, "
                f"got {features.shape[1]}"
            )


class SpeechToIntentTransformer(
    nn.Module
):
    """
    Complete V1 speech-to-intent transformer model.

    Input:
        features:
            [batch, time, 40]

        lengths:
            [batch]

        valid_mask:
            [batch, time]

            True  = valid frame
            False = padding

    Output:
        SpeechToIntentOutput containing raw logits for:

            intent
            channel
            gain_db
            direction
            amount_db
            filter_type
            cutoff_hz
            feature
            threshold_db
            power_mode
            query_target
            reset_scope
    """

    def __init__(
        self,
        feature_dim: int = 40,
        d_model: int = 64,
        num_heads: int = 4,
        ffn_dim: int = 128,
        num_layers: int = 2,
        max_position_length: int = 224,
    ) -> None:
        super().__init__()

        if feature_dim <= 0:
            raise ValueError(
                "feature_dim must be greater than zero"
            )

        if d_model <= 0:
            raise ValueError(
                "d_model must be greater than zero"
            )

        if num_heads <= 0:
            raise ValueError(
                "num_heads must be greater than zero"
            )

        if ffn_dim <= 0:
            raise ValueError(
                "ffn_dim must be greater than zero"
            )

        if num_layers <= 0:
            raise ValueError(
                "num_layers must be greater than zero"
            )

        if max_position_length <= 0:
            raise ValueError(
                "max_position_length must be greater than zero"
            )

        self.feature_dim = feature_dim
        self.d_model = d_model
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.num_layers = num_layers
        self.max_position_length = max_position_length

        self.downsampler = TemporalDownsampler(
            feature_dim=feature_dim,
        )

        self.input_projection = InputProjection(
            input_dim=feature_dim,
            d_model=d_model,
        )

        self.positional_encoding = (
            SinusoidalPositionalEncoding(
                d_model=d_model,
                max_length=max_position_length,
            )
        )

        self.encoder = TransformerEncoder(
            d_model=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
        )

        self.pooling = MaskedMeanPooling(
            d_model=d_model,
        )

        self.output_heads = OutputHeads(
            d_model=d_model,
        )

    def get_config(self) -> dict[str, int]:
        return {
            "feature_dim": self.feature_dim,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "ffn_dim": self.ffn_dim,
            "num_layers": self.num_layers,
            "max_position_length": self.max_position_length,
        }

    def forward(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> SpeechToIntentOutput:
        """
        Run the complete V1 transformer forward path.

        Args:
            features:
                Normalized log-Mel batch shaped:

                    [batch, time, feature_dim]

            lengths:
                Valid input lengths shaped:

                    [batch]

            valid_mask:
                Input validity mask shaped:

                    [batch, time]

                True  = valid frame
                False = padding

        Returns:
            SpeechToIntentOutput containing raw logits.
        """

        self._validate_inputs(
            features=features,
            lengths=lengths,
            valid_mask=valid_mask,
        )

        # -------------------------------------------------
        # Learned temporal downsampling
        #
        # [B, T, 40]
        #     ↓
        # [B, T', 40]
        # -------------------------------------------------

        downsampled = self.downsampler(
            features=features,
            lengths=lengths,
        )

        # -------------------------------------------------
        # Project acoustic features into transformer space.
        #
        # [B, T', 40]
        #     ↓
        # [B, T', 64]
        # -------------------------------------------------

        projected = self.input_projection(
            features=downsampled.features,
            valid_mask=downsampled.valid_mask,
        )

        # -------------------------------------------------
        # Add temporal position information.
        # -------------------------------------------------

        positioned = self.positional_encoding(
            features=projected,
            valid_mask=downsampled.valid_mask,
        )

        # -------------------------------------------------
        # Two-layer transformer encoder.
        # -------------------------------------------------

        encoded = self.encoder(
            features=positioned,
            valid_mask=downsampled.valid_mask,
        )

        # -------------------------------------------------
        # Variable-length sequence -> one utterance vector.
        #
        # [B, T', 64]
        #     ↓
        # [B, 64]
        # -------------------------------------------------

        pooled = self.pooling(
            features=encoded,
            valid_mask=downsampled.valid_mask,
        )

        # -------------------------------------------------
        # Semantic classification heads.
        # -------------------------------------------------

        return self.output_heads(
            features=pooled,
        )

    def _validate_inputs(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        if features.ndim != 3:
            raise ValueError(
                f"Expected features shaped "
                f"[batch, time, feature_dim], "
                f"got {tuple(features.shape)}"
            )

        if features.shape[2] != self.feature_dim:
            raise ValueError(
                f"Expected feature_dim "
                f"{self.feature_dim}, "
                f"got {features.shape[2]}"
            )

        if lengths.ndim != 1:
            raise ValueError(
                f"Expected lengths shaped "
                f"[batch], "
                f"got {tuple(lengths.shape)}"
            )

        if lengths.dtype != torch.int64:
            raise ValueError(
                "lengths must have dtype torch.int64"
            )

        if lengths.shape[0] != features.shape[0]:
            raise ValueError(
                "Batch dimension mismatch between "
                "features and lengths"
            )

        if valid_mask.ndim != 2:
            raise ValueError(
                f"Expected valid_mask shaped "
                f"[batch, time], "
                f"got {tuple(valid_mask.shape)}"
            )

        if valid_mask.dtype != torch.bool:
            raise ValueError(
                "valid_mask must have dtype torch.bool"
            )

        if valid_mask.shape[0] != features.shape[0]:
            raise ValueError(
                "Batch dimension mismatch between "
                "features and valid_mask"
            )

        if valid_mask.shape[1] != features.shape[1]:
            raise ValueError(
                "Time dimension mismatch between "
                "features and valid_mask"
            )

        if torch.any(
            lengths <= 0
        ):
            raise ValueError(
                "All sequence lengths must be greater than zero"
            )

        if torch.any(
            lengths > features.shape[1]
        ):
            raise ValueError(
                "Sequence length exceeds padded time dimension"
            )

        expected_mask = lengths_to_valid_mask(
            lengths=lengths,
            max_length=features.shape[1],
        )

        if not torch.equal(
            valid_mask,
            expected_mask,
        ):
            raise ValueError(
                "valid_mask does not match lengths"
            )