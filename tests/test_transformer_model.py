from __future__ import annotations
import pytest
import torch

from speech_to_intent.models.transformer.model import (
    TemporalDownsampler,
    downsample_lengths_by_two,
    lengths_to_valid_mask,
    InputProjection,
    SinusoidalPositionalEncoding,
    MultiHeadSelfAttention,
    TransformerEncoderBlock,
    TransformerEncoder,
    MaskedMeanPooling,
    OutputHeads,
    SpeechToIntentOutput,
    SpeechToIntentTransformer,
)


FEATURE_DIM = 40


def test_downsample_lengths_by_two():
    lengths = torch.tensor(
        [648, 353, 203, 1, 2, 3, 4],
        dtype=torch.int64,
    )

    result = downsample_lengths_by_two(
        lengths
    )

    expected = torch.tensor(
        [324, 177, 102, 1, 1, 2, 2],
        dtype=torch.int64,
    )

    assert torch.equal(
        result,
        expected,
    )


def test_lengths_to_valid_mask():
    lengths = torch.tensor(
        [3, 5, 2],
        dtype=torch.int64,
    )

    mask = lengths_to_valid_mask(
        lengths=lengths,
        max_length=5,
    )

    expected = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, True, True, True],
            [True, True, False, False, False],
        ],
        dtype=torch.bool,
    )

    assert torch.equal(
        mask,
        expected,
    )


def test_temporal_downsampler_output_shapes():
    downsampler = TemporalDownsampler(
        feature_dim=FEATURE_DIM
    )

    features = torch.randn(
        3,
        648,
        FEATURE_DIM,
    )

    lengths = torch.tensor(
        [648, 353, 203],
        dtype=torch.int64,
    )

    output = downsampler(
        features=features,
        lengths=lengths,
    )

    assert output.features.shape == (
        3,
        162,
        FEATURE_DIM,
    )

    assert output.lengths.shape == (
        3,
    )

    assert output.valid_mask.shape == (
        3,
        162,
    )


def test_temporal_downsampler_lengths():
    downsampler = TemporalDownsampler(
        feature_dim=FEATURE_DIM
    )

    features = torch.randn(
        3,
        648,
        FEATURE_DIM,
    )

    lengths = torch.tensor(
        [648, 353, 203],
        dtype=torch.int64,
    )

    output = downsampler(
        features=features,
        lengths=lengths,
    )

    expected_lengths = torch.tensor(
        [162, 89, 51],
        dtype=torch.int64,
    )

    assert torch.equal(
        output.lengths,
        expected_lengths,
    )


def test_temporal_downsampler_valid_mask():
    downsampler = TemporalDownsampler(
        feature_dim=FEATURE_DIM
    )

    features = torch.randn(
        2,
        20,
        FEATURE_DIM,
    )

    lengths = torch.tensor(
        [20, 13],
        dtype=torch.int64,
    )

    output = downsampler(
        features=features,
        lengths=lengths,
    )

    assert torch.all(
        output.valid_mask[
            0,
            :5,
        ]
    )

    assert output.lengths[0].item() == 5

    assert torch.all(
        output.valid_mask[
            1,
            :4,
        ]
    )

    assert not torch.any(
        output.valid_mask[
            1,
            4:,
        ]
    )

    assert output.lengths[1].item() == 4


def test_temporal_downsampler_zeroes_padding():
    downsampler = TemporalDownsampler(
        feature_dim=FEATURE_DIM
    )

    features = torch.randn(
        2,
        20,
        FEATURE_DIM,
    )

    lengths = torch.tensor(
        [20, 9],
        dtype=torch.int64,
    )

    features[
        1,
        9:,
        :,
    ] = 0.0

    output = downsampler(
        features=features,
        lengths=lengths,
    )

    valid_length = (
        output.lengths[1].item()
    )

    padded_output = output.features[
        1,
        valid_length:,
        :,
    ]

    assert torch.all(
        padded_output == 0.0
    )


def test_temporal_downsampler_known_weights():
    downsampler = TemporalDownsampler(
        feature_dim=1
    )

    with torch.no_grad():
        downsampler.conv1.weight.zero_()
        downsampler.conv1.bias.zero_()

        downsampler.conv2.weight.zero_()
        downsampler.conv2.bias.zero_()

        # Conv1d kernel layout:
        #
        # [out_channels, in_channels, kernel]
        #
        # [0, 1, 0] selects the center sample.
        downsampler.conv1.weight[
            0,
            0,
            1,
        ] = 1.0

        downsampler.conv2.weight[
            0,
            0,
            1,
        ] = 1.0

    features = torch.tensor(
        [
            [
                [1.0],
                [2.0],
                [3.0],
                [4.0],
                [5.0],
                [6.0],
                [7.0],
                [8.0],
            ]
        ],
        dtype=torch.float32,
    )

    lengths = torch.tensor(
        [8],
        dtype=torch.int64,
    )

    output = downsampler(
        features=features,
        lengths=lengths,
    )

    # First stride-2 convolution selects:
    #
    # 1, 3, 5, 7
    #
    # Second stride-2 convolution selects:
    #
    # 1, 5
    expected = torch.tensor(
        [
            [
                [1.0],
                [5.0],
            ]
        ],
        dtype=torch.float32,
    )

    assert torch.equal(
        output.features,
        expected,
    )

    assert torch.equal(
        output.lengths,
        torch.tensor(
            [2],
            dtype=torch.int64,
        ),
    )


def test_temporal_downsampler_gradient_flow():
    downsampler = TemporalDownsampler(
        feature_dim=FEATURE_DIM
    )

    features = torch.randn(
        2,
        32,
        FEATURE_DIM,
        requires_grad=True,
    )

    lengths = torch.tensor(
        [32, 25],
        dtype=torch.int64,
    )

    output = downsampler(
        features=features,
        lengths=lengths,
    )

    loss = output.features.sum()

    loss.backward()

    assert downsampler.conv1.weight.grad is not None
    assert downsampler.conv2.weight.grad is not None
    assert features.grad is not None


def test_temporal_downsampler_rejects_wrong_rank():
    downsampler = TemporalDownsampler(
        feature_dim=FEATURE_DIM
    )

    features = torch.zeros(
        10,
        FEATURE_DIM,
    )

    lengths = torch.tensor(
        [10],
        dtype=torch.int64,
    )

    try:
        downsampler(
            features=features,
            lengths=lengths,
        )
    except ValueError as exc:
        assert "Expected features shaped" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_temporal_downsampler_rejects_length_batch_mismatch():
    downsampler = TemporalDownsampler(
        feature_dim=FEATURE_DIM
    )

    features = torch.zeros(
        2,
        10,
        FEATURE_DIM,
    )

    lengths = torch.tensor(
        [10],
        dtype=torch.int64,
    )

    try:
        downsampler(
            features=features,
            lengths=lengths,
        )
    except ValueError as exc:
        assert "Batch dimension mismatch" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_temporal_downsampler_rejects_excessive_length():
    downsampler = TemporalDownsampler(
        feature_dim=FEATURE_DIM
    )

    features = torch.zeros(
        1,
        10,
        FEATURE_DIM,
    )

    lengths = torch.tensor(
        [11],
        dtype=torch.int64,
    )

    try:
        downsampler(
            features=features,
            lengths=lengths,
        )
    except ValueError as exc:
        assert "exceeds" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_input_projection_shape():
    projection = InputProjection(
        input_dim=40,
        d_model=64,
    )

    features = torch.randn(
        3,
        20,
        40,
    )

    valid_mask = torch.ones(
        3,
        20,
        dtype=torch.bool,
    )

    output = projection(
        features=features,
        valid_mask=valid_mask,
    )

    assert output.shape == (
        3,
        20,
        64,
    )


def test_input_projection_zeroes_padding():
    projection = InputProjection(
        input_dim=40,
        d_model=64,
    )

    features = torch.randn(
        2,
        5,
        40,
    )

    valid_mask = torch.tensor(
        [
            [True, True, True, True, True],
            [True, True, True, False, False],
        ],
        dtype=torch.bool,
    )

    output = projection(
        features=features,
        valid_mask=valid_mask,
    )

    assert torch.all(
        output[
            1,
            3:,
            :,
        ] == 0.0
    )


def test_input_projection_known_weights():
    projection = InputProjection(
        input_dim=2,
        d_model=2,
    )

    with torch.no_grad():
        projection.projection.weight.copy_(
            torch.tensor(
                [
                    [1.0, 0.0],
                    [0.0, 2.0],
                ]
            )
        )

        projection.projection.bias.zero_()

    features = torch.tensor(
        [
            [
                [3.0, 4.0],
                [5.0, 6.0],
            ]
        ]
    )

    valid_mask = torch.tensor(
        [
            [True, True]
        ],
        dtype=torch.bool,
    )

    output = projection(
        features=features,
        valid_mask=valid_mask,
    )

    expected = torch.tensor(
        [
            [
                [3.0, 8.0],
                [5.0, 12.0],
            ]
        ]
    )

    assert torch.equal(
        output,
        expected,
    )


def test_input_projection_gradient_flow():
    projection = InputProjection(
        input_dim=40,
        d_model=64,
    )

    features = torch.randn(
        2,
        10,
        40,
        requires_grad=True,
    )

    valid_mask = torch.ones(
        2,
        10,
        dtype=torch.bool,
    )

    output = projection(
        features=features,
        valid_mask=valid_mask,
    )

    loss = output.sum()

    loss.backward()

    assert (
        projection.projection.weight.grad
        is not None
    )

    assert features.grad is not None


def test_positional_encoding_preserves_shape():
    positional_encoding = (
        SinusoidalPositionalEncoding(
            d_model=64,
            max_length=20,
        )
    )

    features = torch.zeros(
        3,
        10,
        64,
    )

    valid_mask = torch.ones(
        3,
        10,
        dtype=torch.bool,
    )

    output = positional_encoding(
        features=features,
        valid_mask=valid_mask,
    )

    assert output.shape == (
        3,
        10,
        64,
    )


def test_positional_encoding_is_deterministic():
    positional_encoding = (
        SinusoidalPositionalEncoding(
            d_model=64,
            max_length=20,
        )
    )

    features = torch.randn(
        2,
        10,
        64,
    )

    valid_mask = torch.ones(
        2,
        10,
        dtype=torch.bool,
    )

    output1 = positional_encoding(
        features=features,
        valid_mask=valid_mask,
    )

    output2 = positional_encoding(
        features=features,
        valid_mask=valid_mask,
    )

    assert torch.equal(
        output1,
        output2,
    )


def test_positional_encoding_differs_by_position():
    positional_encoding = (
        SinusoidalPositionalEncoding(
            d_model=64,
            max_length=10,
        )
    )

    features = torch.zeros(
        1,
        3,
        64,
    )

    valid_mask = torch.ones(
        1,
        3,
        dtype=torch.bool,
    )

    output = positional_encoding(
        features=features,
        valid_mask=valid_mask,
    )

    assert not torch.equal(
        output[0, 0],
        output[0, 1],
    )

    assert not torch.equal(
        output[0, 1],
        output[0, 2],
    )


def test_positional_encoding_same_position_across_batch():
    positional_encoding = (
        SinusoidalPositionalEncoding(
            d_model=64,
            max_length=10,
        )
    )

    features = torch.zeros(
        2,
        4,
        64,
    )

    valid_mask = torch.ones(
        2,
        4,
        dtype=torch.bool,
    )

    output = positional_encoding(
        features=features,
        valid_mask=valid_mask,
    )

    assert torch.equal(
        output[0, 2],
        output[1, 2],
    )


def test_positional_encoding_zeroes_padding():
    positional_encoding = (
        SinusoidalPositionalEncoding(
            d_model=64,
            max_length=10,
        )
    )

    features = torch.zeros(
        2,
        5,
        64,
    )

    valid_mask = torch.tensor(
        [
            [True, True, True, True, True],
            [True, True, True, False, False],
        ],
        dtype=torch.bool,
    )

    output = positional_encoding(
        features=features,
        valid_mask=valid_mask,
    )

    assert torch.all(
        output[
            1,
            3:,
            :,
        ] == 0.0
    )


def test_positional_encoding_position_zero_values():
    positional_encoding = (
        SinusoidalPositionalEncoding(
            d_model=4,
            max_length=4,
        )
    )

    features = torch.zeros(
        1,
        1,
        4,
    )

    valid_mask = torch.ones(
        1,
        1,
        dtype=torch.bool,
    )

    output = positional_encoding(
        features=features,
        valid_mask=valid_mask,
    )

    expected = torch.tensor(
        [
            [
                [
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                ]
            ]
        ],
        dtype=torch.float32,
    )

    assert torch.equal(
        output,
        expected,
    )


def test_positional_encoding_is_not_trainable():
    positional_encoding = (
        SinusoidalPositionalEncoding(
            d_model=64,
            max_length=10,
        )
    )

    parameter_names = {
        name
        for name, _ in positional_encoding.named_parameters()
    }

    assert "positional_encoding" not in parameter_names


def test_positional_encoding_registered_as_buffer():
    positional_encoding = (
        SinusoidalPositionalEncoding(
            d_model=64,
            max_length=10,
        )
    )

    buffer_names = {
        name
        for name, _ in positional_encoding.named_buffers()
    }

    assert "positional_encoding" in buffer_names


def test_positional_encoding_rejects_too_long_sequence():
    positional_encoding = (
        SinusoidalPositionalEncoding(
            d_model=64,
            max_length=5,
        )
    )

    features = torch.zeros(
        1,
        6,
        64,
    )

    valid_mask = torch.ones(
        1,
        6,
        dtype=torch.bool,
    )

    try:
        positional_encoding(
            features=features,
            valid_mask=valid_mask,
        )
    except ValueError as exc:
        assert "exceeds" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_positional_encoding_rejects_wrong_model_width():
    positional_encoding = (
        SinusoidalPositionalEncoding(
            d_model=64,
            max_length=10,
        )
    )

    features = torch.zeros(
        1,
        5,
        63,
    )

    valid_mask = torch.ones(
        1,
        5,
        dtype=torch.bool,
    )

    try:
        positional_encoding(
            features=features,
            valid_mask=valid_mask,
        )
    except ValueError as exc:
        assert "Expected d_model" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_positional_encoding_rejects_non_boolean_mask():
    positional_encoding = (
        SinusoidalPositionalEncoding(
            d_model=64,
            max_length=10,
        )
    )

    features = torch.zeros(
        1,
        5,
        64,
    )

    valid_mask = torch.ones(
        1,
        5,
        dtype=torch.float32,
    )

    try:
        positional_encoding(
            features=features,
            valid_mask=valid_mask,
        )
    except ValueError as exc:
        assert "torch.bool" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_multi_head_self_attention_configuration():
    attention = MultiHeadSelfAttention(
        d_model=64,
        num_heads=4,
    )

    assert attention.d_model == 64
    assert attention.num_heads == 4
    assert attention.head_dim == 16


def test_multi_head_self_attention_preserves_shape():
    attention = MultiHeadSelfAttention(
        d_model=64,
        num_heads=4,
    )

    features = torch.randn(
        3,
        10,
        64,
    )

    valid_mask = torch.ones(
        3,
        10,
        dtype=torch.bool,
    )

    output = attention(
        features=features,
        valid_mask=valid_mask,
    )

    assert output.shape == (
        3,
        10,
        64,
    )


def test_multi_head_self_attention_zeroes_padded_queries():
    attention = MultiHeadSelfAttention(
        d_model=64,
        num_heads=4,
    )

    features = torch.randn(
        2,
        5,
        64,
    )

    valid_mask = torch.tensor(
        [
            [True, True, True, True, True],
            [True, True, True, False, False],
        ],
        dtype=torch.bool,
    )

    output = attention(
        features=features,
        valid_mask=valid_mask,
    )

    assert torch.all(
        output[
            1,
            3:,
            :,
        ] == 0.0
    )


def test_multi_head_self_attention_padded_values_do_not_affect_valid_output():
    torch.manual_seed(0)

    attention = MultiHeadSelfAttention(
        d_model=8,
        num_heads=2,
    )

    features1 = torch.randn(
        1,
        5,
        8,
    )

    features2 = features1.clone()

    # Positions 3 and 4 are padding.
    # Give them very different values in the second
    # tensor. They must not affect valid outputs.
    features2[
        0,
        3:,
        :,
    ] = 1000.0

    valid_mask = torch.tensor(
        [
            [
                True,
                True,
                True,
                False,
                False,
            ]
        ],
        dtype=torch.bool,
    )

    output1 = attention(
        features=features1,
        valid_mask=valid_mask,
    )

    output2 = attention(
        features=features2,
        valid_mask=valid_mask,
    )

    assert torch.allclose(
        output1[
            0,
            :3,
            :,
        ],
        output2[
            0,
            :3,
            :,
        ],
        atol=1e-6,
        rtol=1e-6,
    )


def test_multi_head_self_attention_known_values():
    attention = MultiHeadSelfAttention(
        d_model=2,
        num_heads=1,
    )

    with torch.no_grad():
        identity = torch.eye(
            2,
            dtype=torch.float32,
        )

        attention.query.weight.copy_(
            identity
        )
        attention.query.bias.zero_()

        attention.key.weight.copy_(
            identity
        )
        attention.key.bias.zero_()

        attention.value.weight.copy_(
            identity
        )
        attention.value.bias.zero_()

        attention.output_projection.weight.copy_(
            identity
        )
        attention.output_projection.bias.zero_()

    features = torch.tensor(
        [
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        ],
        dtype=torch.float32,
    )

    valid_mask = torch.tensor(
        [
            [
                True,
                True,
            ]
        ],
        dtype=torch.bool,
    )

    output = attention(
        features=features,
        valid_mask=valid_mask,
    )

    expected = torch.tensor(
        [
            [
                [
                    0.66976154,
                    0.33023846,
                ],
                [
                    0.33023846,
                    0.66976154,
                ],
            ]
        ],
        dtype=torch.float32,
    )

    assert torch.allclose(
        output,
        expected,
        atol=1e-6,
        rtol=1e-6,
    )


def test_multi_head_self_attention_single_valid_key():
    attention = MultiHeadSelfAttention(
        d_model=2,
        num_heads=1,
    )

    with torch.no_grad():
        identity = torch.eye(
            2,
            dtype=torch.float32,
        )

        attention.query.weight.copy_(
            identity
        )
        attention.query.bias.zero_()

        attention.key.weight.copy_(
            identity
        )
        attention.key.bias.zero_()

        attention.value.weight.copy_(
            identity
        )
        attention.value.bias.zero_()

        attention.output_projection.weight.copy_(
            identity
        )
        attention.output_projection.bias.zero_()

    features = torch.tensor(
        [
            [
                [2.0, 3.0],
                [100.0, 200.0],
            ]
        ],
        dtype=torch.float32,
    )

    valid_mask = torch.tensor(
        [
            [
                True,
                False,
            ]
        ],
        dtype=torch.bool,
    )

    output = attention(
        features=features,
        valid_mask=valid_mask,
    )

    expected = torch.tensor(
        [
            [
                [2.0, 3.0],
                [0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )

    assert torch.allclose(
        output,
        expected,
        atol=1e-6,
        rtol=1e-6,
    )


def test_multi_head_self_attention_gradient_flow():
    attention = MultiHeadSelfAttention(
        d_model=8,
        num_heads=2,
    )

    features = torch.randn(
        2,
        5,
        8,
        requires_grad=True,
    )

    valid_mask = torch.ones(
        2,
        5,
        dtype=torch.bool,
    )

    output = attention(
        features=features,
        valid_mask=valid_mask,
    )

    loss = output.sum()
    loss.backward()

    assert features.grad is not None

    assert attention.query.weight.grad is not None
    assert attention.key.weight.grad is not None
    assert attention.value.weight.grad is not None
    assert (
        attention.output_projection.weight.grad
        is not None
    )


def test_multi_head_self_attention_rejects_non_divisible_heads():
    try:
        MultiHeadSelfAttention(
            d_model=64,
            num_heads=3,
        )
    except ValueError as exc:
        assert "divisible" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_multi_head_self_attention_rejects_wrong_model_width():
    attention = MultiHeadSelfAttention(
        d_model=64,
        num_heads=4,
    )

    features = torch.zeros(
        1,
        5,
        63,
    )

    valid_mask = torch.ones(
        1,
        5,
        dtype=torch.bool,
    )

    try:
        attention(
            features=features,
            valid_mask=valid_mask,
        )
    except ValueError as exc:
        assert "Expected d_model" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_multi_head_self_attention_rejects_non_boolean_mask():
    attention = MultiHeadSelfAttention(
        d_model=64,
        num_heads=4,
    )

    features = torch.zeros(
        1,
        5,
        64,
    )

    valid_mask = torch.ones(
        1,
        5,
        dtype=torch.float32,
    )

    try:
        attention(
            features=features,
            valid_mask=valid_mask,
        )
    except ValueError as exc:
        assert "torch.bool" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_multi_head_self_attention_rejects_all_padding_sequence():
    attention = MultiHeadSelfAttention(
        d_model=64,
        num_heads=4,
    )

    features = torch.zeros(
        2,
        5,
        64,
    )

    valid_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [False, False, False, False, False],
        ],
        dtype=torch.bool,
    )

    try:
        attention(
            features=features,
            valid_mask=valid_mask,
        )
    except ValueError as exc:
        assert "at least one valid token" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )

def test_transformer_encoder_block_configuration():
    block = TransformerEncoderBlock(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
    )

    assert block.d_model == 64
    assert block.num_heads == 4
    assert block.ffn_dim == 128


def test_transformer_encoder_block_preserves_shape():
    block = TransformerEncoderBlock(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
    )

    features = torch.randn(
        3,
        10,
        64,
    )

    valid_mask = torch.ones(
        3,
        10,
        dtype=torch.bool,
    )

    output = block(
        features=features,
        valid_mask=valid_mask,
    )

    assert output.shape == (
        3,
        10,
        64,
    )


def test_transformer_encoder_block_zeroes_padding():
    block = TransformerEncoderBlock(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
    )

    features = torch.randn(
        2,
        5,
        64,
    )

    valid_mask = torch.tensor(
        [
            [True, True, True, True, True],
            [True, True, True, False, False],
        ],
        dtype=torch.bool,
    )

    output = block(
        features=features,
        valid_mask=valid_mask,
    )

    assert torch.all(
        output[
            1,
            3:,
            :,
        ] == 0.0
    )


def test_transformer_encoder_block_padded_values_do_not_affect_valid_output():
    torch.manual_seed(0)

    block = TransformerEncoderBlock(
        d_model=8,
        num_heads=2,
        ffn_dim=16,
    )

    features1 = torch.randn(
        1,
        5,
        8,
    )

    features2 = features1.clone()

    features2[
        0,
        3:,
        :,
    ] = 1000.0

    valid_mask = torch.tensor(
        [
            [
                True,
                True,
                True,
                False,
                False,
            ]
        ],
        dtype=torch.bool,
    )

    output1 = block(
        features=features1,
        valid_mask=valid_mask,
    )

    output2 = block(
        features=features2,
        valid_mask=valid_mask,
    )

    assert torch.allclose(
        output1[
            0,
            :3,
            :,
        ],
        output2[
            0,
            :3,
            :,
        ],
        atol=1e-6,
        rtol=1e-6,
    )


def test_transformer_encoder_block_residual_identity_when_sublayers_zero():
    block = TransformerEncoderBlock(
        d_model=4,
        num_heads=1,
        ffn_dim=8,
    )

    with torch.no_grad():
        block.self_attention.query.weight.zero_()
        block.self_attention.query.bias.zero_()

        block.self_attention.key.weight.zero_()
        block.self_attention.key.bias.zero_()

        block.self_attention.value.weight.zero_()
        block.self_attention.value.bias.zero_()

        block.self_attention.output_projection.weight.zero_()
        block.self_attention.output_projection.bias.zero_()

        block.ffn_linear1.weight.zero_()
        block.ffn_linear1.bias.zero_()

        block.ffn_linear2.weight.zero_()
        block.ffn_linear2.bias.zero_()

    features = torch.tensor(
        [
            [
                [1.0, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
            ]
        ],
        dtype=torch.float32,
    )

    valid_mask = torch.tensor(
        [
            [True, True]
        ],
        dtype=torch.bool,
    )

    output = block(
        features=features,
        valid_mask=valid_mask,
    )

    assert torch.equal(
        output,
        features,
    )


def test_transformer_encoder_block_ffn_operates_per_token():
    block = TransformerEncoderBlock(
        d_model=2,
        num_heads=1,
        ffn_dim=2,
    )

    with torch.no_grad():
        # Disable attention contribution so only the
        # feed-forward residual path changes the input.
        block.self_attention.query.weight.zero_()
        block.self_attention.query.bias.zero_()

        block.self_attention.key.weight.zero_()
        block.self_attention.key.bias.zero_()

        block.self_attention.value.weight.zero_()
        block.self_attention.value.bias.zero_()

        block.self_attention.output_projection.weight.zero_()
        block.self_attention.output_projection.bias.zero_()

        # Make FFN deterministic.
        block.ffn_linear1.weight.copy_(
            torch.eye(2)
        )
        block.ffn_linear1.bias.zero_()

        block.ffn_linear2.weight.copy_(
            torch.eye(2)
        )
        block.ffn_linear2.bias.zero_()

    features1 = torch.tensor(
        [
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        ],
        dtype=torch.float32,
    )

    features2 = features1.clone()

    # Change only token 1.
    features2[
        0,
        1,
        :,
    ] = torch.tensor(
        [10.0, -10.0]
    )

    valid_mask = torch.tensor(
        [
            [True, True]
        ],
        dtype=torch.bool,
    )

    output1 = block(
        features=features1,
        valid_mask=valid_mask,
    )

    output2 = block(
        features=features2,
        valid_mask=valid_mask,
    )

    # With attention disabled, changing token 1 must not
    # change token 0 through the feed-forward network.
    assert torch.allclose(
        output1[
            0,
            0,
            :,
        ],
        output2[
            0,
            0,
            :,
        ],
        atol=1e-6,
        rtol=1e-6,
    )


def test_transformer_encoder_block_gradient_flow():
    block = TransformerEncoderBlock(
        d_model=8,
        num_heads=2,
        ffn_dim=16,
    )

    features = torch.randn(
        2,
        5,
        8,
        requires_grad=True,
    )

    valid_mask = torch.ones(
        2,
        5,
        dtype=torch.bool,
    )

    output = block(
        features=features,
        valid_mask=valid_mask,
    )

    loss = output.sum()
    loss.backward()

    assert features.grad is not None

    assert (
        block.attention_norm.weight.grad
        is not None
    )

    assert (
        block.self_attention.query.weight.grad
        is not None
    )

    assert (
        block.self_attention.key.weight.grad
        is not None
    )

    assert (
        block.self_attention.value.weight.grad
        is not None
    )

    assert (
        block.self_attention.output_projection.weight.grad
        is not None
    )

    assert (
        block.ffn_norm.weight.grad
        is not None
    )

    assert (
        block.ffn_linear1.weight.grad
        is not None
    )

    assert (
        block.ffn_linear2.weight.grad
        is not None
    )


def test_transformer_encoder_block_rejects_wrong_model_width():
    block = TransformerEncoderBlock(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
    )

    features = torch.zeros(
        1,
        5,
        63,
    )

    valid_mask = torch.ones(
        1,
        5,
        dtype=torch.bool,
    )

    try:
        block(
            features=features,
            valid_mask=valid_mask,
        )
    except ValueError as exc:
        assert "Expected d_model" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_transformer_encoder_block_rejects_non_boolean_mask():
    block = TransformerEncoderBlock(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
    )

    features = torch.zeros(
        1,
        5,
        64,
    )

    valid_mask = torch.ones(
        1,
        5,
        dtype=torch.float32,
    )

    try:
        block(
            features=features,
            valid_mask=valid_mask,
        )
    except ValueError as exc:
        assert "torch.bool" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_transformer_encoder_block_rejects_all_padding_sequence():
    block = TransformerEncoderBlock(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
    )

    features = torch.zeros(
        2,
        5,
        64,
    )

    valid_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [False, False, False, False, False],
        ],
        dtype=torch.bool,
    )

    try:
        block(
            features=features,
            valid_mask=valid_mask,
        )
    except ValueError as exc:
        assert "at least one valid token" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_transformer_encoder_configuration():
    encoder = TransformerEncoder(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
    )

    assert encoder.d_model == 64
    assert encoder.num_heads == 4
    assert encoder.ffn_dim == 128
    assert encoder.num_layers == 2
    assert len(encoder.layers) == 2


def test_transformer_encoder_preserves_shape():
    encoder = TransformerEncoder(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
    )

    features = torch.randn(
        3,
        10,
        64,
    )

    valid_mask = torch.ones(
        3,
        10,
        dtype=torch.bool,
    )

    output = encoder(
        features=features,
        valid_mask=valid_mask,
    )

    assert output.shape == (
        3,
        10,
        64,
    )


def test_transformer_encoder_zeroes_padding():
    encoder = TransformerEncoder(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
    )

    features = torch.randn(
        2,
        5,
        64,
    )

    valid_mask = torch.tensor(
        [
            [True, True, True, True, True],
            [True, True, True, False, False],
        ],
        dtype=torch.bool,
    )

    output = encoder(
        features=features,
        valid_mask=valid_mask,
    )

    assert torch.all(
        output[
            1,
            3:,
            :,
        ] == 0.0
    )


def test_transformer_encoder_padded_values_do_not_affect_valid_output():
    torch.manual_seed(0)

    encoder = TransformerEncoder(
        d_model=8,
        num_heads=2,
        ffn_dim=16,
        num_layers=2,
    )

    features1 = torch.randn(
        1,
        5,
        8,
    )

    features2 = features1.clone()

    features2[
        0,
        3:,
        :,
    ] = 1000.0

    valid_mask = torch.tensor(
        [
            [
                True,
                True,
                True,
                False,
                False,
            ]
        ],
        dtype=torch.bool,
    )

    output1 = encoder(
        features=features1,
        valid_mask=valid_mask,
    )

    output2 = encoder(
        features=features2,
        valid_mask=valid_mask,
    )

    assert torch.allclose(
        output1[
            0,
            :3,
            :,
        ],
        output2[
            0,
            :3,
            :,
        ],
        atol=1e-6,
        rtol=1e-6,
    )


def test_transformer_encoder_layers_have_independent_parameters():
    encoder = TransformerEncoder(
        d_model=8,
        num_heads=2,
        ffn_dim=16,
        num_layers=2,
    )

    layer0 = encoder.layers[0]
    layer1 = encoder.layers[1]

    assert (
        layer0.self_attention.query.weight
        is not
        layer1.self_attention.query.weight
    )

    assert (
        layer0.ffn_linear1.weight
        is not
        layer1.ffn_linear1.weight
    )

    assert (
        layer0.attention_norm.weight
        is not
        layer1.attention_norm.weight
    )


def test_transformer_encoder_residual_identity_when_all_sublayers_zero():
    encoder = TransformerEncoder(
        d_model=4,
        num_heads=1,
        ffn_dim=8,
        num_layers=2,
    )

    with torch.no_grad():
        for layer in encoder.layers:
            layer.self_attention.query.weight.zero_()
            layer.self_attention.query.bias.zero_()

            layer.self_attention.key.weight.zero_()
            layer.self_attention.key.bias.zero_()

            layer.self_attention.value.weight.zero_()
            layer.self_attention.value.bias.zero_()

            layer.self_attention.output_projection.weight.zero_()
            layer.self_attention.output_projection.bias.zero_()

            layer.ffn_linear1.weight.zero_()
            layer.ffn_linear1.bias.zero_()

            layer.ffn_linear2.weight.zero_()
            layer.ffn_linear2.bias.zero_()

    features = torch.tensor(
        [
            [
                [1.0, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
            ]
        ],
        dtype=torch.float32,
    )

    valid_mask = torch.tensor(
        [
            [True, True]
        ],
        dtype=torch.bool,
    )

    output = encoder(
        features=features,
        valid_mask=valid_mask,
    )

    assert torch.equal(
        output,
        features,
    )


def test_transformer_encoder_gradient_flow_through_all_layers():
    encoder = TransformerEncoder(
        d_model=8,
        num_heads=2,
        ffn_dim=16,
        num_layers=2,
    )

    features = torch.randn(
        2,
        5,
        8,
        requires_grad=True,
    )

    valid_mask = torch.ones(
        2,
        5,
        dtype=torch.bool,
    )

    output = encoder(
        features=features,
        valid_mask=valid_mask,
    )

    loss = output.sum()
    loss.backward()

    assert features.grad is not None

    for layer in encoder.layers:
        assert (
            layer.attention_norm.weight.grad
            is not None
        )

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
            layer.ffn_norm.weight.grad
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


def test_transformer_encoder_rejects_zero_layers():
    try:
        TransformerEncoder(
            d_model=64,
            num_heads=4,
            ffn_dim=128,
            num_layers=0,
        )
    except ValueError as exc:
        assert "num_layers" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_transformer_encoder_rejects_wrong_model_width():
    encoder = TransformerEncoder(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
    )

    features = torch.zeros(
        1,
        5,
        63,
    )

    valid_mask = torch.ones(
        1,
        5,
        dtype=torch.bool,
    )

    try:
        encoder(
            features=features,
            valid_mask=valid_mask,
        )
    except ValueError as exc:
        assert "Expected d_model" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_transformer_encoder_rejects_non_boolean_mask():
    encoder = TransformerEncoder(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
    )

    features = torch.zeros(
        1,
        5,
        64,
    )

    valid_mask = torch.ones(
        1,
        5,
        dtype=torch.float32,
    )

    try:
        encoder(
            features=features,
            valid_mask=valid_mask,
        )
    except ValueError as exc:
        assert "torch.bool" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_transformer_encoder_rejects_all_padding_sequence():
    encoder = TransformerEncoder(
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
    )

    features = torch.zeros(
        2,
        5,
        64,
    )

    valid_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [False, False, False, False, False],
        ],
        dtype=torch.bool,
    )

    try:
        encoder(
            features=features,
            valid_mask=valid_mask,
        )
    except ValueError as exc:
        assert "at least one valid token" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_masked_mean_pooling_configuration():
    pooling = MaskedMeanPooling(
        d_model=64,
    )

    assert pooling.d_model == 64


def test_masked_mean_pooling_output_shape():
    pooling = MaskedMeanPooling(
        d_model=64,
    )

    features = torch.randn(
        3,
        10,
        64,
    )

    valid_mask = torch.ones(
        3,
        10,
        dtype=torch.bool,
    )

    output = pooling(
        features=features,
        valid_mask=valid_mask,
    )

    assert output.shape == (
        3,
        64,
    )


def test_masked_mean_pooling_known_values():
    pooling = MaskedMeanPooling(
        d_model=2,
    )

    features = torch.tensor(
        [
            [
                [1.0, 2.0],
                [3.0, 4.0],
                [5.0, 6.0],
            ]
        ],
        dtype=torch.float32,
    )

    valid_mask = torch.tensor(
        [
            [
                True,
                True,
                True,
            ]
        ],
        dtype=torch.bool,
    )

    output = pooling(
        features=features,
        valid_mask=valid_mask,
    )

    expected = torch.tensor(
        [
            [3.0, 4.0]
        ],
        dtype=torch.float32,
    )

    assert torch.equal(
        output,
        expected,
    )


def test_masked_mean_pooling_ignores_padding():
    pooling = MaskedMeanPooling(
        d_model=2,
    )

    features = torch.tensor(
        [
            [
                [2.0, 4.0],
                [4.0, 8.0],
                [1000.0, 2000.0],
                [-1000.0, -2000.0],
            ]
        ],
        dtype=torch.float32,
    )

    valid_mask = torch.tensor(
        [
            [
                True,
                True,
                False,
                False,
            ]
        ],
        dtype=torch.bool,
    )

    output = pooling(
        features=features,
        valid_mask=valid_mask,
    )

    expected = torch.tensor(
        [
            [3.0, 6.0]
        ],
        dtype=torch.float32,
    )

    assert torch.equal(
        output,
        expected,
    )


def test_masked_mean_pooling_padding_values_do_not_affect_output():
    pooling = MaskedMeanPooling(
        d_model=4,
    )

    features1 = torch.randn(
        1,
        5,
        4,
    )

    features2 = features1.clone()

    features2[
        0,
        3:,
        :,
    ] = 1000.0

    valid_mask = torch.tensor(
        [
            [
                True,
                True,
                True,
                False,
                False,
            ]
        ],
        dtype=torch.bool,
    )

    output1 = pooling(
        features=features1,
        valid_mask=valid_mask,
    )

    output2 = pooling(
        features=features2,
        valid_mask=valid_mask,
    )

    assert torch.equal(
        output1,
        output2,
    )


def test_masked_mean_pooling_single_valid_token():
    pooling = MaskedMeanPooling(
        d_model=3,
    )

    features = torch.tensor(
        [
            [
                [1.0, 2.0, 3.0],
                [10.0, 20.0, 30.0],
                [40.0, 50.0, 60.0],
            ]
        ],
        dtype=torch.float32,
    )

    valid_mask = torch.tensor(
        [
            [
                True,
                False,
                False,
            ]
        ],
        dtype=torch.bool,
    )

    output = pooling(
        features=features,
        valid_mask=valid_mask,
    )

    expected = torch.tensor(
        [
            [1.0, 2.0, 3.0]
        ],
        dtype=torch.float32,
    )

    assert torch.equal(
        output,
        expected,
    )


def test_masked_mean_pooling_handles_different_lengths_in_batch():
    pooling = MaskedMeanPooling(
        d_model=2,
    )

    features = torch.tensor(
        [
            [
                [1.0, 1.0],
                [3.0, 3.0],
                [5.0, 5.0],
            ],
            [
                [2.0, 4.0],
                [4.0, 8.0],
                [100.0, 200.0],
            ],
        ],
        dtype=torch.float32,
    )

    valid_mask = torch.tensor(
        [
            [
                True,
                True,
                True,
            ],
            [
                True,
                True,
                False,
            ],
        ],
        dtype=torch.bool,
    )

    output = pooling(
        features=features,
        valid_mask=valid_mask,
    )

    expected = torch.tensor(
        [
            [3.0, 3.0],
            [3.0, 6.0],
        ],
        dtype=torch.float32,
    )

    assert torch.equal(
        output,
        expected,
    )


def test_masked_mean_pooling_gradient_flow():
    pooling = MaskedMeanPooling(
        d_model=4,
    )

    features = torch.randn(
        2,
        5,
        4,
        requires_grad=True,
    )

    valid_mask = torch.tensor(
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
    )

    output = pooling(
        features=features,
        valid_mask=valid_mask,
    )

    loss = output.sum()
    loss.backward()

    assert features.grad is not None

    assert torch.all(
        features.grad[
            1,
            3:,
            :,
        ] == 0.0
    )


def test_masked_mean_pooling_rejects_wrong_model_width():
    pooling = MaskedMeanPooling(
        d_model=64,
    )

    features = torch.zeros(
        1,
        5,
        63,
    )

    valid_mask = torch.ones(
        1,
        5,
        dtype=torch.bool,
    )

    try:
        pooling(
            features=features,
            valid_mask=valid_mask,
        )
    except ValueError as exc:
        assert "Expected d_model" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_masked_mean_pooling_rejects_non_boolean_mask():
    pooling = MaskedMeanPooling(
        d_model=64,
    )

    features = torch.zeros(
        1,
        5,
        64,
    )

    valid_mask = torch.ones(
        1,
        5,
        dtype=torch.float32,
    )

    try:
        pooling(
            features=features,
            valid_mask=valid_mask,
        )
    except ValueError as exc:
        assert "torch.bool" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_masked_mean_pooling_rejects_all_padding_sequence():
    pooling = MaskedMeanPooling(
        d_model=64,
    )

    features = torch.zeros(
        2,
        5,
        64,
    )

    valid_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [False, False, False, False, False],
        ],
        dtype=torch.bool,
    )

    try:
        pooling(
            features=features,
            valid_mask=valid_mask,
        )
    except ValueError as exc:
        assert "at least one valid token" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_output_heads_configuration():
    heads = OutputHeads(
        d_model=64,
    )

    assert heads.d_model == 64

    assert heads.intent_head.out_features == 11
    assert heads.channel_head.out_features == 4
    assert heads.gain_db_head.out_features == 9
    assert heads.direction_head.out_features == 2
    assert heads.amount_db_head.out_features == 4
    assert heads.filter_type_head.out_features == 2
    assert heads.cutoff_hz_head.out_features == 7
    assert heads.feature_head.out_features == 3
    assert heads.threshold_db_head.out_features == 5
    assert heads.power_mode_head.out_features == 3
    assert heads.query_target_head.out_features == 5
    assert heads.reset_scope_head.out_features == 3


def test_output_heads_returns_expected_type():
    heads = OutputHeads(
        d_model=64,
    )

    features = torch.randn(
        2,
        64,
    )

    output = heads(
        features=features,
    )

    assert isinstance(
        output,
        SpeechToIntentOutput,
    )


def test_output_heads_output_shapes():
    heads = OutputHeads(
        d_model=64,
    )

    features = torch.randn(
        3,
        64,
    )

    output = heads(
        features=features,
    )

    assert output.intent.shape == (
        3,
        11,
    )

    assert output.channel.shape == (
        3,
        4,
    )

    assert output.gain_db.shape == (
        3,
        9,
    )

    assert output.direction.shape == (
        3,
        2,
    )

    assert output.amount_db.shape == (
        3,
        4,
    )

    assert output.filter_type.shape == (
        3,
        2,
    )

    assert output.cutoff_hz.shape == (
        3,
        7,
    )

    assert output.feature.shape == (
        3,
        3,
    )

    assert output.threshold_db.shape == (
        3,
        5,
    )

    assert output.power_mode.shape == (
        3,
        3,
    )

    assert output.query_target.shape == (
        3,
        5,
    )

    assert output.reset_scope.shape == (
        3,
        3,
    )


def test_output_heads_use_independent_parameters():
    heads = OutputHeads(
        d_model=64,
    )

    assert (
        heads.intent_head.weight
        is not
        heads.channel_head.weight
    )

    assert (
        heads.channel_head.weight
        is not
        heads.gain_db_head.weight
    )

    assert (
        heads.feature_head.weight
        is not
        heads.power_mode_head.weight
    )

    assert (
        heads.query_target_head.weight
        is not
        heads.reset_scope_head.weight
    )


def test_output_heads_known_values():
    heads = OutputHeads(
        d_model=2,
    )

    with torch.no_grad():
        heads.intent_head.weight.zero_()
        heads.intent_head.bias.zero_()

        heads.intent_head.weight[
            0
        ] = torch.tensor(
            [1.0, 2.0]
        )

        heads.intent_head.weight[
            1
        ] = torch.tensor(
            [3.0, 4.0]
        )

        heads.intent_head.bias[
            0
        ] = 0.5

        heads.intent_head.bias[
            1
        ] = -0.5

    features = torch.tensor(
        [
            [2.0, 3.0]
        ],
        dtype=torch.float32,
    )

    output = heads(
        features=features,
    )

    expected_intent_0 = (
        2.0 * 1.0
        + 3.0 * 2.0
        + 0.5
    )

    expected_intent_1 = (
        2.0 * 3.0
        + 3.0 * 4.0
        - 0.5
    )

    assert torch.isclose(
        output.intent[
            0,
            0,
        ],
        torch.tensor(
            expected_intent_0
        ),
    )

    assert torch.isclose(
        output.intent[
            0,
            1,
        ],
        torch.tensor(
            expected_intent_1
        ),
    )


def test_output_heads_gradient_flow():
    heads = OutputHeads(
        d_model=8,
    )

    features = torch.randn(
        2,
        8,
        requires_grad=True,
    )

    output = heads(
        features=features,
    )

    loss = (
        output.intent.sum()
        + output.channel.sum()
        + output.gain_db.sum()
        + output.direction.sum()
        + output.amount_db.sum()
        + output.filter_type.sum()
        + output.cutoff_hz.sum()
        + output.feature.sum()
        + output.threshold_db.sum()
        + output.power_mode.sum()
        + output.query_target.sum()
        + output.reset_scope.sum()
    )

    loss.backward()

    assert features.grad is not None

    assert (
        heads.intent_head.weight.grad
        is not None
    )

    assert (
        heads.channel_head.weight.grad
        is not None
    )

    assert (
        heads.gain_db_head.weight.grad
        is not None
    )

    assert (
        heads.direction_head.weight.grad
        is not None
    )

    assert (
        heads.amount_db_head.weight.grad
        is not None
    )

    assert (
        heads.filter_type_head.weight.grad
        is not None
    )

    assert (
        heads.cutoff_hz_head.weight.grad
        is not None
    )

    assert (
        heads.feature_head.weight.grad
        is not None
    )

    assert (
        heads.threshold_db_head.weight.grad
        is not None
    )

    assert (
        heads.power_mode_head.weight.grad
        is not None
    )

    assert (
        heads.query_target_head.weight.grad
        is not None
    )

    assert (
        heads.reset_scope_head.weight.grad
        is not None
    )


def test_output_heads_rejects_non_2d_input():
    heads = OutputHeads(
        d_model=64,
    )

    features = torch.zeros(
        1,
        5,
        64,
    )

    try:
        heads(
            features=features,
        )
    except ValueError as exc:
        assert "Expected features shaped" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_output_heads_rejects_wrong_model_width():
    heads = OutputHeads(
        d_model=64,
    )

    features = torch.zeros(
        2,
        63,
    )

    try:
        heads(
            features=features,
        )
    except ValueError as exc:
        assert "Expected d_model" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_output_heads_rejects_invalid_model_width():
    try:
        OutputHeads(
            d_model=0,
        )
    except ValueError as exc:
        assert "d_model" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_speech_to_intent_transformer_configuration():
    model = SpeechToIntentTransformer(
        feature_dim=40,
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        max_position_length=162,
    )

    assert model.feature_dim == 40
    assert model.d_model == 64
    assert model.num_heads == 4
    assert model.ffn_dim == 128
    assert model.num_layers == 2
    assert model.max_position_length == 162


def test_speech_to_intent_transformer_output_shapes():
    model = SpeechToIntentTransformer(
        feature_dim=40,
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        max_position_length=162,
    )

    features = torch.randn(
        3,
        20,
        40,
    )

    lengths = torch.tensor(
        [
            20,
            15,
            11,
        ],
        dtype=torch.int64,
    )

    valid_mask = lengths_to_valid_mask(
        lengths=lengths,
        max_length=20,
    )

    output = model(
        features=features,
        lengths=lengths,
        valid_mask=valid_mask,
    )

    assert output.intent.shape == (
        3,
        11,
    )

    assert output.channel.shape == (
        3,
        4,
    )

    assert output.gain_db.shape == (
        3,
        9,
    )

    assert output.direction.shape == (
        3,
        2,
    )

    assert output.amount_db.shape == (
        3,
        4,
    )

    assert output.filter_type.shape == (
        3,
        2,
    )

    assert output.cutoff_hz.shape == (
        3,
        7,
    )

    assert output.feature.shape == (
        3,
        3,
    )

    assert output.threshold_db.shape == (
        3,
        5,
    )

    assert output.power_mode.shape == (
        3,
        3,
    )

    assert output.query_target.shape == (
        3,
        5,
    )

    assert output.reset_scope.shape == (
        3,
        3,
    )


def test_speech_to_intent_transformer_handles_variable_lengths():
    model = SpeechToIntentTransformer(
        feature_dim=40,
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        max_position_length=162,
    )

    features = torch.randn(
        2,
        17,
        40,
    )

    lengths = torch.tensor(
        [
            17,
            9,
        ],
        dtype=torch.int64,
    )

    valid_mask = lengths_to_valid_mask(
        lengths=lengths,
        max_length=17,
    )

    output = model(
        features=features,
        lengths=lengths,
        valid_mask=valid_mask,
    )

    assert output.intent.shape == (
        2,
        11,
    )


def test_speech_to_intent_transformer_padding_values_do_not_affect_output():
    torch.manual_seed(0)

    model = SpeechToIntentTransformer(
        feature_dim=40,
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        max_position_length=162,
    )

    features1 = torch.randn(
        1,
        12,
        40,
    )

    features2 = features1.clone()

    lengths = torch.tensor(
        [
            8,
        ],
        dtype=torch.int64,
    )

    valid_mask = lengths_to_valid_mask(
        lengths=lengths,
        max_length=12,
    )

    features2[
        0,
        8:,
        :,
    ] = 1000.0

    output1 = model(
        features=features1,
        lengths=lengths,
        valid_mask=valid_mask,
    )

    output2 = model(
        features=features2,
        lengths=lengths,
        valid_mask=valid_mask,
    )

    assert torch.allclose(
        output1.intent,
        output2.intent,
        atol=1e-6,
        rtol=1e-6,
    )

    assert torch.allclose(
        output1.channel,
        output2.channel,
        atol=1e-6,
        rtol=1e-6,
    )

    assert torch.allclose(
        output1.gain_db,
        output2.gain_db,
        atol=1e-6,
        rtol=1e-6,
    )

    assert torch.allclose(
        output1.direction,
        output2.direction,
        atol=1e-6,
        rtol=1e-6,
    )

    assert torch.allclose(
        output1.amount_db,
        output2.amount_db,
        atol=1e-6,
        rtol=1e-6,
    )

    assert torch.allclose(
        output1.filter_type,
        output2.filter_type,
        atol=1e-6,
        rtol=1e-6,
    )

    assert torch.allclose(
        output1.cutoff_hz,
        output2.cutoff_hz,
        atol=1e-6,
        rtol=1e-6,
    )

    assert torch.allclose(
        output1.feature,
        output2.feature,
        atol=1e-6,
        rtol=1e-6,
    )

    assert torch.allclose(
        output1.threshold_db,
        output2.threshold_db,
        atol=1e-6,
        rtol=1e-6,
    )

    assert torch.allclose(
        output1.power_mode,
        output2.power_mode,
        atol=1e-6,
        rtol=1e-6,
    )

    assert torch.allclose(
        output1.query_target,
        output2.query_target,
        atol=1e-6,
        rtol=1e-6,
    )

    assert torch.allclose(
        output1.reset_scope,
        output2.reset_scope,
        atol=1e-6,
        rtol=1e-6,
    )


def test_speech_to_intent_transformer_gradient_flow():
    model = SpeechToIntentTransformer(
        feature_dim=40,
        d_model=64,
        num_heads=4,
        ffn_dim=128,
        num_layers=2,
        max_position_length=162,
    )

    features = torch.randn(
        2,
        16,
        40,
        requires_grad=True,
    )

    lengths = torch.tensor(
        [
            16,
            12,
        ],
        dtype=torch.int64,
    )

    valid_mask = lengths_to_valid_mask(
        lengths=lengths,
        max_length=16,
    )

    output = model(
        features=features,
        lengths=lengths,
        valid_mask=valid_mask,
    )

    loss = (
        output.intent.sum()
        + output.channel.sum()
        + output.gain_db.sum()
        + output.direction.sum()
        + output.amount_db.sum()
        + output.filter_type.sum()
        + output.cutoff_hz.sum()
        + output.feature.sum()
        + output.threshold_db.sum()
        + output.power_mode.sum()
        + output.query_target.sum()
        + output.reset_scope.sum()
    )

    loss.backward()

    assert features.grad is not None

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

    assert (
        model.output_heads.reset_scope_head.weight.grad
        is not None
    )


def test_speech_to_intent_transformer_rejects_mask_length_mismatch():
    model = SpeechToIntentTransformer()

    features = torch.randn(
        1,
        10,
        40,
    )

    lengths = torch.tensor(
        [
            6,
        ],
        dtype=torch.int64,
    )

    valid_mask = torch.tensor(
        [
            [
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                False,
                False,
                False,
            ]
        ],
        dtype=torch.bool,
    )

    with pytest.raises(
        ValueError,
        match="valid_mask does not match lengths",
    ):
        model(
            features=features,
            lengths=lengths,
            valid_mask=valid_mask,
        )


def test_speech_to_intent_transformer_rejects_wrong_feature_width():
    model = SpeechToIntentTransformer()

    features = torch.randn(
        1,
        10,
        39,
    )

    lengths = torch.tensor(
        [
            10,
        ],
        dtype=torch.int64,
    )

    valid_mask = torch.ones(
        1,
        10,
        dtype=torch.bool,
    )

    with pytest.raises(
        ValueError,
        match="Expected feature_dim",
    ):
        model(
            features=features,
            lengths=lengths,
            valid_mask=valid_mask,
        )


def test_speech_to_intent_transformer_rejects_non_int64_lengths():
    model = SpeechToIntentTransformer()

    features = torch.randn(
        1,
        10,
        40,
    )

    lengths = torch.tensor(
        [
            10.0,
        ],
        dtype=torch.float32,
    )

    valid_mask = torch.ones(
        1,
        10,
        dtype=torch.bool,
    )

    with pytest.raises(
        ValueError,
        match="torch.int64",
    ):
        model(
            features=features,
            lengths=lengths,
            valid_mask=valid_mask,
        )