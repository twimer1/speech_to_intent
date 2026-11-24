# Model Design

## 1. Purpose

This document defines the model-side architecture for the `speech_to_intent` project.

The audio preprocessing pipeline is defined separately in:

```text
docs/audio_preprocessing.md
```

That preprocessing pipeline ends with a normalized log-Mel feature tensor shaped:

```text
[40, time_frames]
```

This document begins at that boundary and defines how normalized log-Mel features are converted into structured intent and parameter predictions.

The initial model will be implemented in PyTorch and will serve as the FP32 reference model for later export, quantization, and embedded deployment work.

This document is intended to be a living design specification and should be updated as model decisions are finalized.

---

## 2. Model Input Contract

The canonical audio frontend produces normalized log-Mel features with shape:

```text
[40, time_frames]
```

The model-facing representation will use:

```text
[batch, time_frames, 40]
```

where:

- `batch` is the number of utterances in the batch,
- `time_frames` varies with utterance duration before padding,
- `40` is the number of normalized Mel features per frame.

The preprocessing implementation remains responsible for producing the normalized log-Mel values.

The model/input pipeline is responsible for:

- batching,
- padding,
- masks,
- temporal downsampling,
- projection into the transformer embedding dimension,
- positional information.

The model must not recompute the audio frontend internally for V1.

---

## 3. Variable-Length Input Handling

Speech utterances have variable duration.

The V1 speech dataset contains clips from approximately 1.5 seconds to 6.4 seconds, with a hard maximum of 6.5 seconds.

Using the V1 frontend parameters:

```text
win_length = 400
hop_length = 160
```

the maximum number of complete frontend frames for a 6.5-second waveform is:

```text
floor((104000 - 400) / 160) + 1
= 648 frames
```

Therefore, unpadded model inputs may contain up to:

```text
648 time frames
```

Variable-length handling has now been implemented for the transformer input path.

Each individual normalized log-Mel sample is presented to the model-input layer as:

```text
[time, 40]
```

where `time` is the number of valid frames for that utterance.

Several complete utterances may then be combined into one training or evaluation batch.

For each batch, the input layer produces:

```text
features:
    [batch, max_time, 40]

lengths:
    [batch]

valid_mask:
    [batch, max_time]
```

The `lengths` tensor records the number of real frames in each utterance.

The canonical validity-mask convention is:

```text
True  = valid frame
False = padding
```

Both `lengths` and `valid_mask` are retained because they serve different purposes:

- `valid_mask` provides direct masking information for later sequence operations.
- `lengths` provides a convenient numerical representation for propagating sequence lengths through temporal downsampling.

The implementation is located in:

```text
src/speech_to_intent/models/transformer/model_input.py
```

The model-input path has been tested using both synthetic tensors and real normalized log-Mel outputs from the audio frontend.

---

## 4. Padding Strategy

V1 training uses dynamic per-batch padding.

Each batch is padded only to the longest utterance in that batch rather than to the global 648-frame V1 maximum.

For example:

```text
sample A: 275 frames
sample B: 320 frames
sample C: 410 frames
```

produces:

```text
features:
[3, 410, 40]

lengths:
[275, 320, 410]
```

The shorter sequences are padded to 410 frames.

Padding is applied after normalized log-Mel preprocessing.

The selected padding value is:

```text
0.0
```

Because the features have already been normalized, zero is a numerically convenient padding value. However, correctness does not depend on zero being semantically neutral.

The validity mask is the authoritative mechanism that identifies which positions are real and which are padding.

The canonical convention is:

```text
True  = valid
False = padded
```

The implementation explicitly verifies that:

- padding values are zero,
- valid values are preserved,
- input ordering is preserved,
- single-sample batches work,
- mixed sequence lengths work,
- invalid input dimensions are rejected,
- zero-length samples are rejected,
- incompatible data types are rejected.

For future embedded inference, a fixed-size input buffer may eventually be preferable if required by the selected runtime or accelerator.

That deployment decision is intentionally separate from the dynamic-padding strategy used during model development and training.

---

## 5. Attention Masking

The transformer must distinguish valid time steps from padded time steps.

The transformer input pipeline uses the canonical validity-mask convention:

```text
valid_mask:
    [batch, time]

True  = valid position
False = padding
```

The initial mask is created directly from the valid sequence lengths.

For example:

```text
length = 4
padded length = 6

valid_mask =
[True, True, True, True, False, False]
```

The same convention is retained throughout the model.

After temporal downsampling, sequence lengths are recalculated and a corresponding reduced validity mask is generated.

The mask therefore follows the sequence transformation:

```text
original frames
    ↓
original lengths / mask
    ↓
Conv1d stride 2
    ↓
reduced lengths / mask
    ↓
Conv1d stride 2
    ↓
final reduced lengths / mask
    ↓
projection
    ↓
positional encoding
    ↓
transformer encoder
```

Invalid positions are explicitly returned to zero after model stages where learned biases or other operations could otherwise make them nonzero.

### 5.1 Attention-Key Masking

Inside self-attention, the validity mask is expanded from:

```text
[batch, time]
```

to:

```text
[batch, 1, 1, time]
```

so it can be applied to the attention-score tensor:

```text
[batch, heads, query_time, key_time]
```

Invalid key positions are assigned a very large negative score before softmax.

Conceptually:

```text
valid key:
    normal attention score

padded key:
    approximately -infinity
```

After softmax, padded keys therefore receive effectively zero attention weight.

This prevents valid tokens from retrieving information from padded tokens.

### 5.2 Padded Query Positions

Masking keys prevents valid tokens from attending to padding, but padded query positions can still produce intermediate outputs.

Therefore, the output of the attention operation is explicitly masked again:

```text
attention_output =
    attention_output * valid_mask
```

This ensures padded query positions return to zero.

The encoder block applies the same principle after residual and feed-forward operations.

### 5.3 Padding Independence

The implementation is designed so that the numerical values stored in padded positions do not influence valid transformer outputs.

Tests explicitly verify this behavior by replacing padded values with large nonzero values and confirming that valid outputs remain unchanged.

This is an important model contract:

> Padding is identified by the validity mask, not by assuming that the numerical padding value itself is harmless.

Although the normal batching implementation uses zero padding, correct transformer behavior is enforced by masking.

### 5.4 Pooling Masking

The same validity mask is also used during temporal pooling.

Only valid transformer tokens contribute to the final utterance representation:

```text
sum of valid token vectors
--------------------------
number of valid tokens
```

Padded tokens therefore affect neither:

- self-attention,
- valid token representations,
- nor the final pooled representation.

---

## 6. Temporal Downsampling

The V1 transformer uses learned temporal downsampling before self-attention.

The audio frontend can produce up to approximately:

```text
648 frames
```

Standard self-attention scales approximately as:

```text
O(N^2)
```

so reducing sequence length before the transformer significantly reduces attention computation and memory.

The selected V1 baseline uses two learned `Conv1d` stages.

Each stage uses:

```text
kernel_size = 3
stride      = 2
padding     = 1
```

The feature width remains:

```text
40
```

through both convolution stages.

The model flow is:

```text
[batch, time, 40]
        ↓
transpose
        ↓
[batch, 40, time]
        ↓
Conv1d 40 → 40
kernel=3, stride=2, padding=1
        ↓
ReLU
        ↓
update lengths and mask
        ↓
zero invalid positions
        ↓
Conv1d 40 → 40
kernel=3, stride=2, padding=1
        ↓
ReLU
        ↓
update lengths and mask
        ↓
zero invalid positions
        ↓
transpose
        ↓
[batch, reduced_time, 40]
```

For this convolution configuration, one stage transforms valid length `L` according to:

```text
L_out = ceil(L / 2)
```

which can be implemented using integer arithmetic as:

```text
L_out = (L + 1) // 2
```

Two stages therefore provide approximately 4x temporal reduction.

Examples:

```text
648 → 324 → 162

353 → 177 → 89

203 → 102 → 51
```

The temporal downsampler is a learned part of the model.

Its convolution weights are trained jointly with:

- the input projection,
- transformer encoder,
- temporal pooling,
- output heads.

There is no separate target for the downsampler output.

Instead, gradients from the final speech-to-intent loss propagate backward through the entire model.

The implementation is located in:

```text
src/speech_to_intent/models/transformer/model.py
```

Tests verify:

- output shapes,
- output lengths,
- validity-mask propagation,
- zero padded outputs,
- deterministic results using manually assigned convolution weights,
- gradient flow through both convolution stages,
- input validation.

The current `ReLU` activation is an initial V1 choice and may be revisited if later model experiments justify a different activation.

### 6.1 Temporal Downsampling Alternatives

Several downsampling approaches are possible for reducing the normalized log-Mel time sequence before transformer self-attention.

The purpose of the downsampling stage is to reduce sequence length while retaining enough local speech information for the transformer to model the command accurately.

For V1, the frontend may produce as many as approximately:

```text
648 time frames
```

The current target is approximately 4x temporal reduction:

```text
648 frontend frames
        ↓
approximately 162 transformer tokens
```

The following approaches are reasonable candidates.

#### Strided Conv1d

A 1D convolution can operate along the time dimension while treating the 40 Mel values as input channels.

Conceptually:

```text
input:
[batch, time, 40]

transpose:
[batch, 40, time]

Conv1d
stride = 2
    ↓
approximately time / 2

Conv1d
stride = 2
    ↓
approximately time / 4
```

A likely V1 configuration is:

```text
kernel_size = 3
stride      = 2
padding     = 1
```

for each of two convolution layers.

Advantages:

- learned temporal compression,
- simple local receptive field,
- approximately 4x reduction with two stride-2 layers,
- relatively inexpensive,
- likely to map well to MCU/DSP/NPU implementations,
- does not turn the frontend into a large CNN feature extractor.

Disadvantages:

- introduces additional learned parameters,
- output-length and mask propagation depend on convolution parameters,
- adds another model component that must be exported and validated.

This is currently the preferred V1 approach.

#### Average Pooling

Average pooling can combine neighboring frames without learned parameters.

Example:

```text
AvgPool1d
kernel_size = 2
stride      = 2

followed by another identical layer
```

produces approximately 4x temporal reduction.

Advantages:

- very simple,
- low compute cost,
- no learned parameters,
- predictable embedded implementation,
- easy output-length calculation.

Disadvantages:

- cannot learn which local information is most useful,
- may blur short-duration acoustic features,
- may discard discriminative information more readily than learned downsampling.

Average pooling is a useful low-complexity baseline.

#### Max Pooling

Max pooling selects the largest activation within each temporal window.

Advantages:

- simple,
- inexpensive,
- no learned parameters,
- can preserve strong local activations.

Disadvantages:

- can discard substantial local information,
- may overemphasize isolated feature peaks,
- less natural for normalized log-Mel features than for conventional CNN activation maps.

Max pooling is not currently preferred for V1 but remains a possible comparison method.

#### Frame Stacking

Adjacent frames can be concatenated into a wider feature vector.

For example, four consecutive 40-dimensional frames can become:

```text
4 × 40 = 160 features
```

Conceptually:

```text
[time, 40]
    ↓
group 4 adjacent frames
    ↓
[time / 4, 160]
    ↓
linear projection
    ↓
[time / 4, d_model]
```

Advantages:

- deterministic,
- preserves the individual feature values from the grouped frames before projection,
- simple to reason about,
- reduces sequence length without a convolution,
- can combine downsampling and model projection cleanly.

Disadvantages:

- temporarily increases feature width,
- grouping boundaries are fixed,
- does not learn the temporal reduction itself,
- handling sequence lengths that are not divisible by the stacking factor requires padding or partial-frame rules.

Frame stacking is an especially useful alternative if a very transparent model-input transformation is desired.

#### Direct Subsampling

The model could retain only every second or fourth frame.

Example:

```text
frame 0
frame 4
frame 8
frame 12
...
```

Advantages:

- extremely inexpensive,
- no learned parameters,
- trivial embedded implementation.

Disadvantages:

- discarded frames contribute no information,
- vulnerable to losing short acoustic events,
- less robust than pooling, stacking, or learned convolution.

Direct frame dropping is therefore not preferred except as a minimal-compute experiment.

#### Single Stride-4 Conv1d

Instead of two stride-2 layers, one convolution could use:

```text
stride = 4
```

Advantages:

- fewer layers,
- simpler model graph,
- direct approximately 4x reduction.

Disadvantages:

- more aggressive reduction in one step,
- less gradual local feature extraction,
- kernel design becomes more important,
- may lose more local detail than two stride-2 stages.

This remains a possible simplification if later embedded constraints favor fewer layers.

#### Conv2d Subsampling

The normalized log-Mel representation can also be treated as a two-dimensional time-frequency array.

Conceptually:

```text
[batch, 1, mel, time]
        ↓
Conv2d
        ↓
reduced time-frequency representation
```

A Conv2d layer can learn local structure jointly across:

```text
time
and
Mel frequency
```

Advantages:

- learns local time-frequency patterns,
- common approach in speech-recognition architectures,
- can reduce time and optionally frequency simultaneously,
- potentially more expressive than purely temporal downsampling.

Disadvantages:

- begins to act as a CNN feature extractor rather than only a temporal reducer,
- adds architectural complexity,
- may make the comparison between the transformer and a future CNN model less clean,
- requires more decisions about kernel shape, stride, and frequency reduction.

For this project, Conv2d is better viewed as either a future transformer-frontend experiment or part of a separate CNN architecture comparison rather than the initial V1 downsampler.

#### Learned or Attention-Based Pooling

A learned mechanism could combine local groups of frames using learned weights or attention.

Advantages:

- can learn which frames are most important,
- potentially retains more useful information than fixed pooling.

Disadvantages:

- greater implementation complexity,
- additional compute,
- more difficult embedded mapping,
- unnecessary before establishing a simple transformer baseline.

This approach is deferred unless simpler downsampling methods prove inadequate.

#### Patch-Style Projection

The spectrogram can be divided into fixed temporal patches and each patch projected directly into one transformer token.

Conceptually:

```text
4 frames × 40 features
        ↓
flatten
        ↓
linear projection
        ↓
1 transformer token
```

This is similar in concept to patch projection used in vision transformers.

Advantages:

- simple connection between downsampling and token generation,
- deterministic grouping,
- projection can directly produce `d_model`.

Disadvantages:

- fixed grouping boundaries,
- similar divisibility concerns to frame stacking,
- does not learn the grouping itself.

Patch-style projection is closely related to frame stacking and may be worth evaluating later.

### 6.1.1 Initial V1 Choice

The initial V1 model will start with two stride-2 `Conv1d` layers.

The tentative configuration is:

```text
Conv1d stage 1:
kernel_size = 3
stride      = 2
padding     = 1

Conv1d stage 2:
kernel_size = 3
stride      = 2
padding     = 1
```

This provides approximately:

```text
4x temporal reduction
```

while keeping the model frontend simple and primarily focused on temporal sequence compression rather than substantial CNN-based feature extraction.

Alternative methods should be revisited only after a working transformer baseline has been trained and characterized, unless implementation or export constraints require an earlier change.

---

## 7. Input Projection

After temporal downsampling, each reduced time step still contains:

```text
40 features
```

The transformer uses an internal embedding width of:

```text
d_model = 64
```

A learned linear projection therefore maps:

```text
[batch, reduced_time, 40]
        ↓
Linear(40 → 64)
        ↓
[batch, reduced_time, 64]
```

The input projection is implemented as:

```text
40 acoustic dimensions
        ↓
learned linear transformation
        ↓
64 transformer dimensions
```

The projection is trained jointly with the rest of the model through backpropagation.

Padded positions are explicitly zeroed after the projection.

This is necessary because a linear layer contains a learned bias term. Without masking, a zero-padded input could become a nonzero vector after projection.

The implementation therefore performs:

```text
projected = Linear(features)

projected =
    projected * valid_mask
```

with the mask expanded across the 64 embedding dimensions.

Tests verify:

- output shape `[batch, time, 64]`,
- padding remains zero,
- deterministic results using manually assigned weights,
- gradient flow through the projection layer.

The projection is implemented in:

```text
src/speech_to_intent/models/transformer/model.py
```

The rationale for using 64 transformer dimensions rather than directly using the 40 Mel dimensions is described in Section 7.1.

### 7.1 Why Project 40 Mel Features to `d_model = 64`?

The audio frontend and the transformer use feature dimensions for different purposes.

The normalized log-Mel frontend produces one acoustic feature vector per time frame:

```text
40 Mel features
```

After temporal downsampling, the model still has one 40-dimensional acoustic feature vector per reduced time step:

```text
[batch, reduced_time, 40]
```

The transformer, however, operates in its own internal embedding space. The width of that internal representation is conventionally called:

```text
d_model
```

For the initial V1 transformer:

```text
d_model = 64
```

A learned linear projection therefore maps:

```text
40 acoustic features
        ↓
64 transformer embedding features
```

Mathematically:

```text
x ∈ R^40

W ∈ R^(64 × 40)

b ∈ R^64

y = W x + b

y ∈ R^64
```

This projection is learned jointly with the downsampler, transformer, and output heads.

The 64 output dimensions are not copies or zero-padded extensions of the original 40 Mel bins. Each output dimension is a learned combination of the 40 input features.

Conceptually, the projection can learn representations related to combinations such as:

```text
low-frequency energy patterns
high-frequency energy patterns
spectral slopes
cross-band relationships
phonetic cues
other useful mixtures of Mel features
```

The purpose is to convert the fixed acoustic representation into a richer learned representation that is better suited to attention.

Using `d_model = 64` also provides convenient dimensions for multi-head attention.

For example:

```text
d_model = 64
attention heads = 4

64 / 4 = 16 dimensions per head
```

or:

```text
d_model = 64
attention heads = 2

64 / 2 = 32 dimensions per head
```

Both produce clean integer head dimensions.

It would be possible to use:

```text
d_model = 40
```

and operate directly on the Mel feature width, but this would couple the transformer architecture directly to the frontend feature count and provide less freedom for the model to learn a distinct internal representation.

The V1 design therefore intentionally separates:

```text
40 dimensions
    = fixed normalized acoustic representation

64 dimensions
    = learned transformer embedding representation
```

The learned input projection is the bridge between these two spaces.

The initial V1 path is therefore:

```text
normalized log-Mel
[batch, time, 40]
        ↓
temporal downsampling
[batch, reduced_time, 40]
        ↓
learned linear projection
40 → 64
        ↓
transformer representation
[batch, reduced_time, 64]
```

The `d_model = 64` choice is an initial architecture decision and may be revisited later if model quality, memory, compute, or embedded deployment constraints justify a different transformer width.

---

## 8. Positional Information

Self-attention does not inherently know where a token appears in the input sequence.

Although the transformer input tensor is stored in temporal order, the attention operation receives token feature vectors rather than an explicit time coordinate.

Positional information is therefore added to the 64-dimensional transformer representation.

The V1 model uses fixed sinusoidal positional encoding.

The model flow is:

```text
projected token
[64]
    +
positional encoding
[64]
    =
transformer input token
[64]
```

Across the complete sequence:

```text
[batch, reduced_time, 64]
        ↓
add sinusoidal position vectors
        ↓
[batch, reduced_time, 64]
```

The position corresponds directly to temporal order:

```text
position 0 = earliest reduced speech region
position 1 = next reduced speech region
position 2 = next reduced speech region
...
```

The positional encoding is added after the learned 40-to-64 input projection.

This preserves a clean distinction:

```text
40-dimensional space
    = acoustic representation

64-dimensional space
    = transformer representation
      plus positional information
```

The sinusoidal representation alternates sine and cosine functions across the embedding dimensions at different frequencies.

Conceptually:

```text
even dimensions → sine
odd dimensions  → cosine
```

The encoding is deterministic and contains no trainable parameters.

It is registered as a PyTorch model buffer so that it:

- is stored with the model state,
- moves with the model between devices,
- is not updated by gradient descent.

The current maximum positional length is:

```text
162 tokens
```

which corresponds to the maximum 648 frontend frames after the selected approximately 4x temporal reduction.

Padded positions are explicitly returned to zero after positional encoding.

Tests verify:

- tensor shape is preserved,
- positional encoding is deterministic,
- different positions receive different encodings,
- the same position receives the same encoding across batch elements,
- position zero has the expected sine/cosine values,
- padded positions remain zero,
- the encoding is registered as a model buffer rather than a trainable parameter,
- sequences exceeding the configured maximum are rejected.

The implementation is located in:

```text
src/speech_to_intent/models/transformer/model.py
```

---

## 9. Transformer Encoder

The V1 model uses a two-layer transformer encoder.

The transformer operates on the projected and position-encoded representation:

```text
[batch, reduced_time, 64]
```

The initial V1 configuration is:

```text
d_model       = 64
num_heads     = 4
head_dim      = 16
ffn_dim       = 128
encoder_layers = 2
```

The implementation uses explicit transformer primitives rather than a high-level PyTorch transformer module.

This is intentional because the project is intended both to teach transformer operation and to make eventual embedded deployment analysis straightforward.

The implementation exposes:

```text
Q projection
K projection
V projection
QKᵀ
attention scaling
attention masking
softmax
attention-weight × V
output projection
LayerNorm
residual connections
feed-forward layers
```

These operations can therefore be inspected, tested, characterized, and later mapped individually to MCU, DSP, or NPU implementations.

### 9.1 Transformer Encoder Block Structure

A transformer encoder block contains the complete self-attention calculation together with normalization, residual connections, and a feed-forward network.

The hierarchy is:

```text
TransformerEncoderBlock
    ├── LayerNorm
    ├── MultiHeadSelfAttention
    │      ├── Q projection
    │      ├── K projection
    │      ├── V projection
    │      ├── QKᵀ
    │      ├── scale
    │      ├── softmax
    │      ├── attention weights × V
    │      └── output projection
    ├── residual connection
    ├── LayerNorm
    ├── feed-forward network
    └── residual connection
```

The self-attention portion performs the actual transformer attention calculation.

Starting with:

```text
x
[batch, time, 64]
```

three learned linear projections create:

```text
Q = query representation
K = key representation
V = value representation
```

For four attention heads, each 64-dimensional projected token is reshaped into:

```text
[4 heads, 16 values per head]
```

Across a batch:

```text
[batch, time, 64]
        ↓
[batch, 4, time, 16]
```

The attention scores are then calculated:

```text
scores = Q Kᵀ
```

and scaled by:

```text
1 / sqrt(head_dim)
```

For the V1 head dimension:

```text
head_dim = 16

1 / sqrt(16)
=
0.25
```

The validity mask is applied to the key dimension before softmax.

The scaled and masked scores are then converted to attention weights:

```text
attention_weights =
    softmax(masked_scaled_scores)
```

The attention result is:

```text
attention_output =
    attention_weights × V
```

Conceptually:

```text
Q and K determine:
    "where should I look?"

V provides:
    "what information should I retrieve?"
```

The four head outputs are then concatenated back into a 64-dimensional representation and passed through a learned output projection.

### 9.2 Residual Connections

Residual connections are a standard transformer mechanism.

Rather than replacing the current representation completely, each major sublayer learns a modification to it.

Conceptually:

```text
output =
    input + learned_change
```

For the attention sublayer:

```text
x
 ↓
LayerNorm
 ↓
Self-Attention
 ↓
attention_output
 ↓
x + attention_output
```

The residual path allows existing information to remain available while attention adds information learned from relationships across the sequence.

A second residual connection surrounds the feed-forward network.

### 9.3 Pre-Norm Structure

The V1 encoder uses pre-normalization.

The complete block is:

```text
x
 │
 ├─────────────────────┐
 ↓                     │
LayerNorm              │
 ↓                     │
MultiHeadSelfAttention │
 ↓                     │
attention_output       │
 └──────── + x <───────┘
          ↓
         x1
          │
          ├───────────────────┐
          ↓                   │
       LayerNorm              │
          ↓                   │
   Feed-Forward Network       │
          ↓                   │
      ffn_output              │
          └────── + x1 <──────┘
                  ↓
                output
```

Pre-norm was selected as the initial V1 baseline because it is straightforward and generally provides stable transformer training behavior.

### 9.4 Feed-Forward Network

The feed-forward network operates independently on each transformer token.

Its dimensions are:

```text
64
 ↓
Linear
 ↓
128
 ↓
ReLU
 ↓
Linear
 ↓
64
```

Unlike self-attention, the feed-forward network does not exchange information between different time positions.

Its role is to transform the representation of each token after self-attention has exchanged information across the sequence.

The functional distinction is:

```text
Self-Attention:
    exchange information across time

Feed-Forward Network:
    transform each token independently
```

The initial V1 feed-forward activation is:

```text
ReLU
```

This may be revisited in later architecture experiments.

### 9.5 Encoder Stack

The complete V1 transformer encoder contains two independent encoder blocks:

```text
TransformerEncoder
    ↓
TransformerEncoderBlock 1
    ↓
TransformerEncoderBlock 2
```

Both preserve the tensor shape:

```text
[batch, reduced_time, 64]
```

The two blocks do not share parameters.

Each block has its own:

- Q projection,
- K projection,
- V projection,
- attention output projection,
- LayerNorm parameters,
- feed-forward weights and biases.

The implementation is located in:

```text
src/speech_to_intent/models/transformer/model.py
```

Tests verify:

- attention tensor shapes,
- known attention calculations,
- masking behavior,
- padding independence,
- attention gradient flow,
- residual identity behavior,
- token-local feed-forward behavior,
- encoder-block gradient flow,
- independent parameters between encoder layers,
- complete two-layer encoder gradient flow,
- validation of invalid tensor shapes and masks.

---

## 10. Temporal Pooling

After the transformer encoder, the model still contains one representation for every valid time position:

```text
[batch, reduced_time, 64]
```

The output heads require one fixed-size representation for each complete utterance.

The V1 baseline therefore uses masked mean pooling.

The transformation is:

```text
[batch, reduced_time, 64]
        ↓
MaskedMeanPooling
        ↓
[batch, 64]
```

Only valid transformer tokens are included in the mean.

For a sample containing three valid tokens:

```text
v0
v1
v2
```

the pooled representation is:

```text
pooled =
    (v0 + v1 + v2) / 3
```

If additional padded positions are present:

```text
v0
v1
v2
padding
padding
```

the result remains:

```text
pooled =
    (v0 + v1 + v2) / 3
```

The padding values do not contribute to either the sum or the divisor.

Mathematically:

```text
masked_features =
    features * valid_mask

feature_sum =
    sum(masked_features over time)

valid_count =
    sum(valid_mask over time)

pooled =
    feature_sum / valid_count
```

Masked mean pooling was selected as the V1 baseline because it is:

- simple,
- deterministic,
- parameter-free,
- compatible with variable-length sequences,
- easy to test,
- inexpensive for embedded execution,
- composed primarily of masking, accumulation, and division.

More sophisticated pooling methods may be explored later if model quality requires them.

Possible alternatives include:

- maximum pooling,
- learned attention pooling,
- dedicated classification tokens,
- learned weighted pooling.

These alternatives are intentionally deferred until the simple V1 baseline is trained and characterized.

Tests verify:

- output shape,
- exact mean calculations,
- padding exclusion,
- padding-value independence,
- multiple sequence lengths within one batch,
- single-valid-token behavior,
- gradient flow only through valid positions,
- rejection of all-padding sequences.

The implementation is located in:

```text
src/speech_to_intent/models/transformer/model.py
```

---

## 11. Output Heads

After masked mean pooling, each utterance is represented by one fixed-size vector:

```text
[batch, 64]
```

The V1 model uses separate supervised classification heads for intent and semantic parameters.

This follows the target representation defined by the frozen V1 semantic dataset.

The output architecture is:

```text
pooled utterance representation
[B, 64]
       │
       ├── intent head
       ├── channel head
       ├── gain_db head
       ├── direction head
       ├── amount_db head
       ├── filter_type head
       ├── cutoff_hz head
       ├── feature head
       ├── threshold_db head
       ├── power_mode head
       ├── query_target head
       └── reset_scope head
```

Each head is an independent learned linear layer.

### 11.1 Intent Head

The V1 dataset contains 11 intents:

```text
SET_GAIN
ADJUST_GAIN
SET_FILTER
DISABLE_FILTER
ENABLE_FEATURE
DISABLE_FEATURE
SET_THRESHOLD
SET_POWER_MODE
QUERY_STATUS
RESET_CONFIGURATION
UNKNOWN
```

The intent head is therefore:

```text
Linear(64 → 11)
```

and returns:

```text
intent_logits:
    [batch, 11]
```

### 11.2 Parameter Heads

The V1 parameter heads are:

```text
channel:
    4 classes

gain_db:
    9 classes

direction:
    2 classes

amount_db:
    4 classes

filter_type:
    2 classes

cutoff_hz:
    7 classes

feature:
    3 classes

threshold_db:
    5 classes

power_mode:
    3 classes

query_target:
    5 classes

reset_scope:
    3 classes
```

The corresponding learned layers are:

```text
Linear(64 → 4)   channel
Linear(64 → 9)   gain_db
Linear(64 → 2)   direction
Linear(64 → 4)   amount_db
Linear(64 → 2)   filter_type
Linear(64 → 7)   cutoff_hz
Linear(64 → 3)   feature
Linear(64 → 5)   threshold_db
Linear(64 → 3)   power_mode
Linear(64 → 5)   query_target
Linear(64 → 3)   reset_scope
```

Numeric parameters remain discrete classification outputs in V1 rather than regression outputs.

### 11.3 Raw Logits

The output heads return raw logits.

No softmax is applied inside the model.

For example:

```text
[B, 64]
    ↓
intent Linear(64 → 11)
    ↓
[B, 11] raw logits
```

During training, cross-entropy loss operates directly on these logits.

During inference, if only the selected class is required, the class can be obtained with:

```text
argmax(logits)
```

A final classification softmax is therefore not required solely to determine the winning class.

This differs from the softmax used internally by self-attention, which is required because its probability-like outputs are used as weights when combining value vectors.

### 11.4 No NULL Parameter Classes

Parameter heads do not include an additional `NULL` class.

For example:

```text
gain_db
```

has exactly nine classes corresponding to:

```text
-12
-9
-6
-3
0
3
6
9
12
```

It does not contain a tenth `NULL` class.

When a parameter is not applicable to a training sample, that parameter head simply does not contribute to the parameter loss for that sample.

For example:

```text
intent = SET_POWER_MODE
power_mode = LOW
gain_db = null
```

results conceptually in:

```text
intent loss:
    active

power_mode loss:
    active

gain_db loss:
    inactive
```

Optional parameters follow the same rule.

For example:

```text
"Enable noise reduction."
```

may produce:

```text
intent  = ENABLE_FEATURE
feature = NOISE_REDUCTION
channel = null
```

The feature head receives supervision while the channel head does not.

The masked-loss implementation will be handled by the training pipeline rather than by adding artificial null classes to the model outputs.

### 11.5 Output Container

The implementation returns all logits in a structured `SpeechToIntentOutput` object containing:

```text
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
```

This keeps the semantic meaning of each model output explicit rather than relying on positional interpretation of one combined tensor.

The output-head implementation is located in:

```text
src/speech_to_intent/models/transformer/model.py
```

Tests verify:

- every frozen V1 output dimension,
- output tensor shapes,
- structured output type,
- independent parameters between heads,
- exact known linear-layer calculations,
- gradient flow through every output head,
- invalid pooled-input shape handling.

### 11.6 Training Target Encoding

The semantic dataset stores human-readable values such as:

```text
intent      = ADJUST_GAIN
channel     = 2
direction   = DECREASE
amount_db   = 6
```

The model heads, however, are trained as classification outputs.

Training therefore requires deterministic mappings from semantic values to zero-based integer class indices.

The mappings are defined in:

```text
src/speech_to_intent/training/targets.py
```

For example:

```text
channel:

1 -> 0
2 -> 1
3 -> 2
4 -> 3
```

and:

```text
direction:

INCREASE -> 0
DECREASE -> 1
```

The V1 mappings are:

```text
intent:
    11 classes

channel:
    4 classes

gain_db:
    9 classes

direction:
    2 classes

amount_db:
    4 classes

filter_type:
    2 classes

cutoff_hz:
    7 classes

feature:
    3 classes

threshold_db:
    5 classes

power_mode:
    3 classes

query_target:
    5 classes

reset_scope:
    3 classes
```

The integer target represents the class index, not necessarily the original physical value.

For example:

```text
gain_db = -6
```

maps to:

```text
gain_db class index = 2
```

and:

```text
cutoff_hz = 1000
```

maps to:

```text
cutoff_hz class index = 4
```

The training-target representation uses:

```text
INACTIVE_TARGET = -100
```

for parameters that are absent or not applicable to a particular sample.

For example:

```text
intent     = SET_POWER_MODE
power_mode = LOW
```

may encode as:

```text
intent       = 7
power_mode   = 0

channel      = -100
gain_db      = -100
direction    = -100
amount_db    = -100
filter_type  = -100
cutoff_hz    = -100
feature      = -100
threshold_db = -100
query_target = -100
reset_scope  = -100
```

`-100` is not part of any semantic vocabulary and is not a model output class.

It is an internal training sentinel meaning:

```text
do not compute loss for this head for this sample
```

The dataset therefore continues to use:

```text
null
```

for absent semantic fields.

The conversion is:

```text
dataset null
      ↓
training INACTIVE_TARGET = -100
```

while the model continues to expose only real semantic classes.

One sample is represented by:

```text
EncodedTargets
```

and a group of samples is converted into:

```text
BatchedTargets
```

where every field is a:

```text
torch.int64 tensor
[batch]
```

This is the target representation expected by PyTorch classification losses.

### 11.7 Masked Multi-Head Training Loss

The V1 model uses one intent classification loss plus separate parameter classification losses.

The implementation is located in:

```text
src/speech_to_intent/training/loss.py
```

Intent is always present in every semantic record.

Therefore:

```text
intent loss:
    always active
```

Parameter heads behave differently.

A parameter loss contributes only for samples whose target is active.

The active condition is:

```text
target != INACTIVE_TARGET
```

where:

```text
INACTIVE_TARGET = -100
```

For example, a batch may contain:

```text
gain_db targets:

[2, -100, -100, 5]
```

Only samples 0 and 3 contribute to the gain loss.

Samples 1 and 2 are excluded completely.

Conceptually:

```text
all samples
    ↓
target != -100
    ↓
select active samples
    ↓
cross entropy
```

The helper:

```text
masked_cross_entropy()
```

implements this behavior.

If all samples in a batch are inactive for a particular head:

```text
[-100, -100, -100, -100]
```

that head returns a differentiable zero loss rather than attempting to compute a mean over an empty set.

Conceptually:

```text
no active targets
    ↓
loss = 0
```

while maintaining connection to the PyTorch computation graph.

The complete V1 loss currently uses equal weighting across active heads:

```text
total_loss =
    intent_loss
    + channel_loss
    + gain_db_loss
    + direction_loss
    + amount_db_loss
    + filter_type_loss
    + cutoff_hz_loss
    + feature_loss
    + threshold_db_loss
    + power_mode_loss
    + query_target_loss
    + reset_scope_loss
```

This is an initial training baseline rather than a permanently fixed weighting strategy.

After FP32 training begins, the individual component losses should be monitored to determine whether weighting adjustments are necessary.

The loss function returns both:

```text
total loss
```

and the individual component losses:

```text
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
```

This allows training behavior to be analyzed per semantic output rather than observing only one combined scalar.

Tests verify:

- equivalence with ordinary cross entropy when all targets are active,
- inactive-target exclusion,
- zero loss for completely inactive heads,
- zero gradient for inactive samples,
- gradient flow through active samples,
- intent targets are always active,
- total loss equals the sum of component losses,
- gradient propagation through the complete multi-head loss.

---

## 12. Tensor Shapes

The V1 model and training pipeline use explicit tensor contracts so that each stage can be inspected, tested, and later mapped to embedded execution.

### 12.1 Frontend Output

The canonical audio frontend produces normalized log-Mel features for one utterance with shape:

```text
[40, time]
```

where:

```text
40   = Mel feature bins
time = number of valid frontend frames
```

Before batching, the transformer model-input orientation is:

```text
[time, 40]
```

### 12.2 Batched Model Input

Variable-length samples are dynamically padded to the longest sequence in each batch.

The resulting model input is:

```text
features:
    [batch, padded_time, 40]

lengths:
    [batch]

valid_mask:
    [batch, padded_time]
```

The validity-mask convention is:

```text
True  = valid frame
False = padding
```

### 12.3 Temporal Downsampling

The model uses two stride-2 `Conv1d` stages.

The tensor flow is:

```text
[batch, padded_time, 40]
        |
        v
transpose
        |
        v
[batch, 40, padded_time]
        |
        v
Conv1d stride 2
        |
        v
approximately time / 2
        |
        v
Conv1d stride 2
        |
        v
approximately time / 4
        |
        v
transpose
        |
        v
[batch, reduced_time, 40]
```

The corresponding reduced sequence information is:

```text
reduced_lengths:
    [batch]

reduced_valid_mask:
    [batch, reduced_time]
```

At the V1 maximum frontend length:

```text
648
 ↓
324
 ↓
162
```

so the maximum transformer sequence length is:

```text
162 tokens
```

### 12.4 Input Projection

The acoustic feature width is projected from 40 to the transformer model width:

```text
[batch, reduced_time, 40]
        |
        v
Linear(40 -> 64)
        |
        v
[batch, reduced_time, 64]
```

### 12.5 Positional Encoding

Fixed sinusoidal positional information is added without changing tensor shape:

```text
[batch, reduced_time, 64]
        |
        v
SinusoidalPositionalEncoding
        |
        v
[batch, reduced_time, 64]
```

### 12.6 Multi-Head Self-Attention

For:

```text
d_model   = 64
num_heads = 4
head_dim  = 16
```

the Q, K, and V projections begin as:

```text
[batch, time, 64]
```

and are reshaped to:

```text
[batch, 4, time, 16]
```

The attention-score tensor is:

```text
[batch, 4, time, time]
```

At the maximum V1 transformer sequence length:

```text
[batch, 4, 162, 162]
```

After attention and head recombination, the shape returns to:

```text
[batch, time, 64]
```

### 12.7 Transformer Encoder Stack

Each transformer encoder block preserves sequence length and embedding width:

```text
[batch, reduced_time, 64]
        |
        v
TransformerEncoderBlock
        |
        v
[batch, reduced_time, 64]
```

The V1 model stacks two independent encoder blocks:

```text
[batch, reduced_time, 64]
        |
        v
Encoder Block 1
        |
        v
[batch, reduced_time, 64]
        |
        v
Encoder Block 2
        |
        v
[batch, reduced_time, 64]
```

### 12.8 Temporal Pooling

Masked mean pooling removes the time dimension:

```text
[batch, reduced_time, 64]
        |
        v
MaskedMeanPooling
        |
        v
[batch, 64]
```

The result is one fixed-size representation for each complete utterance.

### 12.9 Output Head Shapes

The pooled representation is passed to independent semantic output heads:

```text
input to all heads:
    [batch, 64]
```

The output logits are:

```text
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
```

These are raw logits.

No final classification softmax is applied inside the model.

### 12.10 Semantic Target Shapes

Each individual semantic record is converted to an `EncodedTargets` object containing integer class indices.

Absent or inactive parameter targets use:

```text
INACTIVE_TARGET = -100
```

When several samples are batched, each semantic target becomes a one-dimensional `torch.int64` tensor:

```text
intent:
    [batch]

channel:
    [batch]

gain_db:
    [batch]

direction:
    [batch]

amount_db:
    [batch]

filter_type:
    [batch]

cutoff_hz:
    [batch]

feature:
    [batch]

threshold_db:
    [batch]

power_mode:
    [batch]

query_target:
    [batch]

reset_scope:
    [batch]
```

For example:

```text
channel =
[1, -100, 3, 0]
```

means:

```text
sample 0:
    channel class 1

sample 1:
    channel inactive

sample 2:
    channel class 3

sample 3:
    channel class 0
```

### 12.11 Training Batch Structure

The training-data bridge produces a `TrainingBatch` containing:

```text
model_inputs:
    features
        [batch, padded_time, 40]

    lengths
        [batch]

    valid_mask
        [batch, padded_time]

targets:
    intent
        [batch]

    channel
        [batch]

    gain_db
        [batch]

    direction
        [batch]

    amount_db
        [batch]

    filter_type
        [batch]

    cutoff_hz
        [batch]

    feature
        [batch]

    threshold_db
        [batch]

    power_mode
        [batch]

    query_target
        [batch]

    reset_scope
        [batch]
```

This `TrainingBatch` is directly compatible with:

```text
SpeechToIntentTransformer
```

followed by:

```text
compute_speech_to_intent_loss()
```

### 12.12 Complete Tensor Flow

The complete V1 training tensor flow is:

```text
waveform
    |
    v
normalized log-Mel
[40, time]
    |
    v
transpose
    |
    v
[time, 40]
    |
    v
dynamic batch collation
    |
    v
[batch, padded_time, 40]
    |
    v
TemporalDownsampler
    |
    v
[batch, reduced_time, 40]
    |
    v
InputProjection
    |
    v
[batch, reduced_time, 64]
    |
    v
SinusoidalPositionalEncoding
    |
    v
[batch, reduced_time, 64]
    |
    v
TransformerEncoderBlock x2
    |
    v
[batch, reduced_time, 64]
    |
    v
MaskedMeanPooling
    |
    v
[batch, 64]
    |
    v
OutputHeads
    |
    +--> intent logits
    +--> parameter logits
    |
    v
masked multi-head loss
    |
    v
scalar total loss
```

This tensor contract defines the current V1 FP32 reference path.

---

## 13. Export Constraints

Exportability is a V1 model requirement.

The model should regularly be tested using:

```python
torch.export.export(model, example_inputs)
```

Architecture decisions should avoid unnecessary Python-side data-dependent control flow that would interfere with export.

The following should be explicitly tested:

```text
training forward
inference forward
output shapes
padding/mask behavior
torch.export
saved model reload
```

The goal is for exportability to remain a continuous development constraint rather than a final conversion-stage problem.

---

## 14. Initial V1 Architecture

The implemented V1 architecture is:

```text
Normalized Log-Mel Input
[batch, time, 40]
        |
        v
Dynamic Padding
        |
        +--> lengths
        |
        +--> valid_mask
        |
        v
Temporal Downsampling
Conv1d 40 → 40
kernel=3, stride=2, padding=1
        |
        v
ReLU
        |
        v
Conv1d 40 → 40
kernel=3, stride=2, padding=1
        |
        v
ReLU
approximately 4x temporal reduction
        |
        v
[batch, reduced_time, 40]
        |
        v
Input Projection
Linear(40 → 64)
        |
        v
[batch, reduced_time, 64]
        |
        v
Fixed Sinusoidal Positional Encoding
        |
        v
[batch, reduced_time, 64]
        |
        v
Transformer Encoder Block 1
        |
        +--> pre-LayerNorm
        +--> 4-head self-attention
        +--> residual
        +--> pre-LayerNorm
        +--> Linear(64 → 128)
        +--> ReLU
        +--> Linear(128 → 64)
        +--> residual
        |
        v
Transformer Encoder Block 2
        |
        +--> pre-LayerNorm
        +--> 4-head self-attention
        +--> residual
        +--> pre-LayerNorm
        +--> Linear(64 → 128)
        +--> ReLU
        +--> Linear(128 → 64)
        +--> residual
        |
        v
Masked Mean Pooling
        |
        v
[batch, 64]
        |
        +--> intent head
        +--> channel head
        +--> gain_db head
        +--> direction head
        +--> amount_db head
        +--> filter_type head
        +--> cutoff_hz head
        +--> feature head
        +--> threshold_db head
        +--> power_mode head
        +--> query_target head
        +--> reset_scope head
```

The frozen initial model dimensions are:

```text
frontend feature width = 40

temporal downsampling:
    2 × Conv1d

temporal reduction:
    approximately 4x

d_model:
    64

attention heads:
    4

head dimension:
    16

feed-forward dimension:
    128

encoder layers:
    2

pooling:
    masked mean
```

No dropout is currently included in the initial implementation.

This keeps the first reference architecture simple and deterministic.

Dropout can be introduced later if training results indicate that regularization is necessary.

The implemented architecture is intentionally small and explicit so that later work can characterize:

- model quality,
- parameter count,
- MAC count,
- peak activation memory,
- attention memory,
- operator composition,
- host inference latency,
- quantization behavior,
- `torch.export` behavior,
- ExecuTorch compatibility,
- LiteRT compatibility,
- MCU/DSP/NPU mapping.

---

## 15. Open Decisions

The V1 model architecture, target representation, training-data bridge, and initial loss strategy are now implemented.

The following decisions remain open:

1. Whether the initial equal weighting of all active output-head losses is sufficient.
2. Whether intent loss should receive a different weight from parameter losses.
3. Whether parameter heads should receive different weights based on:
   - frequency,
   - difficulty,
   - semantic importance.
4. Training batch size.
5. Initial learning rate.
6. Optimizer selection.
7. Learning-rate scheduling.
8. Number of training epochs.
9. Early-stopping policy.
10. Model-checkpoint selection criteria.
11. Dropout policy after initial training behavior is observed.
12. Confidence and rejection behavior beyond the explicit `UNKNOWN` class.
13. Whether inference-time confidence thresholds should be introduced.
14. Exact-command metric definition for optional parameters.
15. Exact inference-time semantic validation and command assembly.
16. Final tensor contract used for `torch.export`.
17. Whether any model operations require restructuring for:
    - ExecuTorch,
    - LiteRT,
    - MCU,
    - DSP,
    - NPU.
18. Quantization strategy for:
    - Q/K/V projections,
    - QK^T accumulation,
    - attention-score scaling,
    - attention softmax,
    - attention-weight x V,
    - LayerNorm,
    - output heads.
19. Whether later architecture experiments should compare the V1 baseline against:
    - alternate downsampling,
    - alternate activations,
    - different attention-head counts,
    - different `d_model`,
    - different FFN widths,
    - deeper or shallower encoders,
    - alternate pooling,
    - local or windowed attention.

The following V1 decisions are now resolved:

```text
training padding:
dynamic per-batch

padding value:
0.0

valid-mask convention:
True = valid
False = padding

semantic target representation:
zero-based integer class indices

inactive parameter target:
-100

inactive semantic vocabulary class:
none

training target dtype:
torch.int64

temporal downsampling:
two Conv1d layers

Conv1d kernel size:
3

Conv1d stride:
2

Conv1d padding:
1

downsampling activation:
ReLU

temporal reduction:
approximately 4x

acoustic feature width:
40

input projection:
Linear(40 -> 64)

transformer d_model:
64

positional encoding:
fixed sinusoidal

maximum post-downsampling sequence:
162 tokens

attention heads:
4

head dimension:
16

attention implementation:
explicit Q/K/V projections
explicit scaled dot-product attention

transformer normalization:
pre-norm

feed-forward width:
128

feed-forward activation:
ReLU

encoder layers:
2

dropout:
none in initial implementation

temporal pooling:
masked mean

output representation:
separate intent and parameter heads

parameter NULL representation:
no NULL output class

inactive parameter supervision:
masked from loss

initial loss weighting:
equal weight per active head

training-data interface:
TrainingSample -> DataLoader -> TrainingBatch
```

These decisions define the initial V1 FP32 reference training configuration unless later experimental evidence justifies changing them.

---

## 16. Implementation Status

The V1 FP32 transformer model and the initial training infrastructure are now implemented.

### 16.1 Model Implementation

The current V1 model consists of:

- normalized 40-bin log-Mel input features,
- variable-length sequence batching,
- explicit sequence lengths and valid-sample masks,
- two stride-2 temporal `Conv1d` layers for approximately 4x temporal downsampling,
- linear projection from 40 input features to `d_model = 64`,
- sinusoidal positional encoding,
- two explicit pre-norm transformer encoder blocks,
- four attention heads,
- attention head dimension of 16,
- feed-forward dimension of 128,
- masked mean temporal pooling,
- one intent classification head,
- independent parameter classification heads.

The implemented parameter heads are:

- intent: 11 classes,
- channel: 4 classes,
- gain: 9 classes,
- direction: 2 classes,
- amount: 4 classes,
- filter type: 2 classes,
- cutoff frequency: 7 classes,
- feature: 3 classes,
- threshold: 5 classes,
- power mode: 3 classes,
- query target: 5 classes,
- reset scope: 3 classes.

The transformer attention path is implemented explicitly using Q, K, and V projections, scaled matrix multiplication, masking, softmax, value aggregation, and output projection.

This explicit implementation is retained intentionally so that tensor shapes, operators, compute cost, and eventual MCU/NPU/DSP mapping remain visible.

### 16.2 Training Targets and Loss

Semantic dataset records are converted into fixed integer classification targets.

Inactive parameter fields use:

    INACTIVE_TARGET = -100

This value is excluded from the corresponding parameter loss.

No artificial NULL class is added to parameter heads.

The total training loss is currently the equal-weight sum of:

- intent cross-entropy,
- channel cross-entropy,
- gain cross-entropy,
- direction cross-entropy,
- amount cross-entropy,
- filter-type cross-entropy,
- cutoff-frequency cross-entropy,
- feature cross-entropy,
- threshold cross-entropy,
- power-mode cross-entropy,
- query-target cross-entropy,
- reset-scope cross-entropy.

Only rows for which a parameter is active contribute to that parameter's loss.

If an entire batch contains no active examples for a parameter, that parameter contributes a differentiable zero loss.

Loss weighting remains an experimental variable and has not yet been tuned.

### 16.3 Training Data Bridge

The training data bridge connects the frozen speech manifests to the model.

For each manifest record:

    manifest record
        ↓
    WAV file
        ↓
    canonical normalized log-Mel preprocessing
        ↓
    [40, time]
        ↓
    transpose
        ↓
    [time, 40]
        ↓
    semantic target encoding

Variable-length samples are collated into batches containing:

- padded feature tensors,
- original sequence lengths,
- valid-sample masks,
- batched semantic targets.

Padding is dynamically selected from the longest sample in each batch.

The training DataLoader shuffles the training split.

The validation DataLoader does not shuffle.

### 16.4 Training Process

The initial optimizer is AdamW with:

    learning_rate = 1e-3
    weight_decay  = 1e-4

Training is controlled by the command-line entry point:

    python -m speech_to_intent.training.train

Supported training controls currently include:

    --epochs
    --seed
    --resume
    --resume-from

`--epochs` specifies the final target epoch number.

For example, if a checkpoint completed epoch 5:

    --epochs 10

resumes training at epoch 6 and stops after epoch 10.

### 16.5 Random-Seed Control and Reproducibility

Training supports explicit random-seed control.

The seed currently controls:

- PyTorch model initialization,
- training DataLoader shuffle order.

The default seed is:

    12345

Repeated fresh CPU training runs using the same seed have been observed to produce identical loss and intent-accuracy results.

Runs using different seeds produce different training trajectories.

This provides useful experiment reproducibility for the current CPU training path.

Exact continuation of a resumed run is not yet guaranteed to be bit-for-bit identical to an uninterrupted run because complete random-number-generator state is not currently stored in checkpoints.

### 16.6 Checkpointing

Each training invocation creates its own run directory.

Checkpoints are stored within that run:

    models/runs/<run_id>/checkpoints/
        latest.pt
        best.pt

`latest.pt` is written after every completed epoch.

`best.pt` is updated when validation total loss improves.

A checkpoint contains:

- checkpoint-format version,
- completed epoch,
- best validation loss,
- model state,
- optimizer state,
- training epoch metrics,
- validation epoch metrics.

Resumed training restores both model and optimizer state.

### 16.7 Resume Behavior

Every invocation is treated as a separate experiment, including resumed training.

For example:

    run A
        epochs 1–5

    run B
        resumes from run A
        epochs 6–10

Run B records the checkpoint from which it resumed rather than modifying run A.

The command:

    --resume

selects the most recent run containing a valid:

    checkpoints/latest.pt

The command:

    --resume-from <path>

allows an explicit resume source.

`--resume-from` may identify:

- a specific `.pt` checkpoint,
- a run directory,
- a checkpoints directory.

When a run directory is supplied, its:

    checkpoints/latest.pt

is selected.

`--resume` and `--resume-from` are mutually exclusive.

### 16.8 Training Metrics

The current training loop records the following for both training and validation:

- total loss,
- intent loss,
- each parameter-head loss,
- overall intent accuracy,
- intent confusion matrix.

Intent accuracy is calculated from sample counts rather than averaging batch accuracies.

The confusion matrix has shape:

    [11, 11]

with:

    rows    = true intent
    columns = predicted intent

The matrix therefore provides enough information to derive:

- overall intent accuracy,
- per-intent accuracy,
- specific intent-confusion pairs.

Per-intent accuracy is:

    correct predictions for intent
    --------------------------------
    number of true samples for intent

An intent with no samples in the evaluated set has undefined per-intent accuracy rather than an artificial zero.

### 16.9 Run Tracking

Each training invocation creates:

    models/runs/<run_id>/
        run.json
        history.json
        validation_confusion_matrix.json
        checkpoints/
            latest.pt
            best.pt

Run identifiers use timestamp-based directory names.

`run.json` records experiment configuration and provenance, including:

- run ID,
- random seed,
- model configuration,
- batch size,
- optimizer,
- learning rate,
- weight decay,
- requested final epoch,
- training sample count,
- validation sample count,
- training manifest path,
- validation manifest path,
- SHA-256 hash of the training manifest,
- SHA-256 hash of the validation manifest,
- normalization-artifact path,
- SHA-256 hash of the normalization artifact,
- resume status,
- resume checkpoint when applicable.

Model configuration is obtained from the instantiated model rather than duplicated as an independent metadata definition.

Repository-relative paths written to run metadata use forward slashes so that metadata remains portable between Windows and Unix-like systems.

### 16.10 Training History

`history.json` stores metrics for every epoch executed by that invocation.

For each epoch it records:

- actual epoch number,
- all training losses,
- all validation losses,
- training intent accuracy,
- validation intent accuracy,
- training intent confusion matrix,
- validation intent confusion matrix.

For resumed runs, epoch numbering continues from the source checkpoint rather than restarting at 1.

For example:

    source checkpoint completed_epoch = 5

causes the first epoch written by the resumed run to be:

    epoch = 6

### 16.11 Validation Confusion-Matrix Artifact

Each completed training invocation also produces:

    validation_confusion_matrix.json

This artifact corresponds to the epoch within that invocation having the lowest validation total loss.

This is the same selection criterion currently used for `best.pt`.

The artifact contains:

- selected epoch,
- selection criterion,
- validation total loss,
- overall validation intent accuracy,
- intent names in class-index order,
- matrix orientation,
- raw 11x11 confusion matrix,
- per-intent correct count,
- per-intent sample count,
- per-intent accuracy.

The explicit orientation is:

    rows    = true intent
    columns = predicted intent

This artifact is intended to support model-error analysis without requiring checkpoint loading or Python reconstruction of the training history.

### 16.12 Initial Training Observations

The V1 model has demonstrated clear learning on the clean synthetic dataset.

In the initial multi-epoch experiment:

- training loss continued to decrease,
- training intent accuracy continued to increase,
- validation performance improved during the early epochs,
- validation performance degraded after approximately epoch 5.

The observed training trajectory is consistent with overfitting:

    training performance improves
              while
    validation performance degrades

The initial experiment reached approximately:

    training intent accuracy:   68.8% at epoch 10
    validation intent accuracy: 40.7% at epoch 5

Epoch 5 also had the lowest validation total loss in that experiment.

These results are considered diagnostic rather than final benchmark results because the experiment was performed before the complete run-tracking system was established.

The next modeling step is to analyze intent-level validation behavior before changing architecture or regularization.

### 16.13 Remaining Model and Training Work

The following major items remain:

1. Analyze validation confusion matrices and per-intent accuracy.
2. Establish a repeatable baseline experiment using the new run-tracking system.
3. Add parameter-head evaluation metrics.
4. Add exact-command accuracy.
5. Evaluate whether loss weighting is required for parameter heads.
6. Determine whether regularization such as dropout is required.
7. Evaluate learning-rate and weight-decay sensitivity.
8. Evaluate generalization across the disjoint validation voices and linguistic templates.
9. Evaluate the frozen test split only after model-development decisions are sufficiently stable.
10. Verify `torch.export`.
11. Characterize parameter count, model size, compute, activations, and host inference latency.
12. Begin quantization only after the FP32 reference model is understood and sufficiently stable.

No architecture or regularization change should be made solely because training accuracy is lower than 100%.

Changes should be driven by validation behavior and controlled experiments recorded through the run-tracking system.
