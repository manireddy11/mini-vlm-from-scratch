# Design Notes and Experiment Log

## Synthetic shape scenes

- Every scene has two objects, left and right, each a `(shape, color)` pair.
- Shapes: `circle`, `square`, `triangle` (rendered as boolean masks on a 16x16 coordinate grid in [-1, 1]).
- Colors: `red`, `green`, `blue`, `yellow` with fixed RGB values.
- Template caption: `"{color1} {shape1} and {color2} {shape2}"`, for example `red circle and blue square`.
- There are `3 x 4 x 3 x 4 = 144` distinct captioned scenes, so a 128-sample training split can be
  sampled without replacement. Images are rendered analytically with PyTorch tensor ops (no PIL, no
  downloads) and live in memory as `(3, image_size, image_size)` float tensors.

## Tokenizer

`CaptionTokenizer` is a word-level vocabulary with 12 entries: `<pad>`, `<bos>`, `<eos>`, `<unk>`,
`and`, the four colors and the three shapes. Captions encode to 7 tokens including `<bos>`/`<eos>`;
the text encoder masks padded positions in attention keys and in mean pooling.

## Encoders

- **Vision**: `PatchEmbedding` is a single strided convolution (`kernel=stride=patch_size`) that maps
  `(B, 3, 16, 16)` to 16 patch vectors for `patch_size=4`. `ImageEncoder` prepends a learnable CLS
  token, adds learned position embeddings, runs pre-norm transformer blocks, and projects the CLS
  output through a bias-free `ProjectionHead`.
- **Text**: `TextEncoder` embeds tokens and positions, runs bidirectional pre-norm blocks with key
  padding masks, masked-mean pools, and projects through a bias-free `ProjectionHead`.
- Both encoders produce `embed_dim` vectors; `MiniCLIP` L2-normalizes them before computing
  cosine-similarity logits.

## Contrastive objective

For a batch of `B` paired scenes and captions, with normalized embeddings `I` and `T` and temperature
`tau`:

```
logits_per_image = I @ T.T / tau          # shape (B, B)
logits_per_text  = logits_per_image.T

loss = 0.5 * (CE(logits_per_image, arange(B)) + CE(logits_per_text, arange(B)))
```

This is the symmetric CLIP InfoNCE objective: each image must retrieve its caption and each caption
must retrieve its image among the in-batch negatives. `contrastive_loss` exposes the same objective
for arbitrary embedding batches.

## Retrieval metrics

`retrieval_metrics` sorts the `B x B` similarity matrix in both directions and reports mean rank,
median rank, top-1 accuracy and recall@5 for image-to-text and text-to-image retrieval. With
orthonormal paired embeddings all ranks are 1; rolling the text embeddings by one shifts every pair
off the diagonal and makes top-1 zero while leaving later ranks non-trivial.

## Caption decoder

`CaptionDecoder` is a pre-norm autoregressive decoder with:

1. token and learned position embeddings,
2. masked self-attention (causal lower-triangular mask),
3. cross-attention whose queries are decoder states and whose keys/values are the ViT patch tokens
   (`ImageEncoder.encode_tokens(images)[:, 1:]`),
4. a feed-forward MLP and linear vocabulary head.

`caption_cross_entropy` is teacher-forced next-token cross-entropy ignoring `<pad>` targets, and
`generate` performs greedy decoding from `<bos>` until `<eos>` or a token budget is reached. The
end-to-end test backpropagates a caption loss through cross-attention into the image patch projection.

## Training demo and limitations

`python -m mini_vlm.train` trains MiniCLIP on in-memory batches sampled from the synthetic dataset,
prints training loss and final retrieval metrics, and saves a checkpoint plus `results.json`.
The 16x16 scene domain is intentionally tiny so everything runs on CPU; the model is a learning and
correctness sandbox, not a general-purpose vision-language model. The contrastive demo trains the
dual encoder, while the caption decoder is covered by unit and integration tests and can be trained
separately with `caption_cross_entropy`.
