# Mini VLM From Scratch

A tiny **vision-language model** built from scratch in PyTorch on synthetic colored-shape scenes:
a patch-based ViT image encoder, a text encoder, CLIP-style contrastive pretraining, image-text
retrieval evaluation, and an image-conditioned caption decoder.

## Features

- **Synthetic data** (`mini_vlm/data.py`): renders two-object shape scenes as `(3, 16, 16)` tensors
  and generates captions like `red circle and blue square`; word-level tokenizer with special tokens
- **ViT image encoder** (`mini_vlm/vision.py`): `PatchEmbedding` convolution, CLS token, learned position
  embeddings, pre-norm transformer blocks, bias-free `ProjectionHead`
- **Text encoder** (`mini_vlm/text.py`): token/position embeddings, key-padding mask, masked mean
  pooling, shared projection head
- **CLIP contrastive model** (`mini_vlm/clip.py`): L2-normalized dual encoder, symmetric InfoNCE
  loss, cosine logits at learnable temperature
- **Retrieval metrics** (`mini_vlm/metrics.py`): top-1, recall@5, mean and median rank in both directions
- **Caption decoder** (`mini_vlm/caption.py`): causal self-attention + cross-attention over image
  patch tokens, teacher-forced loss, greedy decoding
- **Training demo** (`mini_vlm/train.py`): mini-batch AdamW contrastive training, retrieval eval, CLI

## Layout

```
mini_vlm/config.py    VLMConfig dataclass
mini_vlm/data.py      CaptionTokenizer, shape masks, scene rendering, dataset, collate_fn
mini_vlm/vision.py    PatchEmbedding, attention, MLP, EncoderBlock, ProjectionHead, ImageEncoder
mini_vlm/text.py      TextEncoder with key padding mask and masked mean pooling
mini_vlm/clip.py      normalize_embeddings, contrastive_loss, MiniCLIP, CLIPOutput
mini_vlm/metrics.py   retrieval_metrics
mini_vlm/caption.py   CausalSelfAttention, CrossAttention, DecoderBlock, CaptionDecoder
mini_vlm/train.py     training loop, retrieval evaluation, checkpointing and CLI
tests/                data, encoder, contrastive, retrieval, decoder and smoke tests
docs/notes.md         design notes, equations and limitations
```

## Quickstart

```bash
pip install -r requirements.txt

# short CPU contrastive run (saves results/mini_clip.pt and results/results.json)
python -m mini_vlm.train --steps 20 --output-dir results

# tests
pytest -q
```

## How it works

1. `ShapeSceneDataset` renders scenes like `{"left": ("circle", "red"), "right": ("square", "blue")}`
   and tokenizes the caption `red circle and blue square` to
   `[<bos>, red, circle, and, blue, square, <eos>]`.
2. `MiniCLIP` encodes images with a 4x4 patch ViT (16 patches + CLS token) and captions with a padded
   text transformer, then L2-normalizes both into a shared embedding space.
3. The symmetric contrastive loss is

```python
logits_per_image = image_embeds @ text_embeds.T / temperature
loss = 0.5 * (
    cross_entropy(logits_per_image, arange(batch_size))
    + cross_entropy(logits_per_image.T, arange(batch_size))
)
```

4. After training, `evaluate_retrieval` computes top-1, recall@5, mean rank and median rank for
   image-to-text and text-to-image retrieval over the evaluation split.

## Caption decoder

`CaptionDecoder` takes the ViT patch tokens as encoder memory and generates a caption step by step:

```python
encoder = ImageEncoder(image_size=16, patch_size=4, d_model=32)
decoder = CaptionDecoder(vocab_size=12, max_len=8, d_model=32)
memory = encoder.encode_tokens(images)[:, 1:]       # (B, 16 patches, d_model)
logits = decoder(caption_ids[:, :-1], memory)       # teacher forcing
caption_ids = decoder.generate(memory, bos_id=1, eos_id=2, max_new_tokens=6)
```

`caption_cross_entropy(logits, caption_ids[:, 1:], pad_id=0)` ignores padded targets. Reuse the
same `d_model` and vocab size (`CaptionTokenizer().vocab_size == 12`) for both modules.

## Retrieval metrics output

`python -m mini_vlm.train` prints and saves a metrics dict with this schema:

```json
{
  "batch_size": 32,
  "image_to_text_top1": 0.0,
  "image_to_text_r5": 0.0,
  "image_to_text_mean_rank": 16.5,
  "image_to_text_median_rank": 16.5,
  "text_to_image_top1": 0.0,
  "text_to_image_r5": 0.0,
  "text_to_image_mean_rank": 16.5,
  "text_to_image_median_rank": 16.5,
  "temperature": 0.07
}
```

Values above show the guaranteed key schema (an untrained model behaves close to chance); actual
numbers depend on the run configuration. Unit tests verify that identical paired embeddings give
top-1 = recall@5 = 1.0 and mean/median rank 1.0, and that shifted pairs drop top-1 to zero.

## Design notes

- Everything is analytic and in-memory: no datasets, tokenizers or pretrained weights are downloaded.
- The image encoder uses a CLS token; the caption decoder cross-attends to the 16 patch tokens.
- Padding is masked both in text attention keys and in mean pooling, so padded captions match
  unpadded captions in the text encoder.
- The default scene size is 16x16 with patch size 4 so the full test suite runs quickly on CPU.
- See [docs/notes.md](docs/notes.md) for equations, design choices and limitations.

## License

MIT
