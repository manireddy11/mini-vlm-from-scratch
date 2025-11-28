import math

import pytest
import torch

from mini_vlm.caption import CaptionDecoder, caption_cross_entropy
from mini_vlm.clip import CLIPOutput, MiniCLIP, contrastive_loss, normalize_embeddings
from mini_vlm.data import (
    COLORS,
    SHAPES,
    CaptionTokenizer,
    ShapeSceneDataset,
    all_possible_scenes,
    caption_for_scene,
    collate_fn,
    render_scene,
    shape_mask,
    validate_scene,
)
from mini_vlm.metrics import retrieval_metrics
from mini_vlm.text import TextEncoder
from mini_vlm.vision import ImageEncoder, PatchEmbedding, ProjectionHead


def test_tokenizer_round_trip_specials_and_unknowns():
    tokenizer = CaptionTokenizer()
    assert tokenizer.vocab_size == 12
    assert (tokenizer.pad_id, tokenizer.bos_id, tokenizer.eos_id, tokenizer.unk_id) == (0, 1, 2, 3)
    ids = tokenizer.encode("Red circle and BLUE square")
    assert ids == [1, 5, 9, 4, 7, 10, 2]
    assert tokenizer.decode(ids) == "red circle and blue square"
    assert tokenizer.decode(ids, skip_special=False) == "<bos> red circle and blue square <eos>"
    assert tokenizer.decode(ids[1:-1]) == "red circle and blue square"
    unknown = tokenizer.encode("mystery hexagon")
    assert unknown == [1, 3, 3, 2]
    assert tokenizer.encode("red circle", add_bos=False, add_eos=False) == [5, 9]
    assert set(COLORS) | set(SHAPES) | {"and"} <= set(tokenizer.stoi)


def test_scene_validation_captions_and_catalogue():
    scene = {"left": ("circle", "red"), "right": ("square", "blue")}
    assert validate_scene(scene) is scene
    assert caption_for_scene(scene) == "red circle and blue square"
    scenes = all_possible_scenes()
    assert len(scenes) == 144
    assert len({caption_for_scene(item) for item in scenes}) == 144
    with pytest.raises(ValueError):
        caption_for_scene({"left": ("hexagon", "red"), "right": ("circle", "blue")})
    with pytest.raises(ValueError):
        caption_for_scene({"left": ("circle", "pink"), "right": ("circle", "blue")})
    with pytest.raises(ValueError):
        validate_scene({"left": ("circle", "red")})
    with pytest.raises(ValueError):
        caption_for_scene(["circle", "red"])


def test_render_scene_shapes_colors_and_background():
    scene = {"left": ("circle", "red"), "right": ("square", "blue")}
    image = render_scene(scene, image_size=16)
    assert image.shape == (3, 16, 16) and image.dtype == torch.float32
    assert float(image.min()) >= 0.0 and float(image.max()) <= 0.9001
    left = image[:, :, :8]
    right = image[:, :, 8:]
    assert float(left[0].max()) > 0.8 and float(left[1].max()) < 0.2 and float(left[2].max()) < 0.2
    assert float(right[2].max()) > 0.8 and float(right[0].max()) < 0.2
    assert torch.allclose(image[:, 0, 0], torch.zeros(3))
    assert not torch.allclose(image, render_scene({"left": ("square", "red"), "right": ("square", "blue")}))
    with pytest.raises(ValueError):
        render_scene({"left": ("hexagon", "red"), "right": ("square", "blue")})
    xx = torch.linspace(-1, 1, 16)
    yy = torch.linspace(-1, 1, 16)
    grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
    assert bool(shape_mask("circle", 0.0, 0.0, grid_x, grid_y)[8, 8])
    assert bool(shape_mask("triangle", 0.0, 0.0, grid_x, grid_y)[8, 8])
    with pytest.raises(ValueError):
        shape_mask("hexagon", 0.0, 0.0, grid_x, grid_y)


def test_dataset_and_collate_are_deterministic_and_padded():
    tokenizer = CaptionTokenizer()
    first = ShapeSceneDataset(n_samples=6, image_size=16, seed=7, tokenizer=tokenizer)
    second = ShapeSceneDataset(n_samples=6, image_size=16, seed=7, tokenizer=tokenizer)
    assert len(first) == 6 and first.max_len == 7
    assert first[0]["image"].shape == (3, 16, 16)
    for index in range(len(first)):
        sample_a, sample_b = first[index], second[index]
        assert torch.equal(sample_a["image"], sample_b["image"])
        assert sample_a["caption"] == sample_b["caption"]
        assert torch.equal(sample_a["token_ids"], sample_b["token_ids"])
        ids = sample_a["token_ids"]
        assert ids.numel() == 7 and int(ids[0]) == tokenizer.bos_id and int(ids[-1]) == tokenizer.eos_id
        assert tokenizer.decode(ids) == sample_a["caption"]
        assert len(sample_a["caption"].split()) == 5
    other = ShapeSceneDataset(n_samples=6, image_size=16, seed=8, tokenizer=tokenizer)
    assert any(first[i]["caption"] != other[i]["caption"] for i in range(6))
    batch = collate_fn([first[i] for i in range(3)])
    assert batch["images"].shape == (3, 3, 16, 16)
    assert batch["token_ids"].shape == (3, 7)
    assert len(batch["captions"]) == 3 and batch["captions"][0] == first[0]["caption"]
    with pytest.raises(ValueError):
        ShapeSceneDataset(n_samples=0, tokenizer=tokenizer)


def test_patch_embedding_and_image_encoder_shapes():
    torch.manual_seed(0)
    patches = PatchEmbedding(image_size=16, patch_size=4, in_channels=3, d_model=8)
    assert patches.num_patches == 16 and patches.grid_size == 4
    images = torch.randn(2, 3, 16, 16)
    tokens = patches(images)
    assert tokens.shape == (2, 16, 8)
    with pytest.raises(ValueError):
        PatchEmbedding(image_size=15, patch_size=4)
    with pytest.raises(ValueError):
        patches(torch.randn(2, 3, 12, 12))
    with pytest.raises(ValueError):
        patches(torch.randn(2, 1, 16, 16))
    encoder = ImageEncoder(
        image_size=16, patch_size=4, d_model=16, n_heads=2, n_layers=1, embed_dim=10
    ).eval()
    embedded = encoder(images)
    assert embedded.shape == (2, 10) and torch.isfinite(embedded).all()
    all_tokens = encoder.encode_tokens(images)
    assert all_tokens.shape == (2, 17, 16)
    assert torch.allclose(encoder(images), embedded)
    assert ProjectionHead(16, 8)(torch.randn(3, 16)).shape == (3, 8)
    assert encoder.proj(torch.randn(4, 16)).shape == (4, 10)


def test_text_encoder_shapes_padding_invariance_and_validation():
    torch.manual_seed(1)
    tokenizer = CaptionTokenizer()
    encoder = TextEncoder(
        vocab_size=tokenizer.vocab_size, max_len=8, d_model=16, n_heads=2, n_layers=1,
        embed_dim=10, pad_id=tokenizer.pad_id,
    ).eval()
    ids = torch.tensor([
        tokenizer.encode("red circle and blue square"),
        tokenizer.encode("green square and yellow triangle"),
    ])
    output = encoder(ids)
    assert output.shape == (2, 10) and torch.isfinite(output).all()
    padded_ids = torch.cat([ids, torch.full((2, 1), tokenizer.pad_id, dtype=torch.long)], dim=1)
    padded_output = encoder(padded_ids)
    assert torch.allclose(output, padded_output, atol=1e-5)
    assert not torch.allclose(output[0], output[1])
    with pytest.raises(ValueError):
        encoder(torch.zeros(2, 9, dtype=torch.long))
    with pytest.raises(ValueError):
        encoder(torch.zeros(2, 3, dtype=torch.long)[None])


def test_mini_clip_shapes_normalization_loss_and_gradients():
    torch.manual_seed(2)
    tokenizer = CaptionTokenizer()
    dataset = ShapeSceneDataset(n_samples=4, image_size=16, seed=3, tokenizer=tokenizer)
    batch = collate_fn([dataset[i] for i in range(4)])
    model = MiniCLIP(
        vocab_size=tokenizer.vocab_size, image_size=16, patch_size=4, max_text_len=8,
        d_model=16, n_heads=2, n_image_layers=1, n_text_layers=1, embed_dim=8,
        temperature=0.1, pad_id=tokenizer.pad_id,
    )
    output = model(batch["images"], batch["token_ids"])
    assert isinstance(output, CLIPOutput)
    assert output.image_embeds.shape == (4, 8) and output.text_embeds.shape == (4, 8)
    assert output.logits_per_image.shape == (4, 4)
    assert torch.allclose(output.logits_per_text, output.logits_per_image.transpose(0, 1))
    assert torch.allclose(output.image_embeds.norm(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(output.text_embeds.norm(dim=-1), torch.ones(4), atol=1e-5)
    assert output.logits_per_image.abs().max() <= 10.001
    assert output.loss.dim() == 0 and torch.isfinite(output.loss) and float(output.loss.detach()) > 0.0
    recomputed = contrastive_loss(output.image_embeds, output.text_embeds, temperature=0.1)
    assert torch.allclose(recomputed, output.loss, atol=1e-6)
    assert torch.allclose(model.encode_images(batch["images"]), output.image_embeds)
    output.loss.backward()
    patch_grad = model.image_encoder.patch_embed.proj.weight.grad
    text_grad = model.text_encoder.token_embed.weight.grad
    assert patch_grad is not None and torch.isfinite(patch_grad).all() and patch_grad.abs().sum() > 0
    assert text_grad is not None and torch.isfinite(text_grad).all() and text_grad.abs().sum() > 0
    with pytest.raises(ValueError):
        model(batch["images"][:2], batch["token_ids"][:3])


def test_contrastive_loss_prefers_aligned_pairs_and_backpropagates():
    torch.manual_seed(4)
    raw = torch.randn(6, 8, requires_grad=True)
    aligned = contrastive_loss(raw, raw.detach().clone(), temperature=0.1)
    mismatched = contrastive_loss(raw, raw.detach().flip(0), temperature=0.1)
    assert float(aligned.detach()) < 0.1
    assert float(mismatched.detach()) > float(aligned.detach()) + 0.2
    aligned.backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all() and raw.grad.abs().sum() > 0
    normalized = normalize_embeddings(torch.tensor([[3.0, 4.0], [0.0, 0.0]]))
    assert torch.allclose(normalized[0], torch.tensor([0.6, 0.8]))
    assert torch.isfinite(normalized).all()


def test_retrieval_metrics_perfect_and_shifted():
    embeddings = normalize_embeddings(torch.eye(6, 8))
    perfect = retrieval_metrics(embeddings, embeddings)
    assert perfect["batch_size"] == 6
    for side in ("image_to_text", "text_to_image"):
        assert perfect[f"{side}_top1"] == 1.0
        assert perfect[f"{side}_r5"] == 1.0
        assert perfect[f"{side}_mean_rank"] == 1.0
        assert perfect[f"{side}_median_rank"] == 1.0
    shifted = torch.roll(embeddings, shifts=1, dims=0)
    metrics = retrieval_metrics(embeddings, shifted)
    assert metrics["image_to_text_top1"] == 0.0
    assert metrics["text_to_image_top1"] == 0.0
    assert 0.0 <= metrics["image_to_text_r5"] <= 1.0
    assert metrics["image_to_text_r5"] >= metrics["image_to_text_top1"]
    assert metrics["image_to_text_mean_rank"] >= 1.0
    assert metrics["text_to_image_median_rank"] >= 1.0
    with pytest.raises(ValueError):
        retrieval_metrics(embeddings[:2], embeddings[:3])
    with pytest.raises(ValueError):
        retrieval_metrics(embeddings[:0], embeddings[:0])


def test_caption_decoder_shapes_causality_and_cross_attention_gradients():
    torch.manual_seed(5)
    decoder = CaptionDecoder(vocab_size=12, max_len=8, d_model=16, n_heads=2, n_layers=1).eval()
    memory = torch.randn(3, 16, 16, requires_grad=True)
    token_ids = torch.randint(0, 12, (3, 5))
    logits = decoder(token_ids, memory)
    assert logits.shape == (3, 5, 12) and torch.isfinite(logits).all()
    changed = token_ids.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % 12
    with torch.no_grad():
        base_logits = decoder(token_ids, memory.detach())
        changed_logits = decoder(changed, memory.detach())
    assert torch.allclose(base_logits[:, :3], changed_logits[:, :3], atol=1e-6)
    loss = logits.pow(2).mean()
    loss.backward()
    assert memory.grad is not None and torch.isfinite(memory.grad).all() and memory.grad.abs().sum() > 0
    assert decoder.token_embed.weight.grad is not None
    assert torch.isfinite(decoder.token_embed.weight.grad).all()
    with pytest.raises(ValueError):
        decoder(token_ids, None)
    with pytest.raises(ValueError):
        decoder(token_ids, torch.randn(2, 16, 16))
    with pytest.raises(ValueError):
        decoder(torch.zeros(1, 9, dtype=torch.long), torch.randn(1, 16, 16))


def test_caption_cross_entropy_ignores_padding_and_generate_is_greedy():
    logits = torch.zeros(1, 3, 5, requires_grad=True)
    targets = torch.tensor([[1, 2, 0]])
    loss = caption_cross_entropy(logits, targets, pad_id=0)
    assert abs(float(loss.detach()) - math.log(5.0)) < 1e-5
    loss.backward()
    assert logits.grad[0, :2].abs().sum() > 0
    assert torch.allclose(logits.grad[0, 2], torch.zeros(5), atol=1e-6)
    torch.manual_seed(6)
    decoder = CaptionDecoder(vocab_size=12, max_len=8, d_model=16, n_heads=2, n_layers=1).eval()
    memory = torch.randn(2, 16, 16)
    generated = decoder.generate(memory, bos_id=1, eos_id=2, max_new_tokens=5)
    again = decoder.generate(memory, bos_id=1, eos_id=2, max_new_tokens=5)
    assert torch.equal(generated, again)
    assert generated.dim() == 2 and generated.size(0) == 2
    assert 2 <= generated.size(1) <= 6
    assert torch.all(generated[:, 0] == 1)
    assert int(generated.min()) >= 0 and int(generated.max()) < 12
    with pytest.raises(ValueError):
        decoder.generate(torch.randn(16, 16))


def test_image_encoder_to_caption_decoder_end_to_end_backward():
    torch.manual_seed(7)
    tokenizer = CaptionTokenizer()
    dataset = ShapeSceneDataset(n_samples=3, image_size=16, seed=9, tokenizer=tokenizer)
    ids = torch.stack([dataset[i]["token_ids"] for i in range(3)])
    images = torch.stack([dataset[i]["image"] for i in range(3)])
    encoder = ImageEncoder(image_size=16, patch_size=4, d_model=16, n_heads=2, n_layers=1, embed_dim=16)
    decoder = CaptionDecoder(
        vocab_size=tokenizer.vocab_size, max_len=8, d_model=16, n_heads=2, n_layers=1,
        pad_id=tokenizer.pad_id,
    )
    memory = encoder.encode_tokens(images)[:, 1:]
    logits = decoder(ids[:, :-1], memory)
    loss = caption_cross_entropy(logits, ids[:, 1:], pad_id=tokenizer.pad_id)
    assert logits.shape == (3, 6, tokenizer.vocab_size)
    assert torch.isfinite(loss) and float(loss.detach()) > 0.0
    loss.backward()
    image_grad = encoder.patch_embed.proj.weight.grad
    decoder_grad = decoder.blocks[0].cross_attn.q.weight.grad
    assert image_grad is not None and torch.isfinite(image_grad).all() and image_grad.abs().sum() > 0
    assert decoder_grad is not None and torch.isfinite(decoder_grad).all()
