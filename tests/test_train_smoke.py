import math

import torch

from mini_vlm.clip import MiniCLIP
from mini_vlm.config import VLMConfig
from mini_vlm.data import CaptionTokenizer, ShapeSceneDataset, collate_fn
from mini_vlm.train import evaluate_retrieval, sample_batch, train


def test_sample_batch_is_deterministic():
    tokenizer = CaptionTokenizer()
    dataset = ShapeSceneDataset(n_samples=8, image_size=16, seed=1, tokenizer=tokenizer)
    first_gen = torch.Generator()
    first_gen.manual_seed(5)
    batch_a = sample_batch(dataset, 4, generator=first_gen)
    second_gen = torch.Generator()
    second_gen.manual_seed(5)
    batch_b = sample_batch(dataset, 4, generator=second_gen)
    assert batch_a["images"].shape == (4, 3, 16, 16)
    assert batch_a["token_ids"].shape == (4, 7)
    assert torch.equal(batch_a["images"], batch_b["images"])
    assert torch.equal(batch_a["token_ids"], batch_b["token_ids"])
    assert batch_a["captions"] == batch_b["captions"] and len(batch_a["captions"]) == 4


def test_training_smoke_and_retrieval_evaluation():
    config = VLMConfig(
        seed=0,
        image_size=16,
        patch_size=4,
        max_text_len=8,
        max_caption_len=8,
        d_model=16,
        n_heads=2,
        n_image_layers=1,
        n_text_layers=1,
        n_decoder_layers=1,
        mlp_ratio=4.0,
        dropout=0.0,
        temperature=0.1,
        batch_size=4,
        train_samples=16,
        eval_samples=8,
        steps=2,
        lr=3e-3,
        eval_every=1,
    )
    result = train(config)
    assert len(result["history"]) == 2
    assert [record["step"] for record in result["history"]] == [1, 2]
    for record in result["history"]:
        assert set(record) == {"step", "loss", "temperature"}
        assert isinstance(record["loss"], float) and math.isfinite(record["loss"]) and record["loss"] > 0.0
        assert record["temperature"] == 0.1
    metrics = result["eval_metrics"]
    required = {
        "batch_size",
        "image_to_text_top1",
        "image_to_text_r5",
        "image_to_text_mean_rank",
        "image_to_text_median_rank",
        "text_to_image_top1",
        "text_to_image_r5",
        "text_to_image_mean_rank",
        "text_to_image_median_rank",
        "temperature",
    }
    assert required <= set(metrics)
    assert metrics["batch_size"] == 8 and metrics["temperature"] == 0.1
    for side in ("image_to_text", "text_to_image"):
        assert 0.0 <= metrics[f"{side}_top1"] <= 1.0
        assert 0.0 <= metrics[f"{side}_r5"] <= 1.0
        assert metrics[f"{side}_r5"] >= metrics[f"{side}_top1"]
        assert 1.0 <= metrics[f"{side}_mean_rank"] <= 8.0
        assert 1.0 <= metrics[f"{side}_median_rank"] <= 8.0
    assert len(result["train_dataset"]) == 16 and len(result["eval_dataset"]) == 8
    assert result["tokenizer"].vocab_size == 12
    assert result["config"].steps == 2
    assert isinstance(result["model"], MiniCLIP)
    assert result["model"].image_encoder.patch_embed.proj.weight.grad is not None
    assert torch.isfinite(result["model"].image_encoder.patch_embed.proj.weight.grad).all()


def test_evaluate_retrieval_on_tiny_dataset():
    config = VLMConfig(seed=3, d_model=16, n_heads=2, batch_size=2, eval_samples=4)
    tokenizer = CaptionTokenizer()
    dataset = ShapeSceneDataset(n_samples=4, image_size=16, seed=4, tokenizer=tokenizer, split="eval")
    model = MiniCLIP(
        vocab_size=tokenizer.vocab_size, image_size=16, patch_size=4, max_text_len=8,
        d_model=16, n_heads=2, n_image_layers=1, n_text_layers=1, temperature=0.1,
        pad_id=tokenizer.pad_id,
    )
    metrics = evaluate_retrieval(model, dataset, config, torch.device("cpu"))
    assert metrics["batch_size"] == 4
    assert 0.0 <= metrics["image_to_text_top1"] <= 1.0
    assert 1.0 <= metrics["text_to_image_mean_rank"] <= 4.0
    batch = collate_fn([dataset[i] for i in range(4)])
    assert batch["images"].shape == (4, 3, 16, 16)
