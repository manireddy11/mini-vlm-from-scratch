"""Contrastive training demo, retrieval evaluation and CLI for MiniCLIP."""
import argparse
import json
import os
import random

import torch

from .clip import MiniCLIP
from .config import VLMConfig
from .data import CaptionTokenizer, ShapeSceneDataset, collate_fn
from .metrics import retrieval_metrics


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(preference="auto"):
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def build_model(config, tokenizer):
    return MiniCLIP(
        vocab_size=tokenizer.vocab_size,
        image_size=config.image_size,
        patch_size=config.patch_size,
        max_text_len=config.max_text_len,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_image_layers=config.n_image_layers,
        n_text_layers=config.n_text_layers,
        mlp_ratio=config.mlp_ratio,
        dropout=config.dropout,
        temperature=config.temperature,
        pad_id=tokenizer.pad_id,
    )


def sample_batch(dataset, batch_size, generator=None):
    """Sample a random batch (with replacement) and collate it."""
    indices = torch.randint(0, len(dataset), (int(batch_size),), generator=generator).tolist()
    return collate_fn([dataset[index] for index in indices])


@torch.no_grad()
def evaluate_retrieval(model, dataset, config, device):
    """Encode the full dataset in batches and compute retrieval metrics."""
    model.eval()
    image_parts = []
    text_parts = []
    batch_size = max(1, int(config.batch_size))
    for start in range(0, len(dataset), batch_size):
        chunk = [dataset[index] for index in range(start, min(start + batch_size, len(dataset)))]
        batch = collate_fn(chunk)
        images = batch["images"].to(device)
        token_ids = batch["token_ids"].to(device)
        image_parts.append(model.encode_images(images).cpu())
        text_parts.append(model.encode_texts(token_ids).cpu())
    image_embeds = torch.cat(image_parts, dim=0)
    text_embeds = torch.cat(text_parts, dim=0)
    metrics = retrieval_metrics(image_embeds, text_embeds)
    metrics["temperature"] = float(config.temperature)
    return metrics


def train(config=None, **overrides):
    """Train MiniCLIP with symmetric contrastive loss and evaluate retrieval."""
    if config is None:
        config = VLMConfig()
    if overrides:
        values = config.to_dict()
        values.update(overrides)
        config = VLMConfig(**values)
    set_seed(config.seed)
    device = resolve_device(config.device)
    tokenizer = CaptionTokenizer()
    train_dataset = ShapeSceneDataset(
        n_samples=config.train_samples,
        image_size=config.image_size,
        seed=config.seed,
        tokenizer=tokenizer,
        split="train",
    )
    eval_dataset = ShapeSceneDataset(
        n_samples=config.eval_samples,
        image_size=config.image_size,
        seed=config.seed + 1,
        tokenizer=tokenizer,
        split="eval",
    )
    model = build_model(config, tokenizer).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    generator = torch.Generator()
    generator.manual_seed(config.seed + 2)
    history = []
    model.train()
    for step in range(1, config.steps + 1):
        batch = sample_batch(train_dataset, config.batch_size, generator=generator)
        images = batch["images"].to(device)
        token_ids = batch["token_ids"].to(device)
        output = model(images, token_ids)
        loss = output.loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        optimizer.step()
        if step == 1 or step % config.eval_every == 0 or step == config.steps:
            record = {
                "step": step,
                "loss": round(float(loss.detach()), 5),
                "temperature": float(config.temperature),
            }
            history.append(record)
            print(record)
    metrics = evaluate_retrieval(model, eval_dataset, config, device)
    print("eval:", metrics)
    return {
        "model": model,
        "history": history,
        "eval_metrics": metrics,
        "config": config,
        "tokenizer": tokenizer,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Contrastive training demo for MiniCLIP on shape scenes")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-samples", type=int, default=128)
    parser.add_argument("--eval-samples", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=16)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--n-heads", type=int, default=2)
    parser.add_argument("--n-image-layers", type=int, default=1)
    parser.add_argument("--n-text-layers", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default="results")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = VLMConfig(
        seed=args.seed,
        image_size=args.image_size,
        patch_size=args.patch_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_image_layers=args.n_image_layers,
        n_text_layers=args.n_text_layers,
        temperature=args.temperature,
        batch_size=args.batch_size,
        train_samples=args.train_samples,
        eval_samples=args.eval_samples,
        steps=args.steps,
        lr=args.lr,
        eval_every=args.eval_every,
        device=args.device,
    )
    result = train(config)
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        torch.save({
            "model_state": result["model"].state_dict(),
            "config": config.to_dict(),
        }, os.path.join(args.output_dir, "mini_clip.pt"))
        with open(os.path.join(args.output_dir, "results.json"), "w", encoding="utf-8") as handle:
            json.dump({
                "history": result["history"],
                "eval_metrics": result["eval_metrics"],
                "config": config.to_dict(),
            }, handle, indent=2)
        print("saved results to", args.output_dir)
    return result


if __name__ == "__main__":
    main()
