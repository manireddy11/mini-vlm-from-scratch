"""Dual encoder and symmetric CLIP-style contrastive loss."""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .text import TextEncoder
from .vision import ImageEncoder


def normalize_embeddings(embeds, eps=1e-8):
    """L2-normalize embeddings along the last dimension."""
    return embeds / embeds.norm(p=2, dim=-1, keepdim=True).clamp(min=eps)


def contrastive_loss(image_embeds, text_embeds, temperature=0.07):
    """Symmetric InfoNCE loss over a batch of aligned (image, text) pairs."""
    if image_embeds.size(0) != text_embeds.size(0):
        raise ValueError("image and text batches must have the same size")
    image_norm = normalize_embeddings(image_embeds)
    text_norm = normalize_embeddings(text_embeds)
    logits_per_image = image_norm @ text_norm.transpose(0, 1) / float(temperature)
    labels = torch.arange(image_embeds.size(0), device=image_embeds.device)
    loss_i = F.cross_entropy(logits_per_image, labels)
    loss_t = F.cross_entropy(logits_per_image.transpose(0, 1), labels)
    return 0.5 * (loss_i + loss_t)


@dataclass
class CLIPOutput:
    image_embeds: torch.Tensor
    text_embeds: torch.Tensor
    logits_per_image: torch.Tensor
    logits_per_text: torch.Tensor
    loss: torch.Tensor


class MiniCLIP(nn.Module):
    """Dual encoder trained with symmetric contrastive loss."""

    def __init__(self, vocab_size, image_size=16, patch_size=4, max_text_len=16,
                 d_model=32, n_heads=2, n_image_layers=1, n_text_layers=1,
                 mlp_ratio=4.0, dropout=0.0, embed_dim=None, temperature=0.07, pad_id=0):
        super().__init__()
        embed_dim = int(embed_dim or d_model)
        self.embed_dim = embed_dim
        self.temperature = float(temperature)
        self.image_encoder = ImageEncoder(
            image_size=image_size, patch_size=patch_size, d_model=d_model,
            n_heads=n_heads, n_layers=n_image_layers, mlp_ratio=mlp_ratio,
            dropout=dropout, embed_dim=embed_dim,
        )
        self.text_encoder = TextEncoder(
            vocab_size=vocab_size, max_len=max_text_len, d_model=d_model,
            n_heads=n_heads, n_layers=n_text_layers, mlp_ratio=mlp_ratio,
            dropout=dropout, embed_dim=embed_dim, pad_id=pad_id,
        )

    def encode_images(self, images):
        return normalize_embeddings(self.image_encoder(images))

    def encode_texts(self, token_ids):
        return normalize_embeddings(self.text_encoder(token_ids))

    def forward(self, images, token_ids):
        if images.size(0) != token_ids.size(0):
            raise ValueError("images and token_ids must have the same batch size")
        image_embeds = self.encode_images(images)
        text_embeds = self.encode_texts(token_ids)
        logits_per_image = image_embeds @ text_embeds.transpose(0, 1) / self.temperature
        logits_per_text = logits_per_image.transpose(0, 1)
        labels = torch.arange(images.size(0), device=images.device)
        loss = 0.5 * (
            F.cross_entropy(logits_per_image, labels)
            + F.cross_entropy(logits_per_text, labels)
        )
        return CLIPOutput(
            image_embeds=image_embeds,
            text_embeds=text_embeds,
            logits_per_image=logits_per_image,
            logits_per_text=logits_per_text,
            loss=loss,
        )
