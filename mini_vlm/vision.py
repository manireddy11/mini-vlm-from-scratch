"""Patch embedding and ViT-style image encoder."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    """Split an image into non-overlapping patches and linearly project each patch."""

    def __init__(self, image_size=16, patch_size=4, in_channels=3, d_model=32):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.grid_size = self.image_size // self.patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.in_channels = int(in_channels)
        self.proj = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)

    def forward(self, images):
        if images.dim() != 4 or images.size(1) != self.in_channels:
            raise ValueError("expected images of shape (batch, channels, height, width)")
        if images.size(-2) != self.image_size or images.size(-1) != self.image_size:
            raise ValueError(f"expected {self.image_size}x{self.image_size} images")
        patches = self.proj(images)
        return patches.flatten(2).transpose(1, 2)


class MultiHeadSelfAttention(nn.Module):
    """Bidirectional multi-head self-attention."""

    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = int(n_heads)
        self.head_dim = d_model // self.n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        batch, length, channels = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if key_padding_mask is not None:
            att = att.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)
        out = (att @ v).transpose(1, 2).contiguous().view(batch, length, channels)
        return self.dropout(self.proj(out))


class MLP(nn.Module):
    """GELU feed-forward block."""

    def __init__(self, d_model, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        hidden = int(d_model * mlp_ratio)
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class EncoderBlock(nn.Module):
    """Pre-norm transformer encoder block."""

    def __init__(self, d_model, n_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, mlp_ratio, dropout)

    def forward(self, x, key_padding_mask=None):
        x = x + self.attn(self.ln1(x), key_padding_mask=key_padding_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class ProjectionHead(nn.Module):
    """Bias-free linear projection into the shared embedding space."""

    def __init__(self, d_in, d_out=None):
        super().__init__()
        self.fc = nn.Linear(int(d_in), int(d_out or d_in), bias=False)

    def forward(self, x):
        return self.fc(x)


class ImageEncoder(nn.Module):
    """ViT-style image encoder: patches + CLS token -> transformer -> projected CLS embedding."""

    def __init__(self, image_size=16, patch_size=4, d_model=32, n_heads=2, n_layers=1,
                 mlp_ratio=4.0, dropout=0.0, embed_dim=None, in_channels=3):
        super().__init__()
        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, d_model)
        self.num_patches = self.patch_embed.num_patches
        self.d_model = int(d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            EncoderBlock(d_model, n_heads, mlp_ratio, dropout) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.proj = ProjectionHead(d_model, embed_dim or d_model)

    def encode_tokens(self, images):
        """Return (B, 1 + num_patches, d_model): CLS token followed by patch tokens."""
        patches = self.patch_embed(images)
        batch = patches.size(0)
        cls = self.cls_token.expand(batch, -1, -1)
        x = torch.cat([cls, patches], dim=1) + self.pos_embed[:, : patches.size(1) + 1]
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, images):
        tokens = self.encode_tokens(images)
        return self.proj(tokens[:, 0])
