"""Text encoder producing projected sentence embeddings."""
import torch
import torch.nn as nn

from .vision import EncoderBlock, ProjectionHead


class TextEncoder(nn.Module):
    """Token + position embeddings -> transformer encoder -> masked-mean projection."""

    def __init__(self, vocab_size, max_len=16, d_model=32, n_heads=2, n_layers=1,
                 mlp_ratio=4.0, dropout=0.0, embed_dim=None, pad_id=0):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.pad_id = int(pad_id)
        self.d_model = int(d_model)
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            EncoderBlock(d_model, n_heads, mlp_ratio, dropout) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.proj = ProjectionHead(d_model, embed_dim or d_model)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids):
        if token_ids.dim() != 2:
            raise ValueError("token_ids must have shape (batch, length)")
        length = token_ids.size(1)
        if length > self.max_len:
            raise ValueError(f"sequence length {length} exceeds max_len {self.max_len}")
        positions = torch.arange(length, device=token_ids.device).unsqueeze(0)
        x = self.token_embed(token_ids) + self.pos_embed(positions)
        key_padding_mask = token_ids == self.pad_id
        for block in self.blocks:
            x = block(x, key_padding_mask=key_padding_mask)
        hidden = self.norm(x)
        mask = (token_ids != self.pad_id).unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.proj(pooled)
