"""Image-conditioned caption decoder with causal self-attention and cross-attention."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vision import MLP


class CausalSelfAttention(nn.Module):
    """Masked self-attention over decoder caption tokens."""

    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = int(n_heads)
        self.head_dim = d_model // self.n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, length, channels = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.tril(torch.ones(length, length, device=x.device, dtype=torch.bool))
        att = att.masked_fill(~mask, float("-inf"))
        att = self.dropout(F.softmax(att, dim=-1))
        out = (att @ v).transpose(1, 2).contiguous().view(batch, length, channels)
        return self.dropout(self.proj(out))


class CrossAttention(nn.Module):
    """Decoder queries attend to encoded image patch tokens (encoder memory)."""

    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = int(n_heads)
        self.head_dim = d_model // self.n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory):
        if memory is None:
            raise ValueError("CrossAttention requires encoder memory")
        if memory.dim() != 3 or memory.size(0) != x.size(0) or memory.size(-1) != x.size(-1):
            raise ValueError("memory must have shape (batch, tokens, d_model)")
        batch, length, channels = x.shape
        mem_len = memory.size(1)
        q = self.q(x).reshape(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(memory).reshape(batch, mem_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v(memory).reshape(batch, mem_len, self.n_heads, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = self.dropout(F.softmax(att, dim=-1))
        out = (att @ v).transpose(1, 2).contiguous().view(batch, length, channels)
        return self.dropout(self.proj(out))


class DecoderBlock(nn.Module):
    """Pre-norm decoder block: causal self-attention, cross-attention, feed-forward."""

    def __init__(self, d_model, n_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.ln_self = nn.LayerNorm(d_model)
        self.self_attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln_cross = nn.LayerNorm(d_model)
        self.cross_attn = CrossAttention(d_model, n_heads, dropout)
        self.ln_mlp = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, mlp_ratio, dropout)

    def forward(self, x, memory):
        x = x + self.self_attn(self.ln_self(x))
        x = x + self.cross_attn(self.ln_cross(x), memory)
        x = x + self.mlp(self.ln_mlp(x))
        return x


class CaptionDecoder(nn.Module):
    """Autoregressive caption decoder conditioned on image patch features."""

    def __init__(self, vocab_size, max_len=16, d_model=32, n_heads=2, n_layers=1,
                 mlp_ratio=4.0, dropout=0.0, pad_id=0):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.pad_id = int(pad_id)
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, n_heads, mlp_ratio, dropout) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids, memory=None):
        if memory is None:
            raise ValueError("CaptionDecoder requires encoded image memory")
        if token_ids.dim() != 2:
            raise ValueError("token_ids must have shape (batch, length)")
        length = token_ids.size(1)
        if length > self.max_len:
            raise ValueError(f"sequence length {length} exceeds max_len {self.max_len}")
        positions = torch.arange(length, device=token_ids.device).unsqueeze(0)
        x = self.dropout(self.token_embed(token_ids) + self.pos_embed(positions))
        for block in self.blocks:
            x = block(x, memory)
        return self.head(self.norm(x))

    @torch.no_grad()
    def generate(self, memory, bos_id=1, eos_id=2, max_new_tokens=6):
        """Greedy decoding from the BOS token until EOS or the token budget is reached."""
        if memory.dim() != 3:
            raise ValueError("memory must have shape (batch, tokens, d_model)")
        batch = memory.size(0)
        generated = torch.full((batch, 1), int(bos_id), dtype=torch.long, device=memory.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=memory.device)
        steps = min(int(max_new_tokens), self.max_len - 1)
        for _ in range(max(0, steps)):
            logits = self.forward(generated, memory)[:, -1, :]
            next_ids = logits.argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_ids], dim=1)
            finished = finished | (next_ids.squeeze(-1) == int(eos_id))
            if bool(finished.all()):
                break
        return generated


def caption_cross_entropy(logits, targets, pad_id=0):
    """Teacher-forced caption loss ignoring padded target positions."""
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=int(pad_id),
    )
