"""Transformer architecture matching the state dictionary in best.pt."""

import torch
import torch.nn as nn
from torch.nn import functional as F


class Head(nn.Module):
    def __init__(self, head_size, n_embed, block_size, dropout):
        super().__init__()
        if min(head_size, n_embed, block_size) <= 0:
            raise ValueError("head_size, n_embed, and block_size must be positive")
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.block_size = block_size

    def forward(self, x, padding_mask=None):
        B, T, _ = x.shape
        if T > self.block_size:
            raise ValueError("Sequence length exceeds block_size")
        if padding_mask is not None:
            if padding_mask.shape != (B, T) or padding_mask.dtype != torch.bool:
                raise ValueError("padding_mask must be boolean with shape (batch_size, sequence_length)")
            # Broadcast the padding mask across all queries.
            padding_mask = padding_mask[:, None, :]

        k = self.key(x)  # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)

        # Scale by the query/key dimension of this head.
        wei = q @ k.transpose(-2, -1) * k.size(-1)**-0.5
        if padding_mask is not None:
            wei = wei.masked_fill(padding_mask, float("-inf"))
            # Keep softmax finite when a sequence has no real tokens.
            wei = wei.masked_fill(padding_mask.all(dim=-1, keepdim=True), 0.0)
        wei = F.softmax(wei, dim=-1)
        if padding_mask is not None:
            wei = wei.masked_fill(padding_mask, 0.0)
        wei = self.dropout(wei)

        v = self.value(x)
        out = wei @ v  # (B, T, head_size)
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size, n_embed, block_size, dropout):
        super().__init__()
        if num_heads <= 0 or head_size <= 0 or num_heads * head_size != n_embed:
            raise ValueError("Positive num_heads * head_size must equal n_embed")
        self.heads = nn.ModuleList([
            Head(head_size, n_embed, block_size, dropout)
            for _ in range(num_heads)
        ])
        self.proj = nn.Linear(n_embed, n_embed)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask=None):
        head_outputs = [h(x, padding_mask) for h in self.heads]
        out = torch.cat(head_outputs, dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedForward(nn.Module):
    def __init__(self, n_embed, dropout):
        super().__init__()
        if n_embed <= 0:
            raise ValueError("n_embed must be positive")
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.ReLU(),
            nn.Linear(4 * n_embed, n_embed),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embed, n_head, block_size, dropout):
        super().__init__()
        if n_embed <= 0 or n_head <= 0 or n_embed % n_head != 0:
            raise ValueError("n_embed and n_head must be positive, with n_embed divisible by n_head")
        head_size = n_embed // n_head
        self.sa = MultiHeadAttention(n_head, head_size, n_embed, block_size, dropout)
        self.ff = FeedForward(n_embed, dropout)
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)

    def forward(self, x, padding_mask=None):
        x = x + self.sa(self.ln1(x), padding_mask)
        x = x + self.ff(self.ln2(x))
        return x


ID_TO_ROLE = (
    "Agent", "Cause", "Event", "Patient", "Manner", "Means", "Place", "Time", "Depictive", "Result",
)
ROLE_TO_ID = {role: role_id for role_id, role in enumerate(ID_TO_ROLE)}


class SemanticAnnotationModel(nn.Module):
    def __init__(self, vocab_size, n_embed, n_head, n_layer, block_size, dropout, pad_id):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        self.blocks = nn.Sequential(*[Block(n_embed, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embed)
        self.span_head = nn.Linear(2 * n_embed, len(ID_TO_ROLE))
        self.block_size = block_size
        self.pad_id = pad_id

    def forward(self, idx, spans=None):
        batch_size, T = idx.shape
        if T > self.block_size:
            raise ValueError("Sequence length exceeds block_size")

        padding_mask = idx == self.pad_id
        positions = torch.arange(T, device=idx.device)

        x = self.token_embedding_table(idx) + self.position_embedding_table(positions)
        for block in self.blocks:
            x = block(x, padding_mask=padding_mask)
        token_vectors = self.ln_f(x)

        if spans is None:
            return token_vectors
        if spans.ndim != 2 or spans.shape[1] != 3 or spans.dtype != torch.long:
            raise ValueError("spans must be a torch.long tensor of shape (num_spans, 3)")
        if spans.device != idx.device:
            raise ValueError("spans and idx must be on the same device")

        rows, starts, ends = spans.unbind(dim=1)
        invalid_spans = (rows < 0) | (rows >= batch_size) | (starts < 0) | (starts >= ends) | (ends > T)
        if invalid_spans.any():
            raise ValueError("Each span must have a valid batch row and satisfy 0 <= start < end <= sequence length")

        # Count padding before each token boundary to detect padding anywhere in a span.
        padding_counts = F.pad(padding_mask.cumsum(dim=1), (1, 0))
        if (padding_counts[rows, starts] != padding_counts[rows, ends]).any():
            raise ValueError("Spans must contain only real tokens")

        first_tokens = token_vectors[rows, starts]
        last_tokens = token_vectors[rows, ends - 1]
        span_vectors = torch.cat((first_tokens, last_tokens), dim=-1)
        return self.span_head(span_vectors)
